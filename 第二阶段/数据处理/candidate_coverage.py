"""第二阶段数据处理模块的候选覆盖统计环节。逐行核对原目标登记与候选结果，按分区统计覆盖位置，以及候选和上游原因的重叠情况。"""
from __future__ import annotations
import argparse
from collections import Counter
from contextlib import ExitStack
from itertools import combinations, zip_longest
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from common import HERE, ROOT, fingerprint, load_json, now, require, write_json
from full_candidates import TARGET_COLUMNS, POSITION_COLUMNS, PARTITIONS, packed, reader, writer

RULE_VERSION = "original_target_candidate_coverage_v1_2026-12-07"
SCOPES = ("candidate", "upstream", "position")
TIMESTAMP_STATUSES = ("known", "missing", "invalid", "nonfinite", "out_of_range")
CANDIDATE_CODES = ("TARGET_MISSING", "TARGET_ID_INVALID", "TARGET_OUTSIDE_LIBRARY", "EMPTY_CANDIDATE_POOL",
    "UPLOADED_SAME_DAY", "UPLOADED_AFTER_DAY", "UPLOAD_MISSING", "UPLOAD_INVALID", "UPLOAD_CONFLICT",
    "UPLOAD_UNAVAILABLE", "TIMESTAMP_MISSING", "TIMESTAMP_INVALID", "TIMESTAMP_NONFINITE", "TIMESTAMP_OUT_OF_RANGE")
UPSTREAM_CODES = ("TRACE_MERGED:EXACT_ORIGINAL_8", "TRACE_MERGED:DATE_ONLY_DIFFERENCE",
    "TRACE_EXCLUDED:FEEDBACK_CONFLICT", "TRACE_EXCLUDED:SAME_TIME_DIFFERENT_VIDEO")
ASSESSMENT_COLUMNS = ("source_id", "data_row_1based", "target_partition", "user_id_normalized", "video_id_normalized",
    "candidate_count", "target_in_library", "target_legal", "recommendation_date", "timestamp_status",
    "pool_status", "candidate_decidable", "target_legality_decidable", "coverage_status", "known_order_issue",
    "order_qualification_status", "final_scoreability_status", "representative_position", "trace_retained",
    "candidate_reasons_json", "upstream_reasons_json", "position_reasons_json")
METRICS = ("original_positions", "covered_positions", "candidate_determinable_positions", "recommendation_date_unknown_positions",
    "target_legality_determinable_positions", "target_illegal_positions", "target_legality_unknown_positions",
    "candidate_pool_empty_positions", "target_outside_library_positions", "upstream_merged_positions",
    "upstream_excluded_positions", "known_order_issue_positions", "source_date_mismatch_positions",
    "legal_but_upstream_excluded_positions", "legal_but_upstream_merged_positions")


def codes(value, label):
    """解码字段 label 的 JSON 文本 value，校验每个原因都是非空字符串，返回去重并排序的原因元组。"""
    try:
        result = json.loads(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label}不是JSON数组") from error
    require(isinstance(result, list) and all(isinstance(x, str) and x for x in result), f"{label}不是原因数组")
    return tuple(sorted(set(result)))


def classify(row):
    """从单个原目标的候选结果行 row 判定候选覆盖状态，并校验该位置记录的原因。

    返回字典，给出候选池状态、候选池与目标合法性是否可判定、覆盖状态、已知顺序问题，以及候选原因、上游原因和二者并集。
    """
    status, count, legal = row["timestamp_status"], row["candidate_count"], row["target_legal"]
    require(status in TIMESTAMP_STATUSES and legal in ("0", "1", ""), "未知时间/合法状态")
    require(row["target_in_library"] in ("0", "1", ""), "库内标记非法")
    known = status == "known"
    if known:
        require(bool(row["recommendation_date"]) and count.isascii() and count.isdecimal(), "已知推荐日/候选数不完整")
        require(legal != "", "已知候选池却未判目标合法性")
        empty = int(count) == 0
        require(row["pool_empty"] == str(int(empty)), "空池标记与候选数不符")
        require(legal != "1" or not empty, "空池目标不能合法")
    else:
        require(not row["recommendation_date"] and count == "" and row["pool_empty"] == "", "未知日期不能填0/空池")
        require(legal != "1", "候选不可确定不能计覆盖")
        empty = False
    candidate = set(codes(row["candidate_reasons_json"], "candidate_reasons_json"))
    require(candidate <= set(CANDIDATE_CODES) - {"EMPTY_CANDIDATE_POOL"}, "未知候选原子原因")
    time_codes = candidate & {"TIMESTAMP_" + s.upper() for s in TIMESTAMP_STATUSES[1:]}
    require(time_codes == (set() if known else {"TIMESTAMP_" + status.upper()}), "推荐日期状态与原因不符")
    require(legal != "1" or not candidate, "合法目标不能含候选非法原因")
    require(legal != "0" or bool(candidate), "不合法目标缺原因")
    require(row["target_in_library"] != "0" or "TARGET_OUTSIDE_LIBRARY" in candidate, "库外原因缺失")
    require("TARGET_OUTSIDE_LIBRARY" not in candidate or row["target_in_library"] == "0", "库外原因与库内状态不符")
    if empty:
        candidate.add("EMPTY_CANDIDATE_POOL")
    merge = row["merge_reason"]
    exclusions = tuple(x for x in row["exclusion_reasons"].split("|") if x)
    upstream = ({"TRACE_MERGED:" + merge} if merge else set()) | {"TRACE_EXCLUDED:" + x for x in exclusions}
    require(upstream <= set(UPSTREAM_CODES), "未知上游去向原因")
    require(row["trace_retained"] in ("0", "1"), "trace保留标记非法")
    require(not upstream or row["trace_retained"] == "0", "合并/排除原位置不能是保留代表")
    position = candidate | upstream
    require(position == set(codes(row["position_problem_codes_json"], "position_problem_codes_json")), "综合问题丢失或多加原因")
    return {"pool_status": "known_empty" if empty else "known_nonempty" if known else "date_unknown",
        "candidate_decidable": known, "target_legality_decidable": legal != "",
        "coverage_status": "covered" if known and legal == "1" else "not_covered" if legal == "0" else "undetermined",
        "known_order_issue": "SAME_TIME_DIFFERENT_VIDEO" in exclusions,
        "candidate_reasons": tuple(sorted(candidate)), "upstream_reasons": tuple(sorted(upstream)), "position_reasons": tuple(sorted(position))}


def build(targets_path, candidate_path, output_folder, expected=None):
    """逐行对齐原目标与候选结果，按训练、验证和测试分区统计原位置覆盖率。

    targets_path 是原目标登记 CSV 路径，candidate_path 是逐位置候选 CSV 路径。
    output_folder 是接收逐位置判定、原因统计及汇总文件的已有目录。若提供 expected，则按分区核对预期原目标数。
    返回汇总字典，其中每个分区的覆盖率分母均为该分区全部原目标位置数。
    """
    output = Path(output_folder)
    filenames = ("position_assessment.csv", "coverage_summary.csv", "reason_counts.csv", "reason_combinations.csv", "reason_pairs.csv", "summary.json")
    require(output.is_dir() and not any((output / f).exists() for f in filenames), "输出已存在，拒绝覆盖")
    measures = {p: Counter({m: 0 for m in METRICS}) for p in PARTITIONS}
    hist = {p: {s: Counter() for s in SCOPES} for p in PARTITIONS}
    time_counts = {p: Counter({s: 0 for s in TIMESTAMP_STATUSES}) for p in PARTITIONS}
    previous = total = 0
    sentinel = object()
    with ExitStack() as stack:
        originals = reader(stack, targets_path, TARGET_COLUMNS)
        candidates = reader(stack, candidate_path, POSITION_COLUMNS)
        positions = writer(stack, output / filenames[0], ASSESSMENT_COLUMNS)
        for total, (original, values) in enumerate(zip_longest(originals, candidates, fillvalue=sentinel), 1):
            require(original is not sentinel and values is not sentinel, "原目标与候选结果长度不同")
            require(len(original) == len(TARGET_COLUMNS) and len(values) == len(POSITION_COLUMNS), "原目标/候选列数不符")
            require(values[:len(TARGET_COLUMNS)] == original, f"原目标原11列不符: {total}")
            row = dict(zip(POSITION_COLUMNS, values))
            require(row["source_id"] == "F1" and int(row["data_row_1based"]) > previous, "原目标位置重复或乱序")
            previous = int(row["data_row_1based"])
            part = row["target_partition"]
            require(part in PARTITIONS, "未知原目标分区")
            a, m = classify(row), measures[part]
            flags = (True, a["coverage_status"] == "covered", a["candidate_decidable"], not a["candidate_decidable"],
                a["target_legality_decidable"], row["target_legal"] == "0", row["target_legal"] == "",
                a["pool_status"] == "known_empty", row["target_in_library"] == "0", bool(row["merge_reason"]),
                bool(row["exclusion_reasons"]), a["known_order_issue"], row["source_date_matches_recommendation_date"] == "0",
                row["target_legal"] == "1" and bool(row["exclusion_reasons"]), row["target_legal"] == "1" and bool(row["merge_reason"]))
            for metric, flag in zip(METRICS, flags):
                m[metric] += flag
            time_counts[part][row["timestamp_status"]] += 1
            for scope in SCOPES:
                hist[part][scope][a[scope + "_reasons"]] += 1
            positions.writerow((row["source_id"], row["data_row_1based"], part, row["user_id_normalized"], row["video_id_normalized"],
                row["candidate_count"], row["target_in_library"], row["target_legal"], row["recommendation_date"], row["timestamp_status"],
                a["pool_status"], int(a["candidate_decidable"]), int(a["target_legality_decidable"]), a["coverage_status"],
                int(a["known_order_issue"]), "not_assessed", "not_assessed", row["representative_position"], row["trace_retained"],
                *(packed(a[s + "_reasons"]) for s in SCOPES)))
            if total % 1_000_000 == 0:
                print(f"coverage: {total:,} original positions reconciled", flush=True)
        if expected is not None:
            require({p: measures[p]["original_positions"] for p in PARTITIONS} == expected, "原目标分母改变")
        summary = {"rule_version": RULE_VERSION, "total_original_positions": total, "partitions": {}, "reason_scopes": {}, "combinations": {},
            "timestamp_status_counts": {p: dict(time_counts[p]) for p in PARTITIONS}, "unit": "original_target_positions",
            "final_scoreability": None, "final_scoreability_status": "待计算", "full_order_qualification": None,
            "full_order_qualification_status": "待计算", "user_coverage": None, "user_coverage_status": "待计算",
            "complete_session_qualification_status": "待计算"}
        reason_out = writer(stack, output / "reason_counts.csv", ("partition", "scope", "reason_code", "positions", "original_position_denominator", "position_fraction"))
        combos_out = writer(stack, output / "reason_combinations.csv", ("partition", "scope", "reason_codes_json", "reason_count", "positions", "original_position_denominator", "position_fraction"))
        pairs_out = writer(stack, output / "reason_pairs.csv", ("partition", "scope", "reason_a", "reason_b", "positions", "original_position_denominator", "position_fraction"))
        for p in PARTITIONS:
            n = measures[p]["original_positions"]
            summary["partitions"][p] = {**dict(measures[p]), "coverage_rate": measures[p]["covered_positions"] / n if n else None,
                "order_qualification_status": "待计算", "final_scoreability_status": "待计算"}
            summary["reason_scopes"][p], summary["combinations"][p] = {}, {}
            for scope in SCOPES:
                h, single, pairs = hist[p][scope], Counter(), Counter()
                require(sum(h.values()) == n, "原因组合总数未还原原分母")
                for combo, count in sorted(h.items()):
                    combos_out.writerow((p, scope, packed(combo), len(combo), count, n, count / n if n else ""))
                    for code in combo:
                        single[code] += count
                    for pair in combinations(combo, 2):
                        pairs[pair] += count
                catalog = CANDIDATE_CODES if scope == "candidate" else UPSTREAM_CODES if scope == "upstream" else CANDIDATE_CODES + UPSTREAM_CODES
                for code in sorted(catalog):
                    reason_out.writerow((p, scope, code, single[code], n, single[code] / n if n else ""))
                for (a, b), count in sorted(pairs.items()):
                    pairs_out.writerow((p, scope, a, b, count, n, count / n if n else ""))
                union, occurrences = n - h[()], sum(single.values())
                summary["reason_scopes"][p][scope] = {"no_reason_positions": h[()], "union_positions": union,
                    "multiple_reason_positions": sum(v for k, v in h.items() if len(k) > 1), "reason_occurrences": occurrences,
                    "occurrences_minus_union": occurrences - union, "reason_counts": {k: single[k] for k in sorted(catalog)}}
                summary["combinations"][p][scope] = [{"reason_codes": list(k), "positions": v} for k, v in sorted(h.items())]
        cols = ("partition",) + METRICS + ("coverage_rate", "order_qualification_status", "final_scoreability_status")
        cov_out = writer(stack, output / "coverage_summary.csv", cols)
        for p in PARTITIONS:
            cov_out.writerow((p, *(summary["partitions"][p][k] if summary["partitions"][p][k] is not None else "" for k in cols[1:])))
    write_json(output / "summary.json", summary)
    return summary


def main():
    """读取命令行的运行编号，核验上游文件指纹并运行边界测试，再生成候选覆盖统计和运行记录。无返回值。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    require(re.fullmatch(r"v2-candidate-coverage-[A-Za-z0-9-]+", args.run_id), "运行编号非法")
    out = ROOT / "第二阶段" / "预处理数据" / args.run_id
    out.mkdir(exist_ok=False)
    config_path = HERE / "candidate_coverage_config.json"
    config = load_json(config_path)
    require(config["rule_version"] == RULE_VERSION, "覆盖规则版本与配置不符")
    parent = ROOT / "第二阶段" / "预处理数据" / config["candidate_run_id"]
    parent_run = load_json(parent / "run.json")
    require(parent_run["run_id"] == config["candidate_run_id"], "候选运行编号与目录不符")
    audit_path = ROOT / "第二阶段" / "统计依据" / "全量属性编码与逐位置候选独立核对_2026-12-07.json"
    audit = load_json(audit_path)
    require(parent_run["status"] == audit["status"] == "PASS" and audit["production_run_id"] == config["candidate_run_id"], "候选来源未验收")
    require(fingerprint(parent / "run.json")["sha256"] == audit["production_run"]["sha256"], "候选运行记录指纹不符")
    target = Path(parent_run["inputs"]["targets"]["path"])
    candidate = parent / "target_candidates.csv"
    refs = [parent_run["inputs"]["targets"], next(x for x in parent_run["outputs"] if Path(x["path"]).name == candidate.name),
            audit["production_run"], fingerprint(audit_path)] + list(parent_run["protected_after"].values())
    refs = list({x["path"]: x for x in refs}.values())
    before = []
    for ref in refs:
        actual = fingerprint(ref["path"])
        require(actual["sha256"] == ref["sha256"], f"锁定输入变化: {ref['path']}")
        before.append(actual)
    snapshots = out / "snapshots"
    snapshots.mkdir()
    sources = [Path(__file__), config_path, HERE / "tests" / "test_candidate_coverage.py", HERE / "候选覆盖与原因重叠口径.md",
               HERE / "full_candidates.py", HERE / "common.py", HERE / "schema.py", HERE / "candidates.py", HERE / "video_library.py", HERE / "video_attributes.py"]
    source_fps = []
    for src in sources:
        shutil.copyfile(src, snapshots / src.name)
        source_fps.append(fingerprint(src))
    test_started = now()
    command = [sys.executable, "-X", "utf8", "-B", str(HERE / "tests" / "test_candidate_coverage.py")]
    tested = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    (out / "boundary.log").write_text(tested.stdout + tested.stderr, encoding="utf-8")
    boundary = {"started_at_beijing": test_started, "finished_at_beijing": now(), "command": command, "exit_code": tested.returncode,
                "log": fingerprint(out / "boundary.log")}
    write_json(out / "boundary.stage.json", boundary)
    require(tested.returncode == 0, "覆盖边界核验失败，未执行全量")
    full_started = now()
    write_json(out / "started.json", {"full_started_at_beijing": full_started, "protected_before": before, "sources": source_fps})
    result = build(target, candidate, out, expected=config["expected_original_targets"])
    after = [fingerprint(x["path"]) for x in before]
    require(all(a["sha256"] == b["sha256"] for a, b in zip(before, after)), "处理前后保护文件变化")
    require(all(fingerprint(x["path"])["sha256"] == x["sha256"] for x in source_fps), "运行期间代码/配置变化")
    outputs = [fingerprint(out / name) for name in ("position_assessment.csv", "coverage_summary.csv", "reason_counts.csv", "reason_combinations.csv", "reason_pairs.csv", "summary.json")]
    record = {"status": "PASS", "run_id": args.run_id, "rule_version": RULE_VERSION, "full_started_at_beijing": full_started,
        "finished_at_beijing": now(), "boundary": boundary, "sources": source_fps, "protected_before": before, "protected_after": after,
        "candidate_run_id": config["candidate_run_id"], "upstream_run_id": "v2-2026-12-06-standalone", "official_library_id": "v2-video-library-2026-12-07-01",
        "original_registry": fingerprint(target), "candidate_positions": fingerprint(candidate), "parent_run": fingerprint(parent / "run.json"),
        "parent_audit": fingerprint(audit_path), "config": fingerprint(config_path), "outputs": outputs, "result": result,
        "candidate_legality_changed": False, "original_target_registry_rewritten": False, "official_library_replaced": False,
        "final_scoreability_calculated": False, "complete_session_qualification_calculated": False, "full_order_qualification_calculated": False,
        "code_commit": None, "version_basis": "当前代码/测试/配置/口径快照及SHA，不冒称完整Git提交", "git_committed_by_this_task": False,
        "limits": ["计数单位均为原目标位置，不是人数。原因可重叠；精确组合互斥且包含无原因集合。",
            "candidate域只含候选阻断原因及已知空池；upstream域为已知合并/排除去向；position域是二者并集。",
            "推荐日期未知按timestamp_status计，不以target_legal为空替代；原date差异仅诊断。",
            "known_order_issue只表示已有同时间不同视频冲突标记；完整顺序资格及最终可评分待计算，其余位置不冒称顺序已定。",
            "本轮未逐原目标展开training_fates；需要时须经代表位置关联，不能把缺fate一律当低频。候选不随低频、当前观看比或会话资格改变。"]}
    write_json(out / "run.json", record)
    print(packed({"status": "PASS", "run_id": args.run_id, "partitions": result["partitions"], "reason_scopes": result["reason_scopes"]}), flush=True)


if __name__ == "__main__":
    main()
