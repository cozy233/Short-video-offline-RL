"""Check boundaries first, then reproduce attributes/codes and all target positions."""
from __future__ import annotations
import argparse
from collections import Counter
from contextlib import ExitStack
import csv
import hashlib
from itertools import zip_longest
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from common import HERE, ROOT, fingerprint, load_json, now, require, write_json
from candidates import CandidatePool
from schema import RAW_COLUMNS, TRACE
from video_library import normalize_video_id
import video_attributes
import video_library

TARGET_COLUMNS = ("source_id", "data_row_1based", "user_id", "user_id_normalized", "video_id", "video_id_normalized",
                  "timestamp", "timestamp_exact", "user_hash_bucket", "fixed_user_group", "target_partition")
POSITION_COLUMNS = TARGET_COLUMNS + (
    "date", "time", "representative_position", "merge_reason", "exclusion_reasons", "trace_retained",
    "recommendation_date", "timestamp_status", "candidate_count", "target_in_library", "target_action_index",
    "target_query_index", "target_legal", "target_upload_dt", "candidate_reasons_json", "position_problem_codes_json",
    "source_date_matches_recommendation_date", "source_time_date_matches_recommendation_date", "pool_empty")
SET_COLUMNS = ("recommendation_date", "candidate_count", "video_ids_json", "action_indices_json", "query_indices_json", "candidate_set_sha256")
PARTITIONS = ("train", "validation", "test")
ATTRIBUTE_FILES = ("video_attributes_all.csv", "training_video_attributes.csv", "content_tag_mapping.csv", "attribute_issues.csv")


def packed(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def flag(value):
    return "" if value is None else int(value)


def reader(stack, path, columns):
    stream = stack.enter_context(Path(path).open(encoding="utf-8-sig", newline="", buffering=1024 * 1024))
    result = csv.reader(stream, strict=True)
    require(tuple(next(result)) == tuple(columns), f"输入表头异常: {path}")
    return result


def writer(stack, path, columns):
    stream = stack.enter_context(Path(path).open("x", encoding="utf-8", newline="", buffering=1024 * 1024))
    result = csv.writer(stream, lineterminator="\n")
    result.writerow(columns)
    return result


def build_positions(raw_path, targets_path, trace_path, pool, output_folder, expected=None):
    output = Path(output_folder)
    require(output.is_dir() and not (output / "target_candidates.csv").exists()
            and not (output / "candidate_sets.csv").exists(), "逐位置输出已存在，拒绝覆盖")
    measures = ("original_positions", "candidate_legal", "candidate_illegal", "candidate_unknown", "merged_positions",
                "excluded_positions", "empty_pool_positions", "multiple_problem_positions", "source_date_mismatch_positions")
    counts = {part: Counter({name: 0 for name in measures}) for part in PARTITIONS}
    reasons = {part: Counter() for part in PARTITIONS}
    problems = {part: Counter() for part in PARTITIONS}
    observed_sets = {}
    raw_count = target_count = previous_target_position = 0
    sentinel = object()
    with ExitStack() as stack:
        raws = reader(stack, raw_path, RAW_COLUMNS)
        traces = reader(stack, trace_path, TRACE)
        targets = reader(stack, targets_path, TARGET_COLUMNS)
        target = next(targets, None)
        result = writer(stack, output / "target_candidates.csv", POSITION_COLUMNS)
        # The loop consumes all source/trace rows, including non-target tails.
        for raw_count, (raw, trace) in enumerate(zip_longest(raws, traces, fillvalue=sentinel), 1):
            require(raw is not sentinel and trace is not sentinel, "原始交互与trace长度不同")
            require(len(raw) == len(RAW_COLUMNS) and len(trace) == len(TRACE), "原始交互/trace列数异常")
            tr = dict(zip(TRACE, trace))
            require(tr["source_id"] == "F1" and tr["data_row_1based"] == str(raw_count), "trace原位置不连续")
            require(normalize_video_id(raw[0]) == tr["user_id_normalized"]
                    and normalize_video_id(raw[1]) == tr["video_id_normalized"] and raw[5] == tr["date"], "原始交互与trace身份/日期不符")
            require(tr["target_partition"] in (*PARTITIONS, ""), "未知原目标分区")
            if not tr["target_partition"]:
                require(target is None or int(target[1]) > raw_count, "原目标未在trace原归属中出现")
                continue
            require(target is not None and len(target) == len(TARGET_COLUMNS), "原目标不足或列数异常")
            original = dict(zip(TARGET_COLUMNS, target))
            position = int(original["data_row_1based"])
            require(position == raw_count and position > previous_target_position, "原目标位置不是唯一有序源子序列")
            for name in ("source_id", "data_row_1based", "user_id_normalized", "video_id_normalized", "timestamp_exact", "fixed_user_group", "target_partition"):
                require(original[name] == tr[name], f"原目标与trace字段不符: {position}/{name}")
            require(original["user_id"] == raw[0] and original["video_id"] == raw[1] and original["timestamp"] == raw[6], "原目标原值与F1不符")
            source = {**original, "date": raw[5], "time": raw[4], "representative_position": tr["representative_position"],
                      "merge_reason": tr["merge_reason"], "exclusion_reasons": tr["exclusion_reasons"], "trace_retained": tr["retained"]}
            assessment = pool.assess_target(original["timestamp"], original["video_id"],
                                            partition=original["target_partition"], source_record=source)
            day, candidate_count = assessment["recommendation_date"], assessment["candidate_count"]
            if day is not None and day not in observed_sets:
                observed_sets[day] = pool.at(original["timestamp"])
            issue_codes = list(assessment["reasons"])
            if tr["merge_reason"]:
                issue_codes.append("TRACE_MERGED:" + tr["merge_reason"])
            issue_codes.extend("TRACE_EXCLUDED:" + code for code in tr["exclusion_reasons"].split("|") if code)
            if candidate_count == 0:
                issue_codes.append("EMPTY_CANDIDATE_POOL")
            issue_codes = tuple(dict.fromkeys(issue_codes))
            action, diag = assessment["target_action_index"], assessment["diagnostics"]
            result.writerow((*target, raw[5], raw[4], tr["representative_position"], tr["merge_reason"], tr["exclusion_reasons"], tr["retained"],
                             day or "", assessment["timestamp_status"], "" if candidate_count is None else candidate_count,
                             flag(assessment["target_in_library"]), "" if action is None else action, "" if action is None else action + 1,
                             flag(assessment["target_legal"]), assessment["target_upload_dt"] or "", packed(assessment["reasons"]), packed(issue_codes),
                             flag(diag["source_date_matches_recommendation_date"]), flag(diag["source_time_date_matches_recommendation_date"]),
                             "" if candidate_count is None else int(candidate_count == 0)))
            part = original["target_partition"]
            row_counts = counts[part]
            row_counts["original_positions"] += 1
            label = "candidate_unknown" if assessment["target_legal"] is None else "candidate_legal" if assessment["target_legal"] else "candidate_illegal"
            row_counts[label] += 1
            row_counts["merged_positions"] += bool(tr["merge_reason"])
            row_counts["excluded_positions"] += bool(tr["exclusion_reasons"])
            row_counts["empty_pool_positions"] += candidate_count == 0
            row_counts["multiple_problem_positions"] += len(issue_codes) > 1
            row_counts["source_date_mismatch_positions"] += diag["source_date_matches_recommendation_date"] is False
            reasons[part].update(assessment["reasons"])
            problems[part].update(issue_codes)
            target_count += 1
            previous_target_position = position
            target = next(targets, None)
            if target_count % 250_000 == 0:
                print(f"positions: {target_count:,} original targets; {raw_count:,} source rows", flush=True)
        require(target is None and next(targets, None) is None, "原目标尾部未处理")
        if expected:
            require(raw_count == expected["raw_records"], "原始全量行数不符")
            require({p: counts[p]["original_positions"] for p in PARTITIONS} == expected["partitions"], "原目标分母改变")
        sets = writer(stack, output / "candidate_sets.csv", SET_COLUMNS)
        for day, snapshot in sorted(observed_sets.items()):
            vectors = [snapshot.video_ids, snapshot.action_indices, snapshot.query_indices]
            sets.writerow((day, snapshot.count, *(packed(x) for x in vectors), hashlib.sha256(packed(vectors).encode()).hexdigest()))
    return {"raw_records": raw_count, "target_records": target_count,
            "partitions": {p: dict(counts[p]) for p in PARTITIONS}, "reason_counts": {p: dict(reasons[p]) for p in PARTITIONS},
            "problem_counts": {p: dict(problems[p]) for p in PARTITIONS}, "candidate_days": len(observed_sets),
            "frozen_M": pool.M, "candidate_legality_is_final_scoreability": False,
            "merged_or_excluded_positions_removed": False}


def run_boundaries(output):
    started, results = now(), []
    for number, name in enumerate(("test_video_attributes.py", "test_video_library.py", "test_candidates.py", "test_full_candidates.py"), 1):
        command = [sys.executable, "-X", "utf8", "-B", str(HERE / "tests" / name)]
        before = now()
        completed = subprocess.run(command, cwd=ROOT, text=True, encoding="utf-8", capture_output=True)
        log = output / f"boundary_{number:02d}.log"
        log.write_text(completed.stdout + completed.stderr, encoding="utf-8")
        result = {"command": command, "started_at_beijing": before, "finished_at_beijing": now(),
                  "exit_code": completed.returncode, "test_code": fingerprint(HERE / "tests" / name),
                  "log": fingerprint(log), "tests": None}
        match = re.search(r"Ran (\d+) tests?", completed.stderr)
        if match:
            result["tests"] = int(match[1])
        results.append(result)
        print(f"boundary {name}: exit {completed.returncode}", flush=True)
        if completed.returncode:
            write_json(output / "boundary.stage.json", {"status": "FAIL", "started_at_beijing": started,
                                                       "finished_at_beijing": now(), "test_results": results})
            raise ValueError(f"边界检查未通过，禁止执行全量: {name}; see {log}")
    record = {"status": "PASS", "started_at_beijing": started, "finished_at_beijing": now(), "test_results": results,
              "full_processing_started": False, "cleanup_performed": False}
    write_json(output / "boundary.stage.json", record)
    return record


def checked_reference(reference):
    current = fingerprint(reference["path"])
    require(current["sha256"] == reference["sha256"], f"指纹不符: {reference['path']}")
    return current


def compare_reproduction(folder, names, references):
    files = []
    for name in names:
        actual = fingerprint(folder / name)
        require(actual["sha256"] == references[name]["sha256"], f"重生成与既有验收不一致: {name}")
        files.append({"filename": name, "actual": actual, "accepted_reference": references[name], "byte_identical": True})
    return files


def dependencies(config, pool):
    library_run = load_json(pool.provenance["production_run"]["path"])
    require(library_run["upstream_run_id"] == config["upstream_run_id"]
            and library_run["attribute_run_id"] == config["attribute_run_id"]
            and pool.library_id == config["library_id"], "上游/属性/冻结库版本不符")
    upstream_audit = load_json(checked_reference(library_run["upstream_audit"])["path"])
    require(upstream_audit["status"] == "PASS" and upstream_audit["standalone_v2_run"] == config["upstream_run_id"], "上游独立核对不符")
    upstream = ROOT / "第二阶段/预处理数据" / config["upstream_run_id"]
    refs, stages = {}, {}
    def add(item):
        path = str(Path(item["path"]).resolve())
        require(path not in refs or refs[path]["sha256"] == item["sha256"], "同输入有冲突版本")
        refs[path] = item
    for name, declared in upstream_audit["stages"].items():
        record_path = upstream / f"{name}.stage.json"
        actual = fingerprint(record_path)
        require(actual["sha256"] == declared["record_sha256"], f"上游阶段变化: {name}")
        record = load_json(record_path)
        require(record["status"] == "PASS" and record["run_id"] == config["upstream_run_id"], "上游阶段状态不符")
        add(actual)
        stages[name] = record
        for item in record["outputs"]:
            add(item)
    attr_run = load_json(checked_reference(pool.provenance["attribute_run"])["path"])
    attribute_outputs = {Path(item["path"]).name: item for item in attr_run["outputs"]}
    library_manifest = load_json(pool.provenance["frozen_manifest"]["path"])
    encoding_outputs = {Path(item["path"]).name: item for item in library_manifest["data_outputs"]}
    meta_keys = ("registration", "frozen_manifest", "production_run", "attribute_run")
    for item in [*attr_run["outputs"], *library_manifest["data_outputs"], *[pool.provenance[k] for k in meta_keys]]:
        add(item)
    inputs = {"raw": upstream_audit["input_fingerprints"]["raw"], "targets": upstream_audit["input_fingerprints"]["targets"],
              "trace": next(item for item in stages["clean"]["outputs"] if Path(item["path"]).name == "trace.csv")}
    for key in ("filtered_train", "category", "daily"):
        inputs[key] = attr_run["inputs"][key]
    for item in inputs.values():
        add(item)
    add(library_run["upstream_audit"])
    accepted = load_json(ROOT / "版本记录/统一合法候选规则实现_2026-12-07.json")
    require(accepted["boundary_tests"]["status"] == "PASS", "共用候选规则未通过边界")
    for item in accepted["code_tests_and_rule_description"]:
        checked_reference(item)
    return inputs, refs, attribute_outputs, encoding_outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "full_candidates_config.json")
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    require(re.fullmatch(r"v2-full-candidates-[A-Za-z0-9_-]{1,70}", args.run_id), "run-id格式异常")
    output = ROOT / "第二阶段/预处理数据" / args.run_id
    require(not output.exists(), "运行已存在，禁止覆盖或清理")
    config = load_json(args.config)
    output.mkdir()
    saved = output / "snapshots"
    saved.mkdir()
    code_names = ("full_candidates.py", "video_attributes.py", "video_library.py", "candidates.py", "common.py", "schema.py",
                  "tests/test_video_attributes.py", "tests/test_video_library.py", "tests/test_candidates.py", "tests/test_full_candidates.py",
                  "全量候选处理口径说明.md")
    code = []
    for name in code_names:
        path = HERE / name
        dest = saved / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)
        code.append(fingerprint(path))
    shutil.copyfile(args.config, saved / "config.json")
    started = now()
    boundary = run_boundaries(output)
    pool = CandidatePool.from_frozen()
    inputs, references, attribute_outputs, encoding_outputs = dependencies(config, pool)
    protected_before = {}
    for path, reference in references.items():
        print(f"protect before: {Path(path).name}", flush=True)
        protected_before[path] = checked_reference(reference)
    full_started = now()
    run = {"run_id": args.run_id, "rule_version": config["rule_version"], "started_at_beijing": started,
           "full_started_at_beijing": full_started, "boundary_record": fingerprint(output / "boundary.stage.json"),
           "config": fingerprint(args.config), "code_and_tests": code, "inputs": inputs,
           "protected_before": protected_before, "candidate_provenance": pool.provenance,
           "code_commit": None, "version_basis": "代码/测试/配置快照及SHA；已有脏工作区，不冒称完整Git提交"}
    require(boundary["finished_at_beijing"] <= full_started, "边界未先于全量完成")
    write_json(output / "started.json", run)
    stages = {}
    for name in ("attributes", "encodings"):
        stage_start = now()
        folder = output / name
        folder.mkdir()
        print(f"{name}: start {stage_start}", flush=True)
        if name == "attributes":
            result = video_attributes.build(inputs["category"]["path"], inputs["daily"]["path"], inputs["filtered_train"]["path"], folder, config["expected_training"])
            comparisons = compare_reproduction(folder, ATTRIBUTE_FILES, attribute_outputs)
        else:
            result = video_library.build(inputs["filtered_train"]["path"], output / "attributes/training_video_attributes.csv", folder, config["expected_training"])
            comparisons = compare_reproduction(folder, video_library.DATA_FILES, encoding_outputs)
        record = {"status": "PASS", "started_at_beijing": stage_start, "finished_at_beijing": now(),
                  "result": result, "byte_comparisons": comparisons}
        write_json(output / f"{name}.stage.json", record)
        stages[name] = fingerprint(output / f"{name}.stage.json")
        print(f"{name}: PASS", flush=True)
    stage_start = now()
    print(f"positions: start {stage_start}", flush=True)
    result = build_positions(inputs["raw"]["path"], inputs["targets"]["path"], inputs["trace"]["path"], pool, output,
                             {"raw_records": config["expected_raw_records"], "partitions": config["expected_original_targets"]})
    position_outputs = [fingerprint(output / name) for name in ("target_candidates.csv", "candidate_sets.csv")]
    write_json(output / "positions.stage.json", {"status": "PASS", "started_at_beijing": stage_start,
                                                 "finished_at_beijing": now(), "result": result, "outputs": position_outputs})
    stages["positions"] = fingerprint(output / "positions.stage.json")
    protected_after = {}
    for path, reference in protected_before.items():
        print(f"protect after: {Path(path).name}", flush=True)
        protected_after[path] = checked_reference(reference)
    for item in code + [run["config"]]:
        require(fingerprint(item["path"])["sha256"] == item["sha256"], "执行期间代码/测试/配置变化")
    data_outputs = [*position_outputs,
                    *[fingerprint(output / "attributes" / name) for name in ATTRIBUTE_FILES],
                    *[fingerprint(output / "encodings" / name) for name in video_library.DATA_FILES]]
    run.update(status="PASS", finished_at_beijing=now(), protected_after=protected_after, stages=stages,
               result=result, outputs=data_outputs, official_library_replaced=False,
               original_target_registry_rewritten=False, upstream_files_modified=False,
               candidate_legality_is_final_scoreability=False, model_training_run=False,
               git_committed_by_this_task=False)
    write_json(output / "run.json", run)
    print(packed({"status": "PASS", "run_id": args.run_id, "result": result}), flush=True)


if __name__ == "__main__":
    main()
