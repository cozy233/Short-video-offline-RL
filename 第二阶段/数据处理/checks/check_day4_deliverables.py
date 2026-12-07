"""Verify six Day-4 delivery groups without rebuilding or rewriting prior runs."""
from collections import Counter
import csv
from datetime import date
from decimal import Decimal
from pathlib import Path
import sys

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from common import ROOT, fingerprint, load_json, now, require, write_json

DATA = ROOT / "第二阶段/预处理数据"
EVIDENCE = ROOT / "第二阶段/统计依据"
VERSIONS = ROOT / "版本记录"


def table(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, strict=True))


def main():
    output = EVIDENCE / "第4天交付物与运行指纹核对_2026-12-07.json"
    require(not output.exists(), "验收证据已存在，拒绝覆盖")
    started = now()
    attr = load_json(DATA / "v2-video-attributes-2026-12-06-01/run.json")
    library = load_json(DATA / "v2-video-library-2026-12-07-01/run.json")
    frozen = load_json(VERSIONS / "训练视频库与编码冻结_2026-12-07.json")
    rule = load_json(VERSIONS / "统一合法候选规则实现_2026-12-07.json")
    full = load_json(DATA / "v2-full-candidates-2026-12-07-01/run.json")
    coverage = load_json(DATA / "v2-candidate-coverage-2026-12-07-01/run.json")
    semantic = load_json(EVIDENCE / "语义表征向量来源核查_2026-12-06.json")
    checks = {name: load_json(EVIDENCE / name) for name in (
        "视频属性与训练关联独立核对_2026-12-06.json", "训练视频库与编码独立核对_2026-12-07.json",
        "训练视频库重复执行核对_2026-12-07.json", "统一合法候选规则核对_2026-12-07-final.json",
        "全量属性编码与逐位置候选独立核对_2026-12-07.json", "原目标候选覆盖与原因重叠独立核对_2026-12-07.json")}
    require(all(x["status"] == "PASS" for x in (attr, library, full, coverage, *checks.values())), "有上游生产或独立检查未通过")
    require(frozen["status"] == "FROZEN_AND_VERIFIED" and frozen["M"] == 7261, "正式冻结身份异常")
    require(semantic["status"] == "AUDIT_COMPLETED_SEMANTIC_SOURCE_UNRESOLVED"
            and semantic["semantic_feature_completed"] is False
            and semantic["first_version_uses_precomputed_semantic_vector"] is False, "语义未解决状态被改写")
    # Collect only immutable execution/evidence references; reports are finalized later.
    expected = {}
    def collect(value):
        if isinstance(value, dict):
            if isinstance(value.get("path"), str) and isinstance(value.get("sha256"), str):
                path = Path(value["path"]).resolve().as_posix()
                require(path not in expected or expected[path] == value["sha256"], f"同文件存在混用版本: {path}")
                expected[path] = value["sha256"]
            for child in value.values():
                collect(child)
        elif isinstance(value, (list, tuple)):
            for child in value:
                collect(child)
    for record in (attr, library, frozen, rule, full, coverage):
        collect(record)
    # Attribute full-run references cover historical paths too; exact replays stay separate.
    current = []
    for number, (path, digest) in enumerate(sorted(expected.items()), 1):
        actual = fingerprint(path)
        require(actual["sha256"] == digest, f"既有记录与当前SHA不一致: {path}")
        current.append(actual)
        if number % 30 == 0:
            print(f"day4 fingerprints: {number}/{len(expected)}", flush=True)
    extra_paths = [EVIDENCE / name for name in checks] + [EVIDENCE / "语义表征向量来源核查_2026-12-06.json",
        VERSIONS / "原目标候选覆盖与原因重叠_2026-12-07.json", VERSIONS / "全量属性编码与逐位置候选运行_2026-12-07.json",
        CODE / "视频属性字段说明.md", CODE / "视频库与编码字段说明.md", CODE / "统一合法候选规则说明.md",
        CODE / "候选覆盖与原因重叠口径.md", Path(__file__)]
    existing = {x["path"] for x in current}
    current.extend(fingerprint(path) for path in extra_paths if path.resolve().as_posix() not in existing)
    attrs = table(DATA / "v2-video-attributes-2026-12-06-01/training_video_attributes.csv")
    by_video = {x["video_id"]: x for x in attrs}
    require(len(attrs) == len(by_video) == 7261, "训练属性不为每视频唯一一条")
    require(sum(int(x["training_record_count"]) for x in attrs) == 6496786, "训练关联记录数改变")
    unavailable = 0
    for row in attrs:
        require(row["category_source_rows_json"] and row["daily_source_rows_json"], "属性缺来源字段")
        require(row["content_length_usable"] in ("0", "1"), "长度可用标记非法")
        if row["content_length_usable"] == "1":
            require(Decimal(row["content_length_ms"]) > 0
                    and Decimal(row["content_length_ms"]) / 1000 == Decimal(row["content_length_seconds"])
                    and row["content_length_is_placeholder"] == "0", "毫秒转秒或真实长度标记异常")
        else:
            unavailable += 1
            require(row["content_length_is_placeholder"] == "1" and Decimal(row["content_length_seconds"]) == 0
                    and row["content_length_status"] and row["attribute_issue_codes_json"] != "[]", "缺长度0占位缺原因/标记")
        require(row["upload_dt_usable"] == "1", "真实库出现未登记上传日期问题")
        date.fromisoformat(row["upload_dt"])
    require(unavailable == 219, "长度不可用量与已验收结果不同")
    rows = table(DATA / "v2-video-library-2026-12-07-01/video_library.csv")
    require(len(rows) == 7261 and {x["video_id"] for x in rows} == set(by_video), "冻结成员与属性来源不一致")
    require([int(x["video_id"]) for x in rows] == sorted(int(x["video_id"]) for x in rows), "原ID未数值排序")
    for j, row in enumerate(rows):
        require(int(row["action_index"]) == j and int(row["query_index"]) == j + 1, "动作/查询非一一连续")
        for field in ("upload_dt", "upload_dt_usable", "content_length_seconds", "content_length_usable"):
            require(row[field] == by_video[row["video_id"]][field], "属性与冻结库不一致")
    require(rows[0]["video_id"] == "0" and rows[0]["action_index"] == "0" and rows[0]["query_index"] == "1", "真实ID0被当PAD")
    queries = table(DATA / "v2-video-library-2026-12-07-01/query_to_video.csv")
    special = {x["token_type"]: x for x in queries if x["token_type"] != "VIDEO"}
    require(len(queries) == 7263 and set(special) == {"PAD", "UNK"}
            and special["PAD"]["query_index"] == "0" and special["UNK"]["query_index"] == "7262"
            and all(x["video_id"] == x["action_index"] == "" for x in special.values()), "PAD/UNK错误进入正式动作")
    require(rule["shared_partitions"] == ["train", "validation", "test"], "三分区未共用候选")
    require(checks["统一合法候选规则核对_2026-12-07-final.json"]["upload_boundary_scenarios"] == 384, "候选边界证据范围不同")
    c = coverage["result"]
    denominators = {"train": 6998305, "validation": 137817, "test": 235846}
    for p, n in denominators.items():
        require(c["partitions"][p]["original_positions"] == n, "原分母改变")
        for scope in ("candidate", "upstream", "position"):
            require(sum(x["positions"] for x in c["combinations"][p][scope]) == n, "组合合计不能还原原分母")
    require(c["final_scoreability"] is None and c["full_order_qualification"] is None and c["user_coverage"] is None, "待计算结果被填0")
    for item in current:
        latest = Path(item["path"]).stat()
        require(latest.st_size == item["size_bytes"] and latest.st_mtime_ns == item["mtime_ns"], "验收期间保护文件变化")
    record = {"status": "PASS", "scope": "six_requested_day4_deliverables", "planned_day": 4, "planned_date": "2026-12-03",
        "started_at_beijing": started, "finished_at_beijing": now(), "production_dates": ["2026-12-06", "2026-12-07"],
        "source_upstream_run_id": "v2-2026-12-06-standalone", "frozen_library_id": frozen["run_id"], "M": 7261,
        "training_records": 6496786, "training_attribute_rows": 7261, "source_attribute_rows": attr["result"]["source_videos"],
        "length_unavailable_videos_retained": unavailable, "missing_length_denominator": 7261,
        "fixed_attribute_assumptions": attr["result"]["fixed_attribute_assumptions"], "training_video_quality": attr["result"]["training_video_quality"],
        "encoding": {"actions": [0, 7260], "real_queries": [1, 7261], "PAD_query": 0, "UNK_query": 7262, "category_dimensions": 32, "PAD_UNK_are_actions": False},
        "candidate_boundary_scenarios": 384, "shared_partitions": rule["shared_partitions"], "candidate_days": full["result"]["candidate_days"],
        "coverage": c, "original_denominators": denominators, "six_deliverable_checks": {name: "PASS" for name in (
            "video_features_and_code", "frozen_library", "encoding_maps", "candidate_rules_and_code", "coverage_details_and_summary", "report_and_execution_records")},
        "verified_files": current, "verified_file_count": len(current), "total_verified_bytes": sum(x["size_bytes"] for x in current),
        "existing_independent_checks": {name: {"status": check["status"], "record": fingerprint(EVIDENCE / name)} for name, check in checks.items()},
        "original_production_runs": [{"run_id": x["run_id"], "started_at_beijing": x.get("started_at_beijing", x.get("full_started_at_beijing")),
                                      "finished_at_beijing": x["finished_at_beijing"], "status": x["status"]} for x in (attr, library, full, coverage)],
        "semantic_vectors": {"status": "UNRESOLVED_SOURCE", "source_audit_completed": True, "feature_completed": False,
                             "first_version_included": False, "message": semantic["conclusion"], "audit": fingerprint(EVIDENCE / "语义表征向量来源核查_2026-12-06.json")},
        "ID_embedding": {"status": "NOT_TRAINED", "dimension": None}, "later_results": {"final_order_qualification": None,
            "final_scoreability": None, "user_coverage": None, "complete_sessions": None, "user_features": None, "model_training": None},
        "completion_registration": "Six existing data/code/report groups verified; final daily delivery entry and documentation registry are synchronized separately.",
        "reran_preprocessing_or_models": False, "rewrote_upstream_or_frozen_mapping": False, "git_committed_by_this_task": False,
        "verifier": fingerprint(__file__), "code_commit": None,
        "limits": ["Current SHA values were recomputed, and small attribute/encoding tables were checked; accepted full-row independent audits were reused without regenerating the large datasets.",
                   "30 tests preceded the full attribute/code/candidate run, and a separate seven tests preceded reason aggregation; these are not one joint 37-test execution.",
                   "Semantic audit completion is not semantic feature completion. Later final scoring, complete sessions and model stages remain pending.",
                   "Old run dates, statuses and fingerprints were not replaced with this acceptance date; no Git version was created."]}
    write_json(output, record)
    print(f"PASS six groups; {len(current)} files hashed; evidence={output}", flush=True)


if __name__ == "__main__":
    main()
