"""Audit final day-4 registration, current document bytes and accepted evidence.

Reuses the freshly measured 101-file data fingerprints and previous full-row
audits. Rehashes small evidence/code/documents, not old large datasets.
"""
import argparse
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re
import sys
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[3]
DATA_EVIDENCE = ROOT / "第二阶段/统计依据/第4天交付物与运行指纹核对_2026-12-07.json"
REGISTRATION = ROOT / "版本记录/第4天验收登记_2026-12-07.json"
INDEX = ROOT / "第二阶段/第4天交付与验收_2026-12-07.md"
REPORT = ROOT / "第二阶段/数据统计分析报告.md"
PLAN = ROOT / "第二阶段/第二周每日任务计划_2026-12-05.md"
DENOMINATORS = {"train": 6998305, "validation": 137817, "test": 235846}
SIX = {"video_features_and_code", "frozen_library", "encoding_maps", "candidate_rules_and_code",
       "coverage_details_and_summary", "report_and_execution_records"}
SMALL_LIMIT = 4 * 1024 * 1024


def require(condition, message):
    if not condition:
        raise ValueError(message)


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def fingerprint(path):
    path = Path(path)
    before = path.stat()
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    after = path.stat()
    require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns), f"File changed: {path}")
    return {"path": path.resolve().as_posix(), "sha256": digest, "size_bytes": after.st_size, "mtime_ns": after.st_mtime_ns}


def verified(reference):
    actual = fingerprint(reference["path"])
    require(actual["sha256"] == reference["sha256"], f"Small evidence/document SHA differs: {reference['path']}")
    return actual


def text(path):
    return Path(path).read_text(encoding="utf-8-sig")


def day4_fragment(path, content):
    if path == INDEX:
        return content
    if path == REPORT and "## 二十六、" in content:
        return content.split("## 二十六、", 1)[1]
    lines, keep = content.splitlines(), set()
    for number, line in enumerate(lines):
        # Earlier first-stage drafts also had a distinct "day 4". Inspect the
        # new six-delivery handoff text, not historical draft/source links.
        if "六类" in line or "第4天交付" in line:
            keep.update(range(max(0, number - 1), min(len(lines), number + 2)))
    return "\n".join(lines[number] for number in sorted(keep))


def verify_links(path, content, planned_evidence):
    checked, planned = [], []
    for _, target in re.findall(r"\[([^\]\n]*)\]\(([^)\n]+)\)", content):
        target = unquote(target.strip().strip("<>"))
        if re.match(r"^(https?|mailto|plugin|app):", target) or target.startswith("#"):
            continue
        target = re.sub(r":\d+$", "", target.split("#", 1)[0])
        if re.match(r"^/[A-Za-z]:/", target):
            target = target[1:]
        linked = Path(target)
        if not linked.is_absolute():
            linked = path.parent / linked
        linked = linked.resolve()
        if linked == planned_evidence.resolve() and not linked.exists():
            planned.append(linked.as_posix())
        else:
            require(linked.exists(), f"Broken current delivery link: {path} -> {target}")
            checked.append(linked.as_posix())
    return {"checked_links": checked, "self_evidence_forward_links": planned}


def check_canonical_index(content, coverage):
    compact = re.sub(r"\s+", "", content).replace(",", "")
    require("第4天已完成" in compact and "2026-12-03" in content and "2026-12-07" in content,
            "Index does not distinguish planned and actual completion")
    require("M=7261" in compact and "PAD查询0" in compact and "UNK查询7262" in compact
            and "类别32位" in compact, "Index encoding/library values differ")
    for part, label in (("train", "训练"), ("validation", "验证"), ("test", "测试")):
        values = coverage["partitions"][part]
        percent = f"{Decimal(values['covered_positions']) / Decimal(DENOMINATORS[part]) * 100:.4f}%"
        row = f"|{label}|{DENOMINATORS[part]}|{values['covered_positions']}|{percent}|"
        require(row in compact, f"Index original coverage row differs: {part}")
    require("阈值尚未选定" not in content and "h_sparse" in content and "12" in content,
            "Index lost the existing h_sparse registration")
    for marker in ("来源未明确", "语义表征仍", "尚未训练", "not_assessed", "未提交Git"):
        require(marker in content, f"Index pending/version boundary missing: {marker}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=ROOT / "第二阶段/统计依据/第4天交付文档与口径独立核对_2026-12-07.json")
    args = parser.parse_args()
    require(not args.evidence.exists(), f"Refuse to overwrite evidence: {args.evidence}")
    started = now()
    registration, data = load_json(REGISTRATION), load_json(DATA_EVIDENCE)
    require(registration["record_kind"] == "day4_delivery_acceptance" and registration["day"] == 4
            and registration["completed"] is True and registration["completion_scope"] == "six_requested_deliverables"
            and registration["status"] == "COMPLETED_WITH_REGISTERED_OPEN_ITEMS", "Daily completion scope differs")
    require(registration["planned_date"] == "2026-12-03" and registration["actual_acceptance_date"] == "2026-12-07",
            "Planned and actual acceptance dates were mixed")
    require(data["status"] == "PASS" and set(data["six_deliverable_checks"]) == SIX
            and all(value == "PASS" for value in data["six_deliverable_checks"].values())
            and registration["six_deliverable_checks"] == data["six_deliverable_checks"], "Six delivery results differ")
    data_fp = verified(registration["data_verification"])
    require(Path(data_fp["path"]).resolve() == DATA_EVIDENCE.resolve(), "Data acceptance record differs")
    measured = data["verified_files"]
    require(len(measured) == data["verified_file_count"] == registration["verified_file_count"] == 101
            and len({Path(item["path"]).resolve() for item in measured}) == 101, "Measured-file inventory differs")
    require(sum(item["size_bytes"] for item in measured) == data["total_verified_bytes"]
            == registration["total_verified_bytes"] == 18074224556, "Measured byte total differs")
    rehashed, reused_large = [], []
    for item in measured:
        path = Path(item["path"])
        current = path.stat()
        require(current.st_size == item["size_bytes"], f"Measured file size changed: {path}")
        if current.st_size <= SMALL_LIMIT and path.suffix.lower() in {".json", ".py", ".md", ".log"}:
            rehashed.append(verified(item))
        else:
            require(current.st_mtime_ns == item["mtime_ns"], f"Measured data changed after fresh SHA verification: {path}")
            reused_large.append(item)
    for name, item in data["existing_independent_checks"].items():
        verified(item["record"])
        require(item["status"] == load_json(item["record"]["path"])["status"] == "PASS", f"Prior independent result differs: {name}")
    require(registration["M"] == data["M"] == registration["training_attribute_rows"] == 7261
            and registration["training_records"] == data["training_records"] == 6496786
            and registration["original_denominators"] == data["original_denominators"] == DENOMINATORS,
            "Frozen scale or original denominators differ")
    require(registration["encoding"] == data["encoding"] == {
        "actions": [0, 7260], "real_queries": [1, 7261], "PAD_query": 0, "UNK_query": 7262,
        "category_dimensions": 32, "PAD_UNK_are_actions": False}, "Encoding/namespace differs")
    coverage = load_json(ROOT / "第二阶段/预处理数据/v2-candidate-coverage-2026-12-07-01/summary.json")
    require(registration["coverage"] == data["coverage"] == coverage, "Coverage source JSON differs")
    require(registration["source_upstream_run_id"] == data["source_upstream_run_id"] == "v2-2026-12-06-standalone"
            and registration["official_library_id"] == data["frozen_library_id"] == "v2-video-library-2026-12-07-01",
            "Source or official library version differs")
    require(registration["fixed_attribute_assumptions"] == data["fixed_attribute_assumptions"], "Attribute assumptions differ")
    runs = registration["original_production_runs"]
    require(runs == data["original_production_runs"] and len(runs) == 4, "Original run inventory changed")
    for item in runs:
        run = load_json(ROOT / "第二阶段/预处理数据" / item["run_id"] / "run.json")
        actual_start = run.get("started_at_beijing", run.get("full_started_at_beijing"))
        require(item["started_at_beijing"] == actual_start and item["finished_at_beijing"] == run["finished_at_beijing"]
                and item["status"] == run["status"] == "PASS", "Old production date/status was rewritten")
    for flag in ("upstream_or_frozen_mapping_modified", "reran_preprocessing_or_models", "git_committed_by_this_task"):
        require(registration[flag] is False, f"Unexpected acceptance action: {flag}")
    require(registration["code_commit"] is None and data["code_commit"] is None, "New Git/code commit was invented")
    details = verify_documents_and_open_items(registration, data, coverage, args.evidence)
    result = {"status": "PASS", "started_at_beijing": started, "finished_at_beijing": now(),
        "registration": fingerprint(REGISTRATION), "data_verification": data_fp,
        "six_deliverable_checks": data["six_deliverable_checks"], "measured_file_count_reused": 101,
        "measured_bytes_reused": data["total_verified_bytes"], "current_small_evidence_rehashed": rehashed,
        "large_data_measurements_reused_without_rescan": len(reused_large), "document_checks": details,
        "original_production_runs_preserved": runs, "original_denominators": DENOMINATORS, "M": 7261,
        "completed_scope": "six_requested_deliverables", "open_items_remain_registered": True,
        "independent_verifier": fingerprint(__file__), "python": sys.version,
        "limits": ["The 101 current data SHA values were freshly measured in the referenced day-4 data verification; this document audit reused them, checked current file sizes/mtimes, and rehashed small JSON/code/MD/log evidence.",
                   "No large CSV row scan, old large input rehash, preprocessing replay, model execution, Git mutation or old evidence rewrite was performed.",
                   "Link checking covers the complete new delivery index and current day-4 documentation fragments; historical sections retain their original source identities.",
                   "Six requested delivery groups are complete while unresolved semantic vectors, untrained ID embeddings and later qualification/model results remain uncompleted."]}
    with args.evidence.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"status": "PASS", "documents": len(registration["documents"]), "data_files": 101,
                      "evidence": args.evidence.resolve().as_posix()}, ensure_ascii=False))


def verify_documents_and_open_items(registration, data, coverage, planned_evidence):
    documents = registration["documents"]
    paths = {Path(item["path"]).resolve() for item in documents}
    require(len(documents) == len(paths) == 9 and {INDEX, REPORT, PLAN, ROOT / "第二阶段/数据处理/README.md", ROOT / "CHANGELOG.md"}.issubset(paths)
            and sum(path.parent.name == "第一阶段" for path in paths) == 4, "Nine-document inventory differs")
    doc_fps, links = [], {}
    for item in documents:
        doc_fps.append(verified(item))
        path = Path(item["path"]).resolve()
        content = text(path)
        fragment = day4_fragment(path, content)
        require("第4天" in fragment and "六类" in fragment and "2026-12-07" in fragment,
                f"Current day-4 scope/date not synchronized: {path}")
        links[path.as_posix()] = verify_links(path, fragment, planned_evidence)
    index_text = text(INDEX)
    check_canonical_index(index_text, coverage)
    report_text = text(REPORT)
    require("## 五、" in report_text and "## 六、" in report_text, "Baseline checklist section missing")
    baseline = report_text.split("## 五、", 1)[1].split("## 六、", 1)[0]
    baseline_compact = re.sub(r"\s+", "", baseline).replace(",", "")
    for part in DENOMINATORS:
        require(str(DENOMINATORS[part]) in baseline_compact
                and str(coverage["partitions"][part]["covered_positions"]) in baseline_compact,
                f"Baseline checklist original numerator/denominator missing: {part}")
    require("待计算" in baseline and "评分" in baseline, "Baseline treats future scoring as complete")
    snapshots = registration["document_and_small_evidence_snapshots"]
    require(len(snapshots) == 15 and registration["snapshots_are_version_evidence_not_standalone_package"] is True,
            "Document/evidence snapshot scope differs")
    for item in snapshots:
        original, saved = verified(item["original"]), verified(item["snapshot"])
        require(original["sha256"] == saved["sha256"], "Snapshot bytes differ")
    pending = registration["unresolved_items"]
    require(pending["semantic_vectors"] == data["semantic_vectors"]
            and pending["semantic_vectors"]["source_audit_completed"] is True
            and pending["semantic_vectors"]["feature_completed"] is False
            and pending["semantic_vectors"]["first_version_included"] is False,
            "Semantic source audit was confused with feature completion")
    verified(pending["semantic_vectors"]["audit"])
    require(pending["ID_embedding"] == data["ID_embedding"] == {"status": "NOT_TRAINED", "dimension": None},
            "Untrained ID embedding was claimed as completed")
    require(pending["later_results"] == data["later_results"]
            and all(value is None for value in pending["later_results"].values()), "Later qualification/model results were filled")
    h = pending["h_sparse"]
    require(h["status"] == "EXISTING_REGISTERED_FINAL_GROUPING_PENDING" and h["value"] == 12
            and h["reselected_by_this_task"] is False and h["final_group_counts"] is None, "h_sparse decision/grouping states differ")
    verified(h["registration"])
    original, standalone = verified(h["original_distribution"]), verified(h["standalone_distribution"])
    require(load_json(h["registration"]["path"])["h_sparse"] == 12
            and original["sha256"] == standalone["sha256"], "Existing h_sparse/distribution proof differs")
    require(Path(registration["document_independent_evidence_path"]).resolve() == planned_evidence.resolve(),
            "Independent audit target path differs")
    return {"documents": doc_fps, "snapshots_checked": 15, "current_day4_links": links,
            "baseline_original_numerators_and_denominators_match": True,
            "planned_actual_and_old_run_dates_distinguished": True,
            "h_sparse_existing_12_not_reselected_final_groups_pending": True,
            "semantic_source_checked_feature_unresolved_ID_embedding_untrained": True,
            "pending_qualification_counts_not_replaced_with_zero": True}


if __name__ == "__main__":
    main()
