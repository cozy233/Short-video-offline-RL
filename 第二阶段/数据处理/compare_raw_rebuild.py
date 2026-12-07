"""Independently compare a fresh raw-input rebuild with production datasets.

CSV data use complete-file SHA256. Different gzip containers use complete
decompressed-stream SHA256. JSON comparisons select documented business fields,
including every nested denominator, while keeping runtime metadata untouched.
No producer or historical executable is imported.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "第二阶段/预处理数据"
BASELINES = {
    "core": "v2-2026-12-06-standalone",
    "attributes": "v2-video-attributes-2026-12-06-01",
    "library": "v2-video-library-2026-12-07-01",
    "candidates": "v2-full-candidates-2026-12-07-01",
    "coverage": "v2-candidate-coverage-2026-12-07-01",
    "features": "v2-user-features-2026-12-07-01",
    "day5": "v2-day5-completion-2026-12-07-01",
}
DATA_FILES = {
    "core": (
        "quality.csv", "trace.csv", "merge_mapping.csv", "target_h.csv", "history_members.csv",
        "training_h_distribution.csv", "user_frequency.csv", "video_frequency.csv", "long_tail.csv",
        "training_fates.csv", "filtered_train.csv", "metrics_summary.csv", "observable_interactions.csv",
        "sequence_per_user.csv", "sequence_exact.csv", "sequence_bins.csv", "count_changes.csv",
        "distribution_changes.csv", "attribute_coverage.csv",
    ),
    "attributes": ("video_attributes_all.csv", "training_video_attributes.csv", "content_tag_mapping.csv", "attribute_issues.csv"),
    "library": ("video_library.csv", "action_to_video.csv", "query_to_video.csv", "category_vocabulary.csv"),
    "candidates": ("target_candidates.csv", "candidate_sets.csv"),
    "coverage": ("position_assessment.csv", "coverage_summary.csv", "reason_counts.csv", "reason_combinations.csv", "reason_pairs.csv"),
    "features": ("history_events.csv.gz", "target_features.csv.gz"),
    "day5": ("positions.csv.gz", "sessions.csv.gz", "training_positions.csv.gz", "users.csv"),
}


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def resolved(path):
    path = Path(path)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def select(value, keys):
    return {key: value[key] for key in keys}


def daily_business(value):
    return select(value, ("source_records", "key_profile", "date_profile", "field_summaries", "interpretation_limits"))


def statistics_business(value):
    result = select(value, ("T1", "results", "comparisons", "training_scope_selection", "checks"))
    result["daily_independent_reference"] = daily_business(value["daily_independent_reference"])
    result["source_files"] = {
        key: select(source, ("sha256", "size_bytes", "records")) for key, source in value["source_files"].items()
    }
    result["attribute_source"] = select(value["attribute_source"], ("sha256", "size_bytes"))
    return result


def library_business(value):
    result = select(value, ("frozen", "M", "known_category_ids", "category_unknown_position"))
    result["policies"] = select(value["policies"], ("member_source", "evaluation_adds_members",
                                                     "evaluation_renumbers", "session_filter_shrinks_library"))
    return result


def registry_business(value):
    result = select(value, ("counts", "groups"))
    # The old CLI added this assertion after consuming its historical N2
    # acceptance record. A fresh rebuild intentionally has no such dependency.
    # Compare both actual source streams and their SHA/size identities instead.
    historical_wrapper_check = "source_and_fixed_users_match_verified_N2_hashes_sizes_counts"
    result["checks"] = {k: v for k, v in value["checks"].items() if k != historical_wrapper_check}
    result["input_identities"] = {key: select(value[key], ("sha256", "size_bytes"))
                                  for key in ("source", "fixed_users_source")}
    return result


def differences(left, right, path="$", limit=30):
    """Preserve JSON types and zero/null distinctions in precise field paths."""
    found = []
    def walk(a, b, where):
        if len(found) >= limit:
            return
        if type(a) is not type(b):
            found.append({"field": where, "baseline": a, "rebuilt": b, "reason": "type_or_value"})
        elif isinstance(a, dict):
            for key in sorted(set(a) | set(b)):
                if key not in a or key not in b:
                    found.append({"field": where + "." + key, "reason": "missing_key",
                                  "baseline_present": key in a, "rebuilt_present": key in b})
                else:
                    walk(a[key], b[key], where + "." + key)
                if len(found) >= limit:
                    break
        elif isinstance(a, list):
            if len(a) != len(b):
                found.append({"field": where + ".length", "baseline": len(a), "rebuilt": len(b)})
            for index, (x, y) in enumerate(zip(a, b)):
                walk(x, y, f"{where}[{index}]")
                if len(found) >= limit:
                    break
        elif a != b:
            found.append({"field": where, "baseline": a, "rebuilt": b, "reason": "value"})
    walk(left, right, path)
    return found


def leaf_count(value):
    if isinstance(value, dict):
        return sum(leaf_count(v) for v in value.values())
    if isinstance(value, list):
        return sum(leaf_count(v) for v in value)
    return 1


class Comparison:
    def __init__(self):
        self.records = []
        self.hashes = {}

    def digest(self, path, decompressed=False):
        path = Path(path).resolve()
        key, before = (str(path), decompressed), path.stat()
        if key in self.hashes:
            item, old = self.hashes[key]
            if old != (before.st_size, before.st_mtime_ns):
                raise ValueError(f"File changed after previous comparison: {path}")
            return item
        opener = gzip.open if decompressed else open
        digest, count = hashlib.sha256(), 0
        with opener(path, "rb") as stream:
            while chunk := stream.read(8 * 1024 * 1024):
                digest.update(chunk)
                count += len(chunk)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError(f"File changed during comparison: {path}")
        item = {"path": path.as_posix(), "sha256": digest.hexdigest(), "size_bytes": count}
        self.hashes[key] = (item, (after.st_size, after.st_mtime_ns))
        return item

    def attempt(self, label, callback):
        try:
            item = callback()
            item["label"] = label
        except Exception as exc:
            item = {"label": label, "status": "FAIL", "error": f"{type(exc).__name__}: {exc}"}
        self.records.append(item)
        print(json.dumps({"comparison": label, "status": item["status"]}, ensure_ascii=False), flush=True)
        return item

    def binary(self, label, baseline, rebuilt):
        def compare():
            old, new = self.digest(baseline), self.digest(rebuilt)
            same = (old["sha256"], old["size_bytes"]) == (new["sha256"], new["size_bytes"])
            item = {"status": "PASS" if same else "FAIL", "method": "complete_file_sha256",
                    "baseline": old, "rebuilt": new}
            if not same and str(baseline).endswith(".gz") and str(rebuilt).endswith(".gz"):
                a, b = self.digest(baseline, True), self.digest(rebuilt, True)
                same = (a["sha256"], a["size_bytes"]) == (b["sha256"], b["size_bytes"])
                item.update(status="PASS" if same else "FAIL", method="complete_decompressed_stream_sha256",
                            baseline_decompressed=a, rebuilt_decompressed=b, gzip_container_bytes_identical=False)
            return item
        return self.attempt(label, compare)


    def business(self, label, baseline, rebuilt, extract=lambda x: x):
        def compare():
            left, right = extract(load(baseline)), extract(load(rebuilt))
            mismatch = differences(left, right)
            canonical = lambda x: hashlib.sha256(json.dumps(x, ensure_ascii=False, sort_keys=True,
                                                            separators=(",", ":"), allow_nan=False).encode()).hexdigest()
            return {"status": "PASS" if not mismatch else "FAIL", "method": "all_selected_json_business_fields",
                    "baseline": self.digest(baseline), "rebuilt": self.digest(rebuilt),
                    "baseline_business_sha256": canonical(left), "rebuilt_business_sha256": canonical(right),
                    "business_leaf_fields": leaf_count(left), "differences_first_30": mismatch}
        return self.attempt(label, compare)


def compare_rebuild(output, evidence):
    output, evidence = Path(output).resolve(), Path(evidence).resolve()
    if evidence.exists():
        raise FileExistsError(f"Refusing to overwrite comparison evidence: {evidence}")
    if not output.is_dir():
        raise FileNotFoundError(output)
    completed = load(output / "completed.json")
    if completed.get("status") != "PASS":
        raise ValueError("The raw rebuild must have a PASS completed.json before final comparison")
    started, review = now(), Comparison()
    new_config = load(output / "core_config.json")
    old_config = load(Path(__file__).parent / "config.json")
    review.business("core/time_and_training_rules", Path(__file__).parent / "config.json",
                    output / "core_config.json", lambda x: select(x, ("T1", "T2", "rule_version", "training")))
    review.attempt("run/completed_configuration_binding", lambda: {
        "status": "PASS" if review.digest(output / "core_config.json")["sha256"] == completed["config_sha256"] else "FAIL",
        "method": "complete_configuration_sha256_matches_completed_run", "completed_status": completed["status"]})
    review.attempt("run/completed_core_check_binding", lambda: {
        "status": "PASS" if review.digest(output / "core/check.stage.json")["sha256"] == completed["core_check"]["sha256"] else "FAIL",
        "method": "complete_core_check_sha256_matches_completed_run"})
    derived_names = ("quality_v1", "fixed_users", "targets", "no_target_users", "target_reasons", "registry_audit", "daily_evidence")
    review.attempt("run/new_derived_input_lineage", lambda: {
        "status": "PASS" if all(resolved(new_config["inputs"][name]["path"]).is_relative_to(output) for name in derived_names) else "FAIL",
        "method": "all_derived_core_inputs_must_belong_to_new_output_directory",
        "inputs": {name: new_config["inputs"][name]["path"] for name in derived_names}})
    for name in ("raw", "category", "quality_v1", "fixed_users", "targets", "no_target_users", "target_reasons"):
        old, new = old_config["inputs"][name], new_config["inputs"][name]
        review.binary("upstream/" + name, resolved(old["path"]), resolved(new["path"]))
        for kind, reference in (("baseline", old), ("rebuilt", new)):
            def binding(reference=reference):
                actual = review.digest(resolved(reference["path"]))
                return {"status": "PASS" if actual["sha256"] == reference["sha256"] else "FAIL",
                        "method": "complete_file_sha256_matches_core_configuration",
                        "expected_sha256": reference["sha256"], "actual": actual}
            review.attempt("upstream/" + name + "/" + kind + "_configuration_sha", binding)
    upstream = output / "upstream"
    for rebuilt, baseline in (
        ("identity/identity.csv", "身份时间基础检查_2026-12-06/主交互_身份时间基础检查.csv"),
        ("identity/exceptions.csv", "身份时间基础检查_2026-12-06/身份时间异常记录.csv"),
        ("assignment/assigned.csv", "用户组与目标归属_2026-12-06/主交互_用户组与目标归属.csv"),
        ("assignment/users.csv", "用户组与目标归属_2026-12-06/固定用户组.csv"),
        ("quality/确认重复存储对应关系.csv", "质量处理完整记录_2026-12-06/确认重复存储对应关系.csv"),
    ):
        review.binary("upstream/" + rebuilt, DATA / baseline, upstream / rebuilt)
    review.business("upstream/registry_business", resolved(old_config["inputs"]["registry_audit"]["path"]),
                    resolved(new_config["inputs"]["registry_audit"]["path"]),
                    registry_business)
    review.business("upstream/quality_field_dictionary", DATA / "质量处理完整记录_2026-12-06/质量字段说明.json",
                    upstream / "quality/质量字段说明.json")
    for stage, filenames in DATA_FILES.items():
        for name in filenames:
            review.binary(stage + "/" + name, DATA / BASELINES[stage] / name, output / stage / name)
    for stage in ("split", "clean", "history", "frequency"):
        review.business("core/" + stage + "_business_result", DATA / BASELINES["core"] / (stage + ".stage.json"),
                        output / "core" / (stage + ".stage.json"), lambda x: {"status": x["status"], "result": x["result"]})
    review.business("core/independent_check_business", DATA / BASELINES["core"] / "check.stage.json",
                    output / "core/check.stage.json", lambda x: {
                        "status": x["status"], "result": {k: v for k, v in x["result"].items() if k != "verifier_code"}})
    review.business("core/all_statistics_business", DATA / BASELINES["core"] / "六项统计结果.json",
                    output / "core/六项统计结果.json", statistics_business)
    review.business("history/threshold_and_training_denominators", ROOT / "第二阶段/统计依据/v2稀疏历史阈值_2026-12-06.json",
                    output / "history_threshold.json", lambda x: select(x, ("h_sparse", "positive_h_percentile",
                        "sparse_positions_in_training", "training_h_denominator", "positive_h_denominator", "zero_h_positions")))
    for stage in ("attributes", "library", "candidates"):
        review.business(stage + "/run_business_result", DATA / BASELINES[stage] / "run.json",
                        output / stage / "run.json", lambda x: {"status": x["status"], "result": x["result"]})
    for stage in ("coverage", "features", "day5"):
        review.business(stage + "/complete_summary", DATA / BASELINES[stage] / "summary.json",
                        output / stage / "summary.json")
        review.attempt(stage + "/production_status", lambda stage=stage: {
            "status": "PASS" if load(output / stage / "run.json")["status"] == "PASS" else "FAIL",
            "method": "new_stage_production_record_must_pass"})
    review.business("library/special_tokens", DATA / BASELINES["library"] / "special_tokens.json",
                    output / "library/special_tokens.json")
    review.business("library/frozen_business_policy", DATA / BASELINES["library"] / "library_manifest.json",
                    output / "library/library_manifest.json", library_business)
    review.business("statistics/daily_business", resolved(old_config["inputs"]["daily_evidence"]["path"]),
                    output / "statistics/daily_evidence.json", lambda x: daily_business(x["daily_independent_reference"]))
    review.business("statistics/profile_complete_audit", ROOT / "第二阶段/统计依据/静态画像字段可用性核对_2026-12-07.json",
                    output / "statistics/user_profile_audit.json", lambda x: x["audit"])
    review.business("statistics/daily_original_source_identity", resolved(old_config["inputs"]["daily_evidence"]["path"]),
                    output / "statistics/daily_evidence.json",
                    lambda x: select(x["daily_independent_reference"]["source"], ("sha256", "size_bytes")))
    review.business("statistics/profile_original_source_identity", ROOT / "第二阶段/统计依据/静态画像字段可用性核对_2026-12-07.json",
                    output / "statistics/user_profile_audit.json", lambda x: select(x["source"], ("sha256", "size_bytes")))
    for label, source_path, extract in (
        ("statistics/raw_daily_source", output / "statistics/daily_evidence.json", lambda x: x["daily_independent_reference"]["source"]),
        ("statistics/raw_profile_source", output / "statistics/user_profile_audit.json", lambda x: x["source"]),
    ):
        def registered_source(source_path=source_path, extract=extract):
            source = extract(load(source_path))
            actual = review.digest(resolved(source["path"]))
            return {"status": "PASS" if (actual["sha256"], actual["size_bytes"]) == (source["sha256"], source["size_bytes"]) else "FAIL",
                    "method": "current_source_sha256_matches_new_statistics_registration", "source": source}
        review.attempt(label + "/registered_sha", registered_source)
    result = {
        "status": "PASS" if all(x["status"] == "PASS" for x in review.records) else "FAIL",
        "started_at_beijing": started, "finished_at_beijing": now(), "output": output.as_posix(),
        "baseline_datasets": {name: (DATA / folder).as_posix() for name, folder in BASELINES.items()},
        "comparisons": review.records, "comparison_count": len(review.records),
        "failed_count": sum(x["status"] != "PASS" for x in review.records),
        "scope": "complete business-file equivalence to production baselines, including all user-feature detail streams and denominators; not a second independent implementation of each algorithm",
        "single_step_trial_included": False,
        "comparator": review.digest(__file__),
        "metadata_policy": "Explicit JSON projections compare all selected business fields recursively. New run metadata is kept in its original records. No blanket field-name removal or rewriting is used.",
        "json_projection_notes": {
            "registry": "Only source_and_fixed_users_match_verified_N2_hashes_sizes_counts is omitted: it records the old CLI consuming historical N2 acceptance. New and old N3 source/fixed-user SHA and byte sizes are compared explicitly, and the actual assignment CSVs receive complete-stream SHA comparison.",
            "library": "The four member-source/evaluation/session policies are compared. PAD/UNK identity and action exclusion are separately compared in the complete special_tokens.json; old rule_version and semantic-generation declaration are runtime metadata, not substitute feature data.",
        },
    }
    evidence.parent.mkdir(parents=True, exist_ok=True)
    with evidence.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"status": result["status"], "comparisons": result["comparison_count"],
                      "failed": result["failed_count"], "evidence": evidence.as_posix()}, ensure_ascii=False), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="Completed rebuild root containing core_config.json")
    parser.add_argument("--evidence", required=True, type=Path, help="New comparison JSON; existing paths are refused")
    args = parser.parse_args()
    result = compare_rebuild(args.output, args.evidence)
    raise SystemExit(0 if result["status"] == "PASS" else 1)


if __name__ == "__main__":
    main()
