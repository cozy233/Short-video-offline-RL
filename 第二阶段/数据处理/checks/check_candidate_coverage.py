"""Independently aggregate every original target and exact reason combination.

Reads the accepted per-target CSV and original registry in lockstep. No
production aggregation import or representative-interaction filtering occurs.
"""
import argparse
from collections import Counter
from contextlib import ExitStack
import csv
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import hashlib
from itertools import combinations, zip_longest
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "第二阶段/预处理数据"
SOURCE = DATA / "v2-full-candidates-2026-12-07-01"
TARGETS = DATA / "原归属与原目标位置_2026-12-06/原目标位置登记.csv"
DENOMINATORS = {"train": 6998305, "validation": 137817, "test": 235846}
SCOPES = ("candidate", "upstream", "position")
CODE_TEXT = {}
TARGET_COLUMNS = ["source_id", "data_row_1based", "user_id", "user_id_normalized", "video_id",
                  "video_id_normalized", "timestamp", "timestamp_exact", "user_hash_bucket",
                  "fixed_user_group", "target_partition"]
CANDIDATE_CODES = {
    "TIMESTAMP_MISSING", "TIMESTAMP_INVALID", "TIMESTAMP_NONFINITE", "TIMESTAMP_OUT_OF_RANGE",
    "TARGET_MISSING", "TARGET_ID_INVALID", "TARGET_OUTSIDE_LIBRARY", "UPLOAD_INVALID", "UPLOAD_MISSING",
    "UPLOAD_CONFLICT", "UPLOAD_UNAVAILABLE", "UPLOADED_SAME_DAY", "UPLOADED_AFTER_DAY", "EMPTY_CANDIDATE_POOL",
}
UPSTREAM_CODES = {"TRACE_MERGED:EXACT_ORIGINAL_8", "TRACE_MERGED:DATE_ONLY_DIFFERENCE",
                  "TRACE_EXCLUDED:FEEDBACK_CONFLICT", "TRACE_EXCLUDED:SAME_TIME_DIFFERENT_VIDEO"}
TIME_STATUSES = ("known", "missing", "invalid", "nonfinite", "out_of_range")
SIDE_COLUMNS = ["source_id", "data_row_1based", "target_partition", "user_id_normalized", "video_id_normalized",
    "candidate_count", "target_in_library", "target_legal", "recommendation_date", "timestamp_status", "pool_status",
    "candidate_decidable", "target_legality_decidable", "coverage_status", "known_order_issue",
    "order_qualification_status", "final_scoreability_status", "representative_position", "trace_retained",
    "candidate_reasons_json", "upstream_reasons_json", "position_reasons_json"]
METRIC_MAPPING = {
    "original_positions": "original_positions", "covered_positions": "covered",
    "candidate_determinable_positions": "candidate_determinable", "recommendation_date_unknown_positions": "recommendation_date_unknown",
    "target_legality_determinable_positions": "target_legality_determinable", "target_illegal_positions": "target_illegal",
    "target_legality_unknown_positions": "legal_unknown", "candidate_pool_empty_positions": "pool_empty",
    "target_outside_library_positions": "outside_library", "upstream_merged_positions": "trace_merged",
    "upstream_excluded_positions": "trace_excluded", "known_order_issue_positions": "known_order_conflict",
    "source_date_mismatch_positions": "source_date_mismatch", "legal_but_upstream_excluded_positions": "covered_trace_excluded",
    "legal_but_upstream_merged_positions": "covered_trace_merged",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


def packed(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def code_text(codes):
    if codes not in CODE_TEXT:
        CODE_TEXT[codes] = packed(codes)
    return CODE_TEXT[codes]


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def fingerprint(path):
    path = Path(path)
    before = path.stat()
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    after = path.stat()
    require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns), f"Changed file: {path}")
    return {"path": path.resolve().as_posix(), "sha256": digest, "size_bytes": after.st_size, "mtime_ns": after.st_mtime_ns}


def reader(stack, path):
    stream = stack.enter_context(Path(path).open(encoding="utf-8-sig", newline="", buffering=1024 * 1024))
    result = csv.reader(stream, strict=True)
    header = next(result)
    require(len(header) == len(set(header)), f"Repeated CSV column: {path}")
    return result, header


def parsed_codes(text):
    values = json.loads(text)
    require(isinstance(values, list) and all(type(value) is str for value in values)
            and len(values) == len(set(values)), "Malformed or repeated position reason codes")
    return tuple(sorted(values))


def summarize_combinations(counter, denominator):
    require(sum(counter.values()) == denominator, "Exact combinations do not partition all original positions")
    items, pairs = Counter(), Counter()
    for combo, count in counter.items():
        for code in combo:
            items[code] += count
        for pair in combinations(combo, 2):
            pairs[pair] += count
    occurrences = sum(items.values())
    union = denominator - counter[()]
    return {"no_reason": counter[()], "union": union,
            "multi_reason": sum(count for combo, count in counter.items() if len(combo) >= 2),
            "reason_occurrences": occurrences, "occurrences_minus_union": occurrences - union,
            "items": items, "pairs": pairs, "combinations": counter}


def verify_sidecar(output, header, target, position, index, covered, scope_codes, unknown_date, order_issue):
    require(header == SIDE_COLUMNS, "Sidecar schema differs")
    value = lambda name: position[index[name]]
    known = value("timestamp_status") == "known"
    legal = value("target_legal")
    count = value("candidate_count")
    pool_status = "date_unknown" if not known else "known_empty" if int(count) == 0 else "known_nonempty"
    coverage_status = "covered" if covered else "not_covered" if legal == "0" else "undetermined"
    expected = [target[0], target[1], target[10], target[3], target[5], count, value("target_in_library"), legal,
                value("recommendation_date"), value("timestamp_status"), pool_status, str(int(known)), str(int(legal != "")),
                coverage_status, str(int(order_issue)), "not_assessed", "not_assessed",
                value("representative_position"), value("trace_retained"),
                *(code_text(scope_codes[scope]) for scope in SCOPES)]
    require(output == expected, f"Original-position sidecar differs: {target[1]}")


def independent_scan(run_dir):
    metrics = {part: Counter() for part in DENOMINATORS}
    combos = {scope: {part: Counter() for part in DENOMINATORS} for scope in SCOPES}
    parsed_cache, last_position, count = {}, 0, 0
    with ExitStack() as stack:
        originals, target_header = reader(stack, TARGETS)
        positions, position_header = reader(stack, SOURCE / "target_candidates.csv")
        sidecar, side_header = reader(stack, run_dir / "position_assessment.csv")
        require(target_header == TARGET_COLUMNS and position_header[:11] == TARGET_COLUMNS,
                "Original target header differs")
        index = {name: number for number, name in enumerate(position_header)}
        for target, position, output in zip_longest(originals, positions, sidecar):
            require(target is not None and position is not None and output is not None
                    and len(target) == 11 and len(position) == len(position_header) and position[:11] == target,
                    f"Original target values, sidecar or count lost after {count}")
            key = int(target[1])
            require(target[0] == "F1" and key > last_position and target[10] in metrics,
                    "Original source position or partition differs")
            last_position, part = key, target[10]
            reason_text = position[index["candidate_reasons_json"]]
            source_problem_text = position[index["position_problem_codes_json"]]
            for text in (reason_text, source_problem_text):
                if text not in parsed_cache:
                    parsed_cache[text] = parsed_codes(text)
            reasons = set(parsed_cache[reason_text])
            require(reasons.issubset(CANDIDATE_CODES - {"EMPTY_CANDIDATE_POOL"}), "Unexpected source candidate reason")
            timestamp_status = position[index["timestamp_status"]]
            require(timestamp_status in TIME_STATUSES, "Unexpected timestamp status")
            known = timestamp_status == "known"
            count_text = position[index["candidate_count"]]
            pool_known = count_text != ""
            require(not pool_known or count_text.isdigit(), "Candidate count is not a nonnegative integer")
            pool_empty = pool_known and int(count_text) == 0
            require(position[index["pool_empty"]] == ("1" if pool_empty else "0") if pool_known
                    else position[index["pool_empty"]] == "", "Pool-empty flag differs")
            if pool_empty:
                reasons.add("EMPTY_CANDIDATE_POOL")
            legal_flag = position[index["target_legal"]]
            require(legal_flag in {"", "0", "1"}, "Candidate legality flag differs")
            if known:
                require(bool(position[index["recommendation_date"]]) and pool_known and legal_flag != "",
                        "Known recommendation date or target decision is incomplete")
            else:
                require(not position[index["recommendation_date"]] and not pool_known and legal_flag != "1",
                        "Unknown date was filled with a pool or positive coverage decision")
            covered = known and pool_known and legal_flag == "1"
            require(not covered or not reasons and not pool_empty, "Covered target has a candidate loss reason")
            merge, excluded = position[index["merge_reason"]], position[index["exclusion_reasons"]]
            upstream = set()
            if merge:
                upstream.add("TRACE_MERGED:" + merge)
            upstream.update("TRACE_EXCLUDED:" + code for code in excluded.split("|") if code)
            require(upstream.issubset(UPSTREAM_CODES), "Unexpected upstream trace issue")
            position_codes = reasons | upstream
            require(position_codes == set(parsed_cache[source_problem_text]), "Combined issues mix domains or lose source metadata")
            scope_codes = {"candidate": tuple(sorted(reasons)), "upstream": tuple(sorted(upstream)),
                           "position": tuple(sorted(position_codes))}
            for scope, codes in scope_codes.items():
                combos[scope][part][codes] += 1
            unknown_date = not known or not position[index["recommendation_date"]]
            known_order_conflict = "TRACE_EXCLUDED:SAME_TIME_DIFFERENT_VIDEO" in upstream
            metrics[part].update(
                original_positions=1, covered=int(covered), not_covered=int(not covered),
                candidate_determinable=int(known), target_legality_determinable=int(legal_flag != ""),
                target_illegal=int(legal_flag == "0"), outside_library=int(position[index["target_in_library"]] == "0"),
                recommendation_date_unknown=int(unknown_date), candidate_count_unknown=int(not pool_known),
                pool_empty=int(pool_empty), upload_missing=int("UPLOAD_MISSING" in reasons),
                upload_invalid=int("UPLOAD_INVALID" in reasons), upload_conflict=int("UPLOAD_CONFLICT" in reasons),
                upload_unavailable=int("UPLOAD_UNAVAILABLE" in reasons), legal_unknown=int(legal_flag == ""),
                trace_merged=int(bool(merge)), trace_excluded=int(bool(excluded)),
                covered_trace_merged=int(covered and bool(merge)), covered_trace_excluded=int(covered and bool(excluded)),
                known_order_conflict=int(known_order_conflict),
                source_date_mismatch=int(position[index["source_date_matches_recommendation_date"]] == "0"))
            metrics[part]["timestamp_status:" + timestamp_status] += 1
            verify_sidecar(output, side_header, target, position, index, covered, scope_codes, unknown_date, known_order_conflict)
            count += 1
            if count % 1_000_000 == 0:
                print(f"independent coverage positions: {count:,}", flush=True)
    require(count == sum(DENOMINATORS.values()), "Original target total differs")
    summaries = {scope: {} for scope in SCOPES}
    for part, denominator in DENOMINATORS.items():
        require(metrics[part]["original_positions"] == denominator
                and metrics[part]["covered"] + metrics[part]["not_covered"] == denominator,
                "Original coverage denominator changed")
        for scope in SCOPES:
            summaries[scope][part] = summarize_combinations(combos[scope][part], denominator)
        require(summaries["candidate"][part]["union"] == metrics[part]["not_covered"],
                "Candidate cause union differs from uncovered original positions")
    return metrics, summaries


def checked_ratio(value, numerator, denominator, label):
    actual = Decimal(str(value))
    expected = Decimal(numerator) / Decimal(denominator)
    require(actual.is_finite() and abs(actual - expected) <= Decimal("1e-15"), f"Position fraction differs: {label}")


def catalog(scope):
    return CANDIDATE_CODES if scope == "candidate" else UPSTREAM_CODES if scope == "upstream" else CANDIDATE_CODES | UPSTREAM_CODES


def small_csv(path, columns):
    with ExitStack() as stack:
        rows, header = reader(stack, path)
        require(header == columns, f"CSV schema differs: {path}")
        result = []
        for values in rows:
            require(len(values) == len(columns), f"CSV width differs: {path}")
            result.append(dict(zip(header, values)))
        return result


def verify_summary_and_tables(run_dir, metrics, scopes):
    actual = load_json(run_dir / "summary.json")
    require(actual["rule_version"] == "original_target_candidate_coverage_v1_2026-12-07"
            and actual["total_original_positions"] == sum(DENOMINATORS.values())
            and actual["unit"] == "original_target_positions", "Summary scope differs")
    for key in ("final_scoreability", "full_order_qualification", "user_coverage"):
        require(actual[key] is None and actual[key + "_status"] == "待计算", "Pending result was replaced by zero")
    require(actual["complete_session_qualification_status"] == "待计算", "Session status differs")
    reason_expected, combo_expected, pair_expected = {}, {}, {}
    for part, denominator in DENOMINATORS.items():
        expected = {name: metrics[part][source] for name, source in METRIC_MAPPING.items()}
        observed = actual["partitions"][part]
        require({key: observed[key] for key in expected} == expected, f"Coverage counts differ: {part}")
        require(observed["order_qualification_status"] == observed["final_scoreability_status"] == "待计算", "Qualification was computed")
        checked_ratio(observed["coverage_rate"], metrics[part]["covered"], denominator, part)
        require(actual["timestamp_status_counts"][part] == {status: metrics[part]["timestamp_status:" + status] for status in TIME_STATUSES}, "Timestamp counts differ")
        for scope in SCOPES:
            reference = scopes[scope][part]
            items = {code: reference["items"][code] for code in sorted(catalog(scope))}
            wanted = {"no_reason_positions": reference["no_reason"], "union_positions": reference["union"],
                      "multiple_reason_positions": reference["multi_reason"], "reason_occurrences": reference["reason_occurrences"],
                      "occurrences_minus_union": reference["occurrences_minus_union"], "reason_counts": items}
            require(actual["reason_scopes"][part][scope] == wanted, f"Reason domain summary differs: {part}/{scope}")
            require(actual["combinations"][part][scope] == [{"reason_codes": list(combo), "positions": count}
                    for combo, count in sorted(reference["combinations"].items())], "JSON exact combinations differ")
            reason_expected.update({(part, scope, code): count for code, count in items.items()})
            combo_expected.update({(part, scope, combo): count for combo, count in reference["combinations"].items()})
            pair_expected.update({(part, scope, pair[0], pair[1]): count for pair, count in reference["pairs"].items()})
    columns = ["partition", *METRIC_MAPPING, "coverage_rate", "order_qualification_status", "final_scoreability_status"]
    rows = small_csv(run_dir / "coverage_summary.csv", columns)
    require(len(rows) == 3 and {row["partition"] for row in rows} == set(DENOMINATORS), "Coverage table partitions differ")
    for row in rows:
        part = row["partition"]
        for field, source in METRIC_MAPPING.items():
            require(row[field] == str(metrics[part][source]), f"Coverage table count differs: {part}/{field}")
        checked_ratio(row["coverage_rate"], metrics[part]["covered"], DENOMINATORS[part], part)
        require(row["order_qualification_status"] == row["final_scoreability_status"] == "待计算", "Coverage table pending status differs")
    counts = verify_reason_tables(run_dir, reason_expected, combo_expected, pair_expected)
    return actual, counts


def verify_reason_tables(run_dir, reasons, combos, pairs):
    specs = [
        ("reason_counts.csv", ["partition", "scope", "reason_code", "positions", "original_position_denominator", "position_fraction"], reasons),
        ("reason_combinations.csv", ["partition", "scope", "reason_codes_json", "reason_count", "positions", "original_position_denominator", "position_fraction"], combos),
        ("reason_pairs.csv", ["partition", "scope", "reason_a", "reason_b", "positions", "original_position_denominator", "position_fraction"], pairs),
    ]
    result = {}
    for filename, columns, wanted in specs:
        observed = {}
        for row in small_csv(run_dir / filename, columns):
            part, scope = row["partition"], row["scope"]
            if filename == "reason_counts.csv":
                key = (part, scope, row["reason_code"])
            elif filename == "reason_combinations.csv":
                combo = parsed_codes(row["reason_codes_json"])
                require(int(row["reason_count"]) == len(combo), "Combination size differs")
                key = (part, scope, combo)
            else:
                require(row["reason_a"] < row["reason_b"], "Reason pair is not canonical")
                key = (part, scope, row["reason_a"], row["reason_b"])
            require(key in wanted and key not in observed and int(row["positions"]) == wanted[key], f"Reason count differs: {filename}/{key}")
            require(int(row["original_position_denominator"]) == DENOMINATORS[part], "Reason denominator changed")
            checked_ratio(row["position_fraction"], wanted[key], DENOMINATORS[part], f"{filename}/{key}")
            observed[key] = wanted[key]
        require(observed == wanted, f"Missing reason/combination/pair rows: {filename}")
        result[filename] = len(observed)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DATA / "v2-candidate-coverage-2026-12-07-01")
    parser.add_argument("--evidence", type=Path, default=ROOT / "第二阶段/统计依据/原目标候选覆盖与原因重叠独立核对_2026-12-07.json")
    args = parser.parse_args()
    require(not args.evidence.exists(), f"Refuse to overwrite evidence: {args.evidence}")
    started = now()
    run_path = args.run_dir / "run.json"
    run = load_json(run_path)
    require(run["status"] == "PASS" and run["candidate_run_id"] == SOURCE.name
            and run["official_library_id"] == "v2-video-library-2026-12-07-01", "Coverage source version differs")
    for key in ("candidate_legality_changed", "original_target_registry_rewritten", "official_library_replaced",
                "final_scoreability_calculated", "complete_session_qualification_calculated", "full_order_qualification_calculated"):
        require(run[key] is False, f"Unexpected coverage scope: {key}")
    cache = {}
    def verified(ref):
        path = Path(ref["path"]).resolve().as_posix()
        if path not in cache:
            cache[path] = fingerprint(path)
        require(cache[path]["sha256"] == ref["sha256"], f"Evidence/input/output SHA differs: {path}")
        return cache[path]
    parent_fp = verified(run["parent_run"])
    parent_audit_fp = verified(run["parent_audit"])
    parent, parent_audit = load_json(parent_fp["path"]), load_json(parent_audit_fp["path"])
    require(parent["status"] == parent_audit["status"] == "PASS"
            and parent_audit["production_run"]["sha256"] == parent_fp["sha256"]
            and parent["run_id"] == SOURCE.name, "Accepted full-candidate evidence chain differs")
    registry_fp, candidates_fp = verified(run["original_registry"]), verified(run["candidate_positions"])
    require(Path(registry_fp["path"]).resolve() == TARGETS.resolve()
            and registry_fp["sha256"] == parent["inputs"]["targets"]["sha256"]
            and Path(candidates_fp["path"]).resolve() == (SOURCE / "target_candidates.csv").resolve(), "Original-position input binding differs")
    parent_positions = next(item for item in parent["outputs"] if Path(item["path"]).name == "target_candidates.csv")
    require(candidates_fp["sha256"] == parent_positions["sha256"], "Per-target source differs from accepted run")
    before = {Path(item["path"]).resolve().as_posix(): item for item in run["protected_before"]}
    after = {Path(item["path"]).resolve().as_posix(): item for item in run["protected_after"]}
    require(set(before) == set(after) and all(before[key]["sha256"] == after[key]["sha256"] for key in before), "Production protection before/after differs")
    require(TARGETS.resolve().as_posix() in before and (SOURCE / "target_candidates.csv").resolve().as_posix() in before,
            "Coverage inputs were not protected")
    boundary = run["boundary"]
    require(boundary["exit_code"] == 0 and datetime.fromisoformat(boundary["finished_at_beijing"])
            <= datetime.fromisoformat(run["full_started_at_beijing"]), "Coverage boundary did not pass before full run")
    boundary_log = verified(boundary["log"])
    require("Ran 7 tests" in Path(boundary_log["path"]).read_text(encoding="utf-8"), "Boundary test count differs")
    for source in run["sources"]:
        snapshot = fingerprint(args.run_dir / "snapshots" / Path(source["path"]).name)
        require(snapshot["sha256"] == source["sha256"], "Captured execution source/config differs")
    output_names = {"position_assessment.csv", "coverage_summary.csv", "reason_counts.csv", "reason_combinations.csv", "reason_pairs.csv", "summary.json"}
    require(len(run["outputs"]) == 6 and {Path(item["path"]).name for item in run["outputs"]} == output_names, "Coverage output scope differs")
    outputs = [verified(item) for item in run["outputs"]]
    metrics, scopes = independent_scan(args.run_dir)
    summary, table_counts = verify_summary_and_tables(args.run_dir, metrics, scopes)
    require(run["result"] == summary, "Run result differs from independently checked summary")
    for item in cache.values():
        latest = Path(item["path"]).stat()
        require((latest.st_size, latest.st_mtime_ns) == (item["size_bytes"], item["mtime_ns"]), "Input/output changed during verification")
    scope_counts = {part: {scope: {key: value for key, value in scopes[scope][part].items()
                    if key not in {"items", "pairs", "combinations"}} for scope in SCOPES} for part in DENOMINATORS}
    evidence = {"status": "PASS", "started_at_beijing": started, "finished_at_beijing": now(),
        "production_run_id": run["run_id"], "production_run": fingerprint(run_path),
        "parent_run": parent_fp, "parent_audit": parent_audit_fp, "original_registry": registry_fp, "candidate_positions": candidates_fp,
        "original_positions_and_sidecar_rows_checked": sum(DENOMINATORS.values()), "original_denominators": DENOMINATORS,
        "independent_metrics": {key: dict(value) for key, value in metrics.items()}, "independent_reason_scopes": scope_counts,
        "reason_table_rows_checked": table_counts, "all_six_output_sha256_checked": outputs,
        "production_protected_before_after_count": len(before), "production_protected_before_after_equal": True,
        "pending_results_preserved_as_null_not_assessed": True, "independent_verifier": fingerprint(__file__), "python": sys.version,
        "limits": ["Every accepted per-target row, original N3 row and new sidecar row was read and compared; no merged/retained subset was substituted.",
                   "Candidate, upstream and combined-position scopes were calculated separately; exact combinations include no-reason sets and pair intersections are not exclusive losses.",
                   "Current hashes were independently recalculated for direct coverage inputs, accepted evidence, and all six new outputs; the production before/after protection records were compared without another rehash of all 44 older large upstream artifacts.",
                   "Empty pools, upload problems and unknown recommendation dates are measured zero conditions where observed; final order and score qualification remain pending rather than zero.",
                   "No production aggregation module was imported, old input/evidence was rewritten, frozen mapping was changed, or model was trained."]}
    with args.evidence.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(evidence, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(packed({"status": "PASS", "original_positions": sum(DENOMINATORS.values()), "evidence": args.evidence.resolve().as_posix()}))


if __name__ == "__main__":
    main()
