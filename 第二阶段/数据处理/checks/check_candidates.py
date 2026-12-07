"""Compare shared candidate APIs with independent date/set calculations.

Only frozen video attributes and synthetic boundary cases are inspected. This
does not scan original target registries or calculate target coverage rates.
"""
import argparse
import copy
import csv
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal, ROUND_FLOOR
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
CODE = ROOT / "第二阶段/数据处理"
FROZEN = ROOT / "第二阶段/预处理数据/v2-video-library-2026-12-07-01"
BEIJING = timezone(timedelta(hours=8))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def now():
    return datetime.now(BEIJING).isoformat()


def fingerprint(path):
    path = Path(path)
    before = path.stat()
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    after = path.stat()
    require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns), f"File changed: {path}")
    return {"path": path.resolve().as_posix(), "sha256": digest,
            "size_bytes": after.st_size, "mtime_ns": after.st_mtime_ns}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def independent_day(value):
    # Whole-second flooring preserves the calendar date even for fractions far
    # below datetime microsecond resolution. No floating-point conversion.
    exact = value if isinstance(value, Decimal) else Decimal(str(value))
    seconds = int(exact.to_integral_value(rounding=ROUND_FLOOR))
    instant = datetime(1970, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=seconds)
    return instant.astimezone(BEIJING).date().isoformat()


def timestamp_at_noon(day):
    return str(int(datetime.combine(day, time(12), BEIJING).timestamp()))


def normalized_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        rows = list(reader)
    require(all(None not in row and all(v is not None for v in row.values()) for row in rows), "Malformed library CSV")
    keys = [row["video_id"] for row in rows]
    require(len(set(keys)) == len(keys), "Repeated frozen video key")
    require(keys == sorted(keys, key=int), "Frozen video order is not numeric")
    require([int(row["action_index"]) for row in rows] == list(range(len(rows))), "Action namespace is not continuous")
    require([int(row["query_index"]) for row in rows] == list(range(1, len(rows) + 1)), "Query namespace differs")
    return rows


def reference_candidates(rows, recommendation_date):
    expected = []
    for row in rows:
        if row["upload_dt_usable"] != "1":
            continue
        try:
            uploaded = date.fromisoformat(row["upload_dt"])
        except ValueError:
            continue
        if uploaded < recommendation_date:
            expected.append(row)
    return (tuple(row["video_id"] for row in expected),
            tuple(int(row["action_index"]) for row in expected),
            tuple(int(row["query_index"]) for row in expected))


def candidate_digest(actions):
    text = json.dumps(list(actions), separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def check_snapshot(snapshot, day, expected, count):
    require(snapshot.status == "known" and snapshot.recommendation_date == day.isoformat(), "Known candidate date differs")
    require((snapshot.video_ids, snapshot.action_indices, snapshot.query_indices) == expected,
            f"Complete candidate set differs: {day}")
    require(type(snapshot.video_ids) is tuple and type(snapshot.action_indices) is tuple
            and type(snapshot.query_indices) is tuple, "Candidate collections must be tuples")
    require(snapshot.count == len(expected[0]), "Candidate count differs")
    require(all(0 <= action < count for action in snapshot.action_indices), "Non-action entered action namespace")
    require(all(1 <= query <= count for query in snapshot.query_indices), "PAD/UNK entered real query candidates")
    require(all(query == action + 1 for action, query in zip(snapshot.action_indices, snapshot.query_indices)), "Candidate mapping differs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=ROOT / "第二阶段/统计依据/统一合法候选规则核对_2026-12-07.json")
    args = parser.parse_args()
    require(not args.evidence.exists(), f"Refuse to overwrite evidence: {args.evidence}")
    started = now()
    manifest_path = FROZEN / "library_manifest.json"
    manifest = read_json(manifest_path)
    require(manifest["frozen"] is True, "Source library is not frozen")
    frozen_files = []
    for item in manifest["data_outputs"]:
        actual = fingerprint(FROZEN / Path(item["path"]).name)
        require(actual["sha256"] == item["sha256"], "Frozen source fingerprint differs")
        frozen_files.append(actual)
    rows = normalized_rows(FROZEN / "video_library.csv")
    count = len(rows)
    require(count == manifest["M"], "Frozen M differs")
    upload_dates = sorted({date.fromisoformat(row["upload_dt"]) for row in rows if row["upload_dt_usable"] == "1"})
    query_days = sorted({day + timedelta(days=offset) for day in upload_dates for offset in (-1, 0, 1)})
    # Production API supplies observed results only; expected dates and complete
    # candidate sets are derived above without production helpers.
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(CODE))
    from candidates import CandidatePool, recommendation_day
    pool = CandidatePool.from_frozen()
    date_cases = []
    prior_actions = set()
    for day in query_days:
        timestamp = timestamp_at_noon(day)
        expected = reference_candidates(rows, day)
        observed = pool.at(timestamp)
        check_snapshot(observed, day, expected, count)
        require(prior_actions.issubset(observed.action_indices), "Earlier eligible/watched actions were removed")
        prior_actions = set(observed.action_indices)
        date_cases.append({"date": day.isoformat(), "candidate_count": observed.count,
                           "action_indices_sha256": candidate_digest(observed.action_indices)})
    boundary_cases = 0
    for uploaded in upload_dates:
        for offset in (-1, 0, 1):
            day = uploaded + timedelta(days=offset)
            expected = reference_candidates(rows, day)
            check_snapshot(pool.at(timestamp_at_noon(day)), day, expected, count)
            boundary_cases += 1
        today = pool.at(timestamp_at_noon(uploaded))
        tomorrow = pool.at(timestamp_at_noon(uploaded + timedelta(days=1)))
        same_day_actions = {int(row["action_index"]) for row in rows
                            if row["upload_dt_usable"] == "1" and date.fromisoformat(row["upload_dt"]) == uploaded}
        require(not same_day_actions.intersection(today.action_indices), "Same-day uploads entered candidates")
        require(same_day_actions.issubset(tomorrow.action_indices), "Next-day eligible uploads are missing")
    explicit_dates = [
        ("1596988799.9999999999999999999999", "2020-08-09"),
        ("1596988800", "2020-08-10"),
        ("1596988800.0000000000000000000001", "2020-08-10"),
        ("1598630399.9999999999999999999999", "2020-08-28"),
        ("1598630400", "2020-08-29"),
        ("1597015523.53", "2020-08-10"), ("1598650255.457", "2020-08-29"),
        ("-28800.0000000000000000000001", "1969-12-31"),
        ("-28800", "1970-01-01"), (0, "1970-01-01"),
        (Decimal("1596988799.9999999999999999999999"), "2020-08-09"),
    ]
    timezone_cases = []
    for value, hardcoded in explicit_dates:
        independent = independent_day(value)
        require(independent == hardcoded, "Independent datetime method contradicts manual date")
        observed = recommendation_day(value)
        require(observed.status == "known" and observed.value == hardcoded, "Timestamp conversion differs at manual boundary")
        expected = reference_candidates(rows, date.fromisoformat(hardcoded))
        check_snapshot(pool.at(value), date.fromisoformat(hardcoded), expected, count)
        timezone_cases.append({"input_type": type(value).__name__, "timestamp_text": str(value), "expected_date": hardcoded})
    unknown_cases = [(None, "missing"), ("", "missing"), ("not-a-time", "invalid"),
                     (True, "invalid"), (1596988800.0, "invalid"),
                     (Decimal("NaN"), "nonfinite"), (Decimal("Infinity"), "nonfinite"),
                     ("1e50", "out_of_range")]
    unknown_results = []
    for value, status in unknown_cases:
        observed = recommendation_day(value)
        require(observed.status == status and observed.value is None, "Unknown timestamp classification differs")
        snapshot = pool.at(value)
        require(snapshot.recommendation_date is None and snapshot.status == status
                and snapshot.video_ids is None and snapshot.action_indices is None
                and snapshot.query_indices is None and snapshot.count is None,
                "Unknown recommendation day was confused with a known empty pool")
        unknown_results.append({"input_type": type(value).__name__, "timestamp_text": str(value), "expected_status": status})
    earliest = pool.at(timestamp_at_noon(upload_dates[0]))
    require(earliest.status == "known" and earliest.video_ids == () and earliest.count == 0,
            "Known empty candidate pool differs")
    zero = next(row for row in rows if row["video_id"] == "0")
    require(zero["action_index"] == "0" and zero["query_index"] == "1", "Real video zero namespace differs")
    legal_day = date.fromisoformat(zero["upload_dt"]) + timedelta(days=1)
    legal_time = timestamp_at_noon(legal_day)
    expected_legal = reference_candidates(rows, legal_day)
    source = {"synthetic_case": True, "source_id": "F1", "data_row_1based": 987654321,
              "date": "19000101", "time": "1900-01-01 00:00:00", "exclusion_reasons": "SYNTHETIC_ORDER_CONFLICT",
              "seen_video_ids": ["0"], "nested": {"retained_metadata": ["original"]}}
    baseline_source = copy.deepcopy(source)
    partition_cases = []
    for partition in ("train", "validation", "test"):
        assessed = pool.assess_target(legal_time, "0000", partition=partition, source_record=source)
        require(assessed["original_target_video_id"] == "0000" and assessed["normalized_target_video_id"] == "0",
                "Original target identity was replaced")
        require(assessed["target_action_index"] == 0 and assessed["target_in_library"] is True
                and assessed["target_legal"] is True and assessed["candidate_count"] == len(expected_legal[0]),
                "Partition or source metadata changed legitimate target eligibility")
        require(assessed["source_record"] == source == baseline_source, "Original source record changed")
        assessed["source_record"]["nested"]["retained_metadata"].append("returned-copy-only")
        require(source == baseline_source, "Returned source record is not a deep copy")
        partition_cases.append(partition)
    outside_id = str(max(int(row["video_id"]) for row in rows) + 1_000_000)
    outside = pool.assess_target(legal_time, outside_id, partition="test", source_record={"synthetic_case": True})
    require(outside["original_target_video_id"] == outside_id and outside["target_in_library"] is False
            and outside["target_action_index"] is None and outside["target_legal"] is False
            and outside["candidate_count"] == len(expected_legal[0]) and outside["reasons"],
            "Outside target was inserted, replaced, or lost its reason")
    check_snapshot(pool.at(legal_time), legal_day, expected_legal, count)
    require(0 in pool.at(legal_time).action_indices and 1 in pool.at(legal_time).query_indices,
            "PAD query zero accidentally removed real video/action zero")
    require(0 in pool.at(timestamp_at_noon(legal_day + timedelta(days=1))).action_indices,
            "Previously assessed/watched video was removed on the next step")
    overflow_time_cases = []
    for source_time in ("0001-01-01T00:00:00+14:00", "9999-12-31T23:59:59-12:00"):
        overflow_source = {"synthetic_case": True, "time": source_time,
                           "nested": {"original_metadata": ["retain"]}}
        original_source = copy.deepcopy(overflow_source)
        overflow_result = pool.assess_target("1593878400", "0", partition="test", source_record=overflow_source)
        expected_day = independent_day("1593878400")
        expected_pool = reference_candidates(rows, date.fromisoformat(expected_day))
        require(overflow_result["recommendation_date"] == expected_day
                and overflow_result["timestamp_status"] == "known"
                and overflow_result["target_in_library"] is True
                and overflow_result["target_action_index"] == 0
                and overflow_result["target_legal"] is True
                and overflow_result["candidate_count"] == len(expected_pool[0]),
                "Source time timezone overflow blocked timestamp-derived target legality")
        require(overflow_result["source_record"] == overflow_source == original_source,
                "Overflowing source time or original metadata was rewritten")
        require(overflow_result["diagnostics"]["source_time_date"] is None,
                "Overflowing source time was not retained as an unavailable diagnostic")
        overflow_time_cases.append({"source_time": source_time, "timestamp": "1593878400",
                                    "recommendation_date": expected_day, "target_legal": True,
                                    "source_record_preserved": True, "source_time_date": None})
    partition_rejections = 0
    for invocation in (lambda: pool.assess_target(legal_time, "0"),
                       lambda: pool.assess_target(legal_time, "0", partition="unsupported")):
        try:
            invocation()
        except (TypeError, ValueError):
            partition_rejections += 1
        else:
            raise ValueError("Missing/unsupported partition was accepted")
    for item in frozen_files:
        require(fingerprint(item["path"])["sha256"] == item["sha256"], "Frozen file changed during candidate tests")
    code_files = [fingerprint(CODE / name) for name in ("candidates.py", "video_library.py", "common.py")]
    evidence = {
        "status": "PASS", "started_at_beijing": started, "finished_at_beijing": now(),
        "scope": "Independent complete frozen-library set comparison at all upload-date boundaries plus synthetic timestamp/target API checks; no original target coverage scan",
        "frozen_library_id": manifest["library_id"], "frozen_M": count,
        "frozen_manifest": fingerprint(manifest_path), "frozen_input_files": frozen_files,
        "distinct_valid_upload_dates": len(upload_dates), "upload_boundary_scenarios": boundary_cases,
        "distinct_query_dates": len(query_days), "candidate_sets_checked": date_cases,
        "same_day_upload_exclusion_verified_for_all_dates": True,
        "next_day_upload_inclusion_verified_for_all_dates": True,
        "earlier_actions_remain_in_later_candidate_sets": True,
        "real_action_zero_is_not_PAD_query_zero": True,
        "PAD_UNK_excluded_from_real_query_candidates": True,
        "timestamp_manual_and_independent_datetime_cases": timezone_cases,
        "timestamp_unknown_cases": unknown_results,
        "known_empty_pool_distinguished_from_unknown": True,
        "synthetic_target_partition_cases": partition_cases,
        "missing_or_unsupported_partition_rejections": partition_rejections,
        "source_record_preserved_and_deepcopied": True,
        "original_date_time_and_order_flags_do_not_change_candidates": True,
        "outside_target_preserved_without_adding_library_member": True,
        "source_time_timezone_overflow_regressions": overflow_time_cases,
        "observed_synthetic_date_diagnostics": assessed["diagnostics"],
        "production_code": code_files, "independent_verifier": fingerprint(__file__), "python": sys.version,
        "limits": [
            "Expected candidate sets use direct datetime.date comparison over every frozen video, independent of production candidate helpers.",
            "Timestamp conversions use integer-second flooring, datetime UTC+08:00, and hardcoded midnight-boundary expectations; no float rounding is used for high-precision inputs.",
            "Target records and metadata in these API checks are explicitly synthetic; no full original target registry was scanned or rewritten.",
            "No training/validation/test coverage percentage, full candidate cache, scoring sample, or model training output was generated.",
            "The frozen library and existing evidence were read only."
        ],
    }
    with args.evidence.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(evidence, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"status": "PASS", "frozen_M": count, "upload_dates": len(upload_dates),
                      "boundary_scenarios": boundary_cases, "distinct_query_dates": len(query_days),
                      "evidence": args.evidence.resolve().as_posix()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
