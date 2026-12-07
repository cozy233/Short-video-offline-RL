"""Independent source, exact-time, denominator and rolling-preference checks.

The production transformation is deliberately not imported.  Accepted source
events are checked in full, then independent prefix sums and rolling category
weights reconstruct every original target's state.  Evidence paths are new.
"""
from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import Counter
import csv
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation, localcontext
import gzip
import hashlib
from itertools import groupby, zip_longest
import json
import math
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "第二阶段/预处理数据"
SOURCE = DATA / "v2-2026-12-06-standalone"
ATTRIBUTES = DATA / "v2-video-attributes-2026-12-06-01/video_attributes_all.csv"
LIBRARY = DATA / "v2-video-library-2026-12-07-01"
DENOMINATORS = {"train": 6998305, "validation": 137817, "test": 235846}
TRACE_COLUMNS = ("source_id", "data_row_1based", "user_id_normalized", "video_id_normalized",
                 "timestamp_exact", "fixed_user_group", "target_partition", "date",
                 "representative_position", "merge_reason", "exclusion_reasons", "retained")
TARGET_COLUMNS = TRACE_COLUMNS + ("h", "h_status", "h_reason")
BEIJING = timezone(timedelta(hours=8))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def now():
    return datetime.now(BEIJING).isoformat()


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def fingerprint(path):
    path = Path(path)
    before = path.stat()
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    after = path.stat()
    require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns),
            f"File changed while hashing: {path}")
    return {"path": path.resolve().as_posix(), "sha256": digest,
            "size_bytes": after.st_size, "mtime_ns": after.st_mtime_ns}


def rows(path):
    path = Path(path)
    if path.suffix == ".gz":
        stream = gzip.open(path, "rt", encoding="utf-8-sig", newline="")
    else:
        stream = path.open(encoding="utf-8-sig", newline="", buffering=1024 * 1024)
    with stream:
        reader = csv.DictReader(stream, strict=True)
        require(reader.fieldnames and len(reader.fieldnames) == len(set(reader.fieldnames)),
                f"Missing/repeated CSV header: {path}")
        for number, row in enumerate(reader, 2):
            require(None not in row and all(value is not None for value in row.values()),
                    f"Malformed CSV row: {path}:{number}")
            yield row


def finite(text, positive=False):
    try:
        value = Decimal(str(text))
    except (InvalidOperation, TypeError, ValueError):
        return None
    return value if value.is_finite() and (value > 0 if positive else value >= 0) else None


def numeric_equal(actual, expected, label):
    value = finite(actual)
    tolerance = max(Decimal(1), abs(Decimal(expected))) * Decimal("1e-25")
    require(value is not None and abs(value - Decimal(expected)) <= tolerance,
            f"Numeric value differs for {label}: {actual!r} != {expected!r}")


def encoded_categories(attribute):
    try:
        labels = json.loads(attribute.get("category_ids_json", "[]")) if attribute else []
    except (ValueError, TypeError):
        labels = []
    usable = bool(attribute and attribute.get("category_usable") == "1" and isinstance(labels, list))
    known = tuple(sorted({label for label in labels if type(label) is int and 0 <= label < 31})) if usable else ()
    bits = [0] * 32
    for label in known:
        bits[label] = 1
    if not usable or not labels or any(type(label) is not int or not 0 <= label < 31 for label in labels):
        bits[31] = 1
    return labels if isinstance(labels, list) else [], known, bits, int(usable and bool(known))


def independently_load_references():
    attributes = {row["video_id"]: row for row in rows(ATTRIBUTES)}
    frozen = list(rows(LIBRARY / "video_library.csv"))
    manifest = load_json(LIBRARY / "library_manifest.json")
    require(manifest["frozen"] is True and len(frozen) == manifest["M"] == 7261,
            "Official frozen library size/status differs")
    ids = [row["video_id"] for row in frozen]
    require(ids == sorted(set(ids), key=int), "Frozen member order/uniqueness differs")
    queries = {}
    for index, row in enumerate(frozen):
        require(int(row["action_index"]) == index and int(row["query_index"]) == index + 1,
                "Frozen mappings are not continuous")
        queries[row["video_id"]] = index + 1
    require(queries.get("0") == 1, "Real source video zero is not frozen query one")
    return attributes, queries, len(frozen)


def verify_events(run_dir, attributes, queries, M):
    """Compare every persisted event with immutable quality source values."""
    counts, last = Counter(), 0
    categories_by_video = {video: encoded_categories(attribute) for video, attribute in attributes.items()}
    for source, output in zip_longest(rows(SOURCE / "quality.csv"), rows(run_dir / "history_events.csv.gz")):
        require(source is not None and output is not None, "Quality/event row count differs")
        position = int(source["data_row_1based"])
        require(position > last, "Quality events are not in unique source-position order")
        last = position
        for key in ("source_id", "data_row_1based", "user_id_normalized", "timestamp_exact"):
            require(output[key] == source[key], f"Event source field differs at {position}: {key}")
        video = source["video_id_normalized"]
        require(output["video_id"] == video and int(output["query_index"]) == queries.get(video, M + 1),
                f"Event identity/query differs: {position}")
        require(output["original_video_id"] == source["video_id"], f"Original event ID text differs: {position}")
        categories, known, bits, usable = categories_by_video.get(video, ([], (), [0] * 31 + [1], 0))
        require(json.loads(output["category_ids_json"]) == categories
                and json.loads(output["category_bits_json"]) == bits
                and int(output["category_usable"]) == usable, f"Event categories differ: {position}")
        for field, flag, positive in (("play_duration_seconds", "play_duration_usable", False),
                                      ("video_duration_seconds", "video_duration_usable", True),
                                      ("watch_ratio", "watch_ratio_usable", False)):
            expected = finite(source[field], positive)
            valid = source[flag] == "1" and expected is not None
            require(int(output[flag]) == int(valid), f"Event usable flag differs: {position}/{flag}")
            if field == "watch_ratio":
                require(output[field] == source[field], f"Original watch_ratio was overwritten: {position}")
            elif valid:
                require(Decimal(output[field]) == expected, f"Event seconds differ: {position}/{field}")
            else:
                require(output[field] in ("", "0"), f"Unavailable event field has unmarked content: {position}/{field}")
            counts[flag] += int(valid)
            counts[field + "_zero"] += int(valid and expected == 0)
        attribute = attributes.get(video, {})
        usable_length = attribute.get("content_length_usable", "0") == "1"
        expected_length = attribute.get("content_length_seconds", "0") if usable_length else "0"
        require(int(output["content_length_usable"]) == int(usable_length)
                and Decimal(output["content_length_seconds"]) == Decimal(expected_length),
                f"Content length source differs: {position}")
        counts["events"] += 1
        counts["outside_library"] += int(video not in queries)
        counts["real_video_zero"] += int(video == "0")
        counts["known_category"] += int(bool(known))
        counts["watch_ratio_above_one"] += int(source["watch_ratio_usable"] == "1"
                                                  and finite(source["watch_ratio"]) is not None
                                                  and Decimal(source["watch_ratio"]) > 1)
        if counts["events"] % 500000 == 0:
            print(f"checked source events: {counts['events']:,}", flush=True)
    require(counts["events"] == 11562780, "Locked retained event denominator differs")
    return dict(counts)


def prepare_user(events, M):
    events.sort(key=lambda event: Decimal(event["timestamp_exact"]))
    times = [Decimal(event["timestamp_exact"]) for event in events]
    require(len(set(times)) == len(times), "Retained same-time history requires explicit unordered treatment")
    prefixes = {key: [0] for key in ("play_count", "watch_count", "video_count", "pair_count", "reached_count",
                                    "category_count", "oov_count", "preference_valid")}
    prefixes.update({key: [Decimal(0)] for key in ("play_sum", "watch_sum", "preference_weight")})
    contributions = []
    for event in events:
        play = finite(event["play_duration_seconds"]) if event["play_duration_usable"] == "1" else None
        video = finite(event["video_duration_seconds"], True) if event["video_duration_usable"] == "1" else None
        watch = finite(event["watch_ratio"]) if event["watch_ratio_usable"] == "1" else None
        labels = json.loads(event["category_ids_json"]) if event["category_usable"] == "1" else []
        known = tuple(sorted({label for label in labels if type(label) is int and 0 <= label < 31}))
        pref_valid = watch is not None and bool(known)
        increments = {"play_count": int(play is not None), "watch_count": int(watch is not None),
                      "video_count": int(video is not None), "pair_count": int(play is not None and video is not None),
                      "reached_count": int(play is not None and video is not None and play >= video),
                      "category_count": int(bool(known)), "oov_count": int(int(event["query_index"]) == M + 1),
                      "play_sum": play or Decimal(0), "watch_sum": watch or Decimal(0),
                      "preference_valid": int(pref_valid), "preference_weight": watch if pref_valid else Decimal(0)}
        for key, values in prefixes.items():
            values.append(values[-1] + increments[key])
        contributions.append((known, watch / len(known)) if pref_valid else ((), Decimal(0)))
    return events, times, prefixes, contributions


def compare_target_state(row, events, times, prefixes, contributions, observation_start, rolling):
    """Use independent exact-time indices, prefix sums and category weights."""
    t = Decimal(row["timestamp_exact"])
    stop = bisect_left(times, t)
    first = max(0, stop - 10)
    start5 = bisect_left(times, t - Decimal(432000))
    selected = events[first:stop]
    n = len(selected)
    delta = lambda key: prefixes[key][stop] - prefixes[key][first]
    expect_arrays = {
        "sequence_positions_json": [None] * (10 - n) + [int(event["data_row_1based"]) for event in selected],
        "sequence_video_ids_json": [None] * (10 - n) + [event["video_id"] for event in selected],
        "sequence_query_indices_json": [0] * (10 - n) + [int(event["query_index"]) for event in selected],
        "sequence_history_mask_json": [0] * (10 - n) + [1] * n,
    }
    for key, expected in expect_arrays.items():
        require(json.loads(row[key]) == expected, f"{key} differs at {row['data_row_1based']}")
    integer_expected = {"h": stop, "sequence_real_count": n, "sequence_order_available": 1,
                        "play_valid_count": delta("play_count"), "watch_ratio_valid_count": delta("watch_count"),
                        "video_duration_valid_count": delta("video_count"), "duration_pair_valid_count": delta("pair_count"),
                        "reached_length_count": delta("reached_count"), "sequence_category_valid_count": delta("category_count"),
                        "sequence_oov_count": delta("oov_count"), "preference_history_count": stop - start5,
                        "preference_valid_count": prefixes["preference_valid"][stop] - prefixes["preference_valid"][start5],
                        "observation_start_limited": int(t - Decimal(432000) < observation_start)}
    for key, expected in integer_expected.items():
        require(int(row[key]) == expected, f"{key} differs at {row['data_row_1based']}: {row[key]} != {expected}")
    for sum_key, mean_key, available_key, count_key, prefix_key in (
        ("play_seconds_sum", "mean_play_seconds", "mean_play_available", "play_valid_count", "play_sum"),
        ("watch_ratio_sum", "mean_watch_ratio", "mean_watch_ratio_available", "watch_ratio_valid_count", "watch_sum"),
    ):
        total, count = delta(prefix_key), integer_expected[count_key]
        numeric_equal(row[sum_key], total, sum_key)
        numeric_equal(row[mean_key], total / count if count else 0, mean_key)
        require(int(row[available_key]) == int(count > 0), f"{available_key} differs")
    pair_count = integer_expected["duration_pair_valid_count"]
    numeric_equal(row["reached_length_fraction"], Decimal(integer_expected["reached_length_count"]) / pair_count if pair_count else 0,
                  "reached_length_fraction")
    require(int(row["reached_length_available"]) == int(pair_count > 0), "Length-ratio availability differs")
    pref_weight = prefixes["preference_weight"][stop] - prefixes["preference_weight"][start5]
    numeric_equal(row["preference_weight_sum"], pref_weight, "preference_weight_sum")
    left, right, weights = rolling
    while right < stop:
        labels, share = contributions[right]
        for label in labels:
            weights[label] += share
        right += 1
    while left < start5:
        labels, share = contributions[left]
        for label in labels:
            weights[label] -= share
        left += 1
    rolling[0], rolling[1] = left, right
    available = pref_weight > 0
    require(int(row["preference_available"]) == int(available), "Preference availability differs")
    actual = json.loads(row["category_preference_json"])
    require(isinstance(actual, list) and len(actual) == 31, "Preference vector shape differs")
    expected = [float(weight / pref_weight) if available else 0.0 for weight in weights]
    require(all(type(value) in (int, float) and math.isfinite(value) and abs(value - expected[index]) <= 1e-12
                for index, value in enumerate(actual)), f"Category preference differs at {row['data_row_1based']}")
    require(math.isclose(sum(actual), 1.0 if available else 0.0, abs_tol=2e-11), "Preference does not normalize")
    expected_codes = []
    if not integer_expected["play_valid_count"]:
        expected_codes.append("NO_VALID_PLAY_DURATION")
    if not integer_expected["watch_ratio_valid_count"]:
        expected_codes.append("NO_VALID_WATCH_RATIO")
    if not pair_count:
        expected_codes.append("NO_VALID_DURATION_PAIR")
    if not integer_expected["preference_valid_count"]:
        expected_codes.append("NO_VALID_CATEGORY_FEEDBACK_IN_5D")
    elif not available:
        expected_codes.append("ZERO_PREFERENCE_WEIGHT")
    require(json.loads(row["feature_issue_codes_json"]) == expected_codes,
            f"Feature issue reasons differ: {row['data_row_1based']}")
    return integer_expected


def independently_session_map(trace):
    """Use the complete source timeline, retaining all anomaly break positions."""
    sessions, session, segment, previous, pending = {}, 1, 1, None, False
    ordered = sorted(trace, key=lambda row: Decimal(row["timestamp_exact"]))
    for timestamp, batch_iterator in groupby(ordered, key=lambda row: Decimal(row["timestamp_exact"])):
        batch = list(batch_iterator)
        new_session = previous is not None and timestamp - previous > 3600
        session += int(new_session)
        excluded_group = any(bool(row["exclusion_reasons"]) for row in batch)
        broken = previous is None or new_session or pending or excluded_group
        if previous is not None and (new_session or pending) and not excluded_group:
            segment += 1
        for row in batch:
            sessions[int(row["data_row_1based"])] = {
                "session_id": str(session), "trajectory_segment_id": "" if excluded_group else str(segment),
                "trajectory_break_before": str(int(broken)), "at_exclusion_break": str(int(excluded_group)),
            }
        previous, pending = timestamp, excluded_group
    return sessions


def grouped_rows(path):
    seen = set()
    for user, iterator in groupby(rows(path), key=lambda row: row["user_id_normalized"]):
        require(user not in seen, f"Noncontiguous user: {path}/{user}")
        seen.add(user)
        yield user, list(iterator)


def accumulate_target(counter, reasons, row, expected):
    counter["original_positions"] += 1
    conditions = {
        "history_zero": expected["h"] == 0, "history_lt10": expected["h"] < 10,
        "history_between1and9": 0 < expected["h"] < 10,
        "play_unavailable": not expected["play_valid_count"],
        "watch_ratio_unavailable": not expected["watch_ratio_valid_count"],
        "video_duration_unavailable": not expected["video_duration_valid_count"],
        "category_unavailable": not expected["sequence_category_valid_count"],
        "duration_pair_unavailable": not expected["duration_pair_valid_count"],
        "preference_unavailable": row["preference_available"] == "0",
        "observation_start_limited": bool(expected["observation_start_limited"]),
        "sequence_with_oov": expected["sequence_oov_count"] > 0,
        "excluded_positions": bool(row["exclusion_reasons"]), "merged_positions": bool(row["merge_reason"]),
        "at_exclusion_break": row["at_exclusion_break"] == "1",
    }
    for key, value in conditions.items():
        counter[key] += int(value)
    for key in ("sequence_real_count", "play_valid_count", "watch_ratio_valid_count", "video_duration_valid_count",
                "duration_pair_valid_count", "sequence_category_valid_count", "sequence_oov_count"):
        counter["sum_" + key] += expected[key]
    codes = set(json.loads(row["feature_issue_codes_json"]))
    codes.update(filter(None, row["exclusion_reasons"].split("|")))
    for code in codes:
        reasons[code] += 1
    counter["positions_with_any_registered_reason"] += int(bool(codes))


def verify_targets(run_dir, M, observation_start):
    counts = {partition: Counter() for partition in DENOMINATORS}
    reasons = {partition: Counter() for partition in DENOMINATORS}
    source_count = target_count = event_count = user_count = 0
    low = high = None
    streams = {
        "events": iter(grouped_rows(run_dir / "history_events.csv.gz")),
        "members": iter(grouped_rows(SOURCE / "history_members.csv")),
        "originals": iter(grouped_rows(SOURCE / "target_h.csv")),
        "produced": iter(grouped_rows(run_dir / "target_features.csv.gz")),
    }
    cursors = {name: next(stream, None) for name, stream in streams.items()}
    for user, trace in grouped_rows(SOURCE / "trace.csv"):
        blocks = {}
        for name, stream in streams.items():
            current = cursors[name]
            blocks[name] = current[1] if current is not None and current[0] == user else []
            if blocks[name]:
                cursors[name] = next(stream, None)
        events, members, originals, produced = (blocks[name] for name in ("events", "members", "originals", "produced"))
        for row in trace:
            source_count += 1
            require(row["source_id"] == "F1" and int(row["data_row_1based"]) == source_count,
                    "All-original trace key/order differs")
            t = Decimal(row["timestamp_exact"])
            require(t.is_finite(), "Nonfinite source timestamp")
            low = t if low is None or t < low else low
            high = t if high is None or t > high else high
        source_events = {int(row["data_row_1based"]): row for row in trace if row["retained"] == "1"}
        require(len(source_events) == len(events) == len(members), f"Retained event/member count differs: {user}")
        require({int(row["data_row_1based"]) for row in events} == set(source_events), f"Event membership differs: {user}")
        events, times, prefixes, contributions = prepare_user(events, M)
        index_by_position = {int(event["data_row_1based"]): index for index, event in enumerate(events)}
        for event in events:
            position = int(event["data_row_1based"])
            traced = source_events[position]
            require(event["timestamp_exact"] == traced["timestamp_exact"] and event["video_id"] == traced["video_id_normalized"],
                    f"Event/trace values differ: {position}")
            require(int(event["h"]) == index_by_position[position], f"Event h differs: {position}")
        for member in members:
            position = int(member["data_row_1based"])
            require(position in index_by_position and int(member["h"]) == index_by_position[position]
                    and member["timestamp_exact"] == events[index_by_position[position]]["timestamp_exact"],
                    f"Registered historical member/h differs: {position}")
        original_map = {int(row["data_row_1based"]): row for row in trace if row["target_partition"]}
        require(len(original_map) == len(originals) == len(produced), f"Original target count differs: {user}")
        require({int(row["data_row_1based"]) for row in originals} == set(original_map), f"Original target membership differs: {user}")
        require(len({int(row["data_row_1based"]) for row in produced}) == len(produced), "Repeated output target key")
        for original, output in zip(originals, produced):
            position = int(original["data_row_1based"])
            require(all(output[name] == original[name] for name in TARGET_COLUMNS), f"Original target fields/h changed: {position}")
            require(all(original[name] == original_map[position][name] for name in TRACE_COLUMNS), f"Target/trace mismatch: {position}")
        sessions = independently_session_map(trace)
        rolling = [0, 0, [Decimal(0)] * 31]
        for output in sorted(produced, key=lambda row: Decimal(row["timestamp_exact"])):
            position = int(output["data_row_1based"])
            expected = compare_target_state(output, events, times, prefixes, contributions, observation_start, rolling)
            require(all(output[key] == value for key, value in sessions[position].items()), f"Session/break state differs: {position}")
            partition = output["target_partition"]
            require(partition in counts, "Unknown target partition")
            accumulate_target(counts[partition], reasons[partition], output, expected)
        user_count += 1
        target_count += len(produced)
        event_count += len(events)
        if user_count % 100 == 0:
            print(f"independent targets: users={user_count:,} events={event_count:,} targets={target_count:,}", flush=True)
    require(all(current is None for current in cursors.values()), "An input/output has unconsumed users")
    require(source_count == 12530806 and event_count == 11562780 and user_count == 7176,
            "Locked source/event/user denominators differ")
    require({part: counter["original_positions"] for part, counter in counts.items()} == DENOMINATORS,
            "Original target partition denominators differ")
    require(low == observation_start, "Declared observation start is not the full original trace minimum")
    return {"users": user_count, "original_trace_positions": source_count, "history_events": event_count,
            "original_targets": target_count, "minimum_timestamp_exact": str(low), "maximum_timestamp_exact": str(high),
            "by_partition": {part: dict(counter) for part, counter in counts.items()},
            "reason_counts": {part: dict(counter) for part, counter in reasons.items()}}


def verify_summary(summary, checked):
    for key in ("users", "history_events", "original_targets"):
        require(summary[key] == checked[key], f"Summary {key} differs")
    for partition, counter in checked["by_partition"].items():
        actual = summary["by_partition"][partition]
        for key, value in counter.items():
            require(actual.get(key, 0) == value, f"Summary count differs: {partition}/{key}")
        n = DENOMINATORS[partition]
        require(actual["position_denominator"] == actual["reason_denominator"] == n,
                f"Summary denominator differs: {partition}")
        require(actual["history_slot_denominator"] == counter["sum_sequence_real_count"], "History-slot denominator differs")
        require(actual["reason_counts"] == checked["reason_counts"][partition], f"Reason counts differ: {partition}")
        for key, ratio in actual["position_ratios"].items():
            value = counter.get(key, 0)
            require(ratio["numerator"] == value and ratio["denominator"] == n
                    and math.isclose(ratio["ratio"], value / n, abs_tol=1e-15), f"Position ratio differs: {partition}/{key}")
        for field, valid_count in (("play_duration", "play_valid_count"), ("watch_ratio", "watch_ratio_valid_count"),
                                   ("video_duration", "video_duration_valid_count"), ("duration_pair", "duration_pair_valid_count"),
                                   ("category", "sequence_category_valid_count")):
            ratio = actual["field_unavailable_history_slots"][field]
            denominator = counter["sum_sequence_real_count"]
            numerator = denominator - counter["sum_" + valid_count]
            require(ratio["numerator"] == numerator and ratio["denominator"] == denominator,
                    f"Field-invalid history-slot count differs: {partition}/{field}")
            require(ratio["ratio"] is None if not denominator else math.isclose(ratio["ratio"], numerator / denominator, abs_tol=1e-15),
                    f"Field-invalid history-slot ratio differs: {partition}/{field}")
    require(summary["reason_counts_can_overlap"] is True, "Overlapping reason caveat missing")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    args = parser.parse_args()
    require(not args.evidence.exists(), "Evidence path already exists; refuse overwrite")
    started = now()
    run_path = args.run_dir / "run.json"
    run, summary = load_json(run_path), load_json(args.run_dir / "summary.json")
    require(run["status"] == "PASS" and run["parameters"]["upstream_run_id"] == SOURCE.name,
            "Production status/upstream differs")
    require(run["parameters"]["history_limit"] == 10 and run["parameters"]["preference_window_seconds"] == 432000
            and run["parameters"]["session_gap_seconds"] == 3600 and run["parameters"]["decimal_precision"] == 80
            and run["parameters"]["sequence_padding"] == "left", "Confirmed production parameters differ")
    require(run["result"] == summary and run["protected_inputs_unchanged"] is True,
            "Production summary/protected-input declaration differs")
    cache = {}

    def verified(record):
        key = Path(record["path"]).resolve().as_posix()
        if key not in cache:
            cache[key] = fingerprint(key)
        require(cache[key]["sha256"] == record["sha256"] and cache[key]["size_bytes"] == record["size_bytes"],
                f"Registered SHA/size differs: {key}")
        return cache[key]

    declared = {}
    for stage_name in ("clean", "history", "check"):
        stage = load_json(SOURCE / f"{stage_name}.stage.json")
        require(stage["status"] == "PASS" and stage["run_id"] == SOURCE.name, "Source stage not accepted")
        declared.update({Path(item["path"]).name: item for item in stage.get("outputs", [])})
    attribute_run = load_json(ATTRIBUTES.parent / "run.json")
    require(attribute_run["status"] == "PASS" and attribute_run["upstream_run_id"] == SOURCE.name,
            "Accepted attributes are not bound to standalone")
    declared.update({Path(item["path"]).name: item for item in attribute_run["outputs"]})
    paths = {name: SOURCE / name for name in ("quality.csv", "trace.csv", "history_members.csv", "target_h.csv")}
    paths["video_attributes_all.csv"] = ATTRIBUTES
    for name, path in paths.items():
        require(Path(run["inputs"][name]["path"]).resolve() == path.resolve(), f"Locked input path differs: {name}")
        require(run["inputs"][name]["sha256"] == declared[name]["sha256"], f"Accepted input SHA binding differs: {name}")
    input_records = [verified(item) for item in run["inputs"].values()]
    manifest = load_json(LIBRARY / "library_manifest.json")
    require(manifest["frozen"] is True, "Official library is not frozen")
    for item in manifest["data_outputs"]:
        verified(item)
    output_names = {Path(item["path"]).name for item in run["outputs"]}
    require(output_names == {"history_events.csv.gz", "target_features.csv.gz", "summary.json", "boundary_tests.json"},
            "Output manifest differs")
    output_records = [verified(item) for item in run["outputs"]]
    for item in run["snapshots"]:
        verified(item)
    boundary_fp = verified(run["boundary_tests"])
    boundary = load_json(boundary_fp["path"])
    require(boundary["status"] == "PASS" and boundary["returncode"] == 0,
            "Boundary test execution did not pass")
    matched = re.search(r"Ran\s+(\d+)\s+tests?\s+in", boundary.get("stderr", "") + boundary.get("stdout", ""))
    require(matched is not None and int(matched.group(1)) > 0, "Boundary test count is absent")
    require(datetime.fromisoformat(boundary["finished_at_beijing"]) <= datetime.fromisoformat(run["full_started_at_beijing"]),
            "Full run started before small-example tests finished")
    verified(boundary["test_source"])
    print(f"input/output SHA PASS; {matched.group(1)} small-example tests preceded full generation", flush=True)
    attributes, queries, M = independently_load_references()
    event_checks = verify_events(args.run_dir, attributes, queries, M)
    with localcontext() as context:
        context.prec = 80
        checked = verify_targets(args.run_dir, M, Decimal(run["observation_start_exact"]))
    verify_summary(summary, checked)
    for item in cache.values():
        latest = Path(item["path"]).stat()
        require((latest.st_size, latest.st_mtime_ns) == (item["size_bytes"], item["mtime_ns"]),
                f"Verified file changed during checking: {item['path']}")
    evidence = {
        "status": "PASS", "started_at_beijing": started, "finished_at_beijing": now(),
        "production_run_id": run["run_id"], "production_run": fingerprint(run_path),
        "scope": "Every retained source event and every original target; independently recomputed ten-record fields/denominators and all 31 five-day preference components, exact-time boundaries, original h/membership, sessions and anomaly breaks",
        "event_source_checks": event_checks, "independent_full_row_results": checked,
        "boundary_tests_total": int(matched.group(1)), "boundary_finished_before_full_started": True,
        "boundary_record": boundary_fp, "inputs_checked": input_records, "outputs_checked": output_records,
        "verified_file_count": len(cache), "all_registered_sha256_match": True,
        "original_target_positions_and_denominators_preserved": True,
        "preference_absolute_comparison_tolerance": 1e-12,
        "independent_verifier": fingerprint(__file__), "python": sys.version,
        "limits": ["This validates user features and explicit session/break boundaries; complete-session eligibility, final score qualification and model training are not assessed.",
                   "Historical feedback visibility follows the approved project sequential-interaction assumption, not independently established collection semantics.",
                   "Observation-start flags refer to the full original trace minimum, not each user's first observed interaction.",
                   "Reason counts may overlap and must not be added as mutually exclusive losses.",
                   "Evidence output refuses to overwrite an existing path; all accepted inputs remain read only."],
    }
    with args.evidence.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(evidence, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"status": "PASS", "original_targets": checked["original_targets"],
                      "history_events": checked["history_events"], "evidence": args.evidence.resolve().as_posix()}), flush=True)


if __name__ == "__main__":
    main()
