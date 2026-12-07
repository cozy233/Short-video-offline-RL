"""Independently reconcile every original target and its shared candidate pool.

No production transformation or candidate module is imported. Source F1 and v2
trace streams are exhausted in lockstep, while target/output rows are compared
in their original order. No model or score-qualification result is produced.
"""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import csv
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, ROUND_FLOOR
import hashlib
from itertools import zip_longest
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "第二阶段/预处理数据"
SOURCE_RUN = DATA / "v2-2026-12-06-standalone"
ATTRIBUTE_RUN = DATA / "v2-video-attributes-2026-12-06-01"
LIBRARY = DATA / "v2-video-library-2026-12-07-01"
TARGETS = DATA / "原归属与原目标位置_2026-12-06/原目标位置登记.csv"
RAW = ROOT / "dataset/dataset/data/big_matrix.csv"
DAILY = ROOT / "dataset/dataset/data/item_daily_features.csv"
DENOMINATORS = {"train": 6998305, "validation": 137817, "test": 235846}
SOURCE_RECORDS = 12530806
TARGET_COLUMNS = ["source_id", "data_row_1based", "user_id", "user_id_normalized", "video_id",
                  "video_id_normalized", "timestamp", "timestamp_exact", "user_hash_bucket",
                  "fixed_user_group", "target_partition"]
POSITION_COLUMNS = TARGET_COLUMNS + ["date", "time", "representative_position", "merge_reason",
    "exclusion_reasons", "trace_retained", "recommendation_date", "timestamp_status", "candidate_count",
    "target_in_library", "target_action_index", "target_query_index", "target_legal", "target_upload_dt",
    "candidate_reasons_json", "position_problem_codes_json", "source_date_matches_recommendation_date",
    "source_time_date_matches_recommendation_date", "pool_empty"]
POOL_COLUMNS = ["recommendation_date", "candidate_count", "video_ids_json", "action_indices_json",
                "query_indices_json", "candidate_set_sha256"]
ATTRIBUTE_FILES = ["video_attributes_all.csv", "training_video_attributes.csv", "attribute_issues.csv", "content_tag_mapping.csv"]
ENCODING_FILES = ["video_library.csv", "action_to_video.csv", "query_to_video.csv", "category_vocabulary.csv", "special_tokens.json"]
BEIJING = timezone(timedelta(hours=8))
UTC_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def now():
    return datetime.now(BEIJING).isoformat()


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def packed(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def fingerprint(path):
    path = Path(path)
    first = path.stat()
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    last = path.stat()
    require((first.st_size, first.st_mtime_ns) == (last.st_size, last.st_mtime_ns), f"File changed while hashing: {path}")
    return {"path": path.resolve().as_posix(), "sha256": digest, "size_bytes": last.st_size, "mtime_ns": last.st_mtime_ns}


def csv_reader(stack, path, expected_header=None):
    stream = stack.enter_context(Path(path).open(encoding="utf-8-sig", newline="", buffering=1024 * 1024))
    reader = csv.reader(stream, strict=True)
    header = next(reader)
    require(len(header) == len(set(header)), f"Repeated CSV header: {path}")
    if expected_header is not None:
        require(header == expected_header, f"CSV schema differs: {path}")
    return reader, {name: index for index, name in enumerate(header)}, len(header)


def csv_dicts(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        for row in reader:
            require(None not in row and all(value is not None for value in row.values()), f"Malformed CSV: {path}")
            yield row


def normalized(text):
    require(text.isascii() and text.isdigit(), f"Invalid source identity: {text!r}")
    return text.lstrip("0") or "0"


def independent_day(timestamp):
    exact = Decimal(timestamp)
    require(exact.is_finite(), "Source timestamp is not finite")
    second = int(exact.to_integral_value(rounding=ROUND_FLOOR))
    return (UTC_EPOCH + timedelta(seconds=second)).astimezone(BEIJING).date()


def independent_uploads():
    found = defaultdict(set)
    count = 0
    for row in csv_dicts(DAILY):
        count += 1
        text = row["upload_dt"]
        try:
            value = datetime.strptime(text, "%Y-%m-%d").date()
        except ValueError:
            continue
        found[normalized(row["video_id"])].add(value)
    require(count == 343341 and len(found) == 10728 and all(len(values) == 1 for values in found.values()),
            "Locked source upload profile differs from independently checked version")
    return {key: next(iter(values)) for key, values in found.items()}, count


def independent_library(uploads):
    rows = list(csv_dicts(LIBRARY / "video_library.csv"))
    keys = [row["video_id"] for row in rows]
    require(len(set(keys)) == len(keys) and keys == sorted(keys, key=int), "Frozen video membership/order differs")
    actions = {row["video_id"]: int(row["action_index"]) for row in rows}
    require([actions[key] for key in keys] == list(range(len(keys))), "Frozen action indices differ")
    for row in rows:
        require(row["upload_dt_usable"] == "1" and uploads[row["video_id"]].isoformat() == row["upload_dt"],
                "Frozen upload date differs from independently regrouped source")
        require(int(row["query_index"]) == actions[row["video_id"]] + 1, "Frozen query index differs")
    return keys, actions


def expected_pool(day, library_keys, uploads):
    keys = [key for key in library_keys if uploads[key] < day]
    actions = [index for index, key in enumerate(library_keys) if uploads[key] < day]
    queries = [index + 1 for index in actions]
    signature = hashlib.sha256(packed([keys, actions, queries]).encode("utf-8")).hexdigest()
    return keys, actions, queries, signature


def json_codes(text, expected, label):
    actual = json.loads(text)
    require(isinstance(actual, list) and all(isinstance(value, str) for value in actual)
            and len(actual) == len(set(actual)) and set(actual) == set(expected), f"Reason codes differ: {label}")


def verify_positions(run_dir, uploads, library_keys, actions):
    pool_cache, codes_cache = {}, {}
    summaries = {partition: Counter() for partition in DENOMINATORS}
    reason_counts = {partition: Counter() for partition in DENOMINATORS}
    problem_counts = {partition: Counter() for partition in DENOMINATORS}
    source_ids, user_ids, calendar_dates = {}, {}, {}
    target_count, source_count, last_target_position = 0, 0, 0
    with ExitStack() as stack:
        raw, ri, raw_width = csv_reader(stack, RAW)
        trace, ti, trace_width = csv_reader(stack, SOURCE_RUN / "trace.csv")
        targets, _, target_width = csv_reader(stack, TARGETS, TARGET_COLUMNS)
        produced, _, output_width = csv_reader(stack, run_dir / "target_candidates.csv", POSITION_COLUMNS)
        target = next(targets, None)
        target_position = int(target[1]) if target is not None else None
        for position, pair in enumerate(zip_longest(raw, trace), 1):
            original, traced = pair
            require(original is not None and traced is not None, "Raw and trace stream lengths differ")
            require(len(original) == raw_width and len(traced) == trace_width, f"Source width differs: {position}")
            source_count += 1
            raw_user, raw_video = original[ri["user_id"]], original[ri["video_id"]]
            if raw_user not in user_ids:
                user_ids[raw_user] = normalized(raw_user)
            if raw_video not in source_ids:
                source_ids[raw_video] = normalized(raw_video)
            user, video = user_ids[raw_user], source_ids[raw_video]
            raw_timestamp, raw_date, raw_time = (original[ri[key]] for key in ("timestamp", "date", "time"))
            require(traced[ti["source_id"]] == "F1" and traced[ti["data_row_1based"]] == str(position)
                    and traced[ti["user_id_normalized"]] == user and traced[ti["video_id_normalized"]] == video
                    and traced[ti["date"]] == raw_date, f"Full trace/source alignment differs: {position}")
            if traced[ti["timestamp_exact"]] != raw_timestamp:
                require(Decimal(traced[ti["timestamp_exact"]]) == Decimal(raw_timestamp), f"Trace timestamp differs: {position}")
            if target_position is None or position < target_position:
                require(traced[ti["target_partition"]] == "", f"Trace target absent from original registry: {position}")
                continue
            require(position == target_position and position > last_target_position, "Original target order/key differs")
            require(len(target) == target_width and target[0] == "F1", "Original target schema/source differs")
            output = next(produced, None)
            require(output is not None and len(output) == output_width and output[:len(TARGET_COLUMNS)] == target,
                    f"Original target bytes/denominator lost: {position}")
            require(target[2:6] == [raw_user, user, raw_video, video] and target[6] == raw_timestamp,
                    f"Target original IDs/timestamp differ from F1: {position}")
            require(Decimal(target[7]) == Decimal(raw_timestamp)
                    and target[9] == traced[ti["fixed_user_group"]]
                    and target[10] == traced[ti["target_partition"]], f"Target/trace membership differs: {position}")
            partition = target[10]
            require(partition in summaries, "Unexpected target partition")
            day = independent_day(raw_timestamp)
            if day not in pool_cache:
                pool_cache[day] = expected_pool(day, library_keys, uploads)
            pool = pool_cache[day]
            candidate_count = len(pool[0])
            uploaded = uploads[video]
            action = actions.get(video)
            in_library = action is not None
            legal = in_library and uploaded < day
            reasons = []
            if not in_library:
                reasons.append("TARGET_OUTSIDE_LIBRARY")
            if uploaded == day:
                reasons.append("UPLOADED_SAME_DAY")
            elif uploaded > day:
                reasons.append("UPLOADED_AFTER_DAY")
            merge, excluded, retained, representative = (traced[ti[key]] for key in
                ("merge_reason", "exclusion_reasons", "retained", "representative_position"))
            problems = list(reasons)
            if merge:
                problems.append("TRACE_MERGED:" + merge)
            if excluded:
                problems.extend("TRACE_EXCLUDED:" + code for code in excluded.split("|"))
            if candidate_count == 0:
                problems.append("EMPTY_CANDIDATE_POOL")
            problems = list(dict.fromkeys(problems))
            for codes in (reasons, problems):
                signature = tuple(codes)
                if signature not in codes_cache:
                    codes_cache[signature] = packed(codes)
            if raw_date not in calendar_dates:
                calendar_dates[raw_date] = datetime.strptime(raw_date, "%Y%m%d").date()
            original_day = calendar_dates[raw_date]
            displayed_time = datetime.fromisoformat(raw_time)
            time_day = (displayed_time.astimezone(BEIJING) if displayed_time.tzinfo else displayed_time).date()
            tail = [raw_date, raw_time, representative, merge, excluded, retained, day.isoformat(), "known",
                    str(candidate_count), "1" if in_library else "0", "" if action is None else str(action),
                    "" if action is None else str(action + 1), "1" if legal else "0", uploaded.isoformat(),
                    codes_cache[tuple(reasons)], codes_cache[tuple(problems)],
                    "1" if original_day == day else "0", "1" if time_day == day else "0",
                    "1" if candidate_count == 0 else "0"]
            require(output[len(TARGET_COLUMNS):] == tail, f"Candidate/trace/diagnostic fields differ: {position}")
            summary = summaries[partition]
            summary.update(positions=1, legal=int(legal), uncovered=int(not legal), in_library=int(in_library),
                           outside_library=int(not in_library), trace_merged=int(bool(merge)),
                           trace_excluded=int(bool(excluded)), trace_retained=int(retained == "1"),
                           legal_merged=int(legal and bool(merge)), legal_excluded=int(legal and bool(excluded)),
                           candidate_reason_overlap=int(len(reasons) > 1), position_problem_overlap=int(len(problems) > 1),
                           source_date_mismatch=int(original_day != day), source_time_date_mismatch=int(time_day != day),
                           empty_pool=int(candidate_count == 0))
            reason_counts[partition].update(reasons)
            problem_counts[partition].update(problems)
            target_count += 1
            last_target_position = position
            target = next(targets, None)
            target_position = int(target[1]) if target is not None else None
            if target_count % 1_000_000 == 0:
                print(f"independent original targets: {target_count:,}; source positions: {source_count:,}", flush=True)
        require(source_count == SOURCE_RECORDS and target is None and next(produced, None) is None,
                "Source/trace streams not exhausted or target/output rows remain")
    require(target_count == sum(DENOMINATORS.values()), "Original target total differs")
    for partition, denominator in DENOMINATORS.items():
        require(summaries[partition]["positions"] == denominator
                and summaries[partition]["legal"] + summaries[partition]["uncovered"] == denominator,
                f"Original partition denominator lost: {partition}")
    observed_days = []
    for row in csv_dicts(run_dir / "candidate_sets.csv"):
        require(list(row) == POOL_COLUMNS, "Shared candidate pool schema differs")
        day = date.fromisoformat(row["recommendation_date"])
        require(day in pool_cache, "Shared pool contains a day absent from original targets")
        expected = pool_cache[day]
        require(int(row["candidate_count"]) == len(expected[0])
                and json.loads(row["video_ids_json"]) == expected[0]
                and json.loads(row["action_indices_json"]) == expected[1]
                and json.loads(row["query_indices_json"]) == expected[2]
                and row["candidate_set_sha256"] == expected[3], f"Shared candidate set differs: {day}")
        require(all(1 <= query <= len(library_keys) for query in expected[2]), "PAD/UNK entered shared candidates")
        observed_days.append(day)
    require(observed_days == sorted(pool_cache), "Shared pool days missing, repeated or not sorted")
    return {"raw_and_trace_positions_checked": source_count, "original_targets_checked": target_count,
            "partition_denominators": DENOMINATORS, "partitions": {k: dict(v) for k, v in summaries.items()},
            "candidate_reason_counts": {k: dict(v) for k, v in reason_counts.items()},
            "position_problem_counts": {k: dict(v) for k, v in problem_counts.items()},
            "shared_candidate_dates_checked": len(observed_days), "known_candidate_dates": [str(day) for day in observed_days],
            "candidate_legality_is_not_score_qualification": True}


def compare_summary(declared, checked, library_count):
    mapping = {"original_positions": "positions", "candidate_legal": "legal", "candidate_illegal": "uncovered",
               "merged_positions": "trace_merged", "excluded_positions": "trace_excluded",
               "empty_pool_positions": "empty_pool", "multiple_problem_positions": "position_problem_overlap",
               "source_date_mismatch_positions": "source_date_mismatch"}
    expected_partitions = {}
    for partition in DENOMINATORS:
        expected_partitions[partition] = {name: checked["partitions"][partition][source] for name, source in mapping.items()}
        expected_partitions[partition]["candidate_unknown"] = 0
    require(declared["raw_records"] == checked["raw_and_trace_positions_checked"]
            and declared["target_records"] == checked["original_targets_checked"]
            and declared["partitions"] == expected_partitions
            and declared["reason_counts"] == checked["candidate_reason_counts"]
            and declared["problem_counts"] == checked["position_problem_counts"]
            and declared["candidate_days"] == checked["shared_candidate_dates_checked"]
            and declared["frozen_M"] == library_count,
            "Production position summary differs from independent full-row counts")
    require(declared["candidate_legality_is_final_scoreability"] is False
            and declared["merged_or_excluded_positions_removed"] is False,
            "Production incorrectly equated candidate legality with scoreability or discarded source positions")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DATA / "v2-full-candidates-2026-12-07-01")
    parser.add_argument("--evidence", type=Path, default=ROOT / "第二阶段/统计依据/全量属性编码与逐位置候选独立核对_2026-12-07.json")
    args = parser.parse_args()
    require(not args.evidence.exists(), f"Refuse to overwrite evidence: {args.evidence}")
    started = now()
    run_path = args.run_dir / "run.json"
    run = load_json(run_path)
    require(run["status"] == "PASS" and run["official_library_replaced"] is False, "Production did not preserve official frozen library")
    require(run["original_target_registry_rewritten"] is False and run["upstream_files_modified"] is False
            and run["candidate_legality_is_final_scoreability"] is False and run["model_training_run"] is False,
            "Production scope flags claim rewritten inputs, final scoreability or model training")
    fingerprint_cache = {}

    def verified(reference):
        key = Path(reference["path"]).resolve().as_posix()
        if key not in fingerprint_cache:
            fingerprint_cache[key] = fingerprint(key)
        found = fingerprint_cache[key]
        require(found["sha256"] == reference["sha256"], f"Declared fingerprint differs: {key}")
        return found

    boundary_path = args.run_dir / "boundary.stage.json"
    require(Path(run["boundary_record"]["path"]).resolve() == boundary_path.resolve(), "Boundary evidence path differs")
    boundary_fp = verified(run["boundary_record"])
    boundary = load_json(boundary_path)
    require(boundary["status"] == "PASS" and boundary["full_processing_started"] is False, "Full processing began before passing boundaries")
    boundary_start = datetime.fromisoformat(boundary["started_at_beijing"])
    boundary_finish = datetime.fromisoformat(boundary["finished_at_beijing"])
    full_start = datetime.fromisoformat(run["full_started_at_beijing"])
    require(boundary_start <= boundary_finish <= full_start, "Boundary completion was not before full processing")
    expected_tests = {"test_video_attributes.py": 7, "test_video_library.py": 7,
                      "test_candidates.py": 9, "test_full_candidates.py": 7}
    observed_tests = {}
    for result in boundary["test_results"]:
        name = Path(result["test_code"]["path"]).name
        require(name in expected_tests and name not in observed_tests and result["exit_code"] == 0
                and result["tests"] == expected_tests[name], "Boundary suite count or result differs")
        require(boundary_start <= datetime.fromisoformat(result["started_at_beijing"])
                <= datetime.fromisoformat(result["finished_at_beijing"]) <= boundary_finish,
                "Boundary test execution time falls outside boundary phase")
        verified(result["test_code"])
        verified(result["log"])
        observed_tests[name] = result["tests"]
    require(observed_tests == expected_tests, "Required boundary suite missing")
    verified(run["config"])
    for item in run["code_and_tests"]:
        verified(item)
    before, after = run["protected_before"], run["protected_after"]
    require(set(before) == set(after), "Protected input set changed")
    protected = {}
    print("independent protection/stage SHA verification: start", flush=True)
    for name, initial in before.items():
        require(Path(name).resolve() == Path(initial["path"]).resolve()
                and Path(after[name]["path"]).resolve() == Path(initial["path"]).resolve()
                and initial["sha256"] == after[name]["sha256"], f"Protected input changed: {name}")
        current = verified(initial)
        verified(after[name])
        protected[Path(name).resolve().as_posix()] = current
    required_protection = {RAW, TARGETS, DAILY, SOURCE_RUN / "filtered_train.csv", SOURCE_RUN / "trace.csv",
                           ROOT / "dataset/dataset/data/item_categories.csv", LIBRARY / "library_manifest.json",
                           ROOT / "版本记录/训练视频库与编码冻结_2026-12-07.json"}
    required_protection.update(ATTRIBUTE_RUN / name for name in ATTRIBUTE_FILES)
    required_protection.update(LIBRARY / name for name in ENCODING_FILES)
    for name in ("split", "clean", "history", "frequency", "stats", "check"):
        stage_path = SOURCE_RUN / f"{name}.stage.json"
        required_protection.add(stage_path)
        required_protection.update(Path(item["path"]) for item in load_json(stage_path)["outputs"])
    require({path.resolve().as_posix() for path in required_protection}.issubset(protected),
            "Required upstream/stage/output/frozen reference was not protected")
    input_paths = {"raw": RAW, "targets": TARGETS, "trace": SOURCE_RUN / "trace.csv",
                   "filtered_train": SOURCE_RUN / "filtered_train.csv",
                   "category": ROOT / "dataset/dataset/data/item_categories.csv", "daily": DAILY}
    require(set(run["inputs"]) == set(input_paths), "Production input scope differs")
    for name, path in input_paths.items():
        require(Path(run["inputs"][name]["path"]).resolve() == path.resolve(), "Unexpected production input path")
        verified(run["inputs"][name])
    stages, previous_finish, reproductions = {}, full_start, []
    for name in ("attributes", "encodings", "positions"):
        path = args.run_dir / f"{name}.stage.json"
        require(Path(run["stages"][name]["path"]).resolve() == path.resolve(), "Stage evidence path differs")
        verified(run["stages"][name])
        stage = load_json(path)
        require(stage["status"] == "PASS", f"Production stage is not PASS: {name}")
        require(previous_finish <= datetime.fromisoformat(stage["started_at_beijing"])
                <= datetime.fromisoformat(stage["finished_at_beijing"]), "Full-stage chronology differs")
        previous_finish = datetime.fromisoformat(stage["finished_at_beijing"])
        stages[name] = stage
        if name == "positions":
            continue
        names = ATTRIBUTE_FILES if name == "attributes" else ENCODING_FILES
        accepted_directory = ATTRIBUTE_RUN if name == "attributes" else LIBRARY
        comparisons = stage["byte_comparisons"]
        require(len(comparisons) == len(names) and {item["filename"] for item in comparisons} == set(names),
                f"Reproduction manifest differs: {name}")
        for item in comparisons:
            filename = item["filename"]
            require(item["byte_identical"] is True
                    and Path(item["actual"]["path"]).resolve() == (args.run_dir / name / filename).resolve()
                    and Path(item["accepted_reference"]["path"]).resolve() == (accepted_directory / filename).resolve(),
                    f"Reproduction reference differs: {name}/{filename}")
            actual, accepted = verified(item["actual"]), verified(item["accepted_reference"])
            require(actual["sha256"] == accepted["sha256"], f"Reproduced bytes differ: {name}/{filename}")
            reproductions.append({"stage": name, "filename": filename, "sha256": actual["sha256"], "byte_identical": True})
    require(previous_finish <= datetime.fromisoformat(run["finished_at_beijing"]), "Run finished before its stages")
    expected_outputs = {args.run_dir / name for name in ("target_candidates.csv", "candidate_sets.csv")}
    expected_outputs.update(args.run_dir / "attributes" / name for name in ATTRIBUTE_FILES)
    expected_outputs.update(args.run_dir / "encodings" / name for name in ENCODING_FILES)
    require(len(run["outputs"]) == 11
            and {Path(item["path"]).resolve().as_posix() for item in run["outputs"]}
            == {path.resolve().as_posix() for path in expected_outputs}, "Production output scope differs")
    outputs = [verified(item) for item in run["outputs"]]
    require(len(stages["positions"]["outputs"]) == 2
            and {Path(item["path"]).name for item in stages["positions"]["outputs"]}
            == {"target_candidates.csv", "candidate_sets.csv"}, "Position-stage output manifest differs")
    for item in stages["positions"]["outputs"]:
        verified(item)
    print(f"protected {len(protected)} inputs and accepted references: SHA PASS; 30 boundary tests before full processing", flush=True)
    uploads, daily_rows = independent_uploads()
    library_keys, actions = independent_library(uploads)
    require(len(library_keys) == load_json(LIBRARY / "library_manifest.json")["M"] == 7261,
            "Official frozen library source scale differs")
    checked = verify_positions(args.run_dir, uploads, library_keys, actions)
    compare_summary(stages["positions"]["result"], checked, len(library_keys))
    compare_summary(run["result"], checked, len(library_keys))
    for item in fingerprint_cache.values():
        latest = Path(item["path"]).stat()
        require((latest.st_size, latest.st_mtime_ns) == (item["size_bytes"], item["mtime_ns"]),
                f"Input/output/code changed during independent verification: {item['path']}")
    evidence = {
        "status": "PASS", "started_at_beijing": started, "finished_at_beijing": now(),
        "scope": "Full original-target/F1/trace reconciliation, independent UTC+08:00 dates and F4 upload regrouping, all shared candidate sets, nine reproduced data files, and protected-input before/after SHA",
        "production_run_id": run["run_id"], "production_run": fingerprint(run_path),
        "boundary_record": boundary_fp, "boundary_tests_checked": observed_tests,
        "boundary_tests_total": sum(observed_tests.values()),
        "boundary_finished_before_full_started": True, "full_started_at_beijing": run["full_started_at_beijing"],
        "independently_read_daily_rows": daily_rows, "independently_regrouped_upload_videos": len(uploads),
        "frozen_M": len(library_keys), "independent_full_row_results": checked,
        "reproduced_files_checked": reproductions, "production_outputs_checked": outputs,
        "protected_before_after_and_current_sha_checked": protected,
        "protected_reference_count": len(protected), "all_protected_sha256_unchanged": True,
        "original_target_rows_and_values_preserved": True, "merged_and_excluded_positions_retained": True,
        "candidate_legality_is_final_scoreability": False, "official_library_replaced": False,
        "independent_verifier": fingerprint(__file__), "python": sys.version,
        "limits": [
            "Every F1 and trace position was read to exhaustion, and every original target's eleven original fields were compared as CSV string values; values were not replaced with merged representatives.",
            "Candidate legality was independently calculated from the frozen member set and unique valid upload dates regrouped from the original F4 table; same-day uploads are excluded.",
            "Candidate reasons and source-position issues may overlap; their counts must not be summed as mutually exclusive losses.",
            "A legal candidate can still belong to a merged or excluded source position. Final score qualification, complete sessions, model samples and training are not established here.",
            "The four attribute and five encoding reproductions are byte-checked against accepted artifacts; the encodings copy does not replace the official frozen library.",
            "All older inputs and evidence were read only, and evidence output refuses to overwrite an existing path."
        ],
    }
    with args.evidence.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(evidence, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(packed({"status": "PASS", "raw_and_trace_positions": checked["raw_and_trace_positions_checked"],
                  "original_targets": checked["original_targets_checked"], "shared_candidate_dates": checked["shared_candidate_dates_checked"],
                  "evidence": args.evidence.resolve().as_posix()}))


if __name__ == "__main__":
    main()
