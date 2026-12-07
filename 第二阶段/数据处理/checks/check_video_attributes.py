"""Independently regroup raw sources and reconcile video-attribute outputs.

Imports no production code. Training counts use locked upstream frequencies;
this verifier does not claim a second scan of filtered_train.csv.
"""
import argparse
import ast
from collections import Counter, defaultdict
import csv
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[3]
EMPTY = {"", "na", "n/a", "nan", "null", "none", "<na>"}
FILES = {"video_attributes_all.csv", "training_video_attributes.csv", "content_tag_mapping.csv", "attribute_issues.csv"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def fingerprint(path):
    path = Path(path)
    before = path.stat()
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    after = path.stat()
    require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns), f"File changed: {path}")
    return {"path": path.resolve().as_posix(), "sha256": digest, "size_bytes": after.st_size, "mtime_ns": after.st_mtime_ns}


def table(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        require(reader.fieldnames and len(reader.fieldnames) == len(set(reader.fieldnames)), f"Bad headers: {path}")
        for position, row in enumerate(reader, 1):
            require(None not in row and all(v is not None for v in row.values()), f"Bad CSV: {path}:{position}")
            yield position, row


def identity(value):
    require(re.fullmatch("[0-9]+", value), f"Invalid video ID: {value!r}")
    return str(int(value))


def absent(value):
    return value.strip().lower() in EMPTY


def parsed(field, text):
    if absent(text):
        return None, "missing", 0
    if field == "category":
        try:
            value = ast.literal_eval(text)
            if not isinstance(value, list) or any(type(x) is not int or x < 0 for x in value):
                raise ValueError("schema")
            if not value:
                return None, "empty_list", 0
            return tuple(sorted(set(value))), "valid", len(value) - len(set(value))
        except (ValueError, SyntaxError):
            return None, "parse_failed", 0
    if field == "upload":
        try:
            if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", text):
                raise ValueError("schema")
            return datetime.strptime(text, "%Y-%m-%d").date().isoformat(), "valid", 0
        except ValueError:
            return None, "invalid", 0
    try:
        value = Decimal(text)
    except InvalidOperation:
        return None, "invalid", 0
    if not value.is_finite():
        return None, "nonfinite", 0
    return (value, "valid", 0) if value > 0 else (None, "nonpositive", 0)


def number(value):
    text = format(value, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def status(values, states, present):
    if not present:
        return "source_absent"
    if len(values) > 1:
        return "conflict"
    if not values:
        return "no_valid_value"
    return "unique_valid_with_incomplete_rows" if sum(states.values()) > states["valid"] else "unique_valid"


def independent_sources(category, daily):
    groups = defaultdict(lambda: {"category": [], "daily": []})
    counts, pair_rows = Counter(), Counter()
    id_names, name_ids, pair_videos = defaultdict(set), defaultdict(set), defaultdict(set)
    for pos, row in table(category):
        groups[identity(row["video_id"])]["category"].append((pos, row["feat"]))
        counts["category_records"] += 1
    for pos, row in table(daily):
        key = identity(row["video_id"])
        parts = tuple(row[c] for c in ("date", "upload_dt", "video_duration", "video_tag_id", "video_tag_name"))
        groups[key]["daily"].append((pos, parts))
        pair = parts[3:]
        if not any(absent(x) for x in pair):
            id_names[pair[0]].add(pair[1])
            name_ids[pair[1]].add(pair[0])
            pair_rows[pair] += 1
            pair_videos[pair].add(key)
        counts["daily_records"] += 1
    mapping = [{"video_tag_id": p[0], "video_tag_name": p[1], "daily_rows": n,
                "video_count": len(pair_videos[p]), "names_for_id": len(id_names[p[0]]),
                "ids_for_name": len(name_ids[p[1]])} for p, n in sorted(pair_rows.items())]
    return groups, counts, id_names, name_ids, mapping


def expected_row(key, source, id_names, name_ids):
    row, issues = {"video_id": key}, []
    records = {"category": source["category"],
               "upload": [(p, v[1]) for p, v in source["daily"]],
               "length": [(p, v[2]) for p, v in source["daily"]]}
    for field, source_records in records.items():
        states, values, raw = Counter(), set(), set()
        duplicate_labels = 0
        for _, text in source_records:
            value, state, removed = parsed(field, text)
            raw.add(text)
            states[state] += 1
            duplicate_labels += removed
            if value is not None:
                values.add(value)
        usable = len(values) == 1
        prefix = {"category": "category", "upload": "upload_dt", "length": "content_length"}[field]
        row.update({f"{prefix}_status": status(values, states, source_records),
                    f"{prefix}_row_status_counts_json": dict(states),
                    f"{prefix}_raw_variants_json": sorted(raw), f"{prefix}_usable": int(usable)})
        if field == "category":
            row.update(category_source="F3:item_categories.feat" if source_records else "absent",
                       category_source_rows_json=[p for p, _ in source_records],
                       category_variants_json=[list(x) for x in sorted(values)],
                       category_ids_json=list(next(iter(values))) if usable else [],
                       category_duplicate_labels_removed=duplicate_labels)
        elif field == "upload":
            row.update(upload_dt=next(iter(values)) if usable else "", upload_dt_valid_values_json=sorted(values))
        else:
            row.update(content_length_ms=number(next(iter(values))) if usable else "0",
                       content_length_seconds=number(next(iter(values)) / Decimal(1000)) if usable else "0",
                       content_length_valid_values_ms_json=[number(x) for x in sorted(values)],
                       content_length_is_placeholder=int(not usable))
        if not source_records:
            issues.append(f"{field}:source_absent")
        elif len(values) > 1:
            issues.append(f"{field}:multiple_valid_values")
        elif not values:
            issues.append(f"{field}:no_valid_value")
        issues.extend(f"{field}:{state}" for state, n in states.items() if state != "valid" and n)
    days, tag_states = Counter(), Counter()
    invalid_dates, observations = 0, []
    raw_pairs, pairs = set(), set()
    for pos, (day, _, _, tag_id, tag_name) in source["daily"]:
        days[day] += 1
        try:
            if not re.fullmatch("[0-9]{8}", day):
                raise ValueError("schema")
            datetime.strptime(day, "%Y%m%d")
        except ValueError:
            invalid_dates += 1
        observations.append([day, tag_id, tag_name, pos])
        pair = (tag_id, tag_name)
        raw_pairs.add(pair)
        missing_parts = sum(absent(x) for x in pair)
        tag_states[{0: "valid", 1: "missing_one", 2: "missing_both"}[missing_parts]] += 1
        if not missing_parts:
            pairs.add(pair)
    id_conflict = any(len(id_names[x]) > 1 for x, _ in pairs)
    name_conflict = any(len(name_ids[x]) > 1 for _, x in pairs)
    pair_usable = len(raw_pairs) == len(pairs) == 1 and not id_conflict and not name_conflict
    chosen = next(iter(pairs)) if pair_usable else ("", "")
    row.update(daily_source="F4:item_daily_features" if source["daily"] else "absent",
               daily_source_rows_json=[p for p, _ in source["daily"]], daily_source_row_count=len(source["daily"]),
               daily_dates_json=sorted(days), daily_duplicate_key_extra_rows=sum(n - 1 for n in days.values()),
               daily_invalid_date_rows=invalid_dates, video_tag_id=chosen[0], video_tag_name=chosen[1],
               tag_pair_usable=int(pair_usable), tag_raw_pairs_json=[list(x) for x in sorted(raw_pairs)],
               tag_complete_pairs_json=[list(x) for x in sorted(pairs)], tag_observations_json=observations,
               tag_raw_pair_conflict=int(len(raw_pairs) > 1), tag_complete_pair_conflict=int(len(pairs) > 1),
               tag_id_to_name_conflict=int(id_conflict), tag_name_to_id_conflict=int(name_conflict),
               tag_row_status_counts_json=dict(tag_states))
    issues.extend(f"tag:{state}" for state, n in tag_states.items() if state != "valid" and n)
    for field, reason in (("tag_raw_pair_conflict", "tag:cross_day_raw_pairs"),
                          ("tag_id_to_name_conflict", "tag:id_maps_to_multiple_names"),
                          ("tag_name_to_id_conflict", "tag:name_maps_to_multiple_ids"),
                          ("daily_duplicate_key_extra_rows", "daily:duplicate_video_date"),
                          ("daily_invalid_date_rows", "daily:invalid_date")):
        if row[field]:
            issues.append(reason)
    row["attribute_issue_codes_json"] = issues
    return row


def compare(actual, expected, label):
    require(set(actual) == set(expected), f"Columns differ: {label}")
    for field, value in expected.items():
        got = json.loads(actual[field]) if field.endswith("_json") else actual[field]
        want = value if field.endswith("_json") else str(value)
        require(got == want, f"Value differs: {label}:{field}")


def keyed(path):
    result = {}
    for _, row in table(path):
        key = identity(row["video_id"])
        require(key not in result, f"Duplicate key: {path}:{key}")
        result[key] = row
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "第二阶段/预处理数据/v2-video-attributes-2026-12-06-01")
    parser.add_argument("--evidence", type=Path, default=ROOT / "第二阶段/统计依据/视频属性与训练关联独立核对_2026-12-06.json")
    args = parser.parse_args()
    require(not args.evidence.exists(), f"Refuse to overwrite evidence: {args.evidence}")
    started = datetime.now(timezone(timedelta(hours=8))).isoformat()
    run_path = args.run_dir / "run.json"
    run = read_json(run_path)
    require(run["status"] == "PASS", "Production run is not PASS")
    require(len(run["outputs"]) == 4 and {Path(x["path"]).name for x in run["outputs"]} == FILES,
            "Unexpected output manifest")
    require({p.name for p in args.run_dir.glob("*.csv")} == FILES, "Unexpected CSV files")
    outputs = []
    for item in run["outputs"]:
        found = fingerprint(args.run_dir / Path(item["path"]).name)
        require(found["sha256"] == item["sha256"], f"Output SHA differs: {found['path']}")
        outputs.append(found)
    inputs = {}
    for key in ("category", "daily", "rule", "upstream_config"):
        inputs[key] = fingerprint(run["inputs"][key]["path"])
        require(inputs[key]["sha256"] == run["inputs"][key]["sha256"], f"Input SHA differs: {key}")
    upstream = ROOT / "第二阶段/预处理数据" / run["upstream_run_id"]
    parameters = read_json(inputs["upstream_config"]["path"])["training"]
    require(parameters["min_user_frequency"] == 1 and parameters["min_video_frequency"] == 2
            and parameters["filtering_mode"] == "once", "Verification requires locked once/1/2 filtering")
    audit_path = Path(run["upstream_audit"]["path"])
    require(fingerprint(audit_path)["sha256"] == run["upstream_audit"]["sha256"], "Upstream audit changed")
    audit = read_json(audit_path)
    require(audit["status"] == "PASS" and audit["standalone_v2_run"] == run["upstream_run_id"], "Upstream scope differs")
    stage_path = upstream / "frequency.stage.json"
    stage_fingerprint = fingerprint(stage_path)
    require(stage_fingerprint["sha256"] == audit["stages"]["frequency"]["record_sha256"]
            == run["upstream_stage_records"]["frequency"]["sha256"], "Frequency-stage SHA differs")
    stage = read_json(stage_path)
    declared = {Path(item["path"]).name: item for item in stage["outputs"]}
    frequency_path = upstream / "video_frequency.csv"
    frequency_fingerprint = fingerprint(frequency_path)
    require(frequency_fingerprint["sha256"] == declared["video_frequency.csv"]["sha256"], "Frequencies changed")
    train_input = run["inputs"]["filtered_train"]
    require(train_input["sha256"] == declared["filtered_train.csv"]["sha256"], "Training input binding differs")
    train_stat = Path(train_input["path"]).stat()
    require((train_stat.st_size, train_stat.st_mtime_ns) == (train_input["size_bytes"], train_input["mtime_ns"]),
            "Training file metadata changed since production scan")
    frequencies = {}
    for _, row in table(frequency_path):
        key = identity(row["video_id_normalized"])
        require(key not in frequencies, "Repeated frequency key")
        frequencies[key] = int(row["frequency"])
    training = {key: n for key, n in frequencies.items() if n >= 2}
    groups, counts, id_names, name_ids, mapping = independent_sources(inputs["category"]["path"], inputs["daily"]["path"])
    source = keyed(args.run_dir / "video_attributes_all.csv")
    joined = keyed(args.run_dir / "training_video_attributes.csv")
    require(set(source) == set(groups), "Source membership differs")
    require(set(joined) == set(training), "Training membership differs")
    expected = {key: expected_row(key, values, id_names, name_ids) for key, values in groups.items()}
    for key, row in source.items():
        compare(row, expected[key], f"source:{key}")
    for key, row in joined.items():
        if key not in expected:
            expected[key] = expected_row(key, {"category": [], "daily": []}, id_names, name_ids)
        compare(row, {**expected[key], "training_record_count": training[key]}, f"training:{key}")
        if key in source:
            require({k: v for k, v in row.items() if k != "training_record_count"} == source[key], f"Changed joined attributes: {key}")
    actual_mapping = [row for _, row in table(args.run_dir / "content_tag_mapping.csv")]
    require(len(actual_mapping) == len(mapping), "Mapping row count differs")
    for index, (actual, wanted) in enumerate(zip(actual_mapping, mapping)):
        compare(actual, wanted, f"mapping:{index}")
    wanted_issues = []
    for key in sorted(expected, key=int):
        attr = expected[key]
        for issue in attr["attribute_issue_codes_json"]:
            wanted_issues.append({"video_id": key, "in_training": int(key in training), "issue": issue,
                                  "category_source_rows_json": attr["category_source_rows_json"],
                                  "daily_source_rows_json": attr["daily_source_rows_json"]})
    actual_issues = [row for _, row in table(args.run_dir / "attribute_issues.csv")]
    require(len(actual_issues) == len(wanted_issues), "Issue row count differs")
    for index, (actual, wanted) in enumerate(zip(actual_issues, wanted_issues)):
        compare(actual, wanted, f"issue:{index}")
    join = run["result"]["training_join"]
    require(join["records_before"] == join["records_after"] == sum(training.values()), "Association counts differ from frequencies")
    require(join["training_videos"] == join["attribute_rows"] == len(joined), "Association video counts differ")
    require(run["result"]["source_counts"] == dict(counts), "Source row counts differ")
    require(run["result"]["formal_library_frozen"] is False and run["result"]["formal_action_count"] is None,
            "Unexpected formal library freeze")
    evidence = {"status": "PASS", "started_at_beijing": started,
                "finished_at_beijing": datetime.now(timezone(timedelta(hours=8))).isoformat(),
                "scope": "Full independent raw-source regrouping and every output row/field; frequency reconciliation for training membership/counts",
                "production_run_id": run["run_id"], "upstream_run_id": run["upstream_run_id"],
                "production_run": fingerprint(run_path), "source_fingerprints": inputs,
                "upstream_frequency_stage": stage_fingerprint, "upstream_video_frequency": frequency_fingerprint,
                "training_parameters": parameters, "source_rows_recomputed": dict(counts),
                "source_attribute_rows_checked": len(source), "training_attribute_rows_checked": len(joined),
                "training_records_from_locked_frequency_sum": sum(training.values()),
                "tag_mapping_rows_checked": len(actual_mapping), "issue_rows_checked": len(actual_issues),
                "all_output_fingerprints_checked": outputs, "independent_verifier": fingerprint(__file__), "python": sys.version,
                "limits": ["No second scan of filtered_train.csv: production performed the complete per-record lookup; this verifier reconciles membership/counts from SHA-locked once-filtered video frequencies.",
                           "No duplicate interaction-wide CSV was created.",
                           "Content tags remain diagnostic observations; no fixed tag feature or feat-name mapping is asserted.",
                           "Formal video-library freeze and action count M remain unestablished."]}
    with args.evidence.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(evidence, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"status": "PASS", "source_videos": len(source), "training_videos": len(joined),
                      "training_records_from_locked_frequencies": sum(training.values()),
                      "evidence": args.evidence.resolve().as_posix()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
