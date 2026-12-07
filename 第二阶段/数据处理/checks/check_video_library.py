"""Independent full-interaction reconstruction of frozen library and encodings.

Does not import the library builder. It reads every filtered training CSV record,
rebuilds deterministic files in a new retained tmp directory, and compares SHA.
"""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
import uuid

ROOT = Path(__file__).resolve().parents[3]
SOURCE_RUN = "v2-2026-12-06-standalone"
ATTRIBUTE_RUN = "v2-video-attributes-2026-12-06-01"
TRAIN_SHA = "449c642123e96f1d3bc7c1345be772ca7db79137a4cee750017722873fe35aad"
ATTRIBUTE_SHA = "b287849da71bc190887f20f9b8f76581904c27b143c5c525ef0b0b98bb90cd18"
LIBRARY_COLUMNS = ["video_id", "original_video_id_values_json", "action_index", "query_index",
                   "training_record_count", "category_ids_json", "category_bits_json", "category_unknown",
                   "category_encoding_reasons_json", "category_source_status", "upload_dt", "upload_dt_usable",
                   "content_length_seconds", "content_length_usable"]
DATA_FILES = {"video_library.csv", "action_to_video.csv", "query_to_video.csv",
              "category_vocabulary.csv", "special_tokens.json"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


def packed(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def fingerprint(path):
    path = Path(path)
    before = path.stat()
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    after = path.stat()
    require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns), f"Changed file: {path}")
    return {"path": path.resolve().as_posix(), "sha256": digest,
            "size_bytes": after.st_size, "mtime_ns": after.st_mtime_ns}


def records(path):
    with Path(path).open(encoding="utf-8-sig", newline="", buffering=1024 * 1024) as stream:
        reader = csv.DictReader(stream, strict=True)
        require(reader.fieldnames and len(reader.fieldnames) == len(set(reader.fieldnames)), f"Bad headers: {path}")
        for row in reader:
            require(None not in row and all(x is not None for x in row.values()), f"Malformed CSV: {path}")
            yield row


def canonical_id(value):
    require(re.fullmatch("[0-9]+", value), f"Invalid raw video ID: {value!r}")
    return str(int(value))


def scan_training(path):
    counts, original_values = Counter(), defaultdict(set)
    total = 0
    before = path.stat()
    with path.open(encoding="utf-8-sig", newline="", buffering=1024 * 1024) as stream:
        reader = csv.reader(stream, strict=True)
        header = next(reader)
        require(len(header) == len(set(header)), "Repeated training CSV header")
        original_column, normalized_column = header.index("video_id"), header.index("video_id_normalized")
        for row in reader:
            require(len(row) == len(header), f"Training CSV column count differs at {total + 1}")
            original, normalized = row[original_column], row[normalized_column]
            expected = canonical_id(original)
            require(normalized == expected, f"Raw/normalized identity mismatch at {total + 1}")
            counts[expected] += 1
            original_values[expected].add(original)
            total += 1
            if total % 1_000_000 == 0:
                print(f"independent training scan: {total:,} records", flush=True)
    after = path.stat()
    require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns), "Training input changed during scan")
    return counts, original_values, total


def write_csv(path, columns, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def reconstruct(scratch, counts, originals, attributes):
    ordered = sorted(counts, key=int)
    require(set(attributes) == set(ordered), "Training attribute keys differ from actual training video set")
    library, actions, queries = [], [], [{"query_index": 0, "token_type": "PAD", "video_id": "", "action_index": ""}]
    for action, key in enumerate(ordered):
        source = attributes[key]
        require(int(source["training_record_count"]) == counts[key], f"Attribute training count differs: {key}")
        labels = json.loads(source["category_ids_json"])
        require(source["category_usable"] == "1" and isinstance(labels, list) and labels
                and all(type(x) is int and 0 <= x <= 30 for x in labels),
                "Locked actual source is expected to contain known usable categories only")
        labels = sorted(set(labels))
        bits = [int(position in labels) for position in range(31)] + [0]
        query = action + 1
        library.append({"video_id": key, "original_video_id_values_json": packed(sorted(originals[key])),
                        "action_index": action, "query_index": query, "training_record_count": counts[key],
                        "category_ids_json": packed(labels), "category_bits_json": packed(bits), "category_unknown": 0,
                        "category_encoding_reasons_json": "[]", "category_source_status": source["category_status"],
                        "upload_dt": source["upload_dt"], "upload_dt_usable": source["upload_dt_usable"],
                        "content_length_seconds": source["content_length_seconds"],
                        "content_length_usable": source["content_length_usable"]})
        actions.append({"action_index": action, "video_id": key, "query_index": query})
        queries.append({"query_index": query, "token_type": "VIDEO", "video_id": key, "action_index": action})
    queries.append({"query_index": len(ordered) + 1, "token_type": "UNK", "video_id": "", "action_index": ""})
    vocabulary = [{"category_id": index, "category_position": index, "token_type": "KNOWN_CATEGORY"} for index in range(31)]
    vocabulary.append({"category_id": "", "category_position": 31, "token_type": "UNKNOWN_CATEGORY"})
    write_csv(scratch / "video_library.csv", LIBRARY_COLUMNS, library)
    write_csv(scratch / "action_to_video.csv", ["action_index", "video_id", "query_index"], actions)
    write_csv(scratch / "query_to_video.csv", ["query_index", "token_type", "video_id", "action_index"], queries)
    write_csv(scratch / "category_vocabulary.csv", ["category_id", "category_position", "token_type"], vocabulary)
    return len(ordered), library


def special_tokens(count):
    return {"M": count, "action_count": count, "query_count": count + 2,
            "PAD": {"query_index": 0, "action_index": None, "video_id": None, "category_bits": [0] * 32},
            "UNK": {"query_index": count + 1, "action_index": None, "video_id": None, "category_bits": [0] * 31 + [1]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "第二阶段/预处理数据/v2-video-library-2026-12-07-01")
    parser.add_argument("--evidence", type=Path, default=ROOT / "第二阶段/统计依据/训练视频库与编码独立核对_2026-12-07.json")
    args = parser.parse_args()
    require(not args.evidence.exists(), f"Refuse to overwrite evidence: {args.evidence}")
    started = now()
    run_path, manifest_path = args.run_dir / "run.json", args.run_dir / "library_manifest.json"
    run, manifest = read_json(run_path), read_json(manifest_path)
    require(run["status"] == "PASS" and manifest["frozen"] is True, "Production library is not frozen/PASS")
    require(manifest["library_id"] == run["run_id"] and manifest["rule_version"] == run["rule_version"],
            "Manifest/run identity or rule version differs")
    require(manifest["input_fingerprints"] == run["inputs"] and manifest["data_outputs"] == run["outputs"],
            "Manifest input/output bindings differ from production run")
    require(fingerprint(manifest_path)["sha256"] == run["frozen_manifest"]["sha256"], "Frozen manifest SHA differs")
    require(manifest["known_category_ids"] == list(range(31)) and manifest["category_unknown_position"] == 31,
            "Frozen category positions differ")
    require(manifest["policies"] == {
        "member_source": "filtered_train.csv only", "evaluation_adds_members": False,
        "evaluation_renumbers": False, "session_filter_shrinks_library": False,
        "PAD_is_action": False, "UNK_is_action": False, "semantic_embedding_generated": False},
        "Frozen scope/encoding policies differ")
    require(run["upstream_run_id"] == SOURCE_RUN and run["attribute_run_id"] == ATTRIBUTE_RUN,
            "Production upstream run identifiers differ")
    expected_inputs = {
        "filtered_train": (ROOT / "第二阶段/预处理数据" / SOURCE_RUN / "filtered_train.csv", TRAIN_SHA),
        "attributes": (ROOT / "第二阶段/预处理数据" / ATTRIBUTE_RUN / "training_video_attributes.csv", ATTRIBUTE_SHA),
        "category_source": (ROOT / "dataset/dataset/data/item_categories.csv",
                            "b8b8330387cd69659ff6b35b9b69bb35303196a5264d5d7743e92ae8e19cd15e"),
    }
    inputs = {}
    for key, (path, sha) in expected_inputs.items():
        require(Path(run["inputs"][key]["path"]).resolve() == path.resolve(), f"Unexpected input path: {key}")
        found = fingerprint(path)
        require(found["sha256"] == sha == run["inputs"][key]["sha256"], f"Input SHA differs: {key}")
        inputs[key] = found
    counts, originals, total = scan_training(expected_inputs["filtered_train"][0])
    attributes = {}
    for row in records(expected_inputs["attributes"][0]):
        key = canonical_id(row["video_id"])
        require(key == row["video_id"] and key not in attributes, "Duplicate or noncanonical attribute identity")
        attributes[key] = row
    scratch = ROOT / "tmp" / ("video_library_independent_" + uuid.uuid4().hex)
    scratch.mkdir(parents=True, exist_ok=False)
    count, library = reconstruct(scratch, counts, originals, attributes)
    with (scratch / "special_tokens.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(special_tokens(count), stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    require(manifest["M"] == count and len(library) == count and sum(counts.values()) == total,
            "Frozen M or training record count differs from independent scan")
    require(run["result"]["M"] == count and run["result"]["training_records"] == total,
            "Production result differs from actual independent scope")
    require(len(manifest["data_outputs"]) == 5
            and {Path(item["path"]).name for item in manifest["data_outputs"]} == DATA_FILES,
            "Frozen output manifest does not contain the expected five encoding files")
    outputs, replay = [], []
    for item in manifest["data_outputs"]:
        name = Path(item["path"]).name
        require(Path(item["path"]).resolve() == (args.run_dir / name).resolve(), "Frozen output path escapes library run")
        actual, rebuilt = fingerprint(args.run_dir / name), fingerprint(scratch / name)
        require(actual["sha256"] == item["sha256"] == rebuilt["sha256"], f"Independent byte rebuild differs: {name}")
        outputs.append(actual)
        replay.append(rebuilt)
    require(read_json(args.run_dir / "special_tokens.json") == special_tokens(count), "Special tokens differ")
    for key, item in inputs.items():
        current = Path(item["path"]).stat()
        require((current.st_size, current.st_mtime_ns) == (item["size_bytes"], item["mtime_ns"]), f"Input changed: {key}")
    evidence = {
        "status": "PASS", "started_at_beijing": started, "finished_at_beijing": now(),
        "scope": "Independent complete filtered_train CSV scan, every encoded row, and byte-identical reconstruction of all five deterministic files",
        "production_run_id": run["run_id"], "upstream_run_id": SOURCE_RUN, "attribute_run_id": ATTRIBUTE_RUN,
        "production_run": fingerprint(run_path), "library_manifest": fingerprint(manifest_path),
        "locked_inputs": inputs, "actual_training_records_scanned": total, "actual_distinct_training_videos": count,
        "raw_and_normalized_identity_checks": total, "numeric_sort_verified": True,
        "action_indices": {"minimum": 0, "maximum": count - 1, "count": count, "continuous": True},
        "query_indices": {"minimum": 0, "maximum": count + 1, "count": count + 2, "continuous": True},
        "PAD_query_index": 0, "UNK_query_index": count + 1, "special_tokens_have_no_action_or_video": True,
        "category_positions": 32, "known_category_ids": list(range(31)), "unknown_category_position": 31,
        "actual_video_category_unknown_count": sum(row["category_unknown"] for row in library),
        "all_deterministic_file_sha256_match": True, "frozen_files": outputs,
        "independent_rebuild_files": replay, "retained_rebuild_directory": scratch.resolve().as_posix(),
        "independent_verifier": fingerprint(__file__), "python": sys.version,
        "limits": [
            "The independent reconstruction imports no production transformation code and rescans every filtered training record.",
            "Locked actual source categories are all usable known IDs 0..30; unknown-source branches are covered by separate builder boundary tests, while the reserved UNK vector is independently checked here.",
            "Determinism evidence is byte identity between the production run and this complete independent reconstruction; the frozen production directory was read only.",
            "No candidate coverage, state samples, or model training are established by this check."
        ],
    }
    with args.evidence.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(evidence, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(packed({"status": "PASS", "M": count, "training_records_scanned": total,
                  "deterministic_files_rebuilt": 5, "evidence": args.evidence.resolve().as_posix()}))


if __name__ == "__main__":
    main()
