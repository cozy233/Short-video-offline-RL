"""Read-only three-layer audit of the auxiliary static user-profile source.

Field presence, numeric format and historical availability are separate claims.
The audit does not fit features, recover interests or feed profile values into
the user-feature generation pipeline. Existing evidence is never overwritten.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
import hashlib
import io
import json
from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[3]
COUNT_FIELDS = ("follow_user_num", "fans_user_num", "friend_user_num", "register_days")
BINARY_FIELDS = ("is_lowactive_period", "is_live_streamer", "is_video_author")
ANONYMOUS_FIELDS = tuple(f"onehot_feat{i}" for i in range(18))
OBSERVED_ONLY_FIELDS = ("user_active_degree", "follow_user_num_range", "fans_user_num_range",
                        "friend_user_num_range", "register_days_range")
EXPECTED_FIELDS = ("user_id", "user_active_degree", *BINARY_FIELDS,
                   "follow_user_num", "follow_user_num_range", "fans_user_num", "fans_user_num_range",
                   "friend_user_num", "friend_user_num_range", "register_days", "register_days_range",
                   *ANONYMOUS_FIELDS)
TIME_FIELD = re.compile(r"(?:^|_)(?:date|time|timestamp|snapshot|effective|valid_from|valid_to|as_of|created_at|updated_at)(?:_|$)", re.I)
INTEGER_LEXEME = re.compile(r"[0-9]+\Z")


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


def fingerprint(path):
    path = Path(path)
    before = path.stat()
    with path.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError(f"File changed during read: {path}")
    return {"path": path.resolve().as_posix(), "sha256": sha,
            "size_bytes": after.st_size, "mtime_ns": after.st_mtime_ns}


def numeric_format(value, binary=False):
    text = str(value).strip()
    if not text:
        return "missing"
    try:
        number = Decimal(text)
    except (InvalidOperation, ValueError):
        return "non_numeric"
    if not number.is_finite():
        return "non_finite"
    if number < 0:
        return "negative"
    if number != number.to_integral_value():
        return "non_integer"
    if binary and number not in (0, 1):
        return "outside_0_1"
    return "valid"


def audit_rows(header, rows):
    if not header or len(header) != len(set(header)):
        raise ValueError("Missing or duplicate profile columns")
    counts = {field: Counter() for field in header}
    examples = {field: {} for field in header}
    observed = {field: Counter() for field in OBSERVED_ONLY_FIELDS if field in header}
    raw_ids, canonical_ids = Counter(), Counter()
    id_missing = id_invalid = total = 0
    numeric_fields = set(COUNT_FIELDS + BINARY_FIELDS + ANONYMOUS_FIELDS)
    for total, row in enumerate(rows, 1):
        if set(row) != set(header) or any(row[field] is None for field in header):
            raise ValueError(f"Profile record has wrong columns: {total}")
        for field in header:
            text = row[field].strip()
            counts[field]["nonempty" if text else "empty"] += 1
            if field in numeric_fields:
                state = numeric_format(text, field in BINARY_FIELDS)
                counts[field][state] += 1
                if text:
                    counts[field]["integer_lexeme" if INTEGER_LEXEME.fullmatch(text) else "non_integer_lexeme"] += 1
                if state not in ("valid", "missing") and state not in examples[field]:
                    examples[field][state] = {"data_row_1based": total, "value": row[field]}
            if field in observed and text:
                observed[field][text] += 1
        if "user_id" in header:
            identity = row["user_id"].strip()
            if not identity:
                id_missing += 1
            elif not INTEGER_LEXEME.fullmatch(identity):
                id_invalid += 1
            else:
                raw_ids[identity] += 1
                canonical_ids[identity.lstrip("0") or "0"] += 1
    presence = {}
    for field in dict.fromkeys((*EXPECTED_FIELDS, *header)):
        counter = counts.get(field, Counter())
        entry = {"exists_in_header": field in counts, "nonempty_rows": counter["nonempty"],
                 "empty_rows": counter["empty"]}
        if field in counts and field in numeric_fields:
            states = {state: counter[state] for state in ("valid", "missing", "non_numeric", "non_finite",
                                                          "negative", "non_integer", "outside_0_1")}
            invalid = sum(states.values()) - states["valid"] - states["missing"]
            entry["numeric_format"] = {
                "rule": "finite numeric value in {0,1}" if field in BINARY_FIELDS
                        else "finite nonnegative integer numeric value",
                "status_counts": states, "invalid_nonempty_rows": invalid,
                "strict_digit_integer_lexeme_rows": counter["integer_lexeme"],
                "other_nonempty_lexeme_rows": counter["non_integer_lexeme"],
                "invalid_examples": examples[field],
                "meaning": "format only; anonymous code semantics and interest interpretation unverified"
                           if field in ANONYMOUS_FIELDS else "numeric format only; not historical availability",
            }
        if field in observed:
            entry["observed_values"] = dict(sorted(observed[field].items()))
            entry["enum_validity_assessed"] = False
            entry["range_relationship_assessed"] = False
        presence[field] = entry
    time_columns = [field for field in header if TIME_FIELD.search(field)]
    return {
        "data_rows": total, "header": header, "column_count": len(header),
        "missing_expected_columns": [field for field in EXPECTED_FIELDS if field not in counts],
        "field_checks": presence,
        "user_identity": {
            "field_exists": "user_id" in counts, "missing_rows": id_missing,
            "invalid_id_syntax_rows": id_invalid, "distinct_valid_raw_ids": len(raw_ids),
            "distinct_valid_canonical_ids": len(canonical_ids),
            "duplicate_valid_canonical_rows": sum(n - 1 for n in canonical_ids.values()),
            "duplicate_canonical_id_examples": [{"user_id": identity, "rows": n}
                                                for identity, n in sorted(canonical_ids.items(), key=lambda item: int(item[0]))
                                                if n > 1][:20],
            "zero_is_a_valid_id": True,
        },
        "historical_availability": {
            "header_time_candidates": time_columns,
            "snapshot_or_effective_time_column_found": bool(time_columns),
            "header_check_only_does_not_verify_time_semantics": True,
            "register_days_is_snapshot_timestamp": False,
            "recommendation_time_availability": "NOT_ESTABLISHED",
            "available_before_each_recommendation_proven": False,
            "external_historical_snapshot_evidence_checked_in_this_audit": False,
            "first_version_model_input": False,
            "conclusion": "历史快照/生效时点与推荐前可用性未证实；静态画像首版不输入。",
        },
        "interpretation_limits": [
            "字段存在、数值格式有效、历史推荐时点可用分别登记，不能互相替代。",
            "非空以去除首尾空白后是否为空定义；UNKNOWN等非空文字保留原值，不擅自当空或有效枚举。",
            "严格整数字面量仅指十进制数字文本；如1.0或1e2可数值为整数，但另计为非数字整数字面量。",
            "onehot_feat匿名编码仅核查有限非负整数格式，不验证匿名语义，不恢复兴趣标签。",
            "活跃度及range只记录观测值和缺失，不定义有效枚举，不比较计数与range的关系。",
            "register_days是已有账号时长字段，不作为画像快照或生效日期时间证据。",
            "本辅助核查不改变主用户特征、训练拟合、冻结编码或偏好来源。",
        ],
    }


class HelperTests(unittest.TestCase):
    def test_hand_calculated_numeric_boundaries(self):
        expected = {"": "missing", " ": "missing", "NaN": "non_finite", "Infinity": "non_finite",
                    "bad": "non_numeric", "-1": "negative", "1.5": "non_integer", "0": "valid",
                    "17": "valid", "1.0": "valid", "1e2": "valid"}
        for value, status in expected.items():
            self.assertEqual(numeric_format(value), status, value)
        self.assertEqual(numeric_format("0", True), "valid")
        self.assertEqual(numeric_format("1", True), "valid")
        self.assertEqual(numeric_format("2", True), "outside_0_1")

    def test_three_rows_keep_presence_format_and_meaning_separate(self):
        header = ["user_id", "follow_user_num", "is_live_streamer", "onehot_feat0",
                  "user_active_degree", "register_days_range"]
        values = [("0", "2", "0", "17", "high_active", "61-90"),
                  ("00", "-1", "2", "NaN", "", "UNKNOWN"),
                  ("", "", "", "1.5", "UNKNOWN", "")]
        actual = audit_rows(header, (dict(zip(header, row)) for row in values))
        self.assertEqual(actual["data_rows"], 3)
        self.assertEqual(actual["user_identity"]["missing_rows"], 1)
        self.assertEqual(actual["user_identity"]["distinct_valid_canonical_ids"], 1)
        self.assertEqual(actual["user_identity"]["duplicate_valid_canonical_rows"], 1)
        follow = actual["field_checks"]["follow_user_num"]
        self.assertEqual((follow["nonempty_rows"], follow["empty_rows"]), (2, 1))
        self.assertEqual(follow["numeric_format"]["status_counts"]["negative"], 1)
        self.assertEqual(actual["field_checks"]["is_live_streamer"]["numeric_format"]["status_counts"]["outside_0_1"], 1)
        code = actual["field_checks"]["onehot_feat0"]["numeric_format"]
        self.assertEqual(code["invalid_nonempty_rows"], 2)
        self.assertEqual(actual["field_checks"]["user_active_degree"]["observed_values"], {"UNKNOWN": 1, "high_active": 1})
        self.assertFalse(actual["field_checks"]["register_days_range"]["range_relationship_assessed"])
        self.assertFalse(actual["historical_availability"]["snapshot_or_effective_time_column_found"])

    def test_time_candidate_is_not_itself_proof_of_historical_availability(self):
        actual = audit_rows(["user_id", "effective_date"], [{"user_id": "0", "effective_date": "2020-01-01"}])
        history = actual["historical_availability"]
        self.assertEqual(history["header_time_candidates"], ["effective_date"])
        self.assertFalse(history["available_before_each_recommendation_proven"])
        self.assertFalse(history["first_version_model_input"])

    def test_duplicate_header_and_malformed_rows_are_rejected(self):
        with self.assertRaises(ValueError):
            audit_rows(["user_id", "user_id"], [])
        with self.assertRaises(ValueError):
            audit_rows(["user_id"], [{"user_id": None}])


def run_self_tests():
    started = now()
    log = io.StringIO()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(HelperTests)
    result = unittest.TextTestRunner(stream=log, verbosity=2).run(suite)
    record = {"status": "PASS" if result.wasSuccessful() else "FAIL", "tests_run": result.testsRun,
              "started_at_beijing": started, "finished_at_beijing": now(), "log": log.getvalue(),
              "scope": "hand-specified tiny synthetic helper expectations before reading full profile source"}
    if not result.wasSuccessful():
        raise AssertionError(record["log"])
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "dataset/dataset/data/user_features.csv")
    parser.add_argument("--evidence", type=Path,
                        default=ROOT / "第二阶段/统计依据/静态画像字段可用性核对_2026-12-07.json")
    parser.add_argument("--self-test", action="store_true", help="Only run the tiny helper tests; write no files")
    args = parser.parse_args()
    if not args.self_test and args.evidence.exists():
        raise FileExistsError(f"Refusing to overwrite evidence: {args.evidence}")
    started = now()
    self_tests = run_self_tests()
    if args.self_test:
        print(json.dumps(self_tests, ensure_ascii=False, indent=2))
        return
    full_started = now()
    before = fingerprint(args.source)
    with args.source.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        audit = audit_rows(reader.fieldnames, reader)
    after = fingerprint(args.source)
    if before != after:
        raise ValueError("Profile input changed during audit")
    record = {
        "status": "PASS", "status_meaning": "read-only audit completed; not a claim that all fields are valid or historically available",
        "audit_version": "static_user_profile_three_layer_v1_2026-12-07",
        "started_at_beijing": started, "full_started_at_beijing": full_started,
        "finished_at_beijing": now(), "source": before, "source_after": after,
        "source_unchanged": True, "implementation": fingerprint(__file__),
        "helper_tests": self_tests, "audit": audit,
        "scope": "auxiliary static profile source-gap audit only; no model inputs, fitting or reconstructed interest labels",
        "known_project_boundary_references": [
            {"path": "第一阶段/状态初步方案_2026-11-29.md", "lines": [24, 92, 116, 118]},
        ],
    }
    with args.evidence.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(record, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"status": "PASS", "source_rows": audit["data_rows"], "columns": audit["column_count"],
                      "source_sha256": before["sha256"], "helper_tests": self_tests["tests_run"],
                      "evidence": args.evidence.resolve().as_posix(),
                      "historical_availability": audit["historical_availability"]["recommendation_time_availability"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
