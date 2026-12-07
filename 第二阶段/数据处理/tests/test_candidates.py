"""Boundary cases for the shared legal-candidate rule; retain all test evidence."""
from dataclasses import asdict
from decimal import Decimal
import json
from pathlib import Path
import sys
import unittest
from uuid import uuid4


CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from candidates import CandidatePool, recommendation_day


MIDNIGHT_JULY_5 = 1593878400


def row(video, action, uploaded, usable="1"):
    return dict(video_id=str(video), action_index=action, query_index=action + 1,
                upload_dt=uploaded, upload_dt_usable=usable)


def metadata(uploaded="", status="unique_valid", values=None, counts=None, usable="1"):
    return dict(upload_dt=uploaded, upload_dt_usable=usable, upload_dt_status=status,
                upload_dt_valid_values_json=json.dumps(values if values is not None else [uploaded]),
                upload_dt_row_status_counts_json=json.dumps(counts if counts is not None else {"valid": 1}))


class CandidateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.artifacts = CODE.parents[1] / "tmp" / ("candidates_tests_" + uuid4().hex)
        cls.artifacts.mkdir(parents=True)
        print(f"Retained candidate test fixtures: {cls.artifacts}", flush=True)

    def setUp(self):
        self.folder = self.artifacts / self._testMethodName
        self.folder.mkdir()
        self.evidence = []

    def tearDown(self):
        with (self.folder / "cases.json").open("x", encoding="utf-8") as stream:
            json.dump(self.evidence, stream, ensure_ascii=False, indent=2, default=str)
            stream.write("\n")

    def record(self, **values):
        self.evidence.append(values)

    def make_pool(self):
        rows = [row(0, 0, "2020-07-04"), row(2, 1, "2020-07-05"),
                row(10, 2, "2020-07-06"), row(20, 3, "", "0"),
                row(30, 4, "", "0"), row(40, 5, "", "0")]
        attributes = {
            "0": metadata("2020-07-04"), "2": metadata("2020-07-05"),
            "10": metadata("2020-07-06"),
            "20": metadata(status="no_valid_value", values=[], counts={"missing": 1}, usable="0"),
            "30": metadata(status="no_valid_value", values=[], counts={"invalid": 1}, usable="0"),
            "40": metadata(status="conflict", values=["2020-07-03", "2020-07-04"],
                           counts={"valid": 2}, usable="0"),
            # These source videos can explain target failures but must never enlarge the pool.
            "99": metadata("2020-07-05"), "100": metadata("2020-07-06"),
            "101": metadata(status="no_valid_value", values=[], counts={"missing": 1}, usable="0"),
        }
        self.record(library_rows=rows, source_attributes=attributes)
        return CandidatePool(rows, attributes=attributes, library_id="synthetic-candidate-boundaries")

    def test_exact_midnight_and_negative_unix_dates(self):
        cases = [
            ("1593878399.999999999999999999999999999999999999999", "2020-07-04"),
            (MIDNIGHT_JULY_5, "2020-07-05"),
            (Decimal("1593878400.000000000000000000000000001"), "2020-07-05"),
            ("-28800.00000000000000000000000000000000000001", "1969-12-31"),
            (Decimal("-28800"), "1970-01-01"),
            ("-0.00000000000000000000000000000000000001", "1970-01-01"),
        ]
        for timestamp, expected in cases:
            with self.subTest(timestamp=timestamp):
                result = recommendation_day(timestamp)
                self.record(timestamp=timestamp, result=asdict(result), expected=expected)
                self.assertEqual(result.status, "known")
                self.assertEqual(result.value, expected)

    def test_timestamp_missing_invalid_nonfinite_and_out_of_range(self):
        cases = [(None, "missing"), ("", "missing"), ("broken", "invalid"),
                 (True, "invalid"), (False, "invalid"), (1593878400.0, "invalid"),
                 ("NaN", "nonfinite"), (Decimal("sNaN"), "nonfinite"),
                 ("Infinity", "nonfinite"), ("-Infinity", "nonfinite"),
                 ("1e30", "out_of_range"), ("-1e30", "out_of_range")]
        for timestamp, expected in cases:
            with self.subTest(timestamp=timestamp):
                result = recommendation_day(timestamp)
                self.record(timestamp=timestamp, result=asdict(result), expected=expected)
                self.assertEqual(result.status, expected)
                self.assertIsNone(result.value)

    def test_pool_strict_upload_boundary_known_empty_unknown_and_cross_step_reuse(self):
        pool = self.make_pool()
        before = pool.at(MIDNIGHT_JULY_5 - 86400)
        self.assertEqual(before.recommendation_date, "2020-07-04")
        self.assertEqual(before.status, "known")
        self.assertEqual(before.video_ids, ())
        self.assertEqual(before.action_indices, ())
        self.assertEqual(before.query_indices, ())
        self.assertEqual(before.count, 0)
        today, again = pool.at(MIDNIGHT_JULY_5), pool.at(MIDNIGHT_JULY_5 + 3600)
        self.assertEqual(today.video_ids, ("0",))
        self.assertEqual(today.action_indices, (0,))
        self.assertEqual(today.query_indices, (1,))
        self.assertEqual(today, again)
        tomorrow = pool.at(MIDNIGHT_JULY_5 + 86400)
        self.assertEqual(tomorrow.video_ids, ("0", "2"))
        self.assertEqual(len(tomorrow.video_ids), len(set(tomorrow.video_ids)))
        latest = pool.at(MIDNIGHT_JULY_5 + 2 * 86400)
        self.assertEqual(latest.video_ids, ("0", "2", "10"))
        self.assertTrue(set(latest.action_indices).issubset(range(6)))
        self.assertNotIn(0, latest.query_indices)  # PAD query cannot become a candidate.
        self.assertNotIn(7, latest.query_indices)  # M+1 is UNK, not an action/query candidate.
        unknown = pool.at("NaN")
        self.assertEqual(unknown.status, "nonfinite")
        self.assertIsNone(unknown.recommendation_date)
        self.assertIsNone(unknown.video_ids)
        self.assertIsNone(unknown.action_indices)
        self.assertIsNone(unknown.query_indices)
        self.assertIsNone(unknown.count)
        self.record(before=asdict(before), today=asdict(today), tomorrow=asdict(tomorrow),
                    latest=asdict(latest), unknown=asdict(unknown))

    def test_upload_failure_reasons_overlap_for_outside_targets_without_pool_backfill(self):
        pool = self.make_pool()
        cases = [
            ("0", True, set()), ("2", False, {"UPLOADED_SAME_DAY"}),
            ("10", False, {"UPLOADED_AFTER_DAY"}), ("20", False, {"UPLOAD_MISSING"}),
            ("30", False, {"UPLOAD_INVALID"}), ("40", False, {"UPLOAD_CONFLICT"}),
            ("99", False, {"TARGET_OUTSIDE_LIBRARY", "UPLOADED_SAME_DAY"}),
            ("100", False, {"TARGET_OUTSIDE_LIBRARY", "UPLOADED_AFTER_DAY"}),
            ("101", False, {"TARGET_OUTSIDE_LIBRARY", "UPLOAD_MISSING"}),
        ]
        for target, legal, reasons in cases:
            with self.subTest(target=target):
                result = pool.assess_target(MIDNIGHT_JULY_5, target, partition="validation")
                self.record(target=target, result=result)
                self.assertIs(result["target_legal"], legal)
                self.assertTrue(reasons.issubset(set(result["reasons"])))
                if target in {"99", "100", "101"}:
                    self.assertFalse(result["target_in_library"])
                    self.assertIsNone(result["target_action_index"])
        self.assertEqual(pool.at(MIDNIGHT_JULY_5).video_ids, ("0",))

    def test_unknown_date_is_not_empty_pool_or_automatically_false_for_known_target(self):
        pool = self.make_pool()
        known_video = pool.assess_target("NaN", "0", partition="train")
        self.assertIsNone(known_video["target_legal"])
        self.assertIsNone(known_video["candidate_count"])
        self.assertIn("TIMESTAMP_NONFINITE", known_video["reasons"])
        outside = pool.assess_target("NaN", "99", partition="train")
        self.assertIs(outside["target_legal"], False)
        self.assertTrue({"TARGET_OUTSIDE_LIBRARY", "TIMESTAMP_NONFINITE"}.issubset(outside["reasons"]))
        missing_upload = pool.assess_target("", "20", partition="train")
        self.assertIs(missing_upload["target_legal"], False)
        self.assertTrue({"UPLOAD_MISSING", "TIMESTAMP_MISSING"}.issubset(missing_upload["reasons"]))
        missing_target = pool.assess_target(MIDNIGHT_JULY_5, None, partition="train")
        self.assertIs(missing_target["target_legal"], False)
        self.assertIn("TARGET_MISSING", missing_target["reasons"])
        invalid_target = pool.assess_target(MIDNIGHT_JULY_5, "-1", partition="train")
        self.assertIs(invalid_target["target_legal"], False)
        self.assertIn("TARGET_ID_INVALID", invalid_target["reasons"])
        self.record(known_video=known_video, outside=outside, missing_upload=missing_upload,
                    missing_target=missing_target, invalid_target=invalid_target)

    def test_original_positions_and_raw_dates_preserved_without_changing_candidate_legality(self):
        pool = self.make_pool()
        original = dict(source_id="F1", data_row_1based="25", user_id="000", user_id_normalized="0",
                        video_id="0000", video_id_normalized="0", timestamp=str(MIDNIGHT_JULY_5),
                        timestamp_exact=str(MIDNIGHT_JULY_5), user_hash_bucket="19", fixed_user_group="validation",
                        target_partition="validation", date="19990101", time="1999-01-01 12:00:00",
                        representative_position="24", merge_reason="DATE_ONLY_DIFFERENCE",
                        exclusion_reasons="SAME_TIME_DIFFERENT_VIDEO", retained="0", watch_ratio="",
                        nested=dict(notes=["original-position"]))
        expected = json.loads(json.dumps(original))
        result = pool.assess_target(MIDNIGHT_JULY_5, "0000", partition="validation", source_record=original)
        self.assertEqual(result["original_target_video_id"], "0000")
        self.assertEqual(result["normalized_target_video_id"], "0")
        self.assertEqual(result["target_action_index"], 0)
        self.assertTrue(result["target_in_library"])
        self.assertIs(result["target_legal"], True)
        self.assertEqual(result["recommendation_date"], "2020-07-05")
        self.assertEqual(result["source_record"], expected)
        self.assertIsInstance(result["diagnostics"], dict)
        original["nested"]["notes"].append("mutated-after-assessment")
        self.assertEqual(result["source_record"], expected)
        second = dict(expected, data_row_1based="26")
        second_result = pool.assess_target(MIDNIGHT_JULY_5, "0000", partition="validation", source_record=second)
        self.assertEqual([result["source_record"]["data_row_1based"],
                          second_result["source_record"]["data_row_1based"]], ["25", "26"])
        self.record(original=expected, result=result, second_original=second, second_result=second_result)

    def test_extreme_aware_source_time_remains_diagnostic_only(self):
        pool = self.make_pool()
        for raw_time in ("0001-01-01T00:00:00+14:00", "9999-12-31T23:59:59-12:00"):
            with self.subTest(raw_time=raw_time):
                source = dict(source_id="F1", data_row_1based="25", time=raw_time,
                              timestamp_exact=str(MIDNIGHT_JULY_5), date="20200705")
                original = dict(source)
                result = pool.assess_target(MIDNIGHT_JULY_5, "0", partition="test", source_record=source)
                self.record(source=original, result=result)
                self.assertIs(result["target_legal"], True)
                self.assertEqual(result["recommendation_date"], "2020-07-05")
                self.assertEqual(result["timestamp_status"], "known")
                self.assertEqual(result["candidate_count"], 1)
                self.assertIsNone(result["diagnostics"]["source_time_date"])
                self.assertIsNone(result["diagnostics"]["source_time_date_matches_recommendation_date"])
                self.assertEqual(result["source_record"], original)
                self.assertEqual(source, original)
                self.assertEqual(pool.at(MIDNIGHT_JULY_5).video_ids, ("0",))

    def test_all_partitions_use_the_same_rule(self):
        pool = self.make_pool()
        results = [pool.assess_target(MIDNIGHT_JULY_5, "2", partition=partition)
                   for partition in ("train", "validation", "test")]
        for result in results:
            self.assertIs(result["target_legal"], False)
            self.assertIn("UPLOADED_SAME_DAY", result["reasons"])
            self.assertEqual(result["recommendation_date"], "2020-07-05")
            self.assertEqual(result["candidate_count"], 1)
            self.assertEqual(result["target_action_index"], 1)
        self.record(results=results)

    def test_constructor_rejects_duplicates_gaps_and_pad_unk_query_mapping(self):
        cases = [
            [row(0, 0, "2020-07-04"), row("000", 1, "2020-07-04")],
            [row(0, 0, "2020-07-04"), row(2, 0, "2020-07-04")],
            [row(0, 0, "2020-07-04"), row(2, 2, "2020-07-04")],
            [dict(row(0, 0, "2020-07-04"), query_index=0)],
            [row(0, 0, "2020-07-04"), dict(row(2, 1, "2020-07-04"), query_index=3)],
        ]
        for rows in cases:
            with self.subTest(rows=rows):
                self.record(rejected_library_rows=rows)
                with self.assertRaises(ValueError):
                    CandidatePool(rows)


if __name__ == "__main__":
    unittest.main(verbosity=2)
