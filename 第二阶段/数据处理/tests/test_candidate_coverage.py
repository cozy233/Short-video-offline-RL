"""Hand-counted coverage/overlap boundaries; retain every fixture under tmp."""
import csv
import json
from pathlib import Path
import sys
import unittest
from uuid import uuid4


CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
import candidate_coverage as coverage
from full_candidates import POSITION_COLUMNS, TARGET_COLUMNS


OUTSIDE = "TARGET_OUTSIDE_LIBRARY"
SAME_DAY = "UPLOADED_SAME_DAY"
AFTER_DAY = "UPLOADED_AFTER_DAY"
MERGED = "TRACE_MERGED:EXACT_ORIGINAL_8"
EXCLUDED = "TRACE_EXCLUDED:SAME_TIME_DIFFERENT_VIDEO"
EMPTY = "EMPTY_CANDIDATE_POOL"
NONFINITE = "TIMESTAMP_NONFINITE"
PARTITIONS = ("train", "validation", "test")
SCOPES = ("candidate", "upstream", "position")


def position(number, partition="train", *, legal="1", reasons=(), merge="", exclusions=(),
             count="2", timestamp_status="known", mismatch=False, raw_video="0"):
    user = {"train": "0", "validation": "1", "test": "2"}[partition]
    known = timestamp_status == "known"
    row = dict.fromkeys(POSITION_COLUMNS, "")
    row.update(source_id="F1", data_row_1based=str(number), user_id=user,
               user_id_normalized=user, video_id=raw_video,
               video_id_normalized=raw_video.lstrip("0") or "0",
               timestamp="1593878400" if known else "NaN",
               timestamp_exact="1593878400" if known else "NaN",
               user_hash_bucket={"train": "19", "validation": "85", "test": "95"}[partition],
               fixed_user_group=partition, target_partition=partition,
               date="19990101" if mismatch else "20200705",
               time="1999-01-01 12:00:00" if mismatch else "2020-07-05 00:00:00",
               representative_position="1" if merge else str(number), merge_reason=merge,
               exclusion_reasons="|".join(exclusions), trace_retained="0" if merge or exclusions else "1",
               recommendation_date="2020-07-05" if known else "", timestamp_status=timestamp_status,
               candidate_count=count if known else "", target_in_library="0" if OUTSIDE in reasons else "1",
               target_action_index="" if OUTSIDE in reasons else "0",
               target_query_index="" if OUTSIDE in reasons else "1", target_legal=legal,
               target_upload_dt="2020-07-05" if SAME_DAY in reasons else "2020-07-06" if AFTER_DAY in reasons else "2020-07-04",
               candidate_reasons_json=json.dumps(list(reasons)),
               source_date_matches_recommendation_date="0" if mismatch else "1" if known else "",
               source_time_date_matches_recommendation_date="0" if mismatch else "1" if known else "",
               pool_empty=str(int(count == "0")) if known else "")
    problems = list(reasons)
    if merge:
        problems.append("TRACE_MERGED:" + merge)
    problems.extend("TRACE_EXCLUDED:" + reason for reason in exclusions)
    if known and count == "0":
        problems.append(EMPTY)
    row["position_problem_codes_json"] = json.dumps(list(dict.fromkeys(problems)))
    if any(reason.startswith("UPLOAD_") for reason in reasons):
        row["target_upload_dt"] = ""
    return row


def write_csv(path, columns, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows({key: row[key] for key in columns} for row in rows)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class CandidateCoverageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.artifacts = CODE.parents[1] / "tmp" / ("candidate_coverage_tests_" + uuid4().hex)
        cls.artifacts.mkdir(parents=True)
        print(f"Retained coverage fixtures: {cls.artifacts}", flush=True)

    def setUp(self):
        self.folder = self.artifacts / self._testMethodName
        self.folder.mkdir()
        self.cases = []
        self.case_number = 0

    def tearDown(self):
        with (self.folder / "expected_and_actual.json").open("x", encoding="utf-8") as stream:
            json.dump(self.cases, stream, ensure_ascii=False, indent=2, default=str)
            stream.write("\n")

    def fixture(self, rows, targets=None, candidate_columns=POSITION_COLUMNS, target_columns=TARGET_COLUMNS):
        self.case_number += 1
        folder = self.folder / str(self.case_number)
        folder.mkdir()
        original_path, candidate_path = folder / "original_targets.csv", folder / "target_candidates.csv"
        write_csv(original_path, target_columns, rows if targets is None else targets)
        write_csv(candidate_path, candidate_columns, rows)
        output = folder / "output"
        output.mkdir()
        return original_path, candidate_path, output

    def test_classification_preserves_candidate_legal_merged_and_excluded_positions(self):
        cases = [
            (position(1, raw_video="0000", mismatch=True), (), False),
            (position(2, merge="EXACT_ORIGINAL_8"), (MERGED,), None),
            (position(3, exclusions=("SAME_TIME_DIFFERENT_VIDEO",)), (EXCLUDED,), True),
            (position(4, merge="EXACT_ORIGINAL_8", exclusions=("SAME_TIME_DIFFERENT_VIDEO",)),
             tuple(sorted((MERGED, EXCLUDED))), True),
        ]
        for row, upstream, known_issue in cases:
            with self.subTest(position=row["data_row_1based"]):
                original = dict(row)
                result = coverage.classify(row)
                self.assertEqual(result["pool_status"], "known_nonempty")
                self.assertIs(result["candidate_decidable"], True)
                self.assertIs(result["target_legality_decidable"], True)
                self.assertEqual(result["coverage_status"], "covered")
                self.assertEqual(result["candidate_reasons"], ())
                self.assertEqual(result["upstream_reasons"], upstream)
                self.assertEqual(result["position_reasons"], upstream)
                if known_issue is not None:
                    self.assertIs(result["known_order_issue"], known_issue)
                self.assertEqual(row, original)
                self.cases.append(dict(input=row, expected_upstream=upstream, actual=result))

    def test_empty_pool_upload_failures_and_unknown_day_remain_distinct(self):
        cases = [
            (position(1, legal="0", reasons=(OUTSIDE, AFTER_DAY), count="0"),
             "known_empty", True, True, "not_covered", tuple(sorted((OUTSIDE, AFTER_DAY, EMPTY)))),
            (position(2, legal="0", reasons=("UPLOAD_MISSING",)),
             "known_nonempty", True, True, "not_covered", ("UPLOAD_MISSING",)),
            (position(3, legal="0", reasons=("UPLOAD_CONFLICT",)),
             "known_nonempty", True, True, "not_covered", ("UPLOAD_CONFLICT",)),
            (position(4, legal="0", reasons=(OUTSIDE, NONFINITE), timestamp_status="nonfinite"),
             "date_unknown", False, True, "not_covered", tuple(sorted((OUTSIDE, NONFINITE)))),
            (position(5, legal="", reasons=(NONFINITE,), timestamp_status="nonfinite"),
             "date_unknown", False, False, "undetermined", (NONFINITE,)),
        ]
        for row, pool, candidate_known, target_known, label, reasons in cases:
            with self.subTest(position=row["data_row_1based"]):
                result = coverage.classify(row)
                self.assertEqual(result["pool_status"], pool)
                self.assertIs(result["candidate_decidable"], candidate_known)
                self.assertIs(result["target_legality_decidable"], target_known)
                self.assertEqual(result["coverage_status"], label)
                self.assertEqual(result["candidate_reasons"], reasons)
                self.assertEqual(result["upstream_reasons"], ())
                self.assertEqual(result["position_reasons"], reasons)
                self.cases.append(dict(input=row, expected=(pool, candidate_known, target_known, label, reasons), actual=result))

    def test_reason_sets_are_sorted_unique_and_inconsistent_legacy_union_is_rejected(self):
        row = position(1, legal="0", reasons=(SAME_DAY, OUTSIDE, SAME_DAY),
                       merge="EXACT_ORIGINAL_8", exclusions=("SAME_TIME_DIFFERENT_VIDEO",))
        result = coverage.classify(row)
        self.assertEqual(result["candidate_reasons"], tuple(sorted((OUTSIDE, SAME_DAY))))
        self.assertEqual(result["upstream_reasons"], tuple(sorted((MERGED, EXCLUDED))))
        self.assertEqual(result["position_reasons"], tuple(sorted((OUTSIDE, SAME_DAY, MERGED, EXCLUDED))))
        for payload in ([], [OUTSIDE, SAME_DAY], [OUTSIDE, SAME_DAY, MERGED, EXCLUDED, "INVENTED_REASON"]):
            bad = {**row, "position_problem_codes_json": json.dumps(payload)}
            with self.subTest(inconsistent_union=payload):
                with self.assertRaises(ValueError):
                    coverage.classify(bad)
        self.cases.append(dict(input=row, actual=result, inconsistent_payloads_rejected=True))

    @staticmethod
    def hand_counted_rows():
        return [
            position(1, raw_video="0000", mismatch=True),
            position(2, legal="0", reasons=(OUTSIDE, SAME_DAY)),
            position(3, legal="0", reasons=(OUTSIDE, SAME_DAY), merge="EXACT_ORIGINAL_8",
                     exclusions=("SAME_TIME_DIFFERENT_VIDEO",)),
            position(4, merge="EXACT_ORIGINAL_8"),
            position(5, exclusions=("SAME_TIME_DIFFERENT_VIDEO",)),
            position(6, "validation", legal="0", reasons=(OUTSIDE, AFTER_DAY), count="0"),
            position(7, "test", legal="0", reasons=(OUTSIDE, NONFINITE), timestamp_status="nonfinite"),
            position(8, "test", legal="", reasons=(NONFINITE,), timestamp_status="nonfinite"),
        ]

    def test_original_denominators_unions_exact_combinations_and_pairs(self):
        rows = self.hand_counted_rows()
        originals, candidates, output = self.fixture(rows)
        before = {path: path.read_bytes() for path in (originals, candidates)}
        result = coverage.build(originals, candidates, output)
        for path, content in before.items():
            self.assertEqual(path.read_bytes(), content)
        for part, total, covered, known in (("train", 5, 3, 5), ("validation", 1, 0, 1), ("test", 2, 0, 0)):
            actual = result["partitions"][part]
            self.assertEqual(actual["original_positions"], total)
            self.assertEqual(actual["covered_positions"], covered)
            self.assertEqual(actual["candidate_determinable_positions"], known)
            self.assertEqual(float(actual["coverage_rate"]), covered / total)
        expected_scopes = {
            "candidate": dict(no_reason_positions=3, union_positions=2, multiple_reason_positions=2,
                              reason_occurrences=4, occurrences_minus_union=2),
            "upstream": dict(no_reason_positions=2, union_positions=3, multiple_reason_positions=1,
                             reason_occurrences=4, occurrences_minus_union=1),
            "position": dict(no_reason_positions=1, union_positions=4, multiple_reason_positions=2,
                             reason_occurrences=8, occurrences_minus_union=4),
        }
        expected_combinations = {
            "candidate": {(): 3, tuple(sorted((OUTSIDE, SAME_DAY))): 2},
            "upstream": {(): 2, tuple(sorted((MERGED, EXCLUDED))): 1, (MERGED,): 1, (EXCLUDED,): 1},
            "position": {(): 1, tuple(sorted((OUTSIDE, SAME_DAY))): 1,
                         tuple(sorted((OUTSIDE, SAME_DAY, MERGED, EXCLUDED))): 1,
                         (MERGED,): 1, (EXCLUDED,): 1},
        }
        for scope in SCOPES:
            actual = result["reason_scopes"]["train"][scope]
            self.assertEqual({key: actual[key] for key in expected_scopes[scope]}, expected_scopes[scope])
            combos = {tuple(row["reason_codes"]): row["positions"] for row in result["combinations"]["train"][scope]}
            self.assertEqual(combos, expected_combinations[scope])
        for part in PARTITIONS:
            for scope in SCOPES:
                self.assertEqual(sum(row["positions"] for row in result["combinations"][part][scope]),
                                 result["partitions"][part]["original_positions"])
        assessments = read_csv(output / "position_assessment.csv")
        self.assertEqual(len(assessments), len(rows))
        for original, actual in zip(rows, assessments):
            identity_columns = ("source_id", "data_row_1based", "target_partition", "user_id_normalized", "video_id_normalized")
            self.assertEqual({key: actual[key] for key in identity_columns}, {key: original[key] for key in identity_columns})
            self.assertEqual(actual["order_qualification_status"], "not_assessed")
            self.assertEqual(actual["final_scoreability_status"], "not_assessed")
        self.assertIsNone(result["final_scoreability"])
        self.assertIsNone(result["full_order_qualification"])
        self.assertIsNone(result["user_coverage"])
        pair_rows = [r for r in read_csv(output / "reason_pairs.csv") if r["partition"] == "train" and r["scope"] == "position"]
        pairs = {(row["reason_a"], row["reason_b"]): int(row["positions"]) for row in pair_rows}
        expected_pairs = {tuple(sorted((OUTSIDE, SAME_DAY))): 2,
                          tuple(sorted((OUTSIDE, MERGED))): 1, tuple(sorted((OUTSIDE, EXCLUDED))): 1,
                          tuple(sorted((SAME_DAY, MERGED))): 1, tuple(sorted((SAME_DAY, EXCLUDED))): 1,
                          tuple(sorted((MERGED, EXCLUDED))): 1}
        self.assertEqual(pairs, expected_pairs)
        for filename in ("position_assessment.csv", "coverage_summary.csv", "reason_counts.csv", "reason_combinations.csv", "reason_pairs.csv", "summary.json"):
            self.assertTrue((output / filename).is_file())
        recorded_combinations = {scope: [dict(reason_codes=list(codes), positions=count) for codes, count in combos.items()]
                                 for scope, combos in expected_combinations.items()}
        self.cases.append(dict(expected_scopes=expected_scopes, expected_combinations=recorded_combinations,
                               expected_position_pairs=sorted(expected_pairs.items()), actual=result))

    def test_zero_target_partitions_use_unknown_rate_not_zero(self):
        original, candidate, output = self.fixture([position(1)])
        result = coverage.build(original, candidate, output)
        for part in ("validation", "test"):
            self.assertEqual(result["partitions"][part]["original_positions"], 0)
            self.assertIsNone(result["partitions"][part]["coverage_rate"])
            for scope in SCOPES:
                self.assertEqual(result["reason_scopes"][part][scope]["union_positions"], 0)
        self.cases.append(dict(expected_zero_denominator_rate=None, actual=result))

    def test_rejects_misaligned_truncated_extra_duplicate_and_changed_originals(self):
        rows = [position(1), position(2, "validation")]
        changed = [{**rows[0], "video_id": "99"}, rows[1]]
        cases = [(rows[:1], rows, "candidate_truncated"), (rows, rows[:1], "candidate_extra"),
                 (list(reversed(rows)), rows, "candidate_reordered"),
                 (changed, rows, "original_value_changed"),
                 ([rows[0], rows[0]], [rows[0], rows[0]], "duplicate_positions")]
        for candidate_rows, original_rows, label in cases:
            with self.subTest(case=label):
                original, candidate, output = self.fixture(candidate_rows, original_rows)
                before = {path: path.read_bytes() for path in (original, candidate)}
                with self.assertRaises(ValueError):
                    coverage.build(original, candidate, output)
                for path, content in before.items():
                    self.assertEqual(path.read_bytes(), content)
                self.cases.append(dict(rejected=label))
        original, candidate, output = self.fixture([position(1)])
        with self.assertRaises(ValueError):
            coverage.build(original, candidate, output, expected={"train": 2, "validation": 0, "test": 0})
        self.cases.append(dict(rejected="changed_expected_denominator"))

    def test_strict_headers_and_existing_outputs_are_not_overwritten(self):
        rows = [position(1)]
        for columns, target_columns in ((tuple(reversed(POSITION_COLUMNS)), TARGET_COLUMNS),
                                         (POSITION_COLUMNS, tuple(reversed(TARGET_COLUMNS)))):
            original, candidate, output = self.fixture(rows, candidate_columns=columns, target_columns=target_columns)
            with self.assertRaises(ValueError):
                coverage.build(original, candidate, output)
        original, candidate, output = self.fixture(rows)
        coverage.build(original, candidate, output)
        saved = {path.name: path.read_bytes() for path in output.iterdir() if path.is_file()}
        with self.assertRaises((ValueError, FileExistsError)):
            coverage.build(original, candidate, output)
        self.assertEqual({path.name: path.read_bytes() for path in output.iterdir() if path.is_file()}, saved)
        self.cases.append(dict(existing_outputs_preserved=sorted(saved)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
