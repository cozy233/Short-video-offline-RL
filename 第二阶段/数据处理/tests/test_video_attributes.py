"""Boundary checks for video attributes; retain every fixture under project tmp."""
from collections import Counter
import csv
import json
from pathlib import Path
import sys
import unittest
from uuid import uuid4


CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
import video_attributes as attributes


DAILY_COLUMNS = (
    "video_id", "date", "upload_dt", "video_duration", "video_tag_id", "video_tag_name",
)


def write_rows(path, columns, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def daily(video, day="20200101", **values):
    row = dict(video_id=str(video), date=day, upload_dt="2019-12-31",
               video_duration="1000", video_tag_id="7", video_tag_name="stable")
    row.update(values)
    return row


class VideoAttributeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.artifacts = CODE.parents[1] / "tmp" / ("video_attributes_tests_" + uuid4().hex)
        cls.artifacts.mkdir(parents=True)
        print(f"Retained video attribute test fixtures: {cls.artifacts}", flush=True)

    def build(self, category_rows, daily_rows, train_videos, expected=None):
        folder = self.artifacts / self._testMethodName
        folder.mkdir()
        output = folder / "output"
        output.mkdir()
        category_path, daily_path, train_path = (
            folder / name for name in ("categories.csv", "daily.csv", "train.csv")
        )
        write_rows(category_path, ("video_id", "feat"),
                   [dict(video_id=str(video), feat=feat) for video, feat in category_rows])
        write_rows(daily_path, DAILY_COLUMNS, daily_rows)
        # Deliberately disagree with source lengths: these must never fill attributes.
        write_rows(train_path, ("video_id_normalized", "video_duration"),
                   [dict(video_id_normalized=str(video), video_duration="987654")
                    for video in train_videos])
        before = {path: path.read_bytes() for path in (category_path, daily_path, train_path)}
        report = attributes.build(category_path, daily_path, train_path, output, expected)
        for path, content in before.items():
            self.assertEqual(path.read_bytes(), content, f"source rewritten: {path}")
        tables = {name: read_rows(output / f"{name}.csv") for name in (
            "video_attributes_all", "training_video_attributes", "attribute_issues",
            "content_tag_mapping",
        )}
        return report, tables

    @staticmethod
    def by_video(rows):
        return {row["video_id"]: row for row in rows}

    def test_category_multilabel_dedup_and_conflicting_sets(self):
        _, tables = self.build(
            [(1, "[3,1,3]"), ("001", "[1,3]"), (2, "[2]"), (2, "[2,4]")],
            [], [1, 2],
        )
        videos = self.by_video(tables["training_video_attributes"])
        self.assertEqual(json.loads(videos["1"]["category_ids_json"]), [1, 3])
        self.assertEqual(videos["1"]["category_usable"], "1")
        self.assertEqual(videos["1"]["category_status"], "unique_valid")
        self.assertEqual(videos["1"]["category_duplicate_labels_removed"], "1")
        self.assertEqual(json.loads(videos["1"]["category_source_rows_json"]), [1, 2])
        self.assertEqual(videos["2"]["category_status"], "conflict")
        self.assertEqual(videos["2"]["category_usable"], "0")
        self.assertEqual(json.loads(videos["2"]["category_ids_json"]), [])
        self.assertEqual(json.loads(videos["2"]["category_variants_json"]), [[2], [2, 4]])
        self.assertIn("category:multiple_valid_values",
                      json.loads(videos["2"]["attribute_issue_codes_json"]))

    def test_category_unavailable_values_keep_distinct_reasons(self):
        _, tables = self.build(
            [(1, ""), (2, "[]"), (3, "[true]"), (4, "[-1]"), (5, "not-json")],
            [], [1, 2, 3, 4, 5],
        )
        videos = self.by_video(tables["training_video_attributes"])
        for key, reason in (("1", "missing"), ("2", "empty_list"),
                            ("3", "parse_failed"), ("4", "parse_failed"), ("5", "parse_failed")):
            with self.subTest(video=key):
                self.assertEqual(videos[key]["category_usable"], "0")
                self.assertEqual(json.loads(videos[key]["category_ids_json"]), [])
                self.assertEqual(json.loads(videos[key]["category_row_status_counts_json"]),
                                 {reason: 1})

    def test_lengths_missing_conflicting_and_partial_without_main_table_fallback(self):
        rows = [daily(1, video_duration=""), daily(1, "20200102", video_duration="null"),
                daily(2, video_duration="1000"), daily(2, "20200102", video_duration="2000"),
                daily(3, video_duration="1500.00"), daily(3, "20200102", video_duration=""),
                daily(3, "20200103", video_duration="1500"),
                daily(4, video_duration="0"), daily(4, "20200102", video_duration="-3"),
                daily(4, "20200103", video_duration="Infinity"),
                daily(4, "20200104", video_duration="broken")]
        report, tables = self.build([(9, "[1]")], rows, [1, 2, 3, 4, 9])
        videos = self.by_video(tables["training_video_attributes"])
        for key, status in (("1", "no_valid_value"), ("2", "conflict"),
                            ("4", "no_valid_value"), ("9", "source_absent")):
            with self.subTest(video=key):
                self.assertEqual(videos[key]["content_length_ms"], "0")
                self.assertEqual(videos[key]["content_length_seconds"], "0")
                self.assertEqual(videos[key]["content_length_usable"], "0")
                self.assertEqual(videos[key]["content_length_is_placeholder"], "1")
                self.assertEqual(videos[key]["content_length_status"], status)
        self.assertEqual(json.loads(videos["2"]["content_length_valid_values_ms_json"]),
                         ["1000", "2000"])
        partial = videos["3"]
        self.assertEqual(partial["content_length_ms"], "1500")
        self.assertEqual(partial["content_length_seconds"], "1.5")
        self.assertEqual(partial["content_length_usable"], "1")
        self.assertEqual(partial["content_length_is_placeholder"], "0")
        self.assertEqual(partial["content_length_status"], "unique_valid_with_incomplete_rows")
        self.assertEqual(json.loads(partial["content_length_row_status_counts_json"]),
                         {"valid": 2, "missing": 1})
        self.assertEqual(json.loads(videos["4"]["content_length_row_status_counts_json"]),
                         {"nonpositive": 2, "nonfinite": 1, "invalid": 1})
        self.assertEqual(report["training_video_quality"]["length_unavailable"]["videos"], 4)
        self.assertEqual(report["training_video_quality"]["length_unavailable"]["denominator_videos"], 5)

    def test_upload_missing_invalid_multiple_and_unique_with_incomplete_rows(self):
        _, tables = self.build([], [
            daily(1, upload_dt=""), daily(2, upload_dt="2020-02-30"),
            daily(2, "20200102", upload_dt="20200101"),
            daily(3, upload_dt="2019-12-30"), daily(3, "20200102", upload_dt="2019-12-31"),
            daily(4, upload_dt="2020-02-29"), daily(4, "20200102", upload_dt="null"),
            daily(4, "20200103", upload_dt="2020-13-01"),
        ], [1, 2, 3, 4])
        videos = self.by_video(tables["training_video_attributes"])
        for key, state in (("1", "no_valid_value"), ("2", "no_valid_value"), ("3", "conflict")):
            with self.subTest(video=key):
                self.assertEqual(videos[key]["upload_dt"], "")
                self.assertEqual(videos[key]["upload_dt_usable"], "0")
                self.assertEqual(videos[key]["upload_dt_status"], state)
        self.assertEqual(json.loads(videos["1"]["upload_dt_row_status_counts_json"]), {"missing": 1})
        self.assertEqual(json.loads(videos["2"]["upload_dt_row_status_counts_json"]), {"invalid": 2})
        self.assertEqual(json.loads(videos["3"]["upload_dt_valid_values_json"]),
                         ["2019-12-30", "2019-12-31"])
        self.assertEqual(videos["4"]["upload_dt"], "2020-02-29")
        self.assertEqual(videos["4"]["upload_dt_usable"], "1")
        self.assertEqual(videos["4"]["upload_dt_status"], "unique_valid_with_incomplete_rows")
        self.assertEqual(json.loads(videos["4"]["upload_dt_row_status_counts_json"]),
                         {"valid": 1, "missing": 1, "invalid": 1})

    def test_tag_cross_day_and_full_source_mapping_conflicts(self):
        report, tables = self.build([], [
            daily(1, video_tag_id="1", video_tag_name="first"),
            daily(1, "20200102", video_tag_id="2", video_tag_name="second"),
            daily(2, video_tag_id="11", video_tag_name="name-a"),
            daily(3, video_tag_id="11", video_tag_name="name-b"),
            daily(4, video_tag_id="12", video_tag_name="shared"),
            daily(5, video_tag_id="13", video_tag_name="shared"),
        ], [1, 2, 4])
        videos = self.by_video(tables["training_video_attributes"])
        changed = videos["1"]
        self.assertEqual(changed["tag_raw_pair_conflict"], "1")
        self.assertEqual(changed["tag_complete_pair_conflict"], "1")
        self.assertEqual(json.loads(changed["tag_observations_json"]),
                         [["20200101", "1", "first", 1], ["20200102", "2", "second", 2]])
        self.assertEqual(videos["2"]["tag_id_to_name_conflict"], "1")
        self.assertEqual(videos["4"]["tag_name_to_id_conflict"], "1")
        for row in videos.values():
            self.assertEqual(row["tag_pair_usable"], "0")
            self.assertEqual((row["video_tag_id"], row["video_tag_name"]), ("", ""))
        mapping = {(row["video_tag_id"], row["video_tag_name"]): row
                   for row in tables["content_tag_mapping"]}
        self.assertEqual(mapping[("11", "name-a")]["names_for_id"], "2")
        self.assertEqual(mapping[("12", "shared")]["ids_for_name"], "2")
        self.assertEqual(report["tag_mapping"]["ids_with_multiple_names"], 1)
        self.assertEqual(report["tag_mapping"]["names_with_multiple_ids"], 1)

    def test_tag_unknown_sentinel_preserved_and_incomplete_pairs_not_selected(self):
        _, tables = self.build([], [
            daily(1, video_tag_id="-124", video_tag_name="UNKNOWN"),
            daily(1, "20200102", video_tag_id="-124", video_tag_name="UNKNOWN"),
            daily(2, video_tag_id="8", video_tag_name="complete"),
            daily(2, "20200102", video_tag_id="8", video_tag_name=""),
            daily(3, video_tag_id="", video_tag_name=""),
        ], [1, 2, 3])
        videos = self.by_video(tables["training_video_attributes"])
        sentinel = videos["1"]
        self.assertEqual((sentinel["video_tag_id"], sentinel["video_tag_name"]), ("-124", "UNKNOWN"))
        self.assertEqual(sentinel["tag_pair_usable"], "1")
        self.assertEqual(json.loads(sentinel["tag_row_status_counts_json"]), {"valid": 2})
        self.assertFalse(any(issue.startswith("tag:")
                             for issue in json.loads(sentinel["attribute_issue_codes_json"])))
        self.assertEqual(videos["2"]["tag_pair_usable"], "0")
        self.assertEqual(videos["2"]["tag_raw_pair_conflict"], "1")
        self.assertEqual(videos["2"]["tag_complete_pair_conflict"], "0")
        self.assertEqual(json.loads(videos["2"]["tag_row_status_counts_json"]),
                         {"valid": 1, "missing_one": 1})
        self.assertEqual(json.loads(videos["3"]["tag_row_status_counts_json"]), {"missing_both": 1})

    def test_training_lookup_preserves_rows_and_videos_missing_either_or_both_sources(self):
        report, tables = self.build(
            [("001", "[1,2]"), (2, "[3]")],
            [daily(1), daily(1, "20200102"), daily(3), daily(4)],
            ["1", "0001", "2", "3", "9", "9"], {"records": 6, "videos": 4},
        )
        source = self.by_video(tables["video_attributes_all"])
        training = self.by_video(tables["training_video_attributes"])
        self.assertEqual(set(source), {"1", "2", "3", "4"})
        self.assertEqual(set(training), {"1", "2", "3", "9"})
        self.assertEqual({key: int(row["training_record_count"]) for key, row in training.items()},
                         {"1": 2, "2": 1, "3": 1, "9": 2})
        self.assertEqual(sum(int(row["training_record_count"]) for row in training.values()), 6)
        self.assertEqual(report["training_join"]["records_before"], 6)
        self.assertEqual(report["training_join"]["records_after"], 6)
        self.assertEqual(report["training_join"]["videos_absent_from_both_sources"], ["9"])
        self.assertFalse(report["training_join"]["interaction_file_rewritten"])
        self.assertEqual(training["2"]["daily_source"], "absent")
        self.assertEqual(training["3"]["category_source"], "absent")
        self.assertEqual(training["9"]["daily_source"], "absent")
        self.assertEqual(training["9"]["category_source"], "absent")
        issues = Counter((row["video_id"], row["issue"], row["in_training"])
                         for row in tables["attribute_issues"])
        self.assertEqual(issues[("9", "category:source_absent", "1")], 1)
        self.assertEqual(issues[("9", "length:source_absent", "1")], 1)
        self.assertFalse(report["formal_library_frozen"])
        self.assertIsNone(report["formal_action_count"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
