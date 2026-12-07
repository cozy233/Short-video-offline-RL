"""Human-calculated boundary cases for recommendation-time user features.

These fixtures use only the standard library and never rewrite upstream data.
Each expected value is stated directly rather than rebuilt by a second copy of
the feature algorithm. Run with ``python -X utf8 -B tests/test_user_features.py``.
"""
from copy import deepcopy
import csv
from decimal import Decimal
import gzip
import hashlib
import json
from pathlib import Path
import sys
import unittest
from uuid import uuid4


CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from common import ROOT
from schema import HISTORY_MEMBERS, TARGET_HISTORY, TRACE
from user_features import (EVENT_COLUMNS, QUALITY_NEEDED, TARGET_COLUMNS,
                           build_history_event, generate, process_user, restore_sequence)


DAY = 86400
FIVE_DAYS = 5 * DAY


class FakeLibrary:
    """The frozen ID-query contract, including a real original video ID zero."""

    M = 3
    _queries = {"0": 1, "1": 2, "2": 3}

    def query_index(self, video):
        if video is None:
            return 0
        return self._queries.get(str(video), self.M + 1)


def attribute(categories=(0,), category_usable="1", length="10", length_usable="1"):
    return {
        "category_ids_json": json.dumps(categories),
        "category_usable": category_usable,
        "content_length_seconds": str(length),
        "content_length_usable": length_usable,
    }


class Case:
    def __init__(self):
        self.trace = []
        self.quality = []

    def add(self, timestamp, video="0", *, target="", retained=True,
            representative=None, merge="", exclusion="", play="10", duration="10",
            ratio="1", play_usable="1", duration_usable="1", ratio_usable="1"):
        position = len(self.trace) + 1
        identity = dict(source_id="F1", data_row_1based=str(position),
                        user_id_normalized="7", video_id_normalized=str(video),
                        timestamp_exact=str(timestamp), fixed_user_group="train",
                        target_partition=target, date="20200705")
        trace = dict(identity, representative_position=str(position if representative is None else representative),
                     merge_reason=merge, exclusion_reasons=exclusion,
                     retained="1" if retained else "0")
        self.trace.append(trace)
        if retained:
            self.quality.append(dict(identity, video_id=str(video),
                                     play_duration_seconds=str(play),
                                     video_duration_seconds=str(duration), watch_ratio=str(ratio),
                                     play_duration_usable=play_usable,
                                     video_duration_usable=duration_usable,
                                     watch_ratio_usable=ratio_usable))
        return position

    def run(self, attributes=None, observation_start=0):
        if attributes is None:
            attributes = {video: attribute() for video in ("0", "1", "2", "99")}
        return process_user(self.trace, self.quality, attributes, FakeLibrary(), Decimal(str(observation_start)))


class UserFeatureTests(unittest.TestCase):
    def number(self, actual, expected):
        self.assertAlmostEqual(float(actual), float(expected), places=12)

    def preference(self, row, expected):
        actual = row["category_preference"]
        self.assertEqual(len(actual), 31)
        for category in range(31):
            self.number(actual[category], expected.get(category, 0))

    def test_h_zero_three_ten_twelve_and_left_padding(self):
        for h in (0, 3, 10, 12):
            with self.subTest(h=h):
                case = Case()
                for t in range(h):
                    case.add(t, video=str(t % 3))
                case.add(h + 1, target="train")
                row, = case.run()
                count = min(h, 10)
                positions = list(range(max(1, h - 9), h + 1))
                self.assertEqual(row["h"], h)
                self.assertEqual(row["sequence_real_count"], count)
                self.assertEqual(list(row["sequence_positions"]), [None] * (10 - count) + positions)
                self.assertEqual(list(row["sequence_history_mask"]), [0] * (10 - count) + [1] * count)
                self.assertEqual(list(row["sequence_query_indices"])[:10 - count], [0] * (10 - count))
                self.assertEqual(list(row["sequence_video_ids"])[:10 - count], [None] * (10 - count))

    def test_statistics_use_selected_ten_without_backfilling_missing_feedback(self):
        case = Case()
        case.add(0, play="900", ratio="90")
        case.add(1, play="800", ratio="80")
        for t in range(2, 12):
            case.add(t, play="6" if t < 7 else "", ratio="2" if t < 7 else "",
                     play_usable="1" if t < 7 else "0", ratio_usable="1" if t < 7 else "0")
        case.add(13, target="train")
        row, = case.run()
        self.assertEqual(list(row["sequence_positions"]), list(range(3, 13)))
        self.assertEqual(row["play_valid_count"], 5)
        self.number(row["play_seconds_sum"], 30)
        self.number(row["mean_play_seconds"], 6)
        self.assertEqual(row["watch_ratio_valid_count"], 5)
        self.number(row["watch_ratio_sum"], 10)
        self.number(row["mean_watch_ratio"], 2)

    def test_real_zero_feedback_is_valid_and_differs_from_missing(self):
        case = Case()
        for t in range(3):
            case.add(t, play="0", ratio="0")
        case.add(4, target="train")
        row, = case.run()
        self.assertEqual(row["h"], 3)
        self.assertEqual(row["play_valid_count"], 3)
        self.assertEqual(row["watch_ratio_valid_count"], 3)
        self.assertTrue(row["mean_play_available"])
        self.assertTrue(row["mean_watch_ratio_available"])
        self.number(row["mean_play_seconds"], 0)
        self.number(row["mean_watch_ratio"], 0)
        self.assertFalse(row["preference_available"])
        self.preference(row, {})

    def test_all_missing_statistics_have_zero_placeholders_and_unavailable_flags(self):
        case = Case()
        case.add(0, play="", duration="", ratio="", play_usable="0", duration_usable="0", ratio_usable="0")
        case.add(1, target="train")
        row, = case.run()
        self.assertEqual(row["sequence_real_count"], 1)
        for field in ("play_valid_count", "watch_ratio_valid_count", "video_duration_valid_count",
                      "duration_pair_valid_count", "reached_length_count"):
            self.assertEqual(row[field], 0, field)
        for field in ("play_seconds_sum", "mean_play_seconds", "watch_ratio_sum", "mean_watch_ratio",
                      "reached_length_fraction"):
            self.number(row[field], 0)
        for field in ("mean_play_available", "mean_watch_ratio_available", "reached_length_available"):
            self.assertFalse(row[field], field)

    def test_raw_watch_ratio_greater_than_one_is_not_clipped(self):
        case = Case()
        case.add(0, ratio="2.5")
        case.add(1, ratio="1.5")
        case.add(2, target="train")
        row, = case.run()
        self.number(row["watch_ratio_sum"], 4)
        self.number(row["mean_watch_ratio"], 2)
        self.number(row["preference_weight_sum"], 4)

    def test_feedback_measures_have_separate_valid_denominators(self):
        case = Case()
        case.add(0, play="10", duration="10", ratio="0.1")
        case.add(1, play="", duration="10", ratio="2", play_usable="0")
        case.add(2, play="5", duration="", ratio="", duration_usable="0", ratio_usable="0")
        case.add(3, play="4", duration="8", ratio="0.5")
        case.add(4, target="train")
        row, = case.run()
        self.assertEqual(row["play_valid_count"], 3)
        self.assertEqual(row["watch_ratio_valid_count"], 3)
        self.assertEqual(row["video_duration_valid_count"], 3)
        self.assertEqual(row["duration_pair_valid_count"], 2)
        self.assertEqual(row["reached_length_count"], 1)
        self.number(row["mean_play_seconds"], Decimal(19) / 3)
        self.number(row["mean_watch_ratio"], Decimal("2.6") / 3)
        self.number(row["reached_length_fraction"], Decimal(1) / 2)
        self.assertTrue(row["reached_length_available"])

    def test_invalid_numbers_and_nonpositive_video_duration_are_not_real_zero(self):
        case = Case()
        case.add(0, play="NaN", duration="NaN", ratio="NaN")
        case.add(1, play="-1", duration="0", ratio="-1")
        case.add(2, play="Infinity", duration="-1", ratio="Infinity")
        case.add(3, play="0", duration="10", ratio="0")
        case.add(4, target="train")
        row, = case.run()
        self.assertEqual(row["sequence_real_count"], 4)
        self.assertEqual(row["play_valid_count"], 1)
        self.assertEqual(row["watch_ratio_valid_count"], 1)
        self.assertEqual(row["video_duration_valid_count"], 1)
        self.assertEqual(row["duration_pair_valid_count"], 1)
        self.assertEqual(row["reached_length_count"], 0)
        self.number(row["mean_play_seconds"], 0)
        self.number(row["mean_watch_ratio"], 0)
        self.number(row["reached_length_fraction"], 0)
        self.assertTrue(row["mean_play_available"])
        self.assertTrue(row["mean_watch_ratio_available"])
        self.assertTrue(row["reached_length_available"])

    def test_preference_five_day_boundary_is_left_closed_right_open(self):
        case = Case()
        target = 1_000_000
        case.add(target - FIVE_DAYS - Decimal("0.001"), video="0", ratio="100")
        case.add(target - FIVE_DAYS, video="1", ratio="2")
        case.add(target - 1, video="2", ratio="1")
        case.add(target, video="0", target="train", ratio="900")
        row, = case.run({"0": attribute((0,)), "1": attribute((1,)), "2": attribute((2,))})
        self.assertEqual(row["h"], 3)
        self.assertEqual(row["preference_history_count"], 2)
        self.assertEqual(row["preference_valid_count"], 2)
        self.number(row["preference_weight_sum"], 3)
        self.preference(row, {1: Decimal(2) / 3, 2: Decimal(1) / 3})

    def test_same_timestamp_has_no_mutual_history(self):
        case = Case()
        case.add("100.0001", video="0", target="train")
        case.add("100.0001", video="1", target="train")
        case.add("100.0002", video="2", target="train")
        a, b, c = case.run()
        self.assertEqual((a["h"], b["h"], c["h"]), (0, 0, 2))
        self.assertEqual((a["preference_history_count"], b["preference_history_count"]), (0, 0))
        self.assertEqual(list(c["sequence_positions"])[-2:], [1, 2])

    def test_recent_ten_and_five_day_windows_are_independent(self):
        case = Case()
        target = 1_000_000
        case.add(target - 100, video="1", ratio="10", play="1000")
        for t in range(10):
            case.add(target - 90 + t, video="0", ratio="1", play="1")
        case.add(target, target="train")
        row, = case.run({"0": attribute((0,)), "1": attribute((1,))})
        self.assertEqual(row["h"], 11)
        self.assertEqual(list(row["sequence_positions"]), list(range(2, 12)))
        self.number(row["mean_play_seconds"], 1)
        self.assertEqual(row["preference_history_count"], 11)
        self.preference(row, {0: Decimal(1) / 2, 1: Decimal(1) / 2})
        old = Case()
        old.add(target - FIVE_DAYS - 1, video="1", ratio="9", play="7")
        old.add(target, target="train")
        old_row, = old.run()
        self.assertEqual(old_row["sequence_real_count"], 1)
        self.number(old_row["mean_play_seconds"], 7)
        self.assertEqual(old_row["preference_history_count"], 0)
        self.assertFalse(old_row["preference_available"])

    def test_multilabel_categories_are_deduplicated_before_even_weight_split(self):
        case = Case()
        case.add(0, video="0", ratio="2")
        case.add(1, video="1", ratio="1")
        case.add(2, target="train")
        row, = case.run({"0": attribute((0, 0, 1)), "1": attribute((1,))})
        self.number(row["preference_weight_sum"], 3)
        self.preference(row, {0: Decimal(1) / 3, 1: Decimal(2) / 3})

    def test_unknown_category_history_stays_in_sequence_but_not_known_preference(self):
        case = Case()
        case.add(0, video="99", ratio="10")
        case.add(1, video="1", ratio="2")
        case.add(2, target="train")
        row, = case.run({"99": attribute((), category_usable="0"), "1": attribute((1,)), "0": attribute()})
        self.assertEqual(row["sequence_real_count"], 2)
        self.assertEqual(list(row["sequence_video_ids"])[-2:], ["99", "1"])
        self.assertEqual(row["preference_history_count"], 2)
        self.assertEqual(row["preference_valid_count"], 1)
        self.number(row["preference_weight_sum"], 2)
        self.preference(row, {1: 1})

    def test_no_usable_category_history_has_unavailable_zero_preference(self):
        case = Case()
        case.add(0, video="99", ratio="4")
        case.add(1, target="train")
        row, = case.run({"99": attribute((), category_usable="0"), "0": attribute()})
        self.assertEqual(row["preference_history_count"], 1)
        self.assertEqual(row["preference_valid_count"], 0)
        self.assertFalse(row["preference_available"])
        self.preference(row, {})

    def test_oov_history_keeps_real_identity_known_category_and_feedback(self):
        case = Case()
        case.add("100.25", video="99", play="12", duration="8", ratio="1.5")
        case.add(101, target="train")
        attributes = {"99": attribute((5, 6), length="20"), "0": attribute()}
        row, = case.run(attributes)
        self.assertEqual(list(row["sequence_video_ids"])[-1], "99")
        self.assertEqual(list(row["sequence_query_indices"])[-1], FakeLibrary.M + 1)
        self.preference(row, {5: Decimal(1) / 2, 6: Decimal(1) / 2})
        event = build_history_event(case.quality[0], attributes, FakeLibrary())
        self.assertEqual(event["video_id"], "99")
        self.assertEqual(event["query_index"], 4)
        self.assertEqual(list(event["category_ids"]), [5, 6])
        self.assertEqual(len(event["category_bits"]), 32)
        self.assertEqual(event["category_bits"][5:7], [1, 1] if isinstance(event["category_bits"], list) else (1, 1))
        self.assertEqual(event["category_bits"][31], 0)
        self.number(event["content_length_seconds"], 20)
        self.number(event["video_duration_seconds"], 8)
        self.number(event["play_duration_seconds"], 12)
        self.number(event["watch_ratio"], "1.5")
        self.assertTrue(event["category_usable"])
        self.assertTrue(event["content_length_usable"])

    def test_real_video_zero_and_zero_feedback_are_never_padding(self):
        case = Case()
        case.add(0, video="0", play="0", ratio="0")
        case.add(1, target="train")
        row, = case.run()
        self.assertEqual(list(row["sequence_video_ids"]), [None] * 9 + ["0"])
        self.assertEqual(list(row["sequence_query_indices"]), [0] * 9 + [1])
        self.assertEqual(list(row["sequence_history_mask"]), [0] * 9 + [1])
        self.assertEqual(row["watch_ratio_valid_count"], 1)

    def test_session_exact_hour_continues_and_larger_gap_breaks_without_clearing_history(self):
        case = Case()
        case.add(0, target="train")
        case.add(3600, target="train")
        case.add("7200.001", target="train")
        a, b, c = case.run()
        self.assertEqual(a["session_id"], b["session_id"])
        self.assertNotEqual(b["session_id"], c["session_id"])
        self.assertEqual(c["h"], 2)
        self.assertEqual(list(c["sequence_positions"])[-2:], [1, 2])
        self.assertEqual(c["preference_history_count"], 2)

    def test_non_target_period_history_is_available_to_target(self):
        case = Case()
        case.add(0, video="99", ratio="2")
        case.add(1, video="1", target="validation")
        row, = case.run()
        self.assertEqual(row["target_partition"], "validation")
        self.assertEqual(row["h"], 1)
        self.assertEqual(list(row["sequence_video_ids"])[-1], "99")

    def test_merged_and_excluded_original_targets_remain_without_double_counting_history(self):
        case = Case()
        case.add(0, target="train")
        case.add(0, target="train", retained=False, representative=1, merge="EXACT_DUPLICATE")
        case.add(10, target="train", retained=False, representative=3, exclusion="FEEDBACK_CONFLICT")
        case.add(20, target="train")
        rows = case.run()
        self.assertEqual(len(rows), 4)
        self.assertEqual([int(row["data_row_1based"]) for row in rows], [1, 2, 3, 4])
        self.assertEqual([row["h"] for row in rows], [0, 0, 1, 1])
        self.assertEqual(rows[1]["representative_position"], "1")
        self.assertEqual(rows[1]["merge_reason"], "EXACT_DUPLICATE")
        self.assertEqual(rows[2]["exclusion_reasons"], "FEEDBACK_CONFLICT")
        self.assertTrue(rows[2]["at_exclusion_break"])
        self.assertTrue(rows[3]["trajectory_break_before"])
        self.assertNotEqual(rows[0]["trajectory_segment_id"], rows[3]["trajectory_segment_id"])
        self.assertEqual(list(rows[3]["sequence_positions"])[-1], 1)

    def test_current_and_future_feedback_cannot_change_earlier_features(self):
        baseline = Case()
        baseline.add(0, video="1", ratio="2")
        baseline.add(1, video="0", target="train", ratio="3")
        earlier, = baseline.run()
        current_changed = deepcopy(baseline)
        current_changed.quality[1].update(play_duration_seconds="9999", watch_ratio="9999")
        changed, = current_changed.run()
        self.assertEqual(earlier, changed)
        future = deepcopy(baseline)
        future.add(2, video="99", target="train", play="9000", ratio="9000")
        extended = future.run()
        self.assertEqual(earlier, extended[0])
        future.quality[2].update(play_duration_seconds="0", watch_ratio="0", video_id="2", video_id_normalized="2")
        future.trace[2]["video_id_normalized"] = "2"
        self.assertEqual(earlier, future.run()[0])

    def test_observation_start_limited_flag_and_exact_five_day_boundary(self):
        case = Case()
        case.add(FIVE_DAYS - 1, target="train")
        case.add(FIVE_DAYS, target="train")
        limited, complete = case.run(observation_start=0)
        self.assertTrue(limited["observation_start_limited"])
        self.assertFalse(complete["observation_start_limited"])

    def test_history_uses_exact_decimal_time_not_float_rounding(self):
        case = Case()
        case.add("1593878903.438000000000000001", video="0")
        case.add("1593878903.438000000000000002", video="1", target="train")
        row, = case.run(observation_start="1593878903.438")
        self.assertEqual(row["h"], 1)
        self.assertEqual(list(row["sequence_positions"])[-1], 1)

    def test_restore_sequence_preserves_pads_real_zero_and_oov_full_metadata(self):
        case = Case()
        case.add(0, video="0", play="0", ratio="0")
        case.add("1.25", video="99", play="12", duration="8", ratio="1.5")
        case.add(2, target="train")
        attributes = {"0": attribute((8,), length="7"), "99": attribute((5, 6), length="20")}
        target, = case.run(attributes)
        events = {int(row["data_row_1based"]): build_history_event(row, attributes, FakeLibrary())
                  for row in case.quality[:2]}
        restored = restore_sequence(target, events)
        self.assertEqual(len(restored), 10)
        for pad in restored[:8]:
            self.assertEqual(pad["history_mask"], 0)
            self.assertIsNone(pad["video_id"])
            self.assertEqual(pad["query_index"], 0)
            self.assertEqual(pad["category_ids"], [])
            self.assertEqual(list(pad["category_bits"]), [0] * 32)
            for name in ("play_duration_usable", "video_duration_usable", "watch_ratio_usable",
                         "category_usable", "content_length_usable"):
                self.assertEqual(pad[name], 0)
        real_zero, oov = restored[-2:]
        self.assertEqual(real_zero["history_mask"], 1)
        self.assertEqual(real_zero["video_id"], "0")
        self.assertEqual(real_zero["query_index"], 1)
        self.assertEqual(real_zero["category_ids"], [8])
        self.assertEqual(real_zero["category_bits"][8], 1)
        self.number(real_zero["play_duration_seconds"], 0)
        self.assertEqual(real_zero["play_duration_usable"], 1)
        self.assertEqual(oov["history_mask"], 1)
        self.assertEqual(oov["video_id"], "99")
        self.assertEqual(oov["query_index"], 4)
        self.assertEqual(oov["category_ids"], [5, 6])
        self.assertEqual(oov["category_bits"][31], 0)
        self.number(oov["content_length_seconds"], 20)
        self.number(oov["video_duration_seconds"], 8)
        self.number(oov["play_duration_seconds"], 12)
        self.number(oov["watch_ratio"], "1.5")
        self.assertEqual(oov["timestamp_exact"], "1.25")
        self.assertEqual(oov["data_row_1based"], 2)
        self.assertEqual(oov["source_id"], "F1")
        self.assertFalse(any(name.startswith("_") for name in oov))

    def test_generate_streams_original_targets_events_json_and_zero_denominator_summary(self):
        folder = ROOT / "tmp" / ("user_features_integration_" + uuid4().hex)
        folder.mkdir(parents=True)
        output = folder / "output"
        output.mkdir()
        print(f"Retained user feature integration fixtures: {folder}", flush=True)
        case = Case()
        case.add(0, video="0", target="train", play="2", duration="4", ratio="0.5")
        case.add(10, video="1", target="train", retained=False,
                 exclusion="FEEDBACK_CONFLICT")
        case.add(20, video="99", target="train", play="12", duration="8", ratio="1.5")
        for row in case.quality:
            row["quality_review_reasons"] = ""
        original_targets = [dict(row, h=str(h), h_status="project_assumption", h_reason="")
                            for row, h in zip(case.trace, (0, 1, 1))]
        members = [dict(user_id_normalized="7", timestamp_exact="0", data_row_1based="1", h="0"),
                   dict(user_id_normalized="7", timestamp_exact="20", data_row_1based="3", h="1")]
        attributes = [dict(video_id="0", **attribute((8,), length="7")),
                      dict(video_id="99", **attribute((5, 6), length="20"))]
        tables = {
            "trace.csv": (TRACE, case.trace),
            "quality.csv": (QUALITY_NEEDED, case.quality),
            "history_members.csv": (HISTORY_MEMBERS, members),
            "target_h.csv": (TARGET_HISTORY, original_targets),
            "video_attributes_all.csv": (("video_id", "category_ids_json", "category_usable",
                                           "content_length_seconds", "content_length_usable"), attributes),
        }
        inputs = {}
        before = {}
        for name, (columns, records) in tables.items():
            path = folder / name
            with path.open("x", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, columns, extrasaction="ignore", lineterminator="\n")
                writer.writeheader()
                writer.writerows(records)
            inputs[name] = {"path": str(path)}
            before[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        config = {"decimal_precision": 80, "expected_history_members": 2,
                  "expected_original_targets": {"train": 3, "validation": 0, "test": 0}}
        bounds = {"records": 3, "minimum_timestamp_exact": "0", "maximum_timestamp_exact": "20"}
        summary = generate(config, inputs, FakeLibrary(), output, bounds)
        with gzip.open(output / "history_events.csv.gz", "rt", encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            event_header = tuple(reader.fieldnames)
            events = list(reader)
        with gzip.open(output / "target_features.csv.gz", "rt", encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            target_header = tuple(reader.fieldnames)
            targets = list(reader)
        evidence = {"expected": {"events": 2, "original_targets": 3, "h": [0, 1, 1],
                                  "history_slot_denominator": 2, "excluded_positions": 1},
                    "actual": {"summary": summary, "events": events, "targets": targets}}
        with (folder / "expected_and_actual.json").open("x", encoding="utf-8") as stream:
            json.dump(evidence, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        self.assertEqual(event_header, EVENT_COLUMNS)
        self.assertEqual(target_header, TARGET_COLUMNS)
        self.assertEqual(len(events), 2)
        self.assertEqual(len(targets), 3)
        self.assertEqual([int(row["data_row_1based"]) for row in events], [1, 3])
        self.assertEqual([int(row["h"]) for row in targets], [0, 1, 1])
        for actual, original in zip(targets, original_targets):
            for field in TARGET_HISTORY:
                self.assertEqual(actual[field], original[field], field)
        self.assertEqual(json.loads(targets[0]["sequence_positions_json"]), [None] * 10)
        self.assertEqual(json.loads(targets[2]["sequence_positions_json"]), [None] * 9 + [1])
        self.assertEqual(json.loads(targets[2]["sequence_video_ids_json"]), [None] * 9 + ["0"])
        self.assertEqual(json.loads(targets[2]["sequence_query_indices_json"]), [0] * 9 + [1])
        self.assertEqual(json.loads(targets[2]["sequence_history_mask_json"]), [0] * 9 + [1])
        self.assertEqual(targets[1]["at_exclusion_break"], "1")
        self.assertEqual(targets[2]["trajectory_break_before"], "1")
        self.assertNotEqual(targets[0]["trajectory_segment_id"], targets[2]["trajectory_segment_id"])
        self.number(targets[2]["mean_play_seconds"], 2)
        self.number(targets[2]["mean_watch_ratio"], "0.5")
        self.number(targets[2]["reached_length_fraction"], 0)
        preferences = json.loads(targets[2]["category_preference_json"])
        self.assertEqual(len(preferences), 31)
        self.number(preferences[8], 1)
        self.number(sum(preferences), 1)
        events_by_position = {int(row["data_row_1based"]): row for row in events}
        restored = restore_sequence(targets[2], events_by_position)
        self.assertEqual([row["history_mask"] for row in restored], [0] * 9 + [1])
        self.assertEqual(restored[-1]["video_id"], "0")
        self.assertEqual(int(restored[-1]["query_index"]), 1)
        self.assertEqual(restored[-1]["category_ids"], [8])
        self.number(restored[-1]["play_duration_seconds"], 2)
        self.assertEqual(summary["users"], 1)
        self.assertEqual(summary["history_events"], 2)
        self.assertEqual(summary["original_targets"], 3)
        train = summary["by_partition"]["train"]
        self.assertEqual(train["position_denominator"], 3)
        self.assertEqual(train["history_slot_denominator"], 2)
        self.assertEqual(train["excluded_positions"], 1)
        self.assertEqual(train["position_ratios"]["play_unavailable"]["numerator"], 1)
        self.number(train["position_ratios"]["play_unavailable"]["ratio"], Decimal(1) / 3)
        for partition in ("validation", "test"):
            empty = summary["by_partition"][partition]
            self.assertEqual(empty["position_denominator"], 0)
            for ratio in empty["position_ratios"].values():
                self.assertEqual(ratio["denominator"], 0)
                self.assertIsNone(ratio["ratio"])
            for ratio in empty["field_unavailable_history_slots"].values():
                self.assertEqual(ratio["denominator"], 0)
                self.assertIsNone(ratio["ratio"])
        for name, original_sha in before.items():
            self.assertEqual(hashlib.sha256(Path(inputs[name]["path"]).read_bytes()).hexdigest(), original_sha)


if __name__ == "__main__":
    unittest.main(verbosity=2)
