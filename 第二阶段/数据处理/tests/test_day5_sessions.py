"""Hand-specified original-session and qualification expectations."""
from copy import deepcopy
from decimal import Decimal
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from day5_sessions import SESSION_COLUMNS, assess_sessions


def fixture(times, partition="train", t1="20000", t2="30000"):
    trace, events, candidates, fates = [], {}, {}, {}
    a, b = Decimal(t1), Decimal(t2)
    for position, timestamp in enumerate(times, 1):
        t = Decimal(str(timestamp))
        target = t < a if partition == "train" else a <= t < b if partition == "validation" else t >= b
        trace.append({"source_id": "F1", "data_row_1based": str(position), "user_id_normalized": "0",
                      "video_id_normalized": str(position), "timestamp_exact": str(timestamp),
                      "fixed_user_group": partition, "target_partition": partition if target else "", "date": "",
                      "representative_position": str(position), "merge_reason": "", "exclusion_reasons": "", "retained": "1"})
        events[position] = {"watch_ratio_usable": "1", "play_duration_usable": "1", "play_duration_seconds": "1"}
        candidates[position] = {"target_legal": "1", "candidate_count": "3"}
        fates[position] = {"retained": "1", "reason": ""}
    return trace, events, candidates, fates, partition, t1, t2


def assessed(args):
    rows, training = assess_sessions(*args)
    return [dict(zip(SESSION_COLUMNS, row)) for row in rows], training


class SessionTests(unittest.TestCase):
    def test_empty_and_no_target_window(self):
        self.assertEqual(assess_sessions([], {}, {}, {}, "train", "10", "20"), ([], []))
        self.assertEqual(assess_sessions(*fixture(["30", "40"], t1="10", t2="20")), ([], []))

    def test_first_last_unknown_internal_single_step_eligible(self):
        rows, training = assessed(fixture(["0", "4000", "8000"]))
        self.assertEqual([row["session_id"] for row in rows], [1, 2, 3])
        self.assertEqual(rows[0]["left_status"], "unknown")
        self.assertEqual(rows[2]["right_status"], "unknown")
        self.assertEqual((rows[1]["left_status"], rows[1]["right_status"], rows[1]["eligible"]), ("confirmed", "confirmed", 1))
        self.assertEqual((rows[1]["play_seconds_sum"], training), ("1", [(2, 2)]))

    def test_decimal_gap_exactly_3600_and_above(self):
        rows, training = assessed(fixture(["0", "3600", "7200.0001", "12000"]))
        self.assertEqual([(row["session_id"], row["representative_steps"]) for row in rows], [(1, 2), (2, 1), (3, 1)])
        self.assertEqual(training, [(2, 3)])

    def test_validation_left_truncation_and_outside_right_evidence(self):
        rows, training = assessed(fixture(["0", "4000", "4500", "8000", "12000"], "validation", "4200", "10000"))
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual((row["session_id"], row["original_first_timestamp"], row["observed_first_timestamp"]), (2, "4000", "4500"))
        self.assertEqual((row["left_status"], row["right_status"]), ("truncated", "unknown"))
        self.assertEqual((row["left_evidence_position"], row["right_evidence_position"]), (2, 5))
        self.assertEqual((row["original_targets"], row["representative_steps"], row["play_seconds_sum"], training), (2, 2, "", []))

    def test_validation_right_truncation_keeps_original_id(self):
        rows, _ = assessed(fixture(["0", "4000", "4500", "8000", "12000"], "validation", "3000", "6000"))
        self.assertEqual(len(rows), 1)
        self.assertEqual((rows[0]["session_id"], rows[0]["original_last_timestamp"], rows[0]["observed_last_timestamp"]), (2, "8000", "4500"))
        self.assertEqual((rows[0]["left_status"], rows[0]["right_status"]), ("unknown", "truncated"))

    def test_outside_neighbor_large_gap_unknown_not_truncated(self):
        rows, _ = assessed(fixture(["0", "4000", "8000", "12000"], "validation", "1000", "10000"))
        self.assertEqual([row["session_id"] for row in rows], [2, 3])
        self.assertEqual((rows[0]["left_status"], rows[0]["right_status"]), ("unknown", "confirmed"))
        self.assertEqual((rows[1]["left_status"], rows[1]["right_status"]), ("confirmed", "unknown"))
        self.assertIn("LEFT_EVIDENCE_OUTSIDE_WINDOW", rows[0]["reasons"])

    def test_target_window_left_closed_right_open(self):
        rows, _ = assessed(fixture(["0", "4000", "8000", "12000"], "validation", "4000", "8000"))
        self.assertEqual([(row["session_id"], row["observed_first_timestamp"]) for row in rows], [(2, "4000")])

    def test_test_group_does_not_need_training_fates(self):
        args = fixture(["0", "4000", "8000", "12000", "16000"], "test", "4000", "8000")
        args[3].clear()
        rows, training = assessed(args)
        self.assertEqual([row["session_id"] for row in rows], [3, 4, 5])
        self.assertEqual((rows[1]["eligible"], training), (1, []))

    def test_middle_exclusion_does_not_split_original_session(self):
        args = fixture(["0", "4000", "4100", "4200", "9000"])
        args[0][2].update(retained="0", exclusion_reasons="FEEDBACK_CONFLICT")
        del args[1][3]
        del args[3][3]
        rows, training = assessed(args)
        row = rows[1]
        self.assertEqual((len(rows), row["original_targets"], row["representative_steps"]), (3, 3, 3))
        self.assertEqual((row["left_status"], row["right_status"], row["eligible"], row["play_seconds_sum"]), ("confirmed", "confirmed", 0, ""))
        self.assertIn("TRACE_EXCLUDED:FEEDBACK_CONFLICT", row["reasons"])
        self.assertEqual(training, [])

    def test_rejected_order_conflict_cannot_close_neighbor(self):
        args = fixture(["0", "4000", "8000"])
        args[0][0].update(retained="0", exclusion_reasons="SAME_TIME_DIFFERENT_VIDEO")
        del args[1][1]
        rows, _ = assessed(args)
        self.assertEqual((rows[1]["left_status"], rows[1]["left_evidence_position"]), ("unknown", 1))
        self.assertIn("LEFT_EVIDENCE_ORDER_CONFLICT", rows[1]["reasons"])

    def test_merged_alias_not_extra_representative(self):
        args = fixture(["0", "4000", "4000", "4100", "9000"])
        args[0][2].update(representative_position="2", retained="0", merge_reason="EXACT_ORIGINAL_8", video_id_normalized="2")
        del args[1][3]
        del args[3][3]
        rows, training = assessed(args)
        self.assertEqual((rows[1]["original_targets"], rows[1]["representative_steps"], rows[1]["play_seconds_sum"], rows[1]["eligible"]), (3, 2, "2", 1))
        self.assertEqual(training, [(2, 2), (2, 4)])
        self.assertEqual(assessed((list(reversed(args[0])), *args[1:])), (rows, training))

    def test_illegal_middle_action_rejects_whole_session_known_W_retained(self):
        args = fixture(["0", "4000", "4100", "4200", "9000"])
        args[2][3] = {"target_legal": "0", "candidate_count": "0"}
        rows, training = assessed(args)
        self.assertEqual((rows[1]["play_seconds_sum"], rows[1]["eligible"], training), ("3", 0, []))
        self.assertIn("EMPTY_CANDIDATE_POOL", rows[1]["reasons"])
        self.assertIn("TARGET_NOT_LEGAL", rows[1]["reasons"])

    def test_low_frequency_and_missing_fate_are_distinct(self):
        args = fixture(["0", "4000", "4100", "4200", "9000"])
        args[3][3] = {"retained": "0", "reason": "VIDEO_FREQ_BELOW_MIN"}
        rows, training = assessed(args)
        self.assertEqual(training, [])
        self.assertIn("TRAINING_FILTER_REJECTED", rows[1]["reasons"])
        self.assertIn("TRAINING_FILTER:VIDEO_FREQ_BELOW_MIN", rows[1]["reasons"])
        del args[3][3]
        rows, _ = assessed(args)
        self.assertIn("TRAINING_FATE_MISSING", rows[1]["reasons"])
        self.assertNotIn("TRAINING_FILTER_REJECTED", rows[1]["reasons"])

    def test_missing_play_never_uses_valid_partial_sum(self):
        args = fixture(["0", "4000", "4100", "4200", "9000"])
        args[1][3].update(play_duration_usable="0", play_duration_seconds="999")
        rows, _ = assessed(args)
        self.assertEqual((rows[1]["representative_steps"], rows[1]["play_seconds_sum"], rows[1]["eligible"]), (3, "", 0))
        self.assertIn("PLAY_DURATION_UNAVAILABLE", rows[1]["reasons"])

    def test_missing_watch_rejects_reward_but_not_known_W(self):
        args = fixture(["0", "4000", "4100", "4200", "9000"])
        args[1][3]["watch_ratio_usable"] = "0"
        rows, _ = assessed(args)
        self.assertEqual((rows[1]["play_seconds_sum"], rows[1]["eligible"]), ("3", 0))
        self.assertIn("WATCH_RATIO_UNAVAILABLE", rows[1]["reasons"])

    def test_true_zero_play_single_step_not_filtered(self):
        args = fixture(["0", "4000", "8000"])
        args[1][2]["play_duration_seconds"] = "0"
        rows, training = assessed(args)
        self.assertEqual((rows[1]["play_seconds_sum"], rows[1]["representative_steps"], rows[1]["eligible"]), ("0", 1, 1))
        self.assertEqual(training, [(2, 2)])

    def test_distinct_same_time_representatives_not_ordered_by_position(self):
        rows, training = assessed(fixture(["0", "4000", "4000", "9000"]))
        self.assertEqual(rows[1]["representative_steps"], 2)
        self.assertEqual((rows[1]["eligible"], rows[1]["play_seconds_sum"], training), (0, "", []))
        self.assertIn("SAME_TIME_ORDER_CONFLICT", rows[1]["reasons"])

    def test_training_end_not_closed_by_future_large_gap(self):
        rows, training = assessed(fixture(["0", "4000", "4500", "9000"], t1="5000", t2="10000"))
        self.assertEqual(rows[1]["right_status"], "unknown")
        self.assertIn("RIGHT_EVIDENCE_OUTSIDE_WINDOW", rows[1]["reasons"])
        self.assertEqual(training, [])

    def test_training_cross_cut_keeps_same_original_id(self):
        rows, _ = assessed(fixture(["0", "4000", "4500", "5500", "9500"], t1="5000", t2="10000"))
        self.assertEqual(len(rows), 2)
        self.assertEqual((rows[1]["session_id"], rows[1]["original_last_timestamp"], rows[1]["right_status"]), (2, "5500", "truncated"))
        self.assertEqual((rows[1]["original_targets"], rows[1]["representative_steps"]), (2, 2))

    def test_outside_anomaly_does_not_pollute_observed_reasons(self):
        args = fixture(["0", "4000", "4500", "5500", "9500"], t1="5000", t2="10000")
        before, _ = assessed(args)
        args[0][3].update(retained="0", exclusion_reasons="FEEDBACK_CONFLICT")
        del args[1][4]
        del args[3][4]
        after, _ = assessed(args)
        self.assertEqual(before, after)
        self.assertNotIn("TRACE_EXCLUDED", after[1]["reasons"])
        self.assertEqual(after[1]["right_status"], "truncated")

    def test_inputs_unchanged_and_invalid_representative_rejected(self):
        args = fixture(["0", "4000", "8000"])
        before = deepcopy(args)
        assessed(args)
        self.assertEqual(args, before)
        args[0][1]["representative_position"] = "1"
        with self.assertRaises(ValueError):
            assessed(args)


if __name__ == "__main__":
    unittest.main(verbosity=2)
