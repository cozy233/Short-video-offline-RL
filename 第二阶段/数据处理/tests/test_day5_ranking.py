"""Hand-calculated original-position eligibility and fixed-user coverage cases."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from day5_ranking import Coverage, POSITION_COLUMNS, USER_COLUMNS, assess_target


def fixture(h="0", position=1, user="0", partition="validation"):
    trace = {"source_id": "F1", "data_row_1based": str(position), "user_id_normalized": user,
             "video_id_normalized": "0", "timestamp_exact": "1593878903.438",
             "fixed_user_group": partition, "target_partition": partition, "date": "20200705",
             "representative_position": str(position), "merge_reason": "", "exclusion_reasons": "", "retained": "1"}
    feature = {**trace, "h": h, "h_status": "unknown" if h == "" else "project_assumption",
               "h_reason": "not_known" if h == "" else "", "sequence_real_count": str(min(10, int(h))) if h else "0",
               "sequence_order_available": "1"}
    candidate = {"candidate_count": "20", "target_legal": "1", "timestamp_status": "known",
                 "target_in_library": "1", "target_action_index": "0", "candidate_reasons_json": "[]"}
    return trace, feature, candidate


def assess(case):
    return dict(zip(POSITION_COLUMNS, assess_target(*case, 12)))


class RankingTests(unittest.TestCase):
    def test_h_zero_one_twelve_thirteen_and_unknown_keep_independent_groups(self):
        for h, group, scoreable in (("0", "zero", 1), ("1", "sparse", 1), ("12", "sparse", 1),
                                     ("13", "other", 1), ("", "unknown", 0)):
            with self.subTest(h=h):
                row = assess(fixture(h))
                self.assertEqual(row["h"], h)
                self.assertEqual(row["history_group"], group)
                self.assertEqual(row["scoreable"], scoreable)
                self.assertEqual(row["candidate_legal"], 1)
        unknown = fixture("0")
        unknown[1]["h_status"] = "unknown"
        self.assertEqual(assess(unknown)["history_group"], "unknown")

    def test_alias_is_unscoreable_but_remains_in_original_history_group(self):
        case = fixture("12", position=2)
        for row in case[:2]:
            row.update(representative_position="1", merge_reason="EXACT_DUPLICATE", retained="0")
        row = assess(case)
        self.assertEqual(row["data_row_1based"], "2")
        self.assertEqual(row["history_group"], "sparse")
        self.assertEqual(row["candidate_legal"], 1)
        self.assertEqual(row["scoreable"], 0)
        self.assertIn("MERGED_ALIAS", row["reasons"].split("|"))

    def test_exclusions_keep_original_reasons_without_renaming_feedback_conflict(self):
        for reason in ("FEEDBACK_CONFLICT", "SAME_TIME_DIFFERENT_VIDEO"):
            case = fixture("13")
            for source in case[:2]:
                source.update(exclusion_reasons=reason, retained="0")
            case[1]["at_exclusion_break"] = "1"
            row = assess(case)
            self.assertEqual(row["scoreable"], 0)
            self.assertEqual(row["history_group"], "other")
            self.assertIn(reason, row["reasons"].split("|"))
            self.assertIn("UPSTREAM_EXCLUDED", row["reasons"].split("|"))
            if reason == "FEEDBACK_CONFLICT":
                self.assertNotIn("STATE_ORDER_UNAVAILABLE", row["reasons"].split("|"))

    def test_optional_features_low_frequency_and_incomplete_sessions_do_not_block(self):
        case = fixture("0")
        case[1].update(play_duration_usable="0", watch_ratio_usable="0", mean_play_available="0",
                       mean_watch_ratio_available="0", preference_available="0", sequence_oov_count="10",
                       trajectory_break_before="1", at_exclusion_break="0", complete_session="0",
                       low_frequency_retained="0", sequence_query_indices_json="[0,0,0,0,0,0,0,0,0,0]")
        row = assess(case)
        self.assertEqual(row["scoreable"], 1)
        self.assertEqual(row["reasons"], "")

    def test_state_count_and_order_are_independent_requirements(self):
        case = fixture("12")
        case[1]["sequence_real_count"] = "9"
        self.assertIn("STATE_HISTORY_COUNT_MISMATCH", assess(case)["reasons"].split("|"))
        case = fixture("1")
        case[1]["sequence_order_available"] = "0"
        self.assertIn("STATE_ORDER_UNAVAILABLE", assess(case)["reasons"].split("|"))
        case = fixture("1")
        case[1]["at_exclusion_break"] = "1"
        self.assertEqual(assess(case)["scoreable"], 0)

    def test_empty_unknown_illegal_and_outside_candidate_states_are_distinct(self):
        cases = (({"candidate_count": "0"}, "EMPTY_CANDIDATE_POOL"),
                 ({"candidate_count": "", "timestamp_status": "missing"}, "CANDIDATE_POOL_UNKNOWN"),
                 ({"target_legal": "0", "candidate_reasons_json": '["UPLOADED_SAME_DAY"]'}, "UPLOADED_SAME_DAY"),
                 ({"target_legal": "0", "target_in_library": "0", "target_action_index": ""}, "TARGET_OUTSIDE_LIBRARY"))
        for changes, reason in cases:
            with self.subTest(changes=changes):
                case = fixture("0")
                case[2].update(changes)
                row = assess(case)
                self.assertEqual(row["candidate_legal"], 0)
                self.assertEqual(row["scoreable"], 0)
                self.assertIn(reason, row["reasons"].split("|"))

    def test_real_zero_action_valid_identity_and_input_immutability(self):
        case = fixture("0")
        before = deepcopy(case)
        self.assertEqual(assess(case)["scoreable"], 1)
        self.assertEqual(case, before)
        bad = fixture("0")
        bad[0]["timestamp_exact"] = bad[1]["timestamp_exact"] = "NaN"
        self.assertIn("TIMESTAMP_INVALID", assess(bad)["reasons"].split("|"))
        bad = fixture("0")
        bad[1]["video_id_normalized"] = "1"
        with self.assertRaises(ValueError):
            assess(bad)

    def test_fixed_users_no_targets_and_overlapping_groups_keep_denominators(self):
        coverage = Coverage([{"user_id_normalized": str(user), "fixed_user_group": "validation"}
                             for user in range(3)])
        cases = [fixture("0", position=1), fixture("1", position=2), fixture("12", position=3, user="1"),
                 fixture("", position=4, user="1")]
        for source in cases[2][:2]:
            source.update(representative_position="2", merge_reason="EXACT_DUPLICATE", retained="0")
        for case in cases:
            coverage.add(assess_target(*case, 12))
        rows = [dict(zip(USER_COLUMNS, row)) for row in coverage.user_rows()]
        self.assertEqual([row["user_id_normalized"] for row in rows], ["0", "1", "2"])
        self.assertEqual(rows[2]["all"], 0)
        self.assertEqual((rows[0]["zero_all"], rows[0]["sparse_all"]), (1, 1))
        self.assertEqual((rows[1]["sparse_all"], rows[1]["unknown_all"]), (1, 1))
        summary = coverage.summary()["by_partition"]["validation"]
        self.assertEqual(summary["position_denominator"], 4)
        self.assertEqual(summary["candidate_legal_positions"], 4)
        self.assertEqual(summary["scoreable_positions"], 2)
        self.assertEqual(summary["fixed_user_denominator"], 3)
        self.assertEqual(summary["no_target_users"], 1)
        self.assertEqual(summary["scoreable_users"], 1)
        self.assertEqual(summary["position_coverage"], {"numerator": 2, "denominator": 4, "ratio": 0.5})
        self.assertEqual(summary["user_coverage"]["denominator"], 3)
        groups = summary["history_groups"]
        self.assertEqual(groups["zero"]["users_with_group"], 1)
        self.assertEqual(groups["sparse"]["users_with_group"], 2)
        self.assertEqual(groups["unknown"]["users_with_group"], 1)
        expected = {"numerator": 1, "denominator": 2, "ratio": 0.5}
        self.assertEqual(groups["sparse"]["position_coverage_within_group"], expected)
        self.assertEqual(groups["sparse"]["user_coverage_within_group"], expected)
        self.assertTrue(coverage.summary()["user_history_group_membership_can_overlap"])

    def test_empty_partitions_and_subgroups_use_none_ratios(self):
        coverage = Coverage()
        coverage.register("0", "test")
        summary = coverage.summary()["by_partition"]
        self.assertEqual(summary["test"]["no_target_users"], 1)
        self.assertIsNone(summary["test"]["position_coverage"]["ratio"])
        self.assertEqual(summary["test"]["user_coverage"]["ratio"], 0)
        self.assertIsNone(summary["train"]["user_coverage"]["ratio"])
        self.assertIsNone(summary["test"]["history_groups"]["sparse"]["position_coverage_within_group"]["ratio"])
        self.assertIsNone(summary["test"]["history_groups"]["sparse"]["user_coverage_within_group"]["ratio"])

    def test_registry_partition_duplicate_positions_and_inconsistent_flags_are_rejected(self):
        coverage = Coverage()
        coverage.register_user({"user_id_normalized": "0", "fixed_user_group": "validation"})
        with self.assertRaises(ValueError):
            coverage.register("0", "validation")
        row = assess_target(*fixture("0"), 12)
        coverage.add(row)
        with self.assertRaises(ValueError):
            coverage.add(row)
        with self.assertRaises(ValueError):
            coverage.add(assess_target(*fixture("0", position=2, user="1"), 12))
        with self.assertRaises(ValueError):
            coverage.add(assess_target(*fixture("0", position=2, partition="test"), 12))
        malformed = dict(zip(POSITION_COLUMNS, assess_target(*fixture("0", position=2), 12)))
        malformed["candidate_legal"] = 0
        with self.assertRaises(ValueError):
            coverage.add(malformed)


if __name__ == "__main__":
    unittest.main(verbosity=2)
