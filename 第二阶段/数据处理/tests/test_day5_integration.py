"""Hand-calculated fixture covering the actual Day 5 CSV entry points."""
import csv
import gzip
from pathlib import Path
import sys
import unittest
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from day5_completion import (CANDIDATE_FIELDS, EVENT_FIELDS, FEATURE_FIELDS, USER_FIELDS,
                             generate)
from schema import FATE, TARGET_HISTORY, TRACE
from common import ROOT


def store(directory, key, fields, rows, compressed=False):
    path = directory / (key + (".csv.gz" if compressed else ".csv"))
    stream = gzip.open(path, "xt", encoding="utf-8", newline="") if compressed else path.open("x", encoding="utf-8", newline="")
    with stream:
        writer = csv.DictWriter(stream, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return {"path": path}


class IntegrationTests(unittest.TestCase):
    def test_all_three_outputs_keep_alias_and_no_target_user(self):
        directory = ROOT / "tmp" / ("day5_integration_" + uuid4().hex)
        directory.mkdir(parents=True)
        rows, targets, features, candidates, events, fates = [], [], [], [], [], []
        specifications = [("0", "train", "0", 1, 0, 1), ("0", "train", "4000", 2, 1, 2),
                          ("0", "train", "4000", 2, 1, 2), ("0", "train", "7600", 4, 2, 2),
                          ("0", "train", "12000", 5, 3, 3), ("1", "validation", "0", 6, 0, 1)]
        for position, (user, group, stamp, representative, h, session) in enumerate(specifications, 1):
            alias = position != representative
            target = group == "train"
            row = dict(source_id="F1", data_row_1based=str(position), user_id_normalized=user, video_id_normalized="0",
                       timestamp_exact=stamp, fixed_user_group=group, target_partition=group if target else "",
                       date="raw", representative_position=str(representative), merge_reason="EXACT" if alias else "",
                       exclusion_reasons="", retained="0" if alias else "1")
            rows.append(row)
            if not alias:
                events.append(dict(row, video_id="0", play_duration_usable="1", play_duration_seconds="2", watch_ratio_usable="1"))
                if target:
                    fates.append(dict(row, reason=""))
            if target:
                history = dict(row, h=str(h), h_status="project_assumption", h_reason="")
                targets.append(history)
                features.append(dict(history, sequence_real_count=str(h), sequence_order_available="1",
                                     at_exclusion_break="0", session_id=str(session)))
                candidates.append(dict(row, trace_retained=row["retained"], target_legal="1", candidate_count="2",
                                       timestamp_status="known", target_in_library="1", target_action_index="0",
                                       candidate_reasons_json="[]"))
        users = [dict(user_id_normalized="0", fixed_user_group="train"), dict(user_id_normalized="1", fixed_user_group="validation")]
        inputs = {key: store(directory, key, schema, values, zipped) for key, schema, values, zipped in (
            ("trace", TRACE, rows, False), ("target_h", TARGET_HISTORY, targets, False),
            ("features", FEATURE_FIELDS, features, True), ("events", EVENT_FIELDS, events, True),
            ("candidates", CANDIDATE_FIELDS, candidates, False), ("fates", FATE, fates, False), ("fixed_users", USER_FIELDS, users, False))}
        params = dict(T1="20000", T2="30000", h_sparse=12, expected_trace_positions=6,
                      expected_history_events=5, expected_fate_records=4,
                      expected_fixed_users={"train": 1, "validation": 1, "test": 0},
                      expected_original_targets={"train": 5, "validation": 0, "test": 0},
                      expected_no_target_users={"train": 0, "validation": 1, "test": 0})
        summary = generate(params, inputs, directory)["by_partition"]
        self.assertEqual(summary["train"]["position_coverage"], {"numerator": 4, "denominator": 5, "ratio": .8})
        self.assertEqual(summary["train"]["sessions"]["denominator"], 3)
        self.assertEqual(summary["train"]["sessions"]["eligible"], 1)
        self.assertEqual(summary["train"]["sessions"]["eligible_steps"], 2)
        self.assertEqual(summary["train"]["history_groups"]["sparse"]["original_positions"], 4)
        self.assertEqual(summary["validation"]["no_target_users"], 1)
        self.assertIsNone(summary["test"]["user_coverage"]["ratio"])
        with gzip.open(directory / "training_positions.csv.gz", "rt", encoding="utf-8", newline="") as stream:
            self.assertEqual([row["data_row_1based"] for row in csv.DictReader(stream)], ["2", "4"])
        with gzip.open(directory / "positions.csv.gz", "rt", encoding="utf-8", newline="") as stream:
            self.assertEqual([(r["data_row_1based"], r["scoreable"]) for r in csv.DictReader(stream)],
                             [("1", "1"), ("2", "1"), ("3", "0"), ("4", "1"), ("5", "1")])


if __name__ == "__main__":
    unittest.main()
