import os
from contextlib import ExitStack
from itertools import groupby
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from single_step_coverage_audit import (BASELINE, EVENTS, FATES, SESSION, TRACE, decisions, group_trace,
                                        candidate_sets_record, load_pools, right_boundary)
from day5_completion import UserStream, declared_output, projected_rows
from common import load_json


def row(position, stamp, video="0", *, keep=True, alias=None, reason="", outside=False, part="test"):
    return {"data_row_1based": str(position), "timestamp_exact": str(stamp), "video_id_normalized": video,
            "representative_position": str(position if alias is None else alias), "exclusion_reasons": reason,
            "retained": str(int(keep)), "target_partition": "" if outside else part}


def outcomes(rows, *, watches=None, dropped=None, pools=None, part="test", rejected=()):
    watches = watches or {}
    events = {int(r["data_row_1based"]): {"watch_ratio_usable": "1", "watch_ratio": watches.get(int(r["data_row_1based"]), "1")}
              for r in rows if r["retained"] == "1" and int(r["data_row_1based"]) != dropped}
    fates = {position: {"retained": str(int(position not in rejected))} for position in events}
    pools = {"1970-01-01": {"0", "2"}, "1970-01-02": {"0", "2"}} if pools is None else pools
    return {position: (status, outside) for _, batch in decisions(group_trace(rows), events, fates, pools, part, 3600)
            for position, status, outside in batch}


class TrialCases(unittest.TestCase):
    def test_out_of_pool_next_does_not_reject_previous(self):
        result = outcomes([row(1, 10), row(2, 11, "99"), row(3, 12, "2"), row(4, 13)],
                          watches={1: "0", 3: "2.3"})
        self.assertEqual(result, {1: ("continuing", True), 2: ("CURRENT_TARGET_NOT_LEGAL", False),
                                  3: ("continuing", False), 4: ("RIGHT_OBSERVATION_EDGE", False)})

    def test_next_feedback_is_not_required(self):
        result = outcomes([row(1, 10), row(2, 11), row(3, 12)], watches={2: ""})
        self.assertEqual(result[1], ("continuing", False))
        self.assertEqual(result[2], ("CURRENT_WATCH_RATIO_UNAVAILABLE", False))

    def test_nonfinite_or_negative_feedback_is_ineligible(self):
        for text in ("NaN", "Infinity", "-0.1", ""):
            with self.subTest(text=text):
                self.assertEqual(outcomes([row(1, 10), row(2, 11)], watches={1: text})[1][0],
                                 "CURRENT_WATCH_RATIO_UNAVAILABLE")

    def test_current_fate_only_for_train(self):
        result = outcomes([row(1, 10), row(2, 11), row(3, 12)], part="train", rejected=(2,))
        self.assertEqual(result[1][0], "continuing")
        self.assertEqual(result[2][0], "CURRENT_TRAINING_FILTER_REJECTED")
        for part in ("validation", "test"):
            self.assertEqual(outcomes([row(1, 10), row(2, 11)], part=part, rejected=(1,))[1][0], "continuing")

    def test_exact_gap_then_confirmed_end(self):
        rows = [row(1, 10), row(2, 3610), row(3, "7210.0001")]
        self.assertEqual([status for status, _ in outcomes(rows).values()],
                         ["continuing", "terminal", "RIGHT_OBSERVATION_EDGE"])
        self.assertEqual(right_boundary(group_trace(rows), 1, 2), ("confirmed", "3"))

    def test_outside_window_cannot_confirm_end(self):
        for stamp, reason in ((3610, "RIGHT_WINDOW_TRUNCATED"), (3611, "RIGHT_EVIDENCE_OUTSIDE_WINDOW")):
            with self.subTest(stamp=stamp):
                self.assertEqual(outcomes([row(1, 10), row(2, stamp, outside=True)])[1][0], reason)

    def test_excluded_group_blocks_previous_but_not_later_transition(self):
        result = outcomes([row(1, 10), row(2, 20, keep=False, reason="conflict"), row(3, 30), row(4, 40)])
        self.assertEqual(result[1][0], "NEXT_ORDER_UNAVAILABLE")
        self.assertEqual(result[2][0], "CURRENT_ORDER_OR_RETENTION_UNAVAILABLE")
        self.assertEqual(result[3][0], "continuing")

    def test_distinct_same_time_representatives_are_unordered(self):
        result = outcomes([row(1, 10), row(3, 11), row(2, 11, "2"), row(4, 12)])
        self.assertEqual(result[1][0], "NEXT_ORDER_UNAVAILABLE")
        self.assertEqual(result[2][0], "CURRENT_ORDER_OR_RETENTION_UNAVAILABLE")
        self.assertEqual(result[3][0], "CURRENT_ORDER_OR_RETENTION_UNAVAILABLE")

    def test_alias_counts_once_as_a_step(self):
        rows = [row(1, 10), row(3, 11, keep=False, alias=2), row(2, 11), row(4, 12)]
        self.assertEqual(list(outcomes(rows)), [1, 2, 4])
        self.assertEqual([len(groups.rows) for groups in group_trace(rows)], [1, 2, 1])

    def test_next_pool_missing_empty_or_state_missing(self):
        rows = [row(1, 57599), row(2, 57600)]
        self.assertEqual(outcomes(rows, dropped=2)[1][0], "NEXT_STATE_UNAVAILABLE")
        self.assertEqual(outcomes(rows, pools={"1970-01-01": {"0"}, "1970-01-02": set()})[1][0], "NEXT_POOL_EMPTY")
        self.assertEqual(outcomes(rows, pools={"1970-01-01": {"0"}})[1][0], "NEXT_POOL_UNKNOWN")

    @unittest.skipUnless(os.getenv("BYTEDANCE_SINGLE_STEP_REAL_SAMPLE") == "1", "requires the frozen local Day 5 files")
    def test_existing_user4_session45(self):
        manifest = load_json(BASELINE)
        with ExitStack() as stack:
            def input_rows(name, fields):
                return projected_rows(stack, manifest["inputs"][name]["path"], fields)

            trace = next(list(block) for user, block in groupby(input_rows("trace", TRACE), key=lambda r: r["user_id_normalized"])
                         if user == "4")
            streams = [UserStream(input_rows(name, fields), name) for name, fields in (("events", EVENTS), ("fates", FATES))]
            samples = []
            for stream in streams:
                while stream.current is not None and stream.current[0] != "4":
                    stream.take(stream.current[0])
                samples.append(stream.take("4"))
            pools = load_pools(stack, candidate_sets_record(manifest)["path"])
            sessions = projected_rows(stack, declared_output(manifest, "sessions.csv.gz")["path"], SESSION)
            frozen = next(r for r in sessions if r["user_id_normalized"] == "4" and r["session_id"] == "45")
            self.assertEqual(frozen["eligible"], "0")
            groups = group_trace(trace)
            audited = {position: (index, status, outside)
                       for index, batch in decisions(groups, *samples, pools, "train", 3600)
                       for position, status, outside in batch}
            index, status, outside = audited[8768]
            self.assertEqual((status, outside), ("continuing", True))
            self.assertEqual(groups[index + 1].representatives[0]["data_row_1based"], "8769")
            self.assertEqual(audited[8769][1], "CURRENT_TARGET_NOT_LEGAL")
            self.assertEqual(len(pools["2020-08-02"]), 5236)


if __name__ == "__main__":
    unittest.main()
