"""Retained CSV integration fixtures for original-position candidate coverage."""
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import sys
import unittest
from uuid import uuid4


CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from candidates import CandidatePool
from full_candidates import build_positions
from schema import RAW_COLUMNS, TRACE
import video_attributes
import video_library


TARGET_COLUMNS = (
    "source_id", "data_row_1based", "user_id", "user_id_normalized", "video_id",
    "video_id_normalized", "timestamp", "timestamp_exact", "user_hash_bucket",
    "fixed_user_group", "target_partition",
)
MIDNIGHT = 1593878400
BEIJING = timezone(timedelta(hours=8))


def write_csv(path, columns, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metadata(day="", usable="1", status="unique_valid", values=None, counts=None):
    return dict(upload_dt=day, upload_dt_usable=usable, upload_dt_status=status,
                upload_dt_valid_values_json=json.dumps([day] if values is None else values),
                upload_dt_row_status_counts_json=json.dumps({"valid": 1} if counts is None else counts))


class FullCandidateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.artifacts = CODE.parents[1] / "tmp" / ("full_candidates_tests_" + uuid4().hex)
        cls.artifacts.mkdir(parents=True)
        print(f"Retained full candidate integration fixtures: {cls.artifacts}", flush=True)

    def setUp(self):
        self.folder = self.artifacts / self._testMethodName
        self.folder.mkdir()
        self.evidence = []
        self.case_number = 0

    def tearDown(self):
        with (self.folder / "expected_and_actual.json").open("x", encoding="utf-8") as stream:
            json.dump(self.evidence, stream, ensure_ascii=False, indent=2, default=str)
            stream.write("\n")

    def new_case(self):
        self.case_number += 1
        folder = self.folder / str(self.case_number)
        folder.mkdir()
        return folder

    @staticmethod
    def pool():
        days = ("2020-07-04", "2020-07-05", "2020-07-06", "", "", "")
        videos = ("0", "2", "10", "20", "30", "40")
        rows = [dict(video_id=video, action_index=j, query_index=j + 1,
                     upload_dt=day, upload_dt_usable=str(int(bool(day))))
                for j, (video, day) in enumerate(zip(videos, days))]
        attrs = {"0": metadata(days[0]), "2": metadata(days[1]), "10": metadata(days[2]),
                 "20": metadata(usable="0", status="no_valid_value", values=[], counts={"missing": 1}),
                 "30": metadata(usable="0", status="conflict", values=["2020-07-03", "2020-07-04"], counts={"valid": 2}),
                 "40": metadata(usable="0", status="no_valid_value", values=[], counts={"invalid": 1}),
                 "99": metadata("2020-07-05"), "100": metadata("2020-07-03")}
        return CandidatePool(rows, attrs, library_id="synthetic-original-position-integration")

    @staticmethod
    def data(entries=None):
        if entries is None:
            entries = [
                ("0000", 0, "train"), ("0", 1, ""), ("2", -86400, "train"),
                ("2", 0, "validation"), ("2", 86400, "test"),
                ("20", 0, "train"), ("30", 0, "validation"), ("40", 0, "test"),
                ("99", 0, "validation"), ("99", 0, "validation"),
                ("0", 0, "test"), ("99", -86400, "train"), ("100", 2, ""),
            ]
        raw, targets, trace = [], [], []
        user_for = {"train": "0", "validation": "1", "test": "2", "": "0"}
        bucket_for = {"train": "19", "validation": "85", "test": "95", "": "19"}
        for pos, (video, offset, part) in enumerate(entries, 1):
            timestamp = str(MIDNIGHT + offset)
            displayed = datetime.fromtimestamp(int(timestamp), timezone.utc).astimezone(BEIJING)
            day = displayed.strftime("%Y%m%d")
            user = user_for[part]
            raw.append(dict(user_id=user, video_id=video, play_duration="0", video_duration="987654",
                            time=displayed.replace(tzinfo=None).isoformat(sep=" "), date=day,
                            timestamp=timestamp, watch_ratio="0"))
            tr = dict(source_id="F1", data_row_1based=str(pos), user_id_normalized=user,
                      video_id_normalized=video.lstrip("0") or "0", timestamp_exact=timestamp,
                      fixed_user_group=part or "train", target_partition=part, date=day,
                      representative_position=str(pos), merge_reason="", exclusion_reasons="", retained="1")
            trace.append(tr)
            if part:
                targets.append(dict(source_id="F1", data_row_1based=str(pos), user_id=user,
                                    user_id_normalized=user, video_id=video,
                                    video_id_normalized=video.lstrip("0") or "0", timestamp=timestamp,
                                    timestamp_exact=timestamp, user_hash_bucket=bucket_for[part],
                                    fixed_user_group=part, target_partition=part))
        if entries[0][0] == "0000" and len(entries) == 13:
            # date/time only diagnose the real timestamp-derived recommendation day.
            raw[0].update(date="19990101", time="1999-01-01 12:00:00")
            trace[0]["date"] = "19990101"
            for index in (8, 9):
                trace[index].update(exclusion_reasons="FEEDBACK_CONFLICT|SAME_TIME_DIFFERENT_VIDEO", retained="0")
            trace[9].update(representative_position="9", merge_reason="DATE_ONLY_DIFFERENCE")
            raw[9]["date"] = trace[9]["date"] = "19990101"
            trace[10].update(exclusion_reasons="SAME_TIME_DIFFERENT_VIDEO", retained="0")
        return raw, targets, trace

    def write_fixture(self, data=None, headers=None):
        folder = self.new_case()
        raw, targets, trace = data if data is not None else self.data()
        columns = headers or (RAW_COLUMNS, TARGET_COLUMNS, TRACE)
        paths = tuple(folder / name for name in ("raw.csv", "targets.csv", "trace.csv"))
        for path, names, rows in zip(paths, columns, (raw, targets, trace)):
            write_csv(path, names, rows)
        output = folder / "output"
        output.mkdir()
        return paths, output

    def run_fixture(self):
        paths, output = self.write_fixture()
        before = {path: path.read_bytes() for path in paths}
        expected = {"raw_records": 13, "partitions": {"train": 4, "validation": 4, "test": 3}}
        summary = build_positions(*paths, self.pool(), output, expected)
        for path, content in before.items():
            self.assertEqual(path.read_bytes(), content)
        self.evidence.append(dict(expected=expected, actual=summary))
        return paths, output, summary

    def test_original_positions_upload_boundaries_and_overlapping_trace_reasons(self):
        paths, output, summary = self.run_fixture()
        results = read_csv(output / "target_candidates.csv")
        originals = read_csv(paths[1])
        self.assertEqual(summary["raw_records"], 13)
        self.assertEqual(summary["target_records"], 11)
        self.assertEqual([r["data_row_1based"] for r in results], [r["data_row_1based"] for r in originals])
        for original, actual in zip(originals, results):
            self.assertEqual({key: actual[key] for key in TARGET_COLUMNS}, original)
        positions = {r["data_row_1based"]: r for r in results}
        zero = positions["1"]
        self.assertEqual((zero["video_id"], zero["target_action_index"], zero["target_query_index"]), ("0000", "0", "1"))
        self.assertEqual(zero["target_legal"], "1")
        self.assertEqual(zero["recommendation_date"], "2020-07-05")
        self.assertEqual((zero["date"], zero["time"]), ("19990101", "1999-01-01 12:00:00"))
        self.assertEqual(zero["source_date_matches_recommendation_date"], "0")
        self.assertEqual(zero["source_time_date_matches_recommendation_date"], "0")
        for pos, reason in (("3", "UPLOADED_AFTER_DAY"), ("4", "UPLOADED_SAME_DAY"),
                            ("6", "UPLOAD_MISSING"), ("7", "UPLOAD_CONFLICT"), ("8", "UPLOAD_INVALID")):
            self.assertEqual(positions[pos]["target_legal"], "0")
            self.assertIn(reason, json.loads(positions[pos]["candidate_reasons_json"]))
        self.assertEqual(positions["5"]["target_legal"], "1")
        merged = positions["10"]
        self.assertEqual(merged["representative_position"], "9")
        self.assertEqual(merged["trace_retained"], "0")
        self.assertEqual(json.loads(merged["position_problem_codes_json"]), [
            "TARGET_OUTSIDE_LIBRARY", "UPLOADED_SAME_DAY", "TRACE_MERGED:DATE_ONLY_DIFFERENCE",
            "TRACE_EXCLUDED:FEEDBACK_CONFLICT", "TRACE_EXCLUDED:SAME_TIME_DIFFERENT_VIDEO",
        ])
        self.assertEqual(positions["11"]["trace_retained"], "0")
        self.assertEqual(positions["11"]["target_legal"], "1")
        empty = positions["12"]
        self.assertEqual((empty["candidate_count"], empty["pool_empty"]), ("0", "1"))
        self.assertEqual(empty["target_action_index"], "")
        self.assertEqual(empty["target_query_index"], "")
        self.assertEqual(json.loads(empty["position_problem_codes_json"]),
                         ["TARGET_OUTSIDE_LIBRARY", "UPLOADED_AFTER_DAY", "EMPTY_CANDIDATE_POOL"])
        self.assertEqual(len(results), len(originals))  # Neither merged nor excluded targets disappear.
        self.evidence.append(dict(actual_positions=results))

    def test_partition_denominators_and_shared_daily_candidate_hashes(self):
        _, output, summary = self.run_fixture()
        expected = {
            "train": dict(original_positions=4, candidate_legal=1, candidate_illegal=3, candidate_unknown=0,
                          merged_positions=0, excluded_positions=0, empty_pool_positions=2, multiple_problem_positions=2),
            "validation": dict(original_positions=4, candidate_legal=0, candidate_illegal=4, candidate_unknown=0,
                               merged_positions=1, excluded_positions=2, empty_pool_positions=0, multiple_problem_positions=2),
            "test": dict(original_positions=3, candidate_legal=2, candidate_illegal=1, candidate_unknown=0,
                         merged_positions=0, excluded_positions=1, empty_pool_positions=0, multiple_problem_positions=0),
        }
        for part, fields in expected.items():
            self.assertEqual({name: summary["partitions"][part][name] for name in fields}, fields)
        sets = read_csv(output / "candidate_sets.csv")
        self.assertEqual([r["recommendation_date"] for r in sets], ["2020-07-04", "2020-07-05", "2020-07-06"])
        self.assertEqual(summary["candidate_days"], 3)
        self.assertEqual([json.loads(r["video_ids_json"]) for r in sets], [[], ["0"], ["0", "2"]])
        for record in sets:
            values = [json.loads(record[name]) for name in ("video_ids_json", "action_indices_json", "query_indices_json")]
            digest = hashlib.sha256(json.dumps(values, separators=(",", ":")).encode()).hexdigest()
            self.assertEqual(record["candidate_set_sha256"], digest)
            self.assertEqual(int(record["candidate_count"]), len(values[0]))
        self.assertEqual(summary["reason_counts"]["validation"]["TARGET_OUTSIDE_LIBRARY"], 2)
        self.evidence.append(dict(expected_partitions=expected, actual_shared_sets=sets))

    def test_outputs_repeat_byte_exactly_and_existing_result_is_not_overwritten(self):
        paths, output, _ = self.run_fixture()
        files = ("target_candidates.csv", "candidate_sets.csv")
        originals = {name: (output / name).read_bytes() for name in files}
        repeated = output.parent / "repeated"
        repeated.mkdir()
        build_positions(*paths, self.pool(), repeated)
        self.assertEqual(originals, {name: (repeated / name).read_bytes() for name in files})
        with self.assertRaises((ValueError, FileExistsError)):
            build_positions(*paths, self.pool(), output)
        self.assertEqual(originals, {name: (output / name).read_bytes() for name in files})

    def test_stream_rejects_truncated_or_extra_trace_and_unconsumed_targets(self):
        for failure in ("short_trace", "extra_trace", "unconsumed_target", "dropped_target"):
            with self.subTest(failure=failure):
                raw, targets, trace = self.data()
                if failure == "short_trace":
                    trace = trace[:-1]  # A non-target tail must still be consumed and checked.
                elif failure == "extra_trace":
                    trace.append(dict(trace[-1], data_row_1based="14"))
                elif failure == "unconsumed_target":
                    targets.append(dict(targets[-1], data_row_1based="99"))
                else:
                    targets = targets[1:]
                paths, output = self.write_fixture((raw, targets, trace))
                before = {p: p.read_bytes() for p in paths}
                with self.assertRaises(ValueError):
                    build_positions(*paths, self.pool(), output)
                self.assertEqual(before, {p: p.read_bytes() for p in paths})
                self.evidence.append(dict(rejected_case=failure))

    def test_stream_rejects_position_order_identity_timestamp_and_partition_mismatch(self):
        for failure in ("target_order", "target_duplicate", "trace_position", "target_video", "raw_time", "partition"):
            with self.subTest(failure=failure):
                raw, targets, trace = self.data()
                if failure == "target_order":
                    targets[0], targets[1] = targets[1], targets[0]
                elif failure == "target_duplicate":
                    targets.insert(1, dict(targets[0]))
                elif failure == "trace_position":
                    trace[1]["data_row_1based"] = "3"
                elif failure == "target_video":
                    targets[0].update(video_id="99", video_id_normalized="99")
                elif failure == "raw_time":
                    raw[0]["timestamp"] = str(MIDNIGHT + 1)
                else:
                    targets[0].update(fixed_user_group="validation", target_partition="validation")
                paths, output = self.write_fixture((raw, targets, trace))
                with self.assertRaises(ValueError):
                    build_positions(*paths, self.pool(), output)
                self.evidence.append(dict(rejected_case=failure))

    def test_strict_source_headers_and_expected_scope_are_enforced(self):
        for changed in range(3):
            with self.subTest(header_file=changed):
                headers = [RAW_COLUMNS, TARGET_COLUMNS, TRACE]
                headers[changed] = tuple(reversed(headers[changed]))
                paths, output = self.write_fixture(headers=headers)
                with self.assertRaises(ValueError):
                    build_positions(*paths, self.pool(), output)
        paths, output = self.write_fixture()
        with self.assertRaises(ValueError):
            build_positions(*paths, self.pool(), output,
                            {"raw_records": 13, "partitions": {"train": 3, "validation": 4, "test": 3}})

    def test_attribute_library_history_and_target_pipeline_keeps_missing_length_video(self):
        folder = self.new_case()
        categories, daily, train = (folder / name for name in ("categories.csv", "daily.csv", "train.csv"))
        write_csv(categories, ("video_id", "feat"), [dict(video_id=v, feat=f) for v, f in
                                                   (("0", "[8]"), ("2", "[1,2]"), ("99", "[3]"))])
        daily_columns = ("video_id", "date", "upload_dt", "video_duration", "video_tag_id", "video_tag_name")
        write_csv(daily, daily_columns, [
            dict(zip(daily_columns, ("0", "20200705", "2020-07-04", "", "7", "stable"))),
            dict(zip(daily_columns, ("2", "20200705", "2020-07-05", "1000", "7", "stable"))),
            dict(zip(daily_columns, ("99", "20200705", "2020-07-05", "500", "7", "stable"))),
        ])
        write_csv(train, ("video_id", "video_id_normalized", "video_duration"),
                  [dict(video_id=v, video_id_normalized=n, video_duration="987654")
                   for v, n in (("0", "0"), ("0000", "0"), ("2", "2"))])
        sources_before = {p: p.read_bytes() for p in (categories, daily, train)}
        attr_output, library_output = folder / "attributes", folder / "library"
        attr_output.mkdir()
        library_output.mkdir()
        attr_summary = video_attributes.build(categories, daily, train, attr_output, {"records": 3, "videos": 2})
        library_summary = video_library.build(train, attr_output / "training_video_attributes.csv", library_output,
                                              {"records": 3, "videos": 2})
        manifest = dict(frozen=True, M=2, data_outputs=[dict(path=str(library_output / name), sha256=sha(library_output / name))
                                                       for name in video_library.DATA_FILES])
        (library_output / "library_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        frozen = video_library.FrozenVideoLibrary(library_output)
        self.assertEqual(library_summary["M"], 2)
        self.assertEqual(frozen.action_index("0"), 0)
        zero = next(r for r in frozen.rows if r["video_id"] == "0")
        self.assertEqual((zero["content_length_seconds"], zero["content_length_usable"]), ("0", "0"))
        self.assertEqual(frozen.query_index(None), 0)
        self.assertEqual(frozen.query_index("0"), 1)
        self.assertEqual(frozen.query_index("99"), 3)  # Library-external history uses UNK.
        self.assertIsNone(frozen.action_index("99"))
        attributes = {r["video_id"]: r for r in read_csv(attr_output / "video_attributes_all.csv")}
        pool = CandidatePool(frozen.rows, attributes, library_id="synthetic-frozen-library")
        paths, output = self.write_fixture(self.data([("0", 0, "train"), ("99", 0, "train")]))
        summary = build_positions(*paths, pool, output,
                                  {"raw_records": 2, "partitions": {"train": 2, "validation": 0, "test": 0}})
        results = read_csv(output / "target_candidates.csv")
        self.assertEqual(results[0]["target_legal"], "1")
        self.assertEqual((results[0]["target_action_index"], results[0]["target_query_index"]), ("0", "1"))
        self.assertEqual(results[1]["target_legal"], "0")
        self.assertEqual((results[1]["target_action_index"], results[1]["target_query_index"]), ("", ""))
        self.assertTrue({"TARGET_OUTSIDE_LIBRARY", "UPLOADED_SAME_DAY"}.issubset(
            json.loads(results[1]["candidate_reasons_json"])))
        self.assertEqual(pool.at(MIDNIGHT).video_ids, ("0",))
        self.assertEqual(sources_before, {p: p.read_bytes() for p in sources_before})
        self.evidence.append(dict(attribute_summary=attr_summary, library_summary=library_summary,
                                  actual_summary=summary, actual_positions=results))


if __name__ == "__main__":
    unittest.main(verbosity=2)
