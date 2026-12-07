"""Auditable v2 examples with explicit expected positions and history counts."""
from contextlib import ExitStack
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
import clean
import frequency
import history
from common import fingerprint, load_json, read_csv, write_csv, write_json
from schema import PARTITIONS, Q1_COLUMNS, RAW_COLUMNS


def read(path):
    with ExitStack() as stack:
        reader = read_csv(stack, path)
        columns = next(reader)
        return [dict(zip(columns, line)) for line in reader]


def write_rows(path, columns, rows):
    with ExitStack() as stack:
        write_csv(stack, path, columns).writerows(rows)
    return path


def make_interactions(folder):
    # Source order differs from chronological order. Rows 4 and 5 merge and
    # resolve to row 1. The overlapping conflict at t=30 removes 3, 6 and 8.
    events = [
        ("10", "20", "20200706", "0", "0"),
        ("99", "10", "20200705", "1000", "2"),
        ("10", "30", "20200705", "1000", "1"),
        ("10", "20", "20200705", "0", "0"),
        ("10", "20", "20200705", "0", "0"),
        ("10", "30", "20200705", "2000", "2"),
        ("10", "40", "20200705", "", ""),
        ("11", "30", "20200705", "1000", "1"),
    ]
    target_columns = [
        "source_id", "data_row_1based", "user_id_normalized", "video_id_normalized",
        "timestamp_exact", "fixed_user_group", "target_partition",
    ]
    with ExitStack() as stack:
        quality = write_csv(stack, folder / "quality_input.csv", Q1_COLUMNS)
        original = write_csv(stack, folder / "raw.csv", RAW_COLUMNS)
        targets = write_csv(stack, folder / "original_targets.csv", target_columns)
        for i, (video, ts, day, play, ratio) in enumerate(events, 1):
            row = dict.fromkeys(Q1_COLUMNS, "")
            row.update(user_id="0", user_id_normalized="0", video_id=video,
                       video_id_normalized=video, timestamp=ts, timestamp_exact=ts,
                       date=day, time="ignored for recommendation day",
                       play_duration=play, video_duration="1000", watch_ratio=ratio,
                       source_id="F1", data_row_1based=str(i), fixed_user_group="train",
                       target_partition="train", play_duration_usable=str(int(bool(play))),
                       video_duration_usable="1", watch_ratio_usable=str(int(bool(ratio))))
            quality.writerow(row[key] for key in Q1_COLUMNS)
            original.writerow(row[key] for key in RAW_COLUMNS)
            targets.writerow(row[key] for key in target_columns)
    return {
        "quality_v1": folder / "quality_input.csv",
        "raw": folder / "raw.csv",
        "targets": folder / "original_targets.csv",
    }


TRAINING = {
    "filtering_mode": "once", "min_user_frequency": 1,
    "min_video_frequency": 2, "long_tail_max_frequency": 214,
}


class V2Examples(unittest.TestCase):
    def test_clean_history_and_frequency(self):
        folder = Path(tempfile.mkdtemp(prefix="bytedance-v2-test-"))
        config = {"inputs": {key: {"path": str(path)} for key, path in make_interactions(folder).items()},
                  "T1": "100", "training": TRAINING}
        result = clean.run(config, folder)
        self.assertEqual([result[k] for k in ("merged_exact_records", "merged_date_only_records",
                                               "removed_union_records", "overlapping_exclusion_records",
                                               "retained_records")], [1, 1, 3, 2, 3])
        trace = read(folder / "trace.csv")
        self.assertEqual([r["representative_position"] for r in trace], ["1", "2", "3", "1", "1", "6", "7", "8"])
        self.assertEqual([r["data_row_1based"] for r in trace if r["retained"] == "1"], ["1", "2", "7"])
        quality = read(folder / "quality.csv")
        self.assertEqual([r["play_duration_seconds"] for r in quality], ["0.000", "1.000", ""])
        self.assertEqual(quality[1]["watch_ratio"], "2")
        self.assertEqual(quality[0]["recommendation_date"], "1970-01-01")
        self.assertEqual(quality[0]["daily_content_length_usable"], "0")
        history.run(config, folder)
        self.assertEqual([r["h"] for r in read(folder / "target_h.csv")],
                         ["1", "0", "2", "1", "1", "2", "2", "2"])
        self.assertEqual([r["data_row_1based"] for r in read(folder / "history_members.csv")],
                         ["2", "1", "7"])
        counts = frequency.run(config, folder)
        self.assertEqual((counts["user_frequency_sum"], counts["video_frequency_sum"],
                          counts["filtered_records"], counts["long_tail_videos"]), (3, 3, 2, 2))

    def test_cli_runs_from_standalone_v2_directory(self):
        root = Path(tempfile.mkdtemp(prefix="bytedance-v2-cli-"))
        code = root / "第二阶段/数据处理"
        shutil.copytree(CODE, code, ignore=shutil.ignore_patterns("__pycache__"))
        outputs = root / "第二阶段/预处理数据"
        outputs.mkdir()
        fixture = root / "synthetic"
        fixture.mkdir()
        paths = make_interactions(fixture)
        user_columns = ["user_id_normalized", "user_hash_bucket", "fixed_user_group"]
        paths.update(
            category=write_rows(fixture / "categories.csv", ["video_id"], [("10",), ("11",), ("99",)]),
            fixed_users=write_rows(fixture / "fixed_users.csv", user_columns, [("0", "19", "train")]),
            no_target_users=write_rows(fixture / "no_target_users.csv", user_columns, []),
            target_reasons=write_rows(fixture / "target_reasons.csv", ["reason"], []),
            registry_audit=fixture / "registry.json",
            daily_evidence=fixture / "daily.json",
            rule=fixture / "rule.json",
        )
        cutpoints = {"T1": "100", "T2": "200"}
        write_json(paths["registry_audit"], {
            "cutpoints": cutpoints,
            "groups": {group: {"target_records": 8 if group == "train" else 0,
                               "fixed_users": 1 if group == "train" else 0,
                               "zero_target_users": 0} for group in PARTITIONS},
        })
        write_json(paths["daily_evidence"], {"status": "PASS", "daily_independent_reference": {}})
        write_json(paths["rule"], {"rule_version": "synthetic-v2", "training_parameters": TRAINING})
        fixture_config = fixture / "config.json"
        write_json(fixture_config, {
            **cutpoints, "rule_version": "synthetic-v2", "training": TRAINING,
            "inputs": {key: {"path": path.relative_to(root).as_posix(), "sha256": fingerprint(path)["sha256"]}
                       for key, path in paths.items()},
        })
        completed = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", str(code / "run.py"),
             "--run-id", "v2-synthetic", "--config", str(fixture_config)],
            cwd=root, capture_output=True, encoding="utf-8", timeout=90,
        )
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        run = outputs / "v2-synthetic"
        self.assertIsNone(load_json(run / "run.json")["base_git_head"])
        self.assertTrue((run / "snapshots/stats_metrics.py").is_file())
        for stage in ("split", "clean", "history", "frequency", "stats", "check"):
            self.assertEqual(load_json(run / f"{stage}.stage.json")["status"], "PASS")
        stats = load_json(run / "stats.stage.json")["result"]["results"]
        self.assertEqual([stats[scope]["records"]
                          for scope in ("raw_full", "quality_full", "quality_train", "filtered_train")],
                         [8, 3, 3, 2])
        self.assertEqual(load_json(run / "check.stage.json")["result"]["original_rows"], 8)

    def test_same_time_batch_and_non_target_history(self):
        rows = [
            ["F1", "1", "0", "5", "10", "test", "", "", "1", "", "", "1"],
            ["F1", "2", "0", "5", "20", "test", "test", "", "2", "", "", "1"],
            ["F1", "3", "0", "5", "20.0", "test", "test", "", "3", "", "", "1"],
            ["F1", "4", "0", "8", "30", "test", "test", "", "4", "", "", "1"],
        ]
        counts, _ = history.counts_before(rows)
        self.assertEqual(counts, {"1": 0, "2": 1, "3": 1, "4": 3})


if __name__ == "__main__":
    unittest.main()
