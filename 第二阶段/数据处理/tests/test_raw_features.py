"""Retained tiny integration fixtures for the raw-only downstream chain."""
import csv
from decimal import Decimal
import gzip
import json
from pathlib import Path
import sys
import unittest
from uuid import uuid4

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from common import ROOT, fingerprint, write_json
from full_candidates import TARGET_COLUMNS
from raw_features import build, history_threshold
from schema import FATE, HISTORY_MEMBERS, RAW_COLUMNS, TARGET_HISTORY, TRACE
from user_features import QUALITY_NEEDED


def store(path, fields, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return fingerprint(path)


def read(path):
    opener = gzip.open if path.suffix == ".gz" else Path.open
    with opener(path, "rt" if path.suffix == ".gz" else "r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class RawFeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = ROOT / "tmp" / ("raw_features_tests_" + uuid4().hex)
        cls.root.mkdir(parents=True)
        print(f"Retained raw-feature fixtures: {cls.root}", flush=True)

    def fixture(self):
        root = self.root / self._testMethodName
        root.mkdir()
        raw_dir, out = root / "raw", root / "new_run"
        raw_dir.mkdir()
        out.mkdir()
        core = out / "core"
        core.mkdir()
        base = 1593878400
        specifications = [("0", "train", 0, "0", None), ("0", "train", 4000, "1", None),
                          ("0", "train", 4000, "1", 2), ("0", "train", 7600, "0", None),
                          ("0", "train", 12000, "0", None),
                          ("1", "validation", 100, "99", None), ("1", "validation", 21000, "0", None),
                          ("1", "validation", 24600, "1", None), ("1", "validation", 28500, "0", None),
                          ("2", "test", 0, "99", None), ("2", "test", 31000, "0", None),
                          ("2", "test", 35000, "0", None), ("3", "validation", 0, "99", None)]
        raws, traces, quality, targets, target_h, members, fates, filtered = ([] for _ in range(8))
        previous = {}
        h_distribution = {}
        for position, (user, group, offset, video, representative) in enumerate(specifications, 1):
            stamp = base + offset
            part = "train" if offset < 20000 else "validation" if offset < 30000 else "test"
            target = part if group == part else ""
            alias = representative is not None
            h = sum(t < stamp for t in previous.get(user, []))
            row = dict(user_id=user, video_id=video, play_duration="1000", video_duration="1000",
                       time="2020-07-05 00:00:00", date="20200705", timestamp=str(stamp), watch_ratio="1.5")
            raws.append(row)
            trace = dict(source_id="F1", data_row_1based=str(position), user_id_normalized=user,
                         video_id_normalized=video, timestamp_exact=str(stamp), fixed_user_group=group,
                         target_partition=target, date=row["date"], representative_position=str(representative or position),
                         merge_reason="EXACT_ORIGINAL_8" if alias else "", exclusion_reasons="", retained="0" if alias else "1")
            traces.append(trace)
            if target:
                targets.append(dict(row, **{k:v for k,v in trace.items() if k not in row}, user_hash_bucket="0"))
                target_h.append(dict(trace, h=str(h), h_status="project_assumption", h_reason=""))
            if not alias:
                previous.setdefault(user, []).append(stamp)
                q = dict(row, **{k:v for k,v in trace.items() if k not in row}, play_duration_seconds="1",
                         video_duration_seconds="1", play_duration_usable="1", video_duration_usable="1",
                         watch_ratio_usable="1", quality_review_reasons="")
                quality.append(q)
                members.append(dict(trace, h=str(h)))
                if target == "train":
                    fates.append(dict(trace, f_user="4", f_video="2", reason=""))
                    filtered.append(q)
                    h_distribution[h] = h_distribution.get(h, 0) + 1
        inputs = {
            "raw": store(raw_dir / "big_matrix.csv", RAW_COLUMNS, raws),
            "category": store(raw_dir / "item_categories.csv", ("video_id", "feat"),
                              [dict(video_id=v, feat="[0,1]") for v in ("0", "1", "99")]),
            "daily": store(raw_dir / "item_daily_features.csv",
                           ("video_id", "date", "upload_dt", "video_duration", "video_tag_id", "video_tag_name"),
                           [dict(video_id=v, date="20200705", upload_dt="2020-07-04",
                                 video_duration="" if v == "1" else "1000", video_tag_id="7", video_tag_name="tag")
                            for v in ("0", "1", "99")])}
        fixed_rows = [dict(user_id_normalized=u, fixed_user_group=g) for u,g in
                      (("0","train"),("1","validation"),("2","test"),("3","validation"))]
        fields = ("user_id_normalized", "fixed_user_group")
        inputs.update(targets=store(core / "targets.csv", TARGET_COLUMNS, targets),
                      fixed_users=store(core / "fixed_users.csv", fields, fixed_rows),
                      no_target_users=store(core / "no_target_users.csv", fields, fixed_rows[-1:]))
        core_outputs = [store(core / "trace.csv", TRACE, traces),
                        store(core / "quality.csv", tuple(dict.fromkeys(RAW_COLUMNS + QUALITY_NEEDED)), quality),
                        store(core / "history_members.csv", HISTORY_MEMBERS, members),
                        store(core / "target_h.csv", TARGET_HISTORY, target_h),
                        store(core / "training_fates.csv", FATE, fates),
                        store(core / "filtered_train.csv", tuple(dict.fromkeys(RAW_COLUMNS + QUALITY_NEEDED)), filtered),
                        store(core / "training_h_distribution.csv", ("h", "positions"),
                              [dict(h=h, positions=n) for h,n in sorted(h_distribution.items())])]
        den = {"train":5,"validation":3,"test":2}
        results = {"clean": {}, "history": dict(original_rows=13, history_members=12, original_targets=den),
                   "frequency": dict(train_records=4, filtered_records=4, filtered_videos=2),
                   "split": dict(fixed_users={"train":1,"validation":2,"test":1},
                                 no_target_users={"train":0,"validation":1,"test":0}, original_targets=den)}
        for name, result in results.items():
            write_json(core / (name + ".stage.json"), {"status":"PASS", "result":result,
                       "outputs":core_outputs if name=="clean" else []})
        return raw_dir, out, core, inputs, dict(T1=str(base+20000), T2=str(base+30000))

    def test_downstream_keeps_original_denominators_alias_and_oov_history(self):
        raw, out, core, inputs, config = self.fixture()
        result = build(raw, out, config, core, inputs)
        self.assertEqual(result["h_sparse"]["h_sparse"], 1)
        self.assertEqual(result["original_targets"], {"train":5,"validation":3,"test":2})
        features = read(out / "features/target_features.csv.gz")
        self.assertEqual(len(features),10)
        self.assertEqual(features[0]["h"],"0")
        self.assertEqual(json.loads(features[0]["sequence_query_indices_json"]),[0]*10)
        # An alias is retained in the original-target denominator, without a
        # duplicate event being appended to the next recommendation's history.
        self.assertEqual(features[1]["h"],features[2]["h"])
        self.assertEqual(features[3]["h"],"2")
        self.assertEqual(features[1]["session_id"],features[3]["session_id"])
        self.assertEqual(features[0]["mean_play_available"],"0")
        self.assertEqual(features[1]["watch_ratio_sum"],"1.5")
        library = read(out / "library/video_library.csv")
        self.assertEqual([(r["video_id"],r["action_index"],r["query_index"]) for r in library],[("0","0","1"),("1","1","2")])
        self.assertEqual(library[1]["content_length_usable"],"0")
        events = read(out / "features/history_events.csv.gz")
        oov = next(r for r in events if r["video_id"]=="99")
        self.assertEqual(oov["query_index"],"3")
        self.assertEqual(oov["category_usable"],"1")
        summary = json.loads((out / "day5/summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["by_partition"]["validation"]["no_target_users"],1)
        self.assertEqual(summary["by_partition"]["train"]["sessions"]["eligible_steps"],2)
        positions = read(out / "day5/positions.csv.gz")
        self.assertEqual(next(r for r in positions if r["data_row_1based"]=="3")["scoreable"],"0")
        self.assertTrue(all(fingerprint(ref["path"])["sha256"]==ref["sha256"] for ref in inputs.values()))
        with self.assertRaisesRegex(ValueError,"拒绝覆盖"):
            build(raw,out,config,core,inputs)

    def test_p1_nearest_rank_uses_training_positive_h_only(self):
        path = self.root / (self._testMethodName + ".csv")
        store(path,("h","positions"),[dict(h=0,positions=100),dict(h=2,positions=1),dict(h=9,positions=99)])
        result=history_threshold(path,200)
        self.assertEqual(result["h_sparse"],2)
        self.assertEqual(result["positive_h_denominator"],100)
        self.assertEqual(result["rank"],1)

    def test_zero_only_training_does_not_invent_sparse_threshold(self):
        path=self.root / (self._testMethodName + ".csv")
        store(path,("h","positions"),[dict(h=0,positions=3)])
        with self.assertRaisesRegex(ValueError,"训练正h为空"):
            history_threshold(path,3)


if __name__=="__main__":
    unittest.main()
