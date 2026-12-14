"""SASRec 基线样本生成测试套件。用手工构造的输入检验历史回查、对照抽样和异常处理。"""
import csv
import gzip
import io
import json
from pathlib import Path
import tempfile
import unittest

from generate_samples import generate


TRAINING = "day5/training_positions.csv.gz"
FEATURES = "features/target_features.csv.gz"
EVENTS = "features/history_events.csv.gz"
TARGETS = "candidates/target_candidates.csv"
POOLS = "candidates/candidate_sets.csv"


def fixture():
    """无参数。构造一个训练位置、两次历史观看和两个候选视频，返回五张输入表的相对路径到记录列表的映射。"""
    position = dict(source_id="F1", data_row_1based="9", user_id_normalized="5")
    training = dict(position, session_id="2")
    target = dict(position, video_id_normalized="6789", timestamp_exact="1593890882.3200000003",
                  fixed_user_group="train", target_partition="train", representative_position="9")
    # Both earlier events have larger source row numbers. One repeats the target
    # video, and the other is the only eligible contrast.
    history = [
        dict(position, data_row_1based="11", timestamp_exact="1593890882.3200000001",
             video_id="6789", query_index="4626"),
        dict(position, data_row_1based="12", timestamp_exact="1593890882.3200000002",
             video_id="6790", query_index="4627"),
    ]
    feature = dict(target, session_id="2", retained="1", sequence_order_available="1",
                   sequence_real_count="2", sequence_oov_count="0",
                   sequence_positions_json=json.dumps([None] * 8 + [11, 12]),
                   sequence_video_ids_json=json.dumps([None] * 8 + ["6789", "6790"]),
                   sequence_query_indices_json=json.dumps([0] * 8 + [4626, 4627]),
                   sequence_history_mask_json=json.dumps([0] * 8 + [1, 1]))
    candidate = dict(target, video_id="6789", trace_retained="1", target_legal="1",
                     target_in_library="1", target_action_index="4625", target_query_index="4626",
                     recommendation_date="2020-07-05", candidate_count="2")
    pool = dict(recommendation_date="2020-07-05", candidate_count="2",
                video_ids_json='["6789","6790"]', action_indices_json="[4625,4626]",
                query_indices_json="[4626,4627]")
    return {TRAINING: [training], FEATURES: [feature], EVENTS: history,
            TARGETS: [candidate], POOLS: [pool]}


class SampleTests(unittest.TestCase):
    """使用临时输入表检验监督样本生成器的输出、跳过记录及数据校验。"""

    def setUp(self):
        """无额外参数。准备测试表、字段和临时目录，登记清理动作，无返回值。"""
        self.rows = fixture()
        self.fields = {name: list(rows[0]) for name, rows in self.rows.items()}
        self.root = Path(tempfile.mkdtemp(prefix="sasrec_test_"))
        self.addCleanup(self.root.rmdir)
        for dirname in ("day5", "features", "candidates"):
            directory = self.root / dirname
            directory.mkdir()
            self.addCleanup(directory.rmdir)
        for name in self.rows:
            self.addCleanup((self.root / name).unlink, missing_ok=True)

    def generate_rows(self, positions=frozenset({("F1", 9)})):
        """写入测试表并按原位置集合 positions 生成样本，None 表示全部位置。

        返回有效数与跳过数组成的计数对、有效样本列表和跳过记录列表。
        """
        for name, rows in self.rows.items():
            path = self.root / name
            opener = gzip.open if path.suffix == ".gz" else open
            with opener(path, "wt", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, self.fields[name])
                writer.writeheader()
                writer.writerows(rows)
        samples, skipped = io.StringIO(), io.StringIO()
        counts = generate(self.root, positions, 42, samples, skipped)
        return counts, [json.loads(line) for line in samples.getvalue().splitlines()], [
            json.loads(line) for line in skipped.getvalue().splitlines()
        ]

    def test_pair_keeps_repeat_and_can_sample_watched_contrast(self):
        """无额外参数。验证历史保留与目标相同的视频，且已观看的其他视频可被抽作对照，无返回值。"""
        counts, samples, skipped = self.generate_rows()
        self.assertEqual(counts, (1, 0))
        self.assertEqual(skipped, [])
        self.assertEqual(samples, [dict(source_id="F1", data_row_1based=9,
                                       history_query_indices=[0] * 8 + [4626, 4627],
                                       history_mask=[0] * 8 + [1, 1],
                                       target_query_index=4626, contrast_query_index=4627)])

    def test_constructed_target_only_pool_records_skipped_pair(self):
        """无额外参数。验证候选池仅含目标时产生一条记录原位置和原因的跳过记录，无返回值。"""
        self.rows[POOLS][0].update(candidate_count="1", video_ids_json='["6789"]',
                                  action_indices_json="[4625]", query_indices_json="[4626]")
        self.rows[TARGETS][0]["candidate_count"] = "1"
        counts, samples, skipped = self.generate_rows()
        self.assertEqual(counts, (0, 1))
        self.assertEqual(samples, [])
        self.assertEqual(len(skipped), 1)
        self.assertEqual((skipped[0]["source_id"], skipped[0]["data_row_1based"],
                          skipped[0]["reason"]), ("F1", 9, "NO_OTHER_LEGAL_CANDIDATE"))

    def test_history_user_and_exact_time_are_enforced(self):
        """无额外参数。验证历史用户不匹配、时间等于或晚于目标时抛出异常，无返回值。"""
        for change in ({"user_id_normalized": "6"}, {"timestamp_exact": "1593890882.3200000003"},
                       {"timestamp_exact": "1593890882.3200000004"}):
            with self.subTest(change=change):
                self.rows = fixture()
                self.rows[EVENTS][1].update(change)
                with self.assertRaises(ValueError):
                    self.generate_rows()

    def test_missing_and_duplicate_joins_fail(self):
        """无额外参数。验证各表缺行、重复以及跨用户重复训练位置时抛出异常，无返回值。"""
        for name in (TRAINING, FEATURES, TARGETS, EVENTS, POOLS):
            for fault in ("missing", "duplicate"):
                with self.subTest(table=name, fault=fault):
                    self.rows = fixture()
                    rows = self.rows[name]
                    if fault == "missing":
                        rows.pop()
                    else:
                        rows.append(rows[-1].copy())
                    with self.assertRaises(ValueError):
                        self.generate_rows()
        with self.subTest(table=TRAINING, fault="duplicate key under another user"):
            self.rows = fixture()
            self.rows[TRAINING].append(dict(self.rows[TRAINING][0], user_id_normalized="6"))
            with self.assertRaises(ValueError):
                self.generate_rows()

    def test_wrong_source_and_illegal_or_inconsistent_target_fail(self):
        """无额外参数。验证错误来源、非法目标或目标的动作与查询索引不匹配时抛出异常，无返回值。"""
        for change in ({"source_id": "F2"}, {"target_legal": "0"},
                       {"target_action_index": "4626"}, {"target_query_index": "4625"}):
            with self.subTest(change=change):
                self.rows = fixture()
                self.rows[TARGETS][0].update(change)
                with self.assertRaises(ValueError):
                    self.generate_rows()

    def test_seed_reproduces_second_position_in_full_run_and_subset(self):
        """无额外参数。验证相同种子下第二个位置在全量和子集运行中得到相同样本，无返回值。"""
        for name in (TRAINING, FEATURES, TARGETS):
            self.rows[name].append(dict(self.rows[name][0], data_row_1based="29", user_id_normalized="6"))
        for name in (FEATURES, TARGETS):
            self.rows[name][1]["representative_position"] = "29"
        self.rows[FEATURES][1]["sequence_positions_json"] = json.dumps([None] * 8 + [31, 32])
        extra_events = [
            dict(event, data_row_1based=str(number), user_id_normalized="6")
            for number, event in zip((31, 32), self.rows[EVENTS])
        ]
        self.rows[EVENTS].extend(extra_events)
        for target in self.rows[TARGETS]:
            target["candidate_count"] = "4"
        self.rows[POOLS][0].update(candidate_count="4", video_ids_json='["42","6789","6790","7000"]',
                                  action_indices_json="[40,4625,4626,5500]",
                                  query_indices_json="[41,4626,4627,5501]")
        totals, full, skipped = self.generate_rows(positions=None)
        self.assertEqual((totals, skipped), ((2, 0), []))
        totals, subset, skipped = self.generate_rows(positions={("F1", 29)})
        self.assertEqual((totals, skipped), ((1, 0), []))
        self.assertEqual(subset, [full[1]])
        self.assertEqual(subset[0]["data_row_1based"], 29)
        self.assertIn(subset[0]["contrast_query_index"], {41, 4627, 5501})

    def test_real_unk_survives_lookup_and_padding_must_be_a_prefix(self):
        """无额外参数。验证未知视频保留真实事件标记，且填充槽位须集中在序列开头，无返回值。"""
        feature = self.rows[FEATURES][0]
        feature.update(sequence_query_indices_json=json.dumps([0] * 8 + [4626, 7262]),
                       sequence_video_ids_json=json.dumps([None] * 8 + ["6789", "99999"]),
                       sequence_oov_count="1")
        self.rows[EVENTS][1].update(query_index="7262", video_id="99999")
        totals, samples, skipped = self.generate_rows()
        self.assertEqual((totals, skipped), ((1, 0), []))
        self.assertEqual((samples[0]["history_query_indices"][-1], samples[0]["history_mask"][-1]), (7262, 1))
        with self.subTest(fault="padding marked real"):
            feature["sequence_history_mask_json"] = json.dumps([0] * 7 + [1, 1, 1])
            with self.assertRaises(ValueError):
                self.generate_rows()
        with self.subTest(fault="padding between two real events"):
            feature["sequence_history_mask_json"] = json.dumps([0] * 8 + [1, 1])
            for field in ("sequence_positions_json", "sequence_video_ids_json",
                          "sequence_query_indices_json", "sequence_history_mask_json"):
                values = json.loads(feature[field])
                values[7], values[8] = values[8], values[7]
                feature[field] = json.dumps(values)
            with self.assertRaises(ValueError):
                self.generate_rows()


if __name__ == "__main__":
    unittest.main()
