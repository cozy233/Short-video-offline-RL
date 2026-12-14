"""用五张微型合成表验收测试集加载和双路径排名。

夹具包含三个日期、三个数据分区、仅有不可评分位置的用户，以及没有原始
目标的固定用户。所有表均写入单测各自的临时目录。排名测试使用已知同分的
小模型，让动作索引、Top 10 边界和用户等权平均都有可手算的预期值。
"""

import csv
from datetime import datetime, timedelta, timezone
import gzip
import json
import math
from pathlib import Path
import tempfile
import unittest

import torch

from evaluate_test import evaluate_weights, load_test
from model import SASRec


USERS = "day5/users.csv"
POSITIONS = "day5/positions.csv.gz"
FEATURES = "features/target_features.csv.gz"
TARGETS = "candidates/target_candidates.csv"
POOLS = "candidates/candidate_sets.csv"
FIRST, SECOND, THIRD = "2020-08-29", "2020-08-30", "2020-08-31"
EXPECTED = dict(original_positions=6, scoreable_positions=4, fixed_users=4,
                scoreable_users=2, no_target_users=1, users_with_original_targets=3)


def fixture():
    """无参数，返回五张合成表的行字典，包含两天可评分目标和一天仅不可评分目标。"""
    candidates = {FIRST: list(range(11, 0, -1)), SECOND: [8, 1], THIRD: [3]}
    pools = [
        dict(recommendation_date=day, candidate_count=len(queries),
             video_ids_json=json.dumps([str(q) for q in queries]),
             query_indices_json=json.dumps(queries), action_indices_json=json.dumps([q - 1 for q in queries]))
        for day, queries in candidates.items()
    ]
    # 非测试位置与不可评分位置故意不提供关联行，可检测意外读入模型的数据。
    cases = [
        ("T", "train", FIRST, 1, 1, "zero", []),
        ("V", "validation", FIRST, 1, 1, "other", []),
        ("A", "test", FIRST, 1, 1, "zero", []),
        ("A", "test", FIRST, 10, 1, "sparse", [10]),
        ("A", "test", FIRST, 11, 1, "other", [11] * 9 + [1]),
        ("B", "test", SECOND, 8, 1, "other", [1] * 10),
        ("B", "test", SECOND, 12, 0, "unknown", []),
        ("C", "test", THIRD, 12, 0, "sparse", []),
    ]
    positions, features, targets = [], [], []
    beijing = timezone(timedelta(hours=8))
    for row, (user, part, day, query, scoreable, group, history) in enumerate(cases, start=101):
        midnight = datetime.fromisoformat(day).replace(tzinfo=beijing)
        common = dict(source_id="F1", data_row_1based=row, representative_position=row,
                      user_id_normalized=user, video_id_normalized=str(query),
                      timestamp_exact=str(int(midnight.timestamp()) + row))
        positions.append(dict(common, partition=part, history_group=group,
                              candidate_legal=scoreable, scoreable=scoreable))
        if part != "test" or not scoreable:
            continue
        joined = dict(common, date=day, target_partition=part, fixed_user_group=part)
        padding = 10 - len(history)
        features.append(dict(
            joined, retained=1, sequence_order_available=1, sequence_real_count=len(history),
            sequence_oov_count=0, sequence_positions_json=json.dumps([None] * padding + list(range(1, len(history) + 1))),
            sequence_history_mask_json=json.dumps([0] * padding + [1] * len(history)),
            sequence_video_ids_json=json.dumps([None] * padding + [str(q) for q in history]),
            sequence_query_indices_json=json.dumps([0] * padding + history),
        ))
        targets.append(dict(joined, trace_retained=1, target_in_library=1, target_legal=1,
                            recommendation_date=day, candidate_count=len(candidates[day]),
                            target_action_index=query - 1, target_query_index=query))
    users = []
    for user, part in (("A", "test"), ("B", "test"), ("C", "test"), ("D", "test"),
                       ("T", "train"), ("V", "validation")):
        rows = [p for p in positions if p["user_id_normalized"] == user]
        scored = sum(p["scoreable"] for p in rows)
        fixed = dict(user_id_normalized=user, partition=part, all=len(rows), scoreable=scored, candidate_legal=scored)
        for group in ("zero", "sparse", "other", "unknown"):
            group_rows = [p for p in rows if p["history_group"] == group]
            fixed[group + "_all"] = len(group_rows)
            fixed[group + "_scoreable"] = sum(p["scoreable"] for p in group_rows)
        users.append(fixed)
    return {USERS: users, POSITIONS: positions, FEATURES: features, TARGETS: targets, POOLS: pools}


class TestFrozenTestEvaluation(unittest.TestCase):
    """以独立临时夹具核对正式加载与评估入口，断言覆盖、指标和错误分支。"""

    def setUp(self):
        """无外部参数，建立并登记本例的临时目录和五个文件路径，无返回值。"""
        self.tables = fixture()
        self.root = Path(tempfile.mkdtemp(prefix="sasrec_eval_test_"))
        self.addCleanup(self.root.rmdir)
        for name in ("day5", "features", "candidates"):
            directory = self.root / name
            directory.mkdir()
            self.addCleanup(directory.rmdir)
        for name in self.tables:
            self.addCleanup((self.root / name).unlink, missing_ok=True)

    def load_tables(self, expected=EXPECTED):
        """将本例五张表写入登记的路径，按输入的预期覆盖分母加载并返回三个评估对象。"""
        for name, rows in self.tables.items():
            path = self.root / name
            opener = gzip.open if path.suffix == ".gz" else open
            with opener(path, "wt", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        return load_test(self.root, expected_coverage=expected)

    def test_partitions_coverage_groups_and_days(self):
        """无参数，核对入模位置、全部分母、原始与可评分历史组及每日统计，无返回值。"""
        data, coverage, groups = self.load_tables()
        self.assertEqual({key: coverage[key] for key in EXPECTED}, EXPECTED)
        self.assertEqual(coverage["position_coverage"], 4 / 6)
        self.assertEqual(coverage["user_coverage"], 2 / 4)
        self.assertEqual((coverage["test_days"], coverage["first_date"], coverage["last_date"]),
                         (3, FIRST, THIRD))
        self.assertEqual(
            {day: (s["candidate_count"], s["original_positions"], s["scoreable_positions"])
             for day, s in coverage["daily"].items()},
            {FIRST: (11, 3, 3), SECOND: (2, 2, 1), THIRD: (1, 1, 0)},
        )
        self.assertEqual({g: (s["original_positions"], s["scoreable_positions"]) for g, s in groups.items()},
                         {"zero": (1, 1), "sparse": (2, 1), "other": (2, 2), "unknown": (1, 0)})
        self.assertEqual([day.candidate_queries[day.target_slots].tolist() for day in data.days],
                         [[1, 10, 11], [8]])
        self.assertEqual([day.users.tolist() for day in data.days], [[0, 0, 0], [1]])

    def test_dual_paths_ties_top10_cutoff_and_short_pool(self):
        """无参数，将候选分数全部设为零，核对两条路径的精确差值、手算命中与最近历史贡献。"""
        data, _, _ = self.load_tables()
        model = SASRec(query_count=14, embedding_dim=2, num_heads=1, ffn_dim=2)
        with torch.no_grad():
            model.video_embedding.weight.zero_()
        result = evaluate_weights(model, data)
        self.assertEqual((result["abs_recall_diff"], result["abs_ndcg_diff"]), (0.0, 0.0))
        self.assertAlmostEqual(result["recall_at_10"], (2 / 3 + 1) / 2)
        self.assertAlmostEqual(result["ndcg_at_10"], ((1 + 1 / math.log2(11)) / 3 + 1 / math.log2(3)) / 2)
        self.assertEqual(result["short_pool_positions"], 1)
        self.assertEqual((result["positions_hit_at_10"], result["positions_hit_at_1"],
                          result["users_with_hit_at_10"]), (3, 1, 2))
        groups = result["history_groups"]
        for name, positions, hits, recall in (
            ("target_equals_last_history", 1, 1, 1 / 6),
            ("target_in_earlier_history_2_to_10", 1, 0, 0),
            ("target_not_in_recent_10_history", 2, 2, (1 / 3 + 1) / 2),
        ):
            with self.subTest(group=name):
                self.assertEqual((groups[name]["positions"], groups[name]["positions_hit_at_10"]),
                                 (positions, hits))
                self.assertAlmostEqual(groups[name]["recall_at_10_contribution"], recall)
        self.assertEqual(result["last_history_in_legal_candidates"],
                         dict(positions=3, mean_rank=4.0, median_rank=1.0, positions_hit_at_1=2))

    def test_group_with_no_original_positions(self):
        """无参数，构造空历史组和仅有不可评分位置的组，分别核对空值与零覆盖率。"""
        self.tables[POSITIONS][2]["history_group"] = "other"
        self.tables[USERS][0].update(zero_all=0, zero_scoreable=0, other_all=2, other_scoreable=2)
        _, _, groups = self.load_tables()
        self.assertIsNone(groups["zero"]["position_coverage"])
        self.assertIn("0/0", groups["zero"]["status"])
        self.assertEqual(groups["unknown"]["position_coverage"], 0)

    def test_coverage_mismatch(self):
        """无参数，分别改变六个冻结分母，每项偏差都应触发 ValueError，无返回值。"""
        for name in EXPECTED:
            with self.subTest(field=name), self.assertRaises(ValueError):
                self.load_tables({**EXPECTED, name: EXPECTED[name] + 1})

    def test_target_missing_from_legal_pool(self):
        """无参数，令同一目标的动作和查询索引同时指向当日池外，断言报错，无返回值。"""
        self.tables[TARGETS][0].update(target_action_index=11, target_query_index=12)
        with self.assertRaises(ValueError):
            self.load_tables()

    def test_joined_non_test_partition(self):
        """无参数，分别向特征与候选关联行混入其他分区，断言报错，无返回值。"""
        for table in (FEATURES, TARGETS):
            for partition in ("train", "validation"):
                with self.subTest(table=table, partition=partition):
                    self.tables = fixture()
                    self.tables[table][0]["target_partition"] = partition
                    with self.assertRaises(ValueError):
                        self.load_tables()

    def test_join_identity_and_legality(self):
        """无参数，逐项篡改代表行、身份、时间与候选合法性，断言各项不一致被发现。"""
        changes = [
            (POSITIONS, 2, "candidate_legal", 0), (FEATURES, 0, "retained", 0),
            (TARGETS, 0, "trace_retained", 0), (TARGETS, 0, "target_legal", 0),
            (TARGETS, 0, "target_in_library", 0), (TARGETS, 0, "candidate_count", 10),
        ]
        for table in (FEATURES, TARGETS):
            changes.extend((table, 0, field, value) for field, value in (
                ("representative_position", 102), ("user_id_normalized", "B"),
                ("timestamp_exact", "0"), ("video_id_normalized", "7"),
            ))
        for table, index, field, value in changes:
            with self.subTest(table=table, field=field):
                self.tables = fixture()
                self.tables[table][index][field] = value
                with self.assertRaises(ValueError):
                    self.load_tables()

    def test_invalid_position_identity_flags_and_order(self):
        """无参数，分别注入未知用户、标记异常、重复和逆序位置，断言报错，无返回值。"""
        for field, value in (("user_id_normalized", "T"), ("scoreable", 2), ("history_group", ""),
                             ("data_row_1based", 103), ("data_row_1based", 99)):
            with self.subTest(field=field, value=value):
                self.tables = fixture()
                self.tables[POSITIONS][3][field] = value
                with self.assertRaises(ValueError):
                    self.load_tables()


if __name__ == "__main__":
    unittest.main()
