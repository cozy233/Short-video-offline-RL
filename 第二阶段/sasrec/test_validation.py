"""SASRec 验证测试套件，用可控分数检查候选排序、用户等权汇总及异常处理。"""

import math
import unittest

import torch
from torch import nn

from validation import evaluate, ValidationData, ValidationDay


class DotModel(nn.Module):
    """无参构造打分模型，使用全一历史向量，使一维视频嵌入直接决定每个候选的分数。"""

    def __init__(self):
        """初始化用于打分的一维视频嵌入表。无显式参数，无返回值。"""
        super().__init__()
        self.video_embedding = nn.Embedding(14, 1)

    def encode_history(self, history, mask):
        """按 history 的行数和设备返回一列全一向量；mask 为兼容评估接口接收的历史掩码。"""
        return torch.ones((len(history), 1), device=history.device)


class ValidationTest(unittest.TestCase):
    """按 unittest 的 methodName 创建指定用例，检查验证指标、异常分数或模型模式恢复。"""

    def test_ties_cutoff_short_pools_and_equal_user_weight(self):
        """核验同分排序、第十名截断、短候选池及可打分用户等权平均。无显式参数，无返回值。"""
        model = DotModel()
        with torch.no_grad():
            model.video_embedding.weight.zero_()
        # Full pool deliberately out of action-index order. User 0 gets ranks 1,10,11.
        full = ValidationDay(torch.tensor([12,4,2,1,9,3,5,6,7,8,10,11]),
                             torch.ones(3, 10, dtype=torch.long),
                             torch.tensor([3,10,11]), torch.tensor([0,0,0]))
        # User 1 gets rank 2 in a two-video pool. A third fixed user has no targets.
        short = ValidationDay(torch.tensor([8,4]), torch.ones(1, 10, dtype=torch.long),
                              torch.tensor([0]), torch.tensor([1]))
        coverage = dict(original_positions=5, scoreable_positions=4, fixed_users=3, scoreable_users=2)
        result = evaluate(model, ValidationData([full, short], coverage), batch_size=2)
        self.assertAlmostEqual(result["recall_at_10"], (2/3 + 1) / 2)
        self.assertAlmostEqual(result["ndcg_at_10"], ((1 + 1/math.log2(11))/3 + 1/math.log2(3))/2)
        self.assertEqual(result["short_pool_positions"], 1)
        self.assertTrue(model.training)

    def test_score_order_precedes_action_order_and_checks_finite_scores(self):
        """验证分数优先排序，并检查非有限分数触发异常后恢复模型模式。无显式参数，无返回值。"""
        model = DotModel().eval()
        with torch.no_grad():
            model.video_embedding.weight.copy_(torch.arange(14, dtype=torch.float32)[:, None])
        day = ValidationDay(torch.tensor([2,1]), torch.ones(1, 10, dtype=torch.long),
                            torch.tensor([0]), torch.tensor([0]))
        data = ValidationData([day], dict(original_positions=1, scoreable_positions=1,
                                         fixed_users=1, scoreable_users=1))
        self.assertEqual(evaluate(model, data)["ndcg_at_10"], 1)
        with torch.no_grad():
            model.video_embedding.weight[1, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            evaluate(model, data)
        self.assertFalse(model.training)


if __name__ == "__main__":
    unittest.main()
