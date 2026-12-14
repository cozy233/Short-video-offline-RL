"""SASRec 单批训练测试套件，核对损失、Adam 更新及跳过位置和异常分数的处理。"""

import copy
import unittest

import torch
from torch.nn.functional import softplus

from model import SASRec
from sample_rules import NO_ALTERNATIVE
from training_step import train_batch


def sample(position, past, target, contrast):
    """返回一条测试样本字典，包含左侧补零的历史索引及其掩码。

    position 是从 1 开始的测试数据行号，past 是按时间排序的历史查询索引列表，
    target 和 contrast 分别是目标和对照视频的查询索引。
    """
    pad = 10 - len(past)
    return dict(source_id="fixture", data_row_1based=position,
                history_query_indices=[0] * pad + past, history_mask=[0] * pad + [1] * len(past),
                target_query_index=target, contrast_query_index=contrast)


class TrainingStepTests(unittest.TestCase):
    """覆盖单批训练的损失、梯度、优化器状态与异常处理，由 unittest 按方法名创建用例实例。"""

    def setUp(self):
        """为当前用例准备固定种子的模型、Adam 优化器、有效样本和跳过记录。无额外参数，无返回值。"""
        torch.manual_seed(39)
        self.model = SASRec(query_count=16, embedding_dim=8, num_heads=2, ffn_dim=16, dropout=0.0)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3)
        self.rows = [sample(31, [4, 9], 7, 8), sample(32, [2, 7, 1], 8, 11)]
        self.skip = dict(source_id="fixture", data_row_1based=33, reason=NO_ALTERNATIVE)

    def test_bce_labels_gradient_and_observed_adam_change(self):
        """用独立计算的 BCE 损失和梯度核对一批训练的诊断记录及参数更新。无额外参数，无返回值。"""
        # softplus(-目标分数) 与 softplus(对照分数) 分别对应标签 1 和 0。
        fields = ("history_query_indices", "history_mask", "target_query_index", "contrast_query_index")
        target, contrast = self.model(*(torch.tensor([r[f] for r in self.rows]) for f in fields))
        expected_loss = (softplus(-target).sum() + softplus(contrast).sum()) / (2 * len(self.rows))
        weights = self.model.video_embedding.weight
        expected_gradient, = torch.autograd.grad(expected_loss, weights)
        before = weights.detach().clone()
        # 注入上一批残留梯度；本批 backward 前必须清空。
        weights.grad = torch.full_like(weights, 5.0)

        report = train_batch(self.model, self.optimizer, self.rows)
        self.assertTrue(report["updated"] and report["logits_finite"])
        self.assertEqual((report["valid_count"], report["skipped_count"]), (2, 0))
        self.assertEqual(list(report["history_shape"]), [2, 10])
        self.assertEqual(list(report["history_mask_shape"]), [2, 10])
        self.assertEqual(list(report["target_logits_shape"]), [2])
        self.assertEqual(list(report["contrast_logits_shape"]), [2])
        self.assertAlmostEqual(report["loss"], expected_loss.item(), places=6)
        self.assertEqual(report["parameter_name"], "video_embedding.weight")
        torch.testing.assert_close(weights.grad, expected_gradient)
        self.assertAlmostEqual(report["grad_max_abs"], expected_gradient.abs().max().item(), places=6)
        observed_delta = (weights.detach() - before).abs().max().item()
        self.assertGreater(report["grad_max_abs"], 0)
        self.assertGreater(observed_delta, 0)
        self.assertEqual(report["parameter_delta_max_abs"], observed_delta)
        coordinate = report["parameter_example"]
        index = coordinate["query_index"], coordinate["embedding_dimension_0based"]
        self.assertEqual(coordinate["gradient"], weights.grad[index].item())
        self.assertEqual(coordinate["before"], before[index].item())
        self.assertEqual(coordinate["after"], weights.detach()[index].item())
        self.assertNotEqual(coordinate["before"], coordinate["after"])

    def test_mixed_batch_updates_identically_to_valid_rows_only(self):
        """核对加入跳过记录后，有效样本产生的损失和模型更新保持一致。无额外参数，无返回值。"""
        reference = copy.deepcopy(self.model)
        reference_adam = torch.optim.Adam(reference.parameters(), lr=1e-3)
        mixed = train_batch(self.model, self.optimizer, [self.rows[0], self.skip, self.rows[1]])
        clean = train_batch(reference, reference_adam, self.rows)
        self.assertEqual((mixed["input_count"], mixed["valid_count"], mixed["skipped_count"]), (3, 2, 1))
        self.assertEqual(mixed["loss"], clean["loss"])
        for key, value in self.model.state_dict().items():
            self.assertTrue(torch.equal(value, reference.state_dict()[key]), key)

    def test_all_skipped_preserves_parameters_adam_moments_and_step(self):
        """检查整批跳过时模型参数、Adam 的一阶及二阶矩和步数均保持原值。无额外参数，无返回值。"""
        train_batch(self.model, self.optimizer, self.rows)
        before = copy.deepcopy(self.optimizer.state_dict())
        weights = copy.deepcopy(self.model.state_dict())
        self.assertTrue(before["state"])

        report = train_batch(self.model, self.optimizer, [self.skip])
        self.assertFalse(report["updated"])
        self.assertEqual((report["valid_count"], report["skipped_count"]), (0, 1))
        self.assertIsNone(report["loss"])
        for key, value in self.model.state_dict().items():
            self.assertTrue(torch.equal(value, weights[key]), key)
        after = self.optimizer.state_dict()
        self.assertEqual(before["param_groups"], after["param_groups"])
        self.assertEqual(before["state"].keys(), after["state"].keys())
        for parameter, state in before["state"].items():
            for name in ("step", "exp_avg", "exp_avg_sq"):
                self.assertTrue(torch.equal(state[name], after["state"][parameter][name]), name)

    def test_nonfinite_score_stops_before_adam(self):
        """检查非有限目标分数会在 Adam 更新前引发异常，模型参数保持原值。无额外参数，无返回值。"""
        def bad_target(module, inputs, outputs):
            """向前向结果注入异常，返回含 NaN 的目标分数和原对照分数。

            module 是触发钩子的模型，inputs 是该次前向调用的输入，两者由钩子协议传入。
            outputs 是模型原始的目标分数与对照分数元组。
            """
            return outputs[0] * float("nan"), outputs[1]

        hook = self.model.register_forward_hook(bad_target)
        self.addCleanup(hook.remove)
        before = copy.deepcopy(self.model.state_dict())
        with self.assertRaises((ValueError, FloatingPointError)):
            train_batch(self.model, self.optimizer, self.rows)
        self.assertFalse(self.optimizer.state)
        for key, value in self.model.state_dict().items():
            self.assertTrue(torch.equal(value, before[key]), key)


if __name__ == "__main__":
    unittest.main()
