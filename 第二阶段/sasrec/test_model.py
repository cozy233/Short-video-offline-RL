"""SASRec 模型测试套件，使用构造的历史序列检查因果掩码、填充处理、点积打分和梯度。"""

import unittest

import torch

from model import SASRec


class SASRecForwardTests(unittest.TestCase):
    """按 unittest 的 methodName 选择测试方法，创建检验历史编码、视频打分或梯度的用例。"""

    def setUp(self):
        """固定随机种子并为每个用例初始化评估模式下的小模型。无显式参数，无返回值。"""
        torch.manual_seed(37)
        self.model = SASRec(embedding_dim=8, num_heads=2, num_layers=2, ffn_dim=16, dropout=0.0)
        self.model.eval()

    @torch.no_grad()
    def test_future_changes_do_not_affect_earlier_real_slots(self):
        """改变后续视频，检查先前真实位置的表示保持一致。无显式参数，无返回值。"""
        original = torch.tensor([[0, 0, 5, 7, 11, 13, 17, 19, 23, 29]])
        changed = original.clone()
        changed[0, 6:] = torch.tensor([31, 37, 41, 43])
        mask = original.ne(0)
        first = self.model.encode_sequence(original, mask)
        second = self.model.encode_sequence(changed, mask)
        torch.testing.assert_close(first[:, 2:6], second[:, 2:6])
        self.assertFalse(torch.allclose(first[:, 6:], second[:, 6:]))

    @torch.no_grad()
    def test_left_padding_embeddings_do_not_affect_real_slots(self):
        """改写左侧填充使用的嵌入，检查真实位置的表示保持一致。无显式参数，无返回值。"""
        history = torch.tensor([[0] * 7 + [5, 7, 11]])
        mask = history.ne(0)
        before = self.model.encode_sequence(history, mask)
        self.model.video_embedding.weight[0].uniform_(-100, 100)
        self.model.position_embedding.weight[:7].uniform_(-100, 100)
        after = self.model.encode_sequence(history, mask)
        torch.testing.assert_close(before[:, 7:], after[:, 7:])

    @torch.no_grad()
    def test_padding_keys_receive_no_attention_weight(self):
        """比较同一视频出现一次与十次时的末位表示，检查填充位置的屏蔽效果。无显式参数，无返回值。"""
        # 去掉位置差异后，注意力平均 1 份或 10 份相同的真实值，应得到相同结果。
        # 若零向量 PAD 错误参与 softmax 分母，两种输入的最后状态会不同。
        self.model.position_embedding.weight.zero_()
        history = torch.tensor([[0] * 9 + [7], [7] * 10])
        states = self.model.encode_sequence(history, history.ne(0))
        torch.testing.assert_close(states[0, -1], states[1, -1], rtol=1e-4, atol=1e-5)

    @torch.no_grad()
    def test_last_real_state_and_shared_video_dot_products(self):
        """核验末位真实状态，并用共享视频嵌入手算目标和对照分数。无显式参数，无返回值。"""
        history = torch.tensor([[0] * 8 + [7, 7262], list(range(1, 11))])
        mask = history.ne(0).long()
        sequence = self.model.encode_sequence(history, mask)
        state = self.model.encode_history(history, mask)
        torch.testing.assert_close(state, sequence[:, 9])
        target = torch.tensor([4626, 1])
        contrast = torch.tensor([1306, 7261])
        positive_score, contrast_score = self.model(history, mask, target, contrast)
        for score, ids in ((positive_score, target), (contrast_score, contrast)):
            self.assertEqual(score.shape, (2,))
            expected = (state * self.model.video_embedding.weight[ids]).sum(dim=-1)
            torch.testing.assert_close(score, expected)

    @torch.no_grad()
    def test_all_pad_alone_and_mixed_with_real_history(self):
        """对照单行与混合批次的打分，并核实全填充行使用空历史向量。无显式参数，无返回值。"""
        history = torch.tensor([[0] * 10, [0] * 9 + [23]])
        mask = history.ne(0)
        targets = torch.tensor([5, 7])
        contrasts = torch.tensor([11, 13])
        together = self.model(history, mask, targets, contrasts)
        for row in range(2):
            selection = slice(row, row + 1)
            alone = self.model(history[selection], mask[selection], targets[selection], contrasts[selection])
            for mixed, single in zip(together, alone):
                self.assertTrue(torch.isfinite(single).all().item())
                torch.testing.assert_close(single, mixed[selection])
        torch.testing.assert_close(self.model.encode_history(history, mask)[0], self.model.empty_history)

    def test_empty_and_unk_mixed_batch_has_finite_gradients(self):
        """检查空历史与 UNK 混合批次的梯度有限，并区分空历史、UNK 与 PAD 的梯度。无显式参数，无返回值。"""
        self.model.train()
        history = torch.tensor([[0] * 10, [0] * 9 + [7262]])
        positive, contrast = self.model(history, history.ne(0), torch.tensor([3, 5]), torch.tensor([7, 11]))
        # 只检查计算图，不做优化器更新。
        (positive.sum() + contrast.sum()).backward()
        for name, param in self.model.named_parameters():
            if param.grad is not None:
                self.assertTrue(torch.isfinite(param.grad).all().item(), name)
        self.assertGreater(self.model.empty_history.grad.abs().sum().item(), 0)
        self.assertGreater(self.model.video_embedding.weight.grad[7262].abs().sum().item(), 0)
        self.assertEqual(self.model.video_embedding.weight.grad[0].abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
