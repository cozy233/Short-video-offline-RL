"""SASRec 全量训练测试套件，核验样本加载校验、CUDA 图批次更新和整轮损失汇总。"""

import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import torch

from model import SASRec
from train import train_epoch
from training_data import load_training_samples
from training_step import train_batch


class FullTrainingTest(unittest.TestCase):
    """覆盖全量样本读取和按批训练路径，由 unittest 按方法名创建用例实例。"""

    def test_loader_checks_the_stored_mask_count_and_hash(self):
        """测试加载后的索引排列，以及行数、文件指纹和历史掩码不符时的报错。无额外参数，无返回值。"""
        row = {"history_query_indices": [0] * 9 + [3], "history_mask": [0] * 9 + [1],
               "target_query_index": 2, "contrast_query_index": 3}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "samples.jsonl"
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            args = dict(query_count=9, device="cpu", expected_sha256=digest)
            packed = load_training_samples(path, expected_count=1, **args)
            self.assertEqual(packed.tolist(), [[0] * 9 + [3, 2, 3]])
            with self.assertRaises(ValueError):
                load_training_samples(path, expected_count=2, **args)
            with self.assertRaises(ValueError):
                load_training_samples(path, expected_count=1, **{**args, "expected_sha256": "0" * 64})
            row["history_mask"][-1] = 0
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            args["expected_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            with self.assertRaisesRegex(ValueError, "history"):
                load_training_samples(path, expected_count=1, **args)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA training path")
    def test_capture_and_tail_update_once_and_weight_loss_by_sample_count(self):
        """对照逐批训练，核验 CUDA 图和尾批的更新次数、权重及按样本数加权的损失。无额外参数，无返回值。"""
        with torch.random.fork_rng():
            torch.manual_seed(20261209)
            model = SASRec(query_count=16, embedding_dim=8, num_heads=2, ffn_dim=16).cuda()
        direct = copy.deepcopy(model)
        adam = torch.optim.Adam(model.parameters(), fused=True, capturable=True)
        direct_adam = torch.optim.Adam(direct.parameters(), fused=True, capturable=True)
        samples = torch.tensor([[0] * 9 + [i % 9 + 1, i % 7 + 1, i % 7 + 8]
                                for i in range(21)], device="cuda")
        for epoch in (1, 2):
            report = train_epoch(epoch, samples, 4, model, adam, use_graph=True)
            losses = [len(batch) * train_batch(direct, direct_adam, batch, diagnostics=False).item()
                      for batch in samples.split(4)]
            self.assertEqual(report["sample_count"], 21)
            self.assertEqual(report["optimizer_updates"], 6)
            self.assertAlmostEqual(report["sample_weighted_mean_loss"], sum(losses) / 21, places=6)
            self.assertEqual(adam.state[model.video_embedding.weight]["step"].item(), epoch * 6)
            for param, reference in zip(model.parameters(), direct.parameters()):
                torch.testing.assert_close(param, reference)


if __name__ == "__main__":
    unittest.main()
