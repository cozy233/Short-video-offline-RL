"""SASRec 检查点测试套件，核验中断续训的可复现性和写入失败时的文件保全。"""

import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from checkpoints import load_checkpoint, save_checkpoint, verify_checkpoint
from model import SASRec


class CheckpointTest(unittest.TestCase):
    """用临时检查点和固定批次测试 SASRec 保存、重载和继续更新的行为。"""

    def test_resume_reproduces_next_update_and_survives_failed_replacement(self):
        """无外部参数，验证写入失败后旧检查点仍能重现下一次更新，无返回值。"""
        config = {"model_config": {"query_count": 8, "max_len": 3, "embedding_dim": 4,
                                   "num_heads": 2, "ffn_dim": 8, "dropout": 0.2}}
        torch.manual_seed(23)
        model = SASRec(**config["model_config"])
        optimizer = torch.optim.Adam(model.parameters(), lr=0.002)

        def update(net, adam):
            """对模型 net 用优化器 adam 更新一次，返回本批次更新前的标量损失。"""
            history = torch.tensor([[0, 1, 2], [0, 0, 3]])
            target, contrast = net(history, history.ne(0), torch.tensor([4, 1]), torch.tensor([3, 4]))
            loss = torch.nn.functional.softplus(-target).mean() + torch.nn.functional.softplus(contrast).mean()
            adam.zero_grad()
            loss.backward()
            adam.step()
            return loss.item()

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "latest.pt"
            update(model, optimizer)
            save_checkpoint(path, model, optimizer, epoch=1, config=config, progress={"best_epoch": 1})
            rng = torch.get_rng_state()
            evidence = verify_checkpoint(path, model, optimizer, config=config)
            self.assertTrue(evidence["probe_logits_equal"])
            self.assertGreater(evidence["adam_parameters_with_state"], 0)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            next_random = random.random()
            next_loss = update(model, optimizer)

            with patch("checkpoints.torch.save", side_effect=OSError("disk error")):
                with self.assertRaises(OSError):
                    save_checkpoint(path, model, optimizer, epoch=2, config=config, progress={})
            self.assertEqual(list(Path(directory).iterdir()), [path])

            other = SASRec(**config["model_config"])
            other_adam = torch.optim.Adam(other.parameters())
            with self.assertRaises(ValueError):
                load_checkpoint(path, other, other_adam, config={})
            state = load_checkpoint(path, other, other_adam, config=config)
            self.assertEqual(state, {"epoch": 1, "config": config, "progress": {"best_epoch": 1}})
            self.assertEqual(random.random(), next_random)
            self.assertEqual(update(other, other_adam), next_loss)
            for left, right in zip(model.parameters(), other.parameters()):
                self.assertTrue(torch.equal(left, right))


if __name__ == "__main__":
    unittest.main()
