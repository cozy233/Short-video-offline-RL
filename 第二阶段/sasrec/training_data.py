"""SASRec 基线训练数据模块，按文件顺序将训练样本打包为可跨轮复用的张量。"""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from sample_rules import HISTORY_LENGTH


def load_training_samples(path, *, expected_count, query_count, device, expected_sha256):
    """读取 path 指定的训练 JSONL，校验每条样本并打包到设备 device。

    expected_count 和 expected_sha256 分别是生成收据登记的样本数和文件 SHA-256，
    query_count 是含填充和未知项的视频查询词表大小。返回整型张量，每行依次为
    定长历史索引、目标索引和对照索引，行序与文件一致。
    """
    if expected_count <= 0 or query_count < 3:
        raise ValueError("Invalid sample count or video query vocabulary size")
    rows = np.empty((expected_count, HISTORY_LENGTH + 2), dtype=np.int64)
    digest = hashlib.sha256()
    count = 0
    with Path(path).open("rb") as stream:
        for line in stream:
            if count >= expected_count:
                raise ValueError("Training JSONL exceeds its registered sample count")
            digest.update(line)
            row = json.loads(line)
            history = row["history_query_indices"]
            mask = row["history_mask"]
            target = row["target_query_index"]
            contrast = row["contrast_query_index"]
            if (len(history) != HISTORY_LENGTH or len(mask) != HISTORY_LENGTH
                    or any(type(q) is not int or not 0 <= q < query_count
                           for q in history)
                    or any(type(m) is not int or m != int(q != 0)
                           for q, m in zip(history, mask))
                    or type(target) is not int or type(contrast) is not int
                    or not 0 < target < query_count - 1
                    or not 0 < contrast < query_count - 1 or target == contrast):
                raise ValueError(f"Invalid history or sampled video pair at JSONL row {count + 1}")
            rows[count] = [*history, target, contrast]
            count += 1
    if count != expected_count or digest.hexdigest() != expected_sha256:
        raise ValueError("Training JSONL count or SHA-256 differs from its generation receipt")
    return torch.from_numpy(rows).to(device=device)
