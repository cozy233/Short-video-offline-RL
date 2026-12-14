"""SASRec 基线调试模块。生成小批次样本，并从冻结原表独立回查每批一条记录。"""

import csv
import gzip
import io
import json
import random
from contextlib import contextmanager
from decimal import Decimal
from itertools import islice
from pathlib import Path

from generate_samples import generate
from sample_rules import NO_ALTERNATIVE


@contextmanager
def _table(path):
    """打开 path 指定的普通或 gzip 压缩 CSV，在上下文中提供按字段名读行的迭代器。"""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        yield csv.DictReader(stream, strict=True)


def _key(row):
    """从记录 row 提取原位置，返回来源标识和从 1 起算的整数行号。"""
    return row["source_id"], int(row["data_row_1based"])


def _lookup(path, keys):
    """从 path 指定的有序冻结表查找原位置集合 keys，返回各位置唯一对应的原始行。"""
    if not keys:
        return {}
    last = max(keys)
    result = {}
    with _table(path) as table:
        for row in table:
            key = _key(row)
            if key > last:
                break
            if key in keys:
                if key in result:
                    raise ValueError(f"{path.name}: duplicate source position {key}")
                result[key] = row
    if result.keys() != keys:
        raise ValueError(f"{path.name}: missing positions {keys - result.keys()}")
    return result


def _spot_checks(root, selected, training, seed):
    """从冻结表回查每批所选样本的训练身份、历史事件及对照抽样结果。

    root 是冻结预处理目录，selected 按批次顺序提供待核对的样本或跳过记录。
    training 将原位置映射到训练清单行，seed 是生成样本时使用的抽样种子。
    返回按批次排列的核对记录，含原位置、历史序列、候选数及对照或跳过原因。
    """
    keys = {_key(row) for row in selected}
    features = _lookup(root / "features/target_features.csv.gz", keys)
    candidates = _lookup(root / "candidates/target_candidates.csv", keys)
    positions = {k: json.loads(f["sequence_positions_json"]) for k, f in features.items()}
    event_keys = {(k[0], n) for k, sequence in positions.items() for n in sequence if n is not None}
    events = _lookup(root / "features/history_events.csv.gz", event_keys)
    dates = {row["recommendation_date"] for row in candidates.values()}
    pools = {}
    with _table(root / "candidates/candidate_sets.csv") as table:
        for pool in table:
            day = pool["recommendation_date"]
            if day in dates:
                if day in pools:
                    raise ValueError(f"Duplicate daily pool for {day}")
                pools[day] = pool

    checks = []
    for batch, row in enumerate(selected, start=1):
        key = _key(row)
        src, number = key
        f, t, train = features[key], candidates[key], training[key]
        user = train["user_id_normalized"]
        if not (user == f["user_id_normalized"] == t["user_id_normalized"]
                and train["session_id"] == f["session_id"]
                and f["target_partition"] == t["target_partition"] == "train"
                and f["representative_position"] == t["representative_position"] == str(number)
                and f["video_id_normalized"] == t["video_id_normalized"]
                and t["target_legal"] == "1"):
            raise ValueError(f"{key}: frozen training identity mismatch")

        # 用历史事件重建查询与标记，再同特征表和实际送入批次的行对照。
        history = [events[src, n] if n is not None else None for n in positions[key]]
        seen = [event for event in history if event is not None]
        times = [Decimal(event["timestamp_exact"]) for event in seen] + [Decimal(t["timestamp_exact"])]
        queries = [int(event["query_index"]) if event else 0 for event in history]
        mask = [int(event is not None) for event in history]
        if (any(e["user_id_normalized"] != user for e in seen)
                or any(a >= b for a, b in zip(times, times[1:]))
                or queries != json.loads(f["sequence_query_indices_json"])
                or mask != json.loads(f["sequence_history_mask_json"])):
            raise ValueError(f"{key}: history events and stored sequence disagree")

        day = t["recommendation_date"]
        pool = pools[day]
        actions = json.loads(pool["action_indices_json"])
        videos = json.loads(pool["video_ids_json"])
        pool_queries = json.loads(pool["query_indices_json"])
        action = int(t["target_action_index"])
        slot = actions.index(action)
        target = int(t["target_query_index"])
        if not (len(actions) == int(t["candidate_count"]) == int(pool["candidate_count"])
                and actions.count(action) == 1 and target == pool_queries[slot] == action + 1
                and videos[slot] == t["video_id_normalized"]):
            raise ValueError(f"{key}: target is inconsistent with the daily pool")
        # 显式过滤再抽取，与第二步按槽位跳过目标的实现分别计算。
        remaining = [i for i, candidate in enumerate(actions) if candidate != action]
        comparison = random.Random(f"{seed}:{src}/{number}").choice(remaining) if remaining else None
        contrast = pool_queries[comparison] if comparison is not None else None
        if comparison is None:
            if row.get("reason") != NO_ALTERNATIVE:
                raise ValueError(f"{key}: missing no-contrast skip record")
        elif (row.get("history_query_indices"), row.get("history_mask"),
              row.get("target_query_index"), row.get("contrast_query_index")) != (queries, mask, target, contrast):
            raise ValueError(f"{key}: generated training sample differs from its frozen inputs")
        checks.append({
            "batch": batch, "source_id": src, "data_row_1based": number,
            "user_id_normalized": user, "session_id": train["session_id"],
            "history_positions": positions[key], "history_query_indices": queries, "history_mask": mask,
            "recommendation_date": day, "candidate_count": len(actions),
            "target_action_index": action, "target_query_index": target,
            "contrast_query_index": contrast, "skip_reason": row.get("reason"),
        })
    return checks


def prepare_debug_inputs(root: Path, batch_size: int, num_batches: int, seed: int):
    """从冻结目录 root 的训练清单开头取 num_batches 批，每批 batch_size 个位置。

    seed 控制对照抽样与回查时的复算。返回两个列表，依次是按清单顺序排列的
    全部样本或跳过记录，以及每批一条独立核对记录。
    """
    if min(batch_size, num_batches) < 1:
        raise ValueError("batch_size and num_batches must be positive")
    count = batch_size * num_batches
    with _table(root / "day5/training_positions.csv.gz") as table:
        training = {_key(row): row for row in islice(table, count)}
    if len(training) != count:
        raise ValueError(f"Expected {count} distinct positions at the head of the training registry")
    samples, skipped = io.StringIO(), io.StringIO()
    generate(root, set(training), seed, samples, skipped)
    by_key = {}
    for stream in (samples, skipped):
        stream.seek(0)
        for line in stream:
            row = json.loads(line)
            key = _key(row)
            if key in by_key:
                raise ValueError(f"{key}: multiple generated sample/skip records")
            by_key[key] = row
    if by_key.keys() != training.keys():
        raise ValueError("Generated positions differ from the selected training prefix")
    rows = [by_key[key] for key in training]
    selected = []
    for start in range(0, count, batch_size):
        batch = rows[start:start + batch_size]
        selected.append(next((row for row in batch if "reason" not in row), batch[0]))
    return rows, _spot_checks(root, selected, training, seed)
