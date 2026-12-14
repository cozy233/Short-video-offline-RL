"""SASRec 基线输入模块。关联第 5 天冻结训练代表位置、特征和候选记录，并核对引用的观看事件。"""

import csv
import gzip
from contextlib import ExitStack
from decimal import Decimal, InvalidOperation
from itertools import groupby
from pathlib import Path

from sample_rules import parse_history


def _rows(stack, path):
    """用上下文栈 stack 管理 path 所指普通或 gzip 压缩 CSV，返回按字段名读行的迭代器。"""
    opener = gzip.open if path.suffix == ".gz" else open
    stream = stack.enter_context(opener(path, "rt", encoding="utf-8-sig", newline=""))
    return csv.DictReader(stream, strict=True)


def _key(row):
    """从来源记录 row 读取并校验原位置，返回来源标识和从 1 起算的整数行号。"""
    source = row["source_id"]
    number = int(row["data_row_1based"])
    if not source or number < 1:
        raise ValueError(f"Invalid source position: {source}/{number}")
    return source, number


class _PositionRows:
    """通过上下文栈 stack 打开冻结表 path，构造按原位置单向查找行的游标。"""

    def __init__(self, stack, path):
        """用 stack 管理冻结表 path 的文件流，定位到首行，无返回值。"""
        self.label = path.name
        self.rows = _rows(stack, path)
        self.key = None
        self.advance()

    def advance(self):
        """无额外参数。游标前进一行并校验原位置严格递增，到表尾时清空当前位置，无返回值。"""
        self.row = next(self.rows, None)
        new_key = _key(self.row) if self.row is not None else None
        if new_key is not None and self.key is not None and new_key <= self.key:
            raise ValueError(f"{self.label}: duplicate or out-of-order key {new_key} after {self.key}")
        self.key = new_key

    def take(self, keys, owners=None):
        """查找 keys 中的原位置，返回原位置到表行的字典。

        owners 可提供原位置到引用它的训练位置的映射，用于报告缺行。
        """
        result = {}
        for key in sorted(keys):
            while self.key is not None and self.key < key:
                self.advance()
            if self.key != key:
                context = f" referenced by training position {owners[key]}" if owners is not None else ""
                raise ValueError(f"{self.label}: no row for {key}{context}")
            result[key] = self.row
            self.advance()  # Detect a second row even for the final requested key.
        return result


def _timestamp(row):
    """读取原表行 row 中的精确时间戳，返回有限的 Decimal 值。"""
    try:
        timestamp = Decimal(row["timestamp_exact"])
    except (InvalidOperation, ValueError, TypeError) as error:
        raise ValueError(f"Invalid timestamp_exact at {_key(row)}") from error
    if not timestamp.is_finite():
        raise ValueError(f"Non-finite timestamp_exact at {_key(row)}")
    return timestamp


def _check_target(position, feature, candidate):
    """核对训练清单行 position、特征行 feature 和候选行 candidate 是否指向同一保留代表位置，无返回值。"""
    key = _key(position)
    for field in ("user_id_normalized", "video_id_normalized", "timestamp_exact"):
        if feature[field] != candidate[field]:
            raise ValueError(f"{key}: target_features and target_candidates disagree on {field}")
    if (position["user_id_normalized"], position["session_id"]) != (
        feature["user_id_normalized"], feature["session_id"]
    ):
        raise ValueError(f"{key}: training position user or session differs from target_features")
    for row, retained in ((feature, "retained"), (candidate, "trace_retained")):
        if (row["target_partition"] != "train" or row[retained] != "1"
                or row["representative_position"] != position["data_row_1based"]):
            raise ValueError(f"{key}: target differs from the retained training representative")


def _check_history(feature, history, events):
    """按特征行 feature 回查解析后的历史序列 history，无返回值。

    events 按原位置提供观看事件，用于核对用户、严格时间顺序、视频和查询索引。
    """
    target_key = _key(feature)
    target_time = _timestamp(feature)
    previous_time = None
    for number, query, video in zip(history.positions, history.queries, history.video_ids):
        if number is None:
            continue
        event_key = (target_key[0], number)
        event = events[event_key]
        if event_key == target_key or event["user_id_normalized"] != feature["user_id_normalized"]:
            raise ValueError(f"{target_key}: invalid history identity at {event_key}")
        time = _timestamp(event)
        if time >= target_time or (previous_time is not None and time <= previous_time):
            raise ValueError(f"{target_key}: history {event_key} violates strict time order")
        if event["video_id"] != video or int(event["query_index"]) != query:
            raise ValueError(f"{target_key}: video or query index differs from history event {event_key}")
        previous_time = time


def iter_training_inputs(root: Path, positions: set[tuple[str, int]] | None = None):
    """按训练清单顺序关联 root 下的冻结输入，逐次产出训练行、特征行、候选行和已核对的 History。

    positions 是要读取的原位置集合，传 None 时遍历全部训练位置。
    第 5 天各表按用户连续成块，块内训练清单按会话排列，其余三表按原行号排列。
    集中解析每个用户的引用，使跨会话的历史时间校验独立于文件行顺序。
    """
    root = Path(root)
    pending = set(positions) if positions is not None else None
    if pending == set():
        return
    with ExitStack() as stack:
        training = _rows(stack, root / "day5/training_positions.csv.gz")
        features = _PositionRows(stack, root / "features/target_features.csv.gz")
        candidates = _PositionRows(stack, root / "candidates/target_candidates.csv")
        events = _PositionRows(stack, root / "features/history_events.csv.gz")
        previous_last = None
        for _, group in groupby(training, key=lambda row: row["user_id_normalized"]):
            block = {}
            for position in group:
                key = _key(position)
                if key in block or (previous_last is not None and key <= previous_last):
                    raise ValueError(f"training_positions.csv.gz: duplicate or misplaced position {key}")
                block[key] = position
            previous_last = max(block)
            if pending is not None:
                block = {key: row for key, row in block.items() if key in pending}
            if block:
                feature_rows = features.take(block)
                candidate_rows = candidates.take(block)
                histories = {}
                event_owners = {}
                for key, position in block.items():
                    feature = feature_rows[key]
                    _check_target(position, feature, candidate_rows[key])
                    history = parse_history(feature)
                    histories[key] = history
                    for number in history.positions:
                        if number is not None:
                            event_owners.setdefault((key[0], number), key)
                event_rows = events.take(event_owners, owners=event_owners)
                for key, position in block.items():
                    history = histories[key]
                    _check_history(feature_rows[key], history, event_rows)
                    yield position, feature_rows[key], candidate_rows[key], history
            if pending is not None:
                # A later user block could incorrectly repeat an already matched key.
                # Finish the small training registry; the three large streams stay idle.
                pending.difference_update(block)
        if pending:
            raise ValueError(f"training_positions.csv.gz: no row for {min(pending)}")
