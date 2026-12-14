"""SASRec 基线抽样模块。解析冻结历史序列，并为每个训练位置从当日候选池抽取一个对照。"""

import csv
import json
import random
from dataclasses import dataclass
from pathlib import Path


HISTORY_LENGTH = 10
PAD_QUERY = 0
UNK_QUERY = 7262
NO_ALTERNATIVE = "NO_OTHER_LEGAL_CANDIDATE"


def _json_list(row, field, label):
    """读取表行 row 的 JSON 字段 field，返回解析后的列表。label 标识错误信息中的来源。"""
    try:
        values = json.loads(row[field])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{label}: invalid {field}") from exc
    if not isinstance(values, list):
        raise ValueError(f"{label}: {field} must be a JSON list")
    return values


@dataclass
class History:
    """按槽位保存一条历史序列。

    positions 为原行号，queries 为查询索引，mask 标记真实事件，video_ids 为视频标识。
    左侧填充槽位依次使用空行号、填充索引、零标记和空视频标识。
    """

    positions: list[int | None]
    queries: list[int]
    mask: list[int]
    video_ids: list[str | None]


def parse_history(feature: dict) -> History:
    """读取特征行 feature，校验十个历史槽位、左填充、真实事件及未知索引计数。

    返回按原表顺序保存的 History，后续关联步骤据此回查来源行与精确时间。
    """
    label = f"{feature['source_id']}/{feature['data_row_1based']}"
    columns = [
        _json_list(feature, field, label)
        for field in ("sequence_positions_json", "sequence_query_indices_json",
                      "sequence_history_mask_json", "sequence_video_ids_json")
    ]
    if any(len(column) != HISTORY_LENGTH for column in columns):
        raise ValueError(f"{label}: expected {HISTORY_LENGTH} slots in every history column")
    history = History(*columns)
    real_count = 0
    for position, query, mask, video in zip(*columns):
        if type(query) is not int or type(mask) is not int or mask not in (0, 1):
            raise ValueError(f"{label}: invalid history query or mask at {position}")
        if mask == 0:
            if real_count or (position, query, video) != (None, PAD_QUERY, None):
                raise ValueError(f"{label}: invalid left padding")
        else:
            if (type(position) is not int or position < 1 or not isinstance(video, str)
                    or not video or not 1 <= query <= UNK_QUERY):
                raise ValueError(f"{label}: invalid real history slot at {position}")
            real_count += 1
    if (feature["sequence_order_available"] != "1"
            or feature["sequence_real_count"] != str(real_count)
            or feature["sequence_oov_count"] != str(history.queries.count(UNK_QUERY))):
        raise ValueError(f"{label}: history order or counts disagree with sequence fields")
    return history


@dataclass
class CandidatePool:
    """保存单日候选池，videos 和 queries 对齐每个槽位的视频及查询索引，slot_by_action 将动作索引映射到槽位。"""

    videos: list[str]
    queries: list[int]
    slot_by_action: dict[int, int]

    @classmethod
    def from_row(cls, row):
        """校验单日候选表行 row 的计数与索引映射，返回用当前类 cls 构造的候选池。"""
        day = row["recommendation_date"]
        videos = _json_list(row, "video_ids_json", day)
        actions = _json_list(row, "action_indices_json", day)
        queries = _json_list(row, "query_indices_json", day)
        if (not day or len(videos) != len(actions) or len(videos) != len(queries)
                or row["candidate_count"] != str(len(videos))):
            raise ValueError(f"{day}: inconsistent candidate counts or missing date")
        slots = {}
        for slot, (video, action, query) in enumerate(zip(videos, actions, queries)):
            if (not isinstance(video, str) or not video or type(action) is not int
                    or type(query) is not int or not 0 <= action < UNK_QUERY - 1
                    or action + 1 != query or action in slots):
                raise ValueError(f"{day}: invalid candidate mapping at slot {slot}")
            slots[action] = slot
        if len(set(videos)) != len(videos):
            raise ValueError(f"{day}: duplicate candidate video")
        return cls(videos, queries, slots)


def load_candidate_sets(path: Path) -> dict[str, CandidatePool]:
    """读取 path 指定的候选集 CSV，返回由推荐日期映射到唯一候选池的字典。"""
    pools = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            day = row["recommendation_date"]
            if day in pools:
                raise ValueError(f"{day}: multiple candidate sets for date")
            pools[day] = CandidatePool.from_row(row)
    return pools


def sample_target(target: dict, pools: dict[str, CandidatePool], seed: int) -> tuple[int, int | None]:
    """在常数时间内从目标当天的其他合法动作中等概率抽取一个对照。

    target 是训练目标行，pools 按推荐日期提供候选池，seed 与目标原位置共同确定随机种子。
    返回目标查询索引和对照查询索引。候选池只有目标时，对照为 None。
    """
    label = f"{target['source_id']}/{target['data_row_1based']}"
    if target["target_legal"] != "1" or target["target_in_library"] != "1":
        raise ValueError(f"{label}: training target is not a legal library action")
    day = target["recommendation_date"]
    if day not in pools:
        raise ValueError(f"{label}: no candidate set for {day!r}")
    pool = pools[day]
    count = len(pool.queries)
    if target["candidate_count"] != str(count):
        raise ValueError(f"{label}: target and daily candidate counts disagree")
    try:
        action = int(target["target_action_index"])
        query = int(target["target_query_index"])
        target_slot = pool.slot_by_action[action]
    except (KeyError, ValueError, TypeError) as exc:
        raise ValueError(f"{label}: invalid or missing target action/query in {day} pool") from exc
    if (pool.queries[target_slot] != query
            or pool.videos[target_slot] != target["video_id_normalized"]):
        raise ValueError(f"{label}: target video/action/query disagree with {day} pool")
    if count == 1:
        return query, None

    # Use a position-specific seed so selecting a subset reproduces the full run.
    draw = random.Random(f"{seed}:{label}").randrange(count - 1)
    # Skip the target's slot while retaining each other slot exactly once.
    control_slot = draw + (draw >= target_slot)
    return query, pool.queries[control_slot]
