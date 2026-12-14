"""第二阶段数据处理模块的第五天完整会话判定环节。按精确时间重建原会话，核对窗口内的边界证据和代表步骤，登记会话资格及合格训练位置。"""
from __future__ import annotations

from decimal import Decimal, InvalidOperation, localcontext
from itertools import groupby

SESSION_COLUMNS = (
    "user_id_normalized", "partition", "session_id", "original_first_timestamp",
    "original_last_timestamp", "observed_first_timestamp", "observed_last_timestamp",
    "observed_first_position", "observed_last_position", "left_status", "right_status",
    "left_evidence_position", "right_evidence_position", "original_targets",
    "representative_steps", "play_seconds_sum", "eligible", "reasons",
)
REASON_CODES = (
    "LEFT_BOUNDARY_UNKNOWN", "RIGHT_BOUNDARY_UNKNOWN", "LEFT_WINDOW_TRUNCATED", "RIGHT_WINDOW_TRUNCATED",
    "LEFT_EVIDENCE_OUTSIDE_WINDOW", "RIGHT_EVIDENCE_OUTSIDE_WINDOW",
    "LEFT_EVIDENCE_ORDER_CONFLICT", "RIGHT_EVIDENCE_ORDER_CONFLICT",
    "LEFT_OBSERVATION_EDGE", "RIGHT_OBSERVATION_EDGE", "SAME_TIME_ORDER_CONFLICT",
    "REPRESENTATIVE_NOT_RETAINED", "HISTORY_EVENT_MISSING", "WATCH_RATIO_UNAVAILABLE",
    "PLAY_DURATION_UNAVAILABLE", "CANDIDATE_RECORD_MISSING", "CANDIDATE_COUNT_UNKNOWN",
    "CANDIDATE_COUNT_INVALID", "EMPTY_CANDIDATE_POOL", "TARGET_NOT_LEGAL", "TARGET_LEGALITY_UNKNOWN",
    "TRAINING_FATE_MISSING", "TRAINING_FILTER_REJECTED",
)
SOURCE_REASON_PREFIXES = ("TRACE_EXCLUDED:", "TRAINING_FILTER:")


def _require(condition, message):
    """检查条件 condition。不成立时以 message 为说明抛出 ValueError，成立时无返回值。"""
    if not condition:
        raise ValueError(message)


def _time(value):
    """将精确时间值 value 解析为有限 Decimal 并返回。格式无效或数值非有限时抛出 ValueError。"""
    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError) as error:
        raise ValueError(f"Invalid exact time: {value!r}") from error
    _require(result.is_finite(), "Session times must be finite")
    return result


def _position(row):
    """从轨迹行 row 的 data_row_1based 字段读取并返回从 1 起算的原始行号。"""
    value = int(row["data_row_1based"])
    _require(value > 0, "Source positions are one based")
    return value


def _representative(row):
    """从轨迹行 row 的 representative_position 字段读取并返回从 1 起算的代表行号。"""
    value = int(row["representative_position"])
    _require(value > 0, "Representative positions are one based")
    return value


def _flag(value):
    """判断标志 value 是否为布尔值 True 或可表示为字符串「1」，返回布尔值。"""
    return value is True or str(value) == "1"


def _play_seconds(event):
    """从历史事件行 event 读取播放时长。可用且为有限非负数时返回十进制秒数，否则返回 None。"""
    if not _flag(event.get("play_duration_usable", "0")):
        return None
    try:
        value = Decimal(str(event.get("play_duration_seconds", "")))
    except (InvalidOperation, ValueError, TypeError):
        return None
    return value if value.is_finite() and value >= 0 else None


def _partition(group):
    """将固定用户组 group 规范为训练、验证或测试分区字符串，其中 val 映射为 validation。未知组名触发异常。"""
    value = "validation" if group == "val" else group
    _require(value in ("train", "validation", "test"), f"Unknown fixed user group: {group!r}")
    return value


def _evidence_position(time_group):
    """从同一时刻的记录组 time_group 中返回最小代表行号，用于定位该组的边界证据。"""
    # This same-time selection is only a locator, never event ordering.
    return min(time_group["representatives"])


def _boundary(side, original_start, original_end, observed_start, observed_end, groups, in_window):
    """检查窗口内可见会话片段在 side（LEFT 或 RIGHT）一侧的边界。

    original_start、original_end 是原会话首尾在时间组序列 groups 中的索引。observed_start、observed_end 是窗口内首尾索引，均含端点。
    in_window 用于判断相邻证据的时刻是否在本分区窗口内。返回边界状态、证据代表行号（缺失时为空串）及原因集合。
    """
    left = side == "LEFT"
    edge = observed_start if left else observed_end
    neighbor = edge - 1 if left else edge + 1
    truncated = observed_start > original_start if left else observed_end < original_end
    if truncated:
        return "truncated", _evidence_position(groups[neighbor]), {side + "_WINDOW_TRUNCATED"}
    if neighbor < 0 or neighbor >= len(groups):
        return "unknown", "", {side + "_BOUNDARY_UNKNOWN", side + "_OBSERVATION_EDGE"}
    evidence = groups[neighbor]
    position = _evidence_position(evidence)
    if not in_window(evidence["time"]):
        return "unknown", position, {side + "_BOUNDARY_UNKNOWN", side + "_EVIDENCE_OUTSIDE_WINDOW"}
    if evidence["order_conflict"] or groups[edge]["order_conflict"]:
        return "unknown", position, {side + "_BOUNDARY_UNKNOWN", side + "_EVIDENCE_ORDER_CONFLICT"}
    return "confirmed", position, set()


def _check_step(row, events, candidates, fates, partition, reasons):
    """核对代表轨迹行 row 的保留状态、观看数据、候选合法性，以及训练分区中的过滤去向。

    events、candidates、fates 分别按原始行号索引历史事件、候选结果和训练去向。partition 标识分区，发现的问题会加入 reasons 集合。
    返回该步可用的播放时长（十进制秒），无法取得时返回 None。
    """
    position = _position(row)
    play = None
    if not _flag(row.get("retained", "0")):
        reasons.add("REPRESENTATIVE_NOT_RETAINED")
    else:
        event = events.get(position)
        if event is None:
            reasons.add("HISTORY_EVENT_MISSING")
        else:
            if not _flag(event.get("watch_ratio_usable", "0")):
                reasons.add("WATCH_RATIO_UNAVAILABLE")
            play = _play_seconds(event)
            if play is None:
                reasons.add("PLAY_DURATION_UNAVAILABLE")
    candidate = candidates.get(position)
    if candidate is None:
        reasons.add("CANDIDATE_RECORD_MISSING")
    else:
        count = candidate.get("candidate_count", "")
        if count in ("", None):
            reasons.add("CANDIDATE_COUNT_UNKNOWN")
        else:
            try:
                number = int(count)
                if str(number) != str(count) or number < 0:
                    raise ValueError
            except (ValueError, TypeError):
                reasons.add("CANDIDATE_COUNT_INVALID")
            else:
                if number == 0:
                    reasons.add("EMPTY_CANDIDATE_POOL")
        legal = candidate.get("target_legal", "")
        if str(legal) == "0":
            reasons.add("TARGET_NOT_LEGAL")
        elif not _flag(legal):
            reasons.add("TARGET_LEGALITY_UNKNOWN")
    if partition == "train":
        fate = fates.get(position)
        if fate is None:
            reasons.add("TRAINING_FATE_MISSING")
        elif not _flag(fate.get("retained", "0")):
            reasons.add("TRAINING_FILTER_REJECTED")
            for reason in filter(None, str(fate.get("reason", "")).split("|")):
                reasons.add("TRAINING_FILTER:" + reason)
    return play


def assess_sessions(trace_rows, events, candidates, fates, group, t1, t2):
    """按相邻时间差严格大于 3600 秒切分单个用户的原会话，评估与所属分区窗口相交的每个片段。

    trace_rows 是该用户的原始轨迹行。events、candidates、fates 分别按原位置索引历史事件、候选记录及训练去向。
    group 为固定用户组，t1 和 t2 分别为训练与验证、验证与测试之间的时间切点。
    返回会话行列表和合格训练步骤列表。会话行与 SESSION_COLUMNS 对齐，代表步数包含被排除的代表位置。合并到代表位置的行只计入原位置数。
    两侧边界、顺序及播放时长均可确认时填写时长总和。每个合格训练步骤记为（会话编号，代表行号）。
    """
    if not trace_rows:
        return [], []
    partition, first_cut, second_cut = _partition(group), _time(t1), _time(t2)
    _require(first_cut < second_cut, "Time cuts must be strictly increasing")
    in_window = (lambda timestamp: timestamp < first_cut) if partition == "train" else (
        (lambda timestamp: first_cut <= timestamp < second_cut) if partition == "validation" else
        (lambda timestamp: timestamp >= second_cut))
    users = {row["user_id_normalized"] for row in trace_rows}
    _require(len(users) == 1, "Session input must contain exactly one user")
    user = next(iter(users))
    by_position = {_position(row): row for row in trace_rows}
    _require(len(by_position) == len(trace_rows), "Duplicate original source position")
    for row in trace_rows:
        representative = by_position.get(_representative(row))
        _require(representative is not None and _time(representative["timestamp_exact"]) == _time(row["timestamp_exact"]),
                 "Merged representative is absent or has a different exact time")
        if row.get("fixed_user_group"):
            _require(_partition(row["fixed_user_group"]) == partition, "Fixed group differs from requested partition")
    groups = []
    for timestamp, iterator in groupby(sorted(trace_rows, key=lambda row: _time(row["timestamp_exact"])),
                                      key=lambda row: _time(row["timestamp_exact"])):
        batch = list(iterator)
        representatives = {_representative(row) for row in batch}
        excluded = {code for row in batch for code in row.get("exclusion_reasons", "").split("|") if code}
        groups.append({"time": timestamp, "rows": batch, "representatives": representatives,
                       "excluded": excluded, "order_conflict": bool(excluded) or len(representatives) > 1})
    ranges, start = [], 0
    for index in range(1, len(groups)):
        if groups[index]["time"] - groups[index - 1]["time"] > 3600:
            ranges.append((start, index - 1))
            start = index
    ranges.append((start, len(groups) - 1))
    result, training_positions = [], []
    with localcontext() as context:
        context.prec = 80
        for session_id, (start, end) in enumerate(ranges, 1):
            observed_indices = [index for index in range(start, end + 1) if in_window(groups[index]["time"])]
            if not observed_indices:
                continue
            observed_start, observed_end = observed_indices[0], observed_indices[-1]
            left_status, left_evidence, reasons = _boundary("LEFT", start, end, observed_start, observed_end, groups, in_window)
            right_status, right_evidence, right_reasons = _boundary("RIGHT", start, end, observed_start, observed_end, groups, in_window)
            reasons.update(right_reasons)
            observed_groups = [groups[index] for index in observed_indices]
            for time_group in observed_groups:
                reasons.update("TRACE_EXCLUDED:" + code for code in time_group["excluded"])
                if len(time_group["representatives"]) > 1:
                    reasons.add("SAME_TIME_ORDER_CONFLICT")
            observed_rows = [row for index in observed_indices for row in groups[index]["rows"]]
            representative_ids = {representative for index in observed_indices for representative in groups[index]["representatives"]}
            representative_rows = sorted((by_position[position] for position in representative_ids),
                                         key=lambda row: _time(row["timestamp_exact"]))
            plays = [_check_step(row, events, candidates, fates, partition, reasons) for row in representative_rows]
            complete_play = (left_status == right_status == "confirmed" and
                             not any(time_group["order_conflict"] for time_group in observed_groups) and
                             all(play is not None for play in plays))
            play_sum = str(sum(plays, Decimal(0))) if complete_play else ""
            eligible = int(not reasons)
            if eligible:
                _require(complete_play, "Eligible session lacks a complete play total")
                if partition == "train":
                    training_positions.extend((session_id, _position(row)) for row in representative_rows)
            result.append((user, partition, session_id, str(groups[start]["time"]), str(groups[end]["time"]),
                           str(groups[observed_start]["time"]), str(groups[observed_end]["time"]),
                           min(_position(row) for row in groups[observed_start]["rows"]),
                           max(_position(row) for row in groups[observed_end]["rows"]),
                           left_status, right_status, left_evidence, right_evidence, len(observed_rows),
                           len(representative_rows), play_sum, eligible, "|".join(sorted(reasons))))
    return result, training_positions
