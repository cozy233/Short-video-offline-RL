"""Pure original-session qualification; outside-window times never close a segment."""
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
    if not condition:
        raise ValueError(message)


def _time(value):
    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError) as error:
        raise ValueError(f"Invalid exact time: {value!r}") from error
    _require(result.is_finite(), "Session times must be finite")
    return result


def _position(row):
    value = int(row["data_row_1based"])
    _require(value > 0, "Source positions are one based")
    return value


def _representative(row):
    value = int(row["representative_position"])
    _require(value > 0, "Representative positions are one based")
    return value


def _flag(value):
    return value is True or str(value) == "1"


def _play_seconds(event):
    if not _flag(event.get("play_duration_usable", "0")):
        return None
    try:
        value = Decimal(str(event.get("play_duration_seconds", "")))
    except (InvalidOperation, ValueError, TypeError):
        return None
    return value if value.is_finite() and value >= 0 else None


def _partition(group):
    value = "validation" if group == "val" else group
    _require(value in ("train", "validation", "test"), f"Unknown fixed user group: {group!r}")
    return value


def _evidence_position(time_group):
    # This same-time selection is only a locator, never event ordering.
    return min(time_group["representatives"])


def _boundary(side, original_start, original_end, observed_start, observed_end, groups, in_window):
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
    """Return (SESSION_COLUMNS rows, eligible train (session_id,position)).

    One observed segment is emitted per intersecting original session.  The
    representative count includes excluded representatives, but not aliases.
    W is blank unless both ends, ordering and all representative play values
    establish a complete total.  Valid zero totals and single-step sessions are
    allowed; no new history-length or session-length eligibility rule is added.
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
