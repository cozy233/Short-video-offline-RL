"""第二阶段数据处理的质量清洗环节，按 v2 规则合并、排除交互，记录每个原始位置的去向。"""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from contextlib import ExitStack
from datetime import date
from decimal import Decimal, InvalidOperation, localcontext
from functools import lru_cache
from itertools import groupby
from math import floor
from operator import itemgetter
from pathlib import Path

from common import ROOT

RAW_FIELDS = (
    "user_id", "video_id", "play_duration", "video_duration",
    "time", "date", "timestamp", "watch_ratio",
)
TRACE_FIELDS = (
    "source_id", "data_row_1based", "user_id_normalized", "video_id_normalized",
    "timestamp_exact", "fixed_user_group", "target_partition", "date",
    "representative_position", "merge_reason", "exclusion_reasons", "retained",
)
QUALITY_ADDED_FIELDS = (
    "recommendation_date", "play_duration_seconds", "video_duration_seconds",
    "daily_content_length_seconds", "daily_content_length_usable",
)
EXACT_MERGE = "EXACT_ORIGINAL_8"
DATE_MERGE = "DATE_ONLY_DIFFERENCE"
FEEDBACK_CONFLICT = "FEEDBACK_CONFLICT"
SAME_TIME_DIFFERENT_VIDEO = "SAME_TIME_DIFFERENT_VIDEO"
SECONDS_PER_DAY = 86_400
BEIJING_OFFSET_SECONDS = 8 * 3_600
EPOCH_ORDINAL = date(1970, 1, 1).toordinal()
BUFFER_SIZE = 1024 * 1024


def _indices(header: list[str]) -> dict[str, int]:
    """核对 Q1 质量表的表头 header，返回列名到从零开始的列下标的映射。"""
    required = set(TRACE_FIELDS[:8]) | set(RAW_FIELDS) | {
        "play_duration_usable", "video_duration_usable", "watch_ratio_usable",
        "daily_length_status", "daily_content_length_ms",
    }
    if (
        len(header) != len(set(header))
        or tuple(header[:8]) != RAW_FIELDS
        or required.difference(header)
        or set(QUALITY_ADDED_FIELDS).intersection(header)
    ):
        raise ValueError("Unexpected Q1 quality source schema")
    return {name: column for column, name in enumerate(header)}


def _position(row: list[str], columns: dict[str, int]) -> str:
    """用列名到下标的映射 columns 读取质量表记录 row，返回从 1 开始的原始数据行号字符串。"""
    return row[columns["data_row_1based"]]


def _feedback_signature(
    row: list[str], columns: dict[str, int]
) -> tuple[Decimal | str, Decimal | str]:
    """按列索引 columns 从记录 row 提取播放时长和观看比例，依次返回这两个反馈值。

    可用字段转为 Decimal，以便数值相等的不同写法可以匹配；其余字段保留原文。
    """
    play_duration = row[columns["play_duration"]]
    watch_ratio = row[columns["watch_ratio"]]
    return (
        Decimal(play_duration) if row[columns["play_duration_usable"]] == "1" else play_duration,
        Decimal(watch_ratio) if row[columns["watch_ratio_usable"]] == "1" else watch_ratio,
    )


@lru_cache(maxsize=256)
def _day_from_offset(day_offset: int) -> str:
    """将相对 1970-01-01 的整数天数 day_offset 换算为日期，返回 YYYY-MM-DD 字符串。"""
    return date.fromordinal(EPOCH_ORDINAL + day_offset).isoformat()


def _recommendation_date(timestamp: Decimal) -> str:
    """按北京时间划分推荐日，将以秒为单位的 Unix 时间戳 timestamp 转为 YYYY-MM-DD。"""
    # Floor first so fractional seconds on either side of midnight stay exact.
    day_offset = (floor(timestamp) + BEIJING_OFFSET_SECONDS) // SECONDS_PER_DAY
    return _day_from_offset(day_offset)


@lru_cache(maxsize=50_000)
def _seconds(milliseconds: str) -> str:
    """将毫秒数值字符串 milliseconds 换算为秒，返回十进制字符串。"""
    value = Decimal(milliseconds)
    with localcontext() as context:
        context.prec = max(context.prec, len(value.as_tuple().digits))
        return str(value.scaleb(-3))


def _quality_additions(row: list[str], columns: dict[str, int], day: str) -> tuple[str, ...]:
    """按列索引 columns 读取质量表记录 row，为推荐日 day 生成五个追加字段。

    依次返回推荐日、播放秒数、视频秒数、当日内容长度秒数和长度可用标记。
    播放或视频时长不可用时相应值为空，内容长度不可用时其数值与标记均为 "0"。
    """
    play_seconds = (
        _seconds(row[columns["play_duration"]])
        if row[columns["play_duration_usable"]] == "1"
        else ""
    )
    video_seconds = (
        _seconds(row[columns["video_duration"]])
        if row[columns["video_duration_usable"]] == "1"
        else ""
    )
    length_available = row[columns["daily_length_status"]] == "valid_unique"
    return (
        day,
        play_seconds,
        video_seconds,
        _seconds(row[columns["daily_content_length_ms"]]) if length_available else "0",
        "1" if length_available else "0",
    )


def _merge(
    rows: list[list[str]],
) -> tuple[list[int], list[str], list[int], list[int]]:
    """将同一用户按原位置排列的 rows 先按八个原始字段合并，再合并仅日期不同的记录。

    依次返回每行的最终代表下标、每行的合并原因、第一轮留下的下标和第二轮留下的下标。
    所有下标均相对于 rows，从零开始。
    """
    first_by_all_fields: dict[tuple[str, ...], int] = {}
    first_by_non_date_fields: dict[tuple[str, ...], int] = {}
    exact_representative: list[int] = []
    merge_reasons = [""] * len(rows)
    after_exact: list[int] = []
    after_date: list[int] = []
    final_for_exact: dict[int, int] = {}

    for index, row in enumerate(rows):
        representative = first_by_all_fields.setdefault(tuple(row[:8]), index)
        exact_representative.append(representative)
        if representative == index:
            after_exact.append(index)
        else:
            merge_reasons[index] = EXACT_MERGE

    for index in after_exact:
        row = rows[index]
        representative = first_by_non_date_fields.setdefault(tuple(row[:5] + row[6:8]), index)
        final_for_exact[index] = representative
        if representative == index:
            after_date.append(index)
        else:
            merge_reasons[index] = DATE_MERGE

    representatives = [final_for_exact[index] for index in exact_representative]
    return representatives, merge_reasons, after_exact, after_date


def _ordered_exclusions(
    rows: list[list[str]], representatives: list[int], columns: dict[str, int]
) -> tuple[dict[int, Decimal], dict[int, str], Counter]:
    """检查同一用户在同一时刻的反馈冲突和多视频记录。

    rows 是该用户的原始记录，representatives 是两轮合并后留下的行下标，columns 是列索引。
    依次返回代表行下标到精确时间戳的映射、被排除下标到原因的映射，以及各规则命中的组数。
    """
    timestamp_column = columns["timestamp_exact"]
    video_column = columns["video_id_normalized"]
    timestamps: dict[int, Decimal] = {}
    by_timestamp: dict[Decimal, list[int]] = defaultdict(list)
    exclusions: dict[int, str] = {}
    groups: Counter = Counter()

    for index in representatives:
        row = rows[index]
        timestamp = Decimal(row[timestamp_column])
        if not timestamp.is_finite():
            raise ValueError(f"Invalid timestamp at source position {_position(row, columns)}")
        timestamps[index] = timestamp
        by_timestamp[timestamp].append(index)

    for tied in by_timestamp.values():
        if len(tied) == 1:
            continue
        by_video: dict[str, list[int]] = defaultdict(list)
        for index in tied:
            by_video[rows[index][video_column]].append(index)
        different_video = len(by_video) > 1
        if different_video:
            groups[SAME_TIME_DIFFERENT_VIDEO] += 1
        for same_video in by_video.values():
            feedback_conflict = len(same_video) > 1 and len(
                {_feedback_signature(rows[index], columns) for index in same_video}
            ) > 1
            if feedback_conflict:
                groups[FEEDBACK_CONFLICT] += 1
            reasons = "|".join(
                code for active, code in (
                    (feedback_conflict, FEEDBACK_CONFLICT),
                    (different_video, SAME_TIME_DIFFERENT_VIDEO),
                ) if active
            )
            if reasons:
                for index in same_video:
                    exclusions[index] = reasons

    return timestamps, exclusions, groups


def run(config: dict, folder: Path) -> dict:
    """读取 config 指定的 Q1 质量表，在 folder 中写入保留记录、逐原位置追溯表和合并映射。

    返回各阶段的用户、视频和记录数，以及合并与排除原因计数、输出字段和追溯口径。
    """
    input_entry = config["inputs"]["quality_v1"]
    source = ROOT / Path(input_entry["path"])
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    stages = ("input", "after_exact_merge", "after_date_only_merge", "after_order_exclusions")
    stage_counts: Counter = Counter()
    stage_users: dict[str, set[str]] = {stage: set() for stage in stages}
    stage_videos: dict[str, set[str]] = {stage: set() for stage in stages}
    merge_counts: Counter = Counter()
    exclusion_counts: Counter = Counter()
    exclusion_groups: Counter = Counter()
    original_exclusion_counts: Counter = Counter()
    overlaps = 0
    seen_users: set[str] = set()
    position_number = 0
    source_id = None
    next_progress = 1_000_000

    with ExitStack() as stack:
        input_stream = stack.enter_context(
            source.open(encoding="utf-8-sig", newline="", buffering=BUFFER_SIZE)
        )
        reader = csv.reader(input_stream, strict=True)
        header = next(reader, [])
        columns = _indices(header)
        trace_input_columns = tuple(columns[name] for name in TRACE_FIELDS[:8])
        user_column = columns["user_id_normalized"]
        video_column = columns["video_id_normalized"]
        timestamp_column = columns["timestamp_exact"]

        def writer(filename: str):
            """在本次输出目录中新建名为 filename 的文件，返回由当前上下文管理文件句柄的 CSV 写入器。"""
            stream = stack.enter_context(
                (folder / filename).open("x", encoding="utf-8", newline="", buffering=BUFFER_SIZE)
            )
            return csv.writer(stream)

        quality_writer = writer("quality.csv")
        trace_writer = writer("trace.csv")
        mapping_writer = writer("merge_mapping.csv")
        quality_writer.writerow((*header, *QUALITY_ADDED_FIELDS))
        trace_writer.writerow(TRACE_FIELDS)
        mapping_writer.writerow(TRACE_FIELDS)

        for user, group in groupby(reader, key=itemgetter(user_column)):
            if not user.isascii() or not user.isdecimal() or user in seen_users:
                raise ValueError(f"Invalid or noncontiguous normalized user: {user!r}")
            seen_users.add(user)
            rows = list(group)
            for row in rows:
                position_number += 1
                if len(row) != len(header) or _position(row, columns) != str(position_number):
                    raise ValueError(f"Missing or malformed original record at position {position_number}")
                if source_id is None:
                    source_id = row[columns["source_id"]]
                if not source_id or row[columns["source_id"]] != source_id:
                    raise ValueError(f"Unexpected source ID at position {position_number}")
                video = row[video_column]
                if not video.isascii() or not video.isdecimal() or not row[timestamp_column]:
                    raise ValueError(f"Missing or invalid identity/time at position {position_number}")

            representatives, merge_reasons, after_exact, after_date = _merge(rows)
            try:
                timestamps, exclusions, group_counts = _ordered_exclusions(rows, after_date, columns)
                days = {
                    index: _recommendation_date(timestamp) for index, timestamp in timestamps.items()
                }
            except (InvalidOperation, OverflowError) as exc:
                raise ValueError(f"Invalid timestamp in normalized user {user!r}") from exc
            exclusion_groups.update(group_counts)

            retained = [index for index in after_date if index not in exclusions]
            for stage, indices in zip(stages, (range(len(rows)), after_exact, after_date, retained)):
                if indices:
                    stage_users[stage].add(user)
                stage_counts[stage] += len(indices)
                stage_videos[stage].update(rows[index][video_column] for index in indices)
            for reasons in exclusions.values():
                exclusion_counts.update(reasons.split("|"))
                overlaps += "|" in reasons

            for index, row in enumerate(rows):
                representative = representatives[index]
                merge_reason = merge_reasons[index]
                exclusion_reasons = exclusions.get(representative, "")
                kept = index == representative and not exclusion_reasons
                trace = (
                    *(row[column] for column in trace_input_columns),
                    _position(rows[representative], columns),
                    merge_reason,
                    exclusion_reasons,
                    "1" if kept else "0",
                )
                trace_writer.writerow(trace)
                if merge_reason:
                    merge_counts[merge_reason] += 1
                    mapping_writer.writerow(trace)
                if exclusion_reasons:
                    original_exclusion_counts.update(exclusion_reasons.split("|"))
                if kept:
                    quality_writer.writerow((*row, *_quality_additions(row, columns, days[representative])))
            if position_number >= next_progress:
                print(f"clean: processed {position_number:,} original records", flush=True)
                next_progress += 1_000_000

    if not position_number:
        raise ValueError("Q1 quality source contains no interaction records")

    retained_records = stage_counts["after_order_exclusions"]
    merged_records = sum(merge_counts.values())
    removed_records = stage_counts["after_date_only_merge"] - retained_records
    if (
        position_number != retained_records + merged_records + removed_records
        or sum(exclusion_counts.values()) - overlaps != removed_records
        or stage_counts["input"] - stage_counts["after_exact_merge"] != merge_counts[EXACT_MERGE]
        or stage_counts["after_exact_merge"] - stage_counts["after_date_only_merge"] != merge_counts[DATE_MERGE]
    ):
        raise RuntimeError("Clean-stage count reconciliation failed")

    return {
        "input_records": position_number,
        "retained_records": retained_records,
        "merged_exact_records": merge_counts[EXACT_MERGE],
        "merged_date_only_records": merge_counts[DATE_MERGE],
        "removed_union_records": removed_records,
        "overlapping_exclusion_records": overlaps,
        "exclusion_reason_counts": {code: exclusion_counts[code] for code in (
            FEEDBACK_CONFLICT, SAME_TIME_DIFFERENT_VIDEO,
        )},
        "exclusion_group_counts": {code: exclusion_groups[code] for code in (
            FEEDBACK_CONFLICT, SAME_TIME_DIFFERENT_VIDEO,
        )},
        "original_trace_exclusion_reason_counts": dict(original_exclusion_counts),
        "stages": {
            stage: {
                "users": len(stage_users[stage]),
                "videos": len(stage_videos[stage]),
                "records": stage_counts[stage],
            }
            for stage in stages
        },
        "trace_records": position_number,
        "merge_mapping_records": merged_records,
        "output_columns": {
            "quality.csv": [*header, *QUALITY_ADDED_FIELDS],
            "trace.csv": list(TRACE_FIELDS),
            "merge_mapping.csv": list(TRACE_FIELDS),
        },
        "trace_scope": "all original positions in source order, including merged and excluded",
        "representative_rule": "smallest original record position, never chronology",
        "feedback_conflict_fields": ["play_duration", "watch_ratio"],
        "legacy_columns": {
            "schema": "original Q1 schema precedes the v2 columns without rewriting its values",
            "status_fields_are_legacy": [
                "feedback_visibility_status", "session_linkage_status", "quality_record_disposition",
            ],
            "v2_disposition_authority": "trace.csv: merge_reason, exclusion_reasons, retained",
        },
        "length_placeholder": "0 is a content-length placeholder when daily_content_length_usable is 0",
    }
