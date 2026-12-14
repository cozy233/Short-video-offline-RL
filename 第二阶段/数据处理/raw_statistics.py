"""第二阶段数据处理模块的原始表统计环节。全量汇总视频日表各计数字段，核查静态用户画像，并记录原始输入与统计输出的指纹。"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path
import re

from checks.check_user_profile_availability import audit_rows

NULL_TOKENS = {"", "na", "n/a", "nan", "null", "none", "<na>"}
FIELDS = {
    "show_cnt": ("视频—日展示次数之和", "次"),
    "play_cnt": ("视频—日播放次数之和", "次"),
    "like_cnt": ("视频—日点赞次数之和", "次"),
    "show_user_num": ("视频—日接收展示人数之和", "视频—日人数之和"),
    "play_user_num": ("视频—日播放人数之和", "视频—日人数之和"),
    "like_user_num": ("视频—日点赞人数之和", "视频—日人数之和"),
}
LIMITS = [
    "The scope is the complete F4 video-day table, not only dates or videos matched to a main interaction subset.",
    "show_cnt/play_cnt/like_cnt describe daily video aggregate counts, not user-level per-request labels.",
    "User-count sums are video-day person-count sums, not distinct period users; never divide by them as unique users.",
    "Raw date-key validity and matching do not establish source date semantics or historical availability.",
    "No source CSV or report was modified; no main interaction statistics were calculated.",
]


def now():
    """返回当前北京时间的 ISO 8601 字符串，包含 UTC+08:00 时区。"""
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


def fingerprint(path):
    """读取 path 指定的文件，核对读取前后的大小与修改时间，返回绝对路径、SHA-256、字节数与纳秒修改时间。"""
    path = Path(path).resolve()
    before = path.stat()
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError(f"Input changed during fingerprint: {path}")
    return {"path": path.as_posix(), "sha256": digest,
            "size_bytes": after.st_size, "mtime_ns": str(after.st_mtime_ns)}


def write_new(path, value):
    """将可序列化的 value 写入 path 指定的新 JSON 文件，成功时返回 None。"""
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def is_missing(value):
    """检查字段文本 value 去除首尾空白并转小写后是否属于约定的缺失标记，返回布尔值。"""
    return value.strip().lower() in NULL_TOKENS


def video_id_valid(value):
    """返回视频 ID 原始文本 value 是否仅含 ASCII 数字且数值在非负有符号 64 位整数范围内，允许零及前导零。"""
    if re.fullmatch(r"[0-9]+", value) is None:
        return False
    canonical = value.lstrip("0") or "0"
    return len(canonical) < 19 or (len(canonical) == 19 and canonical <= "9223372036854775807")


def parse_date(value):
    """将八位 YYYYMMDD 文本 value 转为日历日期，格式或日期无效时返回 None。"""
    if re.fullmatch(r"[0-9]{8}", value) is None:
        return None
    try:
        return date(int(value[:4]), int(value[4:6]), int(value[6:8]))
    except ValueError:
        return None


def parse_nonnegative_integer(value):
    """解析计数字段文本 value，返回整数和状态码。缺失、解析失败、非有限、负数或非整数时，数值位置为 None。"""
    if is_missing(value):
        return None, "missing"
    try:
        number = Decimal(value.strip())
    except (InvalidOperation, ValueError):
        return None, "invalid_numeric"
    if not number.is_finite():
        return None, "nonfinite"
    if number < 0:
        return None, "negative"
    if number != number.to_integral_value():
        return None, "noninteger"
    return int(number), "valid"


def summarize_daily_rows(header, rows):
    """按列汇总视频日表。header 是 CSV 列名，rows 按原始顺序提供不含表头的各行字段值。

    每个指标独立计入有效非负整数（含零）。返回全表行数、键与日期概况、各指标总和、排除原因计数及示例。
    """
    if not header or len(header) != len(set(header)) or not {"video_id", "date", *FIELDS} <= set(header):
        raise ValueError("Missing or duplicate daily CSV columns")
    keys, videos, valid_videos, dates = Counter(), set(), set(), set()
    key_counts = Counter({name: 0 for name in (
        "video_id_missing_rows", "date_missing_rows", "video_id_invalid_nonmissing_rows",
        "date_invalid_nonmissing_rows", "either_key_missing_rows", "either_key_invalid_nonmissing_rows",
    )})
    results = {field: {"label": label, "unit": unit, "sum": 0,
                       "counts": Counter(), "excluded_examples": []}
               for field, (label, unit) in FIELDS.items()}
    count = 0
    for count, values in enumerate(rows, 1):
        if len(values) != len(header):
            raise ValueError(f"Wrong daily CSV width at source record {count}")
        row = dict(zip(header, values))
        video, day = row["video_id"], row["date"]
        keys[video, day] += 1
        videos.add(video)
        vm, dm, vv, parsed = is_missing(video), is_missing(day), video_id_valid(video), parse_date(day)
        key_counts["video_id_missing_rows"] += vm
        key_counts["date_missing_rows"] += dm
        key_counts["video_id_invalid_nonmissing_rows"] += not vm and not vv
        key_counts["date_invalid_nonmissing_rows"] += not dm and parsed is None
        key_counts["either_key_missing_rows"] += vm or dm
        key_counts["either_key_invalid_nonmissing_rows"] += (not vm and not vv) or (not dm and parsed is None)
        if vv:
            valid_videos.add(video)
        if parsed is not None:
            dates.add(day)
        for field, result in results.items():
            number, reason = parse_nonnegative_integer(row[field])
            result["counts"][reason + "_rows"] += 1
            if reason == "valid":
                result["sum"] += number
                result["counts"]["valid_zero_rows"] += number == 0
            elif len(result["excluded_examples"]) < 5:
                result["excluded_examples"].append({"data_row_1based": count, "video_id": video,
                                                     "date": day, "raw_value": row[field], "reason": reason})
    for field, result in results.items():
        counts = result["counts"]
        for reason in ("valid", "missing", "invalid_numeric", "nonfinite", "negative", "noninteger"):
            counts.setdefault(reason + "_rows", 0)
        counts.setdefault("valid_zero_rows", 0)
        counts["excluded_rows"] = count - counts["valid_rows"]
        counts["invalid_nonmissing_rows"] = counts["excluded_rows"] - counts["missing_rows"]
        counts["source_rows_denominator"] = count
        if sum(counts[x + "_rows"] for x in ("valid", "missing", "invalid_numeric", "nonfinite", "negative", "noninteger")) != count:
            raise ValueError("Daily per-field count conservation failed")
        result["counts"] = dict(counts)
        result["field_scope"] = (
            "Every original F4 record; this field alone controls inclusion. "
            "No exclusion because of another field, missing key, or unmatched interaction."
        )
        result["user_count_warning"] = (
            "Sum of per-video per-day user counts; the same person may appear in multiple videos or dates. "
            "This is not distinct users during the period." if field.endswith("_user_num") else None
        )
    days, ids = sorted(dates), [int(x) for x in valid_videos]
    return {
        "source_records": count,
        "read_scope": {"full_file": True, "all_columns_read": True, "header": list(header),
                       "data_row_1based_start": 1, "data_row_1based_end": count, "source_data_rows": count,
                       "header_excluded": True, "read_failures": 0, "skipped_records": 0,
                       "sampling_filtering_deduplication_or_joins": False},
        "key_profile": {
            "key_columns": ["video_id", "date"], "comparison": "Unmodified source strings",
            **dict(key_counts), "distinct_composite_keys": len(keys),
            "duplicate_key_groups": sum(n > 1 for n in keys.values()),
            "rows_in_duplicate_key_groups": sum(n for n in keys.values() if n > 1),
            "duplicate_rows_beyond_first": sum(n - 1 for n in keys.values()),
            "distinct_video_ids_raw": len(videos), "valid_distinct_video_ids_raw": len(valid_videos),
            "valid_video_id_min_numeric": min(ids) if ids else None,
            "valid_video_id_max_numeric": max(ids) if ids else None,
            "video_id_rule": "Unmodified nonnegative decimal integer in int64 range; zero is valid.",
            "no_key_normalization_or_record_exclusion": True,
        },
        "date_profile": {
            "valid_rule": "Exactly eight digits YYYYMMDD and a valid calendar date",
            "distinct_valid_dates": len(days), "date_values_raw": days,
            "date_min_raw": days[0] if days else None, "date_max_raw": days[-1] if days else None,
            "inclusive_calendar_span_days": (parse_date(days[-1]) - parse_date(days[0])).days + 1 if days else None,
            "source_date_semantics_normalized": False,
        },
        "field_summaries": results, "interpretation_limits": list(LIMITS),
    }


def prepare_statistics(raw_dir, output):
    """从原始目录 raw_dir 读取视频日表与用户画像表，在 output 中写入统计、画像核查、证据及运行记录 JSON，返回新生成的日表证据文件路径。"""
    raw_dir, output = Path(raw_dir).resolve(), Path(output).resolve()
    if output == raw_dir or raw_dir.is_relative_to(output):
        raise ValueError("Statistics output must not contain the raw input directory")
    output.mkdir(parents=True, exist_ok=True)
    names = ("daily_summary.json", "daily_evidence.json", "user_profile_audit.json", "statistics_run.json")
    if any((output / name).exists() for name in names):
        raise FileExistsError(f"Refusing to overwrite statistics in {output}")
    started = now()
    daily_source, profile_source = raw_dir / "item_daily_features.csv", raw_dir / "user_features.csv"
    before = {"daily": fingerprint(daily_source), "profile": fingerprint(profile_source)}
    with daily_source.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        daily = summarize_daily_rows(next(reader, None), reader)
    with profile_source.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        profile = audit_rows(reader.fieldnames, reader)
    after = {"daily": fingerprint(daily_source), "profile": fingerprint(profile_source)}
    if before != after:
        raise ValueError("Raw statistics source changed during computation")
    finished, source = now(), before["daily"]
    daily_record = {"status": "PASS", "source_id": "F4", "completed_at_local": finished,
                    "source_path": source["path"], "source_sha256": source["sha256"],
                    "source_size_bytes": source["size_bytes"], "source_unchanged": True, **daily}
    reference = {
        "source": source, "original_statistics_completed_at": finished,
        "statistics_recomputed_in_this_auxiliary_run": True,
        "scope": "Complete original F4 video-day table; do not subset it to the four personal-interaction scopes or merge daily counts into events.",
        **{key: daily[key] for key in ("source_records", "key_profile", "date_profile", "field_summaries", "interpretation_limits")},
    }
    profile_record = {"status": "PASS", "source": before["profile"], "source_after": after["profile"],
                      "source_unchanged": True, "started_at_beijing": started, "finished_at_beijing": finished,
                      "audit_version": "static_user_profile_three_layer_v1_2026-12-07", "audit": profile,
                      "scope": "auxiliary static profile audit; not model input or evidence of historical availability"}
    evidence = {"status": "PASS", "record_kind": "fresh_raw_statistics", "started_at_beijing": started,
                "finished_at_beijing": finished, "daily_independent_reference": reference,
                "profile_audit_path": (output / "user_profile_audit.json").as_posix(),
                "historical_evidence_used_as_input": False}
    write_new(output / names[0], daily_record)
    write_new(output / names[1], evidence)
    write_new(output / names[2], profile_record)
    write_new(output / names[3], {"status": "PASS", "started_at_beijing": started, "finished_at_beijing": finished,
                                "inputs": before, "source_unchanged": True, "implementation": fingerprint(__file__),
                                "profile_implementation": fingerprint(Path(__file__).parent / "checks/check_user_profile_availability.py"),
                                "outputs": [fingerprint(output / name) for name in names[:3]],
                                "historical_evidence_used_as_input": False})
    return output / "daily_evidence.json"


def main():
    """从命令行读取原始数据和输出目录，生成统计与画像核查文件，打印通过状态及日表证据路径，返回 None。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps({"status": "PASS", "daily_evidence": str(prepare_statistics(args.raw_dir, args.output))}, ensure_ascii=False))


if __name__ == "__main__":
    main()
