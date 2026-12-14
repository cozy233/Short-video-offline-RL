"""第二阶段数据处理模块的视频属性整理环节。按视频归并类别表和日表的属性，再逐条查找训练交互对应的视频，登记属性来源、可用性和冲突。"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import date
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import re
import shutil
import sys

from common import HERE, ROOT, fingerprint, load_json, now, require, write_json

MISSING = {"", "na", "n/a", "nan", "null", "none", "<na>"}


def packed(value):
    """将可序列化的值 value 编码为紧凑的 JSON 字符串，保留中文字符。"""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def missing(value):
    """判断字段文本 value 去除首尾空白并转为小写后是否是已登记的缺失标记，返回布尔值。"""
    return value.strip().lower() in MISSING


def video_id(value):
    """校验原始视频 ID 文本 value 只含 ASCII 数字，返回去除前导零的字符串，全零 ID 规范为字符串 0。"""
    require(re.fullmatch(r"[0-9]+", value) is not None, f"非法视频ID: {value!r}")
    return value.lstrip("0") or "0"


def parse_category(value):
    """解析类别字段文本 value，返回排序去重的非负整数标签元组和状态。缺失、格式错误或空列表时返回 None 和对应原因。"""
    if missing(value):
        return None, "missing"
    try:
        labels = json.loads(value)
    except (ValueError, TypeError):
        return None, "parse_failed"
    if not isinstance(labels, list) or any(type(x) is not int or x < 0 for x in labels):
        return None, "parse_failed"
    return (tuple(sorted(set(labels))), "valid") if labels else (None, "empty_list")


def parse_upload(value):
    """解析源上传日期文本 value，返回标准年月日字符串和状态。缺失或日期无效时返回 None 和对应原因。"""
    if missing(value):
        return None, "missing"
    try:
        require(re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value) is not None, "format")
        return date.fromisoformat(value).isoformat(), "valid"
    except ValueError:
        return None, "invalid"


def parse_duration(value):
    """解析源视频时长文本 value，返回以原单位毫秒表示的正有限 Decimal 和状态。缺失、非法、非有限或非正时返回 None 和对应原因。"""
    if missing(value):
        return None, "missing"
    try:
        parsed = Decimal(value)
    except InvalidOperation:
        return None, "invalid"
    if not parsed.is_finite():
        return None, "nonfinite"
    if parsed <= 0:
        return None, "nonpositive"
    return parsed, "valid"


def decimal_text(value):
    """把十进制数值 value 格式化为非科学计数法文本，去除小数部分多余的末尾零和小数点。"""
    result = format(value, "f")
    return result.rstrip("0").rstrip(".") if "." in result else result


def csv_rows(path, required):
    """从输入 CSV 路径 path 读取 required 指定的列，每次产出从 1 开始的数据行号和以所选列名为键的字段字典。"""
    with Path(path).open(encoding="utf-8-sig", newline="", buffering=1024 * 1024) as stream:
        reader = csv.reader(stream, strict=True)
        header = next(reader)
        require(len(header) == len(set(header)), f"重复表头: {path}")
        indices = {key: header.index(key) for key in required}
        for position, row in enumerate(reader, 1):
            require(len(row) == len(header), f"CSV列数异常: {path}:{position}")
            yield position, {key: row[index] for key, index in indices.items()}


def new_video():
    """返回一个视频的空属性汇总字典，分别存放来源行号、原始取值、有效取值、标签观测和各状态计数。"""
    rec = {"category_rows": [], "daily_rows": [], "daily_dates": Counter(),
           "daily_invalid_date_rows": 0, "category_duplicate_labels_removed": 0,
           "tag_raw": set(), "tag_complete": set(), "tag_counts": Counter(), "tag_observations": []}
    for field in ("category", "upload", "length"):
        rec.update({f"{field}_raw": set(), f"{field}_values": set(), f"{field}_counts": Counter()})
    return rec


def collect_sources(category_path, daily_path):
    """从类别 CSV 路径 category_path 和日特征 CSV 路径 daily_path 按规范视频 ID 归并来源记录。

    依次返回逐视频属性汇总、两个来源的记录数、完整标签对的映射明细、标签 ID 到名称集合及名称到 ID 集合的映射。
    """
    videos = defaultdict(new_video)
    id_names, name_ids = defaultdict(set), defaultdict(set)
    pair_rows, pair_videos, counts = Counter(), defaultdict(set), Counter()
    for pos, row in csv_rows(category_path, ("video_id", "feat")):
        rec = videos[video_id(row["video_id"])]
        rec["category_rows"].append(pos)
        rec["category_raw"].add(row["feat"])
        parsed, state = parse_category(row["feat"])
        rec["category_counts"][state] += 1
        if parsed is not None:
            rec["category_values"].add(parsed)
            rec["category_duplicate_labels_removed"] += len(json.loads(row["feat"])) - len(parsed)
        counts["category_records"] += 1
    fields = ("video_id", "date", "upload_dt", "video_duration", "video_tag_id", "video_tag_name")
    for pos, row in csv_rows(daily_path, fields):
        key = video_id(row["video_id"])
        rec = videos[key]
        rec["daily_rows"].append(pos)
        day = row["date"]
        try:
            require(re.fullmatch(r"[0-9]{8}", day) is not None, "format")
            date(int(day[:4]), int(day[4:6]), int(day[6:8]))
        except ValueError:
            rec["daily_invalid_date_rows"] += 1
        rec["daily_dates"][day] += 1
        for field, parse, source in (("upload", parse_upload, "upload_dt"),
                                      ("length", parse_duration, "video_duration")):
            rec[f"{field}_raw"].add(row[source])
            parsed, state = parse(row[source])
            rec[f"{field}_counts"][state] += 1
            if parsed is not None:
                rec[f"{field}_values"].add(parsed)
        # Tags are source categorical identifiers, not video IDs. In particular,
        # observed -124/UNKNOWN is preserved without inventing invalid-ID rules.
        tag = (row["video_tag_id"], row["video_tag_name"])
        rec["tag_raw"].add(tag)
        rec["tag_observations"].append([day, *tag, pos])
        if missing(tag[0]) and missing(tag[1]):
            rec["tag_counts"]["missing_both"] += 1
        elif missing(tag[0]) or missing(tag[1]):
            rec["tag_counts"]["missing_one"] += 1
        else:
            rec["tag_counts"]["valid"] += 1
            rec["tag_complete"].add(tag)
            id_names[tag[0]].add(tag[1])
            name_ids[tag[1]].add(tag[0])
            pair_rows[tag] += 1
            pair_videos[tag].add(key)
        counts["daily_records"] += 1
    mapping = [{"video_tag_id": tag[0], "video_tag_name": tag[1], "daily_rows": n,
                "video_count": len(pair_videos[tag]), "names_for_id": len(id_names[tag[0]]),
                "ids_for_name": len(name_ids[tag[1]])} for tag, n in sorted(pair_rows.items())]
    return videos, counts, mapping, id_names, name_ids


def value_status(values, counts, source_present):
    """根据有效取值集合 values、各行状态计数 counts 和来源是否存在的标记 source_present，返回来源缺失、冲突、唯一有效或无有效值等状态。"""
    if not source_present:
        return "source_absent"
    if len(values) > 1:
        return "conflict"
    if len(values) == 1:
        return "unique_valid_with_incomplete_rows" if sum(counts.values()) > counts["valid"] else "unique_valid"
    return "no_valid_value"


def video_record(key, rec, id_names, name_ids):
    """整理规范视频 ID key 对应的来源汇总 rec，返回一行可写入属性表的字典。

    id_names 和 name_ids 分别记录标签 ID 到名称及名称到 ID 的跨视频映射，用于标记冲突。结果保留来源行、可用值、占位标记和问题代码。
    """
    cats, uploads, lengths = (rec[f"{field}_values"] for field in ("category", "upload", "length"))
    tags = rec["tag_complete"]
    cat_ok, upload_ok, length_ok = len(cats) == 1, len(uploads) == 1, len(lengths) == 1
    bad_id = any(len(id_names[tag_id]) > 1 for tag_id, _ in tags)
    bad_name = any(len(name_ids[name]) > 1 for _, name in tags)
    # Single source tag fields are exposed only when all raw pairs agree.
    tag_ok = len(rec["tag_raw"]) == 1 and len(tags) == 1 and not bad_id and not bad_name
    chosen_tag = next(iter(tags)) if tag_ok else ("", "")
    result = {
        "video_id": key,
        "category_source": "F3:item_categories.feat" if rec["category_rows"] else "absent",
        "category_source_rows_json": packed(rec["category_rows"]),
        "category_raw_variants_json": packed(sorted(rec["category_raw"])),
        "category_variants_json": packed(sorted(cats)),
        "category_ids_json": packed(next(iter(cats))) if cat_ok else "[]",
        "category_usable": int(cat_ok),
        "category_status": value_status(cats, rec["category_counts"], bool(rec["category_rows"])),
        "category_row_status_counts_json": packed(dict(rec["category_counts"])),
        "category_duplicate_labels_removed": rec["category_duplicate_labels_removed"],
        "daily_source": "F4:item_daily_features" if rec["daily_rows"] else "absent",
        "daily_source_rows_json": packed(rec["daily_rows"]), "daily_source_row_count": len(rec["daily_rows"]),
        "daily_dates_json": packed(sorted(rec["daily_dates"])),
        "daily_duplicate_key_extra_rows": sum(n - 1 for n in rec["daily_dates"].values()),
        "daily_invalid_date_rows": rec["daily_invalid_date_rows"],
        "video_tag_id": chosen_tag[0], "video_tag_name": chosen_tag[1],
        "tag_pair_usable": int(tag_ok), "tag_raw_pairs_json": packed(sorted(rec["tag_raw"])),
        "tag_complete_pairs_json": packed(sorted(tags)),
        "tag_observations_json": packed(rec["tag_observations"]),
        "tag_raw_pair_conflict": int(len(rec["tag_raw"]) > 1),
        "tag_complete_pair_conflict": int(len(tags) > 1),
        "tag_id_to_name_conflict": int(bad_id), "tag_name_to_id_conflict": int(bad_name),
        "tag_row_status_counts_json": packed(dict(rec["tag_counts"])),
        "upload_dt": next(iter(uploads)) if upload_ok else "", "upload_dt_usable": int(upload_ok),
        "upload_dt_status": value_status(uploads, rec["upload_counts"], bool(rec["daily_rows"])),
        "upload_dt_valid_values_json": packed(sorted(uploads)),
        "upload_dt_raw_variants_json": packed(sorted(rec["upload_raw"])),
        "upload_dt_row_status_counts_json": packed(dict(rec["upload_counts"])),
        "content_length_ms": decimal_text(next(iter(lengths))) if length_ok else "0",
        "content_length_seconds": decimal_text(next(iter(lengths)) / 1000) if length_ok else "0",
        "content_length_usable": int(length_ok), "content_length_is_placeholder": int(not length_ok),
        "content_length_status": value_status(lengths, rec["length_counts"], bool(rec["daily_rows"])),
        "content_length_valid_values_ms_json": packed([decimal_text(x) for x in sorted(lengths)]),
        "content_length_raw_variants_json": packed(sorted(rec["length_raw"])),
        "content_length_row_status_counts_json": packed(dict(rec["length_counts"])),
    }
    reasons = []
    for field, values, present in (("category", cats, bool(rec["category_rows"])),
                                    ("upload", uploads, bool(rec["daily_rows"])),
                                    ("length", lengths, bool(rec["daily_rows"]))):
        if not present:
            reasons.append(f"{field}:source_absent")
        elif len(values) > 1:
            reasons.append(f"{field}:multiple_valid_values")
        elif not values:
            reasons.append(f"{field}:no_valid_value")
        reasons.extend(f"{field}:{state}" for state, n in rec[f"{field}_counts"].items() if state != "valid" and n)
    reasons.extend(f"tag:{state}" for state, n in rec["tag_counts"].items() if state != "valid" and n)
    for column, code in (("tag_raw_pair_conflict", "tag:cross_day_raw_pairs"),
                         ("tag_id_to_name_conflict", "tag:id_maps_to_multiple_names"),
                         ("tag_name_to_id_conflict", "tag:name_maps_to_multiple_ids"),
                         ("daily_duplicate_key_extra_rows", "daily:duplicate_video_date"),
                         ("daily_invalid_date_rows", "daily:invalid_date")):
        if result[column]:
            reasons.append(code)
    result["attribute_issue_codes_json"] = packed(reasons)
    return result


def write_table(path, rows, empty_columns=None):
    """在 path 新建 CSV，写入字典行列表 rows。非空时使用首行的键作为表头，空表使用 empty_columns 给出的列名，无返回值。"""
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]) if rows else empty_columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    """对视频属性记录列表 rows 逐项统计属性缺失、冲突等情况，返回各项视频数、视频总数和比例。空列表的比例为 None。"""
    selected = {
        "category_unavailable": lambda r: not r["category_usable"],
        "category_conflict": lambda r: r["category_status"] == "conflict",
        "category_parse_failed": lambda r: json.loads(r["category_row_status_counts_json"]).get("parse_failed", 0) > 0,
        "category_multilabel": lambda r: len(json.loads(r["category_ids_json"])) > 1,
        "tag_raw_pair_conflict": lambda r: r["tag_raw_pair_conflict"],
        "tag_complete_pair_conflict": lambda r: r["tag_complete_pair_conflict"],
        "tag_id_name_mapping_conflict": lambda r: r["tag_id_to_name_conflict"] or r["tag_name_to_id_conflict"],
        "tag_missing_name_or_id_rows": lambda r: sum(n for s, n in json.loads(r["tag_row_status_counts_json"]).items() if s != "valid") > 0,
        "upload_unavailable": lambda r: not r["upload_dt_usable"],
        "upload_conflict": lambda r: r["upload_dt_status"] == "conflict",
        "upload_missing_rows": lambda r: json.loads(r["upload_dt_row_status_counts_json"]).get("missing", 0) > 0,
        "upload_invalid_rows": lambda r: json.loads(r["upload_dt_row_status_counts_json"]).get("invalid", 0) > 0,
        "length_unavailable": lambda r: not r["content_length_usable"],
        "length_conflict": lambda r: r["content_length_status"] == "conflict",
        "length_missing_rows": lambda r: json.loads(r["content_length_row_status_counts_json"]).get("missing", 0) > 0,
        "daily_source_absent": lambda r: r["daily_source"] == "absent",
        "category_source_absent": lambda r: r["category_source"] == "absent",
    }
    result = {}
    for name, test in selected.items():
        count = sum(bool(test(r)) for r in rows)
        result[name] = {"videos": count, "denominator_videos": len(rows),
                        "fraction": count / len(rows) if rows else None}
    return result


def build(category_path, daily_path, train_path, output, expected_training=None):
    """生成来源属性表、训练视频属性表、标签映射和问题明细，返回来源计数、训练关联结果与属性质量统计。

    category_path、daily_path 和 train_path 分别为类别表、视频日表和训练交互 CSV 路径，output 为已有输出目录。
    可选的 expected_training 给出预期训练记录数与视频数，用于核对逐条查找后的范围。
    """
    videos, counts, mapping, id_names, name_ids = collect_sources(category_path, daily_path)
    attributes = {key: video_record(key, rec, id_names, name_ids) for key, rec in videos.items()}
    # Complete the source dimension before reading training interactions.
    source_rows = [attributes[key] for key in sorted(attributes, key=int)]
    require(bool(source_rows), "属性源没有视频")
    write_table(output / "video_attributes_all.csv", source_rows)
    write_table(output / "content_tag_mapping.csv", mapping,
                ["video_tag_id", "video_tag_name", "daily_rows", "video_count", "names_for_id", "ids_for_name"])
    train_counts = Counter()
    before_count = after_count = 0
    absent_videos = set()
    for _, row in csv_rows(train_path, ("video_id_normalized",)):
        key = video_id(row["video_id_normalized"])
        before_count += 1
        if key not in attributes:
            absent_videos.add(key)
            attributes[key] = video_record(key, new_video(), id_names, name_ids)
        require(attributes[key]["video_id"] == key, "视频属性定位错误")
        after_count += 1
        train_counts[key] += 1
        if before_count % 1_000_000 == 0:
            print(f"training attribute lookup: {before_count:,} records", flush=True)
    train_rows = [{**attributes[key], "training_record_count": train_counts[key]}
                  for key in sorted(train_counts, key=int)]
    require(before_count == after_count == sum(train_counts.values()), "关联前后记录量改变")
    require(len(train_rows) == len({r["video_id"] for r in train_rows}), "训练视频属性键不唯一")
    if expected_training:
        require(before_count == expected_training["records"], "训练记录量与锁定范围不符")
        require(len(train_rows) == expected_training["videos"], "训练视频量与锁定范围不符")
    write_table(output / "training_video_attributes.csv", train_rows, [*source_rows[0], "training_record_count"])
    issues = [{"video_id": key, "in_training": int(key in train_counts), "issue": issue,
               "category_source_rows_json": attributes[key]["category_source_rows_json"],
               "daily_source_rows_json": attributes[key]["daily_source_rows_json"]}
              for key in sorted(attributes, key=int)
              for issue in json.loads(attributes[key]["attribute_issue_codes_json"])]
    write_table(output / "attribute_issues.csv", issues,
                ["video_id", "in_training", "issue", "category_source_rows_json", "daily_source_rows_json"])
    return {
        "source_counts": dict(counts), "source_videos": len(source_rows), "source_key_unique": True,
        "daily_duplicate_key_extra_rows": sum(r["daily_duplicate_key_extra_rows"] for r in source_rows),
        "daily_invalid_date_rows": sum(r["daily_invalid_date_rows"] for r in source_rows),
        "training_join": {"method": "one attribute dictionary lookup per streamed training record",
                          "records_before": before_count, "records_after": after_count,
                          "training_videos": len(train_rows), "attribute_rows": len(train_rows),
                          "one_row_per_training_video": True,
                          "videos_absent_from_both_sources": sorted(absent_videos, key=int),
                          "interaction_file_rewritten": False},
        "rates_denominator": "训练视频集合；尚未正式冻结视频库，不登记为正式动作数M",
        "training_video_quality": summarize(train_rows), "source_video_quality": summarize(source_rows),
        "tag_mapping": {"observed_complete_pairs": len(mapping),
                        "ids_with_multiple_names": sum(len(v) > 1 for v in id_names.values()),
                        "names_with_multiple_ids": sum(len(v) > 1 for v in name_ids.values()),
                        "use": "仅来源追溯和冲突核查；不解释为feat中文名称，不输入本轮模型"},
        "fixed_attribute_assumptions": {
            "category": "已确认固定类别假设；多标签去重，同视频不同有效集合不任取",
            "length": "日表唯一有效正长度固定使用；缺失或冲突0占位+不可用，不主表补填",
            "upload_dt": "唯一有效日期仅用于后续候选过滤，不补造具体时刻",
            "content_tag": "跨日检查后仅保留追溯，不额外假设固定或新增模型输入",
            "limits": "观察期内一致不证明历史真实时点或观察期外不变；日行为汇总不入状态"},
        "issues_rows": len(issues), "formal_library_frozen": False, "formal_action_count": None,
    }


def main():
    """从命令行读取配置路径和运行编号，核验上游输入并在新目录生成视频属性表、快照及运行记录，打印结果，无返回值。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "video_attributes_config.json")
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    require(re.fullmatch(r"v2-video-attributes-[A-Za-z0-9_-]{1,70}", args.run_id), "run-id格式不符")
    output = ROOT / "第二阶段/预处理数据" / args.run_id
    require(not output.exists(), f"拒绝覆盖已有运行: {output}")
    config = load_json(args.config)
    upstream = ROOT / "第二阶段/预处理数据" / config["upstream_run_id"]
    audit_path = ROOT / config["upstream_audit"]
    audit = load_json(audit_path)
    require(audit["status"] == "PASS" and audit["standalone_v2_run"] == config["upstream_run_id"], "上游独立核对不符")
    stages = {}
    for name in ("clean", "frequency", "check"):
        path = upstream / f"{name}.stage.json"
        stages[name] = fingerprint(path)
        record = load_json(path)
        require(stages[name]["sha256"] == audit["stages"][name]["record_sha256"], "上游阶段指纹改变")
        require(record["status"] == "PASS" and record["run_id"] == config["upstream_run_id"]
                and record["rule_version"] == config["preprocessing_rule_version"], "上游运行/规则版本不一致")
    inputs = {}
    for key, declared in config["inputs"].items():
        inputs[key] = fingerprint(ROOT / declared["path"])
        require(inputs[key]["sha256"] == declared["sha256"], f"输入指纹不符: {key}")
    require(load_json(inputs["rule"]["path"])["rule_version"] == config["preprocessing_rule_version"], "规则快照版本不符")
    output.mkdir()
    saved = output / "snapshots"
    saved.mkdir()
    source_code = [Path(__file__).resolve(), HERE / "common.py", HERE / "视频属性字段说明.md",
                   HERE / "tests/test_video_attributes.py"]
    for path in source_code:
        shutil.copyfile(path, saved / path.name)
    shutil.copyfile(args.config, saved / "config.json")
    run = {"run_id": args.run_id, "upstream_run_id": config["upstream_run_id"],
           "attribute_rule_version": config["attribute_rule_version"],
           "preprocessing_rule_version": config["preprocessing_rule_version"],
           "started_at_beijing": now(), "inputs": inputs, "upstream_stage_records": stages,
           "upstream_audit": fingerprint(audit_path), "config": fingerprint(args.config),
           "code_and_dictionary": [fingerprint(p) for p in source_code],
           "code_commit": None, "code_version_basis": "运行前源码/配置/字段说明快照及SHA；工作区有既存未提交改动",
           "python": sys.version, "git_committed_by_this_task": False}
    write_json(output / "started.json", run)
    result = build(inputs["category"]["path"], inputs["daily"]["path"],
                   inputs["filtered_train"]["path"], output, config["expected_training"])
    for key, item in inputs.items():
        current = Path(item["path"]).stat()
        require((current.st_size, current.st_mtime_ns) == (item["size_bytes"], item["mtime_ns"]), f"输入运行中变化: {key}")
    for item in run["code_and_dictionary"] + [run["config"]]:
        require(fingerprint(item["path"])["sha256"] == item["sha256"], "运行中代码/配置/字段说明变化")
    run.update(status="PASS", finished_at_beijing=now(), result=result,
               outputs=[fingerprint(p) for p in sorted(output.glob("*.csv"))])
    write_json(output / "run.json", run)
    print(packed({"status": "PASS", "run_id": args.run_id, "result": result}), flush=True)


if __name__ == "__main__":
    main()
