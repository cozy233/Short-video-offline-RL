"""第二阶段数据处理模块的视频库冻结环节。以低频过滤后的训练视频确定库成员，建立动作索引、查询索引和类别编码，并提供冻结后的查询接口。"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re
import shutil
from common import HERE, ROOT, fingerprint, load_json, now, require, write_json

KNOWN_CATEGORIES = tuple(range(31))
DATA_FILES = ("video_library.csv", "action_to_video.csv", "query_to_video.csv", "category_vocabulary.csv", "special_tokens.json")
LIBRARY_COLUMNS = ("video_id", "original_video_id_values_json", "action_index", "query_index", "training_record_count",
                   "category_ids_json", "category_bits_json", "category_unknown", "category_encoding_reasons_json",
                   "category_source_status", "upload_dt", "upload_dt_usable", "content_length_seconds", "content_length_usable")


def packed(value):
    """将值 value 编码成紧凑的 JSON 字符串，保留中文字符。"""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def normalize_video_id(value):
    """校验视频 ID value 为非负整数或纯数字文本，返回去除前导零的规范字符串。数值零对应的 ID 为字符串 0。"""
    if type(value) is int:
        value = str(value)
    require(isinstance(value, str) and re.fullmatch(r"[0-9]+", value) is not None, f"非法视频ID: {value!r}")
    return value.lstrip("0") or "0"


def encode_categories(text, available=True):
    """将标签列表的 JSON 文本 text 编码为 32 位类别向量，available 表示类别字段是否可用。

    返回二元向量元组和原因代码元组。前 31 位对应已知类别，末位标记未知或不可用类别。
    """
    bits, reasons = [0] * 32, set()
    if not available:
        return tuple([0] * 31 + [1]), ("category_unavailable",)
    try:
        labels = json.loads(text)
    except (ValueError, TypeError):
        labels = None
    if not isinstance(labels, list):
        return tuple([0] * 31 + [1]), ("category_parse_failed",)
    if not labels:
        return tuple([0] * 31 + [1]), ("category_empty",)
    for label in labels:
        if type(label) is int and label in KNOWN_CATEGORIES:
            bits[label] = 1
        else:
            bits[31] = 1
            reasons.add("category_unknown_label" if type(label) is int else "category_invalid_label")
    return tuple(bits), tuple(sorted(reasons))


def table(path):
    """读取路径 path 的 CSV，校验表头和列数，逐行产出以 CSV 列名为键、单元格文本为值的字典。"""
    with Path(path).open(encoding="utf-8-sig", newline="", buffering=1024 * 1024) as stream:
        reader = csv.DictReader(stream, strict=True)
        require(reader.fieldnames and len(reader.fieldnames) == len(set(reader.fieldnames)), "属性表头异常")
        for row in reader:
            require(None not in row and all(v is not None for v in row.values()), "属性CSV列数异常")
            yield row


def scan_training(path):
    """读取训练交互 CSV 路径 path，核对原始与规范视频 ID。返回按规范 ID 统计的训练记录数，以及每个规范 ID 对应的原始文本集合。"""
    counts, originals = Counter(), defaultdict(set)
    with Path(path).open(encoding="utf-8-sig", newline="", buffering=1024 * 1024) as stream:
        reader = csv.reader(stream, strict=True)
        columns = next(reader)
        require(len(columns) == len(set(columns)), "训练表头重复")
        raw, normalized = columns.index("video_id"), columns.index("video_id_normalized")
        for position, row in enumerate(reader, 1):
            require(len(row) == len(columns), f"训练CSV列数异常: {position}")
            key = normalize_video_id(row[raw])
            require(key == normalize_video_id(row[normalized]), f"原ID与规范ID不一致: {position}")
            counts[key] += 1
            originals[key].add(row[raw])
            if position % 1_000_000 == 0:
                print(f"library training scan: {position:,} records", flush=True)
    require(bool(counts), "训练输入无视频，拒绝冻结空库")
    return counts, originals


def write_table(path, columns, rows):
    """在路径 path 新建 CSV，将列名序列 columns 写作表头，再写入按列排列的记录 rows，无返回值。"""
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)


def special_tokens(M):
    """以正式视频数 M 构造特殊符号字典，返回动作及查询数量、PAD 和 UNK 的查询索引、空动作映射和类别编码。"""
    return {"M": M, "action_count": M, "query_count": M + 2,
            "PAD": {"query_index": 0, "action_index": None, "video_id": None, "category_bits": [0] * 32},
            "UNK": {"query_index": M + 1, "action_index": None, "video_id": None, "category_bits": [0] * 31 + [1]}}


def build(train_path, attributes_path, output, expected=None):
    """从训练数据和属性表冻结成员与编码，写入库表、索引表、类别词表和特殊符号文件，返回库规模、索引范围和可用性统计。

    train_path 和 attributes_path 分别是训练交互 CSV 与训练视频属性 CSV 的路径，output 为已有输出目录。
    expected 可选，给出应核对的训练视频数和记录数。
    """
    output = Path(output)
    require(output.is_dir() and not any(output.glob("*.csv"))
            and not any((output / name).exists() for name in (*DATA_FILES, "library_manifest.json")),
            "输出已有编码，拒绝覆盖或按后续子集缩库")
    counts, originals = scan_training(train_path)
    attributes = {}
    for row in table(attributes_path):
        key = normalize_video_id(row["video_id"])
        require(key not in attributes, f"属性视频键重复: {key}")
        attributes[key] = row
    require(set(attributes) == set(counts), "属性与训练视频成员不一致，禁止补库/丢视频")
    require(all(int(attributes[key]["training_record_count"]) == n for key, n in counts.items()), "属性训练次数不一致")
    videos = sorted(counts, key=int)
    M, records = len(videos), sum(counts.values())
    if expected:
        require(M == expected["videos"] and records == expected["records"], "训练范围与锁定上游不同")
    rows, unknown, unavailable_length = [], 0, 0
    for j, key in enumerate(videos):
        attr = attributes[key]
        require(attr["category_usable"] in {"0", "1"}, "类别可用标记异常")
        bits, reasons = encode_categories(attr["category_ids_json"], attr["category_usable"] == "1")
        unknown += bits[31]
        unavailable_length += attr["content_length_usable"] == "0"
        rows.append((key, packed(sorted(originals[key])), j, j + 1, counts[key], attr["category_ids_json"],
                     packed(bits), bits[31], packed(reasons), attr["category_status"], attr["upload_dt"],
                     attr["upload_dt_usable"], attr["content_length_seconds"], attr["content_length_usable"]))
    write_table(output / "video_library.csv", LIBRARY_COLUMNS, rows)
    write_table(output / "action_to_video.csv", ("action_index", "video_id", "query_index"), ((j, v, j + 1) for j, v in enumerate(videos)))
    write_table(output / "query_to_video.csv", ("query_index", "token_type", "video_id", "action_index"),
                [(0, "PAD", "", "")] + [(j + 1, "VIDEO", v, j) for j, v in enumerate(videos)] + [(M + 1, "UNK", "", "")])
    write_table(output / "category_vocabulary.csv", ("category_id", "category_position", "token_type"),
                [(v, j, "KNOWN_CATEGORY") for j, v in enumerate(KNOWN_CATEGORIES)] + [("", 31, "UNKNOWN_CATEGORY")])
    write_json(output / "special_tokens.json", special_tokens(M))
    return {"M": M, "training_records": records, "query_count": M + 2, "action_min": 0, "action_max": M - 1,
            "query_video_min": 1, "query_video_max": M, "PAD_query": 0, "UNK_query": M + 1,
            "category_dimension": 32, "known_category_count": 31, "category_unknown_position": 31,
            "category_unknown_videos": unknown, "length_unavailable_videos_retained": unavailable_length,
            "original_video_id_zero_present": "0" in counts, "video_for_action_zero": videos[0],
            "membership_source": "filtered_train.csv only"}


class FrozenVideoLibrary:
    """加载并核验冻结视频库，提供已有成员、动作索引、查询索引与类别编码之间的只读查询。"""
    def __init__(self, folder):
        """从目录 folder 加载冻结清单和编码文件，核验指纹、视频顺序、连续索引、类别向量与特殊符号，初始化查询表，无返回值。"""
        self.folder = Path(folder)
        self.manifest = load_json(self.folder / "library_manifest.json")
        require(self.manifest["frozen"] is True, "视频库未冻结")
        self.M = self.manifest["M"]
        require(type(self.M) is int and self.M > 0, "冻结库M异常")
        declared = {Path(item["path"]).name: item for item in self.manifest["data_outputs"]}
        require(set(declared) == set(DATA_FILES), "冻结清单文件不完整")
        for name in DATA_FILES:
            require(fingerprint(self.folder / name)["sha256"] == declared[name]["sha256"], f"冻结文件指纹改变: {name}")
        self.rows = list(table(self.folder / "video_library.csv"))
        require(len(self.rows) == self.M, "冻结库数量不符")
        self._forward = {row["video_id"]: j for j, row in enumerate(self.rows)}
        require(len(self._forward) == self.M, "冻结库键重复")
        require([r["video_id"] for r in self.rows] == sorted(self._forward, key=int), "未按ID数值排序")
        for j, row in enumerate(self.rows):
            require(int(row["action_index"]) == j and int(row["query_index"]) == j + 1, "索引不连续")
            bits = json.loads(row["category_bits_json"])
            require(len(bits) == 32 and all(type(x) is int and x in (0, 1) for x in bits), "类别编码非32位二元向量")
        require(load_json(self.folder / "special_tokens.json") == special_tokens(self.M), "特殊符号编码不一致")

    def action_index(self, video):
        """查询视频 ID video 对应的正式动作索引。空值或库外视频返回 None。"""
        return None if video is None else self._forward.get(normalize_video_id(video))

    def query_index(self, video):
        """返回视频 ID video 的查询索引。None 对应 PAD 索引 0，库外视频对应 UNK 索引 M+1，库内视频对应动作索引加一。"""
        if video is None:
            return 0
        action = self.action_index(video)
        return self.M + 1 if action is None else action + 1

    def video_for_action(self, index):
        """将范围为 0 到 M-1 的正式动作索引 index 反查为规范视频 ID 并返回，索引无效时抛出异常。"""
        require(type(index) is int and 0 <= index < self.M, "PAD/UNK或越界索引不是正式动作")
        return self.rows[index]["video_id"]

    def query_record(self, index):
        """按查询索引 index 返回含符号类型、视频 ID 和动作索引的字典。PAD 和 UNK 的后两项为 None。"""
        require(type(index) is int and 0 <= index <= self.M + 1, "查询索引越界")
        if index in (0, self.M + 1):
            return {"token_type": "PAD" if index == 0 else "UNK", "video_id": None, "action_index": None}
        return {"token_type": "VIDEO", "video_id": self.rows[index - 1]["video_id"], "action_index": index - 1}

    def category_bits(self, video):
        """返回视频 ID video 的 32 位类别元组。None 对应全零 PAD，库外视频仅置最后一位，库内视频使用冻结表中的编码。"""
        query = self.query_index(video)
        if query == 0:
            return (0,) * 32
        if query == self.M + 1:
            return (0,) * 31 + (1,)
        return tuple(json.loads(self.rows[query - 1]["category_bits_json"]))


def main():
    """从命令行读取配置路径和运行编号，核验训练及属性来源，生成并重新加载冻结库，写入运行记录并打印摘要，无返回值。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "video_library_config.json")
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    require(re.fullmatch(r"v2-video-library-[A-Za-z0-9_-]{1,70}", args.run_id), "run-id格式异常")
    output = ROOT / "第二阶段/预处理数据" / args.run_id
    require(not output.exists(), "运行目录已存在，禁止覆盖冻结库")
    config = load_json(args.config)
    require(config["known_category_ids"] == list(KNOWN_CATEGORIES), "类别词典不符合既定31+1规则")
    upstream = ROOT / "第二阶段/预处理数据" / config["upstream_run_id"]
    audit = load_json(ROOT / config["upstream_audit"])
    stage_path = upstream / "frequency.stage.json"
    stage = load_json(stage_path)
    require(audit["status"] == "PASS" and audit["standalone_v2_run"] == config["upstream_run_id"]
            and fingerprint(stage_path)["sha256"] == audit["stages"]["frequency"]["record_sha256"], "上游训练阶段不符")
    require(stage["status"] == "PASS" and stage["run_id"] == config["upstream_run_id"]
            and stage["rule_version"] == config["preprocessing_rule_version"], "上游规则/运行不符")
    attr_path = ROOT / "第二阶段/预处理数据" / config["attribute_run_id"] / "run.json"
    attr_run, attr_audit = load_json(attr_path), load_json(ROOT / config["attribute_audit"])
    require(attr_audit["status"] == attr_run["status"] == "PASS"
            and attr_audit["production_run_id"] == attr_run["run_id"] == config["attribute_run_id"]
            and attr_run["upstream_run_id"] == config["upstream_run_id"]
            and fingerprint(attr_path)["sha256"] == attr_audit["production_run"]["sha256"], "属性运行/独立核对不符")
    inputs = {key: fingerprint(ROOT / item["path"]) for key, item in config["inputs"].items()}
    for key, item in inputs.items():
        require(item["sha256"] == config["inputs"][key]["sha256"], f"锁定输入改变: {key}")
    for key, outputs in (("filtered_train", stage["outputs"]), ("attributes", attr_run["outputs"])):
        require(any(item["sha256"] == inputs[key]["sha256"] and item["path"] == inputs[key]["path"] for item in outputs),
                f"输入不属于已核对产出: {key}")
    observed = set()
    for row in table(inputs["category_source"]["path"]):
        labels = json.loads(row["feat"])
        require(isinstance(labels, list) and all(type(x) is int for x in labels), "源类别列表异常")
        observed.update(labels)
    require(observed == set(KNOWN_CATEGORIES), "固定类别源不再是已确认31种标签")
    output.mkdir()
    snapshots = output / "snapshots"
    snapshots.mkdir()
    code_paths = [Path(__file__).resolve(), HERE / "common.py", HERE / "tests/test_video_library.py", HERE / "视频库与编码字段说明.md"]
    for path in code_paths:
        shutil.copyfile(path, snapshots / path.name)
    shutil.copyfile(args.config, snapshots / "config.json")
    run = {"run_id": args.run_id, "rule_version": config["rule_version"], "started_at_beijing": now(),
           "upstream_run_id": config["upstream_run_id"], "attribute_run_id": config["attribute_run_id"],
           "inputs": inputs, "upstream_frequency_stage": fingerprint(stage_path), "attribute_run": fingerprint(attr_path),
           "upstream_audit": fingerprint(ROOT / config["upstream_audit"]), "attribute_audit": fingerprint(ROOT / config["attribute_audit"]),
           "config": fingerprint(args.config), "code_and_dictionary": [fingerprint(p) for p in code_paths],
           "code_commit": None, "code_version_basis": "运行前代码/测试/配置/说明快照及SHA；既有脏工作区不冒称完整提交",
           "validation_test_command": "python -X utf8 -B 第二阶段/数据处理/tests/test_video_library.py",
           "git_committed_by_this_task": False}
    write_json(output / "started.json", run)
    result = build(inputs["filtered_train"]["path"], inputs["attributes"]["path"], output, config["expected_training"])
    for item in list(inputs.values()) + run["code_and_dictionary"] + [run["config"]]:
        stat = Path(item["path"]).stat()
        require((stat.st_size, stat.st_mtime_ns) == (item["size_bytes"], item["mtime_ns"]), "运行中输入/代码/配置变化")
    outputs = [fingerprint(output / name) for name in DATA_FILES]
    manifest = {"library_id": args.run_id, "frozen": True, "rule_version": config["rule_version"], "M": result["M"],
                "data_outputs": outputs, "input_fingerprints": inputs, "known_category_ids": list(KNOWN_CATEGORIES),
                "category_unknown_position": 31,
                "policies": {"member_source": "filtered_train.csv only", "evaluation_adds_members": False,
                             "evaluation_renumbers": False, "session_filter_shrinks_library": False,
                             "PAD_is_action": False, "UNK_is_action": False, "semantic_embedding_generated": False}}
    write_json(output / "library_manifest.json", manifest)
    frozen = FrozenVideoLibrary(output)
    require(frozen.M == result["M"] and frozen.action_index(None) is None and frozen.query_index(None) == 0, "冻结加载验收失败")
    run.update(status="PASS", finished_at_beijing=now(), result=result, outputs=outputs,
               frozen_manifest=fingerprint(output / "library_manifest.json"))
    write_json(output / "run.json", run)
    print(packed({"status": "PASS", "run_id": args.run_id, "result": result}), flush=True)


if __name__ == "__main__":
    main()
