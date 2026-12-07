"""Inventory existing local semantic-vector evidence without generating vectors."""
import argparse
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[3]
VECTOR_EXTENSIONS = {".npy", ".npz", ".pt", ".pth", ".ckpt", ".safetensors", ".onnx",
                     ".h5", ".hdf5", ".pkl", ".pickle", ".parquet", ".bin", ".vec",
                     ".vectors", ".feather", ".arrow", ".fvecs"}
KEYWORDS = re.compile(r"semantic|embed|vector|语义|向量", re.I)
CONCLUSION = "来源未明确，首版暂不输入；语义表征仍为未解决项。"


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


def fingerprint(path):
    path = Path(path)
    before = path.stat()
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError(f"File changed during fingerprint: {path}")
    return {"path": path.resolve().as_posix(), "sha256": digest,
            "size_bytes": after.st_size, "mtime_ns": after.st_mtime_ns}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path,
                        default=ROOT / "第二阶段/统计依据/语义表征向量来源核查_2026-12-06.json")
    args = parser.parse_args()
    if args.evidence.exists():
        raise FileExistsError(f"Refusing to overwrite evidence: {args.evidence}")
    started = now()
    names = sorted(subprocess.check_output(["rg", "--files", "-uu", "-g", "!.git/**"],
                                          cwd=ROOT, encoding="utf-8").splitlines())
    paths = [ROOT / name for name in names]
    header_count, headers_by_path, header_hits, header_errors = 0, {}, [], []
    apple_metadata, empty_csv = [], []
    for path in paths:
        if path.suffix.lower() not in {".csv", ".tsv"}:
            continue
        relative = path.relative_to(ROOT).as_posix()
        with path.open("rb") as stream:
            magic = stream.read(4)
        if "__MACOSX" in path.parts and path.name.startswith("._") and magic == b"\x00\x05\x16\x07":
            apple_metadata.append(relative)
            continue
        if path.stat().st_size == 0:
            empty_csv.append(relative)
            continue
        try:
            with path.open(encoding="utf-8-sig", newline="") as stream:
                header = next(csv.reader(stream, delimiter="\t" if path.suffix.lower() == ".tsv" else ",", strict=True))
            header_count += 1
            headers_by_path[relative] = header
            matching = [column for column in header if KEYWORDS.search(column)]
            if matching:
                header_hits.append({"path": relative, "matching_columns": matching})
        except (UnicodeError, csv.Error, StopIteration) as error:
            header_errors.append({"path": relative, "error": repr(error)})
    if header_errors:
        raise ValueError(f"Unresolved header inspection errors: {header_errors}")
    cache_dir = ROOT / "tmp/full_split_audit_2026-11-30"
    stats_path = cache_dir / "stats.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    cache_definitions = {Path(item["path"]).resolve(): (field, item) for field, item in stats["cache"].items()}
    binaries = []
    for path in paths:
        if path.suffix.lower() not in VECTOR_EXTENSIONS:
            continue
        entry = fingerprint(path)
        if path.resolve() in cache_definitions:
            field, declared = cache_definitions[path.resolve()]
            if entry["size_bytes"] != declared["byte_size"] or entry["size_bytes"] != stats["data_rows"] * 8:
                raise ValueError(f"Scalar cache size does not match declaration: {path}")
            entry.update(classification="original_interaction_scalar_cache_not_semantic",
                         source_field=field, dtype=declared["dtype"], shape=declared["shape"],
                         mapping=declared["order"], semantic_vector_dimension=None,
                         explanation="每原交互一项ID或时间标量；不是每视频多维内容向量",
                         evidence=["tmp/full_split_audit_2026-11-30/full_split_audit.py:67",
                                   "tmp/full_split_audit_2026-11-30/full_split_audit.py:98",
                                   "tmp/full_split_audit_2026-11-30/full_split_audit.py:108-110"])
        else:
            entry.update(classification="unresolved_binary_candidate_not_accepted_as_semantic")
        binaries.append(entry)
    archives = []
    for path in paths:
        if path.suffix.lower() != ".zip":
            continue
        with zipfile.ZipFile(path) as archive:
            members = [{"name": item.filename, "size_bytes": item.file_size, "crc32": item.CRC}
                       for item in archive.infolist()]
        archives.append({**fingerprint(path), "inspection": "central_directory_only_no_extraction",
                         "members": members})
    data = ROOT / "dataset/dataset/data"
    raw_tables = []
    for path in sorted(data.glob("*.csv")):
        relative = path.relative_to(ROOT).as_posix()
        raw_tables.append({**fingerprint(path), "columns": headers_by_path[relative],
                           "column_count": len(headers_by_path[relative])})
    source_paths = [
        "dataset/dataset/loaddata.py", "第二阶段/统计依据/字段说明登记_2026-12-05.json",
        "第二阶段/数据处理/已确认处理规则_2026-12-06.json",
        "第二阶段/统计依据/视频属性与训练关联独立核对_2026-12-06.json",
        "第二阶段/数据处理/视频属性字段说明.md",
        "第一阶段/动作初步方案_2026-11-29.md", "第一阶段/状态初步方案_2026-11-29.md",
        "第一阶段/项目详细技术方案_2026-11-30.md",
        "tmp/full_split_audit_2026-11-30/full_split_audit.py",
        "tmp/full_split_audit_2026-11-30/stats.json",
    ]
    implementation_hits = []
    for path in sorted((ROOT / "第二阶段/数据处理").glob("*.py")):
        for line_no, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
            if re.search(r"\bimport torch\b|\bfrom torch\b|nn\.Embedding\b|embedding_dim|semantic_vector", line):
                implementation_hits.append({"path": path.relative_to(ROOT).as_posix(), "line": line_no, "text": line})
    result = {
        "status": "AUDIT_COMPLETED_SEMANTIC_SOURCE_UNRESOLVED",
        "started_at_beijing": started, "finished_at_beijing": now(),
        "conclusion": CONCLUSION, "semantic_feature_completed": False,
        "first_version_uses_precomputed_semantic_vector": False,
        "scope": {
            "root": ROOT.as_posix(), "file_inventory_command": "rg --files -uu -g !.git/**",
            "inventoried_files_before_evidence_write": len(paths),
            "inventory_relative_names_sha256": hashlib.sha256("\n".join(names).encode()).hexdigest(),
            "csv_tsv_headers_checked": header_count, "header_errors": header_errors,
            "appledouble_metadata_not_csv": apple_metadata, "zero_byte_csv_not_tables": empty_csv,
            "raw_table_count": len(raw_tables), "raw_columns_total": sum(t["column_count"] for t in raw_tables),
            "archive_inspection": "ZIP目录与成员名称/大小；未解包或执行其中内容",
            "other_drives_or_remote_sources_searched": False,
        },
        "header_keyword_hits": header_hits,
        "semantic_named_files": [p.relative_to(ROOT).as_posix() for p in paths if KEYWORDS.search(p.name)],
        "binary_candidates": binaries, "zip_archives": archives, "raw_tables": raw_tables,
        "source_fingerprints": [fingerprint(ROOT / name) for name in source_paths],
        "production_embedding_implementation_keyword_hits": implementation_hits,
        "items": [
            {"item": "现成内容语义向量", "status": "UNRESOLVED_EXCLUDED_FROM_V1", "source": None,
             "generation_method": None, "dimension": None, "video_id_mapping": None,
             "historical_availability": None, "unknown_value_meaning": "未确认，不是0维或空向量",
             "evidence": ["本次文件/格式/表头盘点", "dataset/dataset/loaddata.py:12-20",
                          "第二阶段/统计依据/字段说明登记_2026-12-05.json:1130-1141"],
             "decision": CONCLUSION},
            {"item": "ID embedding（可学习ID向量）", "status": "PLANNED_NO_TRAINED_ARTIFACT_FOUND",
             "source": "后续模型训练参数设计，当前没有已核实训练产物",
             "generation_method": "拟在规定训练交集上随推荐模型训练学习；本次未实现或训练",
             "dimension": None, "dimension_status": "首次模型实现/训练前确定",
             "video_id_mapping": "拟对应正式冻结视频库及其查询索引；本次未生成embedding映射",
             "historical_availability": "仅训练拟合并在评价时冻结是既定规则；不是已完成验证",
             "is_precomputed_content_semantic_vector": False,
             "evidence": ["第一阶段/动作初步方案_2026-11-29.md:100", "第一阶段/动作初步方案_2026-11-29.md:138-140",
                          "第一阶段/项目详细技术方案_2026-11-30.md:583", "本次未发现权重文件/当前模型嵌入实现"]},
            {"item": "item_categories.feat", "status": "AVAILABLE_CATEGORICAL_ATTRIBUTE_NOT_SEMANTIC_VECTOR",
             "source": "dataset/dataset/data/item_categories.csv", "generation_method": "源类别编号列表；本项目仅解析和标签内去重",
             "dimension": None, "dimension_status": "可变长多标签列表，非已取得稠密语义向量",
             "video_id_mapping": "按源video_id；已核对每视频属性表",
             "historical_availability": "采用已确认类别固定假设，不冒称历史时点已验证",
             "evidence": ["dataset/dataset/loaddata.py:12-13", "第二阶段/数据处理/视频属性字段说明.md"]},
            {"item": "日表标签/长度/上传日期", "status": "ATTRIBUTES_OR_DIAGNOSTICS_NOT_SEMANTIC_VECTOR",
             "source": "dataset/dataset/data/item_daily_features.csv", "generation_method": "源日表属性，未调用内容语义编码模型",
             "dimension": None, "video_id_mapping": "源video_id+date；单视频属性已独立整理",
             "historical_availability": "长度按固定假设，上传日用于候选，跨日标签仅追溯；不当作语义向量",
             "evidence": ["第二阶段/统计依据/视频属性与训练关联独立核对_2026-12-06.json"]},
            {"item": "onehot_feat0—17及friend_list", "status": "USER_FIELDS_NOT_VIDEO_SEMANTIC_VECTOR",
             "source": ["dataset/dataset/data/user_features.csv", "dataset/dataset/data/social_network.csv"],
             "generation_method": "现有匿名用户属性位置编码/用户关系列表，非本项目生成的内容嵌入",
             "dimension": None, "dimension_status": "18个用户编码字段不代表18维视频语义向量",
             "video_id_mapping": "对应user_id，不是video_id",
             "historical_availability": "画像历史快照未确认；本轮首版暂不输入",
             "evidence": ["dataset/dataset/loaddata.py:8-17", "第二阶段/统计依据/字段说明登记_2026-12-05.json"]},
            {"item": "三份int64/float64二进制缓存", "status": "INTERACTION_SCALAR_CACHES_NOT_SEMANTIC_VECTOR",
             "source": "tmp/full_split_audit_2026-11-30", "generation_method": "原主表逐行ID/时间标量缓存",
             "dimension": None, "dimension_status": "每文件一维12530806项数组，不是每视频的语义维数",
             "video_id_mapping": "原CSV记录顺序，不是video_id到多维向量映射",
             "historical_availability": "不适用内容向量可用性",
             "evidence": ["tmp/full_split_audit_2026-11-30/stats.json:163-190",
                          "tmp/full_split_audit_2026-11-30/full_split_audit.py:67-110"]},
        ],
        "completion_states": {"local_source_audit_completed": True, "semantic_representation_resolved": False,
                              "semantic_vector_generated_or_trained_in_this_task": False,
                              "placeholder_interface_counts_as_semantic_completion": False,
                              "git_committed_by_this_task": False},
        "limits": ["表头关键词和文件格式检索不是任意文件内容的完备语义识别；结论限定于已盘点本地材料与说明",
                   "CSV/TSV只读取表头，不声称重新全量核对所有数值；源文件SHA为本次实际计算",
                   "缓存依据生成脚本/形状/大小与当前指纹分类，本次不再逐值对齐原主表",
                   "ZIP只读成员目录，不代表解压核验每个成员；未搜索外部磁盘或远端文件",
                   "未加载不可信pickle或执行数据加载脚本，未新增多模态提取任务"],
        "audit_code": fingerprint(Path(__file__)), "code_commit": None,
    }
    result["finished_at_beijing"] = now()
    with args.evidence.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"status": result["status"], "headers_checked": header_count,
                      "binary_candidates": len(binaries), "header_keyword_hits": header_hits,
                      "implementation_hits": implementation_hits, "conclusion": CONCLUSION,
                      "evidence": args.evidence.as_posix()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
