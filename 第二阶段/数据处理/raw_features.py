"""第二阶段数据处理模块的下游特征生成环节。基于本轮原始 CSV 和核心处理结果，生成视频属性、冻结视频库、候选覆盖、用户特征及第 5 天的会话与资格记录。"""
from __future__ import annotations

from bisect import bisect_left
from collections import Counter
import csv
from itertools import accumulate
from pathlib import Path

from common import fingerprint, load_json, now, require, write_json
from candidates import CandidatePool
from schema import PARTITIONS
import candidate_coverage
import day5_completion
import full_candidates
import user_features
import video_attributes
import video_library


RULE_VERSION = "raw_chain_features_v1_2026-12-07"
FEATURE_PARAMETERS = {
    "rule_version": "user_features_v1_2026-12-07",
    "history_limit": 10,
    "preference_window_seconds": 432000,
    "session_gap_seconds": 3600,
    "decimal_precision": 80,
    "preference_comparison_tolerance": 1e-12,
    "feedback_visibility": "approved sequential-interaction project assumption; not verified collection semantics",
}


def _inside(path, parent):
    """解析待检查路径 path 和目录 parent，返回 path 是否等于 parent 或位于其中。"""
    return Path(path).resolve().is_relative_to(Path(parent).resolve())


def _rows(path):
    """从输入 CSV 文件路径 path 逐行产出字典，每个字典对应一条数据记录，键为 CSV 表头中的列名。"""
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream, strict=True)


def history_threshold(path, expected_total):
    """从 path 指定的训练历史条数 h 分布表计算稀疏阈值。

    expected_total 是低频筛选前训练位置总数，用于核对分布。返回正 h 按位置计数的第 1 百分位数（最近秩法）、秩及相关位置数。
    """
    counts = []
    previous = -1
    for row in _rows(path):
        h, n = int(row["h"]), int(row["positions"])
        require(h > previous and h >= 0 and n >= 0, "训练h分布必须唯一递增且非负")
        previous = h
        counts.append((h, n))
    require(sum(n for _, n in counts) == expected_total, "训练h分布与筛选前训练分母不符")
    positive = [(h, n) for h, n in counts if h >= 1 and n > 0]
    cumulative = list(accumulate(n for _, n in positive))
    require(bool(cumulative), "训练正h为空，无法冻结P1稀疏阈值；请核查输入范围")
    rank = (cumulative[-1] + 99) // 100
    idx = bisect_left(cumulative, rank)
    return {"h_sparse": positive[idx][0], "positive_h_percentile": 1,
            "method": "nearest_rank", "rank": rank,
            "training_h_denominator": expected_total,
            "positive_h_denominator": cumulative[-1],
            "zero_h_positions": sum(n for h, n in counts if h == 0),
            "sparse_positions_in_training": cumulative[idx],
            "distribution_scope": "retained representative interactions in the prefilter training-user/time intersection"}


def build(raw_dir, out, config, core_dir, inputs):
    """依次生成视频属性、冻结编码、候选、覆盖统计、用户特征和第 5 天结果。

    raw_dir 为原始 CSV 目录，out 为本轮输出根目录，core_dir 为其中已通过核查的核心阶段目录。
    config 提供时间切点和可选的稀疏阈值验收值。inputs 按名称提供原始表、目标和用户登记表的路径及可选指纹。
    返回含各阶段运行记录、训练历史稀疏阈值、原目标分母和数据缺项的字典。
    """
    raw_dir, out, core = Path(raw_dir).resolve(), Path(out).resolve(), Path(core_dir).resolve()
    require(out.is_dir() and core.is_dir() and _inside(core, out), "新核心数据必须位于本轮输出目录")
    folders = {name: out / name for name in ("attributes", "library", "candidates", "coverage", "features", "day5")}
    require(not any(path.exists() for path in folders.values()), "下游输出目录已存在，拒绝覆盖")
    require("T1" in config and "T2" in config, "缺少本轮时间边界")
    cache = {}

    def bound(path, declared=None):
        """返回 path 对应文件的指纹，按文件大小与修改时间复用缓存。declared 如提供 SHA-256，则先核对其与当前指纹一致。"""
        path = Path(path).resolve()
        stat = path.stat()
        old = cache.get(path)
        if old is None or (old["size_bytes"], old["mtime_ns"]) != (stat.st_size, stat.st_mtime_ns):
            old = cache[path] = fingerprint(path)
        if declared is not None and declared.get("sha256"):
            require(old["sha256"] == declared["sha256"], f"输入指纹不符: {path}")
        return old

    sources = {}
    for key, default in (("raw", "big_matrix.csv"), ("category", "item_categories.csv"), ("daily", "item_daily_features.csv")):
        ref = inputs.get(key, {"path": raw_dir / default})
        require(_inside(ref["path"], raw_dir), f"源输入不在指定原始数据目录: {key}")
        sources[key] = bound(ref["path"], ref)
    registries = {}
    for key, default in (("targets", "targets.csv"), ("fixed_users", "fixed_users.csv"), ("no_target_users", "no_target_users.csv")):
        ref = inputs.get(key, {"path": core / default})
        require(_inside(ref["path"], out), f"登记必须由本轮生成，不能引用历史目录: {key}")
        registries[key] = bound(ref["path"], ref)
    stages = {}
    for name in ("clean", "history", "frequency", "split"):
        stage = load_json(core / (name + ".stage.json"))
        require(stage["status"] == "PASS", f"本轮核心阶段未通过: {name}")
        stages[name] = stage["result"]
        for ref in stage.get("outputs", []):
            require(_inside(ref["path"], core), f"核心阶段输出引用了历史工件: {ref['path']}")
    history, frequency, split = (stages[name] for name in ("history", "frequency", "split"))
    denominators = {p: history["original_targets"][p] for p in PARTITIONS}
    fixed = Counter(row["fixed_user_group"] for row in _rows(registries["fixed_users"]["path"]))
    no_target = Counter(row["fixed_user_group"] for row in _rows(registries["no_target_users"]["path"]))
    require({p: fixed[p] for p in PARTITIONS} == split["fixed_users"], "本轮固定用户分母不符")
    require({p: no_target[p] for p in PARTITIONS} == split["no_target_users"], "本轮无目标用户分母不符")
    require(denominators == split["original_targets"], "本轮原目标分母不符")
    threshold = history_threshold(core / "training_h_distribution.csv", frequency["train_records"])
    if config.get("expected_h_sparse") is not None:
        require(threshold["h_sparse"] == config["expected_h_sparse"], "本轮P1阈值与明确指定的验收值不符")
    declared_core = {Path(ref["path"]).name: ref for name in ("clean", "history", "frequency")
                     for ref in load_json(core / (name + ".stage.json")).get("outputs", [])}
    core_inputs = {name: bound(core / name, declared_core.get(name)) for name in
                   ("filtered_train.csv", "quality.csv", "trace.csv", "history_members.csv", "target_h.csv", "training_fates.csv")}
    records = {}

    def run_stage(name, function, dependencies, parameters=None):
        """运行名为 name 的阶段，将新建的阶段目录传给处理函数 function。

        dependencies 是输入文件的指纹记录，parameters 是可选的运行参数。保存阶段摘要与运行记录，返回 function 的处理结果。
        """
        folder = folders[name]
        folder.mkdir()
        started = now()
        print(f"raw chain: starting {name}", flush=True)
        result = function(folder)
        if not (folder / "summary.json").exists():
            write_json(folder / "summary.json", result)
        outputs = [bound(path) for path in sorted(folder.iterdir()) if path.is_file()]
        record = {"stage": name, "status": "PASS", "rule_version": RULE_VERSION,
                  "started_at_beijing": started, "finished_at_beijing": now(),
                  "inputs": dependencies, "parameters": parameters or {}, "outputs": outputs, "result": result}
        write_json(folder / "run.json", record)
        records[name] = record
        return result

    expected_training = {"records": frequency["filtered_records"], "videos": frequency["filtered_videos"]}
    run_stage("attributes", lambda folder: video_attributes.build(
        sources["category"]["path"], sources["daily"]["path"], core_inputs["filtered_train.csv"]["path"], folder, expected_training),
        {**sources, "filtered_train": core_inputs["filtered_train.csv"]})
    attr_path = folders["attributes"] / "training_video_attributes.csv"
    library_inputs = {"filtered_train": core_inputs["filtered_train.csv"], "attributes": bound(attr_path)}

    def build_library(folder):
        """在输出目录 folder 中用已筛选的训练记录和视频属性构建视频库，写入冻结清单，返回建库统计。"""
        result = video_library.build(core_inputs["filtered_train.csv"]["path"], attr_path, folder, expected_training)
        manifest = {"frozen": True, "library_id": out.name + "-library", "M": result["M"],
                    "data_outputs": [bound(folder / name) for name in video_library.DATA_FILES],
                    "input_fingerprints": library_inputs,
                    "known_category_ids": list(video_library.KNOWN_CATEGORIES), "category_unknown_position": 31,
                    "policies": {"member_source": "filtered_train.csv only", "evaluation_adds_members": False,
                                 "evaluation_renumbers": False, "session_filter_shrinks_library": False}}
        write_json(folder / "library_manifest.json", manifest)
        return result

    run_stage("library", build_library, library_inputs)
    library_manifest = load_json(folders["library"] / "library_manifest.json")
    library = video_library.FrozenVideoLibrary(folders["library"])
    all_attrs = folders["attributes"] / "video_attributes_all.csv"
    attributes = {row["video_id"]: row for row in _rows(all_attrs)}
    pool = CandidatePool(library.rows, attributes, library_manifest["library_id"])
    candidate_result = run_stage("candidates", lambda folder: full_candidates.build_positions(
        sources["raw"]["path"], registries["targets"]["path"], core_inputs["trace.csv"]["path"], pool, folder,
        {"raw_records": history["original_rows"], "partitions": denominators}),
        {"raw": sources["raw"], "targets": registries["targets"], "trace": core_inputs["trace.csv"],
         "library_manifest": bound(folders["library"] / "library_manifest.json"), "all_attributes": bound(all_attrs)})
    candidate_path = folders["candidates"] / "target_candidates.csv"
    run_stage("coverage", lambda folder: candidate_coverage.build(
        registries["targets"]["path"], candidate_path, folder, denominators),
        {"targets": registries["targets"], "candidates": bound(candidate_path)})
    feature_config = {**FEATURE_PARAMETERS, "expected_original_rows": history["original_rows"],
                      "expected_history_members": history["history_members"], "expected_original_targets": denominators}
    bounds = user_features.trace_bounds(core_inputs["trace.csv"]["path"])
    require(bounds["records"] == history["original_rows"], "trace与本轮核心总分母不符")
    feature_inputs = {**core_inputs, "video_attributes_all.csv": bound(all_attrs)}
    run_stage("features", lambda folder: user_features.generate(feature_config, feature_inputs, library, folder, bounds),
              {**feature_inputs, "library_manifest": bound(folders["library"] / "library_manifest.json")}, feature_config)
    day5_config = {"rule_version": "day5_completion_v1_2026-12-07", "T1": config["T1"], "T2": config["T2"],
                   "session_gap_seconds": 3600, "h_sparse": threshold["h_sparse"],
                   "expected_trace_positions": history["original_rows"], "expected_history_events": history["history_members"],
                   "expected_fate_records": frequency["train_records"], "expected_original_targets": denominators,
                   "expected_fixed_users": {p: fixed[p] for p in PARTITIONS},
                   "expected_no_target_users": {p: no_target[p] for p in PARTITIONS}}
    day5_inputs = {"trace": core_inputs["trace.csv"], "target_h": core_inputs["target_h.csv"],
                   "fates": core_inputs["training_fates.csv"], **registries,
                   "features": bound(folders["features"] / "target_features.csv.gz"),
                   "events": bound(folders["features"] / "history_events.csv.gz"), "candidates": bound(candidate_path),
                   "candidate_run": bound(folders["candidates"] / "run.json")}

    def complete_day5(folder):
        """在 folder 中生成第 5 天结果，核对上游分母和各分区候选合法位置数后返回阶段统计。"""
        result = day5_completion.generate(day5_config, day5_inputs, folder)
        day5_completion.check_upstream_denominators(day5_inputs, result, folder)
        require(all(result["by_partition"][p]["candidate_legal_positions"] == candidate_result["partitions"][p]["candidate_legal"]
                    for p in PARTITIONS), "原候选合法分子改变")
        return result

    run_stage("day5", complete_day5, day5_inputs, day5_config)
    write_json(out / "history_threshold.json", {**threshold, "distribution_file": bound(core / "training_h_distribution.csv")})
    return {"status": "PASS", "rule_version": RULE_VERSION, "h_sparse": threshold,
            "original_targets": denominators, "stages": records,
            "gaps": {"semantic_vectors": "source/method/dimension and historical availability not established; not model inputs",
                     "static_profiles": "historical snapshots/effective times unavailable; not model inputs",
                     "personal_interaction_rate": "personal event labels and matched denominator absent",
                     "real_app_dwell": "app entry/exit or foreground/background events absent"}}
