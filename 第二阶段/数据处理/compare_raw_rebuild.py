"""第二阶段数据处理的重建验收环节，将四份原始 CSV 重建的产物与封存的文件指纹和业务字段指纹逐项比对。"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = Path(__file__).with_name("accepted_week2_fingerprints.json")
REFERENCE_SHA256 = "f2a95197665d04d82cd82f54a152dd9ac9caed6f07b68506c3040e5dc8a4e47f"
CURRENT_RULE_SHA256 = "1923fba4d8ab2b5307a7487bf1fda721858acbf6c0d6090b3907404566b87300"
ACCEPTED_RUN_RULE_SHA256 = "f33ce4ecafab0881638db8281ef66c428292b955a3c1ba899931b99c75d9397a"
ACCEPTED_RUN_SETTINGS_SHA256 = "32c39675981ab2c9cc8ee03401cedd2ba174b0ed7eba356f9039f93e3b00a9f0"
ACCEPTED_RUN_STARTED_SHA256 = "86e3d8c57353a93dfae1b7b4197c1e7808ad2a46ff676b36586d81a5b31a9e15"
RAW_FILES = {"raw": "big_matrix.csv", "category": "item_categories.csv",
             "daily": "item_daily_features.csv", "profile": "user_features.csv"}

DATA_FILES = {
    "core": (
        "quality.csv", "trace.csv", "merge_mapping.csv", "target_h.csv", "history_members.csv",
        "training_h_distribution.csv", "user_frequency.csv", "video_frequency.csv", "long_tail.csv",
        "training_fates.csv", "filtered_train.csv", "metrics_summary.csv", "observable_interactions.csv",
        "sequence_per_user.csv", "sequence_exact.csv", "sequence_bins.csv", "count_changes.csv",
        "distribution_changes.csv", "attribute_coverage.csv",
    ),
    "attributes": ("video_attributes_all.csv", "training_video_attributes.csv", "content_tag_mapping.csv", "attribute_issues.csv"),
    "library": ("video_library.csv", "action_to_video.csv", "query_to_video.csv", "category_vocabulary.csv"),
    "candidates": ("target_candidates.csv", "candidate_sets.csv"),
    "coverage": ("position_assessment.csv", "coverage_summary.csv", "reason_counts.csv", "reason_combinations.csv", "reason_pairs.csv"),
    "features": ("history_events.csv.gz", "target_features.csv.gz"),
    "day5": ("positions.csv.gz", "sessions.csv.gz", "training_positions.csv.gz", "users.csv"),
}


def now():
    """返回带 UTC+08:00 时区偏移的当前北京时间字符串。"""
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


def load(path):
    """从路径 path 读取 UTF-8 JSON 文件，返回解析后的值。"""
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def resolved(path):
    """将登记路径 path 解析为绝对 Path，其中相对路径以项目根目录为起点。"""
    path = Path(path)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def select(value, keys):
    """从字典 value 取出 keys 指定的键及其值，返回仅含这些字段的新字典。"""
    return {key: value[key] for key in keys}


def daily_business(value):
    """从日表统计字典 value 提取并返回来源记录数、键与日期分布、字段汇总及解释限制。"""
    return select(value, ("source_records", "key_profile", "date_profile", "field_summaries", "interpretation_limits"))


def statistics_business(value):
    """从六项统计结果 value 中提取待比对的业务字段，返回含分区统计、检查项和来源指纹等信息的字典。"""
    result = select(value, ("T1", "results", "comparisons", "training_scope_selection", "checks"))
    result["daily_independent_reference"] = daily_business(value["daily_independent_reference"])
    result["source_files"] = {
        key: select(source, ("sha256", "size_bytes", "records")) for key, source in value["source_files"].items()
    }
    result["attribute_source"] = select(value["attribute_source"], ("sha256", "size_bytes"))
    return result


def library_business(value):
    """从视频库清单 value 提取冻结状态、规模、类别编码信息及成员管理规则，返回待比对的字典。"""
    result = select(value, ("frozen", "M", "known_category_ids", "category_unknown_position"))
    result["policies"] = select(value["policies"], ("member_source", "evaluation_adds_members",
                                                     "evaluation_renumbers", "session_filter_shrinks_library"))
    return result


def registry_business(value):
    """从原目标登记审计 value 提取计数、分组、核验项及两个输入的文件指纹，返回待比对的字典。

    核验项略去仅适用于历史 N2 验收记录的检查。
    """
    result = select(value, ("counts", "groups"))
    # The old CLI added this assertion after consuming its historical N2
    # acceptance record. A fresh rebuild intentionally has no such dependency.
    # Compare both actual source streams and their SHA/size identities instead.
    historical_wrapper_check = "source_and_fixed_users_match_verified_N2_hashes_sizes_counts"
    result["checks"] = {k: v for k, v in value["checks"].items() if k != historical_wrapper_check}
    result["input_identities"] = {key: select(value[key], ("sha256", "size_bytes"))
                                  for key in ("source", "fixed_users_source")}
    return result


def leaf_count(value):
    """递归计算 JSON 值 value 中的末端值个数，返回整数；空字典和空列表各计零个。"""
    if isinstance(value, dict):
        return sum(leaf_count(v) for v in value.values())
    if isinstance(value, list):
        return sum(leaf_count(v) for v in value)
    return 1


class Comparison:
    """保存一次重建比对所用的参考指纹、已核算的文件摘要，以及逐项产生的验收记录。"""
    def __init__(self, reference):
        """用封存的指纹字典 reference 初始化本次比对，建立空的记录列表和文件摘要缓存，返回 None。"""
        self.reference = reference
        self.records = []
        self.hashes = {}

    def digest(self, path):
        """计算或复用 path 指定文件的指纹，核对文件大小与修改时间，返回绝对路径、SHA-256 和字节数。"""
        path = Path(path).resolve()
        key, before = str(path), path.stat()
        if key in self.hashes:
            item, old = self.hashes[key]
            if old != (before.st_size, before.st_mtime_ns):
                raise ValueError(f"File changed after previous comparison: {path}")
            return item
        digest, count = hashlib.sha256(), 0
        with path.open("rb") as stream:
            while chunk := stream.read(8 * 1024 * 1024):
                digest.update(chunk)
                count += len(chunk)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError(f"File changed during comparison: {path}")
        item = {"path": path.as_posix(), "sha256": digest.hexdigest(), "size_bytes": count}
        self.hashes[key] = (item, (after.st_size, after.st_mtime_ns))
        return item

    def attempt(self, label, callback):
        """调用无参检查函数 callback，将结果以 label 登记并返回；检查抛出异常时记录失败状态及错误信息。"""
        try:
            item = callback()
            item["label"] = label
        except Exception as exc:
            item = {"label": label, "status": "FAIL", "error": f"{type(exc).__name__}: {exc}"}
        self.records.append(item)
        print(json.dumps({"comparison": label, "status": item["status"]}, ensure_ascii=False), flush=True)
        return item

    def binary(self, label, rebuilt):
        """按比对项名称 label 查找参考指纹，校验重建文件 rebuilt 的字节数及 SHA-256，返回本项记录。"""
        def compare():
            """计算当前重建文件的指纹，返回比对状态、方法以及参考值和实测值。"""
            baseline = self.reference["binary"][label]
            actual = self.digest(rebuilt)
            same = all(actual[key] == baseline[key] for key in ("size_bytes", "sha256"))
            return {"status": "PASS" if same else "FAIL", "method": "complete_file_sha256",
                    "accepted": baseline, "rebuilt": actual}
        return self.attempt(label, compare)

    def business(self, label, rebuilt, extract=lambda x: x):
        """读取重建 JSON 文件 rebuilt，用函数 extract 提取业务值，与 label 对应的参考指纹比对并返回记录。"""
        def compare():
            """对选中的业务值按固定 JSON 格式计算摘要并清点末端值，返回比对结果和重建文件指纹。"""
            value = extract(load(rebuilt))
            encoded = json.dumps(value, ensure_ascii=False, sort_keys=True,
                                 separators=(",", ":"), allow_nan=False).encode()
            observed = {"sha256": hashlib.sha256(encoded).hexdigest(), "leaf_count": leaf_count(value)}
            expected = self.reference["business"][label]
            return {"status": "PASS" if observed == expected else "FAIL",
                    "method": "all_selected_json_business_fields", "accepted": expected,
                    "business": observed, "rebuilt": self.digest(rebuilt)}
        return self.attempt(label, compare)


def configuration_binding(review, output, config, completed):
    """核对同一次重建的规则指纹、配置文件指纹和运行设置能否相互对应。

    review 提供文件指纹计算，output 是重建根目录，config 和 completed 分别是已读入的核心配置和完成记录。
    返回通过或失败状态、核验方法、配置与规则摘要，以及完成记录中的状态。
    """
    config_hash = review.digest(output / "core_config.json")["sha256"]
    rule_hash = review.digest(output / "core/snapshots/rule.json")["sha256"]
    started = load(output / "started.json")
    core = load(output / "core/run.json")
    bindings = (started["rule_sha256"], config["inputs"]["rule"]["sha256"], core["rule"]["sha256"])
    settings = select(config, ("T1", "T2", "rule_version", "training"))
    current = rule_hash == CURRENT_RULE_SHA256
    accepted = (rule_hash == ACCEPTED_RUN_RULE_SHA256 and config_hash == ACCEPTED_RUN_SETTINGS_SHA256
                and review.digest(output / "started.json")["sha256"] == ACCEPTED_RUN_STARTED_SHA256)
    ok = (all(value == rule_hash for value in bindings) and (current or accepted)
          and started["settings"] == settings and config_hash == completed["config_sha256"])
    return {"status": "PASS" if ok else "FAIL", "config_sha256": config_hash,
            "method": "completed_config_and_verified_rule_snapshot", "rule_sha256": rule_hash,
            "completed_status": completed["status"]}


def compare_rebuild(output, evidence, raw_dir=None):
    """将已完成的重建目录 output 与封存的参考指纹逐项对照，在新文件 evidence 中写入并返回完整验收结果。

    raw_dir 可指定搬迁后的原始 CSV 目录；省略时沿用重建记录登记的源文件路径。
    """
    output, evidence = Path(output).resolve(), Path(evidence).resolve()
    if evidence.exists():
        raise FileExistsError(f"Refusing to overwrite comparison evidence: {evidence}")
    if not output.is_dir():
        raise FileNotFoundError(output)
    completed = load(output / "completed.json")
    if completed.get("status") != "PASS":
        raise ValueError("The raw rebuild must have a PASS completed.json before final comparison")
    reference_hash = hashlib.sha256(REFERENCE.read_bytes()).hexdigest()
    if reference_hash != REFERENCE_SHA256:
        raise ValueError("Frozen acceptance fingerprints changed")
    reference = load(REFERENCE)
    started, review = now(), Comparison(reference)
    new_config = load(output / "core_config.json")
    def raw_path(key, recorded):
        """根据原始输入键 key 和登记路径 recorded 返回实际文件路径；指定新原始目录时同时核验文件名。"""
        if raw_dir is None:
            return resolved(recorded)
        if Path(recorded).name != RAW_FILES[key]:
            raise ValueError(f"Unexpected original source filename: {recorded}")
        return Path(raw_dir).resolve() / RAW_FILES[key]

    review.business("core/time_and_training_rules",
                    output / "core_config.json", lambda x: select(x, ("T1", "T2", "rule_version", "training")))
    review.attempt("run/completed_configuration_binding",
                   lambda: configuration_binding(review, output, new_config, completed))
    review.attempt("run/completed_core_check_binding", lambda: {
        "status": "PASS" if review.digest(output / "core/check.stage.json")["sha256"] == completed["core_check"]["sha256"] else "FAIL",
        "method": "complete_core_check_sha256_matches_completed_run"})
    derived_names = ("quality_v1", "fixed_users", "targets", "no_target_users", "target_reasons", "registry_audit", "daily_evidence")
    review.attempt("run/new_derived_input_lineage", lambda: {
        "status": "PASS" if all(resolved(new_config["inputs"][name]["path"]).is_relative_to(output) for name in derived_names) else "FAIL",
        "method": "all_derived_core_inputs_must_belong_to_new_output_directory",
        "inputs": {name: new_config["inputs"][name]["path"] for name in derived_names}})
    for name in ("raw", "category", "quality_v1", "fixed_users", "targets", "no_target_users", "target_reasons"):
        new = new_config["inputs"][name]
        actual_path = raw_path(name, new["path"]) if name in RAW_FILES else resolved(new["path"])
        review.binary("upstream/" + name, actual_path)
        for kind, expected in (("baseline", reference["input_bindings"][name]), ("rebuilt", new["sha256"])):
            def binding(expected=expected, actual_path=actual_path):
                """用预期 SHA-256 字符串 expected 核验文件 actual_path，返回状态、校验方法、预期摘要和实测指纹。"""
                actual = review.digest(actual_path)
                return {"status": "PASS" if actual["sha256"] == expected else "FAIL",
                        "method": "complete_file_sha256_matches_configuration_binding",
                        "expected_sha256": expected, "actual": actual}
            review.attempt("upstream/" + name + "/" + kind + "_configuration_sha", binding)
    upstream = output / "upstream"
    for filename in ("identity/identity.csv", "identity/exceptions.csv", "assignment/assigned.csv",
                     "assignment/users.csv", "quality/确认重复存储对应关系.csv"):
        review.binary("upstream/" + filename, upstream / filename)
    review.business("upstream/registry_business", resolved(new_config["inputs"]["registry_audit"]["path"]),
                    registry_business)
    review.business("upstream/quality_field_dictionary", upstream / "quality/质量字段说明.json")
    for stage, filenames in DATA_FILES.items():
        for name in filenames:
            review.binary(stage + "/" + name, output / stage / name)
    for stage in ("split", "clean", "history", "frequency"):
        review.business("core/" + stage + "_business_result",
                        output / "core" / (stage + ".stage.json"), lambda x: {"status": x["status"], "result": x["result"]})
    review.business("core/independent_check_business",
                    output / "core/check.stage.json", lambda x: {
                        "status": x["status"], "result": {k: v for k, v in x["result"].items() if k != "verifier_code"}})
    review.business("core/all_statistics_business",
                    output / "core/六项统计结果.json", statistics_business)
    review.business("history/threshold_and_training_denominators",
                    output / "history_threshold.json", lambda x: select(x, ("h_sparse", "positive_h_percentile",
                        "sparse_positions_in_training", "training_h_denominator", "positive_h_denominator", "zero_h_positions")))
    for stage in ("attributes", "library", "candidates"):
        review.business(stage + "/run_business_result",
                        output / stage / "run.json", lambda x: {"status": x["status"], "result": x["result"]})
    for stage in ("coverage", "features", "day5"):
        review.business(stage + "/complete_summary",
                        output / stage / "summary.json")
        review.attempt(stage + "/production_status", lambda stage=stage: {
            "status": "PASS" if load(output / stage / "run.json")["status"] == "PASS" else "FAIL",
            "method": "new_stage_production_record_must_pass"})
    review.business("library/special_tokens",
                    output / "library/special_tokens.json")
    review.business("library/frozen_business_policy",
                    output / "library/library_manifest.json", library_business)
    review.business("statistics/daily_business",
                    output / "statistics/daily_evidence.json", lambda x: daily_business(x["daily_independent_reference"]))
    review.business("statistics/profile_complete_audit",
                    output / "statistics/user_profile_audit.json", lambda x: x["audit"])
    review.business("statistics/daily_original_source_identity",
                    output / "statistics/daily_evidence.json",
                    lambda x: select(x["daily_independent_reference"]["source"], ("sha256", "size_bytes")))
    review.business("statistics/profile_original_source_identity",
                    output / "statistics/user_profile_audit.json", lambda x: select(x["source"], ("sha256", "size_bytes")))
    for label, source_path, extract in (
        ("statistics/raw_daily_source", output / "statistics/daily_evidence.json", lambda x: x["daily_independent_reference"]["source"]),
        ("statistics/raw_profile_source", output / "statistics/user_profile_audit.json", lambda x: x["source"]),
    ):
        def registered_source(source_path=source_path, extract=extract, label=label):
            """从统计文件 source_path 用函数 extract 取出源文件登记信息，按比对项 label 定位日表或用户画像表。

            核验原始文件当前的 SHA-256 和字节数，返回状态、方法和登记信息。
            """
            source = extract(load(source_path))
            key = "daily" if label == "statistics/raw_daily_source" else "profile"
            actual = review.digest(raw_path(key, source["path"]))
            return {"status": "PASS" if (actual["sha256"], actual["size_bytes"]) == (source["sha256"], source["size_bytes"]) else "FAIL",
                    "method": "current_source_sha256_matches_new_statistics_registration", "source": source}
        review.attempt(label + "/registered_sha", registered_source)
    expected_labels = set(reference["binary"]) | set(reference["business"])
    observed_labels = {r["label"] for r in review.records}
    if len(review.records) != 96 or len(observed_labels) != 96 or not expected_labels <= observed_labels:
        raise ValueError("Comparison inventory does not match the acceptance record")
    result = {
        "status": "PASS" if all(x["status"] == "PASS" for x in review.records) else "FAIL",
        "started_at_beijing": started, "finished_at_beijing": now(), "output": output.as_posix(),
        "accepted_reference": {"sha256": reference_hash, "original_evidence_sha256": reference["evidence_sha256"]},
        "comparisons": review.records, "comparison_count": len(review.records),
        "failed_count": sum(x["status"] != "PASS" for x in review.records),
        "scope": "complete business-file equivalence to production baselines, including all user-feature detail streams and denominators; not a second independent implementation of each algorithm",
        "single_step_trial_included": False,
        "comparator": review.digest(__file__),
        "metadata_policy": "Explicit JSON projections compare all selected business fields recursively. New run metadata is kept in its original records. No blanket field-name removal or rewriting is used.",
    }
    evidence.parent.mkdir(parents=True, exist_ok=True)
    with evidence.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"status": result["status"], "comparisons": result["comparison_count"],
                      "failed": result["failed_count"], "evidence": evidence.as_posix()}, ensure_ascii=False), flush=True)
    return result


def main():
    """读取命令行指定的重建目录、验收文件及可选原始目录，执行比对；以退出码 0 表示通过、1 表示比对失败。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="Completed rebuild root containing core_config.json")
    parser.add_argument("--evidence", required=True, type=Path, help="New comparison JSON; existing paths are refused")
    parser.add_argument("--raw-dir", type=Path, help="Location of the four original CSVs when their recorded directory has moved")
    args = parser.parse_args()
    result = compare_rebuild(args.output, args.evidence, args.raw_dir)
    raise SystemExit(0 if result["status"] == "PASS" else 1)


if __name__ == "__main__":
    main()
