"""第二阶段数据处理模块的全流程重建入口。从四份原始 CSV 运行原始统计、核心清洗和下游特征处理，并记录输入指纹和完成状态。"""
from pathlib import Path
import sys

from common import HERE, fingerprint, load_json, now, require, write_json
from raw_inputs import prepare
from raw_statistics import prepare_statistics
from raw_features import build


RAW_FILES = {"raw": "big_matrix.csv", "category": "item_categories.csv",
             "daily": "item_daily_features.csv", "profile": "user_features.csv"}


def rebuild(raw_dir, output_dir, config_path, run_core):
    """从 raw_dir 的四份源 CSV 在独立的空目录 output_dir 重建数据集。

    config_path 为包含时间切点、训练设置和规则指纹的配置文件路径。run_core 是接收新生成的核心配置路径与核心输出目录的处理函数。
    写入本轮起始记录和完成记录，阶段失败时记录错误并重新抛出，成功时返回 None。
    """
    raw_dir, out = raw_dir.resolve(), output_dir.resolve()
    require(not out.is_relative_to(raw_dir) and not raw_dir.is_relative_to(out),
            "原始数据目录和输出目录必须彼此独立")
    raw = {key: fingerprint(raw_dir / name) for key, name in RAW_FILES.items()}
    settings = load_json(config_path)
    config = {name: settings[name] for name in ("T1", "T2", "rule_version", "training")}
    rule = fingerprint(HERE / "已确认处理规则_2026-12-06.json")
    require(rule["sha256"] == settings["inputs"]["rule"]["sha256"], "规则文件指纹与配置不符")
    out.mkdir(parents=True, exist_ok=True)
    require(not any(out.iterdir()), f"请指定空输出目录：{out}")
    sources = {p.relative_to(HERE).as_posix(): fingerprint(p)["sha256"]
               for p in sorted(HERE.rglob("*.py"))}
    start = {"started_at_beijing": now(), "python": sys.version, "raw_inputs": raw,
             "settings": config, "config_sha256": fingerprint(config_path)["sha256"],
             "rule_sha256": rule["sha256"], "source_sha256": sources}
    write_json(out / "started.json", start)
    step = "原始表统计和画像核查"
    try:
        print(step, flush=True)
        daily = prepare_statistics(raw_dir, out / "statistics")
        step = "身份时间、固定分组、原目标、质量标记"
        print(step, flush=True)
        generated = prepare(raw_dir, out / "upstream", config)
        derived = {k: fingerprint(v["path"]) for k, v in generated.items() if k not in raw}
        inputs = {**raw, **derived, "rule": rule, "daily_evidence": fingerprint(daily)}
        config = {**config, "inputs": inputs}
        core_config = out / "core_config.json"
        write_json(core_config, config)
        step = "核心清洗、训练筛选、四范围统计及独立核对"
        run_core(core_config, out / "core")
        step = "视频属性、冻结编码、候选、用户特征及会话资格"
        print(step, flush=True)
        results = build(raw_dir, out, config, out / "core", inputs)
        step = "最终原始输入核查"
        for key, before in raw.items():
            require(fingerprint(raw_dir / RAW_FILES[key])["sha256"] == before["sha256"],
                    f"运行期间原始输入变化：{key}")
        write_json(out / "completed.json", {"status": "PASS", "started_at_beijing": start["started_at_beijing"],
                   "finished_at_beijing": now(), "config_sha256": fingerprint(core_config)["sha256"],
                   "core_check": fingerprint(out / "core/check.stage.json"), "downstream": results})
        print(f"全流程生成完成：{out}", flush=True)
    except Exception as exc:
        write_json(out / "failure.json", {"stage": step, "error": repr(exc), "at_beijing": now()})
        raise
