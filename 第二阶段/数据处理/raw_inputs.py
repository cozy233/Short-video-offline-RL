"""第二阶段数据处理模块的原始输入准备环节。从原始 CSV 生成身份与时间字段、固定分组、原目标登记和完整质量标记，供核心清洗读取。"""
from __future__ import annotations

from decimal import Decimal
import json
from pathlib import Path

from common import now, require
from raw_processors import assign, identity, quality, registry


def _save(path: Path, value: dict) -> None:
    """在新文件 path 中将字典 value 写为 UTF-8 JSON，成功时返回 None。"""
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def prepare(raw_dir, output, settings):
    """从 raw_dir 中的主交互、类别和视频日表准备核心处理输入。

    output 为新建或空的输出目录。settings 提供十进制文本切点 T1、T2 和可选的进度报告间隔。
    写入各阶段结果、登记与核查文件，返回按输入名称索引的文件路径字典。
    """
    raw_dir, output = Path(raw_dir).resolve(), Path(output).resolve()
    raw = raw_dir / "big_matrix.csv"
    categories = raw_dir / "item_categories.csv"
    daily = raw_dir / "item_daily_features.csv"
    for path in (raw, categories, daily):
        require(path.is_file(), f"Missing raw input: {path}")
    require(raw_dir != output and not raw_dir.is_relative_to(output),
            "Output must not contain the raw input directory")
    for key in ("T1", "T2"):
        require(isinstance(settings[key], str), f"{key} must be exact decimal text")
    t1, t2 = Decimal(settings["T1"]), Decimal(settings["T2"])
    require(t1.is_finite() and t2.is_finite() and t1 < t2,
            "Require finite T1 < T2")
    require(not output.exists() or (output.is_dir() and not any(output.iterdir())),
            f"Raw preparation requires a new or empty output directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    progress = settings.get("progress_every_records", 2_000_000)
    require(isinstance(progress, int) and progress >= 0,
            "progress_every_records must be a nonnegative integer")

    results = {}

    def record(name, started, result):
        """将名为 name 的阶段结果 result 加入本轮汇总，以 started 为北京时间开始时刻写入阶段记录并打印通过状态，返回 None。"""
        results[name] = result
        _save(output / (name + ".stage.json"), {
            "stage": name, "status": "PASS", "started_at_beijing": started,
            "finished_at_beijing": now(), "result": result,
        })
        print(f"raw {name}: PASS", flush=True)

    started = now()
    identity_folder = output / "identity"
    identity_result = identity.process_csv(
        raw, identity_folder / "identity.csv", identity_folder / "exceptions.csv",
        t1=t1, t2=t2, progress_every=progress,
    )
    record("identity", started, identity_result)

    started = now()
    assign_folder = output / "assignment"
    assign_result = assign.process_csv(
        identity_result["outputs"]["main"]["path"], assign_folder / "assigned.csv",
        assign_folder / "users.csv", t1=t1, t2=t2, progress_every=progress,
    )
    record("assignment", started, assign_result)

    started = now()
    registry_result = registry.process_csv(
        assign_result["outputs"]["main"]["path"],
        assign_result["outputs"]["users"]["path"], output / "registry",
        progress_every=progress,
    )
    registry_audit = output / "registry_audit.json"
    _save(registry_audit, {
        **registry_result, "status": "PASS", "batch_id": "N3",
        "cutpoints": {"T1": settings["T1"], "T2": settings["T2"]},
        "origin": "New raw-input generation; no prior audit consumed",
    })
    record("registry", started, registry_result)

    started = now()
    quality_result = quality.process_csv(
        assign_result["outputs"]["main"]["path"], daily, output / "quality",
        progress_every=progress,
    )
    record("quality", started, quality_result)

    registered = registry_result["outputs"]
    paths = {
        "raw": raw, "category": categories,
        "quality_v1": Path(quality_result["outputs"]["main"]["path"]),
        "fixed_users": Path(registered["fixed_users"]["path"]),
        "targets": Path(registered["targets"]["path"]),
        "no_target_users": Path(registered["zero_target_users"]["path"]),
        "target_reasons": Path(registered["reasons"]["path"]),
        "registry_audit": registry_audit,
    }
    inputs = {key: {"path": path.resolve().as_posix()} for key, path in paths.items()}
    _save(output / "inputs.json", inputs)
    return inputs
