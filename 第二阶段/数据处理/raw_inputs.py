"""Build the fixed registries and full quality input directly from raw CSVs.

Only the computational helpers are reused from the local archive. No historical
run, acceptance record, absolute path, Git checkout or cached table is read.
"""
from __future__ import annotations

from decimal import Decimal
import json
from pathlib import Path

from common import now, require
from raw_processors import assign, identity, quality, registry


def _save(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def prepare(raw_dir, output, settings):
    """Generate N1, N2, N3 and Q1 in a new directory and return core inputs.

    ``raw_dir`` contains big_matrix.csv, item_categories.csv and
    item_daily_features.csv. ``settings`` provides exact-text T1/T2 and may
    override progress_every_records. The output directory must be new or empty.
    No existing baseline is overwritten. ID 0 and all original positions remain
    valid; the downstream v2 clean stage applies its existing merge/exclusions.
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
