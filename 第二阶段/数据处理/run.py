"""Run or resume the verified preprocessing stages under a unique run ID."""
import argparse
import importlib
from pathlib import Path
import re
import subprocess
import sys

from common import HERE, ROOT, fingerprint, load_json, now, require, write_json

STAGES = ("split", "clean", "history", "frequency", "stats", "check")
MODULES = {"check": "checks.v2_checks"}
INPUTS = {
    "split": ("fixed_users", "targets", "no_target_users", "registry_audit", "target_reasons"),
    "clean": ("quality_v1",),
    "history": ("targets",),
    "frequency": (),
    "stats": ("raw", "category", "daily_evidence"),
    "check": ("quality_v1", "targets", "fixed_users", "no_target_users"),
}


def git(*args):
    return subprocess.check_output(["git", "--no-optional-locks", *args], cwd=ROOT,
                                   encoding="utf-8", stderr=subprocess.DEVNULL).strip()


def git_provenance():
    try:
        root = Path(git("rev-parse", "--show-toplevel")).resolve()
        if root != ROOT:
            return {"base_git_head": None, "git_status": None}
        return {"base_git_head": git("rev-parse", "HEAD"), "git_status": git("status", "--short")}
    except (FileNotFoundError, subprocess.CalledProcessError):
        # A downloaded source archive may have neither Git metadata nor a Git executable.
        return {"base_git_head": None, "git_status": None}


def validated_input(config, key):
    declared = config["inputs"][key]
    path = ROOT / declared["path"]
    require(path.is_file(), f"缺少输入 {key}: {path}。输入清单见 README.md")
    actual = fingerprint(path)
    require(actual["sha256"] == declared["sha256"], f"输入 SHA-256 不符: {key}")
    return actual


def snapshot(config_path, config, folder, code_names):
    rule = validated_input(config, "rule")
    declaration = load_json(rule["path"])
    expected = declaration["training_parameters"]
    require(config["rule_version"] == declaration["rule_version"], "配置与规则版本不符")
    for name in ("min_user_frequency", "min_video_frequency", "long_tail_max_frequency", "filtering_mode"):
        require(config["training"][name] == expected[name], f"训练参数与已确认规则不符: {name}")
    code_paths = [HERE / name for name in code_names]
    manifest = {"run_id": folder.name, "rule": rule, "config": fingerprint(config_path),
                "code": [fingerprint(path) for path in code_paths],
                **git_provenance(), "python": sys.version, "started_at_beijing": now()}
    write_json(folder / "run.json", manifest)
    saved = folder / "snapshots"
    saved.mkdir()
    for name, data in (("config.json", config_path.read_bytes()),
                       ("rule.json", Path(rule["path"]).read_bytes())):
        (saved / name).write_bytes(data)
    for path in code_paths:
        name = path.relative_to(HERE)
        dest = saved / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(path.read_bytes())
    return manifest


def verify_manifest(folder, config_path):
    base = load_json(folder / "run.json")
    require(fingerprint(config_path)["sha256"] == base["config"]["sha256"], "运行配置已变化")
    for item in [base["rule"], *base["code"]]:
        require(fingerprint(item["path"])["sha256"] == item["sha256"],
                f"规则或代码已变化，请使用新的 run_id: {item['path']}")
    return base


def stage_run(name, config, folder, base, previous):
    path = folder / f"{name}.stage.json"
    require(not path.exists(), f"阶段已完成，拒绝覆盖: {path}")
    inputs = {key: validated_input(config, key) for key in INPUTS[name]}
    start = now()
    write_json(folder / f"{name}.started.json", {"stage": name, "started_at_beijing": start})
    existing = set(folder.iterdir())
    module = importlib.import_module(MODULES.get(name, name))
    print(f"{name}: start {start}", flush=True)
    summary = module.run(config, folder)
    if name == "check":
        verifier = next(item for item in base["code"]
                        if item["path"] == (HERE / "checks/v2_checks.py").as_posix())
        require(fingerprint(verifier["path"])["sha256"] == verifier["sha256"], "核对代码在运行中变化")
        summary["verifier_code"] = verifier
    for key, before in inputs.items():
        current = Path(before["path"]).stat()
        require((current.st_size, current.st_mtime_ns) == (before["size_bytes"], before["mtime_ns"]),
                f"阶段输入发生变化: {key}")
    outputs = [fingerprint(p) for p in sorted(set(folder.iterdir()) - existing) if p.is_file()]
    record = {"stage": name, "status": "PASS", "run_id": base["run_id"],
              "rule_version": config["rule_version"], "parameters_sha256": base["config"]["sha256"],
              "started_at_beijing": start, "finished_at_beijing": now(),
              "inputs": inputs, "previous_stage_records": previous, "outputs": outputs, "result": summary}
    write_json(path, record)
    print(f"{name}: PASS {record['finished_at_beijing']}", flush=True)
    return fingerprint(path)


def run_core(config_path, folder, stage="all", through="check"):
    config = load_json(config_path)
    code_names = ["run.py", "common.py", "schema.py", "split.py", "clean.py", "history.py",
                  "frequency.py", "stats.py", "stats_metrics.py", "checks/v2_checks.py",
                  "tests/test_v2_examples.py"]
    if not folder.exists():
        require(stage in ("split", "all"), "请先执行 split 阶段")
        folder.mkdir()
        base = snapshot(config_path, config, folder, code_names)
    else:
        base = verify_manifest(folder, config_path)
    last = through if stage == "all" else stage
    stage_names = STAGES[:STAGES.index(last) + 1]
    previous = {}
    for name in stage_names:
        path = folder / f"{name}.stage.json"
        if path.exists():
            old = load_json(path)
            require(old["status"] == "PASS" and old["run_id"] == folder.name
                    and old["rule_version"] == config["rule_version"]
                    and old["parameters_sha256"] == base["config"]["sha256"], f"阶段版本不符: {name}")
            require({k: v["sha256"] for k, v in old["previous_stage_records"].items()}
                    == {k: v["sha256"] for k, v in previous.items()}, f"前序记录不符: {name}")
            for item in old["outputs"]:
                require(fingerprint(item["path"])["sha256"] == item["sha256"], f"已生成文件发生变化: {item['path']}")
            previous[name] = fingerprint(path)
        else:
            require(stage in ("all", name), f"缺少前序阶段 {name}，请先补跑")
            previous[name] = stage_run(name, config, folder, base, dict(previous))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--raw-dir", type=Path, help="从四份原始 CSV 重新生成标准化数据和特征")
    mode.add_argument("--run-id", help="从已准备好的固定输入执行或继续旧版核心入口")
    parser.add_argument("--output-dir", type=Path, help="本次从原始数据生成的独立空目录")
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--stage", choices=(*STAGES, "all"), default="all")
    parser.add_argument("--through", choices=STAGES, default="check")
    args = parser.parse_args()
    if args.raw_dir is not None:
        if args.output_dir is None or args.stage != "all" or args.through != "check":
            parser.error("--raw-dir 需要 --output-dir，且需运行全部阶段")
        from rebuild_from_csv import rebuild
        rebuild(args.raw_dir, args.output_dir, args.config, run_core)
    else:
        if args.output_dir is not None:
            parser.error("--output-dir 与 --raw-dir 配合使用")
        require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,100}", args.run_id), "run_id 格式不符")
        run_core(args.config, ROOT / "第二阶段/预处理数据" / args.run_id, args.stage, args.through)


if __name__ == "__main__":
    main()
