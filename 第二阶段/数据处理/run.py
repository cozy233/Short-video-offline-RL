"""第二阶段数据处理的命令行入口，支持从原始 CSV 重建数据，或按运行编号执行、校验和续跑处理阶段。"""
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
    """在项目根目录调用 Git，args 依次给出子命令及其参数，返回去除首尾空白的标准输出文本。"""
    return subprocess.check_output(["git", "--no-optional-locks", *args], cwd=ROOT,
                                   encoding="utf-8", stderr=subprocess.DEVNULL).strip()


def git_provenance():
    """返回项目仓库的 HEAD 提交号和工作区短状态；仓库根目录不匹配或 Git 命令不可用时两项均为 None。"""
    try:
        root = Path(git("rev-parse", "--show-toplevel")).resolve()
        if root != ROOT:
            return {"base_git_head": None, "git_status": None}
        return {"base_git_head": git("rev-parse", "HEAD"), "git_status": git("status", "--short")}
    except (FileNotFoundError, subprocess.CalledProcessError):
        # A downloaded source archive may have neither Git metadata nor a Git executable.
        return {"base_git_head": None, "git_status": None}


def validated_input(config, key):
    """按输入键 key 查找 config 中声明的文件，核验 SHA-256 后返回路径、摘要、大小及修改时间。"""
    declared = config["inputs"][key]
    path = ROOT / declared["path"]
    require(path.is_file(), f"缺少输入 {key}: {path}。输入清单见 README.md")
    actual = fingerprint(path)
    require(actual["sha256"] == declared["sha256"], f"输入 SHA-256 不符: {key}")
    return actual


def snapshot(config_path, config, folder, code_names):
    """为运行目录 folder 建立清单，并保存本次使用的配置、规则和代码副本。

    config_path 是配置文件路径，config 是已解析的配置，code_names 列出相对脚本目录的源码路径。
    核对配置中的规则版本和训练参数后，返回已写入 run.json 的清单字典。
    """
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
    """读取运行目录 folder 的清单，按其中的摘要核验配置文件 config_path、规则和代码，返回清单字典。"""
    base = load_json(folder / "run.json")
    require(fingerprint(config_path)["sha256"] == base["config"]["sha256"], "运行配置已变化")
    for item in [base["rule"], *base["code"]]:
        require(fingerprint(item["path"])["sha256"] == item["sha256"],
                f"规则或代码已变化，请使用新的 run_id: {item['path']}")
    return base


def stage_run(name, config, folder, base, previous):
    """执行阶段 name，记录输入、产物和阶段结果，并返回新阶段记录文件的指纹。

    config 是传给该阶段的配置，folder 是运行目录，base 是本次运行清单，
    previous 按阶段名保存已完成的前序记录指纹。
    """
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
    """按配置文件 config_path 在运行目录 folder 启动或续跑核心处理流程，完成后返回 None。

    stage 指定单个阶段或 all；取 all 时依次处理到 through（含该阶段）。
    续跑时核验已有阶段记录和产物；指定单个阶段时，其前序阶段须已完成。
    """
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
    """解析命令行参数，按原始 CSV 目录启动重建，或按运行编号和配置运行指定阶段，完成后返回 None。"""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--raw-dir", type=Path, help="从四份原始 CSV 重新生成标准化数据和特征")
    mode.add_argument("--run-id", help="使用本次重建的 core_config.json 分阶段运行清洗、筛选与统计")
    parser.add_argument("--output-dir", type=Path, help="本次从原始数据生成的独立空目录")
    parser.add_argument("--config", type=Path, help="全流程参数或按阶段运行时使用的 core_config.json")
    parser.add_argument("--stage", choices=(*STAGES, "all"), default="all")
    parser.add_argument("--through", choices=STAGES, default="check")
    args = parser.parse_args()
    if args.raw_dir is not None:
        if args.output_dir is None or args.stage != "all" or args.through != "check":
            parser.error("--raw-dir 需要 --output-dir，且需运行全部阶段")
        from rebuild_from_csv import rebuild
        rebuild(args.raw_dir, args.output_dir, args.config or HERE / "config.json", run_core)
    else:
        if args.output_dir is not None:
            parser.error("--output-dir 与 --raw-dir 配合使用")
        require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,100}", args.run_id), "run_id 格式不符")
        if args.config is None or not args.config.is_file():
            parser.error("--run-id 需要用 --config 指定已生成的 core_config.json；从头生成请使用 --raw-dir 和 --output-dir")
        run_core(args.config, ROOT / "第二阶段/预处理数据" / args.run_id, args.stage, args.through)


if __name__ == "__main__":
    main()
