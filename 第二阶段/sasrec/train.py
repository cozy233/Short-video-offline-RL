"""SASRec 基线训练入口，按轮训练与验证，保存检查点并支持从已完成轮次续训。"""

import argparse
import copy
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import torch
from filelock import FileLock

from checkpoints import load_checkpoint, save_checkpoint, verify_checkpoint
from model import SASRec
from training_data import load_training_samples
from training_step import train_batch
from validation import evaluate, load_validation

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA_CODE = ROOT / "第二阶段/数据处理"
sys.path.insert(0, str(DATA_CODE))
from common import fingerprint, load_json, now

DEFAULT_RUN = ROOT / "output/sasrec/2026-12-10-freq2"


def write_status(path, record):
    """将状态字典 record 写入临时文件，再原子替换目标 JSON 文件 path。无返回值。"""
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(record, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    os.replace(temporary, path)


def git(*args):
    """在项目根目录执行由 args 指定的 Git 子命令及参数，返回去掉末尾换行的标准输出文本。"""
    return subprocess.check_output(["git", "-c", "core.quotepath=false", *args],
                                   cwd=ROOT, encoding="utf-8").rstrip("\r\n")


def provenance(config_path, cfg, sample_dir):
    """核对全量训练样本来源，返回输入、样本、配置和代码的指纹及版本信息。

    config_path 是配置文件路径，cfg 是本次训练采用的配置字典，
    sample_dir 是包含样本生成收据和有效训练样本的目录。
    """
    data_root = ROOT / cfg["data"]["root"]
    inputs = {name: fingerprint(data_root / name) for name in cfg["data"]["frozen_input_sha256"]}
    for name, info in inputs.items():
        if info["sha256"] != cfg["data"]["frozen_input_sha256"][name]:
            raise ValueError(f"冻结输入指纹变化 {name}")
    receipt = load_json(sample_dir / "run.json")
    count = receipt["sample_count"]
    if (receipt["positions"] != "all" or receipt["seed"] != cfg["training"]["sampling_seed"]
            or Path(receipt["input_root"]).resolve() != data_root.resolve()
            or not 0 < count <= receipt["processed_training_positions"]
            or count + receipt["skipped_no_contrast"] != receipt["processed_training_positions"]):
        raise ValueError("监督样本运行记录与所选配置或全量范围不符")
    for name, info in receipt["inputs"].items():
        if info["sha256"] != inputs[name]["sha256"]:
            raise ValueError(f"生成样本时的输入与当前冻结文件不一致 {name}")
    samples = fingerprint(sample_dir / "samples.jsonl")
    if samples["sha256"] != receipt["output_sha256"]["samples.jsonl"]:
        raise ValueError("有效训练样本指纹与生成记录不符")
    code = [HERE / name for name in ("train.py", "model.py", "training_step.py", "training_data.py",
                                     "validation.py", "checkpoints.py", "sample_rules.py", "sample_inputs.py")]
    code.append(DATA_CODE / "common.py")
    return {
        "repository_head": git("rev-parse", "HEAD"),
        "design_commit": git("log", "-1", "--format=%H", "--", "第一阶段/项目详细技术方案_2026-11-30.md"),
        "working_tree_status": git("--no-optional-locks", "status", "--short").splitlines(),
        "code_sha256": {p.relative_to(ROOT).as_posix(): fingerprint(p)["sha256"] for p in code},
        "config_file": fingerprint(config_path), "frozen_inputs": inputs, "effective_samples": samples,
        "sample_receipt": fingerprint(sample_dir / "run.json"), "sample_count": count,
    }


def snapshot(metadata, output, config_name="config.json"):
    """将 metadata 中登记的源文件和配置复制到运行目录 output，并复核指纹。

    config_name 指定配置副本在 output 下的文件名。无返回值。
    """
    for name, digest in metadata["code_sha256"].items():
        target = output / "source" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
        if fingerprint(target)["sha256"] != digest:
            raise RuntimeError(f"代码在启动时发生变化 {name}")
    target = output / config_name
    shutil.copyfile(metadata["config_file"]["path"], target)
    if fingerprint(target)["sha256"] != metadata["config_file"]["sha256"]:
        raise RuntimeError("配置在启动时发生变化")


def train_epoch(epoch, samples, batch_size, model, optimizer, *, use_graph):
    """顺序读完一轮训练样本，返回样本数、更新次数、按样本数加权的平均损失和耗时。

    epoch 是当前轮次，samples 是已放在模型设备上的有效样本张量，batch_size 是每批大小。
    model 是待更新的 SASRec 模型，optimizer 是其 Adam 优化器。
    use_graph 控制是否在前三批预热后用 CUDA 图处理完整批次，每次重放训练一个新批次。
    """
    model.train()
    device = model.video_embedding.weight.device
    torch.cuda.synchronize(device)
    started = perf_counter()
    total_loss = torch.zeros((), device=device, dtype=torch.float64)
    seen = updates = 0
    graph = buffer = None
    for batch in samples.split(batch_size):
        size = len(batch)
        if use_graph and size == batch_size and updates >= 3:
            if graph is None:
                buffer = batch.clone()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    loss = train_batch(model, optimizer, buffer, diagnostics=False)
                    total_loss.add_(loss.double(), alpha=size)
            else:
                buffer.copy_(batch)
            graph.replay()
        else:
            loss = train_batch(model, optimizer, batch, diagnostics=False)
            total_loss.add_(loss.double(), alpha=size)
        seen += size
        updates += 1
        if updates % 4096 == 0:
            mean = total_loss.item() / seen
            if not math.isfinite(mean):
                raise FloatingPointError(f"第 {epoch} 轮第 {updates} 次更新的累计损失异常")
            print(f"epoch={epoch} samples={seen}/{len(samples)} steps={updates} loss={mean:.6f}",
                  flush=True)
    mean = total_loss.item() / seen
    if not math.isfinite(mean) or not all(torch.isfinite(p).all().item() for p in model.parameters()):
        raise FloatingPointError(f"第 {epoch} 轮出现非有限损失或模型权重")
    torch.cuda.synchronize(device)
    return {"sample_count": seen, "optimizer_updates": updates, "sample_weighted_mean_loss": mean,
            "training_seconds": perf_counter() - started}


def validate(model, data):
    """用冻结验证数据 data 评估 SASRec 模型 model，核对分母和指标范围，返回含耗时的指标字典。"""
    started = perf_counter()
    metrics = evaluate(model, data)
    observed = tuple(metrics[k] for k in ("original_positions", "scoreable_positions", "fixed_users",
                                           "scoreable_users"))
    if observed != (137817, 82087, 760, 745):
        raise ValueError(f"≥2 次门槛的验证分母不符 {observed}")
    for key in ("recall_at_10", "ndcg_at_10"):
        if not 0 <= metrics[key] <= 1:
            raise ValueError(f"验证指标异常 {key}: {metrics[key]}")
    metrics["validation_seconds"] = perf_counter() - started
    return metrics


def import_third_epoch(parent_dir, status, model, optimizer, cfg, base_cfg, output):
    """将已完成的三轮训练导入五轮运行，返回第三轮结束时的训练进度字典。

    parent_dir 是原运行目录，status 是待补入验证和重载记录的新运行状态字典。
    model 和 optimizer 接收检查点中的模型参数和 Adam 状态。base_cfg 是原三轮配置，
    cfg 是延长后的五轮配置，output 是保存转换后的最佳和最新检查点的目录。
    """
    parent = load_json(parent_dir / "run.json")
    if (parent["status"] != "complete" or parent["config"] != base_cfg or len(parent["epochs"]) != 3
            or parent["epochs"][-1]["validation"]["ndcg_at_10"] <= parent["epochs"][-2]["validation"]["ndcg_at_10"]):
        raise ValueError("续到五轮须使用已完成且第三轮验证仍改善的同配置三轮运行")
    identity = status["identity"]
    previous = parent["identity"]
    for field in ("samples", "sample_receipt", "config"):
        if identity[field] != previous[field]:
            raise ValueError(f"续训输入或配置与前三轮不一致 {field}")
    # The entry point now supports a longer budget. The sampling, model, Adam
    # step, evaluation and checkpoint modules must be exactly the originals.
    entry = Path(__file__).resolve().relative_to(ROOT).as_posix()
    if ({k: v for k, v in identity["code"].items() if k != entry}
            != {k: v for k, v in previous["code"].items() if k != entry}):
        raise ValueError("前三轮和续训所用的模型、单批训练或验证等代码不一致")
    for tag in ("best", "latest"):
        source = parent_dir / (tag + ".pt")
        if fingerprint(source)["sha256"] != parent["checkpoints"][tag]["sha256"]:
            raise ValueError(f"前三轮检查点指纹不符 {tag}")
        data = load_checkpoint(source, model, optimizer, config=base_cfg)
        progress = data["progress"]
        if progress["identity"] != previous or data["epoch"] != (3 if tag == "latest" else parent["best_epoch"]):
            raise ValueError(f"前三轮检查点的代码身份或轮次不符 {tag}")
        progress["identity"] = identity
        save_checkpoint(output / (tag + ".pt"), model, optimizer, epoch=data["epoch"], config=cfg,
                        progress=progress)
    status["initial_validation"] = parent["initial_validation"]
    status["inherited_first_reload_check"] = parent["first_reload_check"]
    status["first_reload_check"] = verify_checkpoint(output / "latest.pt", model, optimizer, config=cfg)
    return progress


def run(config_path, sample_dir, output, resume, use_graph, extend_from):
    """运行 SASRec 基线训练和逐轮验证，将运行记录和检查点写入 output 目录。无返回值。

    config_path 是基础配置文件路径，sample_dir 是全量监督样本及其收据所在目录。
    resume 指定是否恢复 output 中的运行，use_graph 指定是否在训练中使用 CUDA 图。
    extend_from 可指定已完成三轮的运行目录，以将总轮数延长到五轮。
    """
    status_path = output / "run.json"
    previous_status = load_json(status_path) if resume else None
    if previous_status and previous_status["status"] == "complete":
        print(f"Already complete: {status_path}", flush=True)
        return
    if previous_status and previous_status.get("extended_from"):
        extend_from = Path(previous_status["extended_from"])
    base_cfg = load_json(config_path)
    cfg = copy.deepcopy(base_cfg)
    if extend_from:
        if cfg["training"]["epochs"] != 3:
            raise ValueError("本轮延长从 3 轮续到总计 5 轮")
        cfg["training"]["epochs"] = 5
    parameters = cfg["training"]
    if (cfg["data"]["min_training_video_frequency"] != 2 or parameters["validate_every_epochs"] != 1
            or parameters["loss"] != "BCEWithLogitsLoss" or parameters["optimizer"]["name"] != "Adam"
            or cfg["validation"]["select_checkpoint_by"] != "NDCG@10"):
        raise ValueError("入口要求 ≥2 次 SASRec 基线、每轮验证、Adam、BCE 和 NDCG@10 选模")
    device = torch.device(cfg["device"]["training_and_validation"])
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("当前环境无法按正式配置使用 CUDA")
    env = Path(sys.prefix).name
    if env != cfg["device"]["conda_env_for_gpu"]:
        raise ValueError(f"当前环境与配置不符 {env}")
    print("Checking frozen inputs, sample receipt and working-tree source files", flush=True)
    meta = provenance(config_path, cfg, sample_dir)
    identity = {"config": meta["config_file"]["sha256"], "samples": meta["effective_samples"]["sha256"],
                "sample_receipt": meta["sample_receipt"]["sha256"], "code": meta["code_sha256"]}
    last = output / "latest.pt"
    best = output / "best.pt"
    if resume:
        status = previous_status
        if status["identity"] != identity or status["cuda_graph"] != use_graph:
            raise ValueError("续训时的代码、数据、配置或执行方式与原运行不符")
    else:
        snapshot(meta, output, "base_config.json" if extend_from else "config.json")
        if extend_from:
            write_status(output / "config.json", cfg)
        status = {"started_at_beijing": now(), "status": "initializing", "identity": identity,
                  "provenance": meta, "config": cfg, "cuda_graph": use_graph,
                  "sample_order": "各轮顺序读取冻结监督样本，每条一次，保留最后不足一批的样本。",
                  "checkpoint_selection": "已训练轮次中验证用户等权 NDCG@10 最高者，同值保留较早轮次。",
                  "runtime": {"environment": env, "python_executable": sys.executable,
                              "python": sys.version.split()[0], "pytorch": str(torch.__version__),
                              "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(device),
                              "device": str(device), "optimizer": "Adam(fused=True, capturable=True)"}}
        if extend_from:
            status["extended_from"] = str(extend_from.resolve())
            status["effective_config_file"] = fingerprint(output / "config.json")
        write_status(status_path, status)

    torch.manual_seed(parameters["initialization_seed"])
    model = SASRec(**cfg["model_config"]).to(device)
    status["runtime"]["model_device"] = str(model.video_embedding.weight.device)
    adam = parameters["optimizer"]
    optimizer = torch.optim.Adam(model.parameters(), lr=adam["learning_rate"], betas=tuple(adam["betas"]),
                                 eps=adam["eps"], weight_decay=adam["weight_decay"], fused=True, capturable=True)
    progress = {"epochs": [], "best_epoch": None, "best_ndcg_at_10": None, "identity": identity}
    completed = 0
    if extend_from and (not last.is_file() or "initial_validation" not in status):
        progress = import_third_epoch(extend_from, status, model, optimizer, cfg, base_cfg, output)
        completed = 3
        status.update(progress)
        write_status(status_path, status)
    elif resume and last.is_file():
        restored = load_checkpoint(last, model, optimizer, config=cfg)
        progress = restored["progress"]
        completed = restored["epoch"]
        if (progress["identity"] != identity or completed != len(progress["epochs"])
                or completed != progress["epochs"][-1]["epoch"]):
            raise ValueError("续训检查点与运行身份或轮次不一致")
        if completed == progress["best_epoch"]:
            save_checkpoint(best, model, optimizer, epoch=completed, config=cfg, progress=progress)
        elif not best.is_file():
            raise FileNotFoundError(best)
        if not status.get("first_reload_check"):
            status["first_reload_check"] = verify_checkpoint(last, model, optimizer, config=cfg)
    status.update(progress)
    max_epochs = parameters["epochs"]
    if completed < max_epochs:
        print("Loading all effective training samples and frozen validation positions", flush=True)
        samples = load_training_samples(sample_dir / "samples.jsonl", expected_count=meta["sample_count"],
                                        query_count=cfg["model_config"]["query_count"], device=device,
                                        expected_sha256=identity["samples"])
        data = load_validation(ROOT / cfg["data"]["root"])
        if not completed:
            initial = validate(model, data)
            status["initial_validation"] = initial
            print("initial_validation", json.dumps(initial, ensure_ascii=False), flush=True)
        status["status"] = "training"
        write_status(status_path, status)
        batch_size = parameters["batch_size"]
        for epoch in range(completed + 1, max_epochs + 1):
            training = train_epoch(epoch, samples, batch_size, model, optimizer, use_graph=use_graph)
            steps = int(optimizer.state[model.video_embedding.weight]["step"].item())
            per_epoch = math.ceil(len(samples) / batch_size)
            if (training["sample_count"] != len(samples) or training["optimizer_updates"] != per_epoch
                    or steps != epoch * per_epoch):
                raise RuntimeError(f"有效样本数或实际 Adam 步数不符 {training}, Adam={steps}")
            metrics = validate(model, data)
            row = {"epoch": epoch, **training, "cumulative_adam_steps": steps,
                   "validation": metrics, "completed_at_beijing": now()}
            progress["epochs"].append(row)
            improved = progress["best_epoch"] is None or metrics["ndcg_at_10"] > progress["best_ndcg_at_10"]
            if improved:
                progress.update(best_epoch=epoch, best_ndcg_at_10=metrics["ndcg_at_10"])
            save_checkpoint(last, model, optimizer, epoch=epoch, config=cfg, progress=progress)
            if epoch == 1:
                status["first_reload_check"] = verify_checkpoint(last, model, optimizer, config=cfg)
            if improved:
                save_checkpoint(best, model, optimizer, epoch=epoch, config=cfg, progress=progress)
            status.update(progress)
            write_status(status_path, status)
            print("completed_epoch", json.dumps(row, ensure_ascii=False), flush=True)
    status.update(status="complete", finished_at_beijing=now(),
                  checkpoints={"latest": fingerprint(last), "best": fingerprint(best)})
    write_status(status_path, status)
    print(f"Complete: {status_path}; best epoch {progress['best_epoch']}", flush=True)


def main():
    """解析命令行参数，取得输出目录的运行锁后启动训练或续训。无函数参数，无返回值。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "baseline_ge2_config.json")
    parser.add_argument("--samples", type=Path, default=DEFAULT_RUN / "samples")
    parser.add_argument("--output", type=Path, default=DEFAULT_RUN / "train")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true", help="从这个输出目录上一个已完成轮次恢复")
    mode.add_argument("--extend-from", type=Path, help="从已完成的三轮目录继续到五轮，另指定新输出目录")
    parser.add_argument("--eager", action="store_true", help="使用相同训练步骤，逐批提交 CUDA 运算")
    args = parser.parse_args()
    if not args.resume:
        args.output.mkdir(parents=True, exist_ok=False)
    elif not (args.output / "run.json").is_file():
        parser.error("续训目录缺少 run.json")
    with FileLock(str(args.output / "run.lock"), timeout=0):
        run(args.config, args.samples, args.output, args.resume, not args.eager, args.extend_from)


if __name__ == "__main__":
    main()
