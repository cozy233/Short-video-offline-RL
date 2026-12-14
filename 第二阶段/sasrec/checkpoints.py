"""SASRec 轮末检查点的原子保存、恢复和首次重载核验。"""

import os
from pathlib import Path
import random
import tempfile

import torch

from model import SASRec


def save_checkpoint(path, model, optimizer, *, epoch, config, progress):
    """原子保存轮末状态，写入成功后替换 path 指定的检查点。

    model 为当前模型，optimizer 为其优化器，epoch 为已完成的轮次，
    config 为本次运行配置，progress 为需要在恢复训练时读取的进度记录。
    同时保存随机数状态，无返回值。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    device = model.video_embedding.weight.device
    payload = {
        "epoch": epoch,
        "config": config,
        "progress": progress,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "python_rng": random.getstate(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".",
                                     suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with temporary.open("wb") as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_checkpoint(path, model, optimizer, *, config, restore_rng=True):
    """从 path 指定的检查点恢复 model 的权重及 optimizer 的参数组和状态。

    config 为本次运行配置，须与保存时一致。restore_rng 指定是否同时恢复
    Python、PyTorch 及适用的 CUDA 随机数状态。返回含 epoch、config 和 progress 的字典。
    """
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["config"] != config:
        raise ValueError("本次配置与检查点中的原配置不同")
    model.load_state_dict(payload["model_state_dict"], strict=True)
    optimizer.load_state_dict(payload["optimizer_state_dict"])
    if restore_rng:
        random.setstate(payload["python_rng"])
        torch.set_rng_state(payload["torch_rng"])
        device = model.video_embedding.weight.device
        if device.type == "cuda" and payload["cuda_rng"] is not None:
            torch.cuda.set_rng_state(payload["cuda_rng"], device)
    return {field: payload[field] for field in ("epoch", "config", "progress")}


def _compare_state(expected, actual, label):
    """递归比较参考状态 expected 和重载状态 actual，涵盖张量、容器与标量。

    label 为当前字段路径，用于定位差异。状态一致时无返回值，有差异时抛出异常。
    """
    if isinstance(expected, torch.Tensor):
        if (not isinstance(actual, torch.Tensor) or actual.dtype != expected.dtype
                or actual.device != expected.device or not torch.equal(expected, actual)):
            raise ValueError(f"重载后张量不一致: {label}")
    elif isinstance(expected, dict):
        if expected.keys() != actual.keys():
            raise ValueError(f"重载后字段不一致: {label}")
        for name, value in expected.items():
            _compare_state(value, actual[name], f"{label}.{name}")
    elif isinstance(expected, (list, tuple)):
        if type(expected) is not type(actual) or len(expected) != len(actual):
            raise ValueError(f"重载后序列不一致: {label}")
        for index, (left, right) in enumerate(zip(expected, actual)):
            _compare_state(left, right, f"{label}[{index}]")
    elif expected != actual:
        raise ValueError(f"重载后参数值不一致: {label}")


@torch.no_grad()
def verify_checkpoint(path, model, optimizer, *, config):
    """用运行配置 config 独立重载 path 指定的检查点，与参考模型 model 和优化器 optimizer 比较。

    核验模型和 Adam 状态及两条固定历史的前向分数。返回记录轮次、状态一致性、
    已有 Adam 状态的参数数量和探测分数的字典。
    """
    device = model.video_embedding.weight.device
    # 独立模型在 CPU 上初始化。隔离这次初始化对后续训练随机流的影响。
    with torch.random.fork_rng(devices=[]):
        reloaded = SASRec(**config["model_config"]).to(device)
    reloaded_optimizer = torch.optim.Adam(reloaded.parameters())
    metadata = load_checkpoint(path, reloaded, reloaded_optimizer, config=config, restore_rng=False)
    _compare_state(model.state_dict(), reloaded.state_dict(), "model")
    _compare_state(optimizer.state_dict(), reloaded_optimizer.state_dict(), "Adam")
    width = model.position_embedding.num_embeddings
    history = torch.zeros((2, width), dtype=torch.long, device=device)
    history[1, -1] = 1
    mask = history.ne(0)
    target = torch.ones(2, dtype=torch.long, device=device)
    contrast = torch.full_like(target, min(2, model.video_embedding.num_embeddings - 2))
    training = model.training
    try:
        model.eval()
        reloaded.eval()
        before = torch.stack(model(history, mask, target, contrast), dim=1)
        after = torch.stack(reloaded(history, mask, target, contrast), dim=1)
    finally:
        model.train(training)
    if not torch.isfinite(after).all() or not torch.equal(before, after):
        raise ValueError("检查点重载后的固定输入预测与保存时不一致")
    return {
        "epoch": metadata["epoch"], "model_state_equal": True, "adam_state_equal": True,
        "adam_parameters_with_state": len(reloaded_optimizer.state),
        "probe_logits_equal": True, "probe_logits": after.cpu().tolist(),
    }
