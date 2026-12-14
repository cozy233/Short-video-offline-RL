"""SASRec 基线的单批训练模块，计算监督样本的 BCE 损失并执行 Adam 更新，可记录梯度和参数变化。"""

import torch
from torch import nn

from sample_rules import HISTORY_LENGTH, NO_ALTERNATIVE


def _diagnostic_inputs(rows, device):
    """从样本记录 rows 中筛出有效位置，在目标设备 device 上构造诊断用输入。

    返回初始诊断记录及四个张量（历史索引、历史掩码、目标索引、对照索引）。
    整批无有效位置时，元组的第二项为 None。
    """
    valid = []
    for row in rows:
        if "reason" not in row:
            valid.append(row)
        elif row["reason"] != NO_ALTERNATIVE:
            raise ValueError(f"Unrecognized skip reason at {row['source_id']}/{row['data_row_1based']}")
    count = len(valid)
    record = {
        "input_count": len(rows), "valid_count": count, "skipped_count": len(rows) - count,
        "history_shape": None, "history_mask_shape": None,
        "target_logits_shape": None, "contrast_logits_shape": None, "logits_finite": None,
        "loss": None, "parameter_name": "video_embedding.weight",
        "grad_max_abs": None, "parameter_delta_max_abs": None, "parameter_example": None,
        "updated": False,
    }
    if count == 0:
        return record, None

    fields = ("history_query_indices", "history_mask", "target_query_index", "contrast_query_index")
    history, mask, target, contrast = [
        torch.as_tensor([row[field] for row in valid], device=device) for field in fields
    ]
    if history.shape != (count, HISTORY_LENGTH) or mask.shape != history.shape:
        raise ValueError(f"Expected a [{count}, {HISTORY_LENGTH}] history and mask")
    if target.shape != (count,) or contrast.shape != target.shape or (target == contrast).any():
        raise ValueError("Expected a distinct target and contrast query at each effective position")
    return record, (history, mask, target, contrast)


def train_batch(model, optimizer: torch.optim.Adam, rows, *, diagnostics=True):
    """对一批有效位置的目标分数和对照分数求平均 BCE 损失，用 optimizer 对 model 执行一次 Adam 更新。

    model 是 SASRec 模型，optimizer 是对应的 Adam 优化器。diagnostics 为真时，
    rows 是可含跳过位置的样本记录列表，返回诊断字典，整批跳过时无损失或更新。
    diagnostics 为假时，rows 是模型设备上已核验的非空样本张量，依次包含历史、目标和对照索引；
    返回同设备上已脱离计算图的标量损失张量。
    """
    weight = model.video_embedding.weight
    if diagnostics:
        record, inputs = _diagnostic_inputs(rows, weight.device)
        if inputs is None:
            return record
        history, mask, target, contrast = inputs
    else:
        if (not isinstance(rows, torch.Tensor) or rows.ndim != 2
                or rows.shape[1] != HISTORY_LENGTH + 2 or not len(rows)
                or rows.device != weight.device):
            raise ValueError("Expected packed, non-empty training rows on the model device")
        history = rows[:, :HISTORY_LENGTH]
        mask = history != 0
        target, contrast = rows[:, -2], rows[:, -1]
    count = len(target)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    if diagnostics:
        target_logits, contrast_logits = model(history, mask, target, contrast)
    else:
        target_logits, contrast_logits = model(history, mask, target, contrast, check_values=False)
    if target_logits.shape != (count,) or contrast_logits.shape != target_logits.shape:
        raise ValueError("Expected one target logit and one contrast logit per effective position")
    logits = torch.stack((target_logits, contrast_logits), dim=1)
    if diagnostics and not torch.isfinite(logits).all():
        raise FloatingPointError("Non-finite target or contrast score")
    labels = torch.zeros_like(logits)
    labels[:, 0] = 1
    loss = nn.BCEWithLogitsLoss(reduction="mean")(logits, labels)
    if diagnostics and not torch.isfinite(loss):
        raise FloatingPointError("Non-finite batch loss")

    loss.backward()
    if not diagnostics:
        optimizer.step()
        return loss.detach()
    for name, parameter in model.named_parameters():
        if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
            raise FloatingPointError(f"Non-finite gradient for {name}")
    if weight.grad is None:
        raise RuntimeError("The batch loss has no gradient path to the shared video embedding")

    # 在同一张表上度量更新前后的最大差；另留一个坐标供人工逐值核对。
    before = weight.detach().clone()
    flat_index = weight.grad.abs().argmax().item()
    query, dimension = divmod(flat_index, weight.size(1))
    gradient = weight.grad[query, dimension].item()
    optimizer.step()
    with torch.no_grad():
        delta = (weight - before).abs().max()
        if not torch.isfinite(delta):
            raise FloatingPointError("Non-finite video embedding after Adam step")
        after_value = weight[query, dimension].item()
    record.update(
        history_shape=list(history.shape), history_mask_shape=list(mask.shape),
        target_logits_shape=list(target_logits.shape), contrast_logits_shape=list(contrast_logits.shape),
        logits_finite=True, loss=loss.item(), grad_max_abs=abs(gradient),
        parameter_delta_max_abs=delta.item(), updated=True,
        parameter_example={"query_index": query, "embedding_dimension_0based": dimension,
                           "gradient": gradient, "before": before[query, dimension].item(),
                           "after": after_value},
    )
    return record
