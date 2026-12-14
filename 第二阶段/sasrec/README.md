# SASRec 运行说明

## 首轮正式训练的设备约定（2026 年 12 月 10 日确认）

| 环节 | 约定 |
| --- | --- |
| 全量监督样本生成 | 用 CPU 运行 `generate_samples.py`。 |
| 正式训练与验证打分 | 使用本机 Conda 环境 `9517_fuxian`。将 SASRec 模型和每批参与计算的输入张量放到 `cuda`，在 GPU 上训练，并对验证位置的全部合法候选打分。 |
| 运行记录 | 正式运行时，在日志中写明实际使用的 Conda 环境、PyTorch 版本、CUDA 版本、模型所在设备和显卡型号。 |

12 月 10 日已核验本机 NVIDIA GeForce RTX 5070 Ti Laptop GPU（显存 12,227 MiB）。上述环境使用 PyTorch `2.7.1+cu128`（CUDA 12.8），已在该显卡上完成张量运算。12 月 9 日的[三批次调试记录](verification/2026-12-09/training_debug.json)使用 CPU。正式训练与验证的实际设备和结果以各次运行日志为准。

## 首轮训练与中断恢复

从项目根目录，在 `9517_fuxian` 环境执行下列命令。入口默认读取[首轮配置](baseline_ge2_config.json)和第二步生成的全量样本。新运行使用新的输出目录。

```powershell
python -B -u ".\第二阶段\sasrec\train.py" --output ".\output\sasrec\2026-12-10-freq2\train"
```

每轮按样本文件顺序遍历全部有效位置，最后不足 32 条的批次照常更新。轮平均损失按各批实际有效样本数加权。初始权重先做一次验证以供对照。各训练轮次在相同可评分位置上对当日全部合法候选排序，先在用户内取平均，再对有可评分位置的用户等权平均。以用户等权 NDCG@10 最高的已训练轮次保存最优检查点，同值保留较早轮次。

输出中的 `run.json` 记录初始和逐轮验证、样本数、Adam 步数、训练耗时、首次重载核验和文件指纹。`latest.pt` 保存最近完成的训练轮次，`best.pt` 保存选中的轮次。若运行中断，在原命令末尾加 `--resume`。入口核对代码、配置和样本指纹，并从最近完成的轮次恢复模型及 Adam 状态，重新处理被中断的轮次。

若第 3 轮验证 NDCG@10 仍改善且决定续到总计 5 轮，用原始三轮目录作输入，并另选输出目录。续训会恢复第 3 轮的权重和 Adam 动量，继承前三轮最佳检查点，按同一规则比较第 4、5 轮。

```powershell
python -B -u ".\第二阶段\sasrec\train.py" --extend-from ".\output\sasrec\2026-12-10-freq2\train" --output ".\output\sasrec\2026-12-10-freq2\train_to5"
```

若这段续训中断，使用 `--resume --output ".\output\sasrec\2026-12-10-freq2\train_to5"` 从该目录的轮末检查点恢复。

## 验证集调参、初始权重复评与测试集单次评估（2026 年 12 月 13 日）

在相同 ≥2 次门槛、冻结数据与全量监督样本下，单变量比较了配置 B（[tuning_ge2_emb64_config.json](tuning_ge2_emb64_config.json)，仅改 `embedding_dim=64`、5 轮）与配置 C（[tuning_ge2_lr0005_config.json](tuning_ge2_lr0005_config.json)，仅改 `learning_rate=0.0005`、5 轮）：

```powershell
python -B -u ".\第二阶段\sasrec\train.py" --config ".\第二阶段\sasrec\tuning_ge2_emb64_config.json" --output ".\output\sasrec\2026-12-13-freq2-emb64\train"
python -B -u ".\第二阶段\sasrec\train.py" --config ".\第二阶段\sasrec\tuning_ge2_lr0005_config.json" --output ".\output\sasrec\2026-12-13-freq2-lr0005\train"
```

- **五组权重复评与初始差距核对**（输出至 `verification/2026-12-13/initial_vs_trained.json`）：

```powershell
python -B -u ".\第二阶段\sasrec\initial_gap_check.py"
```

- **冻结基线（配置 B 第 4 轮）测试集单次评估**（输出至 `output/sasrec/2026-12-13-freq2-emb64/test/test_evaluation.json` 及 `verification/2026-12-13/test_evaluation.json`，默认拒绝覆盖已有结果）：

```powershell
python -B -u ".\第二阶段\sasrec\evaluate_test.py"
```

- **单元测试**（共 30 项）：

```powershell
python -B -m unittest discover -s "第二阶段/sasrec" -p "test_*.py" -v
```

> 注：2026 年 12 月 13 日完成上述全部运行与验收后，按老师要求统一补全了代码模块及函数中文注释，当前工作区脚本指纹较运行期有所更新；训练及评估实跑时的原版代码已完整封存于 `output/sasrec/.../source/` 目录。详细分析见 [SASRec 基线离线效果评估报告](../SASRec基线离线效果评估报告_2026-12-13.md)。
