# 短视频推荐：数据处理与离线强化学习设计

本项目从用户观看日志构造每次推荐之前可用的历史，按固定用户组及时间窗口划分数据，再生成训练视频库、合法候选、用户特征和会话资格。当前已完成前两阶段的数据处理、全量复现与建模设计。SASRec、CQL 的正式训练及模型评估属于后续阶段。

## 数据集

使用 KuaiRec 短视频推荐数据集。原始主交互表包含 7,176 位用户、10,728 个视频和 12,530,806 条观看记录。全量处理使用压缩包内的 `big_matrix.csv`、`item_categories.csv`、`item_daily_features.csv` 和 `user_features.csv`。[下载 KuaiRec 完整数据集（ZIP）](https://zenodo.org/records/18164998/files/KuaiRec.zip) · [作者的数据说明](https://kuairec.com/#download-the-data)

## 查看代码与结果

| 内容 | 入口 |
| --- | --- |
| 全流程入口和运行说明 | [run.py](第二阶段/数据处理/run.py) · [从原始 CSV 复现](第二阶段/数据处理/从原始CSV复现.md) |
| 清洗、划分与特征 | [原始数据重建流程](第二阶段/数据处理/rebuild_from_csv.py) · [核心清洗](第二阶段/数据处理/clean.py) · [特征生成](第二阶段/数据处理/raw_features.py) |
| 技术方案 | [第一阶段项目详细技术方案](第一阶段/项目详细技术方案_2026-11-30.md) |
| 统计结果与强化学习设计 | [数据统计分析报告](第二阶段/数据统计分析报告.md) · [强化学习建模要素设计说明](第二阶段/强化学习建模要素设计说明_2026-12-07.md) |
| 本周验收 | [第7天交付与一致性核对](第二阶段/第7天交付与一致性核对_2026-12-07.md) · [全量复现结果与输入指纹](verification/week2-reproduction.json) |

## 用原始 CSV 复现全量结果

使用 Python 3.11 或更高版本，仅需标准库。解压数据集，将 `KuaiRec 2.0/data/` 里的上述四份 CSV 放在仓库的 `第二阶段/raw/`，在仓库根目录执行以下命令。输出目录应为空，请预留至少 40 GB 空间。[已验收版本的四表 SHA-256](verification/week2-reproduction.json)

```shell
cd "第二阶段/数据处理"
python -B -X utf8 run.py --raw-dir "../raw" --output-dir "../../week2-result"
```

已验收的全量运行产生 **11,562,780 条清洗后交互**、**6,496,786 条筛选后训练交互**、**7,261 个视频动作**和 **7,371,968 个原目标的推荐前特征**。与现有基准的 96 项对账全部通过，包括 52 项完整文件 SHA-256 比较。[验收摘要](verification/week2-reproduction.json)
