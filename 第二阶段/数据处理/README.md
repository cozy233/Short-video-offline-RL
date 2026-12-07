# 第二阶段数据处理

入口 `run.py --raw-dir` 从四份原始 CSV 依次生成标准化交互、训练集、冻结视频库、推荐候选、用户特征和会话资格。实现使用 Python 3.11 及以上版本的标准库。

## 运行合成小样

从仓库根目录执行以下命令。小样只使用仓库内四张表的字段名，生成 16 条合成交互，断言合并、划分、历史顺序、动作编码和完整会话的结果。为每次执行选择一个尚未创建的工作目录。

```shell
cd "第二阶段/数据处理"
python -B -X utf8 tests/test_from_raw_cli.py --source-headers tests/fixtures/headers --work-dir "../../week2-smoke"
```

成功时终端显示 `PASS: raw CLI, merge, split, history, filtered actions and complete session`。质量处理后保留 15 条交互，训练交集有 5 条，一次低频筛选后有 4 条。

## 运行完整数据集

在同一代码目录执行以下命令。将 `../raw` 换成实际存放四份 CSV 的目录，`../../week2-result` 换成新的空输出目录。文件名、输入用途及输出位置见[从原始 CSV 复现](从原始CSV复现.md)。

```shell
python -B -X utf8 run.py --raw-dir "../raw" --output-dir "../../week2-result"
```

## 阅读代码

| 处理步骤 | 实现与说明 |
| --- | --- |
| 从原始表开始，串联各阶段 | [命令入口](run.py) · [全流程调度](rebuild_from_csv.py) |
| 身份与时间、用户分组、原目标及质量标记 | [前置计算](raw_inputs.py) · [计算模块](raw_processors/) |
| 视频日表和用户画像的可用性核查 | [原表统计](raw_statistics.py) |
| 清洗、推荐前历史、训练筛选和四范围六项统计 | [清洗](clean.py) · [历史](history.py) · [训练频次](frequency.py) · [基础统计](stats.py) |
| 视频属性、动作编码与合法候选 | [视频属性](视频属性字段说明.md) · [视频库与编码](视频库与编码字段说明.md) · [候选规则](统一合法候选规则说明.md) |
| 用户侧特征、候选覆盖与完整会话 | [下游调度](raw_features.py) · [用户特征字段](用户特征字段与运行说明.md) · [覆盖与原因](候选覆盖与原因重叠口径.md) · [会话资格](day5_completion.py) |
| 对比两次全量生成结果 | [结果比较程序](compare_raw_rebuild.py)，运行时需要两侧已生成的数据 |
