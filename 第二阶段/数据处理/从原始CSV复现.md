# 从四份原始 CSV 生成第二周数据与特征

原始输入来自 KuaiRec。[下载 KuaiRec 完整数据集（ZIP）](https://zenodo.org/records/18164998/files/KuaiRec.zip) · [作者的数据说明](https://kuairec.com/#download-the-data)

下载后打开 `KuaiRec 2.0/data/`。四份输入 CSV 在官方 ZIP 中的未压缩字节数与 CRC32 已逐一匹配本项目使用的原表。需要核验解压文件时，可以对照[项目登记的四表 SHA-256](../../verification/week2-reproduction.json)。

使用 Python 3.11 或更新版本的标准库。克隆或下载本仓库后进入 `第二阶段/数据处理`（能看到 `run.py`）打开终端，再运行下文命令。准备两个路径：`--raw-dir` 指向直接包含以下四个文件的目录，`--output-dir` 指向一个新的或空的目录。两个目录应彼此独立。输出包含完整中间表，请预留至少 40 GB 可用空间。

| 文件 | 用途 |
| --- | --- |
| big_matrix.csv | 主交互、精确时间、分组、目标登记、质量检查和逐位置追溯 |
| item_categories.csv | 视频类别与多标签编码 |
| item_daily_features.csv | 日级统计、视频属性及上传日期核查 |
| user_features.csv | 静态画像的字段、数值和历史可用性核查。模型输入沿用已确认的近期行为特征。 |

全量命令示例中的 `../raw` 对应仓库中的 `第二阶段/raw`。可以将 `--raw-dir` 和输出路径换成自己的绝对路径。

```powershell
python -B -X utf8 run.py --raw-dir "../raw" --output-dir "../../week2-result"
```

成功时输出目录有 `completed.json`；遇到错误可从终端和 `failure.json` 查看失败阶段。已有产出会保留，重新执行请指定新目录。

| 输出位置 | 可以检查的内容 |
| --- | --- |
| statistics/ | 从原始视频日表重算的日级汇总及从原始用户表生成的画像核查 |
| upstream/ | 规范身份和时间、固定分组、原目标与无目标用户登记、逐原位置质量标记 |
| core/ | `quality.csv` 是质量处理后全量记录，`filtered_train.csv` 是一次筛选后的训练交集。四范围统计在 `metrics_summary.csv` 和 `六项统计结果.json` |
| attributes/、library/ | 每视频属性、冻结训练视频库、动作和查询索引、特殊编码 |
| candidates/、coverage/ | 按推荐日的合法候选、逐原目标的合法性、覆盖及原因 |
| features/ | `history_events.csv.gz` 保存允许历史，`target_features.csv.gz` 保存每个原目标的10条历史引用、近期统计、5天偏好及缺失标记 |
| day5/ | `sessions.csv.gz` 为原会话观察段，`training_positions.csv.gz` 为合格训练代表位置，`positions.csv.gz` 和 `users.csv` 记录原位置资格及固定用户覆盖 |

`started.json` 保存 Python 版本、四份原始文件的 SHA-256、代码指纹、时间切点和训练筛选规则。`core_config.json` 绑定本次重新生成的前置表。`core/check.stage.json` 记录核心处理的独立核算，`history_threshold.json` 记录从本次训练交集复算的稀疏历史阈值。每次运行在自己的输出目录登记实际时间和文件路径。

在相同版本的完整原始文件上，四范围的交互数依次为 12,530,806、11,562,780、6,497,365、6,496,786。冻结视频库有 7,261 个动作。全部 7,371,968 个原目标各有特征登记。训练分区的 270,640 个会话观察段中有 118,653 个合格段，对应 1,671,142 个代表步。
