# Short-Video Offline RL

基于离线强化学习的短视频内容长期价值推荐策略研究。

本项目基于 KuaiRec 数据集，使用 SASRec 构建序列推荐基线，并探索通过 Conservative Q-Learning（CQL）优化用户的长期累计回报。

目前已完成数据处理、强化学习建模设计及 SASRec 基线训练与评估，CQL 待实现。

## Dataset

[KuaiRec](https://kuairec.com/) · 7,176 users · 10,728 videos · 12,530,806 interactions

## Results

| Model | Recall@10 | NDCG@10 | Test Coverage |
|---|---:|---:|---:|
| SASRec | 0.014825 | 0.006662 | 24.81% |
| CQL | — | — | — |

## Getting Started

- [环境依赖](https://github.com/cozy233/Short-video-offline-RL/blob/main/requirements.txt)
- [数据处理与复现](https://github.com/cozy233/Short-video-offline-RL/blob/main/第二阶段/数据处理/从原始CSV复现.md)
- [SASRec 训练与评估](https://github.com/cozy233/Short-video-offline-RL/blob/main/第二阶段/sasrec/README.md)

## Documentation

- [业务与技术调研报告](https://github.com/cozy233/Short-video-offline-RL/blob/main/第一阶段/业务与技术调研报告_2026-11-30.md)
- [项目详细技术方案](https://github.com/cozy233/Short-video-offline-RL/blob/main/第一阶段/项目详细技术方案_2026-11-30.md)
- [数据统计分析报告](https://github.com/cozy233/Short-video-offline-RL/blob/main/第二阶段/数据统计分析报告.md)
- [强化学习建模要素设计说明](https://github.com/cozy233/Short-video-offline-RL/blob/main/第二阶段/强化学习建模要素设计说明_2026-12-07.md)
- [SASRec 基线离线效果评估报告](https://github.com/cozy233/Short-video-offline-RL/blob/main/第二阶段/SASRec基线离线效果评估报告_2026-12-13.md)
