# 基线与训练策略

[文献索引](../文献索引.md) · [源码与权重调研](../../调研/SChanger-small源码解析与轻量化创新实验设计.md) · [本项目骨干](../../../models/backbones/schanger.py)

按 A0、A1、A2、A5 的顺序拆分实验。A0 与 A1 衡量删除末级的影响，A1 与 A2 衡量补回轻头的作用，A2 与 A5 比较数量偏置带来的变化。

| 原始资料 | 配对时对照的细节 |
|---|---|
| [SChanger 论文](https://arxiv.org/html/2503.20734) · [解码输出与融合](https://github.com/zhouziyu-cn/SChanger/blob/main/cd/SChanger.py#L463-L535) | A0 保留五级预测。A1 去掉全分辨率末级，沿用前四级对应的融合权重。 |
| [训练入口](https://github.com/zhouziyu-cn/SChanger/blob/main/train.py#L578-L585) · [IAILD 单时相权重](https://huggingface.co/Zy-Zhou/schanger/blob/main/schanger_small_pretrain.pth) | 四组均在创建 AdamW 前迁移权重。严格配对还要保证同种子 A2、A5 的共有新层起点一致。 |
| [LEVIR 成品权重](https://huggingface.co/Zy-Zhou/schanger/blob/main/schanger_small_levir.pth) | 用于调研中的冻结特征和直接删级对照。独立重训的 A1 从 IAILD 起步。 |
| [训练配置](https://github.com/zhouziyu-cn/SChanger/blob/main/training_configs.json) · [LEVIR 归一化](https://github.com/zhouziyu-cn/SChanger/blob/main/evaluation/normalization/levir.json) | 按时相核对输入统计量。步数、预热、评测间隔和来源划分按本项目计划固定。 |

对照 [Run1 计划](../../experiments/v1_quadtally/Run1_plan.json)和 [Run2 计划](../../experiments/v1_quadtally/Run2_plan.json)时，同时记录种子集合、初始化方式与确定性设置。
