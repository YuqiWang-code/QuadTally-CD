# 模型与训练入口

`model.build_model(variant, pretrained)` 支持 `a0`、`a1`、`a2`、`a5` 和 `a5_17`。训练入口强制加载 IAILD 单时相权重，按结构移除末级参数。A1 只保留原融合卷积的前四个输入通道。用 `build.load_model(path, device)` 重建已训练模型。

| 文件 | 职责 |
|---|---|
| [backbones/schanger.py](backbones/schanger.py) | 共享编码器、双时相交互、四级与五级解码、单时相迁移 |
| [quad_tally_cd.py](quad_tally_cd.py) | 浅层差分、第四级特征融合、四位置轻头、双视图推理 |
| [innovations/quad.py](innovations/quad.py) | 16 个状态的精确边缘化、非对称修正、学生投影 |
| [innovations/calibration.py](innovations/calibration.py) | 留出图上的最小余量保护与下调投影 |
| [innovations/run2a.py](innovations/run2a.py) | A5 位置直出、固定插值和格级门控。强度为 0 时移除数量头及联合归约 |
| [losses/change.py](losses/change.py) | 深监督及全格、混合格数量 NLL |
| [data/](data/) | A/B/label 配对、训练增强、分时相归一化与来源划分 |
| [metrics.py](metrics.py) | 全局六指标及真值格误差 |
| [experiment.py](experiment.py) | 计划种子、输出路径、版本与 JSON 写入 |
| [resume.py](resume.py) | 断点、优化器、随机状态、采样位置和验证结果恢复 |
| [train.py](train.py)、[engine.py](engine.py)、[test.py](test.py) | 训练、验证、固定检查点评测 |

输入为两张 `[B,3,H,W]` RGB 张量，标签为 `[B,H,W]`。每格的四个位置按左上、右上、左下、右下排列。给定位置分数 u 和数量偏置 β，每个二值排列 x 的能量为 u·x + βₖ，其中 K 是格内正像素数，β₀ = β₄ = 0。对 16 种排列归一化后求位置和数量的边缘分布。

`QuadTallyCD.forward` 返回最终 logits、辅助图、数量对数概率与校准特征。双视图先翻回第二次输出，再按格计算均值差 δ。修正量为 0.4 × [max(δ,0) + (1−M) min(δ,0)]，M 为校准前的混合格概率。四个位置加上同一个修正量，排序分数可超出 [0,1]。

## Run3-A 格内读出

[CenteredReadout](innovations/run3a.py) 用联合分数 z 减去格内 z − u 的均值，保留原位置分数 u 的平均 logit 和 z 的两两差值。训练计划中的 `mixed_weight` 控制 `step > mixed_after` 后的额外混合格损失系数，Run3-A 设为 0.01。历史计划默认 0.1。该字段随配置与训练断点保存。

## Run3-B 冻结数量决策

[DecisionModel](innovations/run3b.py) 从 A2-low 读取四位置分数和 16 通道特征，输出单视图二值掩码。B0 保持原始阈值，B1 使用已有数量分布的下中位数，B2 从独立的 85 参数数量头读取下中位数。B3 使用 dev 锁定的最小预期数量误差降幅决定是否采用 B2。等分位置按行优先选取。见[冻结方案](../docs/experiments/v1_quadtally/Run3-B_实验方案.md)。

## Run3-C 中间强度监督

[A2-mid](../docs/experiments/v1_quadtally/Run3-C_实验方案.md) 沿用 A2 和 `change_loss`。从第 9,901 步启用 `mixed_weight=0.03`，保留 0.2 全格项。末步按 Run3-B 的 B0 和 B1 读出，使用同一份模型参数。B1 直接从 A2 的 `logq` 取数量下中位数。

## Run4-A 候选分支

[CellContext](innovations/run4a.py) 接收第 4、5 级双时相编码特征与格网尺寸，返回每格 1 个偏移。反馈版本另用原始四位置分数 u。[BoundaryDetail](innovations/run4a.py) 使用浅层绝对差 e、四位置头特征 h 与 u，返回每格 4 个修正量。默认版本乘局部概率极差并去除格内均值。方向对照按 8 个邻居与中心的概率差聚合，Di 在同一像素的 8 个方向共享一个系数，Dn 分方向预测。两支都以原始分数为输入，组合式为 `z = u + g + Δ`。

[冻结分支对照](../docs/experiments/v2_quadtally/Run4-A_冻结分支对照.md)单独拟合分支，用 `python -B -m tools.run4a_cost` 核算整网开销。全网训练入口仍按原有模型登记表执行。

## 配对与断点

`build_model(..., paired_init=True)` 从同种子、已载入 IAILD 的完整 A0 取公共参数，包含单时相权重缺少的时相融合层。模型初始化与训练采样各自设种子。严格计划在需要梯度时采用可分离的双线性插值和按数量索引的负对数似然。

`python -m models.train` 接受 `--plan`、`--variant`、`--seed`、`--resume auto`。默认保护已有结果。自动续训恢复模型、AdamW、学习率对应步数、Python、NumPy、Torch 和 CUDA 的随机状态。从当前轮首的采样状态重新读取已消费批次，重建各 worker 的增强序列，直接从下一批更新。保持训练版本、数据清单、设备类型、worker 数和核心训练设置相同。重新读取数据不会重复执行优化器更新。

每个断点先写临时文件，再原子替换 `last.pth`。最近验证记录和最佳模型一并保存。恢复时按该记录重建 CSV、summary 与 best 权重。旧版 Run1 的 `last.pth` 可用于推理和校准。
