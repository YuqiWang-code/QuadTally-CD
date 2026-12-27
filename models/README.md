# 模型与训练入口

`model.build_model(variant, pretrained)` 支持 `a0`、`a1`、`a2`、`a5` 和 `a5_17`。训练入口强制加载 IAILD 单时相权重，按结构移除末级参数。A1 只保留原融合卷积的前四个输入通道。用 `build.load_model(path, device)` 重建已训练模型。

| 文件 | 职责 |
|---|---|
| [backbones/schanger.py](backbones/schanger.py) | 共享编码器、双时相交互、四级与五级解码、单时相迁移 |
| [quad_tally_cd.py](quad_tally_cd.py) | 浅层差分、第四级特征融合、四位置轻头、双视图推理 |
| [innovations/quad.py](innovations/quad.py) | 16 个状态的精确边缘化、非对称修正、学生投影 |
| [innovations/calibration.py](innovations/calibration.py) | 留出图上的最小余量保护与下调投影 |
| [losses/change.py](losses/change.py) | 深监督及全格、混合格数量 NLL |
| [data/](data/) | A/B/label 配对、训练增强、分时相归一化与来源划分 |
| [metrics.py](metrics.py) | 全局六指标及真值格误差 |
| [train.py](train.py)、[engine.py](engine.py)、[test.py](test.py) | 训练、验证、固定检查点评测 |

输入为两张 `[B,3,H,W]` RGB 张量，标签为 `[B,H,W]`。每格的四个位置按左上、右上、左下、右下排列。给定位置分数 u 和数量偏置 β，每个二值排列 x 的能量为 u·x + βₖ，其中 K 是格内正像素数，β₀ = β₄ = 0。对 16 种排列归一化后求位置和数量的边缘分布。

`QuadTallyCD.forward` 返回最终 logits、辅助图、数量对数概率与校准特征。双视图先翻回第二次输出，再按格计算均值差 δ。修正量为 0.4 × [max(δ,0) + (1−M) min(δ,0)]，M 为校准前的混合格概率。四个位置加上同一个修正量，排序分数可超出 [0,1]。
