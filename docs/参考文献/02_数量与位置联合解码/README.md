# 数量与位置联合解码

[文献索引](../文献索引.md) · [联合解码专项](../../调研/SChanger-small局部变化像素数量与位置联合解码专项研究.md) · [联合分布实现](../../../models/innovations/quad.py)

A5 将一个 2×2 格的四个二值标签写成排列 x，变化像素数为 K。每个排列的分数为 u·x + βₖ。固定 β₀ 和 β₄ 为零，学习 β₁、β₂、β₃。对同一个 K 的所有排列加上相同偏置，格内的相对顺序保持不变，各种数量的概率质量随之改变。

| 原始资料 | 对照问题 |
|---|---|
| [Tarlow 等，式 1–2](https://arxiv.org/pdf/1210.4899#page=2) | 怎样把每个位置的分数与仅依赖正例数量的势函数合在一个分布中？ |
| [Swersky 等，式 1–4](https://proceedings.neurips.cc/paper_files/paper/2012/file/84fdbc3ac902561c00871c9b0c226756-Paper.pdf#page=2) | 给定 K 时，哪些位置组合仍有概率？A5 还需对 K 从 0 到 4 的五种情况求和。 |
| [Olsson 等，§3.1、图 4–5](https://openaccess.thecvf.com/content_iccv_2013/papers/Olsson_Partial_Enumeration_and_2013_ICCV_paper.pdf#page=4) | 比较重叠局部块与 A5 的不重叠格。2×2 格只有 16 个排列，可以直接枚举并边缘化。 |
| [Predict and Constrain，式 2–3](https://proceedings.mlr.press/v80/brukhim18a/brukhim18a.pdf#page=2) | 先定 K 再取前 K 个位置，与直接按位置边缘概率判定，在 K 不确定时会产生哪些差别？ |

在相同[数量监督](../../../models/losses/change.py)下比较 A2 与 A5。把混合格 F1 与纯背景 FP、纯变化 FN 放在一起，判断局部收益能否转化为全图收益。
