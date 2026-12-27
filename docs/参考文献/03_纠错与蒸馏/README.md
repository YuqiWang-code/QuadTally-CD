# 纠错与蒸馏

[文献索引](../文献索引.md) · [末级纠错与选择性蒸馏](../../调研/SChanger-small末级纠错与数量位置选择性蒸馏专项研究.md) · [单期错位](../../调研/SChanger-small单期错位与未变区域新增误报抑制专项研究.md)

教师蒸馏与翻转双视图分开评估。前者要与同位置直接学习真值比较，后者要与单视图和双视图直接平均比较。

| 原始资料 | 对照问题 |
|---|---|
| [CFPM-RP，§2.3–2.4](https://www.mdpi.com/2072-4292/18/20/3605) | 教师面对外观扰动时提供哪些纠错信息？区分外观扰动、单时相几何错位和双时相同步翻转。 |
| [MTKD，§4.2](https://arxiv.org/html/2502.13407v1#S4.SS2) · [Open-CD 实现](https://github.com/likyoo/open-cd/blob/main/opencd/models/change_detectors/mtkd.py#L84-L120) | 按样本变化比例选择教师和按格选择纠错位置，分别能定位哪一类错误？ |
| [EoCD，表 6–7](https://arxiv.org/pdf/2602.05882#page=7) | 全图蒸馏与只传递局部均值修正如何比较？同时记录教师训练成本和学生推理成本。 |
| [Better Aggregation in Test-Time Augmentation](https://openaccess.thecvf.com/content/ICCV2021/papers/Shanmugam_Better_Aggregation_in_Test-Time_Augmentation_ICCV_2021_paper.pdf#page=4) | 将翻转预测对齐后，比较直接平均和[只平移格均值](../../../models/quad_tally_cd.py)对混合格的影响。 |

组合实验见[联合解码与蒸馏](../../调研/SChanger-small局部数量位置联合解码与末级纠错蒸馏的协同研究.md)、[联合解码与错位](../../调研/SChanger-small局部数量位置联合解码与单期错位误报抑制的协同研究.md)、[蒸馏与错位](../../调研/SChanger-small末级纠错蒸馏与单期错位误报抑制的协同研究.md)和[三因素协同](../../调研/SChanger-small局部数量位置联合解码、末级纠错蒸馏与单期错位误报抑制的三因素协同研究.md)。判断纠错是否过强时，单列 A2 漏掉而 A5-17 单视图检出的混合格真阳性，计算修正后仍能检出的比例。
