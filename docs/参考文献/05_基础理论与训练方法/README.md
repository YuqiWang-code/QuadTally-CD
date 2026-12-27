# 基础理论与训练方法

[文献索引](../文献索引.md) · [17 参数局部校准](../../调研/SChanger-small之A5保留混合格收益与降低纯背景误报的专项研究.md) · [同召回纠错](../../调研/SChanger-small之A5同召回下纯背景误报与纯变化漏检的联合优化研究.md)

固定阈值回答默认预测是否改善。使用当前标签对齐召回可以诊断排序变化。可部署的阈值在训练来源留出的开发集上选定，模型和阈值冻结后再评测测试集。

| 原始资料 | 对照问题 |
|---|---|
| [RankSEG，定理 1](https://www.jmlr.org/papers/volume24/22-0712/22-0712.pdf#page=5) | 将位置排序和预测前景数量拆开，区分少报背景与整体减少前景预测。 |
| [分位数约束分类](https://arxiv.org/pdf/1803.00067#page=4) · [Kumar 等，§3.2](https://proceedings.mlr.press/v139/kumar21b/kumar21b.pdf#page=3) | 以正样本分数确定召回工作点时，如何区分当前样本上的诊断结果与新样本上的实际召回？ |
| [RankReg](https://openaccess.thecvf.com/content/CVPR2023/papers/Mohammadi_Ranking_Regularization_for_Critical_Rare_Classes_Minimizing_False_Positives_at_CVPR_2023_paper.pdf#page=3) · [像素曲线实现](https://github.com/SegmentMeIfYouCan/road-anomaly-benchmark/blob/master/road_anomaly_benchmark/metrics/pixel_classification_curves.py#L52-L127) | 对齐到相同目标召回时，连同误报报告实际达到的召回，特别关注阈值处的并列分数。 |
| [Bernhard 等，细粒度分割误差](https://openaccess.thecvf.com/content/WACV2024/papers/Bernhard_Whats_Outside_the_Intersection_Fine-Grained_Error_Analysis_for_Semantic_Segmentation_WACV_2024_paper.pdf#page=3) | 全图指标相近时，按真值格内正像素数拆分误差，找出纯背景、混合格与纯变化格的得失。 |

[指标实现](../../../models/metrics.py)负责累计全局混淆矩阵。用[诊断工具](../../../tools/diagnose_v1.py)比较工作点时保留阈值来源，按[校准流程](../../../tools/calibrate.py)分开拟合与选强度的数据。
