# 实验记录

[Run0 全训练集基线](Run0_baseline.md) · [Run1 配对比较](v1_quadtally/Run1_设计与执行记录.md) · [长期指标表](../experiment_metrics.xlsx)

每轮在启动前记录数据版本、来源图划分、初始化、结构、种子、步数、选择规则和对照。执行后保留实际的配置、曲线、最优及末步检查点位置、异常中止情况、完整组别和下一步判断。

验证按全量像素累计 TP、FP、FN、TN，计算 Recall、Precision、OA、F1、IoU、Kappa。全图 F1 未舍入值严格提高时更新 best，末步结果单列。每个 2×2 格按真值数量 K 分类，另报 K=0 的误报数、K=4 的漏检数、混合格 F1 与误差明细。

试验结果保存在 `outputs/<version>/<run>/<dataset>/`。完整轮次由 `python tools/collect_metrics.py` 归集。调研窗口的诊断结果单列于“目标与参考”。
