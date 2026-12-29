# 实验输出

[Run3-C](../docs/experiments/v1_quadtally/Run3-C_执行记录.md) 的 [A2-mid 训练配置](v1_quadtally/Run3-C_A2_LEVIR_seed36_strict/LEVIR-CD-256/config.json)和[模型规模](v1_quadtally/Run3-C_A2_LEVIR_seed36_strict/LEVIR-CD-256/complexity.json)保存在训练组目录。相同版本下的 `Run3-C_queue_state.json` 与 `Run3-C_logs/` 记录队列和训练过程。第 49,500 步后，`Run3-C_screen_report.json` 记录九路验证、15 项配对差值、主次判定及五路计时。

[Run3-B 配对报告](v1_quadtally/Run3-B_screen_report.json)包含 fit 类别分布、dev 六档选择、四条冻结读出与五条参照的验证结果、原图计数、13 项配对区间和共享环境计时。运行日志与状态在 `v1_quadtally/Run3-B_logs/` 和 `v1_quadtally/Run3-B_queue_state.json`。见[执行记录](../docs/experiments/v1_quadtally/Run3-B_执行记录.md)和[结果复盘](../docs/experiments/v1_quadtally/Run3-B_结果复盘.md)。

[Run3-A](../docs/experiments/v1_quadtally/Run3-A_执行记录.md) 低权重训练使用 `v1_quadtally/Run3-A_{A2,A5}_LEVIR_seed36_strict/`。队列状态与日志位于同一版本的 `Run3-A_queue_state.json` 与 `Run3-A_logs/`。[十四路报告](v1_quadtally/Run3-A_screen_report.json)包含卡 0 训练、卡 1 评测版本、跨阶段计数核对、来源图配对区间和候选判定。[真实 K 排序诊断](v1_quadtally/Run3-A_ranking.json)单列十二路混合格统计，详见[Run3-A 复盘](../docs/experiments/v1_quadtally/Run3-A_结果复盘.md)。

`v0_baseline/` 和 `v1_quadtally/` 分别存放全训练集参照与配对实验。每组在 `<版本>/<轮次_组别_数据集_种子_协议>/<数据集>/` 下保存 `config.json`、`complexity.json`、`train_log.csv`、`summary.json`。固定检查点评测与诊断另存 JSON。模型权重位于独立的服务器检查点目录。

Run2-A 的队列状态、日志与实验报告分别位于版本目录下的 `Run2-A_queue_state.json`、`Run2-A_logs/` 与 `Run2-A_screen_report.json`。中断期间的 summary 对应最近验证，续训步数以独立权重目录的 last 为准。机器环境日志、实时进程状态与调度日志保存在本地和服务器，公开实验记录单列提交与启动信息。

[七路报告](v1_quadtally/Run2-A_screen_report.json)记录 dev 强度、末步六指标、分区错误和延迟判定。[来源配对报告](v1_quadtally/Run2-A_source_pairs.json)按相同顺序保存五种不同预测在 64 对验证原图上的混淆计数及重采样区间。解释见[Run2-A 复盘](../docs/experiments/v1_quadtally/Run2-A_结果复盘.md)。

[Run2-B](../docs/experiments/v1_quadtally/Run2-B_执行记录.md) 的 A2-off、A5-off 对应 `Run2-B_A2_LEVIR_seed36_strict` 和 `Run2-B_A5_LEVIR_seed36_strict`。队列状态与日志在 `v1_quadtally/Run2-B_queue_state.json` 和 `v1_quadtally/Run2-B_logs/`。[八路报告](v1_quadtally/Run2-B_screen_report.json)汇总六组训练的最佳与末步指标、八路重评、配对差值及判定。详见[同期比较与复盘](../docs/experiments/v1_quadtally/Run2-B_结果复盘.md)。
