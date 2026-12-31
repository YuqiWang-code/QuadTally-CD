# 启动脚本

[Run0](v0_baseline/Run0/README.md) 使用完整训练集建立四数据集 A0 参照。[Run1](v1_quadtally/Run1/README.md) 使用按来源分组的 LEVIR 训练集进行四组配对比较。两轮都以 256×256 RGB 图像对为输入。

通用入口为 [common.sh](common.sh)。在项目根目录用 Bash 启动，`GPU` 指物理卡号，`DRY_RUN=1` 只显示命令。输出与权重位置可通过环境变量指定，详见[服务器说明](../docs/QuadTally-CD_服务器环境与数据说明.md)。

[Run4-B0](v2_quadtally/Run4-B0/README.md) 固定物理 GPU 0，串行训练 42、73 各五组，自动重放种子 36 与两次复验。

[Run4-A](v2_quadtally/Run4-A/README.md) 在物理 GPU 0 串行运行六个单独对照及一个锁定组合，随后执行十九路末步重放和交错测速。启动前核对 Run3-C 归档，预览用 `DRY_RUN=1 bash train_scripts/v2_quadtally/Run4-A/queue.sh`。

[Run2-A](v1_quadtally/Run2-A/README.md) 固定物理 GPU 1，按 A0、A1、A2、A5 的顺序完成严格配对训练，随后锁定三种读出并自动执行七路验证和测速。新任务从服务器的 `current` 进入，恢复时使用该任务的原始发布目录。

[Run2-B](v1_quadtally/Run2-B/README.md) 固定物理 GPU 0，依次训练 A2-off、A5-off。完成后在卡 0 重评 Run2-A 与 Run2-B 共八条路径，按来源图配对汇总并交错测速。训练版本与日志见[执行记录](../docs/experiments/v1_quadtally/Run2-B_执行记录.md)。

[Run3-A](v1_quadtally/Run3-A/README.md) 在物理 GPU 0 依次训练 A2-low、A5-low，十四路验证和交错测速在物理 GPU 1 同场完成。参见[方案](../docs/experiments/v1_quadtally/Run3-A_实验方案.md)和[执行记录](../docs/experiments/v1_quadtally/Run3-A_执行记录.md)。

[Run3-B](v1_quadtally/Run3-B/README.md) 在物理 GPU 1 冻结 A2-low，执行数量头拟合、开发集锁定、四路数量决策与五条历史对照的配对评测和计时。

[Run3-C](v1_quadtally/Run3-C/README.md) 在物理 GPU 1 训练一组 A2-mid，第 9,901 步起额外监督权重为 0.03。第 49,500 步后自动重评两档监督下的 B0 与 B1 及五条历史参照。
