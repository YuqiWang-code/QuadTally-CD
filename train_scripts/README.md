# 启动脚本

[Run0](v0_baseline/Run0/README.md) 使用完整训练集建立四数据集 A0 参照。[Run1](v1_quadtally/Run1/README.md) 使用按来源分组的 LEVIR 训练集进行四组配对比较。两轮都以 256×256 RGB 图像对为输入。

通用入口为 [common.sh](common.sh)。在项目根目录用 Bash 启动，`GPU` 指物理卡号，`DRY_RUN=1` 只显示命令。输出与权重位置可通过环境变量指定，详见[服务器说明](../docs/QuadTally-CD_服务器环境与数据说明.md)。

[Run2](v1_quadtally/Run2/README.md) 使用三种子严格配对队列，支持显存等待、断点恢复、重试、自动汇总、同召回诊断和交错测速。新任务从服务器的 `current` 进入，恢复时使用该任务的原始发布目录。
