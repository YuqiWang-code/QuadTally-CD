# 启动脚本

[Run0](v0_baseline/Run0/README.md) 使用完整训练集建立四数据集 A0 参照。[Run1](v1_quadtally/Run1/README.md) 使用按来源分组的 LEVIR 训练集进行四组配对比较。两轮都以 256×256 RGB 图像对为输入。

通用入口为 [common.sh](common.sh)。在项目根目录用 Bash 启动，`GPU` 指物理卡号，`DRY_RUN=1` 只显示命令。输出与权重位置可通过环境变量指定，详见[服务器说明](../docs/QuadTally-CD_服务器环境与数据说明.md)。
