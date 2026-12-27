# QuadTally-CD 项目约定

项目入口为 [README](README.md)、[最新进展](docs/最新进展.md)、[服务器环境与数据](docs/QuadTally-CD_服务器环境与数据说明.md) 和 [Run1 记录](docs/experiments/v1_quadtally/Run1_设计与执行记录.md)。

## 研究主线

- 全监督 RGB 二值变化检测。正式网络类为 `models.quad_tally_cd.QuadTallyCD`。A5 联合解码，A5-17 增加局部校准，双视图只改格均值。学生模块位于 `models/innovations/quad.py`。
- 第一轮用 A0、A1、A2、A5 配对比较。按 `docs/experiments/v1_quadtally/Run1_plan.json` 固定种子、预算和划分。IAILD 初始化在 AdamW 创建前完成。A5-17 只用训练来源中的 fit 拟合、dev 选强度。
- [Run2-A](docs/experiments/v1_quadtally/Run2-A_设计与执行记录.md)仅在 RSML-3 物理 GPU 1 上执行。按种子复制公共参数，四次训练、七路末步比较，best 单列。冻结读出只在 fit 拟合、dev 选强度。训练和续训使用同一物理发布目录，B、C 阶段独立安排。
- 验证阶段报告全局混淆矩阵导出的六指标、混合格 F1、纯背景 FP 和纯变化 FN。固定阈值、按标签对齐召回、开发集锁定阈值三种口径分开报告。冻结模型和阈值后才用 test。
- 调研窗口、冒烟结果和独立重训各自独立记录。保留全部对照组、种子和未改善的结果。

## 工程入口

- [模型说明](models/README.md)、[脚本说明](train_scripts/README.md)、[工具说明](tools/README.md) 分别维护代码接口、训练路径与日常操作。正式实验按 `版本/Run/数据集` 保存。
- 服务器为 RSML-3，环境 `quadtallycd`。使用共享 GPU 前先看实时占用。模型权重留在指定检查点目录。连接配置、数据、权重和缓存不进 Git。
- 变更模型或训练代码时用 `python -m pytest tests -q` 检查对应行为。骨干或数据接口变化时，运行 `python -m tools.smoke_check` 检查真实输入与预训练载入。脚本变更用 `DRY_RUN=1` 确认组合命令。
- 实验完成后下载 outputs 文本，运行 `python tools/collect_metrics.py --dry-run` 查看将归集的轮次，再更新指标表与对应实验记录。研究方向、进展或入口变化时同步更新 README。
- GitHub 为 [YuqiWang-code/QuadTally-CD](https://github.com/YuqiWang-code/QuadTally-CD)，主分支 `main`。工作区、服务器与公开仓库使用同一份模型、计划和文档。
- 用 `python tools/server_sync.py upload` 发布已提交版本，服务器新任务从 `/home/yqwang/projects/QuadTally-CD/current` 进入。检查 `.commit` 与训练记录。Run1 的原始运行目录单独保留。
