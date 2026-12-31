# QuadTally-CD 项目约定

项目入口为 [README](README.md)、[最新进展](docs/最新进展.md)、[服务器环境与数据](docs/QuadTally-CD_服务器环境与数据说明.md) 和 [Run1 记录](docs/experiments/v1_quadtally/Run1_设计与执行记录.md)。

## 研究目标与硬约束

- 研究轻量化、极轻量化的全监督遥感二值变化检测。输入为同一区域两个时相的普通 RGB 图像，输出像素级变化掩码。以 LEVIR-CD、SYSU-CD、WHU-CD、CDD-CD 为四个主数据集，同类 RGB 数据集可作补充。
- **编码器必须加载预训练权重。** 正式训练在创建优化器前完成载入，记录权重来源、载入范围和实际载入量。更换编码器也须满足这一要求。主表只与同样使用预训练编码器的网络比较，列明各自预训练来源。内部结构消融统一预训练权重、公共层初值、数据划分、种子、预算和评测协议。
- **候选网络全网总参数量 < 5M（5,000,000）。** 计入编码器、融合、解码和预测头，包括冻结参数，共享参数只计一次。尽量降低 FLOPs，按一对双时相 RGB 输入报告分辨率、前向次数和统计范围。卷积 MACs 与全网 FLOPs 分列，多视图计入全部推理开销。
- 以预训练基线为起点，围绕 **2–3 个可独立消融的结构或架构创新点** 做单项和组合对照，报告全图 F1、参数量与计算开销的变化。损失权重、判决阈值和推理视图属于实验变量，不单独计作结构创新。

| 主数据集 | 测试集变化类 F1 目标 |
| --- | ---: |
| LEVIR-CD | > 92% |
| SYSU-CD | > 84% |
| WHU-CD | > 95% |
| CDD-CD | > 98% |

同一套定版架构在各数据集上分别训练和评测。四项均须按未舍入的全局 F1 严格超过门槛，逐项报告。验证集 best、末步、混合格指标和调研窗口只用于筛选与分析。冻结模型、推理方式和阈值后才评测 test。主张 SOTA 时还须给出同划分、同评测口径的预训练方法对比和出处，划分不同的结果分表。

## 研究主线

- [Run4-B0](docs/experiments/v2_quadtally/Run4-B0_实验方案.md) 固定 C3，不重新选组。种子 42、73 各自重训 A0、P、C3、D、C3+D。只在 RSML-3 物理 GPU 0 串行运行。保留种子 36 作历史配对，独立复验分列。以原生末步验证 F1 判定，BN 重估单列。
- [Run4-A](docs/experiments/v2_quadtally/Run4-A_实验建议.md) 在 LEVIR 完整训练集独立重训 A0、P、C1、C2、C3、D。按精确末步验证 F1 锁定一个 C 与 D 组合重训。按[计划](docs/experiments/v2_quadtally/Run4-A_plan.json)执行，主比较 CD − P，best 单列。十九路末步重放后，分别判定性能、语义与定位机制。历史 source80 结果只做来源配对描述。
- 当前基线为 IAILD 预训练的 SChanger-small（A0）。正式网络类为 `models.quad_tally_cd.QuadTallyCD`。A2 四位置读出，A5 联合解码，A5-17 增加局部校准，双视图只改格均值。学生模块位于 `models/innovations/quad.py`。
- 第一轮用 A0、A1、A2、A5 配对比较。按 `docs/experiments/v1_quadtally/Run1_plan.json` 固定种子、预算和划分。IAILD 初始化在 AdamW 创建前完成。A5-17 只用训练来源中的 fit 拟合、dev 选强度。
- [Run2-A](docs/experiments/v1_quadtally/Run2-A_设计与执行记录.md)仅在 RSML-3 物理 GPU 1 上执行。按种子复制公共参数，四次训练、七路末步比较，best 单列。冻结读出只在 fit 拟合、dev 选强度。训练和续训使用同一物理发布目录，B、C 阶段独立安排。
- 验证阶段报告全局混淆矩阵导出的六指标、混合格 F1、纯背景 FP 和纯变化 FN。固定阈值、按标签对齐召回、开发集锁定阈值三种口径分开报告。
- 调研窗口、冒烟结果和独立重训各自独立记录。保留全部对照组、种子和未改善的结果。

## 工程入口

- [模型说明](models/README.md)、[脚本说明](train_scripts/README.md)、[工具说明](tools/README.md) 分别维护代码接口、训练路径与日常操作。正式实验按 `版本/Run/数据集` 保存。
- 服务器为 RSML-3，环境 `quadtallycd`。使用共享 GPU 前先看实时占用。模型权重留在指定检查点目录。连接配置、数据、权重和缓存不进 Git。
- 变更模型或训练代码时用 `python -m pytest tests -q` 检查对应行为。骨干或数据接口变化时，运行 `python -m tools.smoke_check` 检查真实输入与预训练载入。脚本变更用 `DRY_RUN=1` 确认组合命令。
- 实验完成后下载 outputs 文本，运行 `python tools/collect_metrics.py --dry-run` 查看将归集的轮次，再更新指标表与对应实验记录。研究方向、进展或入口变化时同步更新 README。
- GitHub 为 [YuqiWang-code/QuadTally-CD](https://github.com/YuqiWang-code/QuadTally-CD)，主分支 `main`。工作区、服务器与公开仓库使用同一份模型、计划和文档。
- 用 `python tools/server_sync.py upload` 发布已提交版本，服务器新任务从 `/home/yqwang/projects/QuadTally-CD/current` 进入。检查 `.commit` 与训练记录。Run1 的原始运行目录单独保留。
