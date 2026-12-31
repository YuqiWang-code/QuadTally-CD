# 实验记录

[Run0 全训练集基线](Run0_baseline.md) · [Run1 配对比较](v1_quadtally/Run1_设计与执行记录.md) · [Run2-A 预注册判定](v1_quadtally/Run2-A_设计与执行记录.md) · [长期指标表](../experiment_metrics.xlsx)

[Run2-A 七路机制复盘](v1_quadtally/Run2-A_结果复盘.md) · [Run2-B 损失消融方案](v1_quadtally/Run2-B_实验方案.md) · [Run2-B 执行记录](v1_quadtally/Run2-B_执行记录.md) · [Run2-B 同期比较与八路复盘](v1_quadtally/Run2-B_结果复盘.md)

[Run3-A 低权重监督与格内定位](v1_quadtally/Run3-A_实验方案.md) · [Run3-A 执行记录](v1_quadtally/Run3-A_执行记录.md) · [十四路复盘与排序诊断](v1_quadtally/Run3-A_结果复盘.md) · [Run3-B 实验建议](v1_quadtally/Run3-B_实验建议.md)

[Run3-B 冻结数量决策方案](v1_quadtally/Run3-B_实验方案.md) · [执行记录](v1_quadtally/Run3-B_执行记录.md) · [四路决策、五条参照与十三项配对复盘](v1_quadtally/Run3-B_结果复盘.md)

[Run3-C 中间强度监督与数量判决](v1_quadtally/Run3-C_实验方案.md) · [训练计划](v1_quadtally/Run3-C_plan.json) · [执行记录](v1_quadtally/Run3-C_执行记录.md) · [四档监督、九路验证与 15 项配对复盘](v1_quadtally/Run3-C_结果复盘.md) · [队列与断点](../../train_scripts/v1_quadtally/Run3-C/README.md)

[第二阶段研究路线与结构设计](v2_quadtally/研究路线与结构设计.md) · [Run4-A 七组实验方案](v2_quadtally/Run4-A_实验建议.md) · [候选结构](v2_quadtally/Run4-A_候选结构.svg) · [训练计划](v2_quadtally/Run4-A_plan.json)

[Run4-A 结构审核、四库风险和消融建议](v2_quadtally/Run4-A_结构审核与改进建议.md) · [审核汇总数据](../../outputs/v2_quadtally/Run4-A_design_audit.json)

## 实验设计与结论

每轮在启动前记录研究问题、主要变量、对照、数据版本、来源图划分、初始化、结构、种子、更新预算和选择规则。计划要说明什么结果支持继续、什么结果需要调整或停止。看到结果后新增的分析标为探索性分析，后续实验独立确认。原始计划与实际执行差异写入执行记录。

按相同划分、样本顺序和更新预算比较。同一对照若还改变了辅助监督、初始化或前向次数，明确注明。涉及结构归因时优先复用同形公共层的初始参数，单独记录新增模块的初始化。Run1 是单种子筛选，确认实验按种子 36、42、73 保留逐组结果，报告均值、标准差与同种子配对差值。失败组和中断组均保留，区分观察到的现象与原因假设。

## 验证、诊断与测试

验证按全量像素累计 TP、FP、FN、TN，计算 Recall、Precision、OA、F1、IoU、Kappa。全图 F1 未舍入值严格提高时更新 best，末步结果单列。每个 2×2 格按真值数量 K 分类，另报 K=0 的误报数、K=4 的漏检数、混合格 F1 与误差明细。

固定阈值验证、按验证标签对齐召回的诊断、训练开发集锁定阈值后的评测分开报告。拟合校准层只用 fit，在 dev 选择校准强度。投影强度与最终判决阈值是两个独立的量。诊断得到的阈值仅解释误差迁移。

设 H 为混合格中 A2 未命中、A5-17 命中的真实变化像素集合。H 保留率的分子是纠错后仍命中的 H 像素数。计算时按相同来源、切片和坐标配对。原有全部混合真阳性的保留率使用另一分母，两个数分别列示。

候选定版时，在对应 Run 记录中固定代码版本、检查点路径及步数、归一化、数据清单、推理视图、校准强度、阈值与选择依据。每个冻结配置在 test 上评测一次。保留 test 输出，与 strict-val 分开归档。

## 轻量化与文献依据

按一对 256×256 RGB 输入记录参数、卷积 MAC、读出方式与实际前向次数。报告端到端耗时时注明硬件、精度、batch、预热与计时次数，列出 P50、P95 和峰值显存。双视图应计入第二次前向及融合。训练总时长、单次推理延迟和卷积计算量分别评价。

相关方法按[文献索引](../参考文献/文献索引.md)登记。直接对照核查原文、公开配置及代码，记录数据划分、预训练来源、评价协议、推理增强和复杂度定义。原文报告、复现结果与本项目实测分列，未经同口径比较的数字只作背景参考。

## 版本与归档

冻结读出按 `frozen` 单列，Step 对应原训练检查点。保存 fit 与 dev 选择、实际读出开销、来源图计数和锁定版本。Run3-B 和 Run3-C 只归集通过配对核对的完整验证报告。Run3-C 的 mid B0 已记入训练末步，另收录 mid B1，low 两条路径沿用 Run3-B 记录。

执行记录写明训练时对应的 Git 提交、环境、设备、起止时间、配置与权重位置。后续文档提交沿用原训练版本。每组保存 `config.json`、`complexity.json`、`train_log.csv` 与 `summary.json`，保留区间损失、每次验证的指标、最佳和末步检查点位置。

完整组的文本结果保存在 `outputs/<version>/<run>/<dataset>/`。先运行 `python tools/collect_metrics.py --dry-run`，再用 `python tools/collect_metrics.py` 归集 best 与 last。未完成组的读数留在进度记录中。调研窗口的诊断结果单列于“目标与参考”。版本定稿后归档计划、源码、指标和结论。

## 训练与恢复

训练目录由计划中的轮次、数据集、组别与种子确定，归集以各组配置的总步数为准。不同预算使用独立轮次。阶段内严格配对要求全部种子和对照在相同训练版本下完成。

Run2-B 复用 Run2-A 末步权重，分别固定两个阶段的训练版本。跨阶段按同架构核对初始化、采样、训练配置和干预前验证计数，再在卡 0 统一重评两阶段的末步权重。[配对规则](v1_quadtally/Run2-B_实验方案.md)与[队列说明](../../train_scripts/v1_quadtally/Run2-B/README.md)分别规定判定条件和恢复路径。

Run2-A 在第 0 步、每 500 步、每次验证和末步更新 `last.pth`，保留优化器、随机状态、数据进度、区间损失、历史验证及最佳模型。恢复时使用同一版本和工作进程数，从最近完整断点继续。`summary.json` 显示最近验证步。[队列说明](../../train_scripts/v1_quadtally/Run2-A/README.md)列出恢复和停止条件。

Run1 原始版本按验证间隔保存模型与配置，缺少精确续训所需的优化器和采样状态。保留该轮固定预算与原始验证口径。配对 H 诊断与候选冻结使用[评测入口](../../tools/README.md)。

[Run4-A 执行记录](v2_quadtally/Run4-A_执行记录.md) · [复盘与补充诊断](v2_quadtally/Run4-A_复盘与补充诊断.md) · [Run4-B0 复验方案](v2_quadtally/Run4-B0_实验方案.md) · [队列](../../train_scripts/v2_quadtally/Run4-B0/README.md) · [Run4-B0 执行记录](v2_quadtally/Run4-B0_执行记录.md)
