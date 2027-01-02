# QuadTally-CD

**四像素格联合解码变化检测网络** · 轻量化与极轻量化的全监督双时相 RGB 遥感图像二值变化检测

QuadTally-CD 输入同一区域两个时相的普通 RGB 图像，输出像素级二值变化掩码。当前网络保留 [SChanger-small](https://github.com/zhouziyu-cn/SChanger) 的共享编码器和前四级交互解码，用四位置轻量头替换全分辨率双流末级。Run4-B0 采用四位置直出，复验双时相语义调制 C3 和跨格传播 D。早期 A5 联合解码对 2×2 格的 16 种排列建模，作为历史对照。

[项目交接与恢复](AGENTS.md) · [最新进展](docs/最新进展.md) · [13 份调研](docs/调研/README.md) · [Run1 设计与执行](docs/experiments/v1_quadtally/Run1_设计与执行记录.md) · [服务器与数据](docs/QuadTally-CD_服务器环境与数据说明.md) · [实验指标](docs/experiment_metrics.xlsx)

## 研究目标

**全网总参数量 < 5M（5,000,000），编码器必须加载预训练权重，在满足四项精度目标的同时尽量降低 FLOPs。** 四个主数据集采用同一套定版架构，分别训练和评测。同类 RGB 遥感数据集可用于补充验证。

| 主数据集 | 测试集变化类 F1 目标 | 当前进展 |
| --- | ---: | --- |
| LEVIR-CD | > 92% | Run4-B0 完成，三种子未确认 C3/D/C3+D，待复查语义设计；正式测试待定版 |
| SYSU-CD | > 84% | 待训练与评测 |
| WHU-CD | > 95% | 待训练与评测，按数据划分分别比较 |
| CDD-CD | > 98% | 待训练与评测 |

四个目标逐项判定。冻结模型、推理方式和阈值后，在各测试集累计全图 TP、FP、FN，按未舍入的变化类 F1 严格比较。验证最佳值单列，Run4-A 以末步筛选结构，混合格和纯格指标用于解释误差。**SOTA 是研究目标**，结论还需要同划分、同评测口径下与已有预训练网络的实测或文献结果对照。

## 技术路线

- **预训练与公平比较。** 当前从 IAILD 单时相预训练的 SChanger-small（A0）出发。主表只比较同样使用预训练编码器的网络，列明预训练来源。内部消融固定预训练权重、公共层初值、数据划分、种子、训练预算和评测协议。
- **结构创新。** 围绕 2–3 个可独立消融的结构或架构创新点开展单项与组合实验。当前以 A2-low 四位置解码为基础，分别研究双时相上下文对整格判断的作用和跨格像素邻域对边界定位的作用。用全图 F1 与推理开销决定保留哪些模块。监督强度和阈值调整用于验证机制。
- **轻量化。** 参数量覆盖编码器、融合、解码与预测头，包含冻结参数，共享权重只计一次。计算量按一对双时相图像的完整推理路径统计，包含多视图的额外前向。当前 A2 全网有 **593,076 个参数**，一对 256×256 RGB 图像的单视图卷积计算量为 **3.8954 GMAC**，按[硬掩码路径的计数约定](docs/experiments/v2_quadtally/Run4-A_结构审核与改进建议.md)估算约 8.73 GFLOPs。

[研究约定](AGENTS.md) · [四数据集基线计划](docs/experiments/Run0_baseline.md) · [A2-low 验证记录](outputs/v1_quadtally/Run3-A_A2_LEVIR_seed36_strict/LEVIR-CD-256/summary.json) · [模型规模](#模型规模)

## Run4-B0 · 跨种子复验

**2027-01-02 21:05（北京时间），Run4-B0 十组训练和三种子 66 路配对验证全部完成。** 三种子原生末步判定为 `review_semantics`：C3、D、C3+D 均未同时稳定超过 P 和 A0，组合也未稳定超过 C3、D 与 C3 固定平滑。下表列原生末步验证 F1，最佳 F1 对应的六项指标和配对细节见[执行记录](docs/experiments/v2_quadtally/Run4-B0_执行记录.md)。

| 种子与用途 | A0 | P | C3 | D | C3+D |
| --- | ---: | ---: | ---: | ---: | ---: |
| 36 · Run4-A 选组 | 91.7452% | 91.7396% | 92.0460% | 92.0495% | 91.8806% |
| 42 · 独立复验 | 91.8468% | 91.7312% | 91.7178% | 91.6854% | 91.8001% |
| 73 · 独立复验 | 91.6839% | 92.0263% | 91.7743% | 91.9923% | 91.7945% |

C3、D、C3+D 相对 P 的三种子平均差分别为 +0.0137、+0.0767、−0.0073 个百分点（正种子数 1/3、1/3、2/3）；独立复验两种子平均差分别为 −0.1327、−0.0399、−0.0815 个百分点。三者相对 A0 的平均差为正，但均未通过 P 对照。C3 与 D 相对各自固定平滑对照均 0/3 正。64 对验证来源联合重采样 10,000 次，`pairing.passed=true`；最佳步、BN 重估和冻结读出单列，不改变判定。

[2026-12-31 20:32 启动](docs/experiments/v2_quadtally/Run4-B0_执行记录.md)。RSML-3 物理 GPU 0 完成种子 42、73 各五组，各 49,500 步；种子 36 仅作历史配对。固定 Run4-A 的选组，独立复验与种子 36 的三种子配对结果分表。原生末步 F1 判定为 `review_semantics`，未进入后续结构筛选，Run4-B1 未启动。

[实验方案](docs/experiments/v2_quadtally/Run4-B0_实验方案.md) · [配对报告](outputs/v2_quadtally/Run4-B0_screen_report.json) · [队列](train_scripts/v2_quadtally/Run4-B0/README.md) · [训练计划](docs/experiments/v2_quadtally/Run4-B0_plan.json) · [科研判定](tools/run4b0_decision.py)

## Run4-A · 双时相语义调制与跨格边界传播

**2026-12-31 03:32，Run4-A 在 RSML-3 物理卡 0 完成。** 完整 LEVIR-CD 训练集，种子 36，七组各 49,500 步，十九路验证和测速均已完成。末步验证 F1 以 D（92.0495%）和 C3（92.0460%）最高。C3+D（91.8806%）比 P（91.7396%）高 0.1410 个百分点，低于两个单支。按预设规则优先复验 D 和 C3。

[完整复盘与补充诊断](docs/experiments/v2_quadtally/Run4-A_复盘与补充诊断.md) · [诊断计数](docs/experiments/v2_quadtally/Run4-A_补充诊断.json)

| 结构 | 实现与关键对照 |
| --- | --- |
| P | IAILD 预训练 SChanger-small 的共享编码器与前四级解码，四位置头直出，沿用 A2-low 监督 |
| C | 在四位置预测前注入双时相语义。C1 和 C2 以相同语义场比较相加与相乘，C3 另接 E3 |
| D | 在融合输出上用浅层双时相空间差异调节八邻域传播。与关支、固定平滑、移除距离项、等总强度均匀传播比较 |

最大组合 C3+D 为 **617,862 个参数、3.9160 卷积 GMAC、约 8.7934 GFLOPs**，按单对 256×256 RGB、单视图硬掩码统计。与 A0 相比卷积 MAC 少约 26.9%。预训练载入、确定性反传与断点重放已用真实训练切片验证。

[训练执行记录](docs/experiments/v2_quadtally/Run4-A_执行记录.md) · [实验方案与科研判定](docs/experiments/v2_quadtally/Run4-A_实验建议.md) · [结构复审与实测](docs/experiments/v2_quadtally/Run4-A_结构复审.md) · [训练计划](docs/experiments/v2_quadtally/Run4-A_plan.json) · [模型](models/innovations/run4_network.py) · [队列与恢复](train_scripts/v2_quadtally/Run4-A/README.md)

### 前期证据

冻结 Run3-A 的 A2-low 末步，LEVIR 验证 F1 为 91.9946%。原型 C+D 的三个分支种子均值为 91.6126%，共享邻域系数 Di 为 92.0024%，开发集锁定的固定平滑为 92.0040%。固定平滑减少 1,605 个误报，增加 874 个漏检。新结构将固定平滑列为独立对照。

[冻结分支对照](docs/experiments/v2_quadtally/Run4-A_冻结分支对照.md) · [早期结构审核](docs/experiments/v2_quadtally/Run4-A_结构审核与改进建议.md) · [四库训练标签诊断](outputs/v2_quadtally/Run4-A_design_audit.json) · [研究路线](docs/experiments/v2_quadtally/研究路线与结构设计.md)

## Run3-C 中间强度监督与数量判决

**2026-12-29 16:26，RSML-3 物理 GPU 1 完成 A2-mid 训练和九路验证。** 在 LEVIR-CD-256 第 49,500 步，额外监督从 0.01 提至 0.03 后，B0 的混合格 F1 从 66.0762% 提高至 68.3713%，全图 F1 从 91.9946% 降至 91.9270%。

同一份 A2-mid 末步权重用 B1 判决，混合格 F1 达 71.2067%，全图 F1 为 91.6338%。混合格少错 12,349 个像素，纯格多错 29,467 个。主终点 B0 与次要终点 B1 均为 `revise_tradeoff`。下一步研究轮廓附近增选误报与减选漏检。

[九路复盘与 15 项配对](docs/experiments/v1_quadtally/Run3-C_结果复盘.md) · [原始报告](outputs/v1_quadtally/Run3-C_screen_report.json) · [实验方案](docs/experiments/v1_quadtally/Run3-C_实验方案.md) · [训练计划](docs/experiments/v1_quadtally/Run3-C_plan.json) · [执行记录](docs/experiments/v1_quadtally/Run3-C_执行记录.md) · [后台队列与恢复](train_scripts/v1_quadtally/Run3-C/README.md)

![两档监督下 B1 相对 B0 的读出效应](docs/experiments/v1_quadtally/Run3-C_读出效应.svg)

## Run3-B 冻结 A2-low 的四路数量决策

**2026-12-29，RSML-3 物理卡 1 完成四路数量决策和五条历史对照。** 在 LEVIR-CD-256 验证集上，B1 使用已有数量分布的下中位数，将混合格 F1 从 66.0762% 提高到 68.3106%，全图 F1 从 91.9946% 降到 91.8811%。B2 的独立数量头减少了 23,124 个纯背景误报，但增加了 13,538 个纯变化漏检。B3 在 dev 锁定为 B0，判定为 `revise_tradeoff`。

[九路指标与机制复盘](docs/experiments/v1_quadtally/Run3-B_结果复盘.md) · [冻结方案](docs/experiments/v1_quadtally/Run3-B_实验方案.md) · [执行记录](docs/experiments/v1_quadtally/Run3-B_执行记录.md) · [原始报告](outputs/v1_quadtally/Run3-B_screen_report.json) · [运行入口](train_scripts/v1_quadtally/Run3-B/README.md)

![四路数量决策的分区表现](docs/experiments/v1_quadtally/Run3-B_数量决策.svg)

## Run3-A 低权重监督与格内定位

**2026-12-29，RSML-3 物理卡 0 完成两组训练，卡 1 完成十四路验证与交错测速。** 在 LEVIR-CD-256 第 49,500 步，A2-low 全图 F1 最高（91.9946%），A2-on 混合格 F1 最高（73.6499%）。相对 A1，A2-low 保留了强监督混合格增益的 19.87%，低于预设的 50%。四个低权重候选的两项纯格错误均达标，混合格 F1 均未达标。

同一 A5 权重下，完整读出相对位置直出的混合格 F1 差值随额外权重 0、0.01、0.1 从 −6.5308、−1.9083 变为 +6.1856 个百分点。给定真实数量时，三种读出选择的格内位置相同。

[十四路结果与读出分解](docs/experiments/v1_quadtally/Run3-A_结果复盘.md) · [原始报告](outputs/v1_quadtally/Run3-A_screen_report.json) · [排序诊断](outputs/v1_quadtally/Run3-A_ranking.json) · [Run3-B 实验建议](docs/experiments/v1_quadtally/Run3-B_实验建议.md)

![三种监督强度下的训练与读出效应](docs/experiments/v1_quadtally/Run3-A_读出分解.svg)

[实验方案与判定](docs/experiments/v1_quadtally/Run3-A_实验方案.md) · [执行记录](docs/experiments/v1_quadtally/Run3-A_执行记录.md) · [训练计划](docs/experiments/v1_quadtally/Run3-A_plan.json) · [队列与恢复](train_scripts/v1_quadtally/Run3-A/README.md)

## Run2-B 混合格数量监督消融

**2026-12-28，RSML-3 物理 GPU 0 完成两组训练和八路重评。** 保留 0.2 全格数量损失、关闭额外混合格项后，A2、A5 末步全图 F1 分别提高 0.5433、0.2588 个百分点，混合格 F1 分别下降 8.9779、14.5160 个百分点。A2-off 末步全图 F1 达到 91.9282%，低于 A1 0.0195 个百分点。三个候选均未达到独立确认条件。

[最佳六指标、同期曲线与末步八路复盘](docs/experiments/v1_quadtally/Run2-B_结果复盘.md) · [执行记录](docs/experiments/v1_quadtally/Run2-B_执行记录.md) · [实验方案与判定](docs/experiments/v1_quadtally/Run2-B_实验方案.md) · [训练计划](docs/experiments/v1_quadtally/Run2-B_plan.json) · [队列与恢复](train_scripts/v1_quadtally/Run2-B/README.md)

## Run2-A 核心机制筛选

**四组训练与七路末步筛选已于 2026-12-28 完成。** LEVIR-CD-256 验证集、种子 36、单视图、阈值 0.5。A1 的全图 F1 最高（91.9478%），A2 的混合格 F1 最高（73.6499%）。A5 位置直出保留了相对 A1 的 2.8223 个百分点混合格收益，全图 F1 为 91.9460%。固定强度和局部门控均在开发集选择了零修正。

完整 A5 在同权重位置直出的基础上净纠正 25,540 个混合格像素，同时增加 55,254 个纯格错误。四个候选均未满足预设的精度与速度条件。

[最佳与末步六指标、七路复盘](docs/experiments/v1_quadtally/Run2-A_结果复盘.md) · [执行记录](docs/experiments/v1_quadtally/Run2-A_设计与执行记录.md) · [原始报告](outputs/v1_quadtally/Run2-A_screen_report.json) · [完整快照](docs/已归档的想法和快照/README.md)

![Run2-A 验证曲线与配对分析](docs/experiments/v1_quadtally/Run2-A_机制筛选与配对分析.svg)

## Run1 正式训练

**四组均已完成。** 2026-12-27 13:00:47 至 18:33:41（北京时间），RSML-3 GPU 0 在 LEVIR-CD-256 上完成 198,000 次更新和 72 次验证。A0、A1、A2、A5 的末步 F1 分别为 92.0894%、91.8846%、91.3481%、91.4295%。[六指标与训练记录](docs/experiments/v1_quadtally/Run1_设计与执行记录.md#已完成组别)

A5 比 A1 的末步混合格 F1 高 9.5540 个百分点，全图 F1 低 0.4551 个百分点。对同一份 A5 末步权重的探索性验证显示，直接读取位置分数时全图 F1 为 92.0008%，混合格 F1 为 67.3357%。[数量偏置、误差分层与 GPU 测速](docs/experiments/v1_quadtally/Run1_结果复盘.md) · [实验与科研规范](docs/experiments/README.md)

[队列与恢复](train_scripts/v1_quadtally/Run2-A/README.md) · [分阶段方案](docs/experiments/v1_quadtally/Run2_设计与执行记录.md) · [候选冻结](tools/README.md#候选冻结与最终评测) · [推理效率](docs/experiments/v1_quadtally/推理效率.md) · [Run1 版本归档](docs/已归档的想法和快照/README.md)

## 冻结特征验证结果

LEVIR-CD 冻结特征验证覆盖 64 对来源图、256 个 128×128 窗口。种子 36、42、73 分别训练轻头。在约 92% 的相同召回下，每组每个种子命中 174,697 个变化像素。表中 F1 为百分数，误报与漏检为三种子的平均像素数。

| 解码与推理 | 全图 F1 | 混合格 F1 | 纯背景误报 ↓ | 纯变化漏检 ↓ |
|---|---:|---:|---:|---:|
| 普通四位置 A2 | 92.9801 | 60.0547 | 7,006.7 | **9,363.0** |
| 联合解码 A5 | 93.0137 | 62.7331 | 7,250.7 | 9,678.3 |
| A5-17 单视图 | 93.0219 | 63.1254 | 7,269.7 | 9,726.0 |
| A5-17 非对称双视图 | 93.0573 | 63.1650 | 7,186.3 | 9,705.7 |
| A5-17 极差平方双视图 | **93.1150** | **63.1853** | **6,940.0** | 9,715.7 |

极差平方在验证窗口上的全图 F1 最高。非对称双视图相对 A5-17 在三个种子上都减少了纯背景误报和纯变化漏检。后续实验将比较两者对已找回混合格细节的保留能力。

## 模型规模

单次前向，输入为一对 256×256 RGB 切片。卷积乘加按实际调用次数累计，含共享层的两期调用。联合分布读出、重排及插值另计。

| 编号 | 结构 | 参数量 | 卷积 GMAC |
|---|---|---:|---:|
| A0 | SChanger-small | 607,305 | 5.3584 |
| A1 | 删除第五级，四路融合 | 591,967 | 3.8752 |
| A2 | 四位置独立读出 | 593,076 | 3.8954 |
| A5 | 四位置与数量联合读出 | 593,127 | 3.8962 |
| A5-17 | A5 加单格下调投影 | 593,144 | 3.8965 |

A5 比 A0 减少 27.29% 的卷积乘加。A5-17 的双视图推理需要两次网络前向。学生头增加 577 个参数，目标是用单次前向预测格级修正。

## 运行

在项目根目录执行。训练初始化使用 [IAILD 单时相预训练文件](https://huggingface.co/Zy-Zhou/schanger/blob/main/schanger_small_pretrain.pth)，数据按 `A/B/label/list` 摆放。[环境说明](docs/QuadTally-CD_服务器环境与数据说明.md) 给出路径与本地覆盖方式。

```bash
python -m pip install -r requirements.txt
python -m pytest tests -q
python -m models.complexity
```

Run4-B0 队列已完成；复查或补评测仍从原发布目录进入。查询记录时从 RSML-3 执行下列命令。路径、日志、下载归档与异常恢复见[接手文档](AGENTS.md)。

```bash
cd -P /home/yqwang/projects/QuadTally-CD/releases/c233d97e99fe
nvidia-smi -i 0
cat outputs/v2_quadtally/Run4-B0_queue_state.json
tail -n 5 outputs/v2_quadtally/Run4-B0_logs/queue.log
bash train_scripts/v2_quadtally/Run4-B0/queue.sh --status
```

[Run1 启动说明](train_scripts/v1_quadtally/Run1/README.md) 包括单组训练、校准、同召回诊断和评测。首轮按来源图划分 LEVIR 训练集，四组各训练 49,500 步，以相同步数比较并单列验证最佳检查点。

## 目录

| 路径 | 内容 |
|---|---|
| [models/](models/README.md) | 骨干、解码、配对数据、损失、训练与评测 |
| [train_scripts/](train_scripts/README.md) | 按版本和轮次组织的启动脚本 |
| [tools/](tools/README.md) | 同步、数据统计、校准、诊断、指标归集和快照 |
| [tests/](tests/) | CPU 单元测试与短程训练集成测试 |
| [docs/experiments/](docs/experiments/README.md) | 计划、执行记录与比较口径 |
| [docs/参考文献/](docs/参考文献/文献索引.md) | 基础模型、训练配置与相关研究 |
| [docs/已归档的想法和快照/](docs/已归档的想法和快照/README.md) | 初始化记录、历史方案与分版本快照 |
| [outputs/](outputs/README.md) | 训练日志、指标和诊断报告 |

## 已知限制

调研结果使用作者的 LEVIR 检测权重提取冻结特征，阈值由验证标签对齐，不能直接作为独立端到端或测试集成绩。Run1 的旧权重仅供评测，无法恢复优化器和采样进度。其 A0、A1 对照包含时相融合层的初值差异。Run0 和单次前向学生蒸馏尚未训练。服务器 WHU 划分与调研文献所用划分不同，结果须分表。

## 来源

[SChanger 原论文](https://arxiv.org/abs/2503.20734) · [模型实现与预训练来源](https://github.com/zhouziyu-cn/SChanger) · [SChanger 骨干许可](models/backbones/LICENSE-SChanger.txt)
