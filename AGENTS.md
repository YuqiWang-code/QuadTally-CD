# QuadTally-CD 项目交接与协作约定

[项目总览](README.md) · [最新进展](docs/最新进展.md) · [实验索引](docs/experiments/README.md) · [指标表](docs/experiment_metrics.xlsx) · [服务器与数据](docs/QuadTally-CD_服务器环境与数据说明.md)

## 接手时先读

**2027-01-02 21:05 北京时间，Run4-B0 已完成。** 十组各训练 49,500 步，三种子 66 路配对验证与报告已生成；队列 `status=completed`，无活动训练或评测进程。判定为 `review_semantics`：C3、D、C3+D 均未同时稳定超过 P 与 A0，组合优势不成立。最佳步、BN 重估和冻结读出单列。Run4-B1 尚未启动。

**复查入口使用 `/home/yqwang/projects/QuadTally-CD/releases/c233d97e99fe/`。** 训练版本写入配置和断点。后续文档发布会更新 `current`；如复查或补评测，仍从原发布目录进入，不要重复派发已完成组。下列状态是 2027-01-02 21:32 的快照，后续以服务器实际状态为准。

| 实测项 | 状态 |
| --- | --- |
| 队列 | 2026-12-31 20:32:49 派发首组，PID 3262712；2027-01-02 21:05 完成，`status=completed`，无活动任务 |
| 卡 0 | RTX 5090，32,607 MiB，21:32 采样已用 169 MiB、可用 31,935 MiB，利用率 0% |
| 复验进度 | 十组训练完成；三种子 66 路验证完成，`pairing.passed=true`，64 对来源配对 |
| 接下来 | 归档完成；按 `review_semantics` 复查语义方案，Run4-B1 未启动 |

## 本地、GitHub 与 RSML-3

本地已取回十组完整的配置、规模、验证曲线、摘要和三种子报告。指标表共 116 行，其中本轮 54 行。核对时以本地 HEAD、远端 main 与服务器 current 的 `.commit` 为准，三者应一致；训练版本固定为 c233d97e99fe。

| 位置 | 入口与职责 |
| --- | --- |
| 本地 | Windows PowerShell，`F:\Code_Repositories_2\CursorCode\QuadTally-CD`。编辑、单元测试、下载文本记录和归集指标。本地 Python 3.14.0，依赖见 [requirements.txt](requirements.txt) |
| GitHub | 公开仓库 [YuqiWang-code/QuadTally-CD](https://github.com/YuqiWang-code/QuadTally-CD)，默认分支 `main`，远端 `origin` 为 `https://github.com/YuqiWang-code/QuadTally-CD.git` |
| 版本关系 | 本轮启动记录为 [f6661f560934](https://github.com/YuqiWang-code/QuadTally-CD/commit/f6661f560934687155eaa53314a6e5b821c525e6)；实际训练锁定 [c233d97e99fe](https://github.com/YuqiWang-code/QuadTally-CD/commit/c233d97e99fe55b6820591f9f489d5dd9d1f41bb)；历史种子 36 来自 [f4d82636ff17](https://github.com/YuqiWang-code/QuadTally-CD/commit/f4d82636ff172f1695ce5ffc9b69dc29d295d5e7)。归档提交后本地 HEAD、远端 main 和服务器 current 同步 |
| 服务器 | RSML-3，账户 `yqwang`，两张 RTX 5090。Conda 环境 `quadtallycd`，`/home/yqwang/miniforge3/envs/quadtallycd/bin/python`，Python 3.10.21、PyTorch 2.14.0+cu132 |
| 代码 | `/home/yqwang/projects/QuadTally-CD/` 保留 Run1 原始运行目录。`current` 指向最新发布，`releases/<提交前12位>/` 是独立物理目录，完整版本见 `.commit` |
| 输出 | `/home/yqwang/outputs/QuadTally-CD/`。各发布目录的 `outputs` 链接至同一输出根。服务器原始日志与队列状态提供实时进度，本地及 GitHub 为归档快照 |
| 权重 | `/share_datasets/yqwang/checkpoints/QuadTally-CD/`。初始化文件为其下的 `pretrained/schanger_small_pretrain.pth`，训练断点只留服务器 |
| 数据 | `/share_datasets/CD/` 下的 LEVIR-CD-256、SYSU-CD-256、WHU-CD-256、CDD-CD-256。读取 `list/{train,val,test}.txt` 及同名 A、B、label 文件。不同数据集归一化与 WHU 划分见[环境说明](docs/QuadTally-CD_服务器环境与数据说明.md) |

### 本地入口与版本核对

在 PowerShell 中从仓库根目录运行。连接由 [server_sync.py](tools/server_sync.py) 读取本机 `.vscode/sftp.json`。新工作机按[示例](.vscode/sftp.example.json)配置已有 SSH 密钥与主机信任。真实连接配置、密钥、数据、权重、事件文件与缓存不进 Git。公开仓库只同步已授权的代码、记录和汇总数据。

```powershell
Set-Location -LiteralPath 'F:\Code_Repositories_2\CursorCode\QuadTally-CD'
git status --short --branch
git remote -v
git rev-parse HEAD
git ls-remote origin refs/heads/main
python -B tools/server_sync.py check
python -B tools/server_sync.py exec 'cd -P /home/yqwang/projects/QuadTally-CD/releases/c233d97e99fe && cat .commit && bash train_scripts/v2_quadtally/Run4-B0/queue.sh --status'
```

对照本地 HEAD、远端 main、服务器 current 的 `.commit` 判断发布是否同步。另核对队列的 `code_commit`、各组 `config.json` 与原发布目录。文档版本可以晚于训练版本。

### 在 RSML-3 查看记录

```bash
cd -P /home/yqwang/projects/QuadTally-CD/releases/c233d97e99fe
cat .commit
nvidia-smi -i 0
base=outputs/v2_quadtally
state=$base/Run4-B0_queue_state.json
logs=$base/Run4-B0_logs
cat "$state"
tail -n 8 "$logs/queue.log"
task=$(/home/yqwang/miniforge3/envs/quadtallycd/bin/python -c 'import json,sys; print(json.load(open(sys.argv[1]))["task"])' "$state")
if test -f "$logs/$task.log"; then tail -n 6 "$logs/$task.log"; fi
bash train_scripts/v2_quadtally/Run4-B0/queue.sh --status
```

- `queue.log` 记录任务交接、等待和重试。状态文件的 `updated`、`free_mib` 是事件发生时的值。实时显存查 `nvidia-smi`，实时进度看任务日志中最后一个 `step=`。`--status` 中的 `resume` 表示已有可恢复状态，活动任务也可能显示此值。PID 变化时用队列 PID 查子进程，确认 `/proc/<PID>/cwd`。队列完成后 `--status` 显示 `completed`、`task=screen`；当前训练和 screen 进程均已退出。
- 各组输出和检查点使用同一相对路径，例如 `v2_quadtally/Run4-B0_A2_C3_LEVIR_seed73_strict/LEVIR-CD-256/`。P、C3、D、CD 在路径中的标记依次为 A2、A2_C3、A2_D、A2_C3D。
- `config.json` 记录预训练来源、载入量、批量与提交，`complexity.json` 记录规模。每 100 步打印训练 loss，每 2,750 步验证。首次验证前没有六指标。用 `summary.json` 的 `best_step/best_val` 读取同一最佳 F1 对应的六项指标，`last_val` 是最近验证，只有 49,500 步才算末步。用 `train_log.csv` 按相同步数比较曲线。
- 比较速度时用最近 5,000 步时间差，含期间验证耗时。剩余时间按当前组余量、后续同构组历史耗时与末步评测分别估算。卡上共享任务变化时重算。

### 断点与异常恢复

1. 卡 0 可共享。训练可用显存门槛 6,656 MiB，评测 4,096 MiB，15 秒轮询。显存不足自动等候或重新排队。其他训练故障自动重试一次。若停止，先查 `launcher.log`、任务日志及队列状态中的错误。
2. 每 500 步及验证点保存 `last.pth`，包含优化器、采样位置和随机状态。另留 `best.pth` 以及 35,750 至 46,750 步的五个验证快照，连同 last 构成末六点。只有 last 用于续训。配置不匹配或缺失断点时保留现场，先核对版本和相对目录。
3. 当前队列已完成，无需恢复。仅在确认存在未完成评测或后续新任务时，才从原发布目录运行下列命令；自动跳过已完成组，续训当前组。不要重复派发已完成组。详见[队列说明](train_scripts/v2_quadtally/Run4-B0/README.md)。

```bash
cd -P /home/yqwang/projects/QuadTally-CD/releases/c233d97e99fe
nvidia-smi -i 0
GPU=0 BACKGROUND=1 bash train_scripts/v2_quadtally/Run4-B0/queue.sh
```

## 结果基线

[本轮执行记录](docs/experiments/v2_quadtally/Run4-B0_执行记录.md)列出十组最佳步六项验证指标，[配对报告](outputs/v2_quadtally/Run4-B0_screen_report.json)给出三种子判定。十组原生末步 F1（%）如下：

| 种子 | A0 | P | C3 | D | C3+D |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 36（Run4-A 选组） | 91.7452 | 91.7396 | 92.0460 | 92.0495 | 91.8806 |
| 42（独立复验） | 91.8468 | 91.7312 | 91.7178 | 91.6854 | 91.8001 |
| 73（独立复验） | 91.6839 | 92.0263 | 91.7743 | 91.9923 | 91.7945 |

判定 `review_semantics`：C3、D、C3+D 相对 P 的三种子平均差分别为 +0.0137、+0.0767、−0.0073 个百分点（正种子数 1/3、1/3、2/3），复验两种子平均差分别为 −0.1327、−0.0399、−0.0815 个百分点。三者相对 A0 的三种子平均为正，但均未通过 P 对照；组合也未稳定超过 C3、D 与 C3 固定平滑。C3 与 D 相对各自固定平滑对照的三种子平均差为 −0.0116 和 −0.0060 个百分点，均 0/3 正。最佳步、BN 重估与冻结读出见报告，不参与主判定。

## 完训后的归档与交接

十组结束后队列自动运行 [screen_run4b0.py](tools/screen_run4b0.py)。三种子各 5 路原生末步、12 路冻结干预和 5 路浅层 BN 重估，共 66 路。已完成：`Run4-B0_logs/screen.log` 正常结束；`outputs/v2_quadtally/Run4-B0_screen_report.json` 中 `status=completed`、`pairing.passed=true`、`code_commit=c233d97e99fe`，训练版本和计划一致。三种子按 64 对验证来源联合重采样 10,000 次。

- [原计划](docs/experiments/v2_quadtally/Run4-B0_plan.json)固定 C3。种子 36 参与过选组，42、73 是独立复验。分列复验与三种子统计。每个种子按同一批 64 对验证来源配对，联合重采样 10,000 次，另报逐一留出范围。
- [科研判定](tools/run4b0_decision.py)用原生末步 F1。候选相对 P、A0 的三种子平均差均须为正，各至少两次严格为正。CD 另看 C3、D、C3 固定平滑。交互为 CD − C3 − D + P。最佳步、BN 重估和关支结果单独解释。本轮判定为 `review_semantics`。
- `review_semantics` 建议复查语义设计；C3、D 均未通过确认，组合优势不成立。[后续结构草案](docs/temporary/Run4-A_全面复盘与Run4-B结构设计.md)含 C3-add、浅层共享归一化 T 及分时相对照，队列不会自动启动它们，Run4-B1 未启动。

### 本地归档与新版本发布

```powershell
python -B tools/server_sync.py download
python -B tools/collect_metrics.py --dry-run
python -B tools/collect_metrics.py
git status --short
git diff --check
```

本轮已完成 download、collect_metrics 和文档归集，服务器 outputs 文本与本地一致；指标表 116 行，其中 Run4-B0 54 行。后续实验完成后再按上述流程更新。下载会同步服务器 outputs 中允许的文本到本地同名路径，先保存本地独有修改。指标表只收齐步数的训练组，完成报告到位后再补冻结读出。更新[执行记录](docs/experiments/v2_quadtally/Run4-B0_执行记录.md)、[最新进展](docs/最新进展.md)和 README。按文件选择要提交的变更，核对公开范围，提交后执行下列命令。

```powershell
git push origin main
python -B tools/server_sync.py upload
python -B tools/server_sync.py check
```

发布工具从已提交的 HEAD 提取代码、脚本、测试、文档及配置示例，要求这些发布路径没有未提交改动。它保留已有物理目录并更新 current。输出记录由服务器原地保存，GitHub 归档通过 Git 推送。新实验从 current 进入，记下物理目录再启动。

## 代码导航

| 变更或问题 | 先看 |
| --- | --- |
| 骨干、预训练、模型接口 | [SChanger](models/backbones/schanger.py)、[模型工厂](models/model.py)、[QuadTallyCD](models/quad_tally_cd.py) |
| C3、D、四位置和数量监督 | [语义与传播](models/innovations/run4_network.py)、[四位置读出](models/innovations/quad.py)、[损失](models/losses/change.py) |
| 实验身份、训练、断点 | [路径与版本](models/experiment.py)、[训练](models/train.py)、[恢复](models/resume.py) |
| 调度、汇总与入表 | [队列](tools/queue_run.py)、[B0 计划](tools/run4b0_plan.py)、[完训评测](tools/screen_run4b0.py)、[来源配对与判定](tools/run4b0_decision.py)、[归集](tools/collect_metrics.py) |
| 研究背景 | [调研](docs/调研/README.md)、[Run1](docs/experiments/v1_quadtally/Run1_设计与执行记录.md)、[Run4-A 复盘](docs/experiments/v2_quadtally/Run4-A_复盘与补充诊断.md) |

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

- [Run4-B0](docs/experiments/v2_quadtally/Run4-B0_实验方案.md) 固定 C3，不重新选组。种子 42、73 各自重训 A0、P、C3、D、C3+D，已在 RSML-3 物理 GPU 0 完成。保留种子 36 作历史配对，独立复验分列。以原生末步验证 F1 判定，BN 重估单列；结论为 `review_semantics`，Run4-B1 未启动。
- [Run4-A](docs/experiments/v2_quadtally/Run4-A_实验建议.md) 在 LEVIR 完整训练集独立重训 A0、P、C1、C2、C3、D。按精确末步验证 F1 锁定一个 C 与 D 组合重训。按[计划](docs/experiments/v2_quadtally/Run4-A_plan.json)执行，主比较 CD − P，best 单列。十九路末步重放后，分别判定性能、语义与定位机制。历史 source80 结果只做来源配对描述。
- 当前基线为 IAILD 预训练的 SChanger-small（A0）。正式网络类为 `models.quad_tally_cd.QuadTallyCD`。A2 四位置读出，A5 联合解码，A5-17 增加局部校准，双视图只改格均值。学生模块位于 `models/innovations/quad.py`。
- 第一轮用 A0、A1、A2、A5 配对比较。按 `docs/experiments/v1_quadtally/Run1_plan.json` 固定种子、预算和划分。IAILD 初始化在 AdamW 创建前完成。A5-17 只用训练来源中的 fit 拟合、dev 选强度。
- [Run2-A](docs/experiments/v1_quadtally/Run2-A_设计与执行记录.md)仅在 RSML-3 物理 GPU 1 上执行。按种子复制公共参数，四次训练、七路末步比较，best 单列。冻结读出只在 fit 拟合、dev 选强度。训练和续训使用同一物理发布目录，B、C 阶段独立安排。
- 验证阶段报告全局混淆矩阵导出的六指标、混合格 F1、纯背景 FP 和纯变化 FN。固定阈值、按标签对齐召回、开发集锁定阈值三种口径分开报告。
- 调研窗口、冒烟结果和独立重训各自独立记录。保留全部对照组、种子和未改善的结果。

## 工程约定

- [模型说明](models/README.md)、[脚本说明](train_scripts/README.md)、[工具说明](tools/README.md) 分别维护代码接口、训练路径与日常操作。正式实验按 `版本/Run/数据集` 保存。
- 服务器为 RSML-3，环境 `quadtallycd`。使用共享 GPU 前先看实时占用。模型权重留在指定检查点目录。连接配置、数据、权重和缓存不进 Git。
- 变更模型或训练代码时用 `python -m pytest tests -q` 检查对应行为。骨干或数据接口变化时，运行 `python -m tools.smoke_check` 检查真实输入与预训练载入。脚本变更用 `DRY_RUN=1` 确认组合命令。
- 实验完成后下载 outputs 文本，运行 `python tools/collect_metrics.py --dry-run` 查看将归集的轮次，再更新指标表与对应实验记录。研究方向、进展或入口变化时同步更新 README。
- GitHub 为 [YuqiWang-code/QuadTally-CD](https://github.com/YuqiWang-code/QuadTally-CD)，主分支 `main`。工作区、服务器与公开仓库使用同一份模型、计划和文档。
- 用 `python tools/server_sync.py upload` 发布已提交版本，服务器新任务从 `/home/yqwang/projects/QuadTally-CD/current` 进入。检查 `.commit` 与训练记录。Run1 的原始运行目录单独保留。
