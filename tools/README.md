# 工具入口

在仓库根目录执行。服务器 Python 与本机同步配置见[环境说明](../docs/QuadTally-CD_服务器环境与数据说明.md)。

| 命令 | 用途 |
|---|---|
| `python -B -m tools.smoke_check --run4a --device cuda` | 用真实训练切片检查九种初始配置、C3+D 梯度及第四步确定性恢复 |
| `python -B -m tools.run4a_cost --network` | 统计端到端 Run4-A 模型的总参数、卷积 MAC 和单视图估算 FLOPs |
| `python -B -m tools.screen_run4a --check-reference --outputs outputs` | 读取 Run3-C 配对归档，核对跨阶段参照 |
| [screen_run4b0.py](screen_run4b0.py) · [run4b0_decision.py](run4b0_decision.py) | [Run4-B0](../docs/experiments/v2_quadtally/Run4-B0_实验方案.md) 复用历史种子，配对汇总三种子原生末步、冻结干预和浅层 BN 重估 |
| [run4a_plan.py](run4a_plan.py) · [screen_run4a.py](screen_run4a.py) | [队列](../train_scripts/v2_quadtally/Run4-A/README.md)锁定第七组，重放七个训练模型和十二路冻结对照，按来源计算配对区间及历史差值 |
| [run4a_eval.py](run4a_eval.py) · [run4a_decision.py](run4a_decision.py) | 冻结干预、固定预测数量的定位诊断、交错测速和[科研判定](../docs/experiments/v2_quadtally/Run4-A_实验建议.md) |
| `python -B -m tools.run4a_design` | 从 Run3-C 验证计数复算整格判反、纯格部分错与增减选代价，在 CPU 合成输入上核算 Run4-A 两条候选分支的参数和卷积 MAC |
| `python -B -m tools.run4a_cost` | 比较 A0、P、各单支与组合的单视图硬掩码路径，估算浮点运算，分列比较和张量重排规模 |
| [run4a_probe.py](run4a_probe.py) | 冻结 Run3-A 末步，分别用 `--study probe` 和 `--study geometry` 对照整格语义与跨格细节。[来源划分与命令](../docs/experiments/v2_quadtally/Run4-A_冻结分支对照.md) |
| [run4a_scalar.py](run4a_scalar.py) | 用开发集锁定一个固定的邻域系数，与逐像素学习系数对照 |
| [run4a_edits.py](run4a_edits.py) · [run4a_stats.py](run4a_stats.py) | 统计纠错与误改，固定预测数重放格内排序，按原图配对重采样 |
| [run4a_audit.py](run4a_audit.py) | 核实预训练来源、初始梯度和四库训练标签，复算 A2-low 冻结验证的可修正范围。[命令与口径](../docs/experiments/v2_quadtally/Run4-A_结构审核与改进建议.md) |
| `python tools/server_sync.py check` | 查看 RSML-3 主机、项目路径和输出链接 |
| `python tools/server_sync.py upload` | 按 Git 提交发布到独立目录，更新 current 与版本标记 |
| `python tools/server_sync.py download` | 拉取 outputs 日志和指标 |
| `python -m tools.dataset_stats --datasets LEVIR --splits train val` | 配对完整性与标签占比 |
| `python -m tools.smoke_check` | 用真实训练切片检查四组模型的初始化与梯度更新 |
| `python -m tools.calibrate --checkpoint … --output …` | 用 A5 的训练留出图拟合 A5-17 |
| `python -m tools.diagnose_v1 --checkpoint … --reference-a2 … --output …` | A5-17 与同种子 A2 在验证集三档同召回下的 H 诊断 |
| `python -m tools.summarize_v1_val` | 汇总四组完整 Run1 结果 |
| `bash train_scripts/v1_quadtally/Run2-A/queue.sh --status` | 查看 Run2-A 队列、卡 1 和断点状态，使用原训练发布目录 |
| `python -m tools.queue_run --plan docs/experiments/v1_quadtally/Run2-A_plan.json --dry-run` | 预览四组训练及自动筛选 |
| [screen_run2a.py](screen_run2a.py) | 队列在四组训练结束后拟合并锁定读出，比较七路验证与实测延迟，生成判定 |
| [run2a_source_pairs.py](run2a_source_pairs.py) | 用 Run2-A 末步权重在验证集按原图配对重采样，估计全图及混合格 F1 差值的样本波动 |
| `bash train_scripts/v1_quadtally/Run2-B/queue.sh --status` | 在[训练发布目录](../docs/experiments/v1_quadtally/Run2-B_执行记录.md)查询卡 0 串行队列和断点 |
| `python -m tools.screen_run2b --check-reference` | 在 CPU 核对 Run2-A 四份末步权重、训练摘要及原报告 |
| [screen_run2b.py](screen_run2b.py) | 训练完成后自动配对两个阶段的六组权重，调用[八路验证与测速](run2b_eval.py)和[来源重采样与科研判定](run2b_decision.py) |
| `python -m tools.summarize --plan docs/experiments/v1_quadtally/Run2_plan.json --dry-run` | 预览严格配对差值与判定，去掉 dry-run 落盘 |
| `python -m tools.benchmark --variant a5 --output .tmp/a5.json` | 本地结构测速，正式 GPU 交错计时见 [Run2-A](../train_scripts/v1_quadtally/Run2-A/README.md) |
| `python tools/collect_metrics.py --dry-run` | 预览正式记录，去掉 `--dry-run` 更新指标表 |
| `python tools/build_snapshot.py --version v1.0-Run1 --run Run1 --revision f3233ea` | 按训练版本及已提交的完整摘要归档 |

## Run3-C 两档监督与两种数量判决

[队列](../train_scripts/v1_quadtally/Run3-C/README.md)在物理卡 1 训练 A2-mid 后执行[跨阶段汇总](screen_run3c.py)。[九路验证](run3c_eval.py)对每个 B1 使用同一训练权重的 B0 统计增选、减选的纠错和新错。[判定](run3c_decision.py)处理 15 项配对差值及主次终点。报告为 `Run3-C_screen_report.json`。归集时 A2-mid 的 best 和 last 对应 B0，另记一行 mid_b1 的 frozen。

## Run3-B 数量决策

从[启动脚本](../train_scripts/v1_quadtally/Run3-B/README.md)进入[冻结评测](screen_run3b.py)。在 fit 上拟合、dev 上锁定后，[逐来源计数](run3b_eval.py)与 Run3-A 六条原始路径对齐。[配对与判定](run3b_decision.py)只允许 B3 进入确认。四条路径用 `frozen` 标签归入指标表，步数沿用 A2-low 检查点。

## Run3-A 三种监督强度比较

正式评测后，用 `python -m tools.run3a_ranking` 在同一卡复用八份权重中的六份 A2、A5，对验证集混合格按真实 K 取前 K 个位置。诊断单列在 `Run3-A_ranking.json`，用于区分阈值计数和格内排序。真实 K 仅供分析，不参与推理与候选判定。

在[训练发布目录](../docs/experiments/v1_quadtally/Run3-A_执行记录.md)运行 `python -m tools.screen_run3a --check-reference`，用 CPU 载入 Run2-A 与 Run2-B 的六份末步权重。两组低权重训练结束后，[独立评测命令](../train_scripts/v1_quadtally/Run3-A/README.md)通过 `--screen-from` 指定原训练版本，在卡 1 调用[跨阶段汇总](screen_run3a.py)、[十四路重评](run2b_eval.py)和[配对判定](run3a_decision.py)。主结果见报告中的 `pairing`、`metrics`、`source_pairs` 和 `decision.candidates`。

## Run2-A 末步配对分析

在 RSML-3 含分析脚本的发布目录中，检查卡 1 空闲后执行。读取已完成筛选报告标明的训练版本和末步权重。按 64 对来源图配对重采样，每次重新汇总像素混淆计数。探索性区间与预先确定的七路判定分开报告。

```bash
nvidia-smi -i 1
CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader)" \
    /home/yqwang/miniforge3/envs/quadtallycd/bin/python -m tools.run2a_source_pairs
```

## 候选冻结与最终评测

确定候选后，使用同一物理发布目录冻结和评测。下例指定开发集至少达到 92% 召回的最大可用浮点阈值。预设固定阈值时将 `--dev-recall 0.92` 替换为 `--threshold 0.5`。双视图增加 `--dual-view`。原始 Run1 权重另传 `--training-commit f3233ea`。

```bash
python -m tools.freeze --checkpoint "$checkpoint" --dev-recall 0.92 --output "$candidate"
python -m models.test --freeze "$candidate" --split val
```

`checkpoint` 为定版权重绝对路径，`candidate` 为独立输出目录中的新 JSON 路径。冻结后，检查点同目录保存权重副本，清单记录原始版本、评测版本、归一化、数据划分、校准参数、推理方式和阈值来源。冻结只读取 test 文件名。最终评测使用 `python -m models.test --freeze "$candidate" --split test`。写入同名的 `.val.json` 和 `.test.json`，同一冻结配置已有 test 结果时停止。
