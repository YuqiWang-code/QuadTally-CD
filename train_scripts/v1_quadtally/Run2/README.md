# Run2 · 三种子确认草案（停用）

当前入口为 [Run2-A](../Run2-A/README.md)，仅使用物理 GPU 1。此目录保留原三种子草案与配套脚本。

[研究问题与判定](../../../docs/experiments/v1_quadtally/Run2_设计与执行记录.md) · [计划](../../../docs/experiments/v1_quadtally/Run2_plan.json)

## 预览与状态

在 RSML-3 上使用发布版本。计划的 `approved` 为 false 时，仅允许预览与查询。

```bash
cd -P /home/yqwang/projects/QuadTally-CD/current
run=train_scripts/v1_quadtally/Run2
nvidia-smi
DRY_RUN=1 bash "$run/queue.sh"
bash "$run/queue.sh" --status
```

## 训练与恢复

确认实验方案后将 `approved` 设为 true，提交并发布。记录 `pwd -P` 与 `cat .commit`。选择空闲 GPU，下例为 0。恢复时回到同一物理发布目录，重复启动命令。

```bash
GPU=0 BACKGROUND=1 bash "$run/queue.sh"
tail -f outputs/v1_quadtally/Run2_logs/queue.log
```

每组启动前每 60 秒检查可用显存，至少 24,000 MiB 才执行。队列持有整轮互斥锁，后台训练进程继承该锁。每组单独记录输出。状态见 `outputs/v1_quadtally/Run2_queue_state.json`。

- 同版本、配置一致且产物完整的组自动跳过。中断组从 `last.pth` 恢复。没有有效记录的组从头开始。已有成绩但缺失断点或版本不匹配时停止。
- 训练进程异常退出后自动重试一次。队列本身退出或主机重启后，再次执行同一命令可自动识别进度。全部完成后自动汇总，汇总中断时重启只补汇总。
- 在新计划里统一设置 `seeds`、`steps`、`warmup`、`mixed_after`、`eval_every` 与 `save_every`。多个预算用不同的 `run` 名和独立计划，按 `python -m tools.queue_run --plan 计划一.json --plan 计划二.json --gpu 0 --dry-run` 的顺序串行执行。

## 后续实验

满足晋级条件后在空闲卡上单独执行校准和诊断。正式测速使用相同版本和独占空闲卡。两者均可加 `DRY_RUN=1` 查看命令。

```bash
GPU=0 bash "$run/diagnose.sh"
GPU=0 bash "$run/benchmark.sh"
```

候选定版操作见[工具说明](../../../tools/README.md)。队列不自动执行校准、冻结或 test。
