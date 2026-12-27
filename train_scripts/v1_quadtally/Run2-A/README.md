# Run2-A · 单卡机制筛选

[冻结计划](../../../docs/experiments/v1_quadtally/Run2-A_plan.json) · [设计、判定与执行记录](../../../docs/experiments/v1_quadtally/Run2-A_设计与执行记录.md)

## 队列

在 RSML-3 上进入本轮训练的物理发布目录。首次启动从 current 进入，续训使用记录中的 releases 目录。物理 GPU 1 由队列按 UUID 绑定，工作进程只看到这一张卡。

```bash
cd -P /home/yqwang/projects/QuadTally-CD/current
pwd -P
cat .commit
run=train_scripts/v1_quadtally/Run2-A
nvidia-smi -i 1
DRY_RUN=1 bash "$run/queue.sh"
bash "$run/queue.sh" --status
```

首次启动与中断恢复使用同一条命令。正常运行或等待期间无需重复提交。

```bash
GPU=1 BACKGROUND=1 bash "$run/queue.sh"
tail -f outputs/v1_quadtally/Run2-A_logs/queue.log
```

训练直接共享物理 GPU 1，按 A0、A1、A2、A5 顺序串行执行，种子 36。每组启动时采集一次显存、利用率和计算进程数，随启动事件写入队列日志和 `Run2-A_queue_state.json`。这些数值是启动时的快照。各组日志为 `Run2-A_<组别>_LEVIR_seed36_strict.log`。

## 筛选与恢复

四组完成后，队列每 60 秒检查物理 GPU 1。连续两次无计算进程、利用率不超过 5% 且剩余显存至少 24,000 MiB 后，自动调用 `tools.screen_run2a`，减少同卡任务对推理计时的干扰。筛选只读末步权重，拟合门控、选择强度，保存 `readouts.pth` 后统一验证并交错计时。七路结果和各项判定写入 `Run2-A_screen_report.json`。训练权重与门控系数只留在检查点目录。

若训练子进程异常，队列自动重试一次。队列进程结束后，回到原发布目录重复启动命令。完成组自动跳过，未完成组由 `last.pth` 恢复。若筛选中断，重启后可复用已锁定的强度和门控参数。只有同一提交和计划下的完整报告才会被跳过。后续 Run2-B、Run2-C 和 test 均需单独安排。
