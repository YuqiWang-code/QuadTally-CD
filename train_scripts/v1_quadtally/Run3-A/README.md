# Run3-A · 两组低权重训练与十四路评测

[实验方案](../../../docs/experiments/v1_quadtally/Run3-A_实验方案.md) · [冻结计划](../../../docs/experiments/v1_quadtally/Run3-A_plan.json) · [队列](queue.sh)

本轮查询和恢复固定使用[原训练发布目录](../../../docs/experiments/v1_quadtally/Run3-A_执行记录.md)。核对 Run2 两轮的六份末步权重时只使用 CPU。

```bash
cd -P /home/yqwang/projects/QuadTally-CD/releases/4398ce180da3
nvidia-smi -i 0
cat .commit
DRY_RUN=1 bash train_scripts/v1_quadtally/Run3-A/queue.sh
CUDA_VISIBLE_DEVICES="" /home/yqwang/miniforge3/envs/quadtallycd/bin/python -m tools.screen_run3a --check-reference
```

启动与中断恢复使用同一命令。物理卡 0 按 UUID 绑定。每组启动前检查可用显存至少 16,384 MiB，训练允许共享。队列按 A2-low、A5-low 顺序运行，各 49,500 步。每 500 步和验证点保存断点，自动跳过已完成组，训练异常重试一次。已有存活队列时直接查看状态。

```bash
GPU=0 BACKGROUND=1 bash train_scripts/v1_quadtally/Run3-A/queue.sh
```

查询进度。状态中的 `resume` 表示已有可恢复断点，实际运行状态结合队列、进程与训练日志判断。

```bash
bash train_scripts/v1_quadtally/Run3-A/queue.sh --status
root=outputs/v1_quadtally
cat "$root/Run3-A_queue_state.json"
tail -n 5 "$root/Run3-A_logs/queue.log"
tail -n 3 "$root/Run3-A_logs/Run3-A_A2_LEVIR_seed36_strict.log"
```

训练结束后，队列以 60 秒间隔连续两次确认无计算进程、利用率不超过 5%、可用显存至少 24,000 MiB，再进行配对评测和计时。汇总到 `outputs/v1_quadtally/Run3-A_screen_report.json`。重启同版本队列可接续未完成的评测。
