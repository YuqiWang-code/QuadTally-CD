# Run2-B · 额外混合格数量监督消融

[实验方案](../../../docs/experiments/v1_quadtally/Run2-B_实验方案.md) · [冻结配置](../../../docs/experiments/v1_quadtally/Run2-B_plan.json) · [队列](queue.sh) · [汇总](../../../tools/screen_run2b.py)

## 启动与续训

[本轮队列](../../../docs/experiments/v1_quadtally/Run2-B_执行记录.md)固定在 RSML-3 发布目录 `b9c30ed70ab7`。状态查询和续训均使用该目录。检查 Run2-A 的末步数据与权重时只用 CPU。

```bash
cd -P /home/yqwang/projects/QuadTally-CD/releases/b9c30ed70ab7
pwd -P
cat .commit
run=train_scripts/v1_quadtally/Run2-B
nvidia-smi -i 0
DRY_RUN=1 bash "$run/queue.sh"
bash "$run/queue.sh" --status
CUDA_VISIBLE_DEVICES="" /home/yqwang/miniforge3/envs/quadtallycd/bin/python -m tools.screen_run2b --check-reference
```

后台启动与故障恢复使用同一条命令。恢复时先回到本轮训练的原始发布目录。队列或训练进程仍存活时无需重复提交。

```bash
GPU=0 BACKGROUND=1 bash train_scripts/v1_quadtally/Run2-B/queue.sh
```

固定物理 GPU 0，按 UUID 暴露给训练子进程。每组启动只检查可用显存是否达到 16,384 MiB。卡不足时每 60 秒重新查询。按 A2-off、A5-off 顺序各训练 49,500 步，训练组名沿用 a2、a5，Run2-B 独立存储。每 500 步及验证点保存断点，从同版本同配置的 last 自动续训，完整组跳过，训练异常自动重试一次。训练和筛选共享队列锁。

## 观察进度

```bash
root=outputs/v1_quadtally
cat "$root/Run2-B_queue_state.json"
tail -n 5 "$root/Run2-B_logs/queue.log"
tail -n 3 "$root/Run2-B_logs/Run2-B_A2_LEVIR_seed36_strict.log"
tail -n 3 "$root/Run2-B_logs/Run2-B_A5_LEVIR_seed36_strict.log"
```

状态文件中的显存、利用率均为启动或等待快照。实时情况以 `nvidia-smi -i 0` 为准。`--status` 中的 `resume` 表示已有未完成组的断点，运行状态见队列记录和最新日志。权重保存在 `/share_datasets/yqwang/checkpoints/QuadTally-CD/v1_quadtally/Run2-B_<组别>_LEVIR_seed36_strict/LEVIR-CD-256/`。

## 自动重评

两组完成后，队列以 60 秒间隔连续两次确认卡 0 无计算进程、利用率至多 5%、可用显存至少 24,000 MiB。随后重评六路机制读出及两个外部对照，交错测速，产出 `Run2-B_screen_report.json`。检查 `pairing.passed`、`decision.mechanism` 与 `decision.candidates`。筛选中断时重新提交原队列即可复用训练结果。Run2-C、跨数据集和 test 独立安排。
