# Run3-A · 两组低权重训练与十四路评测

[实验方案](../../../docs/experiments/v1_quadtally/Run3-A_实验方案.md) · [冻结计划](../../../docs/experiments/v1_quadtally/Run3-A_plan.json) · [队列](queue.sh)

本轮使用两个固定发布目录。[执行记录](../../../docs/experiments/v1_quadtally/Run3-A_执行记录.md)区分物理卡 0 训练和物理卡 1 评测。两者共用输出与检查点目录。

## 已完成训练的评测与状态查询

评测目录为 `024463f95894`。指定 `--screen-from` 时，队列要求两个训练组都在给定版本完成，缺失或不完整时停止。训练配置和检查点中的物理卡号仍为 0。队列按 UUID 绑定卡 1，报告分别记录训练与评测的卡号和提交。

```bash
cd -P /home/yqwang/projects/QuadTally-CD/releases/024463f95894
py=/home/yqwang/miniforge3/envs/quadtallycd/bin/python
plan=docs/experiments/v1_quadtally/Run3-A_plan.json
rev=4398ce180da3c900e97105adc000f58f6d90aff6
export CUDA_VISIBLE_DEVICES=""
"$py" -B -m tools.queue_run --plan "$plan" --gpu 1 --screen-from "$rev" --status
```

评测中断时，在上述目录和环境中接续。完整报告已存在时跳过。

```bash
nohup setsid "$py" -B -u -m tools.queue_run --plan "$plan" --gpu 1 --screen-from "$rev" </dev/null >>outputs/v1_quadtally/Run3-A_logs/launcher.log 2>&1 &
```

## 原训练入口

仅用于训练版本。核对 Run2 两轮的六份末步权重时只使用 CPU。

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
root=outputs/v1_quadtally
cat "$root/Run3-A_queue_state.json"
tail -n 5 "$root/Run3-A_logs/queue.log"
tail -n 3 "$root/Run3-A_logs/Run3-A_A2_LEVIR_seed36_strict.log"
```

评测队列以 60 秒间隔连续两次确认无计算进程、利用率不超过 5%、可用显存至少 24,000 MiB，再进行配对评测和计时。结果汇总到 `outputs/v1_quadtally/Run3-A_screen_report.json`。
