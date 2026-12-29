# Run3-C · A2-mid 训练与 B0、B1 评测

[实验方案](../../../docs/experiments/v1_quadtally/Run3-C_实验方案.md) · [训练计划](../../../docs/experiments/v1_quadtally/Run3-C_plan.json) · [队列入口](queue.sh)

首次从 RSML-3 的已发布版本进入。训练和评测均只使用物理 GPU 1，由队列按 UUID 绑定。验证历史权重时仅用 CPU。

```bash
cd -P /home/yqwang/projects/QuadTally-CD/current
cat .commit
script=train_scripts/v1_quadtally/Run3-C/queue.sh
DRY_RUN=1 bash "$script"
CUDA_VISIBLE_DEVICES="" /home/yqwang/miniforge3/envs/quadtallycd/bin/python -B -m tools.screen_run3c --check-reference
nvidia-smi -i 1
GPU=1 BACKGROUND=1 bash "$script"
```

训练需要可用显存至少 8,192 MiB，验证需要至少 4,096 MiB，允许共享。完成训练后直接执行九路重评与五路交错计时，报告写入 `outputs/v1_quadtally/Run3-C_screen_report.json`。共享计时不参与速度晋级。

```bash
root=outputs/v1_quadtally
bash train_scripts/v1_quadtally/Run3-C/queue.sh --status
tail -n 5 "$root/Run3-C_logs/queue.log"
tail -n 3 "$root/Run3-C_logs/Run3-C_A2_LEVIR_seed36_strict.log"
```

中断恢复使用原始发布目录 `releases/<训练提交前 12 位>` 和相同的启动命令。训练中断自动重试一次。已有检查点按完整状态恢复，已有末步只补评测，报告已完成则跳过。训练记录和权重分别以输出根及检查点根下的 `v1_quadtally/Run3-C_A2_LEVIR_seed36_strict/LEVIR-CD-256/` 存放。
