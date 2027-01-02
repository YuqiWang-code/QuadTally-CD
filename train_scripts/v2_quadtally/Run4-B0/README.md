# Run4-B0 · 跨种子复验

[实验计划](../../../docs/experiments/v2_quadtally/Run4-B0_plan.json) · [Run4-A 记录](../../../docs/experiments/v2_quadtally/Run4-A_执行记录.md) · [队列入口](queue.sh) · [跨阶段配对](../../../tools/screen_run4b0.py)

**2027-01-02 21:05 已完成十组训练和三种子 66 路配对验证，队列状态 `completed`，无活动任务。** 以下为启动与恢复说明；复查或补评测时仍使用原发布目录，不要重复派发已完成组。

RSML-3 物理卡 0 串行运行。每个种子按 A0、P（A2）、C3、D、C3+D 顺序，在 LEVIR-CD-256 完整训练集各训练 49,500 步。先做种子 42，再做 73，合计 495,000 步。C3 沿用 Run4-A 的选择，种子 36 只重放已有权重。

## 启动

首次进入已发布的物理目录，记住 `pwd -P` 和 `.commit`。预检核对种子 36 的验证归档和五组末步权重。新队列预览应列出十条训练命令和一条跨阶段评测命令。状态查询和预览均不写入训练记录。

```bash
cd -P /home/yqwang/projects/QuadTally-CD/current
pwd -P
cat .commit
script=train_scripts/v2_quadtally/Run4-B0/queue.sh
/home/yqwang/miniforge3/envs/quadtallycd/bin/python -B -m tools.screen_run4b0 --check-reference
DRY_RUN=1 bash "$script"
nvidia-smi -i 0
GPU=0 BACKGROUND=1 bash "$script"
```

训练与评测进程绑定物理卡 0 的 UUID。可用显存达到 6,656 MiB 即可训练，达到 4,096 MiB 即可评测。显存不足每 15 秒复查。遇到 CUDA 显存分配失败自动排队，同一任务第二次失败起每次增加 1,024 MiB 余量，最多增加 6,144 MiB。其他训练失败自动重试一次，仍失败则停止。

## 查看与恢复

```bash
bash train_scripts/v2_quadtally/Run4-B0/queue.sh --status
tail -n 8 outputs/v2_quadtally/Run4-B0_logs/queue.log
cat outputs/v2_quadtally/Run4-B0_queue_state.json
```

队列退出后，回到首次启动时记录的物理发布目录，确认提交一致，再运行 `GPU=0 BACKGROUND=1 bash train_scripts/v2_quadtally/Run4-B0/queue.sh`。队列锁由训练子进程继承，避免同时启动两个队列。按 `--resume auto` 恢复未完成组，跳过完整组。评测中断时只补评测，已完成报告须匹配当前提交、计划和配对结果。

每组在输出根和检查点根使用相同相对路径，例如 `v2_quadtally/Run4-B0_A2_C3D_LEVIR_seed73_strict/LEVIR-CD-256/`。末六次验证保留 `val_35750.pth`、`val_38500.pth`、`val_41250.pth`、`val_44000.pth`、`val_46750.pth` 和 `last.pth`。只有最后一份用于断点续训。另存 `best.pth`。

十组完成后自动生成 `outputs/v2_quadtally/Run4-B0_screen_report.json`。原始末步结果用于跨种子判定，最佳步、冻结干预和浅层 BN 重估分开解释。每轮日志位于 `outputs/v2_quadtally/Run4-B0_logs/`，其中 `screen.log` 记录跨阶段评测。
