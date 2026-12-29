# Run4-A · 语义调制与跨格传播

[实验设计](../../../docs/experiments/v2_quadtally/Run4-A_实验建议.md) · [训练计划](../../../docs/experiments/v2_quadtally/Run4-A_plan.json) · [队列入口](queue.sh)

RSML-3 物理 GPU 0。LEVIR-CD-256 完整训练集 7,120 对切片。种子 36，每组 49,500 步，共 346,500 步。队列在同一物理发布目录内串行执行，按 UUID 指定训练与评测进程。

1. 训练 A0、P（A2）、C1、C2、C3、D 六组。每组独立加载 IAILD 初始化，断点按 `--resume auto` 恢复。
2. 六组全部完成后，按 C1、C2、C3 的未舍入末步验证 F1 选最高者，并列时按该顺序优先。选择写入 `outputs/v2_quadtally/Run4-A_selection.json`。只训练入选 C 与 D 的组合。
3. 第七组完成后执行 `tools.screen_run4a`，一次汇总七个训练模型、十二路冻结对照和十二项历史比较，十九路分别进行单视图交错测速。报告保存在 `outputs/v2_quadtally/Run4-A_screen_report.json`。配对通过且报告的训练计划、提交与入选组合相符时，重启会跳过已完成的评测。

## 当前训练版本

[正式训练](../../../docs/experiments/v2_quadtally/Run4-A_执行记录.md) 固定在 `/home/yqwang/projects/QuadTally-CD/releases/f4d82636ff17/`。本轮查询或恢复均从此目录进入。

## 预览与启动

计划中 `approved` 为 `false` 时只开放预览和状态查询。没有选择记录时，预览列出六条训练命令和三个待选组合。已有记录时，只列出锁定的第七组。预览和查询均不改变选择。

```bash
cd -P /home/yqwang/projects/QuadTally-CD/releases/f4d82636ff17
pwd -P
cat .commit
script=train_scripts/v2_quadtally/Run4-A/queue.sh
/home/yqwang/miniforge3/envs/quadtallycd/bin/python -B -m tools.screen_run4a --check-reference
DRY_RUN=1 bash "$script"
bash "$script" --status
```

使用已批准的发布版本启动。队列记录卡上已有任务及使用率，训练可用显存达到 6,656 MiB、评测达到 4,096 MiB 就启动，低于门槛每 15 秒复查。共享卡条件下的延迟仅供参考。

```bash
nvidia-smi -i 0
GPU=0 BACKGROUND=1 bash "$script"
tail -n 10 outputs/v2_quadtally/Run4-A_logs/queue.log
```

## 中断恢复

回到首次启动时 `pwd -P` 打印的 `releases/<提交前 12 位>` 目录，使用同一组路径和启动命令。队列依据训练配置、验证记录与检查点判断进度。共享显存变化导致 CUDA 显存不足时，间隔 15 秒重新排队，按原参数从最近断点恢复。同一任务第二次显存不足起每次把所需可用显存提高 1,024 MiB，最多增加 6,144 MiB。其余未完成训练自动重试一次，仍失败则退出。已锁定的组合保持不变，选择冲突时停止。七组完成后若评测中断，重启只补评测。并发队列由 `Run4-A_logs/queue.lock` 排斥。

当前任务与完成列表见 `outputs/v2_quadtally/Run4-A_queue_state.json`，训练日志位于 `Run4-A_logs/`。训练记录和权重分别放在输出根与检查点根下同名的 `v2_quadtally/Run4-A_<组名>_LEVIR_seed36_strict/LEVIR-CD-256/`。
