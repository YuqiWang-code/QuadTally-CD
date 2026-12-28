# Run2-B · 配对损失消融执行记录

[实验方案与判定](Run2-B_实验方案.md) · [训练计划](Run2-B_plan.json) · [队列与恢复](../../../train_scripts/v1_quadtally/Run2-B/README.md) · [Run2-A 对照](Run2-A_结果复盘.md)

**2026-12-28 16:43:05（北京时间），A2-off 在 RSML-3 物理 GPU 0 启动。** A5-off 排在第二位。两组在 LEVIR-CD-256 上分别从配对初值训练 49,500 步，合计 99,000 步。种子 36，batch 8，训练来源 356 对原图，验证 1,024 对切片。每 2,750 步验证，末步用于主比较，最佳 F1 单列。

## 训练版本与设备

| 项目 | 启动记录 |
|---|---|
| Run2-A 对照 | `ad330e3b2d79685db69815ed2d4ff9083bda6f18`，物理 GPU 1。已在 CPU 载入 A0、A1、A2、A5 的 49,500 步权重并核对归档记录 |
| Run2-B 训练与评测 | `b9c30ed70ab77f5b18a95cb52e31c986f60e5dad`，物理 GPU 0，按 UUID 绑定，环境 `quadtallycd` |
| 启动前实测 | 16:43:04，RTX 5090，利用率 0%，已用 1,726 MiB，可用 30,378 MiB，已有 1 个计算进程 |
| 后台队列 | PID 1670715，A2-off 初始训练 PID 1670894。16:43:09 写入首步，16:45:19 已写入 1,000 步断点 |
| 训练变量 | 与同架构 Run2-A 对照相比，`mixed_after` 从 9,900 改为 49,500。全格数量损失权重 0.2 保留，额外混合格项全程关闭 |

## 运行与恢复

训练和恢复固定使用同一物理发布目录。查询状态与最近进度时执行

```bash
cd -P /home/yqwang/projects/QuadTally-CD/releases/b9c30ed70ab7
bash train_scripts/v1_quadtally/Run2-B/queue.sh --status
root=outputs/v1_quadtally
cat "$root/Run2-B_queue_state.json"
tail -n 4 "$root/Run2-B_logs/queue.log"
tail -n 3 "$root/Run2-B_logs/Run2-B_A2_LEVIR_seed36_strict.log"
```

队列退出后，在上述目录按原启动命令恢复。队列跳过已完成组，未完成组读取最近一次 `last.pth`。每 500 步、验证点和末步保存断点。

```bash
GPU=0 BACKGROUND=1 bash train_scripts/v1_quadtally/Run2-B/queue.sh
```

组目录为 `v1_quadtally/Run2-B_{A2,A5}_LEVIR_seed36_strict/LEVIR-CD-256/`。配置、复杂度、验证曲线与摘要位于 `/home/yqwang/outputs/QuadTally-CD/` 下，权重位于 `/share_datasets/yqwang/checkpoints/QuadTally-CD/` 下。

## 跨阶段判定

两阶段训练分别使用卡 1 和卡 0。逐组核对 2,750、5,500、8,250 步的全图和分区计数。第 9,901 步起两种损失设置才有差异，11,000 步为首次干预后验证。两组完成后，队列等待卡 0 空闲，统一重评六条机制路径和 A0、A1，对照归档计数并交错测速。配对不成立时暂停归因和晋级。

[跨阶段报告程序](../../../tools/screen_run2b.py)写入 `outputs/v1_quadtally/Run2-B_screen_report.json`，分别汇总损失变化、联合训练、推理读出与交互效应。判定只使用验证集，独立种子确认另行安排。
