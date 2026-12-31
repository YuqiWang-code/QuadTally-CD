# Run4-B0 · 跨种子复验执行记录

[复验方案](Run4-B0_实验方案.md) · [计划](Run4-B0_plan.json) · [启动与恢复](../../../train_scripts/v2_quadtally/Run4-B0/README.md) · [A0 配置](../../../outputs/v2_quadtally/Run4-B0_A0_LEVIR_seed42_strict/LEVIR-CD-256/config.json) · [模型规模](../../../outputs/v2_quadtally/Run4-B0_A0_LEVIR_seed42_strict/LEVIR-CD-256/complexity.json)

**2026-12-31 20:32:49，RSML-3 物理 GPU 0 开始训练种子 42 的 A0。** 时间均为北京时间。训练与恢复锁定版本 [c233d97e99fe](https://github.com/YuqiWang-code/QuadTally-CD/commit/c233d97e99fe55b6820591f9f489d5dd9d1f41bb)。队列按种子 42、73 顺序，各自执行 A0 → P → C3 → D → C3+D，每组 49,500 步，合计 495,000 步。

| 时间 | 启动实测 |
| --- | --- |
| 20:32:31 | RTX 5090，已用 23,210 MiB，可用 8,894 MiB，利用率 100%，已有 7 个计算进程。Run4-A 配对归档校验通过，十组均待运行 |
| 20:32:48 | 后台队列 PID 3262712，训练任务按物理卡 0 UUID 绑定 |
| 20:32:49 | A0 首次派发，可用显存 8,894 MiB，训练 PID 3263084 |
| 20:32:57 | A0 第 1 步，loss 24.365818，学习率 2.020202 × 10⁻⁷ |
| 20:33:09 | A0 进程显存 6,608 MiB，卡上剩余 2,278 MiB |
| 20:33:36 | 队列与训练进程工作目录均为训练发布目录 |
| 20:33:57 | A0 第 100 步，loss 21.913166，学习率 2.020202 × 10⁻⁵。从首步起约 1.65 步/秒，尚未包含验证耗时 |

A0 在创建优化器前加载 IAILD 预训练权重 598 个状态条目、580,849 个参数，编码器 226 个条目、225,018 个参数。全网 607,305 个参数，每对 256×256 双时相 RGB 输入卷积计算量为 5.3584 GMAC。训练使用 7,120 对切片，验证 1,024 对切片。首个验证点为 2,750 步。

## 服务器记录

| 用途 | 路径 |
| --- | --- |
| 训练与恢复 | `/home/yqwang/projects/QuadTally-CD/releases/c233d97e99fe/` |
| 日志 | `/home/yqwang/outputs/QuadTally-CD/v2_quadtally/Run4-B0_logs/` |
| 队列状态 | `/home/yqwang/outputs/QuadTally-CD/v2_quadtally/Run4-B0_queue_state.json` |
| 模型、优化器及末段快照 | `/share_datasets/yqwang/checkpoints/QuadTally-CD/v2_quadtally/Run4-B0_*/LEVIR-CD-256/` |
| 完训后自动汇总 | `/home/yqwang/outputs/QuadTally-CD/v2_quadtally/Run4-B0_screen_report.json` |

状态查询从上述训练目录执行。后续记录版本会更新 current，已启动的队列与恢复仍使用原发布目录。

```bash
cd -P /home/yqwang/projects/QuadTally-CD/releases/c233d97e99fe
GPU=0 bash train_scripts/v2_quadtally/Run4-B0/queue.sh --status
tail -n 5 outputs/v2_quadtally/Run4-B0_logs/queue.log
```

训练结束后，队列自动重放 Run4-A 的种子 36 与本轮 42、73。每个种子有 5 路原生末步、12 路冻结干预和 5 路训练图像 BN 重估。42、73 的结果单列。原生末步决定是否继续 C3 路线，后续结构训练另行安排。
