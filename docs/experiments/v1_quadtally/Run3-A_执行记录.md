# Run3-A · 低权重监督与格内修正执行记录

[实验方案](Run3-A_实验方案.md) · [冻结计划](Run3-A_plan.json) · [队列与恢复](../../../train_scripts/v1_quadtally/Run3-A/README.md) · [Run2-B 对照](Run2-B_结果复盘.md)

**2026-12-28 23:55:41（北京时间），A2-low 在 RSML-3 物理 GPU 0 启动。** A5-low 串行接续。两组各从配对初值训练 49,500 步，种子 36，LEVIR-CD-256，batch 8。第 9,901 步启用 0.01 额外混合格数量监督。每组 18 次验证，共 99,000 步。

| 项目 | 执行记录 |
|---|---|
| 训练与评测版本 | `4398ce180da3c900e97105adc000f58f6d90aff6` |
| 对照版本 | Run2-A `ad330e3b2d79`、Run2-B `b9c30ed70ab7`，CPU 已载入六份 49,500 步权重 |
| 设备 | RTX 5090，按物理 GPU 0 的 UUID 绑定，环境 `quadtallycd` |
| 启动前 | 23:55:40，利用率 96%，已用 5,837 MiB，可用 26,266 MiB，已有两个计算进程 |
| 进程 | 后台队列 PID 779390，首组 A2-low PID 779574，首步于 23:55:45 写入 |
| 首次定期断点 | 23:57:13 写入第 500 步，含权重系数 0.01 和 AdamW 状态 |

## 运行目录与恢复

```bash
cd -P /home/yqwang/projects/QuadTally-CD/releases/4398ce180da3
bash train_scripts/v1_quadtally/Run3-A/queue.sh --status
tail -n 4 outputs/v1_quadtally/Run3-A_logs/queue.log
tail -n 3 outputs/v1_quadtally/Run3-A_logs/Run3-A_A2_LEVIR_seed36_strict.log
```

队列中断后，从上面的原始发布目录按原命令恢复。每 500 步及验证点更新 `last.pth`，恢复要求版本、数据和训练配置一致，包含额外监督权重。

```bash
GPU=0 BACKGROUND=1 bash train_scripts/v1_quadtally/Run3-A/queue.sh
```

组目录为 `v1_quadtally/Run3-A_{A2,A5}_LEVIR_seed36_strict/LEVIR-CD-256/`。文本记录位于 `/home/yqwang/outputs/QuadTally-CD/`，检查点位于 `/share_datasets/yqwang/checkpoints/QuadTally-CD/`。

## 评测安排

干预前检查 2,750、5,500、8,250 步。干预后首次验证为 11,000 步。两组训练结束后队列等待卡 0 空闲，重评十四条路径，计算来源图配对区间并交错测速。汇总文件为 `outputs/v1_quadtally/Run3-A_screen_report.json`。主比较固定末步，最佳检查点单列，候选判定见[预设规则](Run3-A_实验方案.md)。
