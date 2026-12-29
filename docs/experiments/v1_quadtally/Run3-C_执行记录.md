# Run3-C · A2-mid 训练与数量判决执行记录

[冻结方案](Run3-C_实验方案.md) · [计划](Run3-C_plan.json) · [队列与恢复](../../../train_scripts/v1_quadtally/Run3-C/README.md) · [实际配置](../../../outputs/v1_quadtally/Run3-C_A2_LEVIR_seed36_strict/LEVIR-CD-256/config.json) · [模型规模](../../../outputs/v1_quadtally/Run3-C_A2_LEVIR_seed36_strict/LEVIR-CD-256/complexity.json)

**2026-12-29 14:08:06，RSML-3 物理卡 1 启动 A2-mid。** 训练预算 49,500 步，种子 36。完成后同一后台队列重评两档监督的 B0 和 B1，生成九路报告。时间均为北京时间。

## 启动记录

| 时间 | 运行记录 |
| --- | --- |
| 14:07:44 | 预演确认一组 A2 训练和一项 Run3-C 评测。CPU 成功载入 Run2-A、Run2-B、Run3-A 的六份历史末步权重 |
| 14:08:04 | 卡 1 为 RTX 5090，利用率 0%，已用 3,330 MiB，可用 28,782 MiB，已有一个计算进程 |
| 14:08:06 | 队列 PID 513105 启动训练进程 513433，按物理卡 1 的 UUID 绑定。入队采样利用率 35%，可用 28,782 MiB |
| 14:08:10 | 第 1 步，loss 13.812820，学习率 2.020202 × 10⁻⁷ |
| 14:09:23 | 第 500 步，loss 7.265854。首次定期断点保存训练参数、AdamW、随机状态及数据进度 |
| 14:09:41 | 队列和训练进程均在运行。读取第 500 步断点，确认种子 36、物理卡 1、额外权重 0.03 及 9,900 步干预前窗口 |

## 配对依据

模型参数量 593,076，输入一对 256×256 RGB 图像，卷积 3.8954 GMAC。IAILD 初始化载入 524 个键、566,224 个参数。主训练 5,696 对切片，验证 1,024 对切片。实际配置与 A2-low 逐项比较，仅轮次、发布版本、物理卡号和额外监督权重不同。

前 500 步六个采样点的损失与 Run2-A 的 A2-on、Run2-B 的 A2-off、Run3-A 的 A2-low 在日志精度下一致。

| 步数 | 1 | 100 | 200 | 300 | 400 | 500 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 四档共同 loss | 13.812820 | 13.245934 | 12.213875 | 9.936633 | 8.527099 | 7.265854 |

## 干预前验证

14:14:22 核对首个验证点。第 2,750 步的全图 TP、FP、FN、TN，混合格 TP、FP、FN，以及纯背景 FP、纯变化 FN 共九项计数与 Run2-A、Run2-B、Run3-A 同步数的 A2 结果逐项一致。各比率含 κ 均乘 100，错误按像素计。

| 步数 | Recall | Precision | OA | F1 | IoU | κ | 混合格 F1 | 纯背景 FP | 纯变化 FN |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,750 | 90.1211 | 88.4159 | 99.0899 | 89.2604 | 80.6038 | 88.7852 | 56.2020 | 230,971 | 186,197 |

其余干预前配对点为 5,500、8,250 步。第 9,901 步启用额外混合格项，11,000 步首次验证干预效果。每 500 步和验证点保存断点。末步重评后按预设规则分别报告 mid_b0 和 mid_b1，保留 B0 主终点。

## 运行目录

训练与评测使用 `86705c2834d81ea0d8bedec8c642262bf5c419ae`。从同一物理发布目录查询或恢复。

```bash
cd -P /home/yqwang/projects/QuadTally-CD/releases/86705c2834d8
bash train_scripts/v1_quadtally/Run3-C/queue.sh --status
tail -n 5 outputs/v1_quadtally/Run3-C_logs/Run3-C_A2_LEVIR_seed36_strict.log
```

- 输出根目录为 `/home/yqwang/outputs/QuadTally-CD/v1_quadtally/`。队列状态为 `Run3-C_queue_state.json`，日志目录为 `Run3-C_logs/`，最终配对报告为 `Run3-C_screen_report.json`。
- 权重目录为 `/share_datasets/yqwang/checkpoints/QuadTally-CD/v1_quadtally/Run3-C_A2_LEVIR_seed36_strict/LEVIR-CD-256/`。保留 `last.pth` 和首次验证后按全图 F1 更新的 `best.pth`。
- 启动命令为 `GPU=1 BACKGROUND=1 bash train_scripts/v1_quadtally/Run3-C/queue.sh`。按[启动说明](../../../train_scripts/v1_quadtally/Run3-C/README.md)从原发布目录恢复，后续记录提交不改变在跑的版本。

## 资源说明

训练进程启动后实测占用 14,962 MiB。队列配置中的 8,192 MiB 是最低启动检查值，低于本次训练实际占用。中断后再次启动应给训练预留约 16 GiB。评测允许共享，计时前后若发现其他计算进程，其速度数据单列，不能用于速度晋级。
