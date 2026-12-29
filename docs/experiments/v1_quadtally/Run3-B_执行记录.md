# Run3-B · 冻结 A2-low 数量决策执行记录

[方案](Run3-B_实验方案.md) · [计划](Run3-B_plan.json) · [启动与恢复](../../../train_scripts/v1_quadtally/Run3-B/README.md) · [完整复盘](Run3-B_结果复盘.md) · [配对报告](../../../outputs/v1_quadtally/Run3-B_screen_report.json)

**2026-12-29 13:51:37 至 13:53:00，RSML-3 物理 GPU 1 完成 Run3-B。** 用时 83 秒，环境 `quadtallycd`，RTX 5090，PyTorch 2.14.0+cu132。时间均为北京时间。物理卡按 UUID 绑定，后台进程 367683 已退出。

## 运行记录

| 时间 | 事件 |
| --- | --- |
| 13:51:26 | CPU 载入 A2-low、A2-off、A0、A1、A2-on、A5-on 六份第 49,500 步权重，版本和配置一致 |
| 13:51:36 | GPU 1 利用率 31%，已用 18,959 MiB，可用 13,153 MiB，已有五个计算进程 |
| 13:51:37 | 后台启动，冻结 A2-low 及全部历史对照 |
| 13:51:41 | 开始提取 44 对 fit 来源图特征并拟合 85 参数数量头 |
| 13:51:49 | 结束拟合，开始在 45 对 dev 来源图上比较六档规则 |
| 13:52:04 | dev 未出现分区同时达标的设置，持久化数量头和 B3 恒等规则，开始验证 |
| 13:52:38 | 完成九路验证和 13 项来源配对汇总，进入交错计时 |
| 13:53:00 | 写入报告，B3 判定 `revise_tradeoff`，后续建议 `evaluate_a2_mid` |

## 版本和目录

- 本轮发布版本为 `80983271686f2529d2422cf77456ddeb1f93d135`。原目录 `/home/yqwang/projects/QuadTally-CD/releases/80983271686f`，命令 `GPU=1 BACKGROUND=1 bash train_scripts/v1_quadtally/Run3-B/screen.sh`。
- 参照来自 Run2-A `ad330e3b2d79`、Run2-B `b9c30ed70ab7`、Run3-A `4398ce180da3`。原始十四路重评为 `024463f95894`。完整提交见[计划](Run3-B_plan.json)。
- 检查点根目录为 `/share_datasets/yqwang/checkpoints/QuadTally-CD/v1_quadtally/`。原权重 `Run3-A_A2_LEVIR_seed36_strict/LEVIR-CD-256/last.pth` 只读。新增数量头及选择记录为 `Run3-B_A2_LEVIR_seed36_strict/LEVIR-CD-256/count_head.pth`。
- 输出根目录为 `/home/yqwang/outputs/QuadTally-CD/v1_quadtally/`。评测结果为 `Run3-B_screen_report.json`，日志与状态分别为 `Run3-B_logs/screen.log`、`Run3-B_queue_state.json`。指标表新增四行 `frozen` 读出。

## 数据与结论

种子 36、单视图、batch 8，主网络零更新。fit 共 704 对切片，K 从 0 到 4 的格数为 11,004,228、18,741、35,383、16,845、459,139。dev 共 720 对切片。锁定后在 val 的 64 对来源图、1,024 对切片上评测四路数量决策和五条历史对照。六条历史路径与原报告的整体计数及逐来源计数均一致。

B1 提高混合格 F1，B2 减少纯背景 FP。B3 复现 B0，四路中没有满足全部条件的候选。测速前后 GPU 1 仍有其他计算任务，延迟仅作共享环境记录。未启动额外训练或调用测试集。
