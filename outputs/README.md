# 实验输出

`v0_baseline/` 和 `v1_quadtally/` 分别存放全训练集参照与配对实验。每组在 `<版本>/<轮次_组别_数据集_种子_协议>/<数据集>/` 下保存 `config.json`、`complexity.json`、`train_log.csv`、`summary.json`。固定检查点评测与诊断另存 JSON。模型权重位于独立的服务器检查点目录。

Run2-A 的队列状态、日志与实验报告分别位于版本目录下的 `Run2-A_queue_state.json`、`Run2-A_logs/` 与 `Run2-A_screen_report.json`。中断期间的 summary 对应最近验证，续训步数以独立权重目录的 last 为准。机器环境日志、实时进程状态与调度日志保存在本地和服务器，公开实验记录单列提交与启动信息。
