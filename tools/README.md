# 工具入口

在仓库根目录执行。服务器 Python 与本机同步配置见[环境说明](../docs/QuadTally-CD_服务器环境与数据说明.md)。

| 命令 | 用途 |
|---|---|
| `python tools/server_sync.py check` | 查看 RSML-3 主机、项目路径和输出链接 |
| `python tools/server_sync.py upload` | 上传项目代码、脚本、测试与文档 |
| `python tools/server_sync.py download` | 拉取 outputs 日志和指标 |
| `python -m tools.dataset_stats --datasets LEVIR --splits train val` | 配对完整性与标签占比 |
| `python -m tools.smoke_check` | 用真实训练切片检查四组模型的初始化与梯度更新 |
| `python -m tools.calibrate --checkpoint … --output …` | 用 A5 的训练留出图拟合 A5-17 |
| `python -m tools.diagnose_v1 --checkpoint … --output …` | 验证集三档同召回诊断 |
| `python -m tools.summarize_v1_val` | 汇总四组完整 Run1 结果 |
| `python tools/collect_metrics.py --dry-run` | 预览正式记录，去掉 `--dry-run` 更新指标表 |
| `python tools/build_snapshot.py --version v1.0` | 将模型源码、计划和当前指标写入归档区 |
