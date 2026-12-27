# 研究归档

[项目初始化记录](项目初始化记录.md) · [原始调研](../调研/README.md) · [正式实验](../experiments/README.md)

历史基线存入 `v0_baseline/`，联合解码实验存入 `v1_quadtally/`。快照从训练提交提取模型、脚本、工具和计划，附上当前已提交的同轮完整组摘要，并分别标明代码与记录的版本。

[Run1 四组完整快照](v1_quadtally/v1.0-Run1_models_metrics_snapshot_20261227.txt)采用训练提交 `f3233ea`，归档 `8fe829c` 中的 A0、A1、A2、A5 验证结果。[前三个对照组快照](v1_quadtally/v1.0-Run1-controls_models_metrics_snapshot_20261227.txt)保留 `fe82191` 的阶段记录。

```bash
python tools/build_snapshot.py --version v1.0-Run1-controls --run Run1 --revision f3233ea
```
