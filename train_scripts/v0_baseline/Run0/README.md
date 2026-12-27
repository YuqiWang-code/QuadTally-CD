# Run0 · SChanger-small

[实验计划](../../../docs/experiments/Run0_baseline.md)

```bash
DRY_RUN=1 bash train_scripts/v0_baseline/Run0/train_all.sh
GPU=0 bash train_scripts/v0_baseline/Run0/train_levir.sh
```

全套串行训练使用 `train_all.sh`，单数据集入口为 `train_levir.sh`、`train_sysu.sh`、`train_whu.sh` 和 `train_cdd.sh`。已训练的组保留原目录。四组完成后可用 `test_all.sh val` 评估各自最佳检查点。
