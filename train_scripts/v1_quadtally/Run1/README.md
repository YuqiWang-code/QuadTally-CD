# Run1 · LEVIR 四组比较

[实验记录](../../../docs/experiments/v1_quadtally/Run1_设计与执行记录.md) · [训练配置](../../../docs/experiments/v1_quadtally/Run1_plan.json)

在 RSML-3 的项目根目录执行。先确认共享卡空闲情况。下例用物理卡 0。

```bash
cd /home/yqwang/projects/QuadTally-CD
run=train_scripts/v1_quadtally/Run1
nvidia-smi
bash "$run/prepare_assets.sh"
DRY_RUN=1 bash "$run/train_screen.sh"
```

`GPU=0 bash "$run/train_screen.sh"` 在前台依次训练 A0、A1、A2、A5。单独一组可运行 `GPU=0 bash "$run/train_one.sh" a5`。同一个输出目录已有训练记录时入口会停止，避免覆盖。

串行队列在四组完成后自动汇总末步及 best。各组单独训练时可用 `bash "$run/summarize.sh"` 汇总。A5 校准从最佳检查点出发，使用两个独立的训练留出子集。评估默认选择 val，双视图诊断同时计算极差平方对照。

```bash
GPU=0 bash "$run/calibrate.sh"
GPU=0 bash "$run/test_one.sh" a5_17 val single
GPU=0 bash "$run/test_one.sh" a5_17 val dual
for arm in a2 a5 a5_17; do
    GPU=0 bash "$run/diagnose_one.sh" "$arm"
done
```

诊断阈值由 val 标签计算，仅作误差分析。部署阈值应在开发集上确定。
