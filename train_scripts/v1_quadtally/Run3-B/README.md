# Run3-B · 四路冻结数量判决

[方案](../../../docs/experiments/v1_quadtally/Run3-B_实验方案.md) · [计划](../../../docs/experiments/v1_quadtally/Run3-B_plan.json) · [评测](../../../tools/screen_run3b.py)

从本轮发布目录执行。只用 RSML-3 物理卡 1，脚本按 UUID 绑定。检查历史权重时仅用 CPU。

```bash
script=train_scripts/v1_quadtally/Run3-B/screen.sh
DRY_RUN=1 bash "$script"
bash "$script" --check-reference
nvidia-smi -i 1
GPU=1 BACKGROUND=1 bash "$script"
bash "$script" --status
```

进程锁、日志和状态位于 `outputs/v1_quadtally/Run3-B_logs/` 与 `Run3-B_queue_state.json`。同一发布目录重新执行启动命令即可恢复，已锁定时直接验证，完整报告存在时跳过。最终报告为 `outputs/v1_quadtally/Run3-B_screen_report.json`。

头参数和 dev 选择保存在服务器检查点根下的 `v1_quadtally/Run3-B_A2_LEVIR_seed36_strict/LEVIR-CD-256/count_head.pth`。只读载入 Run3-A 的 A2-low 末步权重和历史参照权重。
