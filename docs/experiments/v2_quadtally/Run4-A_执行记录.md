# Run4-A · LEVIR-CD 七组端到端训练执行记录

[实验方案](Run4-A_实验建议.md) · [训练计划](Run4-A_plan.json) · [启动与恢复](../../../train_scripts/v2_quadtally/Run4-A/README.md) · [A0 配置](../../../outputs/v2_quadtally/Run4-A_A0_LEVIR_seed36_strict/LEVIR-CD-256/config.json) · [A0 规模](../../../outputs/v2_quadtally/Run4-A_A0_LEVIR_seed36_strict/LEVIR-CD-256/complexity.json)

**2026-12-29 20:57:53，RSML-3 物理 GPU 0 开始后台串行训练。** 时间均为北京时间。训练版本为 [f4d82636ff17](https://github.com/YuqiWang-code/QuadTally-CD/commit/f4d82636ff172f1695ce5ffc9b69dc29d295d5e7)。种子 36，batch 8，FP32，7,120 对训练切片、1,024 对验证切片，固定阈值 0.5。

## 启动记录

| 时间 | 实测 |
| --- | --- |
| 20:57:51 | 物理卡 0 为 RTX 5090，总显存 32,607 MiB，已用 23,924 MiB，可用 8,179 MiB，利用率 100%，已有三个计算进程 |
| 20:57:53 | 队列 PID 401946 在可用显存 8,179 MiB 时派发 A0，训练 PID 402139，按物理卡 0 的 UUID 绑定 |
| 20:58:01 | A0 完成第 1 步，loss 13.307629，学习率 2.020202 × 10⁻⁷ |
| 20:58:05 | A0 的进程显存为 6,608 MiB，卡上另有三个计算进程 |
| 20:59:02 | A0 完成第 100 步，loss 13.024023，学习率 2.020202 × 10⁻⁵ |
| 21:00:01 | A0 完成第 200 步，loss 11.387907，学习率 4.040404 × 10⁻⁵ |
| 21:00:59 | A0 完成第 300 步，loss 8.685341，学习率 6.060606 × 10⁻⁵ |
| 21:01:55 | A0 完成第 400 步，loss 6.948956，学习率 8.080808 × 10⁻⁵ |
| 21:02:53 | A0 完成第 500 步，loss 6.047322，学习率 1.010101 × 10⁻⁴ |

首个定期断点 `last.pth` 已在服务器读取核实。步数和该轮已消费批次数均为 500，保存了 425 组 AdamW 参数状态及 CUDA 随机状态。种子 36、物理卡 0、batch 8 和训练提交与实际配置一致。首步到第 500 步平均约 1.71 步/秒，尚未包含验证耗时。

A0 共 607,305 个参数，单对 256² RGB 输入的卷积计算量为 5.3584 GMAC。创建 AdamW 前载入 IAILD 的 598 个状态条目、580,849 个参数。其中编码器 226 个条目、225,018 个参数。保留四级解码的 P 系列按同种子复制公共层，独立训练。

## 队列与自动交接

| 次序 | 组别 | 训练预算 | 结构及选择规则 |
| ---: | --- | ---: | --- |
| 1 | A0 | 49,500 | 完整 SChanger-small 预训练基线 |
| 2 | P | 49,500 | A2-low 配方，四位置 B0 直出 |
| 3 | C1 | 49,500 | 双时相语义相加 |
| 4 | C2 | 49,500 | 同容量语义调制 |
| 5 | C3 | 49,500 | 加入 E3 的多尺度语义调制 |
| 6 | D | 49,500 | 双时相空间差异引导的跨格传播 |
| 7 | C+D | 49,500 | 前六组全部完成后锁定 C，按同一预训练初值重新训练 |

总计 346,500 步。每 500 步及每次验证保存断点。每 2,750 步验证一次，每组共 18 次。只用 C1、C2、C3 末步全局 TP、FP、FN 计算精确 F1，完全同分按 C1、C2、C3 顺序取第一组。第七组不继承单支末步权重。组合和选择计数写入 `Run4-A_selection.json`。

七组完成后，自动执行七个独立模型及十二路冻结对照的末步重放、十九路交错测速和十二项跨阶段来源配对。每条测速路径独立输入一对 256×256 RGB 图像，单视图、FP32、batch 1，预热 50 次、测量 300 次。记录 P50、P95、吞吐量及显存。共享卡延迟只作参考。自动报告为 `Run4-A_screen_report.json`，验证集 best 和末步分列。

## 显存与恢复

全部七组在编码器前两级和保留的高分辨率解码及双时相交互模块采用激活重计算。相同输入和种子下，A0 与 C3+D 的 CPU 对照逐值核对损失、梯度、更新后参数、BatchNorm 统计及随机状态。真实训练切片的 C3+D 第四步内存恢复通过。重计算不改变每步样本量、更新次数和推理结构。

共享卡训练按 6,656 MiB 可用显存派发，评测按 4,096 MiB 派发。每 15 秒复查，不要求卡空闲。显存不足时保留断点排队，连续显存不足时提高余量。运行中始终使用下列训练版本。项目 `current` 可指向后续记录版本。

| 用途 | 路径 |
| --- | --- |
| 训练与续训 | `/home/yqwang/projects/QuadTally-CD/releases/f4d82636ff17/` |
| 配置、指标、队列状态 | `/home/yqwang/outputs/QuadTally-CD/v2_quadtally/` |
| 原始日志 | `/home/yqwang/outputs/QuadTally-CD/v2_quadtally/Run4-A_logs/` |
| 模型与优化器断点 | `/share_datasets/yqwang/checkpoints/QuadTally-CD/v2_quadtally/` |

```bash
cd -P /home/yqwang/projects/QuadTally-CD/releases/f4d82636ff17
GPU=0 bash train_scripts/v2_quadtally/Run4-A/queue.sh --status
tail -n 5 outputs/v2_quadtally/Run4-A_logs/Run4-A_A0_LEVIR_seed36_strict.log
```
