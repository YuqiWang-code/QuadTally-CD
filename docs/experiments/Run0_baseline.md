# Run0 · 全训练集基线

[计划](Run0_plan.json) · [启动说明](../../train_scripts/v0_baseline/Run0/README.md)

A0 使用完整 SChanger-small、IAILD 初始化、五张辅助图和融合图的 BCE + Dice。四套 256² 数据集分别训练，各用 49,500 次更新，种子 36，batch 8，AdamW 峰值学习率 0.0005，权重衰减 0.0002，预热 2,475 步后余弦衰减。每 2,750 步验证一次，固定阈值 0.5。

本轮用于建立各数据集完整训练集参照。Run1 的 A0 在相同的 LEVIR 来源留出协议下独立重训，作为 A1、A2、A5 的直接对照。

状态为待训练。
