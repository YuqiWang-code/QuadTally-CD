# 轻量骨干网络

[文献索引](../文献索引.md) · [轻量化路线调研](../../调研/全监督RGB遥感二值变化检测进展与轻量化研究路线.md) · [复杂度统计](../../../models/complexity.py) · [延迟测量](../../../tools/benchmark.py)

统一按一对 RGB 影像核算。共享编码器的参数只计一份，两次前向都要计入计算量。双视图结果需单列两次推理和聚合的成本。

| 原始资料 | 比较重点 |
|---|---|
| [SChanger 的 LFTM](https://github.com/zhouziyu-cn/SChanger/blob/main/cd/SChanger.py#L11-L73) · [SCAM](https://github.com/zhouziyu-cn/SChanger/blob/main/cd/SChanger.py#L173-L325) | 沿共享编码与跨时相交互追踪特征尺寸，区分骨干开销和全分辨率解码开销。 |
| [TinyCD，表 6](https://arxiv.org/pdf/2207.13159) · [模型代码](https://github.com/AndreaCodegoni/Tiny_model_4_CD/blob/main/models/change_classifier.py) | 对照截断 EfficientNet-B4 与 A1 删除解码末级，比较两种删减对参数量和计算量的影响。 |
| [DCAFNet，§4](https://www.mdpi.com/2072-4292/18/16/2763) | 查看 MobileNetV2 的预训练来源、数据划分及六项指标。WHU 使用的切片划分会影响横向比较。 |
| [PeftCD 训练仓库](https://github.com/dyzy41/PeftCD) | 分开记录微调参数和部署所需的完整模型参数，注明每套数据所用的骨干与适配模块。 |

本项目用 A1 衡量直接删级的收益。比较 A2、A5 时在同卡、同输入、同批量下报告延迟中位数，结合参数量和 F1 决定是否保留轻头。
