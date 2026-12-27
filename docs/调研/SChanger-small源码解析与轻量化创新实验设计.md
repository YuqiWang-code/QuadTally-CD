# SChanger-small 源码解析与轻量化创新实验设计

2026 年 12 月 26 日 · 双时相 RGB · 全监督二值变化检测 · 下游训练前加载 Inria 单时相预训练权重

**先判断最后一次解码能否省掉。** 在 [SChanger-small][paper] 里，处理 256×256 特征的 `Bi5 + decoder5 + head5` 只有 15,337 个参数，却占一对图像卷积乘加量的 **27.68%**。论文表 XI 中 small 只有 0.607 M 参数，吞吐仍低于参数更多的 SGSLN/512。要验证的是能否保留前四级的语义判断，用一次低分辨率预测恢复最后一级的像素位置。

**最关键的实测来自 LEVIR-CD 验证集。** 冻结原版 small，直接把第五张预测图的贡献置零，整体 F1 从 92.388 变为 92.332。只有 0.651% 的 2×2 格同时包含两种标签，却集中了 70.8% 的净增误报。最值得研究的是在省掉末级计算后，如何用很小的额外代价恢复这些位置。

| 优先顺序 | 研究问题 | 改动位置 | 最能决定去留的对照 |
|---|---|---|---|
| A，主结构 | 低成本解码时，能否同时判断一个 2×2 格内变了几个像素、具体是哪几个？ | 替换末级双流，用四个位置分数和三个数量偏置计算联合分布 | 直接去掉末级、每格只学一个阈值、自由预测 16 类掩膜 |
| B，训练方法 | 双流末级在哪些位置确实帮了忙？能否分别转移数量与位置判断？ | 冻结原版 small，干预教师的第五张图，做条件蒸馏 | 同一批位置只加强真值监督、普通边界蒸馏 |
| C，鲁棒性方向 | 轻量头依赖浅层纹理时，如何压低错位引起的新误报并保住细小变化？ | 对真实图像对做单侧扰动，约束纯背景格内出现变化的概率增量 | 等预算扰动增强、全零负样本、对称一致性、同召回率比较 |

建议先跑 **原版 → 直接删末级 → 普通四位置轻量头 → A**。若删掉末级后主要损失在边界位置，且训练集确实有足够多被原末级纠正的格子，接 B。若主要损失在未变化的屋顶、路沿和阴影，接 C。两类错误分开归因。建议只把产生稳定收益的改动合入同一篇工作。

数据集、外部轻量模型和不同 WHU 划分见[全监督 RGB 遥感二值变化检测进展与轻量化研究路线](./全监督RGB遥感二值变化检测进展与轻量化研究路线.md)。本篇只讨论 [SChanger 论文][paper]及[作者实现][repo]能够支持的具体改动。

## 1. 论文里哪些结论适用于 small

[论文正文][paper]的图 4–6 区分了两个阶段。先用 Inria Aerial Image Labeling Dataset（IAILD）的单张 RGB 图像与建筑掩膜训练 SPNet，再把同一组参数用于两期图像，在注意力和各级预测头中加入时相融合模块（TFM），最后用目标数据集全部训练掩膜微调全网。论文称这一适配过程为 SCN。新增 TFM 随机初始化，编码器、解码器等沿用预训练权重。

| 论文证据 | 结果 | 对选题的约束 |
|---|---|---|
| 表 I、XI，small | 0.607 M 参数，6.242 G FLOPs，85.91 样本/秒。SGSLN/512 为 6.036 M、96.23 样本/秒 | 论文采用 RTX 4090 与 TorchInductor。部署实验要实测每对图的延迟 |
| 表 III–VIII，small | 变化类 F1，LEVIR 92.45、SYSU 84.58、WHU 93.15、CDD 95.75、LEVIR+ 86.20、S2Looking 68.20 | [作者权重复测][evalread]对应 92.4391、84.5759、93.5141、95.7662、86.1960、68.1994。重训结果另列 |
| 表 X，LEVIR 训练后直接测 WHU | small 的 P/R/F1 为 88.42/52.01/65.49，base 为 87.59/64.87/74.54 | small 跨域时的突出差距在召回。抑制误报的方案要同时观察漏检 |
| 表 XII，base | ID 1→2 加多尺度头，91.97→92.35。ID 2→4 加 SCAM，92.35→92.54。ID 4→5 加预训练适配，92.54→92.87 | 保留前四个头和深监督。表中 0.57 是 ID 4 相对 ID 1 的累计提升，SCAM 相对 ID 2 为 0.19 个百分点 |
| 表 XIV，base | 相加 92.57、绝对差 92.73、TFM-BN 92.40、TFM-LN 92.87 | 绝对差应进入低成本对照。表 XIV 没有测试只删除 small 的最后一级 |
| 表 XV，base | LEVIR 上 IAILD 初始化 92.87，WHU-Mix 初始化 92.56。WHU 上分别为 93.20、92.26 | 更换预训练数据会改变结论，主实验固定 IAILD |

论文刊载于 [IEEE JSTARS 2025](https://doi.org/10.1109/JSTARS.2025.3555849)，代码行号对应作者仓库当前 `main`，后续版本以类名和函数名定位。

### 1.1 一对 256×256 图像在代码里怎样流动

[模型构造][build]中的 `c_list` 取 `[8,16,32,40,48,48]`。下表按[双流 forward][forward]的执行顺序列出每一期的特征。空间尺寸表示边长，通道数为单支数值。D1 在最深层，D5 回到原图尺寸。

| 预测级 | 本级读取的编码特征 | 经过何种交互 | 进入解码器 | 解码输出 | 预测图 |
|---|---|---|---|---|---|
| 1 | E5，16²×48 | Bi1 | 直接输入 | D1，16²×48 | m1 |
| 2 | E4，32²×48 | Bi2 | 上采样 D1 加跳接 | D2，32²×40 | m2 |
| 3 | E3，64²×40 | Bi3 | 上采样 D2 加跳接 | D3，64²×32 | m3 |
| 4 | E2，128²×32 | Bi4 | 上采样 D3 加跳接 | D4，128²×16 | m4 |
| 5 | E1，256²×16 | Bi5 | 上采样 D4 加跳接 | D5，256²×8 | m5 |

- **编码与解码。** `conv_1` 先将 RGB 转为 8 通道。每一级有两个[源码称作 LFTM 的块][lftm]，对应论文 LFEM。先用 1×1 卷积扩展 6 倍，再做 3×3 深度卷积、SE、1×1 投影，输入输出同宽时才加残差和 DropPath。双时相共享权重，各做一次运算。解码端双线性插值使用 `align_corners=True`。
- **两期交互。** [SCAM][scam]在跳接或瓶颈上工作。SCLKA 先用 TFM 融合两期，再经 5×5 深度卷积、膨胀率 3 的 7×7 深度卷积和 1×1 卷积生成一张共享的多通道权重图，分别乘回两支。这里没有 sigmoid。两支随后各自经过投影、残差和 MLP。
- **预测。** [TFM][tfm]默认按通道有序拼接两期，做 1×1 卷积、按通道 LayerNorm、GELU。各级再用 3×3 卷积得到一张 logit 图。五张图上采样到原尺寸后，`head6[0].conv` 用 1×1 卷积线性融合。因 TFM 有序，局部使用绝对差也不能推出整网具有时相交换不变性。
- **监督。** 训练返回 `[z,m1,m2,m3,m4,m5]` 六通道原始 logits，推理返回单通道 `sigmoid(z)`。[DiceBCELoss][loss]将六路 BCE 与 Dice 等权求和，Dice 对批次和空间一起求和。这里的六路监督与评测的六个指标是两件事。

```mermaid
flowchart LR
    I["两期 RGB"] --> E["共享编码 E1–E5"]
    E --> D["Bi1–4 与 D1–4"]
    D --> H["m1–m4"]
    E --> S["E1 两期跳接"]
    D --> T["原版 Bi5 与双路 D5"]
    S --> T
    T --> M["原版 m5"]
    D --> R["方案 A 在 128² 融合"]
    S --> R
    R --> J["新 m5 与数量偏置"]
    H --> F["head6"]
    M -.原版.-> F
    J -.新 m5.-> F
    F --> O["原版直接输出或 A 的联合推断"]
    J -.数量偏置.-> O
```

### 1.2 预训练究竟加载了多少

[pretrain.py][prepy]用 `single_stream=True` 训练单时相模型。[train.py][load]用双时相模型加载 [small 预训练文件][pre]，随后才创建 AdamW。另一个入口 [`schanger_small(dataset_name, pretrained=True)`][factory] 加载对应目标数据集的检测成品，适合评测或教师诊断。正式训练学生从 `schanger_small_pretrain.pth` 起步。

在作者实现上实际读取预训练文件，按同名同形状参数统计。状态项还包含 BN 的均值、方差和计数器，参数个数只计可训练张量的元素。

| 结构 | 匹配的预训练状态项 | 从预训练继承的参数 | 全部参数 | 未加载部分 |
|---|---:|---:|---:|---|
| 原版 small | 598 / 598 | 580,849 | 607,305 | 40 个新键属于 10 个 TFM，共 26,456 个参数 |
| A 原型 | 524 / 598 | 566,224 | 593,127 | 74 个源键属于删去的 Bi5、decoder5、head5。新模型 47 个缺失键来自剩下的 8 个 TFM 和新头 |

A 仍继承自身 **95.46%** 的参数。建议先构造原版、载入 IAILD，再替换末级并创建优化器和 EMA。若直接构造新结构后按同名键加载，预期就是表中第二行。新增模块须放在原有全网 `self.apply(self._init_weights)` 之后初始化，以保留数量偏置的零初值。不要全局设置 `single_stream=True`，那会同时切掉其余时相融合路径。

## 2. 先量化最后一级值不值得保留

### 2.1 运算花在哪里

在作者的 small 上为每个 `nn.Conv2d` 挂前向钩子，对一对 RGB 256×256 图像累计 `output.numel() × weight[0].numel()`。分组卷积按每个输出通道实际使用的权重计。共享层调用两次就计两次，参数只计一次。下表以十亿次乘加（GMAC）为单位。

| 模块 | 参数量 | 卷积 GMAC / 对 | 判断 |
|---|---:|---:|---|
| E5 | 77,400 | 0.0310 | 参数多，空间小 |
| D4 | 33,136 | 0.8179 | 已输出 128²×16 的两期特征，适合作为分界点 |
| Bi5 | 5,456 | 0.5390 | 共享注意力后仍有两支投影及 MLP |
| D5 | 9,656 | 0.9311 | 全分辨率下两支各做两次扩展块 |
| head5 | 225 | 0.0131 | 单独精简预测卷积收益有限 |
| **末级三项合计** | **15,337** | **1.4832** | 占参数 2.53%，占卷积乘加 27.68% |
| 原版整网 | 607,305 | 5.3584 | 与论文采用的 FLOPs 统计范围分列 |
| 去掉末级三项，保留 head6，第五张图补零 | 591,968 | 3.8752 | 不需新特征提取的直接参照 |
| A 的新增头 | 1,159 | 0.0210 | 1×1 投影、深度卷积和两个输出分支 |
| **A 整网原型** | **593,127** | **3.8962** | 参数下降 2.33%，卷积乘加下降 27.29% |

A 的联合概率计算还需每对约 **0.00524 GMAC** 的稠密矩阵乘法，按附录完整计算数量分布的写法计。重排、归一化、softmax、对数、插值及内存读写另计。该表衡量运算量，实际延迟由同机计时决定。

**本机 CPU 初测。** Intel Core i7-9750H，PyTorch 2.9.0+cpu，FP32、channels_last、4 个算子内线程和 1 个算子间线程，eager、`inference_mode()`、batch 1。四个模型均加载相同的 IAILD 预训练文件，使用同一对固定的 256² 标准正态 RGB 张量。每个模型预热 4 次，再随机交错各测 16 次，种子 36，计整网前向，不含磁盘读取。A0 和 A5 的计时实现与各自独立 forward 在该输入上的最大输出偏差均为 0。

| 路径 | P25 / P50 / P75，毫秒每对 | P50 较 A0 降低 |
|---|---:|---:|
| A0，原版双流 | 925.7 / 990.5 / 1,046.1 | — |
| A1，跳过末级，补零 | 536.2 / 569.1 / 606.0 | 42.5% |
| A2，普通四位置轻量头 | 546.5 / 564.7 / 651.7 | 43.0% |
| A5，含 16 种掩膜的联合计算 | 553.2 / 568.0 / 597.4 | 42.6% |

**三种精简路径都值得进入精度比较。** 它们之间的中位延迟相差不足 5 ms，远小于各自的四分位距。这里能分辨的是省去末级双流对本机延迟的影响，三者之间的速度名次没有足够证据。下面验证集上的 F1 来自另一个已完成下游训练的检测权重。

### 2.2 用真实验证集分离第五头的两种作用

固定[作者发布的 LEVIR-CD small 检测权重][det]，使用 [LEVIR-CD 验证集镜像][valset]中 64 对 1024² 图像，共 1,024 对 256² 非重叠切片。两期按[作者的 A、B 训练集统计量][norm]分别归一化，CPU FP32、`eval()`、batch 2、无 TTA。只跑一次网络，从 `head6` 的输入和输出构造四个读数，全部固定 logit 大于 0 判为变化。

令 `z = b + Σ wᵢmᵢ`，第五张图的贡献为 `v = w₅m₅`。该权重文件的五个融合系数约为 `[0.0105, 0.0135, 0.0552, 0.2284, 0.6941]`。不同头的数值尺度不一定相同。用实际输出干预衡量贡献比比较系数更直接。

| 读数 | 运算 | 具体问题 |
|---|---|---|
| 原版 | `z` | 完整预测效果 |
| 第五头格内平均 | `z − v + P(v)` | 保留第五头每格的平均 logit，移除格内位置差别 |
| 第五头置零 | `z − v` | 保留原偏置，直接取消整项贡献，不重训 |
| 所有头格内平均 | `P(z)` | 仅保留 2×2 粗格信息的代价 |

`P` 用不重叠 2×2 平均池化，再把每个均值复制到四个位置。选择 2×2 是因为 D4 到 D5 恰好放大两倍。对齐方式固定在切片左上角。

一共 16,777,216 个格子。K 代表每格的变化像素数，混合格里两种标签都有。其中 K=1、2、3 的格子分别有 32,051、47,281、29,869 个，混合格合计 **109,201 个，占 0.651%**。除数量误差外，表中单位均为 %。

| 冻结权重的读数 | 全图 P | 全图 R | 全图 F1 | 全图 IoU | 混合格 F1 | 数量 MAE ↓ | 给定 K 定位正确率 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 原版 | 92.078 | 92.700 | 92.388 | 85.853 | 66.625 | 1.3072 | 91.174 |
| 第五头格内平均 | 91.779 | 92.388 | 92.083 | 85.327 | 57.788 | 1.6696 | 90.675 |
| 第五头置零 | 91.894 | 92.775 | 92.332 | 85.756 | 65.870 | 1.3491 | 90.675 |
| 所有头格内平均 | 91.540 | 92.143 | 91.841 | 84.912 | 54.254 | 1.8131 | 0.000 |

**直接取消第五头的影响比保留均值更小。** 置零后全图 F1 下降 0.056 个百分点，混合格 F1 下降 0.755 个百分点。相对原版，全图误报增加 5,881 像素，漏检减少 2,089 像素。第五头格内平均却使混合格 F1 下降 8.837 个百分点。格内常数会同时改变四个像素过阈值的机会，均值与细节共同影响最终判断。不能从平均干预的降幅推断整级删除的代价。

**第五头同时纠正和引入定位错误。** 从置零改回原版，2,196 个混合格的正负位置从分不开变为完全分开，另有 1,651 个反向变化。净增 545 格，定位正确率提高 0.499 个百分点。按 B 的位置筛选规则，验证集只有 2.011% 的混合格符合条件。训练集的入选率需单独测量。

**为什么优先试 A。** 置零后的混合格误报从 71,597 增至 75,758，净增 4,161，占全部净增误报的 70.8%。混合格漏检也增加 385，尽管全图漏检在减少。C 有意避开真变化邻域，无法直接监督这些混合格。只有观察到远离真变化的地物边缘也有大量新增误报，才优先投入 C。

### 2.3 这些指标分别回答什么

将 2×2 真值中的变化像素个数记作 K。K 为 1、2、3 的格子称为**混合格**，通常位于边界和细结构上。全部 4 个像素都计入混合格 F1，按这一子集汇总 TP、FP、FN。数量误差为混合格内 `mean(abs(预测正像素数 − K))`，单位为像素/格。

**给定真值 K 的定位正确率**只用于诊断。在混合格内，若最小的正类 logit 严格大于最大的负类 logit，则取分数最高的 K 个位置恰好恢复真值。并列按未能分开处理。例子如下。

| 真值，按左上、右上、左下、右下排列 | 四个 logit | 0 阈值预测 | 数量误差 | 给定 K 的定位 |
|---|---|---|---:|---|
| 1，0，1，0 | 1.7，−1.2，−0.1，−1.5 | 1，0，0，0 | 1 | 正确 |
| 1，0，1，0 | 1.7，0.3，−0.1，−1.5 | 1，1，0，0 | 0 | 错误 |

在同一格里加常数不会改变排序，所以第五头格内平均与置零的定位正确率应相同。两者的 F1 可以不同。平均 logit 不保留预测的变化面积。所有正式推理只看输入图像。

## 3. 方案 A　用局部变化像素数约束轻量解码

**假设。** D4 和浅层跳接足以给出大部分格内位置顺序。最容易失去的信息可能是应该有几个位置越过决策阈值。用一个小头同时建模这两件事，就有机会省去完整的双流 D5。主张能否成立，取决于它能否超过直接删头和普通四位置预测。

### 3.1 最近的已有工作

| 先例 | 已覆盖的做法 | 本方案需验证的差异 |
|---|---|---|
| [FC-Siam-diff，图 1(c)](https://arxiv.org/pdf/1810.08462) 与 [EoCD](https://arxiv.org/abs/2602.05882) | 跳接取绝对差、单解码以及去掉复杂解码器都有先例 | 固定 SChanger 前四级，验证末级到底需要多少局部结构 |
| [FSD-Net §3.4.2](https://www.mdpi.com/2076-3417/16/9/4240) | 用子像素卷积、周期重排和浅层特征恢复细节 | 普通 PixelShuffle 必须作为直接对照 |
| [Shen 等，CVPR 2017 §3.2](https://openaccess.thecvf.com/content_cvpr_2017/papers/Shen_Semantic_Segmentation_via_CVPR_2017_paper.pdf#page=4) 与[亚像元变化制图，图 1](https://www.mdpi.com/2072-4292/8/8/642) | 已有按位置输出标签块、从覆盖比例分配细尺度位置的做法 | 此处以原始分辨率二值标签定义四个位置，推理时不提供真实覆盖比例 |
| [Tarlow 等，Fast Exact Inference for Recursive Cardinality Models](https://arxiv.org/abs/1210.4899) | 用激活变量个数改变联合概率是已有的基数势模型 | 研究贡献是把它用于压缩预训练 BCD 的末级，并验证数量错误和位置错误能否分别改善 |
| [PatchRefineNet，WACV 2024](https://openaccess.thecvf.com/content/WACV2024/papers/Nagendra_PatchRefineNet_Improving_Binary_Segmentation_by_Incorporating_Signals_From_Optimal_Patch-Wise_WACV_2024_paper.pdf#page=2) | 用分块最优二值化产生训练信号，对逐像素 logit 做偏差修正 | 必须与每格只学一个阈值偏移的极简解法比较 |
| [POCA-Lite](https://www.mdpi.com/2072-4292/18/10/1673) | 距离、边界与中心监督，并将几何预测反馈给解码器 | 单独训练辅助数量分类器，判断联合推断是否比多一个监督信号更有效 |

**查重判断。** 检索到的近邻分别覆盖轻解码、块预测、像素重排和基数势。尚未在这些 RGB 二值变化检测工作中看到把 2×2 的精确基数势用于替换预训练末级，并以逐格数量、位置两种误差验证的同一设计。更有说服力的贡献是找出满足速度预算的最小解码形式，给出跨数据集的机制证据。

**与差分抵消思路的关系。** [FACDNet §2.5](https://www.mdpi.com/2079-9292/15/11/2416)已分开正负差分。[一份公开投稿摘要](https://acceptodds.com/papers/iclr2027-30087)描述了插值前后取绝对值产生的差值，见 [OpenReview 条目](https://openreview.net/forum?id=GAGSzm1tlF)。深浅两路相加时测量抵消与此接近。可留作低成本对照，优先级低于直接移除高分辨率计算。原版 D5 先分别对两期执行非线性变换，随后有序拼接，原版输出不等于这两种绝对差公式。

### 3.2 如何替换最后一级

沿用 `cd/SChanger.py` 到 `mask4` 上采样完成的位置，此时 `x1,x2` 是 D4 特征，两个编码缓存各剩 E1。删除 Bi5、decoder5 和 head5，保留 head6。附录 A 给出可接入原类的核心实现。

1. 将 E1 两期特征取绝对差，1×1 投影从 16 通道压到 4 通道。用 `pixel_unshuffle(...,2)` 把 256²×4 重排为 128²×16，保留四个位置的对应关系。
2. 取 D4 的绝对差与均值，各 16 通道，与上一步拼成 48 通道。在 128² 仅做 48→16 的 1×1 卷积和一次 3×3 深度卷积，两层各跟 BN 和 SiLU。
3. 第一个输出分支预测四个分数，经 `pixel_shuffle` 得到 m5。沿用 head6 融合 m1 至 m5，得到每个像素的基础分数 u。第二个分支预测三个偏置 β₁、β₂、β₃，处理每格变 1、2、3 个像素的情况。β₀ 和 β₄ 固定为 0。数量分支的权重和偏置初始全为 0。
4. 每个 2×2 格只有 16 种二值掩膜。按左上、右上、左下、右下排列，对每个候选掩膜 s 同时计算分数。对 16 项做一次 softmax，求各位置变化的边缘概率和 K 的概率。

```text
k(s)  = s₁ + s₂ + s₃ + s₄
E(s)  = Σᵢ sᵢ uᵢ + β[k(s)]
P(s)  = exp(E(s)) / Σᵣ exp(E(r))
pᵢ    = Σₛ P(s) sᵢ
qₖ    = Σ_{s 满足 k(s)=k} P(s)
```

**这个设计能改什么？** 当 β 全零时，16 项分布正好分解成四个独立的 Bernoulli 分布，`pᵢ = sigmoid(uᵢ)`。数量偏置仅在不同 K 之间重新分配概率，给定 K 的位置排序由 u 决定。固定 u 时，对任意两个位置互换 0 和 1，候选分数之差始终是两位置的 u 之差。因此 β 本身不能把排错的两个位置翻过来。若训练后位置排序改善，作用来自共享特征或位置分支的学习。

`Σᵢ pᵢ = Σₖ k qₖ` 对每格成立。这是概率期望一致，硬阈值后的像素数未必等于最可能的 K。正式预测仍用 `pᵢ > 0.5`，避免通过真值 K 或测试集后处理制造提升。

**损失。** 用 `log(pᵢ) − log(1−pᵢ)` 作为最终 z，m1 至 m5 保留原监督。以原六路损失为基础，增加 `0.2 × mean(−log q[K真值])`。0.2 为第一轮建议值。K 直接由二值掩膜求和得到。所有格参与数量监督，分开统计纯背景、纯变化与混合格，另测只按 K 分组均衡求平均的对照。

### 3.3 如何确定贡献来自哪里

| 编号 | 实验 | 要排除的解释 |
|---|---|---|
| A0 | 原版 small，全量微调 | 整体精度与延迟参照 |
| A1 | 直接删末级，给第五张图补零，去掉第五头监督。另测把 m4 复用为 m5 | 若重训后已达目标，多做精细解码可能没有价值。复用版同时控制监督路数 |
| A2 | 轻量四位置头，直接使用 u，无 β、无数量损失 | 普通低分辨率卷积和 PixelShuffle 是否已足够 |
| A3 | A2 加训练期独立五类 K 分类，推理丢弃分类头 | 数量辅助监督的收益 |
| A4 | 完整联合分布，只用原六路损失 | 评价推断形式自身的作用 |
| A5 | 完整联合分布和数量损失 | 与 A2、A3、A4 比较，分离结构和训练信号 |
| A6 | 同样 16 通道特征直接预测 16 类掩膜，用相同像素损失与数量损失 | 更自由的联合模型能否用相近代价达到同等效果 |
| A7 | 从相同特征预测每格一个偏移 c，四个位置都用 uᵢ+c，另加同样的 K 损失 | 在硬掩膜上，只移动局部阈值能否复现 A5 |

**最强的简化对照是 A7。** 固定 u 时，A5 保留四个位置的相对顺序。它取 0.5 阈值后能选出的正类集合，总能用某个格内公共阈值在 u 上实现。A7 检验这样一个阈值是否容易从特征直接学到。A7 的 K 分布由偏移后四个独立 Bernoulli 概率组合得到。若 A5 的硬掩膜与 A7 相近，还应比较验证集 K 的负对数似然、格内至少一个正例的校准误差及延迟。两者硬掩膜相当时，只有软分布改善且下游确实使用它，保留联合计算才有价值。

A6 可保留 A2 的 m5 和 head6，以 `Σᵢ sᵢ uᵢ + δₛ` 作为 16 类分数，δ 用一个 16 通道零初始化投影预测，替换三个 β。该写法保留完全相同的预训练路径和初始输出。另把 A2 的隐藏宽度调整到与 A5 同机延迟接近，避免把增加算力当成结构收益。

**决定去留。** A1 置零版有两种用途。第一种直接在 A0 成品上跳过最后一级，把零图送入 head6 的第五个通道，数学上等价于第 2 节的置零读数。第二种从 IAILD 起点独立微调，检验精度能恢复到什么程度。给 A1 和 A0 各做一次只在验证集选阈值的对照，排除删头后单纯的分数尺度变化。若 A1 的精度和速度都达到或超过 A5，选择 A1，把后续工作放到 A1 尚未解决的错误上。若 A5 比 A2 提高 F1，但数量误差与混合格表现没改善，不能支持数量校正机制。若 A3 和 A5 相当，优先保留推理更快的 A3。

用同一对原图的四种切片起点偏移 `(0,0)、(1,0)、(0,1)、(1,1)` 测试网格敏感性，回到原坐标比较公共有效区，分别报告 A0、A2、A5 的预测翻转率和最差 F1。此处两期一起偏移，保留配准关系，参照[多相采样研究](https://arxiv.org/abs/2210.08001)。

## 4. 方案 B　按末级真实修正的错误蒸馏

**假设。** 原版第五头有时帮助定位，有时把正确判断改错。若直接拟合整张最终图，学生会重复学习自己已掌握的区域，也可能模仿教师的误报。可在训练时让同一教师分别提供有、无末级贡献的两个预测，只在末级确实纠正了某类错误的格子里传递对应知识。部署时完全移除教师。

### 4.1 已有人做过哪些部分

| 先例 | 已经覆盖 | 对本实验的要求 |
|---|---|---|
| [CDKD，JSTARS 2024](https://doi.org/10.1109/JSTARS.2024.3354944)、[MTKD §IV-C](https://arxiv.org/html/2502.13407) | 轻量变化检测蒸馏、按变化比例选择教师 | 仅把大模型换成教师，或按整图变化占比加权，区分度有限 |
| [LEDGNet，表 3–4](https://isprs-annals.copernicus.org/articles/XI-3-2026/133/2026/isprs-annals-XI-3-2026-133-2026.pdf#page=7)、[BPKD](https://arxiv.org/abs/2306.08075) | 多尺度边缘知识与边界优先蒸馏。LEDGNet 表中加 EDM 后 LEVIR 总 F1 从 91.35 到 91.41，小目标 F1 从 89.21 到 90.36 | 要对比同样预算的边界蒸馏。LEDGNet 的小目标 F1 与本篇的混合格 F1 定义不同 |
| [自适应交叉熵，图 4](https://www.mdpi.com/1424-8220/20/16/4616)、[分歧引导蒸馏，式 2](https://www.mdpi.com/2076-3417/16/11/5573) | 教师判对再教、按师生分歧选像素都已存在 | 本方法比较**同一教师去掉某条路径前后**，并把数量和位置分开教 |

在多模态推理中，[VAD](https://arxiv.org/abs/2607.28590) 与 [PSCD](https://arxiv.org/abs/2612.19506) 已比较同一教师在视觉证据存在、缺失或重排时的反应。B 在固定输入下干预内部末级贡献，再用真值判断修正方向。

**查重判断。** 有价值的区别是用末级干预确定“该教什么”。用全图减同一个参考再做均方误差，参考项会相消。只把第五头置零再取差值，也只能得到 `w₅m₅`。这两种写法都不足以支持新的蒸馏机制。

### 4.2 具体实现

教师优先用自己按 A0 训练的 small，训练集、种子和预训练来源与学生一致。冻结参数，设为 `eval()`，教师看到与学生**同一份增强后的张量**。在教师的 head6 取输入和输出，得到 `t=z` 和 `t₀=z−v`，只需一次教师前向。用真实 K 在混合格里识别两类可学习事件，同一个格子可以同时入选。

- **数量被修正。** `t₀` 大于 0 的位置数不等于 K，`t` 大于 0 的位置数等于 K。还要求教师对真值 K 的概率提高。只传数量分布。
- **位置被修正。** `t₀` 未将所有正位置排在负位置前，`t` 可以。只传给定 K 的位置组合分布。第 2 节的格内平均干预与置零干预对位置排序给出相同选择。

对教师，设 A 中的 β 全零，用四个像素的 logits 形成独立 Bernoulli 乘积分布。由它计算 `q_T(k)`。对 A 学生直接用联合分布的 `q_S(k)`。给定 K 时，候选集合只剩 4、6 或 4 种，按四个位置分数之和在集合内归一化，得到 `r_T(s|K)` 与 `r_S(s|K)`。学生使用 head6 的原始 u。β 在条件分布里抵消，位置损失不会直接更新数量偏置。用 A2 作为学生也能照做，令 β 全零即可。

```text
L数 = 在数量被修正的格内平均 KL(q_T || q_S)
L位 = 在位置被修正的格内平均 KL(r_T(.|K) || r_S(.|K))
L   = 学生原损失 + 0.1 L数 + 0.1 L位
```

首轮温度设为 1，教师分布和选择掩膜都停止梯度。某批无入选格时该项取零。训练日志按 K 记录入选数、反向改错数和每批空掩膜比例。每张图仍计算完整真值损失。若候选格稀少，优先检查入选率随训练进度、K 和增强强度的变化。

### 4.3 哪些结果支持该做法

| 对照 | 需要回答的问题 |
|---|---|
| 同一学生无教师 → 全图二分类 KL → 所有混合格 KL | 收益能否由一般软标签或边界加权解释 |
| 与 B 完全相同的入选格，只对真值 K 和真实排列增加负对数似然 | 软分布有无超出困难样本重加权的价值 |
| 同一批入选格，做普通逐像素 KL | 分解数量与位置有无额外价值 |
| 在教师判对的格里按 K 等量随机选取 | 末级“改对”是否比单纯“判对”更有用 |
| 只蒸馏数量、只蒸馏位置、二者一起 | 收益应分别落在数量 MAE 和给定 K 定位正确率上 |

入围学生固定后再做 B。对照共享同一个教师和输入，另报教师训练成本、学生每步时间、峰值显存及等训练时长的无教师结果。若位置纠正很少，优先做数量分支。若同掩膜真值加权就能复现增益，部署同样轻时优先选择更省训练资源的方法。用真值 K 筛选仅发生在训练阶段。

## 5. 方案 C　用单期轻微扰动抑制未变边缘的新误报

**假设。** 浅层差分有助于寻找细小建筑，也会响应未变化建筑的轮廓错位。若 A 相对 A0 在这类区域出现更多误报，可以约束同一格在扰动前后“至少一个位置被判为变化”的概率增量。C 可独立用于原版和轻量版，推理图不增加分支。

### 5.1 已有工作与差异

| 先例 | 已有方法或证据 | 对本实验的影响 |
|---|---|---|
| [Attention-GAN §4.2、表 8](https://www.mdpi.com/2072-4292/18/14/2290) | 未变图像对单侧做几何和辐射扰动，配全零掩膜。固定 MSAM、SE 后加扰动负样本，LEVIR F1 90.1→90.8，负样本验证集 FCR 10.9→6.3 | 加入扰动负样本本身已有明确先例 |
| [CSD-Net 式 21](https://www.mdpi.com/2072-4292/18/13/2074)、[Counterfactual-Guided Contrastive Learning](https://ieeexplore.ieee.org/abstract/document/11730125) | 前者约束真值未变区双时相内容特征，后者用生成的反事实图像和标签条件对比学习保护未变区 | 单时相增强、训练期一致性和使用未变掩膜都不足以作为主要创新 |
| [AERNet-CD §5.2、图 8–9](https://www.mdpi.com/2072-4292/18/24/4358) | 在 32 张 LEVIR 测试块上只扰动 T2，评估局部阴影和位移下的背景误报率和边界 F1 | 可留出与训练不一样的局部形变做独立测试 |
| [CARGO §4.1、§4.6](https://www.mdpi.com/2072-4292/18/22/3912) | 直接对切片补零平移会暴露位移方向与幅度。变换哪一期也会影响测量 | 从原图带余量取样，T1、T2 单侧扰动分开报 |

**查重判断。** 最接近的是扰动负样本与未变区域一致性。可验证的差异在于同一真实双时相样本、有方向的增量约束、以格内任意误报事件为单位。若逐像素版本同样有效，就保留更简单的做法。

### 5.2 训练时怎么做

1. [原数据管线][dataset]对两个时相同步做几何增强，按各自训练统计量归一化，最后才以 0.5 概率交换。保留原有完整监督。每四个训练步另取当前批的真实样本，固定随机交换结果，随机选一侧水平或竖直移动 1–3 px。训练先只用整数平移，光照单独消融。
2. LEVIR 在原图内部先留每侧 3 px 余量，再取原位和偏移后的 256² 窗口。两份辅助输入共享其余几何与色彩参数，偏移以最终裁剪网格为准。已有 256² 切片的数据用两期共同有效的内部窗口做辅助前向，例如取 240²，四周各留 8 px。常规主任务仍用 256²。避免循环平移把另一侧像素卷进来。
3. 用真值做半径 3 px 的方形膨胀。只保留 2×2 的四个位置都在有效区、距辅助窗口外缘至少 4 px，且都不落入膨胀区的格子。用干净 RGB 灰度 Sobel 梯度，两期逐点取较大值，再取格内最大值。选每图合格格子中梯度最高的 25%。标签只负责筛选可信负区，扰动副本不承担全图全零监督。
4. 对干净和扰动输入各做一次辅助前向。两次均使用同一模型、固定 BN 统计量并关闭 DropPath 与 Dropout。干净分支用 `no_grad()`，扰动分支保留梯度。切到 `eval()` 只改变网络行为，给 A 的 `read` 保留取得 q 的入口。辅助计算结束后恢复训练模式。主分支照常训练。
5. A 的格内误报风险定义为 `R = 1 − q₀`。普通预测头用独立模型 `R = 1 − ∏ᵢ(1−pᵢ)` 对照。在选中格上计算下式，若无入选格则跳过该项。0.02 表示 2 个概率百分点的容差，0.2 为起始损失权重。辅助分支只在预定步数执行，权重不按四步放大。

```text
L扰动 = mean(relu(R扰动 − stopgrad(R干净) − 0.02))
L总   = 原有监督 + 0.2 L扰动
```

例如某背景格风险从 0.05 升到 0.30，产生 0.23 的惩罚。由 0.30 降到 0.05 时惩罚为零。两次都为 0.90 也没有增量，这类稳定误报由主任务真值监督纠正。特别小的真变化及其邻域会被排除出辅助负区，仍保留全部正类监督。

### 5.3 怎么区分稳健性与整体变保守

| 训练组 | 固定的条件 | 要区分的解释 |
|---|---|---|
| C0 原版或选定的 A，C1 普通单侧增强，C2 未变对全零负样本 | 原始有标签对数量与优化步数相同，另外配一个等训练时长版本 | 更多增强或更多负样本是否已足够 |
| C3 同一区域双向绝对差，C4 单向逐像素增量，C5 单向格级风险增量 | 相同位移、位置、更新频率及辅助前向次数 | 损失方向和格级事件各自是否有用 |
| C6 同数量随机背景格，C7 位移为 0 | 其余实现同 C5 | 高梯度筛选是否有用，随机失活或归一化是否污染差值 |

训练只见全局 1–3 px 平移。验证留出峰值 2、4 px 的局部高斯位移与 25%、50% 的柔边阴影，固定干净图坐标。T1、T2 各扰动一次。报告背景像素 FPR、未变格中实际至少一个像素误报的比例、变化类 F1、2 px 容差边界 F1 和小目标召回。几何扰动下把远离真变化的安全区 FPR 单列，防止把标签边界歧义混成背景错误。自然条件用 S2Looking 另做全监督验证。

主表固定阈值 0.5。再用验证集给各模型选择达到同一召回的阈值，锁定后在测试集报告实际召回和 FPR。若优势随召回对齐而消失，说明主要改变了决策阈值。若只在合成平移上获益，结论限定为该扰动条件。

## 6. 最小实验计划与取舍

### 6.1 第一个实验批次

**先用 LEVIR-CD、SYSU-CD 各跑四组。** A0、A1 置零、A2 和 A5，每组先用种子 36，同数据顺序、同初始化来源和同优化步数。两个数据集共 8 次短训，合计 396,000 次更新。若算力紧，先在 LEVIR 跑四组。比较 0.5 阈值的全局 F1、混合格 F1、数量误差、小目标召回和延迟。若删头已足够，后续重点转向跨数据集和自然错位。

| 数据 | 划分与裁剪 | 单次筛选预算 | 确认阶段 |
|---|---|---|---|
| LEVIR-CD | 445 对原图在线裁 256²，64 对验证图预切成 1,024 块。测试 128 对原图 | batch 8，55 步/轮 × 900 轮，预热 45 轮，每 50 轮验证 | 默认 12,000 轮，预热 600 轮 |
| SYSU-CD | 12,000 / 4,000 / 4,000 对 256² | batch 8，1,500 步/轮 × 33 轮，预热 2 轮，每 3 轮验证 | 默认 450 轮，预热 10 轮 |
| WHU-CD | 使用[作者指定的 HANet 划分][evalread]，4,536 / 504 / 2,760 | 固定方案后外部验证 | 从 IAILD 初始化，默认 1,000 轮 |
| CDD | 10,000 / 3,000 / 3,000，沿用作者来源 | 补充季节与成像风格变化 | 默认 500 轮，与跨区域结果分列 |

遵循[训练预设][config]与[训练循环][train]。AdamW 的初始学习率 0.0005，权重衰减 0.0002，预热后余弦衰减，六路 BCE + Dice。短程筛选统一关闭 EMA。正式实验恢复每 8 步一次、衰减 0.9998 的 EMA，并对 A0 和入围结构使用 36、42、73 三个配对种子。保留每个种子的验证集最优 `best.pth`。已有作者仓库和上述格式的数据时，可在仓库根目录启动 A0 短训。

```powershell
python train.py --dataset levir-cd --data-root ./data/LEVIR-CD --model small --epochs 900 --warmup-epochs 45 --eval-interval 50 --no-ema --seed 36 --output-dir ./outputs/a0-levir-s36
python train.py --dataset sysu-cd --data-root ./data/SYSU-CD --model small --epochs 33 --warmup-epochs 2 --eval-interval 3 --no-ema --seed 36 --output-dir ./outputs/a0-sysu-s36
```

每次改结构，训练入口和[独立评测入口][evalpy]都要实例化同一版模型。预训练加载可以出现预期新增键，评测已训练 checkpoint 时仍严格匹配。原版的 `train_one_epoch` 同时供单时相预训练使用，修改损失解包时保留单张输入的返回形式。

### 6.2 记录与决策

- **主指标。** 对整个数据集累计二分类混淆矩阵，报变化类 Precision、Recall、F1、IoU 以及 OA、Cohen’s κ。展示每个种子的结果、均值、样本标准差和相对同种子 A0 的差。Kappa 与 2×2 的 K 分列。验证集选结构和阈值，锁定方案后使用测试集。
- **机制指标。** 除第 2 节的逐格诊断外，按真值 8 连通域面积把 1–64、65–256、257–1,024、>1,024 像素分别汇总变化像素召回。LEVIR 先拼回原图再分组，避免把跨切片建筑切成小目标。边界 F1 用预测和真值各自的单像素内轮廓，相距不超过 2 px 视为命中，两个方向分别计算精确率和召回。
- **速度。** 同设备、同框架版本、同内存格式和数值精度，batch 1，每次输入一对 256² RGB 图。数据预放设备，各模型预热 50 次，交错计时至少 300 次，GPU 用 CUDA Event 并同步。记录 P50、P95、峰值显存、训练每步耗时，加载与切片开销单列。eager 与编译模式分开。
- **拟定入围标准。** 以同机同预算 A0 为参照，LEVIR 和 SYSU 各自的三种子平均 F1 损失不超过 0.3 个百分点，P50 至少降低 15%，同时检查 P95 和小目标退化。若 A1 或 A2 更快且精度相当，就选简单版本。若速度相当，优先要求有可复现的精度或自然错位收益。这些是项目取舍线。
- **外部证据。** WHU、CDD 按本数据集全监督训练。另设 LEVIR 训练后直接测 WHU，沿用源域权重、阈值和归一化，不用目标标签调参。轻量外部基线选 [TinyCD](https://arxiv.org/pdf/2207.13159) 和 [TRSR-Net](https://link.springer.com/article/10.1007/s44443-026-01358-2)。论文报告值、作者成品和同机重训分列。

### 6.3 最终应当怎样解释结果

如果 A1 已接近原版，核心发现是**原网络的高分辨率末级在当前协议下贡献有限**。先看 SYSU、WHU、S2Looking 是否复现，再决定是否值得引入联合预测。若 A5 的优势集中在 K=1、3 的格子，且对网格偏移稳定，才有依据强调细结构恢复。若基线跨域召回进一步下降，保留完整高分辨率末级作为精度参照，比较更轻的 A2 或只保留 Bi5 的单解码方案。

最有信息量的图是同一幅影像上并列 A0、A1、A2、A5，按“数量对、位置错”和“位置对、数量错”着色，另画同机延迟与 F1 的散点图。前者解释改善发生在哪里，后者说明为此多付出了多少推理成本。

## 7. 证据范围与局限

- 第 2 节的精度来自冻结的原版检测权重在 **LEVIR-CD 验证集** 上的输出干预。它能解释该权重对第五张图的依赖程度。删头时其余参数没有重新适配，重训后的模型要独立评价。切片内部的格子存在空间相关性，不能把每个格子视为独立样本来声称显著性。
- A 的实现已用真实 IAILD 权重核对参数继承，在 CPU 上做了 256² 前向、64² 双样本构造数据反向。数量分支获得非零梯度。FP32 小样例中，零偏置退化到独立预测的最大 logit 偏差小于 4×10⁻⁷，每格概率期望一致性误差小于 5×10⁻⁷。B、C 的核心损失在构造样例上验证了掩膜选择、空集合和梯度方向。**三项候选仍待完整下游训练和目标 GPU 评估。**
- 查重以论文正文、方法公式、消融表与作者代码为主，覆盖中英文遥感变化检测、语义分割、亚像元制图、概率图模型和蒸馏。涉及插值抵消的投稿仅采用公开摘要。已公开的相近设计决定必须比较哪些对照，检索范围之外仍可能有相同实现。用 `SChanger lightweight decoder`、`change detection sub-pixel convolution`、`cardinality potentials binary segmentation`、`boundary selective distillation`、`misregistration perturbation negative` 及“变化数量、子像素、错位、蒸馏”等词可跟进。
- [LEVIR-CD 原始说明](https://justchenhao.github.io/LEVIR/)与[作者评测协议][evalread]给出数据来源及评测方式。CDD 部分版本存在[空间重叠问题](https://www.mdpi.com/2072-4292/14/7/1580)，WHU 划分也会改变结果。模型比较使用完全相同的切片清单。

## 附录 A　可接入作者代码的 PyTorch 核心实现

<details>
<summary>展开 A 的轻量末级、联合读出和损失</summary>

沿用原文件中的 `torch`、`torch.nn as nn` 和 `torch.nn.functional as F`。在模块层定义下列类。计算联合分布时局部关闭混合精度，避免极小的概率在 FP16 中过早归零。

```python
class TileHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.fine = nn.Conv2d(16, 4, 1, bias=False)
        self.mix = nn.Sequential(
            nn.Conv2d(48, 16, 1, bias=False), nn.BatchNorm2d(16), nn.SiLU(),
            nn.Conv2d(16, 16, 3, padding=1, groups=16, bias=False),
            nn.BatchNorm2d(16), nn.SiLU()
        )
        self.pix = nn.Conv2d(16, 4, 1)
        self.count = nn.Conv2d(16, 3, 1)
        nn.init.zeros_(self.count.weight)
        nn.init.zeros_(self.count.bias)
        states = ((torch.arange(16)[:, None] >> torch.arange(4)) & 1).float()
        self.register_buffer("states", states, persistent=False)
        levels = F.one_hot(states.sum(1).long(), 5).float()
        self.register_buffer("levels", levels, persistent=False)

    def forward(self, a4, b4, a1, b1):
        edge = F.pixel_unshuffle(self.fine((a1 - b1).abs()), 2)
        x = self.mix(torch.cat([(a4 - b4).abs(), (a4 + b4) * 0.5, edge], 1))
        return F.pixel_shuffle(self.pix(x), 2), self.count(x)

    def read(self, raw, beta):
        with torch.autocast(device_type=raw.device.type, enabled=False):
            u = F.pixel_unshuffle(raw.float(), 2).movedim(1, -1)
            b = beta.float().movedim(1, -1)
            score = u @ self.states.T + b @ self.levels[:, 1:4].T
            prob = score.softmax(-1)
            p1 = prob @ self.states
            p0 = prob @ (1 - self.states)
            z = p1.clamp_min(1e-30).log() - p0.clamp_min(1e-30).log()
            return F.pixel_shuffle(z.movedim(-1, 1), 2), prob @ self.levels
```

在双流 small 的构造中取消 `self.Bi5`、`self.decoder5`、`self.head5`，保留原单时相预训练类。在原网络初始化结束后加 `self.tile = TileHead()`。将[双时相前向][forward]中 `mask4` 已经追加到 `outputs` 后的部分替换为下段。

```python
m5, beta = self.tile(x1, x2, encode_outputs1[0], encode_outputs2[0])
maps = torch.cat(outputs + [m5], dim=1)
raw = self.head6(maps)
z, pk = self.tile.read(raw, beta)
if self.training:
    return torch.cat([z, maps], dim=1), pk, raw
return z.sigmoid()
```

在训练脚本中加入 `import torch.nn.functional as F`，对应双时相训练分支使用下列写法。原版 `criterion` 接收的是六通道张量，`target` 形状为 `[B,H,W]`。普通评测仍返回一张概率图。

```python
logits, pk, raw = model(model_input)
gt4 = F.pixel_unshuffle(target[:, None].float(), 2)
k = gt4.sum(1).long()
loss_k = F.nll_loss(pk.clamp_min(1e-8).log().reshape(-1, 5), k.reshape(-1))
loss = criterion(logits.float(), target.float()) + 0.2 * loss_k
```

若只用 A2，将 `raw` 直接作最终 logit，跳过 `count` 和 `read`。A1 置零版用 `torch.zeros_like(outputs[0])` 占第五张图的位置，保留五输入 head6，计算损失时仅返回融合结果与前四张图。对于 A1 复用版，最后一项使用 `outputs[-1]`。

</details>

## 附录 B　蒸馏选择与扰动约束

<details>
<summary>展开 B 的数量和位置蒸馏</summary>

教师用 `head6` 的 forward hook 读取 `inputs[0]` 和 `output`。教师分数 t 为 `output`，`t0 = t - inputs[0][:,4:5] * teacher.head6[0].conv.weight[0,4,0,0]`。调用时把 A 的 `raw, pk, target, model.tile.states, model.tile.levels` 依次传给后五个参数。返回前两项用于损失，后两项用于记录覆盖率。

```python
def block_kd(t, t0, u, q_student, target, states, levels):
    # t, t0, u 为 [B,1,H,W]，target 为 [B,H,W]
    def pack(x):
        return F.pixel_unshuffle(x.float(), 2).movedim(1, -1).reshape(-1, 4)

    def masked_mean(value, mask):
        return (value * mask).sum() / mask.sum().clamp_min(1)

    def separates(v, y):
        pos = v.masked_fill(~y, torch.inf).amin(-1)
        neg = v.masked_fill(y, -torch.inf).amax(-1)
        return pos > neg

    with torch.autocast(device_type=u.device.type, enabled=False):
        y = pack(target[:, None]).bool()
        k = y.sum(-1)
        mixed = (k > 0) & (k < 4)
        tf, tc = pack(t.detach()), pack(t0.detach())
        full = tf @ states.T
        qt = full.softmax(-1) @ levels
        qc = (tc @ states.T).softmax(-1) @ levels
        gain = (qt - qc).gather(1, k[:, None]).squeeze(1) > 0
        gn = mixed & ((tf > 0).sum(-1) == k) & ((tc > 0).sum(-1) != k) & gain
        gp = mixed & separates(tf, y) & ~separates(tc, y)
        qs = q_student.float().reshape(-1, 5)
        nk = F.kl_div(qs.clamp_min(1e-12).log(), qt, reduction="none").sum(-1)
        valid = states.sum(1)[None, :] == k[:, None]
        log_rt = full.masked_fill(~valid, -1e9).log_softmax(-1)
        log_rs = (pack(u) @ states.T).masked_fill(~valid, -1e9).log_softmax(-1)
        pk = (log_rt.exp() * (log_rt - log_rs)).sum(-1)
        return masked_mean(nk, gn), masked_mean(pk, gp), gn.sum(), gp.sum()
```

</details>

<details>
<summary>展开 C 的格级误报增量损失</summary>

传入两份数量分布的 `pk[...,0]`，即格内全为未变化的概率。因 `R = 1 − q₀`，风险上升量为干净 q₀ 减受扰 q₀。函数假设输入已裁至公共有效区，`radius=3`，`grad` 为两期灰度 Sobel 梯度幅值逐点取大后的结果。

```python
def extra_false_change(q0_clean, q0_shift, gt, grad, radius=3):
    # q0 为 [B,H/2,W/2]，gt 和干净图灰度梯度 grad 为 [B,H,W]
    dilation = F.max_pool2d(gt[:, None].float(), 2 * radius + 1, 1, radius)
    safe = F.max_pool2d(dilation, 2, 2)[:, 0] == 0
    pad = (radius + 1) // 2
    safe[:, :pad] = safe[:, -pad:] = False
    safe[:, :, :pad] = safe[:, :, -pad:] = False
    strength = F.max_pool2d(grad[:, None].float(), 2, 2)[:, 0]
    selected = torch.zeros_like(safe)
    for i in range(len(safe)):
        idx = safe[i].flatten().nonzero().flatten()
        if idx.numel():
            take = (idx.numel() + 3) // 4
            rank = strength[i].flatten()[idx].topk(take).indices
            selected[i].view(-1)[idx[rank]] = True
    rise = F.relu(q0_clean.detach().float() - q0_shift.float() - 0.02)
    return (rise * selected).sum() / selected.sum().clamp_min(1)
```

</details>

## 附录 C　复现第 2 节的验证集干预

<details>
<summary>展开原版 SChanger-small 诊断脚本</summary>

在作者仓库根目录运行。把[验证集的 val.zip][valset]放在根目录，压缩包内为 `A/val_1.png`、`B/val_1.png`、`label/val_1.png` 至 `val_64.png`。将[检测成品][det]放进 `weights/`。脚本直接读取压缩包。输出中的 `orig、pool、cut、avg` 分别对应原版、第五头格内平均、第五头置零、所有头格内平均，带 `m` 的行限定在混合格内。每对图只做一次网络推理。

```python
import json
import io
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from cd.SChanger import SChanger

torch.set_num_threads(4)
torch.set_num_interop_threads(1)
net = SChanger(c_list=[8, 16, 32, 40, 48, 48]).eval()
state = torch.load(
    "weights/schanger_small_levir.pth", map_location="cpu", weights_only=True
)
net.load_state_dict(state["state_dict"], strict=True)
net.to(memory_format=torch.channels_last)
cache = {}

def trace(m, inp, out):
    cache["maps"] = inp[0]
    cache["z"] = out

net.head6.register_forward_hook(trace)
norm = json.loads(
    Path("evaluation/normalization/levir.json").read_text(encoding="utf-8")
)
z = zipfile.ZipFile("val.zip")

def get_tiles(n, d):
    img = Image.open(io.BytesIO(z.read(f"{d}/val_{n}.png")))
    x = (
        np.array(img.convert("L" if d == "label" else "RGB"))
        .reshape(4, 256, 4, 256, -1)
        .swapaxes(1, 2)
        .reshape(16, 256, 256, -1)
    )
    if d != "label":
        mean = np.array(norm[d]["means"], dtype=np.float32)
        std = np.array(norm[d]["stds"], dtype=np.float32)
        x = (x.astype(np.float32) / 255.0 - mean) / std
    else:
        x = x != 0
    return torch.from_numpy(x).permute(0, 3, 1, 2)

def block(v):
    return F.pixel_unshuffle(v.float(), 2).permute(0, 2, 3, 1).reshape(-1, 4)

C = Counter()

def update(y):
    maps = cache["maps"]
    full = cache["z"]
    last = maps[:, 4:] * net.head6[0].conv.weight[0, 4, 0, 0]
    z4 = block(full - last)
    z5 = block(full)
    gt = block(y).bool()
    zp = z4 + block(last).mean(dim=-1, keepdim=True)
    k = gt.sum(dim=-1)
    mx = (k > 0) & (k < 4)
    g = gt[mx]
    C.update(
        {f"k{i}": j for i, j in enumerate(torch.bincount(k, minlength=5).tolist())}
    )
    scores = []
    for tag, p in zip(
        ["orig", "pool", "cut", "avg"],
        [z5, zp, z4, z5.mean(-1, keepdim=True).expand_as(z5)],
    ):
        pred = p > 0
        for suffix, a, b in [("", pred, gt), ("m", pred[mx], g)]:
            C[tag + suffix + "tp"] += int((a & b).sum())
            C[tag + suffix + "fp"] += int((a & ~b).sum())
            C[tag + suffix + "fn"] += int((~a & b).sum())
        C[tag + "k"] += int(((pred[mx].sum(-1) - k[mx]).abs()).sum())
        q = p[mx]
        exact = q.masked_fill(~g, torch.inf).amin(-1) > q.masked_fill(
            g, -torch.inf
        ).amax(-1)
        scores.append(exact)
        C[tag + "exact"] += int(exact.sum())
    C["win"] += int((scores[0] & ~scores[1]).sum())
    C["lose"] += int((~scores[0] & scores[1]).sum())
    C["both"] += int((scores[0] & scores[1]).sum())
    C["flipcorrect"] += int((((zp > 0) != gt) & ((z5 > 0) == gt)).sum())
    C["flipwrong"] += int((((zp > 0) == gt) & ((z5 > 0) != gt)).sum())

with torch.inference_mode():
    for n in range(1, 65):
        a, b, y = [get_tiles(n, d) for d in ["A", "B", "label"]]
        for i in range(0, 16, 2):
            net((a[i : i + 2], b[i : i + 2]))
            update(y[i : i + 2])

z.close()
mixed = sum(C[f"k{i}"] for i in (1, 2, 3))
print(C)
for tag in ["orig", "pool", "cut", "avg"]:
    for key in [tag, tag + "m"]:
        tp, fp, fn = (C[key + field] for field in ("tp", "fp", "fn"))
        print(key, "F1", 200 * tp / (2 * tp + fp + fn))
    print(
        tag,
        "rank accuracy",
        100 * C[tag + "exact"] / mixed,
        "count MAE",
        C[tag + "k"] / mixed,
    )
```

</details>

[paper]: https://arxiv.org/html/2503.20734
[repo]: https://github.com/zhouziyu-cn/SChanger
[evalread]: https://github.com/zhouziyu-cn/SChanger/blob/main/evaluation/README.md
[build]: https://github.com/zhouziyu-cn/SChanger/blob/main/cd/SChanger.py#L362-L447
[forward]: https://github.com/zhouziyu-cn/SChanger/blob/main/cd/SChanger.py#L463-L535
[lftm]: https://github.com/zhouziyu-cn/SChanger/blob/main/cd/SChanger.py#L11-L73
[scam]: https://github.com/zhouziyu-cn/SChanger/blob/main/cd/SChanger.py#L173-L325
[tfm]: https://github.com/zhouziyu-cn/SChanger/blob/main/cd/SChanger.py#L341-L356
[factory]: https://github.com/zhouziyu-cn/SChanger/blob/main/cd/SChanger.py#L606-L613
[config]: https://github.com/zhouziyu-cn/SChanger/blob/main/training_configs.json
[prepy]: https://github.com/zhouziyu-cn/SChanger/blob/main/pretrain.py#L226-L274
[load]: https://github.com/zhouziyu-cn/SChanger/blob/main/train.py#L578-L585
[loss]: https://github.com/zhouziyu-cn/SChanger/blob/main/train.py#L319-L335
[dataset]: https://github.com/zhouziyu-cn/SChanger/blob/main/train.py#L221-L284
[train]: https://github.com/zhouziyu-cn/SChanger/blob/main/train.py#L439-L488
[evalpy]: https://github.com/zhouziyu-cn/SChanger/blob/main/evaluation/evaluate.py#L267-L326
[pre]: https://huggingface.co/Zy-Zhou/schanger/blob/main/schanger_small_pretrain.pth
[det]: https://huggingface.co/Zy-Zhou/schanger/blob/main/schanger_small_levir.pth
[norm]: https://github.com/zhouziyu-cn/SChanger/blob/main/evaluation/normalization/levir.json
[valset]: https://huggingface.co/datasets/satellite-image-deep-learning/LEVIR-CD/tree/main
