# SChanger-small 单期错位与未变区域新增误报抑制专项研究

2026 年 12 月 26 日 · 全监督双时相 RGB 二值变化检测 · 轻量化 · 加载 IAILD 预训练权重

## 1. 选题判断

**原方案 C 不宜按原样作为独立的核心创新。** 最接近的 [CFPM-RP，Remote Sensing 2026][cf]使用了同一个 SChanger-small，在真实双时相图像上只扰动一期，在腐蚀后的未变区比较扰动前后响应，只抑制向变化类增长的信号，部署时去掉辅助结构。连不用 EMA、直接对当前学生停止梯度的变体，它也做过了。

值得研究的方向是**把几何错位造成的坐标移动与真正新增的背景误报分开**。同一处变化出现在相邻坐标、同一背景本来就易误判，以及两幅原本判对的图像拼成错位对后新报出变化，应当分别统计。只看总 F1 或未变区误报率，分不清三者。

**最影响选题的实测来自单侧平移 3 px。** 在 LEVIR-CD 的 64 个验证窗口里，移动第二期时，同一张预测按未移动的第一期坐标算 F1 是 85.727，按第二期坐标算是 92.346，干净图为 92.662。原坐标上新增的 11,935 个误报像素里，距真变化超过 5 px 的只有 397 个。只修掉这 397 个，F1 最多增加 0.143 个百分点。若目标是恢复几何错位时的整图 F1，必须优先处理输出坐标。若目标是减少真正的背景告警，C 仍有单独研究的价值。

### 1.1 推荐方案与取舍

以 [SChanger 论文][sc]的 small 为起点，保留[最初的方案 C](./SChanger-small源码解析与轻量化创新实验设计.md)作为 C5 对照。在[第一个创新点的 A2 四位置轻量头](./SChanger-small局部变化像素数量与位置联合解码专项研究.md)上，增加只在训练期使用的错位样本和损失。第一批先独立验证 C，不同时打开[方案 B 的教师蒸馏](./SChanger-small末级纠错与数量位置选择性蒸馏专项研究.md)。

1. **先测需求。** 用独立重训的 A0 原版与 A2 学生，测真实未变区的新增误报。若 A2 没有更易受错位干扰，C 仍可作为通用稳健性研究，但不能写成修复轻量化造成的缺陷。
2. **再测最便宜的解释。** 让模型在相同未变区学习普通单侧位移增强、负类 BCE 和与阈值对应的最大 logit 损失。比较是否必须选择高梯度边缘。
3. **主试验只增加一个有明确含义的参照。** 同时观察偏移前后两对配准输入，只有两对在同一局部格都判为背景，才惩罚错位配对的越界响应。用一个配准参照能取得同样效果时，保留单参照版本。

### 1.2 什么程度才算有创新性

| 主张 | 判断 | 能决定取舍的对照 |
|---|---|---|
| 只改变一个时相，给未变区加约束 | 先例直接 | CFPM-RP、单期增强负样本、普通未变区 BCE |
| 用 Sobel 强边缘选择难负样本 | 先例充分 | 同数量随机背景、全体安全背景、沿边与跨边的同幅位移 |
| 将像素概率换成 2×2 格内至少一处变化的概率，再做单向差值 | 新意弱，可能偏离真实判决 | noisy-OR、最大像素概率和真实 0→1 事件 |
| 两个位置各自配准时均判对，交叉配对时才误报 | 具体且可证伪，值得先做小实验 | 两个单参照、随机等量抽样、两参照同时筛选、匹配训练成本 |
| 联合报告坐标依赖与新增误报，再用相同条件做训练 | 有论文价值的候选 | 跨数据集、未见局部形变、固定召回、真实场景和部署成本共同支持 |

## 2. 同行已经做到了哪一步

### 2.1 最接近的同骨干论文

[Zhang、Chen 与 Zhang，Counterfactual False-Positive Mining for Appearance-Robust Change Detection，2026-10-20][cf]直接影响本项目的选题。该文 §2.1–2.4、式 6–9、15、21 及表 9、11 的关键内容如下。

| 比较维度 | CFPM-RP | 原 C5 | 建议保留的研究问题 |
|---|---|---|---|
| 输入 | 在原配准图像对上主要改动第二期外观，坐标不动 | 原配对中一侧做 1–3 px 平移，外观另测 | 同一图像坐标在两期可能对应不同地物，怎样确定可信负区 |
| 候选 | 5×5 腐蚀后的未变内区，EMA 教师在受扰前后 logit 正增量 | 半径 3 的膨胀排除，Sobel 最强 25% 格 | 两个配准参照均未误报的格，是否更能识别因错配而新增的误报 |
| 损失 | 按增量挖掘候选，用受扰学生与原图教师的响应差约束，还保护真变化与原图预测 | 格风险增加超过 0.02 才产生线性惩罚 | 能否减少真实越过部署阈值的事件，且守住小目标召回 |
| 推理 | 去掉教师和 47,214 参数的定位分支，保留 607,305 参数 SChanger-small | 保留原推理图 | 零额外推理开销已有。训练前向次数和耗时要单报 |

**最容易误用的是论文里不同对照的增益。** 其表 9 采用同一起点、都额外训练 12,000 步的对照。八类外观扰动平均 F1 如下，单位为百分数。

| 数据集 | 等步数继续训练 | CFPM-RP | 差值，百分点 | 表 11 当前学生停止梯度版本 |
|---|---:|---:|---:|---:|
| LEVIR-CD | 91.337 | 91.444 | +0.107 | 91.431 |
| WHU-CD | 70.885 | 71.181 | +0.296 | 71.152 |
| SYSU-CD | 77.438 | 77.842 | +0.404 | 77.801 |

SYSU-CD 三个配对差值为 +1.880、+2.480、−3.148。表 9 的 LEVIR 和 SYSU 差值区间跨零。该文 WHU 划分为 4,200 / 720 / 2,760，与本项目沿用的 HANet 划分不同。论文数据支持将**等训练步数、等训练时间、三个配对种子和召回变化**设为关键参照。作者将评价范围限定为外观变化，未覆盖本项目的几何错位归因。

### 2.2 遥感变化检测、配准和负样本

| 论文与证据位置 | 已覆盖的思路 | 对本项目的直接约束 |
|---|---|---|
| [Attention-GAN，§4.2、表 8][gan] | 只扰动未变对的一期，包含平移、旋转、尺度与辐射变换，配全零标签。固定 MSAM、SE、PatchGAN 后，LEVIR F1 从 90.6 到 91.2，负样本 FCR 从 9.8 到 4.9 | 单期错位增强已有。该文 FCR 来自负样本集，不能与真实含变化配对上的新增格数直接比较 |
| [CSD-Net，式 21][csd]和[BSCNet，式 25–28、表 7][bsc] | 前者在真值未变区约束双时相内容特征。后者在部分标注设定做教师与学生的边缘一致性 | 使用真值未变区、边缘监督或停止梯度均不足以单独成文 |
| [SARE-CD，§4.4.4、表 11][sare] | 固定第一期和标签，第二期沿四向各平移 1–5 px。3 px 时 LEVIR-CD+ 从 91.58 降至 84.25，S2Looking 从 65.78 降至 63.42，SYSU 从 84.46 降至 82.74 | 四向压力曲线已有。LEVIR-CD+ 与 LEVIR-CD 是不同数据源，不能套用降幅 |
| [AERNet-CD，§5.2、图 8–9][aer] | 对 32 张 LEVIR 测试切片的第二期施加峰值 2/4 px 的局部高斯位移与 25%/50% 柔边阴影，中央 248² 评背景 FPR 和边界 F1 | 上一版预想的局部形变及阴影测试已有直接先例。可以沿用作留出测试 |
| [CARGO，§4.1、§4.6、表 8][cargo] | 在较大几何扰动下比较移前期、移后期、已知变换后重映射输出、已知变换校正输入。其 LEVIR 三级压力下的 DINOv3 F1 分别有未校正 46.77、输出重映射 85.05、输入校正 89.49 | 坐标归因已有先例。单侧几何扰动需分时相，不能用补零边缘暴露位移，也不能把原评价坐标上的所有降幅都归于误检 |
| [NRCD，§II 与图 2][nr]及[作者代码][nrcode]、[DiffRegCD，表 1][dif] | 前者提供非配准任务和多类合成扰动，后者用可知变换联合学习配准与变化检测 | 若主张能替代配准，需与显式校正方法比较。C 的目标限于小偏移下控制误报 |
| [PairGuard-CD，§4.3.3、表 8][pair] | 20% 标注条件下评估单侧平移、旋转和透视变化，推理保留关系纠错结构 | 适合作为纠错路线参照。训练标签比例不同，主表仍用全监督 |
| [TGS-Net，《遥感学报》，表 3、4、6][tgs]、[FIDAMamba，《地球信息科学学报》，表 3][fida] | 前者报告强干扰子集与全体样本，后者在特征层显式对齐 | 不能只报告按基线退化挑出的困难子集，也不能把常规测试增益直接解释为错位鲁棒性 |

### 2.3 其他领域已经解决了哪些数学环节

- **易受错位影响的边。** [Shi 与 Hao，2013][shi]用边缘缓冲区分析影像错位引起的误差。[Farin 与 de With，式 2][far]在背景差分中已用两幅图的高梯度区域判断错位风险。未标注变化的强边还包括道路、阴影、树冠和纹理，不能直接称为稳定建筑轮廓。
- **单侧增量与单向反传。** [单调性正则，式 4–7][mono]已使用预测差的正部。[单向分割一致性，式 1][one]已有干净分支停止梯度的做法。前者决定何时惩罚，后者决定梯度传给谁。比较双向差值时要保留相同的停梯度与容差。
- **判对变判错。** [Positive-Congruent Training，CVPR 2021][pct]统计旧模型判对新模型判错的负翻转。[MMA][mma]、[IMA][ima]和[TRADES][trades]区分自然判决和扰动诱发错误。这里固定权重改变图像配对，借用这种事件划分。
- **格内聚合。** [Wang 等，式 1–2][mil]比较多实例学习的 max 和 noisy-OR。对相邻像素强相关的分割输出，独立乘积不能直接当作真实的格内误报概率。

查到的论文已覆盖原 C 的主要单项机制，也已经有专门讨论坐标效应的工作。尚未核到在同一冻结检测器上同时构造两个真实配准窗口及其两种交叉配对，用两端均为负的格来定义新增误报，并据此训练轻量 BCD 的完整同构实现。组合的价值仍取决于它相对单参照和普通负类损失的增益。

## 3. 怎样识别真正新增的错位误报

### 3.1 四种输入，两个坐标系

在同一对大图 A、B 中先选一个窗口，左上角记为 x，另一个窗口左上角为 x+d。A₀、B₀ 是第一处的两期图像，A₁、B₁ 是第二处的两期图像。令 Y₀、Y₁ 为对应的两个变化掩膜。格子 g 始终表示窗口内相同的数组位置。下标 0、1 在这里表示取窗位置，模型名 A0、A1 则沿用前文。

| 记号 | 输入 | 对应标签与用途 |
|---|---|---|
| 00 | A₀，B₀ | 原始配准参照，按 Y₀ 评分 |
| 10 | A₁，B₀ | 只改变第一期。第二期坐标用 Y₀，第一期坐标用 Y₁ |
| 01 | A₀，B₁ | 只改变第二期。第一期坐标用 Y₀，第二期坐标用 Y₁ |
| 11 | A₁，B₁ | 同步移动参照，按 Y₁ 评分，反映取窗与格子起点变化 |

例如 d=(0,+3) 按行、列书写，表示取样窗口往右移 3 px，画面内容相对数组向左移 3 px。不能把这两种位移方向混用。所有输入都从真实图像中取，不使用填零、循环移位或反射边缘。两种标签评测分别回答“以哪一期为坐标基准”，不得对每个样本挑 F1 高的一种当成绩。

设 G 为真值安全背景格。对于最大整数偏移 r，先对 Y₀ 做半径 r 的方形膨胀，再要求每个 2×2 格的四个像素全在膨胀区域之外并处于公共有效区。这样对应的两个标签窗口在这些位置都为 0。非整数形变应额外覆盖插值读取的所有邻点。标签有漏标时，该条件只能保证已标注区域的排除。

### 3.2 分清新增、消失和持续误报

令 `Zᵢⱼ(g)=maxₚ∈g zᵢⱼ(p)` 为格内最大变化 logit。部署判决是概率严格大于 0.5，即 `Hᵢⱼ(g)=1[Zᵢⱼ(g)>0]`。在 G 上，任意一个正像素即构成一次格级误报。

- 用 `N01` 表示从 00 判负变为某个错位输入判正的格数，`N10` 表示相反方向，`N11` 是前后都误报。这里 N 的下标指预测状态转移。
- 新增密度用 `N01 / |G|`，修复密度用 `N10 / |G|`，两者之差才是误报率净增量。`N01 / (N00+N01)` 衡量原本判对的背景中有多少被改错，模型间分母可不同。
- 更严格的事件定义为 `Jₓ(g)=1[H₀₀=0 且 H₁₁=0 且 Hₓ=1]`，x 分别取 10 和 01。合并两个方向时分母为 `2|G|`。一个格子在两个方向都报错时，计两个方向事件。按原图做统计推断时两者仍属同一个样本。

**为什么还需要 11？** 例如 00 判负、01 判正、11 也判正，说明第二处地物在配准输入下就可能误报。相对 00 的新增事件真实存在，但单靠这对读数无法断定是两期错配触发的。双参照会排除这种情形。同时报告 J 和 N01，防止通过放大原始误报来减少可被计为“新增”的格子。

也可计算逐像素交互对比 `D=(z₁₀+z₀₁−z₀₀−z₁₁)/2`。若某部分响应可写成 `a(Aᵢ)+b(Bⱼ)+c`，这部分在 D 中精确抵消。这个性质只适用于先在同一像素的原始分数上相减。取最大值或 sigmoid 后再做差一般不成立。D 对两种错配取平均，可能掩盖单个方向的错误，适合诊断，主指标用 J。

### 3.3 原 C5 的损失与实际判决相差多远

[第一份方案文档](./SChanger-small源码解析与轻量化创新实验设计.md)给出的普通预测头风险为 `R=1−∏ᵢ(1−pᵢ)`。联合数量头用 `1−q(0)`。两者都按格惩罚 `[R错位−sg(R干净)−0.02]₊`。sg 表示停止梯度，方括号正部等于 ReLU。

| 四个干净概率 → 四个受扰概率 | 格内最大值 | 独立模型 R | 实际新增误报 | C5 惩罚 |
|---|---|---|---|---:|
| 四个 0.20 → 0.51、0.01、0.01、0.01 | 0.20 → 0.51 | 0.5904 → 0.5246 | 是 | 0 |
| 四个 0.01 → 四个 0.20 | 0.01 → 0.20 | 0.0394 → 0.5904 | 否 | 约 0.5310 |

第一行是漏罚，第二行是尚未越界时提前施压。提前施压是否有用要看小目标召回和误报。普通头还有梯度饱和问题，`∂R/∂zᵢ = pᵢ∏ⱼ(1−pⱼ)`。某个位置几乎必为正时，四个梯度都可能很小。联合头避免了独立性假设，输出的边缘概率再逐像素阈值化时，同样不能将格内事件概率与硬判决混为一谈。

用最大概率替代 R 后，令 c 为干净最大概率，a 为受扰最大概率。对任意 c、a 有

```text
[a−c]₊ = ∫₀¹ 1[c≤τ<a] dτ
```

这衡量一系列共同阈值上的正向越界范围。若只关心 τ=0.5，固定 0.02 容差还会漏掉 0.495→0.505。一个公平的连续对照是在 `c≤0.5` 时取 `δ(c)=min(0.02,(0.5−c)/2)`。所有真实 0→1 都有正损失，但没有越界的区域也可能有损失。第 5 节直接围绕实际判决阈值设计训练目标。

## 4. 真实图像上的配对实验

### 4.1 实验设计

使用[作者的 LEVIR-CD small 检测权重][ckpt]及[公开验证集][val]。64 对原图各随机抽一处 266² 的真实区域，取中心 256² 为原始输入。NumPy `default_rng(36)`，按图号顺序均匀抽行列起点，与标签及预测无关。方向按图号在右、下、左、上循环，幅度取 1、3、5 px。同一原图始终使用同一方向。

每处运行 1 个 00 以及三档幅度的 10、01、11，共 **640 对 256² 网络输入**。使用[作者两期各自的归一化][norm]，CPU FP32、batch 2、eval、不交换时相、无 TTA。每次同时记录以下两个模型读数。

- **A0** 为完整 small。
- **A1⁎** 在同一权重下把 head6 第五路加权贡献减掉，保留偏置，模拟未重训的删尾读数。它不等于重训的 A1 或 A2。两者的比较只用于检验“去掉末级一定放大几何误报”这一假设。

每幅图取中央 240² 作为共同评分区。F1 按汇总 TP、FP、FN 计算。所有幅度共用半径 5 的安全区和 8 px 外边距。另按原 C5 的 3 px 半径、4 px 边距重算 1、3 px 两档，避免更严格的分析掩膜改变对原方法的判断。原 C5 的强边筛选用干净 RGB、亮度权重 0.299/0.587/0.114、3×3 Sobel 梯度二范数，两期逐像素取大，格内再取大，每图取合格格子最高 25%，并列按位置序号稳定排序。

这里覆盖全部 64 对验证原图，每张只抽一个窗口。它是有 64 个原图样本的受控压力实验，和前两篇使用 1,024 个无重叠验证切片的全图成绩分开解读。

### 4.2 最显著的效应是预测更接近第二期坐标

64 个原始评分窗中有 28 个含真实变化。A0 的干净 F1 为 **92.662**。同步取另一位置后，按该处正确标签 Y₁ 评分，1、3、5 px 三档均仍在 92.62–92.64。各项均为百分数。

| 偏移 | 10 对 Y₀，第二期坐标 | 10 对 Y₁，第一期坐标 | 01 对 Y₀，第一期坐标 | 01 对 Y₁，第二期坐标 | 11 对 Y₁ |
|---|---:|---:|---:|---:|---:|
| 1 px | 92.586 | 91.223 | 91.638 | 92.577 | 92.624 |
| 3 px | 92.215 | 85.423 | 85.727 | 92.346 | 92.634 |
| 5 px | 91.685 | 79.060 | 79.079 | 92.045 | 92.637 |

**无论移动哪一期，这份权重的输出都更贴近第二期的标签坐标。** 3 px 时若始终用 Y₀，移动第一期下降 0.447 点，移动第二期下降 6.935 点。把 01 同时对 Y₁ 评价，读数为 92.346。这里更换的是评价参照，同一张输出图没有获得任何修复。

再做一次像素分解。只统计 Y₀ 为负、00 判负、错位后变正的像素，按 Y₁ 及距 Y₀ 变化区的方形距离分桶。此表为 A0、3 px。

| 输入 | 原坐标新增 FP | 在 Y₁ 中为真变化 | 两端均未变且距变化区不超过 5 px | 距变化区超过 5 px |
|---|---:|---:|---:|---:|
| 10，移动第一期 | 1,068 | 350 | 171 | 547 |
| 01，移动第二期 | 11,935 | 8,764 | 2,774 | 397 |

在 01 的 11,935 个新增 FP 中，**73.4% 在另一个坐标系中恰好是真变化，远离变化区的仅 3.33%**。该组按 Y₀ 计 TP/FP/FN 为 102,049 / 17,388 / 16,593。假设只消掉 397 个远处新增 FP，其余一概不动，全图 F1 从 85.727 变为 85.870，增加 0.143 点。10 对应从 92.215 变为 92.428。这个模拟只给出固定预测在该类局部修补下的空间，重训可以影响其他像素。

本实验没有把原坐标边界上的其他错误自动豁免。若业务要求交付第一期坐标的变化图，01 对 Y₀ 的低分仍是真问题，应专门研究输出锚定或配准。只在远处背景做负类约束，很难解决这个问题的主体。

### 4.3 新增误报与双参照事件

每档的固定安全区合计 866,482 格。干净时 A0 有 136 个误报格，A1⁎ 有 100 个。下表每个时相分别以同一批格子为分母。N01、N10 按 00 为参照，J 还要求 11 判负。11 误报一列是同步偏移后格内至少一处判正的个数。

| 模型 | 偏移 | 10 新增 / 消失 | 01 新增 / 消失 | 11 误报 | 10 的 J | 01 的 J | 合计 J |
|---|---|---:|---:|---:|---:|---:|---:|
| A0 | 1 px | 42 / 11 | 43 / 24 | 159 | 32 | 2 | 34 |
| A0 | 3 px | 160 / 8 | 111 / 41 | 201 | 153 | 29 | 182 |
| A0 | 5 px | 407 / 11 | 305 / 56 | 324 | 403 | 73 | 476 |
| A1⁎ | 1 px | 36 / 14 | 54 / 14 | 137 | 13 | 2 | 15 |
| A1⁎ | 3 px | 183 / 6 | 99 / 19 | 168 | 175 | 24 | 199 |
| A1⁎ | 5 px | 375 / 7 | 287 / 31 | 334 | 371 | 63 | 434 |

A0 在 3 px 的 10 方向有 160 个新增，153 个通过双参照。01 方向有 111 个新增，只有 29 个通过。若只按总 F1 下降判断，容易把精力集中在 01。若目标限定为远处两对配准输入都没有的误报，10 方向反而贡献 153 / 182。**坐标依赖和新增误报呈现不同的时相规律。**

另外，三档中 A0 和 A1⁎ 同一格在两种交叉方向均出现 J 的次数都是 0。若要求“两个错位方向必须同时误报”才训练，这份样本里将无信号可用。建议每次随机取一个方向，分别监督。

### 4.4 去掉末级是否真的更脆弱

以整幅原图为重采样单位，每次同时抽取对应的两种模型和两个交叉方向。种子 36，有放回取 64 对原图，重复 5,000 次。每次用总 J 除以两倍总安全格数，报告每百万格方向事件的差值及 2.5%、97.5% 分位数。

| 偏移 | A0 有事件的原图数 | A1⁎ 有事件的原图数 | A1⁎ 减 A0，每百万 | 配对重采样 95% 区间 |
|---|---:|---:|---:|---:|
| 1 px | 3 | 4 | −10.96 | [−34.27, 1.76] |
| 3 px | 9 | 6 | +9.81 | [−12.01, 40.04] |
| 5 px | 9 | 9 | −24.24 | [−90.66, 18.46] |

3 px 时，A0 的 182 个事件有 167 个集中在三对原图上。A1⁎ 的 199 个事件中，三对原图贡献 181 个。三个幅度的差异区间都跨零。现有证据支持继续检查具体场景，不足以认定裁剪末级造成系统性退化。上述区间也不包含不同训练种子、同一大图换取窗位置带来的波动。

### 4.5 只挑强边缘会漏掉多少

在相同的半径 5 安全区内，不看模型分数，以 00 的影像梯度选各图最高 25% 格。两方向合计约占四分之一测量面积。另做一个把 00 和 11 两个位置的边缘强度逐格取大的版本，预算不变。

| A0 偏移 | 全部安全格 J | 只选 00 强边 J | 覆盖率 | 两个位置取大后选强边 J |
|---|---:|---:|---:|---:|
| 1 px | 34 | 15 | 44.1% | 15 |
| 3 px | 182 | 68 | 37.4% | 62 |
| 5 px | 476 | 220 | 46.2% | 227 |

强边缘单位面积事件更密集，但 3 px 时 114 / 182 的事件落在其余 75% 区域。双位置边缘也没有始终更好。**主方案在全部安全背景上按模型响应选择候选，强边缘用来分层报告和做预算对照。** 保留边缘作为唯一入口会在本文最关心的 3 px 档先丢掉多数事件。

### 4.6 原 C5 是否真的挑到了新增误报

这里严格回到原 C5 的半径 3、边距 4、每图 25% 强边缘选区。两方向共 467,004 个格方向样本。把附加损失严格大于 0 定义为触发，命中指其中出现相对 00 的真实 0→1。C5 为原 noisy-OR 增量。Max 差保留 0.02 容差，只把风险换成最大概率。近阈值规则要求 00 全负且受扰最大 logit 大于 −0.2。为公平比较，此表三项都只使用 00 作参照。

| 模型 | 位移 | 实际新增 | C5 触发 / 命中 | Max 差触发 / 命中 | 近阈值触发 / 命中 |
|---|---|---:|---:|---:|---:|
| A0 | 1 px | 60 | 544 / 60 | 418 / 60 | 73 / 60 |
| A0 | 3 px | 181 | 1,135 / 181 | 820 / 181 | 202 / 181 |
| A1⁎ | 1 px | 66 | 9,114 / 63 | 1,336 / 63 | 116 / 66 |
| A1⁎ | 3 px | 177 | 24,914 / 174 | 5,499 / 175 | 237 / 177 |

在 A1⁎ 的 3 px 实验中，C5 有 174 / 24,914 即 0.70% 的触发对应真实新增。按损失值加权，这些格占损失总和的 6.87%。近阈值规则有 177 / 237 即 74.68% 对应新增。它的高命中率部分来自定义本身，不能直接推断训练出的模型更好。C5 的提前抑制可能提供有价值的预防信号，所以还需测未见位移和真实数据。

**对分数尺度的控制。** 同时将原位与受扰 logits 乘同一个正数，硬掩膜和新增事件完全不变，重新计算 C5。下表为 3 px、相同原选区。

| 系数 | A0 触发 / 命中，共 181 个实际新增 | A1⁎ 触发 / 命中，共 177 个实际新增 |
|---|---:|---:|
| 0.5 | 6,875 / 181 | 93,152 / 168 |
| 1 | 1,135 / 181 | 24,914 / 174 |
| 2 | 481 / 181 | 3,471 / 177 |

触发数的变化可以单纯来自置信度尺度。A1⁎ 的 C5 触发比 A0 多，不能据此说 A1⁎ 有更多真实误报。近阈值规则只在容差为零时，其选点集合才完全不受正缩放影响。第 5 节同时比较 0 和 0.2 两种 logit 容差。

### 4.7 两个参照能否再减少候选

把 3 px 位移按训练时的半径 3、边距 4 重算。这里取**全部**可信未变格，不按 Sobel 过滤。下表按 10 和 01 两个方向合计，左数代表真正越过 0 的最大 logit，右数代表大于 −0.2 的活跃格，右数包含左数。

| 模型 | 只要求 00 阴性 | 只要求 11 阴性 | 两个参照都阴性 |
|---|---:|---:|---:|
| A0 | 504 / 543 | 302 / 335 | 219 / 250 |
| A1⁎ | 511 / 681 | 282 / 440 | 221 / 372 |

以 A0 为例，两个参照把相对 00 的 504 个新增事件缩到 219 个。其余 285 个在 11 中也已报变化。它们可能仍需纠正，但仅凭单参照无法将其单独归因于两期不匹配。双参照让训练目标更具体，也让样本更少。是否值得多一次前向，要看正式训练时能否胜过表中两种单参照。此处 219 与第 4.3 节的 182 取自不同的安全区。

## 5. 网络和损失应该怎样设计

### 5.1 固定检测器，训练时加两份参照

正式研究先在 A2 上做，再用 A0 验证通用性。C 复用相同的检测网络，所有视图共享参数。结构与[作者双流前向][forward]衔接如下。

| 路径 | 计算 | 输出，省略 batch |
|---|---|---|
| 编码器与前四级解码 | [small 通道表][build]为 8、16、32、40、48、48。保留两期 E1–E5、Bi1–4、D1–4 和前四个预测头 | 每期 E1 为 16×256²，D4 为 16×128² |
| A2 轻量末级 | E1 绝对差经 1×1 的 16→4 投影和 PixelUnshuffle(2)，与 D4 绝对差、均值拼成 48 通道。经 1×1 的 48→16 和 3×3 深度卷积，各接 BN、SiLU，最后 1×1 输出四位置，PixelShuffle 复原 | m₅ 为 1×256² |
| 多尺度输出 | 原有 m₁…m₄ 上采样，和新 m₅ 送入 head6。A0 保留自身的 Bi5、decoder5 和 head5 | 最终一张原始 logit 图，训练时另有五张辅助图 |
| 主任务 | 按作者训练模式和增强，六路逐像素 BCE 加 Dice | 完整真值监督 |
| 辅助训练 | 同一权重在确定性模式读取 00、11 与随机一个 10 或 01。两参照停止梯度，错位分支保留梯度 | 三张最终 logit 图，最大池化后每张 1×128² |
| 部署 | 删除辅助输入、选区、池化和附加损失，保留原检测器 | 一张原分辨率变化概率图 |

```mermaid
flowchart TB
    I["同一对原始大图与标签"] --> M["正常同步增强"]
    M --> L["学生训练前向 · 六路真值损失"]
    I --> W["从两个位置取有真实余量的窗口"]
    W --> C["00 配准输入"]
    W --> D["11 同步偏移输入"]
    W --> X["10 或 01 单期错位"]
    C --> R["同一学生 eval · 两个参照不反传"]
    D --> R
    X --> P["同一学生 eval · 保留梯度"]
    I --> G["真值膨胀排除及公共有效区"]
    R --> S["两处都没有误报的安全格"]
    G --> S
    S --> H["错位格内最大 logit 与阈值比较"]
    P --> H
    L --> T["更新同一学生"]
    H --> T
```

A2 原型为 593,076 参数、3.8954 卷积 GMAC/对。A0 为 607,305 参数、5.3584 卷积 GMAC/对。**C 新增推理参数为 0，新增推理分支为 0。** 轻量化来自 A2。本方法增加训练量，不能把 A2 相对 A0 的节省再算一次。

### 5.2 主候选 C9 与便宜版本 C8

每个辅助批次从两种错位方向中等概率抽一种，同一批内可按样本分别抽。定义二值条件与损失。

```text
G       = 全部真值安全背景格
G8      = G ∩ [Z₀₀ ≤ 0]
G9      = G8 ∩ [Z₁₁ ≤ 0]
A       = G9 ∩ [Z错位 > −m]
L9      = Σ_{g∈G9} ReLU(Z错位(g)+m) / max(1, |A|)
L总     = L原六路 + λ L9
```

C8 只需把 G9 换成 G8，训练时可省去 11 前向。主试验取 m=0.2，对应受扰最大概率大于约 0.4502 即开始惩罚。用 m=0 做严格硬翻转对照，恰好 0 仍判为背景。如果最终采用另一个固定概率阈值 τ，应把所有 Z 减去 `log(τ/(1−τ))` 再比较，且在验证结束前锁定 τ。

**梯度如何作用。** 当 m=0.2，一个本来两边都判背景的格在错位后最大 logit 为 0.6，单格未归一惩罚为 0.8。若最大 logit 为 −0.1，惩罚为 0.1。若任一参照本来已报变化，该格不进入 C9，原始真值损失继续负责。最大池化只将这次梯度发给最高分的位置。对成片误报，可将同掩膜内所有越界像素的负类 BCE 列为强对照。

**稀疏性是主要风险。** 原 C5 按全部选中格平均。C9 默认按当前活跃格平均，避免大量容易背景稀释梯度，也会放大只有一个活跃格的批次。首轮令 λ=0.05，预热结束后每 4 个更新步启用一次，其他步只有原任务。记录空批比例、每批活跃数中位数、活跃最多的 5 幅原图贡献比例和辅助梯度范数。若空批较多或梯度尖峰明显，比较固定分母和按图平均。做机制消融时，所有候选损失必须补一组相同分母的比较。

**为什么不立即做双向同时惩罚？** 每次抽一个交叉方向比同时处理两个交叉方向少一次前向。各方向按样本选择且全批共享活跃数分母时，实际是按活跃格数加权。需要严格等权时，每个方向单独求活跃均值后再平均。两期都同样扰动的 11 用作参照，不能直接把它当作“没有输入变化”的零扰动对照。

### 5.3 数据管线里最容易影响结论的地方

[作者 ChangeDataset][augment]先随机裁剪，再联合翻转、转置、旋转和仿射变换，执行图像增强，按时相各自统计量归一化，最后按概率交换时相。主训练保持这个顺序。C 的辅助窗口从原始 RGB 和原始 Y 单独取，保持三份视图的其他因素相同。

- **LEVIR 等有大图的数据。** 训练 1–3 px 只需 262² 真实支持域，中央 256² 和偏移 256² 一并取出。只做同步翻转或 90° 旋转，先处理整个支持域，再在最终坐标内定义偏移。若做光照对照，在未标准化 RGB 上做，所有几何视图共享没有被干预的部分。
- **只有 256² 的数据。** 取中心 240² 与等尺寸偏移窗，四周原有 8 px 余量，主训练仍用 256²。240 能整除 16，四次两倍池化后再恢复尺寸，与跳连相容。248² 可作 256² 输出的评价区域，不能直接沿用作这条网络的输入。
- **时相与槽位。** 先明确移动原始 A 或 B，再按两期训练统计量各自归一化，三份视图共享同一次时相交换。正式验证禁用随机交换。另做完整交换顺序的诊断，判断效应跟随物理日期还是网络输入槽。[TFM][tfm]按顺序拼接两期特征，存在时相交换增强也不能推出输出严格对称。
- **模式与权重。** 主任务正常 `train()`。辅助三份图临时 `eval()`，禁止 Dropout、[DropPath][scam]及 BN 统计变化。两参照用 `no_grad()`，错位分支保留梯度。捕获 head6 在 sigmoid 前的输出，恢复原模式后与主损失一起反传。不要让正常训练模式的干净图直接充当确定性参照。
- **训练预算。** A2、256²、全批辅助、每四步一次时，C8 每步平均多 0.5 个整网前向，C9 多 0.75 个。计入主任务，平均前向卷积量约为 5.8431 与 6.8170 GMAC/对，另有受扰分支反向。二者推理都仍是 3.8954 卷积 GMAC/对。预热阶段没有附加开销。公平比较时分开报告真实部署成本和总训练成本。

## 6. 按什么顺序做实验

### 6.1 先复现，再决定是否投入训练

初始化遵循[作者入口][train]，A0 训练前必须加载 [small IAILD 文件][pre]。A2 在加载原模型后替换末级，再创建优化器和 EMA。它继承 524 个预训练状态项共 566,224 个已预训练参数，新轻量头单独初始化。第 4 节的 LEVIR 检测成品用于诊断。正式比较用本项目同协议训练的 checkpoint。

| 阶段 | 具体执行 | 这一步要做的决定 |
|---|---|---|
| 需求确认 | A0、A2 先按相同预算训练。两主集分别对 00、10、01、11 做 1–5 px 四向验证，保存各图 N01、N10、J 和 F1 | A2 若没有新增误报问题，继续做 C 需要有独立的真实部署需求 |
| 低成本筛选 | 从相同 A2 权重继续训练 C0、C1、C5、C8、C9，首轮 LEVIR-CD。统一 12,000 次额外更新，种子 36。再在 SYSU-CD 复核主要竞争组 | 先看普通单侧增强或一个参照是否已足够 |
| 机制消融 | 只对入围方法补做 C2–C4、C6、C7、C8d、C10–C12。对照同时匹配入选条件、方向、损失归一化及训练预算 | 揭示增益来自有效负样本、边缘选择、阈值、第二参照还是更多优化 |
| 正式结果 | 用 36、42、73 三个配对种子重训，固定方法后扩展 WHU-CD、CDD 和 S2Looking。对最佳结构补做 A0+C，单独验证 B 与 C 的组合 | 确定跨场景推广性、独立贡献和训练成本 |

[训练预设][config]中 LEVIR 用 445 对大图在线裁 256²，验证 64 对、测试 128 对。短训 900 轮、预热 45 轮，55 步/轮。SYSU 12,000 / 4,000 / 4,000，短训 33 轮、预热 2 轮，1,500 步/轮。各有 49,500 次基线更新。首轮 batch 8、AdamW，学习率 0.0005，权重衰减 0.0002，预热后余弦衰减。短训关闭 EMA。正式训练按作者完整预设，LEVIR 12,000 轮、SYSU 450 轮，EMA 每 8 步更新一次、衰减 0.9998。

建议附加训练统一从同一份验证最优权重重建优化器，初始学习率取 0.00005，600 步预热，余弦衰减至结束，每 1,000 步验证。C0 也完全相同。如此每个 12,000 步版本恰有 2,850 次辅助更新机会。不同损失先匹配梯度量级，再给相同的调参预算。筛选时以干净验证 F1 退化不超过 0.2 个百分点为条件，在满足条件的 checkpoint 中比较 1–3 px 验证集的 J 密度，同时报告固定终点结果。4–5 px、局部形变和正式测试集不参与调参。

### 6.2 能把不同解释分开的消融

| 编号 | 改动 | 判断依据 |
|---|---|---|
| C0 | 仅按同一步数继续训练，另加等训练时长版本 | 排除训练更久的收益 |
| C1 | 一期整数平移，只在可靠未变区做普通负类 BCE。另测以固定参考期 Y₀ 做整图监督 | 变化边界处标签存在坐标歧义，两个结果分开列 |
| C2 | 单期图像复制成两份，一侧做相同扰动，配全零标签 | 分析人工负对和真实双时相配对的差别。与 Attention-GAN 机制相近 |
| C3 | 与 C5 同位移、同格、同停止梯度、同 0.02 容差，改为绝对差正部 | 区分仅罚上升和双向一致性 |
| C4 | 同一批合格格内逐像素计算单向概率增量，四位置平均 | 格内聚合有无额外价值 |
| C5 | 原 noisy-OR 方案，0.02 概率容差、0.2 权重、强边 25% | 完整保留原始假设 |
| C6 | C5 的强边选择换成等量随机、全部合格格，另将两期梯度由 max 改成 min | 测高梯度先验和两期共同结构 |
| C7 | 位移为零，三份输入完全一致，确定性前向 | C5 的增量和 J 必为零。C9 若 m>0，近阈值背景仍受罚，需与 m=0 区分 |
| C8、C8d | 全安全背景、最大 logit，单参照分别取 00、11 | 第二参照带来的差异能否仅靠选对某一期坐标解释 |
| C9 | 固定其余条件，要求 00 与 11 均判负。分别取 m=0、0.2 | 检验严格新增事件与阈值前保护带 |
| C10 | 仍用最大概率差，固定 0.02 与自适应容差各一组。逐步从 C5 改聚合、去边缘限制、加干净负区、换阈值损失 | 避免把 C5→C9 的多项改动归功于单个环节 |
| C11 | 按 CFPM-RP 的思路，以受扰与干净 logit 正增量选择未变像素，做相对干净参照的 softplus 抑制 | 作为迁移到几何扰动的代理基线。未复现 EMA、定位头、原图保护与全部损失时不可命名为正式复现 |
| C12 | 对所有几何视图用同一 θ，正常主损失外仅在干净安全格做同样的近阈值惩罚 | 若收益与 C9 相同，主要来源可能是清洁图难负样本训练 |

C8、C8d 与 C9 有三个关键配平。第一，在同一批张量上三种方法都算出三个视图，只切换掩膜，再单独测 C8 真正省去一路后的时间。第二，对两个单参照各做一组按 C9 每图活跃数量等量随机下采样。第三，在相同掩膜上比较最大 logit 铰链、最差像素负类 BCE 和所有活跃像素负类 BCE。若三者相当，选实现更简单者。

为了验证几何解释，在相同位置做水平与垂直等幅平移，按 `|∇I·u|/(‖∇I‖+ε)` 分层，u 是单位位移方向。比值接近 1 表示位移横穿边缘，接近 0 表示沿边移动。只在预先定义的强边区域取这一指标。若观察不到跨边与沿边的稳定差异，就不要将强纹理现象写成建筑轮廓错位机制。

### 6.3 正式压力测试和真实场景

**整数位移。** 每一对原图都跑两个时相、四个方向、0–5 px。每个偏移共用干净图与真实余量。对于 1024² 原图，可沿两轴各取起点 `24+240j，j=0,1,2,3` 的 256² 窗口，每窗保留输出的 [8,248)²，拼成原图 [32,992)² 的 960² 公共区。与标准全幅清洁评测分表。[作者评估脚本][evalpy]的非重叠切片索引先沿纵轴走，复拼时按真实坐标写回。孤立 256² 切片只能使用内部有效窗口，另列其评价域。

**未见形变。** 训练只见整数平移，测试增加峰值 2、4 px、σ=55 px 的局部高斯位移和一侧 25%、50% 柔边阴影。将位移场先定义在整图上，然后按各窗读取。局部形变使用双线性图像采样、最近邻标签或显式有效域，安全区包含实际插值足迹。若做输出逆映射，整数平移可反向移动，空间变化的形变需实际求逆。评价区域只取所有视图真实有效域的交集。

**插值对照。** [Inglada 等的遥感配准分析][interp]讨论亚像素插值引入的平滑。沿同一轴对浮点图做两次半像素线性取样，分别取 +0.5 再 −0.5 与 +0.5 再 +0.5，两者在公共有效区都有 [¼,½,¼] 的平滑核，净偏移分别为 0 与 1。这样可把插值平滑和整像素错位的一部分影响分开。该实验不能取代局部形变测试。

**自然条件。** [S2Looking][s2]含 5,000 对侧视图像，3,500 / 500 / 1,000，论文报告配准误差不超过 8 px。侧视、遮挡、季节和建筑密度同时变化。用原生图像和官方二值标签独立评价，只有新增和拆除两份标签时取二者并集。[WHU 原始建筑数据][whu]给出约 1.6 px 几何校正精度及双期建筑标签。确认双期建筑掩膜与实际切片坐标一致后，可在两期均存在的建筑轮廓附近单独评价，以验证 Sobel 强边与真实未变建筑边缘的差异。主任务继续用[统一划分][eval]，额外建筑标签只作分层分析。

### 6.4 报什么指标才能支持结论

- **干净与受扰主结果。** 分别报告变化类 Precision、Recall、F1、IoU、OA 和 κ。按整套数据汇总混淆矩阵。主表在实验前明确输出坐标，固定未移动期 Y₀。另列匹配物理第一期、第二期的两张诊断表。
- **负区与新误报。** 同一真值安全区报告原始背景像素 FPR、格级 N01、N10、N11、J 每百万密度、受影响原图比例和最差图。对未变强边与其余背景分别给出分母。另报普通误报连通区域数，区分孤立噪声和连片告警。
- **真变化保护。** 边界 F1 用单像素内轮廓、2 px 欧氏距离容差。按真实 8 连通区域面积 1–64、65–256、257–1,024、>1,024 分桶，整幅原图先分桶再与有效区相交，报桶内变化像素召回。参考[分桶与边界指标实例][swin]，另列一对一 IoU≥0.5 的对象召回，与 [LEDGNet][led] 所用小目标检测口径区分。
- **阈值与成本。** 主表固定 0.5。另在干净验证集给每个模型找达到共同召回目标的阈值，冻结后用于所有扰动和测试集，报告实际召回差。若优势消失，改善主要来自阈值或校准。记录训练单步时间、总训练小时、峰值显存，推理按同设备 batch 1、256² 一对、预热 50 次后同步计时至少 300 次，报 P50、P95。
- **不确定性。** 报逐种子配对差。按原图重采样时，原图对应的全部切片、幅度、方向和模型读数共同进出。对只在少量场景发生的事件另做去掉最重一张原图的敏感性分析。

### 6.5 什么时候值得继续

我会用如下标准决定是否投入完整长训。相对最强单参照或普通负类对照，两个主集在 3 px 和未见形变上都降低双参照新增误报，目标相对下降约 15%，同时降低或保持绝对 FPR。干净 F1 回落不超过 0.2 个百分点，小目标像素召回回落不超过 0.5 个百分点。实际决策还要看原始事件数量、配对区间和同召回结果。这些是本项目先验取舍线，稀疏事件下不宜只比较百分比。

若 C8 与 C9 效果相当，保留 C8 省去第二个参照。若普通 BCE 达到相同结果，采用普通 BCE。若只有坐标切换造成的 F1 降幅、没有稳定的远处背景误报问题，把研究资源转到输出坐标与跨期对齐。若只在人工平移上有效，论文结论就限定在这种干扰下。

## 7. 已知局限

1. 本次实测使用一个公开 LEVIR-CD 权重、每幅原图单个窗口和单个方向。未做 A2 重训、C 系列优化、跨数据集测试或目标设备延迟测量。检查过的附加损失前向和反向验证了选点、梯度和模型状态恢复。
2. 真值安全区避开了许多靠近真实变化的困难像素。它适合测背景新增误报，不能回答所有边界问题。两个配准参照在同一数组格里观察的是相邻地面位置，J 是严格的操作定义，不能解释实际传感器误差的全部物理原因。
3. 文献核对覆盖变化检测、配准、未变区约束、多实例学习、单向一致性和错误翻转。检索时可继续跟踪 `counterfactual false-positive mining`、`misregistration robustness`、`geometric perturbation`、`negative flips`、`noisy-OR pooling` 及“遥感变化检测 未变边缘 配准误差 伪变化”。没有完全相同的检索结果不能证明方法首创。

## 附录 A　可接入 SChanger 的 PyTorch 训练代码

<details>
<summary>构造真实窗口，生成安全背景格，计算 C9 附加损失</summary>

输入为同一批原始 RGB 支持域及二值标签，浮点像素范围为 0–1，未按通道标准化。训练时 256² 输入用 262² 支持域，240² 输入用 256² 支持域。主网络需保留 [head6][forward]。A2 的末级实现见[专项研究附录 A](./SChanger-small局部变化像素数量与位置联合解码专项研究.md)。普通训练分支无须改成三输入模型。

```python
import torch
import torch.nn.functional as F

def window_pairs(a, b, y, side, dy, dx, means, stds, swap, move_a):
    # a, b: [B,3,H,W] 原 RGB 已除以 255，y: [B,H,W] 二值
    # means, stds: [2,3,1,1]，swap、move_a: [B] bool
    r, c = (a.size(-2)-side)//2, (a.size(-1)-side)//2
    def crop(x, u=0, v=0):
        return x[..., r+u:r+u+side, c+v:c+v+side]
    a0, b0 = crop(a), crop(b)
    a1, b1 = crop(a,dy,dx), crop(b,dy,dx)
    def ordered(x, z):
        x, z = (x-means[0])/stds[0], (z-means[1])/stds[1]
        s = swap[:,None,None,None]
        return torch.where(s,z,x), torch.where(s,x,z)
    m = move_a[:,None,None,None]
    clean = ordered(a0,b0)
    both = ordered(a1,b1)
    cross = ordered(torch.where(m,a1,a0),torch.where(m,b0,b1))
    return clean, both, cross, crop(y), a0, b0

def safe_mask(y, radius=3, border=4):
    u = F.max_pool2d(y[:,None].float(), 2*radius+1, 1, radius)
    ok = F.max_pool2d(u, 2, 2) == 0
    pad = border//2
    ok[:,:,:pad] = ok[:,:,-pad:] = False
    ok[:,:,:,:pad] = ok[:,:,:,-pad:] = False
    return ok

def edge_subset(a, b, safe):
    w = a.new_tensor([.299,.587,.114])[None,:,None,None]
    k = a.new_tensor([[-1.,0.,1.],[-2.,0.,2.],[-1.,0.,1.]])
    kernel = torch.stack([k,k.T])[:,None]
    def mag(x):
        h = (x*w).sum(1,keepdim=True)
        return F.conv2d(h,kernel,padding=1).norm(dim=1,keepdim=True)
    strength = F.max_pool2d(torch.maximum(mag(a),mag(b)),2,2)
    keep = torch.zeros_like(safe)
    for j in range(a.shape[0]):
        idx = safe[j].flatten().nonzero().flatten()
        order = strength[j].flatten()[idx].argsort(descending=True,stable=True)
        keep[j].view(-1)[idx[order[:(len(idx)+3)//4]]] = True
    return keep

def event_loss(clean, both, cross, keep, margin=.2):
    def peak(z):
        return F.max_pool2d(z.float(),2,2)
    with torch.no_grad():
        allowed = keep & (peak(clean) <= 0) & (peak(both) <= 0)
    a = peak(cross)
    excess = F.relu(a + margin)
    active = allowed & (a.detach() > -margin)
    new = allowed & (a.detach() > 0)
    loss = (allowed * excess).sum() / active.sum().clamp_min(1)
    return loss, new.sum(), active.sum()

def auxiliary(model, views):
    clean,both,cross,y,a,b = views
    keep = safe_mask(y)
    cache = {}
    def capture(module, args, out):
        cache["z"] = out
    def logits(pair):
        model(pair)
        return cache.pop("z")
    was_training = model.training
    model.eval()
    hook = model.head6.register_forward_hook(capture)
    try:
        with torch.no_grad():
            c, d = logits(clean), logits(both)
        t = logits(cross)
        return event_loss(c, d, t, keep)
    finally:
        hook.remove()
        model.train(was_training)
```

`keep` 默认取全部安全格。强边消融在构造 `keep` 后增加 `keep = edge_subset(a,b,keep)`。要做相同计算量的 C8、C8d，分别把 `event_loss(c,d,t,keep)` 改为 `event_loss(c,c,t,keep)`、`event_loss(d,d,t,keep)`。实际计时再省去另一个参照的前向。C5 原始损失用于同一头时，可以用下段计算。

```python
def c5_loss(clean, cross, keep):
    def risk(z):
        cells = F.pixel_unshuffle(z.float(),2)
        return -torch.expm1(-F.softplus(cells).sum(1,keepdim=True))
    rise = (risk(cross) - risk(clean.detach()) - .02).relu()
    return (rise * keep).sum() / keep.sum().clamp_min(1)
```

在[原作者训练循环][loop]中，正常计算[六路 BCE 和 Dice][loss]后、`scaler.scale(loss).backward()` 前加入下段。a、b、y 是为该批样本另行提取的真实支持域，`means,stds` 对应原时相统计量，形状为 [2,3,1,1]。主批与辅助批在同一设备。固定随机数发生器用于各对照复用相同偏移和增强计划。示例每批一个幅度及方向，每个样本独立决定移动哪个物理时相。预热步数取 600。

```python
if global_step >= warmup_steps and (global_step-warmup_steps) % 4 == 0:
    # rng = np.random.default_rng(seed) 在训练开始时创建一次
    d = int(rng.integers(1,4))
    dy,dx = ((0,d),(d,0),(0,-d),(-d,0))[int(rng.integers(4))]
    swap = torch.as_tensor(rng.random(len(a)) < .5, device=a.device)
    move_a = torch.as_tensor(rng.random(len(a)) < .5, device=a.device)
    views = window_pairs(a,b,y,side,dy,dx,means,stds,swap,move_a)
    with torch.autocast(device_type=a.device.type, enabled=False):
        aux, n_new, n_active = auxiliary(model, views)
    loss = loss + .05 * aux
```

**实现实测。** 用作者检测权重和第 4 节的第 7 对原图，在第二期窗口列偏移 −3 px、无时相交换的条件下，C9 选择了 1 个真正新增误报格，连同近阈值格共 2 个活跃格。损失约 0.18726，head6 融合权重的梯度范数约 2.557。另一个无活跃格的窗口损失为 0，反向数值有限。人工输入验证了两参照均停止梯度、任一参照阳性即排除、原训练模式恢复。该实验只做反向传播，没有执行参数更新。

</details>

## 附录 B　复现第 4 节的真实数据实验

<details>
<summary>生成同一冻结权重下的 640 组预测与原始窗口</summary>

在[作者代码仓库][repo]根目录下准备 `weights/schanger_small_levir.pth` 和 `val.zip`，按第 4.1 节链接获取。运行第一段会生成 NumPy 数据文件，第二段从中计算指标。预测数组按原图、视图、模型、行、列排列。视图按 00、1 px 的 10/01/11、3 px 的 10/01/11、5 px 的 10/01/11 排列。模型维依次为 A0 和 A1⁎。

```python
import json
import io
import zipfile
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


rng = np.random.default_rng(36)
p = np.empty((64,2,266,266,3), dtype=np.uint8)
gt = np.empty((64,266,266), dtype=bool)
out = np.lib.format.open_memmap("C6_logits.npy",mode="w+",dtype="float32",
                               shape=(64,10,2,256,256))

def read_image(d, n, y, x):
    with Image.open(io.BytesIO(z.read(f"{d}/val_{n}.png"))) as f:
        return np.array(f.convert("L" if d=="label" else "RGB").crop((x,y,x+266,y+266)))

def window(t, dy, dx):
    return t[:,5+dy:261+dy,5+dx:261+dx]

def forward(batch):
    a, b = zip(*batch)
    net((torch.stack(a),torch.stack(b)))
    v = cache["maps"][:,4:5] * net.head6[0].conv.weight[0,4,0,0]
    return torch.cat([cache["z"], cache["z"]-v],dim=1).numpy()

with torch.inference_mode():
    for i in range(64):
        y,x = rng.integers(0,759,size=2)
        p[i] = [read_image(d,i+1,y,x) for d in ("A","B")]
        gt[i] = read_image("label",i+1,y,x)!=0
        frames = []
        for j,d in enumerate(("A","B")):
            a = p[i,j].astype(np.float32)/255
            a = (a-np.array(norm[d]["means"],np.float32))/np.array(norm[d]["stds"],np.float32)
            frames.append(torch.from_numpy(a).permute(2,0,1))
        a,b = frames
        a0,b0 = window(a,0,0), window(b,0,0)
        views = [(a0,b0)]
        dy,dx = ((0,1),(1,0),(0,-1),(-1,0))[i%4]
        for d in (1,3,5):
            a1,b1 = window(a,d*dy,d*dx),window(b,d*dy,d*dx)
            views.extend([(a1,b0),(a0,b1),(a1,b1)])
        for j in range(0,10,2):
            out[i,j:j+2] = forward(views[j:j+2])
        if (i+1)%8==0 or i==0:
            out.flush()
            np.savez("C6_rgb.npz",p=p[:i+1],gt=gt[:i+1])
z.close()
```

</details>

<details>
<summary>按原图计算两种坐标的 F1、状态转移、不同选区命中和配对区间</summary>

每档先输出 A0，再输出 A1⁎。同一模型每三行依次为 10、01、11。grid 列依次为安全格总数、原始误报格、N01、N10、受扰误报格、J、原始强边上的 J、双位置强边上的 J。三项 F1 对应 00 的 Y₀ 分数、本视图对 Y₀ 和对 Y₁ 的分数。pixels 为新增像素总数与第 4.2 节三种分桶。original 的第一项是原选区新增数，随后每个缩放系数包含触发、命中、损失总和、命中格损失和，末四项是两个简化规则的触发与命中。

```python
import numpy as np
import torch
import torch.nn.functional as F

data=np.load("C6_rgb.npz")
images=torch.from_numpy(data["p"])
labels=torch.from_numpy(data["gt"])
scores=np.load("C6_logits.npy", mmap_mode="r")
torch.set_num_threads(1)

def blocks(x):
    a=x.reshape(*x.shape[:-2],128,2,128,2)
    return a.transpose(-3,-2).reshape(*x.shape[:-2],128,128,4)

def cf(z,y):
    a=z[8:-8,8:-8]>0
    return [int((a&y).sum()),int((a&~y).sum()),int((~a&y).sum())]

def sobel(rgb):
    g=rgb.float()@torch.tensor([.299,.587,.114])/255
    k=torch.tensor([[-1.,0.,1.],[-2.,0.,2.],[-1.,0.,1.]])
    return F.conv2d(g[:,None],torch.stack([k,k.T])[:,None],padding=1).norm(dim=1).amax(0)

def select(mask,s):
    ids=mask.flatten().nonzero().flatten()
    order=s.flatten()[ids].argsort(descending=True, stable=True)
    out=torch.zeros_like(mask)
    out.view(-1)[ids[order[:(len(ids)+3)//4]]]=True
    return out

def read_one(i):
    y=labels[i,5:261,5:261]
    def safe(r,b):
        d=F.max_pool2d(y.float()[None,None],2*r+1,1,r)[0,0].bool()
        mask=~blocks(d).any(-1)
        mask[:b]=mask[-b:]=False
        mask[:,:b]=mask[:,-b:]=False
        return mask,d
    g,near=safe(5,4)
    e=sobel(images[i])
    e0=blocks(e[5:261,5:261]).amax(-1)
    hi=select(g,e0)
    orig=select(safe(3,2)[0],e0)
    u=torch.from_numpy(scores[i].copy())
    q=blocks(u)
    h=q.amax(-1)>0
    dy,dx=((0,1),(1,0),(0,-1),(-1,0))[i%4]
    reports=[]
    for j,d in enumerate((1,3,5)):
        r,c=5+d*dy,5+d*dx
        yd=labels[i,r:r+256,c:c+256]
        both=select(g,torch.maximum(e0,blocks(e[r:r+256,c:c+256]).amax(-1)))
        for m in (0,1):
            a=h[0,m]
            b=h[3*j+3,m]
            for v in (1,2,3):
                ix=3*j+v
                z=h[ix,m]
                new=g&~a&z
                joint=new&~b
                flip=~y&(u[0,m]<=0)&(u[ix,m]>0)
                def count(mask):
                    return int(mask[8:-8,8:-8].sum())
                grid=[g.sum(),(a&g).sum(),new.sum(),(g&a&~z).sum(),(g&z).sum(),
                      joint.sum(),(hi&joint).sum(),(both&joint).sum()]
                row=[int(x) for x in grid]
                row+=cf(u[0,m],y[8:-8,8:-8])+cf(u[ix,m],y[8:-8,8:-8])
                row+=cf(u[ix,m],yd[8:-8,8:-8])
                row+=[count(flip),count(flip&yd),count(flip&~yd&near),count(flip&~near)]
                # 原 C5 只评 1、3 px，原边距与安全区不适用于 5 px
                if j<2 and v<3:
                    hit=orig&~a&z
                    l0=q[0,m][orig]
                    lx=q[ix,m][orig]
                    target=hit[orig]
                    row+=[int(hit.sum())]
                    for alpha in (0.5,1.,2.):
                        def risk(t):
                            return -torch.expm1(-F.softplus(alpha*t).sum(-1))
                        cost=F.relu(risk(lx)-risk(l0)-.02)
                        row+=[int((cost>0).sum()),int(((cost>0)&target).sum()),
                              cost.sum().item(),cost[target].sum().item()]
                    base=l0.amax(-1)
                    shifted=lx.amax(-1)
                    for active in (shifted.sigmoid()-base.sigmoid()>.02,
                                   (base<=0)&(shifted>-.2)):
                        row+=[int(active.sum()),int((active&target).sum())]
                else:
                    row+=[0]*17
                reports.append(row)
    return np.array(reports).reshape(3,2,3,-1)

def f1(x):
    return 200*x[0]/(x.sum()+x[0])

results=np.stack([read_one(i) for i in range(len(images))])
rng=np.random.default_rng(36)
ids=rng.integers(0,len(images),(5000,len(images)))
for j in range(3):
    print("px",2*j+1)
    for m in (0,1):
        rows=results[:,j,m].sum(0)
        for x in rows:
            print("grid",x[:8].astype(int),"F1",*[round(f1(x[a:a+3]),4) for a in (8,11,14)],
                  "pixels",x[17:21].astype(int))
        if j<2:
            print("original",rows[:2,21:].sum(0).round(4))
    paired=results[:,j,:,:2,5].sum(2)
    diff=paired[:,1]-paired[:,0]
    den=2*results[:,j,0,0,0]
    boot=1e6*diff[ids].sum(1)/den[ids].sum(1)
    print("sources",(paired>0).sum(0),"delta",1e6*diff.sum()/den.sum(),
          "interval",np.percentile(boot,[2.5,97.5]))
# C8、C8d、C9。按训练定义取全部半径 3、外边距 4 的安全格。
def active_counts(i):
    y=labels[i,5:261,5:261]
    dilated=F.max_pool2d(y[None,None].float(),7,1,3)[0,0].bool()
    safe=~blocks(dilated).any(-1)
    safe[:2]=safe[-2:]=False
    safe[:,:2]=safe[:,-2:]=False
    z=blocks(torch.from_numpy(scores[i].copy())).amax(-1)
    counts=np.zeros((2,3,2),int)
    for m in (0,1):
        c,d=z[0,m]<=0,z[6,m]<=0
        for j,gate in enumerate((c,d,c&d)):
            for ix in (4,5):
                for k,cut in enumerate((0,-.2)):
                    counts[m,j,k]+=int((safe&gate&(z[ix,m]>cut)).sum())
    return counts

print("C8, C8d, C9",sum(active_counts(i) for i in range(len(images))))
```

</details>

[sc]: https://arxiv.org/html/2503.20734
[cf]: https://www.mdpi.com/2072-4292/18/20/3605
[gan]: https://www.mdpi.com/2072-4292/18/14/2290
[csd]: https://www.mdpi.com/2072-4292/18/13/2074
[bsc]: https://www.mdpi.com/2073-8994/18/9/1428
[sare]: https://www.mdpi.com/2072-4292/18/20/3613
[aer]: https://www.mdpi.com/2072-4292/18/24/4358
[cargo]: https://www.mdpi.com/2072-4292/18/22/3912
[nr]: https://arxiv.org/html/2505.09939v1
[nrcode]: https://github.com/ShanZard/NRCD
[dif]: https://arxiv.org/html/2511.07935v1
[pair]: https://link.springer.com/article/10.1007/s44443-026-01524-6
[tgs]: https://www.ygxb.ac.cn/cn/article/doi/10.11834/jrs.20266196
[fida]: https://www.dqxxkx.cn/CN/abstract/article/1560-8999/73966
[shi]: https://doi.org/10.1080/01431161.2013.810353
[far]: https://dirk-farin.net/publications/data/Farin2005f.pdf
[mono]: https://arxiv.org/pdf/2105.00607#page=3
[one]: https://arxiv.org/pdf/2106.07075#page=2
[pct]: https://arxiv.org/pdf/2011.09161#page=3
[mma]: https://arxiv.org/pdf/1812.02637#page=3
[ima]: https://arxiv.org/pdf/2005.09147#page=8
[trades]: https://arxiv.org/pdf/1901.08573#page=4
[mil]: https://arxiv.org/pdf/1804.01146#page=2
[ckpt]: https://huggingface.co/Zy-Zhou/schanger/blob/main/schanger_small_levir.pth
[val]: https://huggingface.co/datasets/satellite-image-deep-learning/LEVIR-CD/tree/main
[norm]: https://github.com/zhouziyu-cn/SChanger/blob/main/evaluation/normalization/levir.json
[forward]: https://github.com/zhouziyu-cn/SChanger/blob/main/cd/SChanger.py#L463-L535
[build]: https://github.com/zhouziyu-cn/SChanger/blob/main/cd/SChanger.py#L362-L447
[augment]: https://github.com/zhouziyu-cn/SChanger/blob/main/train.py#L221-L284
[tfm]: https://github.com/zhouziyu-cn/SChanger/blob/main/cd/SChanger.py#L341-L356
[scam]: https://github.com/zhouziyu-cn/SChanger/blob/main/cd/SChanger.py#L173-L325
[train]: https://github.com/zhouziyu-cn/SChanger/blob/main/train.py#L578-L585
[pre]: https://huggingface.co/Zy-Zhou/schanger/blob/main/schanger_small_pretrain.pth
[config]: https://github.com/zhouziyu-cn/SChanger/blob/main/training_configs.json
[evalpy]: https://github.com/zhouziyu-cn/SChanger/blob/main/evaluation/evaluate.py#L126-L166
[interp]: https://www.jordiinglada.net/stok/hdr_inglada.pdf#page=117
[s2]: https://www.mdpi.com/2072-4292/13/24/5094
[whu]: https://gpcv.whu.edu.cn/data/building_dataset.html
[eval]: https://github.com/zhouziyu-cn/SChanger/blob/main/evaluation/README.md
[swin]: https://www.mdpi.com/1424-8220/26/20/6571
[led]: https://isprs-annals.copernicus.org/articles/XI-3-2026/133/2026/isprs-annals-XI-3-2026-133-2026.pdf#page=6
[loop]: https://github.com/zhouziyu-cn/SChanger/blob/main/train.py#L439-L488
[loss]: https://github.com/zhouziyu-cn/SChanger/blob/main/train.py#L319-L335
[repo]: https://github.com/zhouziyu-cn/SChanger
