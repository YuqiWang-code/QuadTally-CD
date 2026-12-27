# SChanger-small 末级纠错与数量、位置选择性蒸馏专项研究

2026 年 12 月 26 日 · 全监督双时相 RGB 二值变化检测 · 轻量化 · 训练前加载 IAILD 预训练权重

## 1. 选题判断

**原方案 B 有研究价值，单独把“教师改对才教”作为创新点，证据偏弱。建议保留 B 作为轻量解码器的训练方法，优先验证数量蒸馏。** 是否值得独立成文，取决于能否证明末级纠错提供了学生错误、普通边界权重和教师最终置信度都不能替代的信号。

[最初的方案 B](./SChanger-small源码解析与轻量化创新实验设计.md)问的是，完整的 SChanger-small 在最后一级改对了哪些格子，能否把这些修正教给删掉该级的学生。这里延续[第一个创新点中的 A2 四位置头](./SChanger-small局部变化像素数量与位置联合解码专项研究.md)作为学生。A2 可独立部署，B 只改变训练。两个贡献可以分别用实验判断。

### 1.1 最值得验证的假设

**教师的硬判断从错到对，与模仿教师的软分布是否有利，是两个问题。** 对每个 2×2 格子，先看去掉教师第五头后哪里会错，再看教师给出的更新方向能否降低当前学生相应的真值损失。用前一问定位教师贡献，用后一问筛选适合当前学生的监督。

**实测结果支持先做数量蒸馏。** 将同时含变化与未变化真值像素的 2×2 区域称为混合格。在 LEVIR-CD 验证集的 109,201 个混合格中，原规则选出 5,328 个数量纠正格和 2,196 个位置纠正格，两者仅重叠 51 格。把去掉第五项的教师输出当作代理学生时，数量项中有 1,066 格的蒸馏方向与相应真值方向冲突，占 20.0%。位置项仅 2 格冲突，但即便把完整教师的四个硬预测直接搬到所有位置纠正格，全图 F1 也只从 92.332 变为 92.335。

更强的约束来自简单对照。只判断教师期望数量相对学生的移动方向，已能找出 1,066 个冲突格中的 1,028 个。完整梯度筛选值得用来研究机制，实际选型必须和这个标量规则比较。

### 1.2 对创新性的具体判断

| 拟写成贡献的内容 | 判断 | 决定性证据 |
|---|---|---|
| 用原版网络教裁剪版，推理去掉教师 | 通用训练策略 | 变化检测已有多种轻量蒸馏方法 |
| 教师判对、边缘附近、师生分歧大才蒸馏 | 新意有限 | 选择性蒸馏和边缘蒸馏均有直接先例 |
| 只对教师某一步确实改对的样本蒸馏 | 和已有研究高度接近 | 目标检测已按回归前后相对真值的改善筛选，分割已比较同一教师不同阶段 |
| 固定同一教师、同一输入，只取消全分辨率双流末级输出，分开追踪变化数量和给定数量的位置修正 | 有明确的任务特异性 | 利用线性融合可一次前向获得配对读数，再通过同数量、同难度对照检验末级归因 |
| 干预筛选再结合当前学生的分项损失方向，识别哪些纠错值得迁移 | 最值得实证，但仍有撞题风险 | 两种条件各自都有先例。只有联合使用稳定胜过各自单用，而且软分布确有额外信息，才有较强的机制证据 |

**推荐的第一套网络**为完整 A0 教师加轻量 A2 学生。先在 A2 上比较普通全图蒸馏、原 B、同一批格子的真值监督和加入学生筛选的 B。暂不加入十六状态推理头。若连普通预测图绝对误差蒸馏都很难稳定超过，后续不宜围绕复杂选择规则扩张模型。

## 2. 有没有人做过

### 2.1 遥感变化检测的直接竞争方法

| 方法与出处 | 已经做过的事 | 对 B 的影响 |
|---|---|---|
| [CDKD，JSTARS 2024][cdkd] | 教师和轻量学生间利用变化与未变化区域及预测知识进行迁移 | 真值区域参与蒸馏已有先例。需与普通区域筛选比较 |
| [MTKD，JL1-CD，§IV-B/C、表 III][mtkd]及[Open-CD 代码][mtsrc]、[MBSD][mbsd]及[作者仓库][mbsrc] | MTKD 依据图像变化面积比例选教师，Open-CD 实现用 5% 和 20% 分界，MBSD 将变化比例不同的样本交给专门分支并做自蒸馏 | 按变化占比选样本或教师已有。B 在同一图像、同一位教师内比较每格去掉一项前后的效果。控制各 K 的入选量 |
| [LEDGNet，ISPRS Annals 2026，§2.4–2.5、表 3–4][led] | 以多层边缘特征、MSE 与梯度损失指导轻量模型。LEVIR-CD 加入 EDM 后全图 F1 从 91.35 到 91.41，小目标 F1 从 89.21 到 90.36，小目标召回从 91.50 降至 90.04 | 需要单列小目标召回。这里的 EDM 包含结构差异，小目标用对象级口径，不能把 1.15 点写成纯蒸馏带来的像素 F1 提升 |
| [EoCD，2026 预印本，式 3、表 6–7][eoc] | 冻结 HyRet-Change 教师，精简学生以预测图 MAE 蒸馏。表 6 中相同 30.32 M、6.46 G 的学生，LEVIR-CD F1 从 90.57 到 91.76。表 7 的 KL、MSE、MAE 分别为 90.43、91.21、91.76 | **全图 MAE 是必须做的强对照。** 只打过 KL 不够。这里取方法作为参照，文中参数量和训练来源与本项目不同 |
| [PairGuard-CD，2026，§3.4–3.6][pair] | 部分标注场景中分别恢复漏检、抑制误报，依据基础预测和监督形成纠错目标，推理保留纠错结构 | 两类错误分开处理已有先例。可在同一 A2 上用学生当前错误幅度筛选，构成无需教师干预的对照 |
| [FRD，TAES 2025][frd]、[BFD，TGRS 2025][bfd] | 公开摘要涉及双时相特征关系、像素或局部区域的结构蒸馏 | “利用局部结构”范围太宽。应明确转移的是每格变化像素数和给定数量的空间排列 |

上述数值均为各论文自己的实验。它们用于确定要击败哪些对照，不能直接作为同协议排名。

### 2.2 最接近 B 的先例来自哪些领域

| 方法 | 与 B 重叠的核心机制 | 仍有差别的地方 |
|---|---|---|
| [Sun 等，2020，§3.4 式 5][sun] | 教师回归后的框比回归前的提议框更接近真值，才让学生拟合该教师输出 | 这是“验证教师确实改善了结果再教”的直接先例。B 可利用同一融合头的加法结构，在局部标签的两个因素上分别判断 |
| [RDD，语义分割，§3.4 图 3、式 6–8][rdd] | 同一教师的主头和辅助头产生分歧，用它估计像素难度，后期还会引入师生分歧 | 主头和辅头的差异包含不同分类器的影响。B 保留所有其他项及偏置，能准确取消第五项，真值决定修正方向 |
| [MESS，ECCV 2022，式 3][mess] | 最深出口判对的像素用于指导较浅出口 | PFD 公式中的指示函数乘在真值 CE 上。B 保留全图真值损失，筛选额外 KL。两个方案应区分 |
| [TPRD，2026 预印本，图 3、表 V–VII][tprd] | 同一检测教师沿解码阶段跟踪同一查询。若较早结果的 IoU 和真类置信度更高，就恢复更好的框及真类信息并保留其他知识 | 已有阶段比较、真值校验和分解蒸馏。它会回退替换目标。B 用去掉末级的结果决定哪些因素可以教，目标仍来自完整教师 |
| [PLC-KD，MICCAI 2024，§2.2–2.4][plc]、[分歧引导分割蒸馏，2026，式 2][seg] | 真值检出教师假阳性、假阴性并校正，或按师生预测差异聚焦像素 | 教师最终正确、学生当前错误、师生分歧大三项都能解释一部分选择收益 |
| [Chen 等，NeurIPS 2017，式 4][tbound]、[TST，式 2][tst] | 教师根据师生相对真值误差决定是否追加监督，或寻找教师擅长而学生薄弱的数据 | 教师仅作为选点器时也可能有效。固定相同掩膜、移除软分布是一项关键实验 |

**最值得借鉴的是 TPRD 的负结果。** 在其表 V 的 Deformable DETR 对照里，基线为 41.9 AP，单独纠正正预测为 41.8，联合其他机制后的完整模型为 42.6。把教师输出改得更符合某个局部标准，不保证学生最终指标改善。

### 2.3 分解、排序及梯度处理的查重

- **分解 KL。** [DKD，CVPR 2022，式 5–7][dkd]将真类和其余类的判断与非真类内部的条件分布拆开。B 将 16 种掩膜按 K 分为五组，沿用概率链式法则。分组本身无首创性。
- **位置分布。** [CWD，ICCV 2021，式 3–4][cwd]在空间做 softmax，[LGAD，ECAI 2024，图 3、式 6–8][lgad]已将局部窗口的位置分布用于分割蒸馏。本方案 K=1 时与单通道 2×2 局部空间蒸馏同式。K=3 是对负分数作同样操作。K=2 才出现六个二元组合。
- **排序与置换。** [RankDistil][rank]、[Kendall 排序蒸馏][kend]已将相对次序纳入目标，[SLD][swap]已交换预测分数处理错误软标签。第 4 节使用置换来量化位置的贡献。仅有“交换分数”不足以单列贡献。
- **软标签与真值加权。** [Tang 等，§3.3–4][kdpt]分析了二分类梯度重加权，并保留真类置信度、均分其他类来分离知识来源。B 的五类数量和多类位置分布需要用同样思路排除自适应标签平滑。
- **梯度方向。** [SCOPE，2026，GCR][scope]和[DTO-KD，ICLR 2026][dto]已经处理真值与蒸馏梯度冲突。B 的具体研究价值在于能否用每格四个输出的解析梯度，判断“教师确实改对”后还剩多少不适合学生的信号。
- **尺度影响。** [Logit Standardization，CVPR 2024][standard]讨论教师与学生分数尺度不一致。这里第五头有较大的融合系数，删去它会改变预测尖锐程度。应同时报告不依赖正温度缩放的硬排序和依赖温度的概率选择。

### 2.4 “同一教师做干预”本身有没有新意

[DIITO，NAACL 2022，式 2–3][diito]已对内部表示实施交换干预并匹配对应输出。近期还有几类特别接近的跨领域预印本。

- [ECDD，§3.3–3.6][ec]比较证据存在、移除时的答案间隔。[SPIRA，§3.2–3.4][sp]比较带和不带前缀的预测，用真值对数概率的变化判断某条修正是否有用。
- [Not Every Cue Is Evidence，§3.3–3.4][ev]用高低归因区域的干预差别选择局部蒸馏证据。[ReVuE，§4.2–4.3][rev]对同一教师比较额外反馈有无带来的变化，重加权局部损失。
- [VAD，§3.2][v]、[PSCD，§2.2][ps]利用教师干预方向与师生差异的一致性。[RAVO，§3.3–3.4][ravo]同时验证额外信息、正常输入和退化信息下的表现。

这些方法覆盖了内部干预、同教师对比、按真值筛选和师生方向匹配。**本次公开资料中没有查到与整套 B 完全相同的全监督 RGB 变化检测实现。最可能成立的差异在于精确分离末级贡献，再按数量、位置各自的监督方向决定能否迁移。**

## 3. 把原方案 B 写成一个可复现的基线

### 3.1 教师究竟干预了什么

[SChanger 论文][sc]给出了双时相特征交互和多尺度输出结构。[源码中双流 forward][forward]先将五张预测图上采样到输入大小，沿通道拼接后交给 head6。small 的最后融合是线性的。记五张图为 m₁…m₅，融合权重为 w₁…w₅，偏置为 b。

```text
完整教师  t  = b + Σⱼ wⱼ mⱼ
第五项    v  = w₅ m₅
去项教师  t₀ = t − v
```

固定输入图像对、教师权重、前四张图和偏置。t₀ 等价于 head6 的第五输入通道补零。一个教师前向就能同时得到两个读数。教师必须使用 `eval()`，从 sigmoid **之前**取 t。第五头通过 Bi5 和 decoder5 读入深层特征与浅层跳连，去掉 v 取消了它们通过 m₅ 对最终预测的共同贡献。

这里能归因到**当前权重下第五项的直接输出贡献**。不能据此分开归因给 Bi5、decoder5 或 E1，更不能从 t₀ 推断独立重训学生会错在哪里。共享前四级也会在重训时改变。直接做残差回归还会遇到一个恒等式，`||(s−t₀)−(t−t₀)||² = ||s−t||²`。同一参考相消，给残差换名没有改变训练信号。

### 3.2 定义四个位置和两个判断

2×2 格与 D4 到 D5 的两倍上采样对应。四个位置按左上、右上、左下、右下编号。用 y 表示四个二值真值，K 表示变化像素数量。只在 1≤K≤3 的混合格计算 B，纯格没有给定 K 后的位置选择，整幅图始终保留主损失。

对任意四个 logits x，记 H(x) 为大于 0 的个数，M(x) 为真变化位置最小分数减未变化位置最大分数。M(x)>0 表示给定 K 时能按前 K 名准确还原 y。K 是格内变化像素数，与建筑实例数无关。另记 E(x) 为四个 sigmoid 概率之和。

用 [固定数量的条件伯努利分布][choose]描述四个位置。a 遍历 16 种二值掩膜，|a| 表示其中 1 的个数，默认温度为 1。

```text
Pₓ(a)      = exp(a·x) / Σ_b exp(b·x)
qₓ(k)      = Σ_{|a|=k} Pₓ(a)                  数量分布，5 类
rₓ(a | k)  = exp(a·x) / Σ_{|b|=k} exp(b·x)    条件位置分布，仅 |a|=k
μₓ(k)      = Σ_{|a|=k} rₓ(a | k) a             给定 k 时四个位置的边缘概率
```

H 是硬掩膜数量，E 是期望，`argmax q` 是最可能数量。三者可以互不相同。例如四个概率为 0.51、0.49、0.49、0.49 时，H=1，E=1.98，而最可能数量是 2。数量蒸馏目标和数量指标要分别定义。

### 3.3 原方案 B0

用 s 表示学生最终的四个 logits。每个混合格独立判断是否传数量、是否传位置，可同时入选。

```text
N = [H(t₀) ≠ K] 且 [H(t) = K] 且 [q_t(K) > q_t₀(K)]
P = [M(t₀) ≤ 0] 且 [M(t) > 0]

D_N = KL(q_t || q_s)
D_P = KL(r_t(· | K) || r_s(· | K))
L_B0 = L_学生主损失 + 0.1 mean_N(D_N) + 0.1 mean_P(D_P)
```

每项按当前批次该项实际入选格数求均值。该项无人入选时取 0。位置门只看排序，数量门还要求真实 K 的概率增加。教师改善的位置排序可以伴随真实排列概率下降。例如 K=1、真值在左上角，分数从 `[1,1.01,−10,−10]` 变为 `[0.01,0,0,0]`，第一名被改对，真实条件概率却从约 0.497 降至 0.252。第 4 节量化这类情况的真实频率。

**为什么不能把两项 KL 直接称为新的分布蒸馏？** 在教师和 A2 学生的独立伯努利设定中，

```text
KL(P_t || P_s)
= KL(q_t || q_s) + Σ_k q_t(k) KL(r_t(·|k) || r_s(·|k))
= Σ_i KL(Bernoulli(sigmoid(tᵢ)) || Bernoulli(sigmoid(sᵢ)))
```

若在同一批格子上把五种 k 都传过去并按教师的 q 加权，就回到了四个像素 KL 之和。B0 真正改变了三件事，分别是两项用不同事件选点、位置只取真实 K、每项独立平均。给某个难以出现的 K 很大的相对权重，既可能把稀有细节教给学生，也可能放大置信度不足的教师判断。必须验证哪一种占主导。

## 4. 真实 LEVIR-CD 验证集实验

### 4.1 数据与读数

使用[作者 small 的 LEVIR-CD 检测权重][ckpt]和[公开验证集][val]，64 对 1024² 原图按行优先切为 1,024 对 256² 非重叠切片。两期分别用[训练集归一化统计量][norm]，CPU FP32、channels_last、batch 2、无 TTA。每对图只运行一次完整教师。按图块保存混合格中四个真值、完整分数及五项融合贡献，所有格另外累计每项硬预测的对错。后续概率和梯度诊断用 FP64 计算。

前篇全图变化类 F1 为 t₀ 的 92.332 与 t 的 92.388。两者只差 0.056 个百分点。下面追踪这一小净差背后的纠正与反向错误。

### 4.2 末级到底改对和改错了多少

总计 16,777,216 格，混合格 109,201 个，占 0.651%。记从 t₀ 到 t 的变化为恢复第五项。像素“改对”与“改错”分别按真值逐像素计算。一个格子内可以同时发生两种方向的翻转。

| 真值变化数 K | 改对像素 | 改错像素 | 净减少错误 |
|---|---:|---:|---:|
| 0 | 9,409 | 7,689 | +1,720 |
| 1 | 3,015 | 1,725 | +1,290 |
| 2 | 5,420 | 2,659 | +2,761 |
| 3 | 2,424 | 1,929 | +495 |
| 4 | 5,124 | 7,598 | −2,474 |
| **合计** | **25,392** | **21,600** | **+3,792** |

末级在混合格净减少 4,546 个错误，却在全变化格净增加 2,474 个漏检。若只做整图模仿，学生会同时接触这两类信号。需要在纯变化区单报漏检，防止改善边缘时削弱目标内部。

数量与排序在混合格内按整格判定。表中“数量改对”只要求 H 从错误变为正确，N 再要求完整教师 q_t(K) 上升。排序从错到对即 P。

| K | 混合格数 | 数量改对 | 数量改错 | 数量入选 N | 位置改对 P | 位置改错 |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 32,051 | 1,404 | 1,039 | 1,403 | 570 | 477 |
| 2 | 47,281 | 2,659 | 1,411 | 2,527 | 1,054 | 709 |
| 3 | 29,869 | 1,399 | 1,084 | 1,398 | 572 | 465 |
| **合计** | **109,201** | **5,462** | **3,534** | **5,328** | **2,196** | **1,651** |

N 占混合格 4.88%，P 占 2.01%。两者交集仅 51 格，并集 7,473 格，占混合格 6.84%、所有格子的 0.0445%。若强行要求数量与排序同时从错到对，并且真实数量概率上升，将只剩这 51 格。**两项应该分开选择、分开归一化。**

| 集合 | 含入选格的切片 / 1,024 | 含入选格的原图 / 64 | 按顺序每 8 块成批，有入选格的批次 / 128 | 每批入选格中位数 |
|---|---:|---:|---:|---:|
| 数量 N | 379 | 52 | 93 | 12.5 |
| 位置 P | 348 | 52 | 91 | 7 |
| 任一事件 | 407 | 55 | 98 | 21 |

此处从图号 1 到 64 顺序排列，每幅图内行优先。分批只为估计信号的聚集程度，实际前向 batch 仍为 2。随机裁剪并打乱后的训练批次需单独统计。

### 4.3 数量判对了，软标签也更接近真值吗

**数量事件。** 5,328 个 N 格里，完整教师在 5,085 格把四个位置全部判对。q_t(K) 的中位数从 0.361 提升至 0.526。只有 4,528 格的真实 K 也是概率最高的 K，800 格仍不一致。按期望数量与 K 的距离判断，3,253 格变近，另外 2,075 格没有变近。

**位置事件。** 2,196 个 P 格里，2,192 格的真实条件排列概率上升，只有 4 格没有上升。可是完整教师只有 55 格也判对数量。真实 K 的概率中位数由 0.244 降到 0.0102，1,600 格的 q_t(K) 低于 0.1。这里最强的信号是“如果已知数量，谁排在前面”。它支持单独做条件位置蒸馏，也解释了把完整硬掩膜照搬过去效果有限。

一个真实例子来自 `val_2.png` 按行优先从 1 开始的第 9 块，左上、右上、左下、右下的真值为 `[0,1,0,1]`，K=2。

| 状态 | 四个 logits | H | q(2) | E |
|---|---|---:|---:|---:|
| 去掉第五项 | −0.777，0.086，−0.868，−0.029 | 1 | 0.359 | 1.625 |
| 完整教师 | −2.923，1.056，−3.221，0.517 | 2 | 0.462 | 1.458 |

恢复第五项后，右下角跨过阈值，整张四像素掩膜都正确，真实数量概率也增加。但两处负类的分数同时大幅降低，期望数量反而离 2 更远。若把去项读数当作当前学生，数量 KL 在四个输出上的梯度约为 `[0.051,0.030,0.051,0.034]`，数量真值负对数似然梯度为 `[−0.057,−0.137,−0.050,−0.131]`。两个下降方向逐位置相反。这解释了第 5 节为什么还要考虑学生。

### 4.4 固定一组分数，只交换谁排在前面

每个格子的四个分数可以拆成排好序的四个数值和把它们放回像素的编号。记 `R(a,b)` 为取 a 的四个数值，按 b 的大小次序分配到四个位置。若 a、b 都换成原始教师或去项教师，可以做一个 2×2 的交叉实验。

数值排列不会改变 H、E 和全部五个 q(k)，但会改变真变化位置拿到的分数，因而可能改变条件位置似然和像素 F1。这里所有版本的评价区域都固定为真实混合格。

| 数值来自 | 次序来自 | 预测正像素数 | TP | 混合格 F1 | 条件位置 NLL ↓ |
|---|---|---:|---:|---:|---:|
| t₀ | t₀ | 219,146 | 143,388 | 65.870 | 0.9895 |
| t₀ | t | 219,146 | 143,429 | 65.889 | 0.9890 |
| t | t₀ | 215,370 | 143,720 | 66.600 | 0.4630 |
| t | t | 215,370 | 143,773 | 66.625 | 0.4578 |

在原有次序上换成完整教师的数值，混合格 F1 增加约 0.730 个百分点。再恢复完整排序，只额外增加约 0.025 个百分点。反过来先换排序，增量约 0.019。两种顺序都指向数量和分值变化占主导。t₀ 的一个混合格内有并列分数，重排时用原位置编号稳定打破并列。

按真实排列计算的条件对数概率差还能直接拆开。因为 t 和 R(t,t₀) 的分母相同，`log r_t(y|K) − log r_R(t,t₀)(y|K) = y·[t−R(t,t₀)]`。这一差值度量保留完整教师四个数值后，重新排序单独给真排列增加了多少证据。其余的概率变化来自数值本身，包括间距、尺度的变化。

### 4.5 教师与学生的梯度会相互抵消吗

这里将 s 暂设为 t₀。它代表共享教师前四级、第五路补零的冻结读数。用第 5.1 节的公式计算数量与位置两个软目标分别对各自硬目标的内积。再改变代理分数，观察结论对学生状态是否敏感。

| 选中因素 | 原规则选中 | 与对应真值梯度负内积 | 负内积格占该项梯度平方和 | 同时符合第 5.2 节条件 |
|---|---:|---:|---:|---:|
| 数量 N | 5,328 | 1,066，20.01% | 5.78% | 4,262 |
| 位置 P | 2,196 | 2，0.09% | 0.00037% | 2,192 |

1,066 个冲突格里，教师的真实数量概率均上升，期望与 K 的距离却都变大。约五分之一的冲突格只占约 5.78% 的数量梯度平方和。直接删去它们未必能带来同等比例的精度增益。位置项的冲突极少，继续在位置梯度上增加筛选复杂度的理由较弱。

可构造一个更便宜的数量门。保留原 N 和 `q_t(K)>q_s(K)`，再要求 `[E(t)−E(s)]·[K−E(s)]>0`。它判断从学生期望指向教师期望的初始方向是否朝向真值，并不要求教师落点更近。s=t₀ 时，4,052 格通过这个门。它剔除了 1,028 / 1,066 个负内积格，也误删 248 个正内积格，漏过 38 个负内积格。

| 代理学生 s | 数量门 N₁ | 简单期望方向门 | 两种数量门同时通过 | 位置门 P₁ |
|---|---:|---:|---:|---:|
| 0.5 t₀ | 3,449 | 3,360 | 3,360 | 2,192 |
| t₀ | 4,262 | 4,052 | 4,014 | 2,192 |
| 2 t₀ | 4,777 | 4,432 | 4,416 | 2,168 |
| (t₀+t)/2 | 4,426 | 3,648 | 3,632 | 2,192 |

前三行硬预测和排序完全一样。早期学生置信度和后期学生置信度不同，入选密度可能随之变化。最后一行是分数插值，用于观察接近教师的情形，不能当成真实训练轨迹。

### 4.6 如果只修入选格，全图能提高多少

固定入选格以外的所有预测，起点为前篇 A1 的全图 TP、FP、FN，即 2,612,779、230,482、203,489。入选格内分别直接复制完整教师二值掩膜、全部改为真值。后者给出了**只允许修改这批格子**时的 F1 上限。两种情景都依赖真值来挑格，均为诊断。

| 可改变的范围 | 格子数 | 复制完整教师后的全图 F1 | 该处全部正确的全图 F1 | 后者较起点最多提高 |
|---|---:|---:|---:|---:|
| N | 5,328 | 92.430 | 92.439 | 0.107 |
| P | 2,196 | 92.335 | 92.399 | 0.067 |
| N 或 P | 7,473 | 92.432 | 92.505 | 0.173 |
| N₁，代理学生取 t₀ | 4,262 | 92.408 | 92.416 | 0.084 |
| N₁ 或 P₁，同上 | 6,407 | 92.410 | 92.482 | 0.150 |

这组数据限制了原命题的预期。尽管 N 与 P 互补，直接复制两组完整教师预测只比单独复制 N 多约 0.002 个全图 F1 百分点。N₁ 还会舍弃一部分硬标签已被改对的区域。支持 B1 的关键实验应比较真实学生的学习结果，尤其要看**未入选区域是否也受益**。

再把 N 放宽到“数量绝对误差减少且真实 K 概率上升”，共选 5,738 格，复制教师为 92.438，真值上限 92.454。多出 410 格，只增加约 0.014 点局部修复上限。首轮保留原条件。上述上限约束固定输出上的局部替换。重训会在训练集选点，改变共享权重及测试图上其他位置的预测，所以它不限制重训学生的最终 F1。

## 5. 怎样让蒸馏更适合当前学生

### 5.1 从四个输出直接算方向

优先用独立四位置的 A2。令 `p_s=sigmoid(s)`，把每项蒸馏损失与同一因素的硬真值负对数似然配对。对四个 s 求导，有

```text
数量软监督 D_N            d_N = Σ_k (q_s(k) − q_t(k)) μ_s(k)
数量真值 −log q_s(K)      h_N = p_s − μ_s(K)
位置软监督 D_P            d_P = μ_s(K) − μ_t(K)
位置真值 −log r_s(y | K)  h_P = μ_s(K) − y
```

推导只需对每个 k 的 `log Σ exp(a·s)` 求导，结果为 μ_s(k)。对所有状态的相同表达式求导，结果为 p_s。两种硬监督梯度相加恰好是逐像素 BCE 的 `p_s−y`。它们并非两套独立的新标签。

设学生 logit 沿蒸馏负梯度试走一小步 `s′=s−ηd`。对应硬损失的一阶变化为 `−η h·d`。因此正内积表示在这四个输出上有局部下降方向，负内积表示与这个硬目标冲突。该推导可以在一次前向内完成。无需额外调用 backward 提取整网梯度。

**哪些信息真的会传到学生？**

- 对位置，四个 d_P 之和恒为零，公共偏移无法通过位置项学习。对固定 K，学生看到的教师信息完全由四个条件边缘 μ_t(K) 决定。两个教师即便六种 K=2 组合概率不同，只要四个边缘相同，对 A2 的位置梯度就相同。不能把对高阶相关性的完整传递写成贡献。
- 对数量，四个 d_N 之和是 E(s)−E(t)。它通常还有零和分量，允许改变位置间相对分数。把一个损失叫数量损失并不保证梯度只改变数量。
- 若强制把 d_N 投影到四个位置共同移动的方向，梯度变成 `(E(s)−E(t))/4`，每个位置相同。此时完整的五类教师分布只通过期望起作用。在 A2 上，可用 `a=mean(s)`、`z=a+stopgrad(s−a)`、对四个 z 求和的 BCE 并令每个软标签都为 `E(t)/4` 得到同样一阶梯度。这是有力的低成本反证。

### 5.2 推荐版本 B1

在 B0 的同一 N、P 掩膜上加两条约束。教师要比**学生当前**对真实类别或排列给出更高的概率，并且传递它的分布会沿对应硬目标的下降方向更新。对排序分支补上概率相对去项教师提高的条件。

```text
N₁ = N 且 q_t(K) > q_s(K) 且 d_N·h_N > 0
P₁ = P 且 r_t(y|K) > r_t₀(y|K) 且 r_t(y|K) > r_s(y|K) 且 d_P·h_P > 0
L_B1 = L_学生主损失 + λ_N mean_N₁(D_N) + λ_P mean_P₁(D_P)
```

选择过程全部停止梯度。若学生后来超过教师，该格的额外项可以退出。原始真值监督在所有像素上保留。预热完成前只训练学生主损失，之后主实验令 λ_N=λ_P=0.1。B0 对照用同样的启用时间。位置只作为分开的实验分支，**第一轮主候选令 λ_P=0**，在验证结果支持时再保留两项。

这个筛选只约束各自的四维输出方向。共享参数、其他格子、Dice、辅助头和 AdamW 都可能改变整网实际更新。若两个因素同时入选，分别同向也不保证与另一项同向。最终还要看训练过程和独立测试。

### 5.3 网络如何落地

| 部位 | 结构和形状，省略 batch | 训练中的作用 |
|---|---|---|
| A0 教师 | 原始 small，通道表 [8,16,32,40,48,48]，保留完整 Bi1–5、D1–5、head1–6 | 先加载 IAILD 并在目标集训练。取验证最优权重冻结，输出 t、t₀，各 1×256×256 |
| A2 主干 | 保留两期共享的编码器、Bi1–4、D1–4、head1–4、head6。每期 E1 为 16×256²，D4 为 16×128² | 独立从同一 IAILD 预训练文件起步。保留双流设置，删除 Bi5、decoder5、head5 |
| A2 浅层路径 | 两期 E1 绝对差经过 16→4 的 1×1 卷积，再 PixelUnshuffle(2) 得 16×128² | 将浅层空间线索放入半分辨率 |
| A2 融合 | 拼接两期 D4 的绝对差、均值和浅层路径共 48 通道，1×1 压到 16，3×3 深度卷积，两层各接 BN、SiLU | 1×1 输出 4 通道，PixelShuffle(2) 得 m₅，新末层权重和偏置从零开始 |
| 最终预测 | m₁…m₄ 上采样后与 m₅ 拼接，head6 输出 s，1×256² | 六路原损失全部保留。只在最终 s 上计算 B，训练返回 [s,m₁,…,m₅] |
| 蒸馏模块 | 取真实混合格，四个分数生成 16 种状态及五组条件分布，无可训练参数 | 计算 B0 或 B1，评测和导出时整段删除 |

```mermaid
flowchart TB
    X["同一份增强后的 RGB 图像对"] --> T["冻结 A0 教师"]
    X --> S["可训练 A2 学生"]
    T --> F["head6 融合前五张图和融合后 t"]
    F --> C["t₀ = t − w₅m₅"]
    F --> Q["完整教师数量与条件位置分布"]
    C --> M["教师纠错事件 N、P"]
    Q --> M
    Y["0/1 真值及每格 K"] --> M
    S --> U["最终 s 和五路辅助预测"]
    U --> H["六路 BCE + Dice"]
    Y --> H
    U --> G["比较学生真值概率及局部更新方向"]
    M --> G
    Q --> G
    G --> D["选中格的数量 KL 或条件位置 KL"]
    H --> L["学生总损失"]
    D --> L
```

A0 约 607,305 参数、5.3584 卷积 GMAC/对。A2 约 593,076 参数、3.8954 卷积 GMAC/对。B0 与 B1 部署完全沿用 A2。与 A0 相比，参数约减 2.34%，卷积计算约减 27.30%。**轻量化收益属于结构 A2，B 的目标是在相同推理成本下找回精度。** 蒸馏启用时额外运行一次冻结 A0，师生前向合计约 9.2538 卷积 GMAC/对，另算学生反传和分布运算。训练速度及峰值显存需要实测。

学生头代码见[数量与位置专项附录 A](./SChanger-small局部变化像素数量与位置联合解码专项研究.md)。首轮保持四位置头结构固定。另用直接删末级的 A1 重复最佳训练方法，便于识别改进是否只依赖新头。若换到带数量势的 A5，q_s 需包含数量偏置。求 h_N 时要将独立模型的 sigmoid(s) 换成 A5 的真实边缘概率，另计偏置方向的梯度。

## 6. 实验怎么做，什么结果才算支持创新

### 6.1 先确认有足够的训练信号

第 4 节统计的是验证图，选择器使用真值。正式训练只在训练图上生成这些事件。教师和学生看同一次裁剪、旋转、翻转、颜色变换、时相交换和归一化的最终张量。不要将原图教师分数简单裁切来替代在线教师，双线性上采样和裁剪边界都改变局部排序。

从第一轮开始按数据集和 K 保存事件总数、每个 batch 的中位数与空批比例。预热后再记录 `N → 教师优于学生 → 方向一致` 和 P 的相应漏斗。额外记录选择前后数量 KL 的梯度平方范数、负内积格占梯度平方和的比例。门控挡住很多格但几乎没挡住梯度时，数量上的显著差异未必产生性能差异。

若按每批入选数归一化，1 个格子与 100 个格子的总权重相同。若位置门常为空或单格主导，固定同一批次顺序比较两种归一化，原方案按选中数平均，另一组用固定分母 `max(1,训练预热后首轮每批平均入选数)`。只在出现明显波动时加入这组实验。

### 6.2 第一批实验先把因果问题拆开

先在 LEVIR-CD 短训。教师从头到尾复用同一个 A0 权重，A2 各组从相同预训练与新头初值分别训练。A0 是冻结参考，S0 是判断蒸馏有效性的直接基线。

| 编号 | 同一 A2 上的额外损失 | 要回答的问题 |
|---|---|---|
| S0 | 无，原六路真值 | A2 本身能做到什么水平 |
| S1 | 全图最终概率 MAE，即两张 sigmoid 图逐像素绝对差的平均 | 最简单的强基线能否解决问题 |
| S2 | 全图逐像素二分类 KL，温度 1 | 普通软标签能否解决问题 |
| S3 | 只在真实混合格做四像素 KL | 聚焦边界是否已足够 |
| S4 | B0，仅数量 N | 原教师纠错选择有没有价值 |
| S5 | B1，仅数量 N₁ | 当前学生方向筛选有无额外贡献 |
| S5a | 第 4.5 节的简单期望方向门，仍使用相同数量 KL | 四维梯度内积能否超过只比较数量期望的版本 |
| S6 | 与 S5 相同的选择规则和时机，换成 −log q_s(K) | 教师软分布有无超出真值重加权的价值 |

主实验按第 5 节的 λ 开始。S1、S2 先取 0.1，S3 将四个像素 KL 求和后按格平均，也取 0.1。四像素求和与求平均相差 4 倍，全图与选中格的梯度量级也不同。对最强普通方法和 B 各做一轮同预算的权重选择，例如 0.03、0.1、0.3。还应在同一初始学生上用同一段批次记录加权附加损失相对主损失的梯度范数，补做量级匹配对照。

**如何做到真正的“同一批位置”？** N、P 只依赖教师和输入，在相同增强下固定。N₁、P₁ 还依赖学生，S5 与 S6 各自训练会使掩膜逐渐不同。先做 B0 对固定 N 的真值对照，再在 S5 保存每次增强后样本对应的入选格索引，S6 按相同加载顺序、相同增强参数重放这些索引。双组分别在线选点的结果单列，前者隔离目标差异，后者衡量完整算法。只比较少量批次时，可在同一个学生 checkpoint 和批次上直接并列统计两种梯度。

### 6.3 入围后重点做四组反证

**第一组，教师末级干预到底贡献了什么。** 固定相同数量 KL，把“教师最终数量正确”作为候选池。对照 A 只从教师一直正确的格子里随机抽，对照 B 选师生分歧最大的，对照 C 按第五项绝对值选，对照 D 只用教师与当前学生的优势和同向性。另做教师去掉第四项 `t−w₄m₄` 的事件对照。分别比较自然入选量和等量匹配。按 K、学生当前数量对错、完整教师 q_t(K) 分箱，在各组共同有样本的层内取相同数目。每层取较小一方的可用数量，报告被排除比例。缺少交集时，不能声称已消除难度差异。

**第二组，筛选究竟需要哪一步。** 在 N 内分别只比较教师与学生真实数量概率、只看内积、两者同时用。再与仅在 `argmax q_t=K`、仅在 E(t) 离 K 更近的简单规则比较。增加 `不看 t₀、仅按师生关系筛选` 与 `看 t₀、只用 N` 的交叉实验，形成有无教师干预、有无学生筛选的 2×2 比较。若两种筛选叠加后仅减少计算、精度不变，不能据此写成纠错能力提升。

**第三组，教师分布的其他类别是否真有用。** 同一 N₁ 上比较原 q_t、真值独热、保留 q_t(K) 后将其余概率均分到四类、只保留期望的公共梯度，以及相同格上的普通像素 KL。位置用对应的 r_t 和 4、6、4 个有效状态，均分时只分给其余有效状态。若均分其余类效果相同，主要信号可能是真类置信度。若仅均值足够，数量支路就采用更简洁的形式。

**第四组，位置分支能否独立贡献。** 固定最佳数量训练，分别补 P、P₁ 和局部空间 KL。K=1、3 分别用 `softmax(s)`、`softmax(−s)` 作等价基线。K=2 用正、负两个空间 KL 的平均与六组合 KL 比较。每种方案同时报告未经 q_t(K) 加权及按 q_t(K) 加权的结果。另做仅位置、不传数量的组。仅当位置额外提高给定 K 的定位正确率，且至少一个实际观测指标如边界 F1、小目标召回有收益时保留它。

### 6.4 预训练、数据、步数和资源

| 项目 | 采用的设置 |
|---|---|
| 初始化 | 教师 A0 和每次新学生训练都先加载 [small IAILD 预训练文件][pre]，遵循[作者初始化入口][train]。先载入原版，再替换学生末级、创建优化器与 EMA。A2 保留 524 项预训练状态、566,224 个已预训练参数。教师在相同目标训练集完成全监督训练，按验证 F1 选 best.pth。学生直接从 IAILD 初始化 |
| LEVIR-CD | 445 对训练原图在线裁 256²，64 对验证原图 1,024 块。128 对测试原图 2,048 块。短训 900 轮，55 步/轮，预热 45 轮，每 50 轮验证 |
| SYSU-CD | 12,000 / 4,000 / 4,000 对。短训 33 轮，1,500 步/轮，预热 2 轮，每 3 轮验证 |
| 训练 | [作者配置][config]为基础，batch 8，AdamW，初始学习率 0.0005，权重衰减 0.0002，预热后余弦衰减。短训统一关 EMA，种子 36。正式训练恢复作者预设，EMA 每 8 步更新一次，衰减 0.9998，LEVIR 12,000 轮，SYSU 450 轮，配对种子 36、42、73 |
| 迁移 | 在 SYSU 复验关键组后，将固定方法扩展到 [WHU-CD 的 HANet 划分][eval]及 CDD，另换 A1 学生。各数据集使用各自教师。若要主张方法跨架构有效，至少再选一个具有可拆分多尺度输出并加载预训练权重的模型 |
| 评估 | 验证集选择结构和权重，像素概率固定大于 0.5 为变化。各模型在验证集分别调全局阈值的结果另列。固定方案后使用独立测试集。教师、学生各自评测，部署只运行学生 |

两个主集每组短训均为 49,500 步。LEVIR 一个新教师模型加八组学生实验合计 445,500 步，有同协议现成教师时仅需 396,000 步学生更新。算力有限时，先跑 S0、S1、S4、S5、S5a 和固定掩膜的 S6，保留重要反证。正式实验报告教师训练一次的总时间、每个学生增量耗时、峰值显存和同训练时长的 S0。仅参数量接近不能说明训练开销接近。

### 6.5 如何判断是否继续做

- **主结果。** 汇总全图变化类 Precision、Recall、F1、IoU，另报 OA 和 κ。对最强普通方法给出逐种子配对差值。LEVIR 按原图成对重采样，重新汇总混淆矩阵计算 F1 差的 95% 区间。图像抽样区间和种子波动分别报告。
- **机制结果。** 所有模型在同一个由真值定义的混合格集合评价，分别报告 K=1、2、3 的 H 绝对误差、数量 NLL、给定 K 的排序正确率、条件位置 NLL。再看纯背景 FPR、纯变化 FNR 和 2 px 容差边界 F1。模型间不能仅比较各自选择的子集。
- **真实小目标。** 在拼回原图上按 8 连通真值区域面积分 1–64、65–256、257–1,024、>1,024 像素报告像素召回。复用 LEDGNet 的对象级对照时另列 IoU 匹配与面积定义。混合格多不意味着小建筑多。
- **部署结果。** A2 和 A2+B 导出相同推理图，以同设备 batch 1、单对 256²，预热 50 次，交错计时至少 300 次并同步 GPU，列 P50、P95 和峰值显存。轻量目标沿用前篇，相对 A0 的 P50 下降至少 15%，两主集各自 F1 平均下降不超过 0.3 个百分点。

**项目取舍。** 我会把“相对最强普通蒸馏平均提高约 0.2 个 F1 百分点、两主集同方向、数量误差同步下降”作为继续投入的参考线，结合种子波动与配对区间判断。这个投入标准高于第 4.6 节冻结读数的局部修补空间，要求方法能推广到未入选区域。固定同一教师在测试集离线生成 N、P 诊断分区，比较学生在入选区与其余区的 ΔTP、ΔFP、ΔFN，不能将分区 F1 的差直接相加。若同掩膜真值监督持平，结论归于教师选点。若只看学生就足够，去掉教师。若仅 A2 本身有优势，将 B 保留为消融。若 B 跨学生、跨数据集都能超过同预算简单方法，再考虑独立训练方法论文。

## 7. 已知局限

- 完整实测只覆盖作者的 LEVIR-CD 教师。用 t₀ 模拟学生时，两者共享了所有前四级特征。这种代理能暴露公式冲突，却不能预测独立重训 A2 的冲突率。验证集已参与方案设计，正式比较必须使用锁定的测试集。
- 目前有真实教师前向和局部损失的数值实验。B0、B1 的下游训练增益、显存、目标 GPU 延迟仍待实测。所有阶段判断都以学生最终检测效果为准。
- 查重覆盖中英文变化检测、医学与通用分割、目标检测、多出口网络、排序学习、条件概率蒸馏及多模态干预。FRD、BFD 等只有摘要级信息的工作只用作方向参照。2026 年新预印本按公开版本引用。继续跟踪可用 `teacher prediction refinement distillation`、`relative difficulty distillation`、`counterfactual evidence distillation`、`gradient conflict knowledge distillation`、`local spatial distillation` 和“遥感变化检测 轻量 纠错 选择性蒸馏”。未检出完全相同的组合不能证明首创。

## 附录 A　PyTorch 接入代码

<details>
<summary>一次教师前向获取完整和取消第五项的 logits</summary>

在[原训练入口][train]的初始化段准备 A0 教师，`teacher_path` 指向同数据集完整模型的 `best.pth`。下段按作者的 head6 结构取数。教师保持 FP32，学生沿用原训练精度，优化器只持有学生参数。将教师构造放到学生初始化之后，各组保持相同随机种子和训练数据顺序。

```python
import torch
from cd.SChanger import SChanger

teacher = SChanger(c_list=[8,16,32,40,48,48], dropout=0.2)
payload = torch.load(teacher_path, map_location="cpu", weights_only=True)
teacher.load_state_dict(payload["state_dict"], strict=True)
teacher = teacher.to(device).requires_grad_(False).eval()

cache = {}
def capture_head6(module, args, out):
    v = args[0][:, 4:5] * module[0].conv.weight[0, 4, 0, 0]
    cache["pair"] = out, out - v

hook = teacher.head6.register_forward_hook(capture_head6)

@torch.no_grad()
def read_teacher(model_input):
    with torch.autocast(device_type=model_input[0].device.type, enabled=False):
        teacher(tuple(x.float() for x in model_input))
    return cache.pop("pair")
```

在训练主函数中只挂一次 hook，训练结束调用 `hook.remove()`。将 `read_teacher`、`warmup_steps` 传给学生训练循环。教师与学生分开建模，学生执行 `model.train()` 时不会改变教师状态。若启用学生 EMA，EMA 也只跟踪学生。

</details>

<details>
<summary>原 B0 与学生方向筛选 B1 共用的局部损失</summary>

`aligned=False` 给出 B0，`True` 给出 B1。计算只展开真值混合格。为了直接对应第 5 节，变量名 qt、qs、rt、rs 存的是对数概率，mt、ms 存的是条件边缘概率。公式假定学生 s 来自 A2 或带零填充的 A1，温度为 1。

```python
import torch
import torch.nn.functional as F

def local_kd(t, t0, s, target, aligned=True):
    # t, t0, s: [B,1,H,W] logits，target: [B,H,W] 0/1
    def pack(z):
        return F.pixel_unshuffle(z.float(), 2).movedim(1, -1).reshape(-1, 4)

    def avg(v, m):
        return (v * m).sum() / m.sum().clamp_min(1)

    def sep(x):
        return x.masked_fill(~y, torch.inf).amin(1) > x.masked_fill(y, -torch.inf).amax(1)

    def log_probs(x):
        e = x @ states.T
        a = e[:, None, :].masked_fill(~groups, -torch.inf)
        z = a.logsumexp(2)
        mu = a.detach().softmax(2) @ states
        log_q = z.log_softmax(1)
        same = levels[None, :] == k[:, None]
        log_r = e.masked_fill(~same, -1e9).log_softmax(1)
        return log_q, log_r, mu

    with torch.autocast(device_type=s.device.type, enabled=False):
        gt = pack(target[:, None]).bool()
        n = gt.sum(1)
        mixed = (n > 0) & (n < 4)
        y, k = gt[mixed], n[mixed]
        u, v, w = pack(s)[mixed], pack(t.detach())[mixed], pack(t0.detach())[mixed]
        ar = torch.arange
        states = ((ar(16,device=s.device)[:,None] >> ar(4,device=s.device)) & 1).float()
        levels = states.sum(1).long()
        groups = (ar(5,device=s.device)[:,None] == levels[None,:])[None]
        i = ar(k.numel(), device=s.device)
        label = (y.long() * (1 << ar(4,device=s.device))).sum(1)
        qt, rt, mt = log_probs(v)
        q0, r0, _ = log_probs(w)
        qs, rs, ms = log_probs(u)

        with torch.no_grad():
            mn = ((w > 0).sum(1) != k) & ((v > 0).sum(1) == k) & (qt[i,k] > q0[i,k])
            mp = ~sep(w) & sep(v)
            dn = ((qs.exp() - qt.exp())[:,:,None] * ms).sum(1)
            hn = u.sigmoid() - ms[i,k]
            dp = ms[i,k] - mt[i,k]
            hp = ms[i,k] - y.float()
            cn, cp = (dn * hn).sum(1), (dp * hp).sum(1)
            if aligned:
                mn = mn & (qt[i,k] > qs[i,k]) & (cn > 0)
                mp = mp & (rt[i,label] > r0[i,label]) & (rt[i,label] > rs[i,label]) & (cp > 0)

        ln = (qt.exp() * (qt - qs)).sum(1)
        lp = (rt.exp() * (rt - rs)).sum(1)
        return avg(ln, mn), avg(lp, mp), mn.sum(), mp.sum()
```

[原训练循环][loop]只替换双时相分支中计算 logits 与 loss 的片段，后面的梯度缩放、更新、学习率调度、EMA 与指标累计沿用原逻辑。取 `warmup_steps=args.warmup_epochs * len(train_loader)`。不要改动[DiceBCELoss][loss]的六路求和方式。

```python
with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
    logits = model(model_input)
    loss = criterion(logits.float(), target.float())

if global_step >= warmup_steps:
    t, t0 = read_teacher(model_input)
    ln, lp, nn_sel, np_sel = local_kd(t, t0, logits[:, :1], target, aligned=True)
    loss = loss + 0.1 * ln                    # S5，仅数量
    # 两项一起训练的实验在此再加 0.1 * lp
```

S4 选择 `aligned=False`。S5a 在 `aligned` 分支内保留数量真值概率比较，将 `cn > 0` 改为 `(v.sigmoid().sum(1) - u.sigmoid().sum(1)) * (k - u.sigmoid().sum(1)) > 0`，只计算数量时可省去 μ 的计算。S6 在相同位置用 `−qs[i,k]` 代替 ln，位置真值对照用 `−rs[i,label]` 代替 lp。在重放实验里用 S5 记录的索引恢复 mn、mp。当前代码为了统计入选数也计算了位置项，部署模型只保留 A2。

**数值核对。** 在 CPU FP32 下枚举 16 种 2×2 真值，固定随机种子 36 生成三套 logits。对混合格比较四个解析梯度与自动微分，最大绝对误差低于 1.8×10⁻⁷。两张教师图均无反向梯度。全零或全一标签批次的两项附加损失都为零，学生反传为有限值。

</details>

## 附录 B　复现第 4 节

<details>
<summary>在作者原仓库上读取验证集并收集教师成对读数</summary>

将[完整教师文件][ckpt]置于仓库 `weights/` 下，将[验证集][val]的 `val.zip` 放入仓库根目录。使用[原版 SChanger][repo]，不删网络层。在根目录运行本段与下一段。每条记录包含切片序号、4 个标签、4 个完整 logits、5×4 个分支加权贡献。纯格只累计改对改错，不展开 16 状态。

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


def collect(y, first):
    t = block(cache["z"])
    maps = cache["maps"]
    weights = net.head6[0].conv.weight[0,:,0,0]
    v = torch.stack([block(maps[:,j:j+1] * weights[j]) for j in range(5)],dim=1)
    t0 = t - v[:,4]
    g = block(y).bool()
    k = g.sum(1)
    mx = (k>0) & (k<4)
    a, b = t0>0, t>0
    win = ((a!=g) & (b==g)).sum(1)
    lose = ((a==g) & (b!=g)).sum(1)
    c = torch.stack([torch.bincount(k,weights=s.double(),minlength=5) for s in
                     (win,lose,win>0,lose>0,win>lose,win<lose,win==lose)])
    idx = torch.arange(len(t)) // (128*128) + first
    rows = torch.cat([idx[mx,None], g[mx], t[mx], v[mx].flatten(1)],1)
    return rows.numpy(), c.numpy()

records,counts=[],[]
with torch.inference_mode():
    for n in range(1,65):
        a,b,y = [get_tiles(n,d) for d in ("A","B","label")]
        for i in range(0,16,2):
            net((a[i:i+2], b[i:i+2]))
            rec, count = collect(y[i:i+2],16*(n-1)+i)
            records.append(rec)
            counts.append(count)
z.close()
rows = np.concatenate(records)
counts = np.stack(counts)
```

</details>

<details>
<summary>统计两类事件、数量概率、梯度冲突和分数置换对照</summary>

统计脚本用 NumPy 在 CPU 上运行。每种代理学生的 N₁、P₁ 均按第 5.2 节条件从同一份原始教师读数生成。位置 NLL 使用自然对数，数值越小越好。

```python
import numpy as np

num=len(counts)*2
tile=rows[:,0].astype(int)
y=rows[:,1:5].astype(bool)
t=rows[:,5:9].astype(np.float64)
v=rows[:,9:].reshape(-1,5,4)
t0=(rows[:,5:9]-v[:,4]).astype(np.float64)
k=y.sum(1)
n=len(y)
I=np.arange(n)
states=((np.arange(16)[:,None]>>np.arange(4))&1).astype(float)
levels=states.sum(1).astype(int)
def table(u):
    cols=[]
    marg=[]
    e=u@states.T
    for j in range(5):
        m=levels==j
        z=e[:,m]
        l=np.logaddexp.reduce(z,axis=1)
        cols.append(l)
        marg.append(np.exp(z-l[:,None])@states[m])
    logz=np.stack(cols,axis=1)
    logq=logz-np.logaddexp.reduce(logz,axis=1)[:,None]
    logr=(u*y).sum(1)-logz[I,k]
    return np.exp(logq),logr,np.stack(marg,axis=1)
def summary(u):
    q,r,c=table(u)
    return q[I,k],r,c,q
def margin(u):
    return np.where(y,u,np.inf).min(1)-np.where(y,-np.inf,u).max(1)
def H(u):
    return (u>0).sum(1)
def E(u):
    return (1/(1+np.exp(-u))).sum(1)
f,r,c,q=summary(t)
f0,r0,c0,q0=summary(t0)
win=(H(t)==k)&(H(t0)!=k)
lose=(H(t)!=k)&(H(t0)==k)
N=win&(f>f0)
P=(margin(t)>0)&(margin(t0)<=0)
P2=P&(r>r0)

gN=((q0-q)[:,:,None]*c0).sum(1)
gH=1/(1+np.exp(-t0))-c0[I,k]
gP=c0[I,k]-c[I,k]
gY=c0[I,k]-y

print('example tile and logits',tile[459],t0[459],t[459],gN[459],gH[459])
print('N,P,overlap', N.sum(),P.sum(),(N&P).sum())
print('flips by K',counts.sum(0)[:2])
print('count flips and reverse rank',win.sum(),lose.sum(),((margin(t)<=0)&(margin(t0)>0)).sum())
for j in (1,2,3):
    m = k==j
    print(j,m.sum(),(m&win).sum(),(m&lose).sum(),(m&N).sum(),(m&P).sum())
print('N mode/expectation', (N&(q.argmax(1)==k)).sum(), (N&(abs(E(t)-k)<abs(E(t0)-k))).sum())
print('P hard count, true pattern, q median', (P&(H(t)==k)).sum(),P2.sum(),np.median(f[P]))
for flag in (N,P,N|P):
    freq = np.bincount(tile[flag],minlength=num)
    print('batch median',np.median(freq.reshape(-1,8).sum(1)))
    print('nonempty tiles/batches/sources',*((freq.reshape(-1,j).sum(1)>0).sum() for j in (1,8,16)))
for flag,soft,hard in [(N,gN,gH),(P,gP,gY)]:
    conflict=((soft*hard).sum(1)<0)&flag
    print('negative dot and energy',conflict.sum(),(soft[conflict]**2).sum()/(soft[flag]**2).sum())
for s in (t0*.5,t0,t0*2,(t0+t)/2):
    fs,rs,cs,qs=summary(s)
    dn=((qs-q)[:,:,None]*cs).sum(1)
    hn=1/(1+np.exp(-s))-cs[I,k]
    dp=cs[I,k]-c[I,k]
    hp=cs[I,k]-y
    n_mask = N & (f>fs) & ((dn*hn).sum(1)>0)
    p_mask = P2 & (r>rs) & ((dp*hp).sum(1)>0)
    simple = N & (f>fs) & ((E(t)-E(s))*(k-E(s))>0)
    print('N1 simple overlap P1',n_mask.sum(),simple.sum(),(simple&n_mask).sum(),p_mask.sum())

def match(values,order):
    idx=np.argsort(np.argsort(order,axis=1,kind='stable'),axis=1,kind='stable')
    return np.take_along_axis(np.sort(values,axis=1),idx,axis=1)

for x in (t0,match(t0,t),match(t,t0),t):
    h=x>0
    print('positive pixels, TP, F1, position NLL',h.sum(),(h&y).sum(),
          200*(h&y).sum()/(h.sum()+y.sum()),-summary(x)[1].mean())

# 固定未入选区，以前篇 A1 的全图 TP、FP、FN 为底数。
gt=np.array([2612779,230482,203489])
def global_f1(x):
    return 200*x[0]/(x.sum()+x[0])
def cf(z,g):
    return np.array([(z&g).sum(),(z&~g).sum(),(~z&g).sum()])
def calc(name,m):
    g = y[m]
    base = cf(t0[m]>0,g)
    real = gt - base + cf(t[m]>0,g)
    oracle = gt - base + cf(g,g)
    print(name,m.sum(),"selected A1",base,"replace",real,round(global_f1(real),6),"GT",oracle,round(global_f1(oracle),6),"delta",round(global_f1(oracle)-global_f1(gt),6))
n1 = N & ((gN*gH).sum(1)>0)
p1 = P2 & ((gP*gY).sum(1)>0)
for name,mm in [('N',N),('P',P),('both',N|P),('N1',n1),('P1',p1),('both1',n1|p1),
                ('softN', (abs(H(t)-k)<abs(H(t0)-k)) & (f>f0)),('softany', (abs(H(t)-k)<abs(H(t0)-k)) & (f>f0) & ((gN*gH).sum(1)>0))]:
    calc(name,mm)

```

</details>

[cdkd]: https://doi.org/10.1109/JSTARS.2024.3354944
[mtkd]: https://arxiv.org/html/2502.13407v1#S4.SS2
[mtsrc]: https://github.com/likyoo/open-cd/blob/main/opencd/models/change_detectors/mtkd.py#L84-L120
[mbsd]: https://doi.org/10.1109/JSTARS.2025.3597817
[mbsrc]: https://github.com/circleLZY/MBSD-CD
[led]: https://isprs-annals.copernicus.org/articles/XI-3-2026/133/2026/isprs-annals-XI-3-2026-133-2026.pdf#page=6
[eoc]: https://arxiv.org/pdf/2602.05882#page=7
[pair]: https://link.springer.com/article/10.1007/s44443-026-01524-6
[frd]: https://doi.org/10.1109/TAES.2025.3558725
[bfd]: https://doi.org/10.1109/TGRS.2025.3584094
[sun]: https://arxiv.org/pdf/2006.13108
[rdd]: https://arxiv.org/html/2407.03719v1#S3.SS4
[mess]: https://steliosven10.github.io/papers/%5B2022%5D_eccv_multi_exit_semantic_segmentation_networks.pdf#page=7
[tprd]: https://arxiv.org/html/2609.19964v1
[plc]: https://papers.miccai.org/miccai-2024/paper/2751_paper.pdf
[seg]: https://www.mdpi.com/2076-3417/16/11/5573
[tbound]: https://proceedings.neurips.cc/paper/6676-learning-efficient-object-detection-models-with-knowledge-distillation.pdf#page=5
[tst]: https://arxiv.org/pdf/2212.05422
[dkd]: https://arxiv.org/pdf/2203.08679#page=3
[cwd]: https://arxiv.org/pdf/2011.13256#page=4
[lgad]: https://journals.sagepub.com/doi/pdf/10.3233/FAIA240514#page=4
[rank]: https://proceedings.mlr.press/v130/reddi21a/reddi21a.pdf
[kend]: https://arxiv.org/abs/2409.17823
[swap]: https://arxiv.org/abs/2504.20108
[kdpt]: https://arxiv.org/pdf/2002.03532
[scope]: https://www.mdpi.com/2313-433x/12/9/436
[dto]: https://proceedings.iclr.cc/paper_files/paper/2026/hash/e546ce4230c15bc422a500bb47b341ea-Abstract-Conference.html
[standard]: https://openaccess.thecvf.com/content/CVPR2024/papers/Sun_Logit_Standardization_in_Knowledge_Distillation_CVPR_2024_paper.pdf#page=5
[diito]: https://aclanthology.org/2022.naacl-main.318.pdf#page=3
[ec]: https://arxiv.org/html/2610.23469v1#S3.SS3
[sp]: https://arxiv.org/html/2611.40158v1#S3.SS2
[ev]: https://arxiv.org/html/2610.16452v1#S3.SS3
[rev]: https://arxiv.org/html/2609.36838v1#S4.SS2
[v]: https://arxiv.org/html/2607.28590v1#S3.SS2
[ps]: https://arxiv.org/html/2612.19506v1#S2.SS2
[ravo]: https://arxiv.org/html/2612.00724v1#S3.SS3
[sc]: https://arxiv.org/html/2503.20734
[forward]: https://github.com/zhouziyu-cn/SChanger/blob/main/cd/SChanger.py#L463-L535
[choose]: https://proceedings.neurips.cc/paper_files/paper/2012/file/84fdbc3ac902561c00871c9b0c226756-Paper.pdf#page=2
[ckpt]: https://huggingface.co/Zy-Zhou/schanger/blob/main/schanger_small_levir.pth
[val]: https://huggingface.co/datasets/satellite-image-deep-learning/LEVIR-CD/tree/main
[norm]: https://github.com/zhouziyu-cn/SChanger/blob/main/evaluation/normalization/levir.json
[pre]: https://huggingface.co/Zy-Zhou/schanger/blob/main/schanger_small_pretrain.pth
[train]: https://github.com/zhouziyu-cn/SChanger/blob/main/train.py#L578-L585
[config]: https://github.com/zhouziyu-cn/SChanger/blob/main/training_configs.json
[eval]: https://github.com/zhouziyu-cn/SChanger/blob/main/evaluation/README.md
[loop]: https://github.com/zhouziyu-cn/SChanger/blob/main/train.py#L439-L488
[loss]: https://github.com/zhouziyu-cn/SChanger/blob/main/train.py#L319-L335
[repo]: https://github.com/zhouziyu-cn/SChanger
