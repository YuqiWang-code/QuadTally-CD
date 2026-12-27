# SChanger-small 局部变化像素数量与位置联合解码专项研究

2026 年 12 月 26 日 · 全监督双时相 RGB 二值变化检测 · 训练前加载 IAILD 预训练权重

## 1. 选题判断

**值得做一轮严格的小规模实验。原版方案 A5 的创新性偏弱，单凭“2×2 格子、四个位置分数、三个数量偏置、枚举 16 种掩膜”不足以支撑一篇以新算法为主要贡献的论文。** [Tarlow 等在 2012 年给出的模型][tarlow]与这套概率公式严格同构。2×2 二值格局的枚举、按数量分配位置、利用浅层特征做子像素重排，也都有直接先例。

真正有研究价值的问题是，**删掉高分辨率双流解码后，细小变化究竟丢在变化像素数上，还是丢在位置排序上？如果主要损失来自数量判断，推理时有必要保留联合概率层吗？** 这两个问题能用同一批真实图像和相同网络直接回答。

**模型常能把位置排对，却选错了变化像素数。** 将真值中同时含有变化与未变化像素的 2×2 区域称为混合格。冻结原版 small 并跳过最后一级后，LEVIR-CD 验证集里 90.67% 的混合格已把真变化位置排在前面，但只有 18.18% 的混合格预测对了变化像素数。若只在这些混合格里保持预测数量、修正排序，全图 F1 最多增加 0.023 个百分点。若允许真值告诉模型哪些格子该尝试局部校正，提升空间明显更大。普通阈值搜索几乎没有实现这种潜力。

**我的选择是先训练普通四位置头 A2，再比较按格决定是否校正的选择器与完整 A5。** 把原命题收窄到“何时、怎样调整变化像素数量”。如果附加推理层收益有限，再验证仅训练时分开数量与位置的梯度。

文中的 A0 为原版 SChanger-small，A1 为去掉末级的版本。各变体的编号沿用[上一份源码分析](./SChanger-small源码解析与轻量化创新实验设计.md)。

| 优先级 | 具体做法 | 证明什么才值得保留 |
|---|---|---|
| 先做简单对照 | A1 直接跳过末级，A2 在半分辨率预测四个位置，A7 学每格一个公共偏移 | 量出省掉末级的收益，以及一个局部阈值能弥补多少误差 |
| 主推机制 | 只在预计能改善全图 F1 的格子改变数量，位置顺序沿用 A2 | 比判断哪里有边界更有用，且在不增加大量纯背景误报的前提下改善全图 F1 |
| 保留完整方案 | A5 预测三个数量偏置，计算 16 个状态的概率 | 在同速或相近延迟下胜过 A7 和只做训练约束的版本，或为实际应用提供更可靠的数量概率 |
| 控制部署成本 | 只在 A2 训练时分开数量与条件位置的梯度 | 比同样选点、同样权重的普通 BCE 更准，部署图与 A2 完全相同 |

**研究对象是原始图像上一个格子里的变化像素个数。** 2×2 来自 SChanger 的最后一次两倍上采样。一个格里可能同时有屋顶和道路，K=2 只说明四个位置有两个标成变化。它不表示两栋建筑，也不表示获得了超出传感器分辨率的新观测。

## 2. 有没有人做过

### 2.1 与原方案数学形式最近的工作

把四个像素的变化状态记作 `s∈{0,1}⁴`，`k(s)=Σsᵢ`。原方案 A5 的得分是 `E(s)=Σuᵢsᵢ+β[k(s)]`，在 16 个候选上归一化。下表按与这一设计的接近程度排列。

| 已有工作 | 已经解决的部分 | 对本项目的直接影响 |
|---|---|---|
| [Tarlow 等，UAI 2012，式 1–2][tarlow] | 二值变量的一元分数加一个只依赖激活总数的函数，再指数归一化 | 取变量数 4、一元项 u、基数势 β，**与 A5 同式**。A5 的差异是让双时相图像特征为每个格子预测参数 |
| [Swersky 等，NeurIPS 2012，式 1–4][choose]和[Chen 与 Liu，1997，式 3][bern] | 给定总数后，在所有等大小子集上建立条件伯努利分布。特定数量分布乘以条件位置分布可还原独立逻辑回归 | “先预测多少、再决定在哪”及其似然分解已有理论。把同一损失拆成两个名称没有增加信息 |
| [Olsson 等，ICCV 2013，§3.1、图 4–5][olsson] | 将 2×2 二值图块枚举成 16 个状态。相邻块重叠，用一致性约束处理共享像素 | 16 种掩膜的枚举已有。A5 采用不重叠局部概率，计算更简单，却缺乏相邻块一致性保证 |
| [Kohli 等，CVPR 2007，式 30][potts]与[Arnab 等，ECCV 2016，§4.2][arnab] | 为全同类与混合区域赋不同代价，并将高阶势引入神经网络 | 必须测试只区分纯格和混合格是否够用。第 4 节给出只差一个自由度的消融 |
| [Predict and Constrain，ICML 2018，式 2–3][predict] | 网络分别预测数量与位置分数，并用硬约束投影推断 | 增加预测 K 后选前 K 个位置的对照 |
| [RankSEG，JMLR 2023，定理 1][rank] | 在论文设定下，面向 Dice 的最优规则涉及像素排序和选择预测体积 | 分块的概率阈值 0.5 未必优化全测试集汇总的变化类 F1。诊断时要分开测试数量、排序和阈值 |

### 2.2 遥感变化检测已经做到哪一步

| 方向与一手出处 | 与第一个创新点的重叠 | 仍可研究的差异 |
|---|---|---|
| [异分辨率变化检测，Remote Sensing 2017，图 1、式 5–10][spm] | 用周围 3×3 粗像元比例作为输入，推断中央 2×2 四个子像元的空间排列 | 该工作从丰度和分辨率差异出发。这里从同分辨率 RGB 变化特征恢复标签格局 |
| [ISAM，图 5 后的分配算法][isam]和[河流边界重建，§3.2、图 7][river] | 从比例得到要选的数量，再按空间吸引力排序分配位置 | 遥感里已有“数量决定选几个、位置分数决定选谁”的实现，硬排序是强基线 |
| [Khan 等，IJCAI 2017，§2.3、式 6][khan] | 弱监督变化检测中用整幅图的变化比例约束近似后验 | 本方案用完整二值掩膜逐格监督，且能精确计算格内分布。监督成本和问题设定不同 |
| [DTFSNet，《地球信息科学学报》2023，§2.2、图 3、式 9][dtfs] | 用浅层双时相信息给二倍上采样的特征分配位置权重 | 引入 E1 指导 D4 恢复细节本身已有先例 |
| [FSD-Net，2026，§3.4.2、表 5][fsd] | 以通道扩展、PixelShuffle、平滑和跳连恢复变化边界。LEVIR 的基础组合 F1 为 90.57，换成 DRB 后为 90.88 | 增幅对应整个块的替换。本方案必须在同一条轻量路径上与普通重排直接比较 |
| [Chen 等，WACV Workshops 2026，EASM][mer] | 以高频和拓扑线索生成掩膜，利用重建任务增强变化边缘 | 仅报告边界变清晰，无法说明变化数量建模的作用。应与同一批边缘格的额外监督比较 |
| [EoCD，2026 预印本][eocd]和[SChanger，表 XI–XIV][sc] | 已有早融合与免参数多尺度融合。SChanger 自己也比较过绝对差、加法与 TFM | 简化解码器的动机已很充分。SChanger 表 XII 的 91.97→92.35 是 base 增加整套多尺度头，无法直接估计 small 只删 D5 的代价 |

### 2.3 跨领域工作带来的强对照

- **分块重建。** [DUC §3.1][duc]在低分辨率直接输出每个位置的分类分数。[DUpsampling 式 2–3][dups]学习局部标签块的压缩和重建。[Dvořák 与 Menze 图 1–3][patch]把标签块映射成模板类别。A2 必须与扁平的 16 类预测一起比较，才能区分像素重排和局部结构建模的贡献。
- **局部校准。** [PatchRefineNet，WACV 2024，表 2][prn]用分块最优二值化产生监督，在 DeepGlobe 道路分割中将 D-LinkNet 的 mIoU 从 61.3 提高到 64.4。这是单时相分割证据。对本项目，先测公共阈值和局部阈值就能排除一类更便宜的解释。
- **数量辅助监督。** [SeeThroughNet，CVPR 2022][see]在下采样时保留区域内的类别比例。[Schroeter 等，MIDL 2022，§3.1][schro]通过泊松二项分布传播计数监督，目标为病灶数。[点云子节点占用预测，§2.2][acnp]将子节点数量用于空间占用模式预测。仅用 K 做辅助分类、回归 K/4 或给离散格局附加数量监督，均有相近思路。
- **梯度如何分开。** [Rasch 模型的条件极大似然，第 9、11 页][rasch]在给定总数后消去公共截距，另一步固定相对参数估计公共项。[Active Boundary Loss 表 1][abl]在分割任务中用停止梯度处理边缘监督冲突。第 5 节的研究假设限定在删去末级的 BCD 模型中，混合格的公共分数与相对位置是否应该使用不同的更新方向。

**查重结论。** 已找到与原概率公式完全相同的模型，也找到多项功能相同的视觉和遥感方法。检索覆盖的论文中，尚未核到完全相同的“预训练 SChanger-small 截止 D4、局部变化数与条件位置分别更新、推理保留四通道头”的完整实现。仅仅换上 SChanger 不足以形成方法贡献。更有价值的是证明哪一种额外监督在相同的延迟下有效，哪些可以去掉。

## 3. LEVIR-CD 的实测给出了什么证据

### 3.1 先排除两个容易误读的数字

在[作者 small 的双时相前向][forward]里，D4 结束时，两期各保留一张 128²×16 特征图。最后的 Bi5、D5 和 head5 只通过第五张预测图 m5 影响总输出，head6 是线性融合。用[作者的 LEVIR-CD 检测权重][ckpt]，跳过这三个模块并把 head6 的第五路补零，即可取得删尾版 A1 的原始分数。

本次在 [LEVIR-CD 验证集][val]全部 64 对原图上实际执行 A1，每张原图切成 16 对 256² 非重叠图块，共 1,024 对。两期分别使用[仓库给出的训练集归一化参数][norm]，CPU FP32，`eval()`，batch 1，无 TTA。按全数据集累计像素混淆矩阵，logit 严格大于 0 判为变化。

| 指标 | A0 原版，前篇实测 | A1 实际跳过末级，本篇实测 | 解读 |
|---|---:|---:|---|
| 变化类 F1 | 92.388 | 92.332 | 差 0.056 个百分点，A1 是必须击败的直接对照 |
| 混合格像素 F1 | 66.625 | 65.870 | 原版在边界附近也有明显误差 |
| 每对卷积 GMAC | 5.3584 | 3.8752 | 主要节省来自删末级 |
| CPU 前向 P50，ms/对 | 990.5 | 569.1 | 沿用前篇同机结构测速，不能把这组加速归给数量层 |

前篇统计的 70.8% 指 A1 相对 A0 **净增误报**里落在混合格内的比例，即 4,161 / 5,881。A1 全图一共有 230,482 个误报，混合格内为 75,758 个，占 32.87%。这两个比例回答不同问题。

真实变化像素数为 1、2、3 的格子为混合格，0 和 4 为纯格。每格包含四个原图像素。全验证集共 16,777,216 格，混合格只有 109,201 个，占 0.651%。文中 F1 均用百分数。

### 3.2 数量错与位置错分开看

令 `K` 为真值数量，`K̂` 为四个分数中大于零的个数。数量正确指 `K̂=K`。排序正确指最小的正类分数大于最大的负类分数，即已知 K 时取最高 K 个分数可完整恢复掩膜。两项可以独立成败。

| 真值 K | 格子数 | 预测数为 0 / 1 / 2 / 3 / 4 的格子数 | 数量正确率 | 排序正确率 | 像素 F1 |
|---|---:|---|---:|---:|---:|
| 1 | 32,051 | 13,851 / 5,256 / 3,728 / 3,637 / 5,579 | 16.40% | 90.83% | 46.270 |
| 2 | 47,281 | 14,300 / 3,975 / 9,841 / 4,229 / 14,936 | 20.81% | 90.78% | 64.714 |
| 3 | 29,869 | 5,470 / 3,002 / 3,356 / 4,759 / 13,282 | 15.93% | 90.34% | 76.360 |
| **合计** | **109,201** | **33,621 / 12,233 / 16,925 / 12,625 / 33,797** | **18.18%** | **90.67%** | **65.870** |

最有价值的样本是 **79,704 个排序正确、数量错误的格子**，占混合格 72.99%。另有 19,314 格两项全对，542 格数量对而排序错，9,641 格两项全错。混合格中有 61.74% 被判成了整格全正或全负。K=1 的 F1 最低，适合检查细小新增部分被吃掉或向周围扩张的现象。

再用一个不依赖模型的恒等式核对解释。每格的错像素数为

```text
FP + FN = |K̂ − K| + 2 min(FP, FN)
```

A1 在混合格中共错 148,590 个像素，数量差的绝对值之和为 147,318，占 99.14%。若保持每格预测数不变，任意重排位置最多减少 1,272 个像素错误。这个比值描述**当前硬掩膜的错误构成**。预测整格全正或全负时右侧第二项天然为零，不能据此断言模型已学会所有定位。

K=2 的 47,281 格中，上下或左右相邻的有 47,214 格，两点仅对角相邻的只有 67 格。对角格的排序只对了 7 格。它是一个真实弱点，样本量不足以支撑为 LEVIR 单独增加几何分支。后续应在 SYSU、WHU 上重新统计这六种 K=2 排列。

### 3.3 固定分数后，数量校正与位置校正各有多大空间

下表除第一行外都读取了真值。**这些是诊断上限或假设情景，不是模型成绩。** 所有行都固定纯格预测。这样不会把大片背景的错误自动消掉。

| 仅在真实混合格做的干预 | 全图 F1 | 混合格 F1 | 回答的问题 |
|---|---:|---:|---|
| 不干预 | 92.332 | 65.870 | A1 起点 |
| 保持预测数量，允许真值指定最佳位置 | 92.355 | 66.162 | 只重排位置，对全图最多有约 0.023 点空间 |
| 知道哪些是混合格，格内改为高于本格均值判正 | 93.691 | 83.461 | 仅知道是否混合已经有用，无须知道 K 的具体数值 |
| 知道真实 K，按 A1 分数选前 K 个 | 94.580 | 95.099 | 数量全对后，仍有 10,596 个误报与同量漏检 |
| 固定排序，逐格选最有利于全图 F1 的阈值 | 94.772 | 97.551 | 原位置分数不变时，任何局部公共阈值能达到的上限 |
| 混合格完全正确 | 94.955 | 100.000 | 修复范围限定在这些格子时的上限 |

**为什么真实 K 低于最优阈值？** 如果两个真实变化位置排在第一和第三，强行取前二会多报和漏报各一个。取前三可多找回一个变化位置。全局 F1 允许以一定的误报换召回。

最优阈值的计算可以复现。每格分数降序排列，只允许在分数不相等处截断，另允许取零或四个。记 `t_g(j)` 为第 g 格取前 j 个时的 TP，P 为全图真值正像素总量，`T₀, N₀` 为纯格固定的 TP 和预测正像素数。候选 F1 比例 f 可达到，当且仅当

```text
2T₀ − f(N₀ + P) + Σ_g max_j [2t_g(j) − f·j] ≥ 0
```

把 F1 的分母乘到两边即可得到此式。可在 [0,1] 二分，或交替求最优 j 并更新实际 F1 至稳定。这里求得全图 TP/FP/FN 为 2,684,914 / 164,849 / 131,354。参见 [F 度量与代价敏感分类的联系][fscore]。该上限只约束当前 A1 的排序、当前分块和固定纯格的情形。

### 3.4 不用新网络，简单调阈值会怎样

在每格计算 `μ=mean(u)`，预测条件为 `uᵢ > t + λμ`。按原图编号奇偶分成两组，每组 32 对。用一组选超参数，在另一组读取结果，再交换两组并合并留出预测的 TP、FP、FN。t 从 −1 到 1，步长 0.05。λ 在 `[−0.75,−0.5,−0.25,0,0.25,0.5,0.75,0.875,1]` 中选择。整个过程只用于验证集分析。

| 策略 | 全图 F1 | 混合格 F1 | 实际观察 |
|---|---:|---:|---|
| 原始 0 阈值 | 92.332 | 65.870 | 基准 |
| 只按全图 F1 选 t | 92.339 | 65.274 | 两组选 0.05 与 0.10 |
| 按全图 F1 联合选 t、λ | 92.339 | 65.274 | 两组都选了 λ=0，增加均值项没有收益 |
| 只按混合格 F1 选 t、λ，再用于整图 | 7.362 | 83.699 | 两组都选 λ=1、t=−0.05。纯背景内的微小起伏也被放成变化 |
| 仅在均值绝对值相对极差较小的格里改阈值 | 92.331 | 65.833 | 下面的手工选择器，没有超过原始预测 |

手工选择器令 `R=abs(μ)/(max(u)−min(u)+10⁻⁶)`。若 R 低于候选值，改用 `uᵢ > μ+t`，否则仍取 `uᵢ>0`。R 的候选值为 0、0.1、0.2、0.3、0.4、0.5、0.6、0.75、1、1.5、2、3、5、无穷大，t 取 −0.05、0、0.05。两折分别选中了门限 0.1 和关闭校正。合计仅校正了 9,763 格，其中 4,585 格是真实混合格。

这组实验改变了研究重点。**即使排序已经足够好，仍要从大量纯格中找到真正需要改判的少量格子。** 如果只看混合格得分，会选中部署后产生大量误报的参数。主表必须同时列出纯背景误报与全图 F1。

### 3.5 固定的 2×2 起点漏掉了多少边界

保持图像和网络输出不动，只把格子起点改为四种奇偶组合。在每张 256² 切片中央同一个 254² 区域内计数。原起点的混合格覆盖 430,520 个像素，包含 145,744 个错误，占该区域全部 424,764 个错误的 34.31%。四种起点的并集覆盖 854,225 个像素，仅占公共区域的 1.29%，包含 251,386 个错误，占 **59.18%**。

这支持一个低成本实验。训练时在已经产生的全分辨率 logits 上随机改变辅助监督的分格起点，不多做图像前向。覆盖面积同时扩大了，必须与等数量、同一真值边界带的普通加权监督比较。这项统计没有移动输入图像，不能由此推断模型具备平移等变性。


### 3.6 只用四个分数的统计量，能否学出改判规则

选择动作只有两个，保留原判，或改成高于格内均值判正。沿用原图奇偶两折，用一组估计每类格子的收益，规则只在另一组上计分。每格用四项特征分组。

- 格内均值是否大于 0。
- 第 3.4 节的 R，以 0.1、0.2、0.3、0.4、0.5、0.75、1、1.5、2 为分界。
- 极差，以 0.25、0.5、1、2、4、8 为分界。
- 原判为变化的像素数，取 0 到 4。

按这四项至多分成 700 组，恰在分界线上时放入右侧区间。每组统计改判收益 `2ΔTP−0.92ΔN`，其中 N 为预测变化像素数。第 5.2 节推导这个表达式。组内证据不足以达到相应门限则保留原判。表中格子数只计硬掩膜实际改变的格子。

| 在另一折学到的规则 | 改变格子数 | 全图 F1 | 混合格 F1 |
|---|---:|---:|---:|
| 保持原判 | 0 | 92.332 | 65.870 |
| 同组过半格子为真实混合格才改 | 6,013 | 92.315 | 65.827 |
| 同组过半格子能获得正收益才改 | 7,460 | 92.324 | 65.799 |
| 同组累计收益大于零才改 | 5,465 | 92.328 | 65.842 |

累计收益规则在两个拟合子集各选中 30 和 28 组。留出图像上有利改判 2,793 格，有害改判 2,672 格。全图少了 2,940 个误报，也多了 2,726 个漏检，按 F1 权衡仍未获益。这个结果支持在第 5.2 节加入两期特征 h，并把只看分数的选择器列为强制对照。它不能排除更灵活的纯分数模型。

## 4. 原方案 A5 到底能表达什么

### 4.1 三个偏置改变的只是不同数量之间的相对概率

取 `β₀=β₄=0`，网络给每格预测 `β₁,β₂,β₃`。对包含 k 个变化位置的所有集合 S 定义

```text
Zₖ(u)   = Σ_{|S|=k} exp(Σ_{i∈S} uᵢ)
q(k)    = softmaxₖ(βₖ + log Zₖ)
P(S|k)  = exp(Σ_{i∈S} uᵢ) / Zₖ
P(S)    = q(k) P(S|k)
pᵢ      = Σ_{S 包含 i} P(S)
```

数量分支预测的是偏置，**不能把三个 β 补零后直接 softmax 当成 q**。当 u 和 β 全零时，q 应为 `[1,4,6,4,1]/16`。当 β 全零而 u 任意时，`pᵢ=sigmoid(uᵢ)`。每格有 `Σpᵢ=Σkq(k)`，这是期望关系。若 K 必为 1，位置却四选一等概率，四个边缘概率都只有 0.25，阈值 0.5 会输出全负。

### 4.2 为什么数量偏置不可能单独纠正位置排序

比较位置 i、j。把候选中两者都出现或都不出现的项抵消，将余下两位置的子集记作 R，Z 为 16 项总配分函数，可得

```text
pᵢ − pⱼ = (exp(uᵢ) − exp(uⱼ)) ×
          Σ_R exp(β[|R|+1] + Σ_{r∈R} uᵣ) / Z
```

乘在括号后的因子恒正。固定 u 时，A5 用同一概率阈值选出的正类必是 u 降序的一个前缀。局部单阈值有可能得到同一张硬掩膜。这个结论只谈表达能力，学习一个好阈值的难易程度仍需实验判断。

还有一个更强的约束。记 `wᵢⱼ` 为恰好 i、j 两个位置变化的概率，则 `w₁₂w₃₄=w₁₃w₂₄=w₁₄w₂₃`。六种 K=2 排列无法被独立赋权。在同一 u 下，β₂ 无法单独压低对角组合。若声称学到了局部几何，必须与自由 16 类和显式对角偏置对照。前述 67 个对角样本意味着本轮可把该方向放在后面。

### 4.3 一个比普通阈值更接近 A5 的反证

设 `b=(β₃−β₁)/2`、`a=β₁−b`、`d=β₂−(β₁+β₃)/2`。逐一代入 K=0 到 4 可得精确恒等式

```text
E(s) = a + Σᵢ (uᵢ+b)sᵢ − a·1[K=0] − (a+4b)·1[K=4] + d·1[K=2]
```

因此，去掉 d，剩下的是局部公共偏移加两种与该偏移相关的纯格修正。它与高阶 Potts 类方法有关，允许的符号和参数关系不同。**相对这个两参数版本，完整 A5 多出来的自由度只用来调整 K=2。**

同一个 A5 权重先做三次读出，分别为完整 β、强制 `β₂=(β₁+β₃)/2`、全部 β 置零。前两者若接近，另训一个只预测 β₁ 和 β₃ 的版本。若最后一种也接近，就检查数量监督能否只在训练时保留。每种读出先用固定阈值，再分别用验证集校准全局阈值。对比 K=2 的数量负对数似然、混合格 F1 和全图 F1。

## 5. 具体网络设计

### 5.1 用一条共享的轻量路径做好公平比较

保留 [SChanger-small 构造][build]的 `conv_1`、E1–E5、Bi1–Bi4、D1–D4、head1–4 和 head6。删除 Bi5、decoder5、head5。两个时相都保留到 D4。不要打开全局 `single_stream`。在 [forward][forward] 中刚把 `mask4` 追加至 `outputs` 时，`x1,x2` 就是两期 D4，两个 `encode_outputs` 各剩一张 E1。

| 步骤 | 具体运算 | 输出，省略 batch |
|---|---|---|
| 浅层位置 | 两期 E1 取绝对差，1×1 无偏置卷积 16→4，PixelUnshuffle(2) | 16×128×128 |
| 深层语义 | 两期 D4 的绝对差和均值分别保留 16 通道 | 32×128×128 |
| 融合 | 拼成 48 通道，1×1 卷积 48→16，BN、SiLU，再做 3×3 深度卷积、BN、SiLU | h，16×128×128 |
| 四位置预测 | h 经 1×1 卷积 16→4，PixelShuffle(2) | m5，1×256×256 |
| 原多尺度头 | 拼接上采样后的 m1–m4 与新 m5，用原 head6 融合 | 原始 logit 图，1×256×256 |
| 局部读出 | 将最终 logit 再按 2×2 拆为四位置 u。A2 直接输出，A5 或选择器在此处理 | 最终单通道概率图 |

初始四位置卷积权重和偏置设为零，让修改后的末级从零贡献开始。A5 的三个 β 也设为零。两种初值都在原模型完成全局初始化后设置。若从 IAILD 初始化，这时对齐的是同一 IAILD 初始化下的 A1。第 3 节中 92.332 的 A1 使用的是已训练的 LEVIR 检测权重，两者用途不同。

```mermaid
flowchart LR
    E["两期 E1 256²"] --> P["绝对差与位置重排"]
    D["两期 D4 128²"] --> M["绝对差和均值"]
    P --> H["共享融合 h 128²×16"]
    M --> H
    H --> U["四位置卷积与重排"]
    U --> F["原 head6"]
    L["m1 至 m4"] --> F
    F --> A["A2 基础分数 u"]
    A --> S["方案一 原判或局部校正"]
    H --> S
    A --> J["方案二 A5 联合分布"]
    H --> J
    A -. 只用于训练 .-> G["方案三 分开数量与位置梯度"]
```

三种处理从同一个 A2 分叉。一次实验只切换一种，避免把选择、联合概率和损失改动混在一起。

| 版本 | 整网参数 | 卷积 GMAC/对 | 部署额外运算 |
|---|---:|---:|---|
| A0 原版 | 607,305 | 5.3584 | 双流末级 |
| A1 补零 | 591,968 | 3.8752 | 零图占原第五通道 |
| A2 四位置或仅训练时分离梯度 | 593,076 | 3.8954 | 相同推理图 |
| A5 三偏置 | 593,127 | 3.8962 | 16 状态归一化和边缘化 |
| A2 加一个选择器 | 593,269 | 3.8984 | 每格均值、极差、比较和选择 |

GMAC 按 256² 图像对中所有 Conv2d 调用累计。A5 的矩阵运算、概率计算、选择器访存等未包含在卷积计数里。后三者需要同机测速。前篇 A2 和 A5 的 CPU 计时波动大于二者中位数之差，无法据此宣布某个头更快。

### 5.2 推荐先验证的机制　让模型学会什么时候改判

设两种候选读出分别为保留 `u` 和使用 `v=u−mean(u)`，都与 0 比较。它们保留相同排序，改变的是每格被判为变化的数量。将两种结果二选一，相当于仅在 0 和格内均值之间选择阈值。先在同一个 A2 上训练一个很小的选择器。若校正只对一小部分格子有用，不应强迫每个格子改变。

**监督信号从哪里来？** 对每个训练格比较两个候选与真值的差别，记校正后减原判的真阳性数变化为 ΔTP、预测正像素数变化为 ΔN。给定参考 F1 比例 ρ，定义该格的监督量。

```text
gain = 2 ΔTP − ρ ΔN
target = 1[gain > 0]
weight = abs(gain)
```

在其他格不变且 ρ 恰等于原全图 F1 时，gain 的符号精确表示该次改判能否提高全图 F1。训练可用预先约定的 ρ=0.92 做 LEVIR 起点，跨数据集改用相应 A2 的训练集全局 F1 滑动估计并停止梯度。固定参考只近似真实目标。两种预测完全相同时权重为零，把整块背景错误地判成变化会得到负收益，训练时以较大的正权重惩罚这个动作。

举例说，四位置分数分别为 `[−0.1,−0.2,−1.4,−2.3]`，原判全负，均值为 −1，校正后前两位变为正。若真值为 `[1,1,0,0]`，收益为 2.16。若真值为全负，收益为 −1.84。同样的四个分数可以对应相反的决策，双时相的边缘和语义特征可能帮助区分它们。

**为什么要与混合格标签比较？** 在本次冻结 A1 的全部验证格上，用 ρ=0.92 诊断，正收益格有 122,519 个，只占 0.730%。其中 66,734 个是混合格，55,785 个是纯格。真实混合格中有 23,802 个改判有害，18,665 个不变，只有 61.11% 有利。若允许真值替每格选择正收益动作，连纯格也可改，F1 为 95.693。它改变了第 3 节固定纯格的条件，二者上限不在同一个约束下。

**网络与训练。** 选择器输入为 `[h, u, mean(u), max(u)−min(u)]` 共 22 通道，两个 1×1 卷积 22→8→1，中间用 SiLU，共 193 个参数。输入与标签都停止梯度。先让 A2 按原六路监督训练，完成 20% 更新后用同一次前向得到的特征和预测训练选择器。主干继续原训练。对照时可同时训练两个独立小头，一个预测混合格，一个预测正收益，评测时分别只留其中一个。

**选择器到底在拟合什么？** 在按样本固定权重、按总体期望计算的加权 BCE 下，给定输入 x，最优概率是 `E[max(gain,0) | x] / E[abs(gain) | x]`。分母为正时，该概率超过 0.5 等价于条件期望收益为正。这解释了为什么要给“改对三个像素”与“改对一个像素”不同的权重。按批归一化只近似这个总体目标。实际训练再做一组权重恒为 1 的对照，分离标签与权重各自的效果。

正收益很稀少，记录入选率、实际获益比例、纯背景被误改为变化的像素数和净减少的 FP/FN。首轮按 `abs(gain)` 归一化做加权 BCE。若全部保留原判，先看验证集的选择分数与阈值曲线、正负收益样本数和梯度，再决定是否要分层抽样。选择器本身的分类准确率会被大量负样本主导。

[变化检测 CARGO §3.3][cargo]已学习比较原始分支与配准分支的收益，运行两次检测器后按图像对选择。[PatchRefineNet][prn]已有局部最优阈值监督。这里的差异是一次共享前向、同一排序的两个数量决策、按格计算对汇总 F1 的代价。这个差异需要用“混合格标签、是否有像素错、按 BCE 下降、按 gain”四个同容量选择器验证。若收益只来自多一个阈值，优先用更简单的 A7。

### 5.3 原 A5 应该怎样训练

在 h 上增加 16→3 的 1×1 卷积，权重和偏置置零。先经过原 head6 得到 u，再按第 4 节计算联合概率，最后把边缘概率转回 logits 交给原损失。m1 至 m5 的监督保持不变。数量真值由 `pixel_unshuffle` 后四个二值标签求和。首轮用

```text
L_A5 = L_六路 BCE+Dice + 0.2 × mean(−log q(K))
```

额外损失要从联合分布汇总出的 q 计算。每格取完整 K=0…4 标签，全图平均。同时试一个只保留三偏置、去除数量损失的版本，以及一个训练时独立预测五类 K、推理时删除该分支的版本。若三者整体差异很小，优先比较混合格的 K 分类负对数似然、K=2 的校正量 d、纯格误报与延迟。不要用全图数量分类准确率判定成功，绝大多数格本来就是 K=0。

**强简化对照 A7。** 用与选择器相同的输入和两层卷积产生标量 c，末层零初始化，四个位置都用 `uᵢ+c`。A7 主对照与 A5 等权使用数量损失。在调整后的四个 logit 上令 β 全零计算 q，即四个独立伯努利的数量分布，推理时直接输出偏移后的分数。另做去掉数量损失、只用原六路监督的 A7。只从 h 线性预测 c，再加到四个同源线性输出，在融合系数非零且固定时可并入四位置卷积。给 A7 看最终 u，并保留中间非线性，才能检验自适应阈值有没有独立作用。

### 5.4 不增加推理算子的备选方案

若重点放在部署，保持 A2 前向完全不变。只在训练时对真实混合格的最终四个 logits 施加一项额外监督。它的对照必须使用**完全相同的格子、相同权重的额外 BCE**。

设 `a=mean(u)`，`r=u−a`，`B(u,y)` 为四个位置 BCE 之和，`C(r,y)=log Z_K(r)−Σ yᵢrᵢ` 为给定真值 K 的位置负对数似然。若用独立 Bernoulli 得到数量分布，则

```text
数量负对数似然 + 条件位置负对数似然 = B(u,y)
```

直接相加退化为 BCE，[Swersky 等式 2][choose]已经给出相应的概率恒等式。可检验的改动是反向传播方式。用 sg 表示停止梯度。

```text
L分开 = B(a + sg(r), y) + C(r,y) − sg(C(r,y))
∂L分开/∂uᵢ = (Σⱼ sigmoid(uⱼ) − K)/4 + P(sᵢ=1 | K,u) − yᵢ
```

第一项让四个位置同向移动以调整总量，第二项的四个梯度之和为零。它保留 BCE 在格内的梯度总和，改变的是分数之间如何分配梯度。前向标量仍与 BCE 一致，所以训练日志里两种损失数值相同是预期行为。它是一条梯度更新规则，不能据此宣称提出了新的概率似然。共享卷积参数仍会使不同位置耦合。

首轮在原六路监督外增加 `0.1 × 混合格额外损失`，每个混合格先除以 4，再按入选格数平均。只加在最终输出上。纯格仍用原损失，防止把单个严重误报的梯度摊给其他三个位置。固定左上角与每批随机抽一种起点分别实验。对照组的分格起点与抽样数完全匹配。

## 6. 实验应该怎样排

### 6.1 第一批先解决最重要的竞争关系

先跑 LEVIR-CD 与 SYSU-CD。每个数据集先用种子 36，做 A0、A1、A2、A5、A7 五条主训练。A2 的基础训练可并行读取停止梯度的特征，为混合格选择器和收益选择器各训练一个小头，分别推理，额外训练耗时单列。首轮只用验证集决定是否继续。

| 对照 | 共享什么 | 真正要检验的差异 |
|---|---|---|
| A0 vs A1 重训 | 同源预训练和相同批次 | 少掉一整级后，精度损失能否通过重新适配恢复 |
| A1 vs A2 | 同一前四级 | 浅层位置路径本身有无增益。另测 A1 用 m4 作第五路，控制深监督数量 |
| A2 vs A7 vs A5 | 相同四位置初始预测、前四级和训练步数 | 一个公共偏移是否已经足够 |
| A2 + 混合格选择 vs A2 + 正收益选择 | 同一 A2 权重，选点头同宽、同输入 | 选择真正有利的校正是否比预测边界更有效 |
| A5 用完整 β、d=0、β=0 | 直接复用同一 A5 checkpoint | 哪部分训练信号或上线推断值得保留 |

额外做一次**输入来源消融**，同一份冻结的 A2 上比较只看四个 u 及均值、极差，只看 h，以及全部 22 通道。缺失输入以零填充，保持相同选择器结构和训练预算。每种头都先比较固定选择门限，再比较同样比例的入选格。若想定位浅层信息的作用，对 A2 再做一组将 E1 分支置零后重训的对照。A5 的三偏置与 A7 输入不同，若出现优势，补做都从同一 22 通道经 8 通道非线性隐层输出的配平实验。

**第二批按结果选做。** 若 A5 能超过 A7，增加两种数量对照。一种用五类数量交叉熵加位置 BCE，推理比较 `argmax q + top-K` 与数量分布尾概率 `P(K≥名次)>0.5`。另一种保留相同 h 和 u，预测 16 个独立残差 δ，令状态分数为 `Σuᵢsᵢ+δₛ`。分别报告同样的像素和数量损失，额外做真值状态交叉熵。若只做训练更有吸引力，比较混合格加权 BCE、分开梯度、随机起点加权 BCE、随机起点分开梯度。只对有证据的分支继续扩展。

### 6.2 预训练、数据与计算预算

- **初始化。** [作者训练入口][train]和[预设][config]用 [IAILD small 文件][pre]初始化。编号 A0、A1 及所有新结构每个种子独立读取同一份预训练权重，随后创建优化器和 EMA。删末级后匹配 524 个状态项、566,224 个预训练参数。新增头随机初始化，指定的输出层归零。已有目标数据集成品只用于第 3 节诊断。
- **数据。** LEVIR 用 445 对训练原图在线裁 256²。64 对验证原图预切成 1,024 块，128 对测试图按同样规则得到 2,048 块。SYSU 用 12,000 / 4,000 / 4,000。结构固定后扩展 [WHU 的 HANet 划分][eval] 4,536 / 504 / 2,760 和 CDD 10,000 / 3,000 / 3,000。若主张对视角变化稳健，另用 S2Looking。
- **首轮。** batch 8，AdamW，初始学习率 0.0005，权重衰减 0.0002，预热后余弦衰减。LEVIR 900 轮、预热 45 轮，SYSU 33 轮、预热 2 轮，各 49,500 次更新。统一关 EMA，分别每 50 轮和 3 轮验证一次。五条主训练合计 495,000 次更新。算力紧时先跑 LEVIR 的 A1、A2、A5，再补 A0 与 A7。
- **正式比较。** 入围后恢复[作者的完整训练预设][config]与 EMA，LEVIR 12,000 轮、SYSU 450 轮，配对种子 36、42、73。按验证 F1 选权重，冻结结构和阈值后测测试集。若只能做等步数短训，单独列为有限预算结果。A0 不能直接用论文数字代替重训。
- **保持公平。** 同一比较内部固定训练顺序、几何与颜色增强、时相交换、归一化、步数和阈值选择方法。主表将像素概率和选择概率门限都固定为 0.5。另列校准表，选择器在验证集按全图 F1 选门限，必须允许完全关闭。其他模型也在验证集选择全局像素阈值，禁止用测试标签决定 K 或选择校正位置。

### 6.3 报告结果与决定是否继续

| 证据 | 具体报告 | 影响决策的现象 |
|---|---|---|
| 标准检测 | 全图变化类 P、R、F1、IoU，另报 OA、κ | 全图退化时，单独提高混合格指标不能支持总体改进 |
| 局部机制 | K=1、2、3 各自的数量 MAE、数量准确率、排序准确率、像素 F1，另报纯背景 FPR、纯变化 FNR | A5 在冻结 u 时只能改变数量。重训后若排序变好，另归因到特征学习 |
| 选择器 | 入选格比例、正收益精确率和召回、误改纯格数、每百万背景像素的新增误报、相对关闭校正的净 ΔTP/FP/FN | 若选择器总是关闭，结果应如实归给 A2 |
| 真边界与小目标 | 2 px 容差边界 F1。对拼回的原图按真值 8 连通域面积分为 1–64、65–256、257–1,024、>1,024 像素，逐组报变化像素召回 | 区分边界缩小与真实小目标恢复 |
| 网格稳定性 | 两期图像同步平移 1 px 与 2 px，逆向对齐后在公共有效区、同一真值边界带上报翻转率和 F1 | 1 px 比 2 px 差很多时，与 A0、A2 的平移结果对比，定位网格依赖。参照 [LPS 表 5–6][lps] |
| 部署 | 同一设备 batch 1、256² 一对，预热 50 次，随机交错至少 300 次，GPU 同步计时，报告 P50/P95、峰值显存和训练耗时 | 当 A5 不比普通头更准、概率质量也没有改善时，删除 16 状态计算 |

若要声称数量分布更可靠，至少报 K 的负对数似然与 `P(混合)=q₁+q₂+q₃` 的 Brier 分数或可靠性图。类别极不均衡，纯格和混合格分开报。用相同覆盖率比较选择器，避免只挑极少数样本赢得高精确率。

**项目决策线。** 沿用前篇的轻量目标，正式实验中两主集各自的三种子平均 F1 相对 A0 最多下降 0.3 个百分点，目标设备 P50 至少下降 15%。要把某个新机制写入论文，还需超过最强简单对照。建议把混合格 F1 提高至少 1 个百分点、全图 F1 不下降、纯背景误报无实质恶化作为首轮筛选信号。报告逐种子差值。在 LEVIR 上按原图成对重采样，重算汇总 F1 差及 95% 区间，不能把相邻像素作为独立样本。三种子训练波动与图像采样波动分开报告。

**明确的停止条件。** 若重训后的 A1 在精度和延迟上都不输 A2、A5，局部联合解码就不宜做核心方法。若 A7 与 A5 相当，研究重点应留在廉价局部校准。若仅额外边界 BCE 就能达到分开梯度的效果，保留普通 BCE。只有在跨数据集、同预算、同延迟的证据能排除这些解释后，才把“更准确地决定局部变化数量”作为论文主张。

## 7. 选题取舍与已知局限

**以做轻量化论文为目标，我会立项验证“局部数量校正的收益能否从双时相特征中预测”，把完整 A5 放在比较组里。** 这个选择有代价。两个候选只能选原阈值或本格均值，某个格子真正需要的第三个阈值可能两个都不满足。A7 用连续偏移检验这个限制是否重要。若最终胜出的是训练期方法，论文主张就放在怎样用数量和条件位置监督改善小模型，部署保留 A2。

能支撑论文的证据有三层。跨模型和数据集复现“数量错、位置顺序仍对”的现象，说明问题普遍存在。相同读出头下，利用双时相特征预测校正收益超过简单阈值、边界标签和数量辅助分类，说明方法有效。真实设备上比 A0 快且小目标召回稳定，说明这条轻量路线有实际用途。若只能证明少一层更快，就把结论限定为 SChanger-small 的解码冗余。

**已有证据的边界**

- 第 3 节是作者已训练的 LEVIR 检测权重上的验证集诊断。该验证集已经参与设计选择，不能充当独立的最终测试。A1 的高排序正确率也可能受建筑边缘较直、双线性插值和标签栅格化方式影响。须对重训 A0、A1、A2 重做分解，并在 SYSU、WHU 上复核。可额外选一个预训练的双时相分割模型，对它的最终 logits 重复第 3.2 节分析，检验结论能否迁移。
- 先验知识实验使用了真值。实际模型必须自己找到少数值得改判的格子。第 3.6 节的分组估计与第 5.2 节的 193 参数选择器是两个不同的预测器。后者、A5 和梯度方案都还没有下游重训成绩或目标 GPU 延迟。
- 文献核对涵盖基数势、条件伯努利、局部标签枚举、遥感亚像元制图、变化比例约束、区域阈值、选择性配准与边界监督。可用 `cardinality potentials`、`conditional Bernoulli`、`subpixel change mapping`、`patch-wise binarization`、`benefit prediction change detection` 及“遥感变化检测 子像元分配 局部阈值”继续跟踪。没有查到完全相同的系统不能证明首创。数学公式、分块重排和按收益选择三个层面均有先例。

## 附录 A　PyTorch 核心实现与接入点

基于[作者的双流源码][forward]。图像高宽为偶数，标签是 `[B,H,W]` 的 0/1 张量。训练阶段将最终图放在六通道 logits 的第一位，对接[原损失][loss]。推理阶段返回单通道概率图。各变体共用第一段，后续只接需要验证的分支。

<details>
<summary>A2 四位置头及其在 SChanger 中的接法</summary>

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class ShallowHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.fine = nn.Conv2d(16, 4, 1, bias=False)
        self.mix = nn.Sequential(
            nn.Conv2d(48, 16, 1, bias=False), nn.BatchNorm2d(16), nn.SiLU(),
            nn.Conv2d(16, 16, 3, padding=1, groups=16, bias=False),
            nn.BatchNorm2d(16), nn.SiLU()
        )
        self.pix = nn.Conv2d(16, 4, 1)
        nn.init.zeros_(self.pix.weight)
        nn.init.zeros_(self.pix.bias)

    def forward(self, d1, d2, e1, e2):
        f = F.pixel_unshuffle(self.fine((e1 - e2).abs()), 2)
        h = self.mix(torch.cat([(d1 - d2).abs(), (d1 + d2) * 0.5, f], 1))
        return h, F.pixel_shuffle(self.pix(h), 2)
```

在原类完成全局初始化、载入预训练权重后删除末级，并挂入新头。应当先完成这些修改，再移动到训练设备和构造优化器。直接构造裁剪版时只加载同名同形状的保留层。

```python
del model.Bi5, model.decoder5, model.head5
model.lite = ShallowHead()
```

在 `forward` 中保留至第四张预测图上采样并追加完毕，之后改成下面这段。原来的 `h,w` 仍是图像高宽，融合特征用 `feat` 表示。

```python
feat, m5 = self.lite(x1, x2, encode_outputs1[0], encode_outputs2[0])
maps = torch.cat(outputs + [m5], dim=1)
raw = self.head6(maps)
if self.training:
    return torch.cat([raw, maps], dim=1)
return raw.sigmoid()
```

</details>

<details>
<summary>193 参数选择器、监督目标和推理</summary>

```python
class LocalChoice(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(22, 8, 1), nn.SiLU(), nn.Conv2d(8, 1, 1))

    def forward(self, h, raw):
        u = F.pixel_unshuffle(raw.detach().float(), 2)
        mu = u.mean(1, keepdim=True)
        span = u.amax(1, keepdim=True) - u.amin(1, keepdim=True)
        feat = torch.cat([h.detach().float(), u, mu, span], 1)
        return self.net(feat), u, u - mu

def choice_loss(s, u, v, target, rho=0.92):
    y = F.pixel_unshuffle(target[:, None].float(), 2)
    delta = (v > 0).float() - (u > 0).float()
    gain = (delta * (2 * y - rho)).sum(1, keepdim=True).detach()
    w = gain.abs()
    loss = F.binary_cross_entropy_with_logits(s.float(), (gain > 0).float(),
                                              reduction="none")
    return (w * loss).sum() / w.sum().clamp_min(1e-6)

def predict(s, u, v, cutoff=0.0):
    return F.pixel_shuffle(torch.where(s.float() > cutoff, v, u), 2).sigmoid()
```

在 A2 上挂入 `model.choice = LocalChoice()`。用这段替换上面 `raw` 之后的返回语句。门限是选择器的 logit，0 对应选择概率 0.5。

```python
s, u, v = self.choice(feat, raw)
if self.training:
    return torch.cat([raw, maps], dim=1), (s, u, v)
return predict(s, u, v, cutoff=0.0)
```

[训练循环][loop]的双时相分支中，`step` 从 0 开始，`total_steps` 为总更新数。两个头同时训练时分别计算附加损失。比较时用同一份主干权重，在验证和部署阶段只运行当前待测头。若有全局梯度裁剪，对选择器和主干分开裁剪，避免改变基础模型的更新。

```python
logits, trio = model(model_input)
loss = criterion(logits.float(), target.float())
if step >= 0.2 * total_steps:
    loss = loss + choice_loss(*trio, target=target, rho=0.92)
```

混合格标签对照令 `k=F.pixel_unshuffle(target[:,None].float(),2).sum(1,keepdim=True)`，监督 `((k>0) & (k<4)).float()`。是否有错的标签取原判四位置中是否至少一处与真值不同。BCE 收益对照将 gain 换成原判的四位置 BCE 总和减去校正后的四位置 BCE 总和。各头同用输入停止梯度，比较加权与不加权时报告哪些格子参与了训练。

</details>

<details>
<summary>A5 联合读出与数量损失</summary>

```python
def joint_read(raw, beta):
    # raw [B,1,H,W], beta [B,3,H/2,W/2]
    with torch.autocast(device_type=raw.device.type, enabled=False):
        u = F.pixel_unshuffle(raw.float(), 2).movedim(1, -1)
        b = beta.float().movedim(1, -1)
        s = ((torch.arange(16, device=u.device)[:, None] >>
              torch.arange(4, device=u.device)) & 1).float()
        levels = F.one_hot(s.sum(-1).long(), 5).float()
        score = u @ s.T + b @ levels[:, 1:4].T
        prob = score.softmax(-1)
        pos, neg = prob @ s, prob @ (1 - s)
        logits = pos.clamp_min(1e-30).log() - neg.clamp_min(1e-30).log()
        return F.pixel_shuffle(logits.movedim(-1, 1), 2), prob @ levels
```

构造 `model.beta = nn.Conv2d(16,3,1)`，将 weight 与 bias 用 `nn.init.zeros_` 初始化。四个位置按左上、右上、左下、右下对应低位到高位。把 A2 中计算 raw 之后的返回语句换成下段。

```python
z, q = joint_read(raw, self.beta(feat))
if self.training:
    return torch.cat([z, maps], dim=1), q
return z.sigmoid()
```

训练端按格内数量做交叉熵，q 的最后一维是 K=0 到 4 的五类概率。

```python
logits, q = model(model_input)
k = F.pixel_unshuffle(target[:, None].float(), 2).sum(1).long()
loss_k = F.nll_loss(q.reshape(-1, 5).clamp_min(1e-8).log(), k.reshape(-1))
loss = criterion(logits.float(), target.float()) + 0.2 * loss_k
```

这段以公式清晰为主。测速时将固定的 s 和 levels 存为模块 buffer，沿用[前篇附录 A](./SChanger-small源码解析与轻量化创新实验设计.md)的方式，同样记录状态计算的耗时。部署只需边缘概率时可以省去返回 q 的矩阵乘法。

</details>

<details>
<summary>仅训练时分开数量与位置梯度</summary>

```python
def mixed_loss(z, target, project=True, dy=0, dx=0):
    # z [B,1,H,W], target [B,H,W], H and W even
    def pack(v):
        v = v[..., dy:v.size(-2)-dy, dx:v.size(-1)-dx].float()
        return F.pixel_unshuffle(v, 2).movedim(1, -1).reshape(-1, 4)

    with torch.autocast(device_type=z.device.type, enabled=False):
        u, y = pack(z), pack(target[:, None])
        k = y.sum(-1).long()
        keep = (k > 0) & (k < 4)
        u, y, k = u[keep], y[keep], k[keep]
        if not project:
            loss = F.binary_cross_entropy_with_logits(u, y, reduction="sum")
        else:
            a = u.mean(-1, keepdim=True)
            r = u - a
            # 数量梯度只通过均值传回。
            v = a + r.detach()
            shared = F.binary_cross_entropy_with_logits(v, y, reduction="sum")
            states = ((torch.arange(16, device=u.device)[:, None] >>
                       torch.arange(4, device=u.device)) & 1).float()
            valid = states.sum(-1)[None, :] == k[:, None]
            score = (r @ states.T).masked_fill(~valid, -torch.inf)
            loc = (score.logsumexp(-1) - (y * r).sum(-1)).sum()
            loss = shared + (loc - loc.detach())
        return loss / (4 * keep.sum().clamp_min(1))
```

使用 A2 原返回格式。先将 dy、dx 固定为 0。随机起点实验每批等概率取四种组合之一，两组使用同一份起点序列。取 1 时从对应轴首尾各去掉一个像素。

```python
logits = model(model_input)
loss = criterion(logits.float(), target.float())
loss = loss + 0.1 * mixed_loss(logits[:, :1], target, project=True, dy=0, dx=0)
```

对照组只改为 `project=False`。批内没有混合格时，额外损失为零，六路主损失照常训练。

</details>

**已实测的实现性质。** CPU FP32 随机输入 batch 2，256²。四位置头 1,108 个参数，选择器 193 个。只对选择损失反传时，四位置头没有梯度。β 为零时，联合层输出与原始 logits 的最大绝对差为 6.56×10⁻⁷。另对 16 种真值逐一配随机 logits，额外 BCE 与分开梯度版本的前向值均为 0.99246174。去除平均因子后，格内梯度和最大差小于 2.4×10⁻⁷，单个位置梯度最大变化约 0.324。四种分格起点反传均有限。这里检验的是公式和实现是否吻合。

## 附录 B　复现 LEVIR-CD 数量、排序和局部校正实验

<details>
<summary>从作者检测权重与 val.zip 生成全部 A1 原始分数</summary>

在[原仓库][repo]的实验副本中，保留原类全部权重结构以便严格读取检测权重。仅在双流 `forward` 的第四次 `outputs.append` 之后直接返回下面的结果，跳过末级和 sigmoid。

```python
return self.head6(torch.cat(outputs + [torch.zeros_like(outputs[0])], dim=1))
```

将[作者检测权重][ckpt]放在仓库的 `weights/` 下，将[验证集压缩包][val]放在仓库根目录。该脚本和下一段按顺序运行。每个原图编号对应一个元组，含 16 对切片的 logits 与真值，各为 `[16,256,256]`。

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


def read_pairs():
    with torch.inference_mode():
        for n in range(1,65):
            a,b,y = [get_tiles(n,d) for d in ("A","B","label")]
            out = np.empty((16,256,256),dtype=np.float32)
            for i in range(16):
                out[i] = net((a[i:i+1],b[i:i+1]))[0,0].numpy()
            yield out, y[:,0].numpy()
    z.close()

pairs = read_pairs()
```

</details>

<details>
<summary>复现第 3.2、3.3 和 3.6 节的核心数字</summary>

格内顺序固定为左上、右上、左下、右下。四个真值干预读数按 0 到 1 输出。分组对照的 0、1、2 对应混合格过半、正收益过半、累计正收益，每项按百分数依次输出全图和混合格 F1。式中 `50ΔTP−23ΔN` 等于第 5.2 节 ρ=0.92 的收益乘 25，用整数比较符号。

```python
def pack(t):
    return t.reshape(-1,128,2,128,2).transpose(0,1,3,2,4).reshape(-1,4)

def diagnose(pairs):
    mixed_u, mixed_y = [], []
    base = np.zeros(3, dtype=np.int64)
    hist = np.zeros((2,700,7), dtype=np.int64)
    for i,(z,y) in enumerate(pairs):
        u, g = pack(z), pack(y).astype(bool)
        k = g.sum(1)
        m = (k>0) & (k<4)
        mixed_u.append(u[m])
        mixed_y.append(g[m])
        a = u>0
        base += [(a & g).sum(), (a & ~g).sum(), (~a & g).sum()]

        mu, span = u.mean(1), np.ptp(u,axis=1)
        b = u>mu[:,None]
        r = abs(mu)/(span+1e-6)
        ri = np.searchsorted([.1,.2,.3,.4,.5,.75,1,1.5,2],r,side="right")
        si = np.searchsorted([.25,.5,1,2,4,8],span,side="right")
        idx = (((mu>0)*10+ri)*7+si)*5+a.sum(1)
        dt = (b & g).sum(1) - (a & g).sum(1)
        dn = b.sum(1) - a.sum(1)
        cols = [np.ones(len(k)),m,50*dt>23*dn,dt,dn,dt*m,dn*m]
        for j,v in enumerate(cols):
            hist[i%2,:,j] += np.bincount(idx,weights=v,minlength=700).astype(np.int64)

    u, g = np.concatenate(mixed_u), np.concatenate(mixed_y)
    a = u>0
    k, n = g.sum(1), a.sum(1)
    ok = np.where(g,u,np.inf).min(1)>np.where(g,-np.inf,u).max(1)
    print("mixed, rank, count, rank only", len(k),ok.sum(),(k==n).sum(),(ok & (k!=n)).sum())
    print("count error and pixel error", abs(k-n).sum(), (g!=a).sum())
    for j in (1,2,3):
        print(j, np.bincount(n[k==j],minlength=5),ok[k==j].mean())
    tp, fp, fn = base
    mix = np.array([(a & g).sum(), (a & ~g).sum(), (~a & g).sum()])
    t0, fp0, _ = base - mix
    p = tp + fn
    def f(t,n):
        return 2*(t0+t)/(p+t0+fp0+n)
    order = np.argsort(-u,axis=1,kind="stable")
    d = np.take_along_axis(u,order,axis=1)
    hits = np.take_along_axis(g,order,axis=1).cumsum(1)
    hits = np.c_[np.zeros(len(k),int),hits]
    allowed = np.c_[np.ones(len(k),bool), d[:,:3]>d[:,1:],np.ones(len(k),bool)]
    rows = np.arange(len(k))
    print("order oracle", f(np.minimum(k,n).sum(),n.sum()))
    print("true K", f(hits[rows,k].sum(),k.sum()))
    print("perfect mixed", f(k.sum(),k.sum()))
    val = .9
    for _ in range(20):
        obj = 2*hits-val*np.arange(5)
        j = np.where(allowed,obj,-np.inf).argmax(1)
        new = f(hits[rows,j].sum(),j.sum())
        if abs(new-val)<1e-12:
            break
        val = new
    print("threshold oracle", new)

    for method in range(3):
        change = np.zeros(4,dtype=np.int64)
        for fold in (0,1):
            size, mixed, pos, t, count = hist[fold,:,:5].T
            use = (2*mixed>size, 2*pos>size, 50*t>23*count)[method]
            change += hist[1-fold,use,3:].sum(0)
        for cm,(dt,dn) in zip([base,mix],change.reshape(2,2)):
            print(method, 200*(cm[0]+dt)/(cm.sum()+cm[0]+dn))

diagnose(pairs)
```

</details>

[tarlow]: https://arxiv.org/pdf/1210.4899#page=2
[choose]: https://proceedings.neurips.cc/paper_files/paper/2012/file/84fdbc3ac902561c00871c9b0c226756-Paper.pdf#page=2
[bern]: https://www3.stat.sinica.edu.tw/statistica/oldpdf/A7n44.pdf#page=2
[olsson]: https://openaccess.thecvf.com/content_iccv_2013/papers/Olsson_Partial_Enumeration_and_2013_ICCV_paper.pdf#page=4
[potts]: https://ai.stanford.edu/~pawan/publications/KKT-CVPR2007.pdf#page=5
[arnab]: https://arxiv.org/pdf/1511.08119
[predict]: https://proceedings.mlr.press/v80/brukhim18a/brukhim18a.pdf#page=2
[rank]: https://www.jmlr.org/papers/volume24/22-0712/22-0712.pdf#page=5
[spm]: https://www.mdpi.com/2072-4292/9/3/284
[isam]: https://www.mdpi.com/2072-4292/9/4/360
[river]: https://www.mdpi.com/2220-9964/6/12/383
[khan]: https://faculty.sist.shanghaitech.edu.cn/faculty/hexm/papers/cd_ijcai17.pdf#page=3
[dtfs]: https://www.dqxxkx.cn/article/2023/1560-8999/1560-8999-25-11-2268.shtml
[fsd]: https://www.mdpi.com/2076-3417/16/9/4240
[eocd]: https://arxiv.org/abs/2602.05882
[sc]: https://arxiv.org/html/2503.20734
[duc]: https://arxiv.org/pdf/1702.08502#page=3
[dups]: https://arxiv.org/pdf/1903.02120#page=4
[patch]: https://people.csail.mit.edu/menze/papers/dvorak_15_cnnTumor.pdf#page=3
[prn]: https://arxiv.org/pdf/2211.06560#page=7
[see]: https://openaccess.thecvf.com/content/CVPR2022/papers/Han_SeeThroughNet_Resurrection_of_Auxiliary_Loss_by_Preserving_Class_Probability_Information_CVPR_2022_paper.pdf#page=4
[schro]: https://proceedings.mlr.press/v172/schroeter22a/schroeter22a.pdf#page=3
[acnp]: https://arxiv.org/pdf/2407.08528#page=3
[rasch]: https://www.psychoco.org/2010/slides/Hatzinger.pdf#page=9
[abl]: https://arxiv.org/pdf/2102.02696#page=4
[forward]: https://github.com/zhouziyu-cn/SChanger/blob/main/cd/SChanger.py#L463-L535
[ckpt]: https://huggingface.co/Zy-Zhou/schanger/blob/main/schanger_small_levir.pth
[val]: https://huggingface.co/datasets/satellite-image-deep-learning/LEVIR-CD/tree/main
[norm]: https://github.com/zhouziyu-cn/SChanger/blob/main/evaluation/normalization/levir.json
[fscore]: https://proceedings.neurips.cc/paper_files/paper/2014/hash/5c0314ec1b57fcd36bbb013f3f025868-Abstract.html
[build]: https://github.com/zhouziyu-cn/SChanger/blob/main/cd/SChanger.py#L362-L447
[cargo]: https://www.mdpi.com/2072-4292/18/22/3912
[train]: https://github.com/zhouziyu-cn/SChanger/blob/main/train.py#L578-L585
[config]: https://github.com/zhouziyu-cn/SChanger/blob/main/training_configs.json
[pre]: https://huggingface.co/Zy-Zhou/schanger/blob/main/schanger_small_pretrain.pth
[eval]: https://github.com/zhouziyu-cn/SChanger/blob/main/evaluation/README.md
[lps]: https://arxiv.org/pdf/2210.08001#page=10
[mer]: https://openaccess.thecvf.com/content/WACV2026W/CV4EO/papers/Chen_Enhancing_Remote_Sensing_Change_Detection_via_Masked_Edge_Reconstruction_WACVW_2026_paper.pdf
[repo]: https://github.com/zhouziyu-cn/SChanger
[loss]: https://github.com/zhouziyu-cn/SChanger/blob/main/train.py#L319-L335
[loop]: https://github.com/zhouziyu-cn/SChanger/blob/main/train.py#L439-L488
