# 全监督 RGB 遥感二值变化检测进展与轻量化研究路线

**调研截至 2026 年 12 月 26 日** · 重点覆盖 2024–2026 年论文、预印本与作者实现

## 1. 选题建议

**建议做百万参数以内的变化检测。用 SChanger-small 衡量精度，TinyCD 衡量更小的模型能做到什么，再用一套简单的预训练孪生 U-Net 检查同机速度。** 论文主问题可以收紧到一个具体取舍。把高分辨率阶段改成单路后，怎样减少轻微错位造成的误报，同时保住小建筑？已有研究比较过融合位置，提前合并本身很难单独支撑创新。

先跑 LEVIR-CD 与 SYSU-CD，再用 WHU-CD 的固定划分验证建筑变化。第四套按主张选择。研究错位用 S2Looking，研究跨区域部署用 FOTBCD-Binary。CDD 适合补充季节干扰结果。若预算只够两套数据，就把 LEVIR 与 SYSU 上的精度、误差分组和同机延迟做扎实。

| 研究决策 | 建议 | 依据 |
|---|---|---|
| 要不要找一个 baseline？ | 主基线负责改结构，资源更小和结构更简单的模型负责检验这项改动是否值得 | [SChanger-small][sc] 仅 0.607M 参数，变化类 F1 在 LEVIR-CD 为 92.45，在 SYSU-CD 为 84.58。它是强精度对照，最快模型要在目标设备上选 |
| 要不要换两三个模块、重构一套网络？ | 先定位最耗时的层和最常见的错误。一次只改一个会影响判断的因素 | 假如改了预训练、增强和解码器才提高 0.5 个点，仍需分开测出解码器贡献了多少 |
| 要不要一直刷到 SOTA？ | **精度要追，轻量化优先争取同等精度下更快，或同等速度下更准。** 绝对最高分用来估计差距 | [SChanger][sc] 从 small 扩至 base，参数约为原来的 3.9 倍，LEVIR-CD 提高 0.42 个点，SYSU-CD 反而低 0.41 个点 |
| 第一轮做到什么程度？ | 与同预算、已做简单推理优化的原版比，先争取单对中位延迟下降 15%，两套主集各自 F1 损失不超过 0.3 个点 | 25% 作为进阶目标。延迟、指标容差均为项目决策值，依据和取舍见第 5 节 |

**范围。** BCD 指输入同一区域的两期普通光学 RGB 图像，输出变化／未变化掩膜。每个目标数据集用完整训练集的像素级二值标注训练。进入 BCD 训练前，模型至少有一个实际参与前向计算的主干或特征提取分支载入既有预训练权重。可微调或冻结，新增预测头可随机初始化。预训练可来自 ImageNet、单时相遥感分割、自监督视觉模型等。只拿已经训完的 BCD 权重跑测试，不能证明满足初始化条件。教师有预训练、学生从头训练的结果也不计入轻量主表。

## 2. SOTA 有多高，哪些数字能直接作为参照

各表精度单位均为 %，差值用百分点。F1 和 IoU 默认指**变化类**。报告高分回答“文献中做到过多高”，可对照结果回答“按我手里的数据该和谁比”。单看数据集名字无法确定后者。

### 2.1 四个核心数据集

| 数据集 | 本次查到的高位报告 F1 / IoU | 有明确划分的参考 F1 / IoU | 轻量参照 F1 | 对研究难度的判断 |
|---|---|---|---|---|
| LEVIR-CD | **93.70 / 88.20**，[BMD-CD][bmd] | 92.87 / —，[SChanger-base][sc]。92.77 / 86.51，[SemDINO][sem] | small **92.45** | 强基线已在 92 以上。单次 +0.1 很难说明结构有效，边界和小目标更有鉴别力 |
| SYSU-CD | **86.66 / 76.45**，[AERNet-CD][aer] | 86.12 / 75.62，[AdaDINO][ada]，主干输入放大至 512² | small **84.58** | 多类地物变化更复杂。与 AdaDINO 相差 1.54 个点，适合研究误报与漏检的取舍 |
| WHU-CD | **96.00 / 92.30**，[BMD-CD][bmd] | 95.86 / 92.05，[PeftCD][peft]，762 对测试。94.18 / 89.00，[ChangeDINO][din]，2,760 对测试 | small **93.15**，2,760 对测试 | 不同切片清单会改变难度。选定版本后再谈差距 |
| CDD / CDD-CD | **99.00 / 97.90**，[BMD-CD][bmd] | 98.48 / 97.01，[PeftCD][peft]，SAM2 + Adapter | small **95.75**，base **97.62** | 高分区间很窄，超小模型仍有改善空间。适合作季节干扰补充实验 |

small 和 base 均指 SChanger。表中比例统一换为百分数，破折号表示该表未给出。**四个最高参考值来自两篇论文，无法拼成同一测试协议下的 SOTA。** 若要在论文中写“同条件最优”，须同时对齐测试清单、预训练资源、分辨率、推理方式和变化类指标。

- [BMD-CD v2][bmd] §4.1–4.2、表 1–3 使用 ImageNet-1K 预训练 Swin-T、时序 Mamba 和多步扩散细化。[作者标注已获 WACV 2027 接收](https://arxiv.org/abs/2609.27149)。主文把详细划分指向补充材料 S7 和表 S12，未能核对其逐集清单。论文还报告 LEVIR、WHU 在 3 像素容差下的边界 F1 为 87.7、91.4。
- [AERNet-CD][aer] §3–4、表 1 采用 PVT 与冻结的 DINOv3，训练裁块 256²。另报 LEVIR 93.51 / 87.81、WHU 94.29 / 89.20。正文没有列齐三套训练、验证、测试数量。全网 248.32M 参数、每对 669.10 GFLOPs，适合参考精度。
- [PeftCD][peft] 表 II–IX 的最佳行跨了不同配置。WHU 和 SYSU 用 DINOv3 + LoRA，CDD 用 SAM2 + Adapter。同样用 DINOv3 + LoRA 时，CDD 的 IoU 为 95.58。[训练说明][peftcode]列出了两套初始化文件。论文把 LEVIR 原图数按训练／验证／测试写作 445 / 128 / 64，后两项与常用顺序相反，其 LEVIR 分数单独看。
- [ESIFCD，IEEE Access 2025][esif]报告 LEVIR 93.19、SYSU 83.48、WHU 95.30、CDD 95.95。下游用全监督掩膜，初始化来自 Inria 建筑提取，预训练还使用无标注图像。其 LEVIR 训练为 15,000 轮，另用 400 轮训练多头融合门控。该结果对精度有参考价值，训练资源须单列。

### 2.2 先认清手里的数据

| 数据集和出处 | 常见训练 / 验证 / 测试数量 | 研究中最有用的区别 |
|---|---|---|
| [LEVIR-CD 官方页](https://justchenhao.github.io/LEVIR/) | 637 对 1024² 原图，445 / 64 / 128。非重叠切 256² 后为 7,120 / 1,024 / 2,048 | 0.5 m，建筑新增和消失。先按原图分组再切，避免相邻块跨集合。道路或植被变化未必是正类 |
| [SYSU-CD 官方仓库](https://github.com/liumency/SYSU-CD) | 20,000 对 256²，12,000 / 4,000 / 4,000 | 香港 0.5 m 航片，涵盖建筑、道路、植被、施工及海上建设等。对 LEVIR 成立的“抑制植被变化”规则在这里可能漏报 |
| [WHU-CD 的预处理说明][sce] | 同一对大幅航片存在多套切法，见下表 | 新西兰基督城的建筑变化。邻近切片共享城区纹理，随机划块与空间留出回答的问题不同 |
| [CDD 原始论文 §4.3][cdd] | 10,000 / 3,000 / 3,000，256² | 本文将 CDD-CD 解释为季节变化 CDD，也常称 SVCD。7 对源影像做人工标注，另 4 对人工添加目标。围绕目标旋转裁剪，原图数量远小于切片数量 |

**WHU-CD 主实验建议固定使用 HANet 版。** 它与 SChanger 作者发布的评测流程一致。文献对“原始划分”的描述存在分歧。[MTP][mtp]在变化检测实验中采用自行随机切分，[Corley 等][real]则明确使用其取得的训练区和测试区。因此应报告来源、空间划分方法和测试对数。即使数量相等，也可能选中了不同切片。

| 训练 / 验证 / 测试，均为 256² | 论文与变化类 F1 / IoU | 复现方式 |
|---|---|---|
| 4,536 / 504 / 2,760 | [ChangeDINO][din] 94.18 / 89.00，[SemDINO][sem] 94.12 / 88.89 | [SChanger 评测说明][sce]明确使用 `WHU-CD256-HANet`，可据此确定文件来源。另两篇论文给出相同数量 |
| 5,947 / 743 / 744 | [FAF-CD][faf] 95.50 / 91.40，[ViT4CD-L][vit] 95.41 / 91.22，[TinyCD][tiny] 91.74 / 84.74 | ViT4CD 采用 BiFA 发布的切片。TinyCD 描述为非重叠切片后随机划分 |
| 约 6,096 / 762 / 762 | [PeftCD][peft] 95.86 / 92.05，[AdaDINO][ada] 95.30 / 91.02 | 对标此组时保留实际文件清单和划分出处，不用随机重分来凑数量 |
| 5,334 / 762 / 1,524 | [MTP 表 VIII][mtp] 中 InternImage-XL + U-Net 为 95.59 / —，ViT-L + RVSA 为 94.75 / — | 256² 非重叠切片后随机按 7∶1∶2 分。这里的 762 是验证对数 |
| 训练区内再留 10% 作验证，另有测试区 | [Corley 等][real]基于其所用的训练、测试区域重新评测 | 用于检验换区域后能否维持精度，单独成表 |

### 2.3 还能加哪些 RGB 数据集

| 数据集 | 公开结果和条件 | 什么时候值得加 |
|---|---|---|
| [LEVIR-CD+][s2] | 985 对原图，常见 256² 训练 / 测试 10,192 / 5,568。[ESIFCD][esif] 报 F1 **87.89**。[AdaDINO 表 I][ada] 报 **87.78 / 78.21**，SChanger-small 为 86.20 | [数据论文][s2paper]将其定义为 LEVIR 的扩展，两者不能作为完全独立的跨域证据。无独立验证集时从训练原图中留出并说明 |
| [S2Looking][s2] | 5,000 对侧视图，原图 3,500 / 500 / 1,000。[ESIFCD][esif] F1 **70.10**，[BMD-CD 表 3][bmd] **69.23 / 52.94**，[Changen2][chg] 全监督微调后 F1 69.10，SChanger-small 为 68.20 | 检验视角差、视差和稀疏小建筑。二值任务把新增与拆除标签取并集，区分全量与近天底子集 |
| [FOTBCD-Binary][fot] | 法国 27,871 对 512² RGB 航片，0.2 m。在 25 个省训练，另 3 个省留作验证和测试。HybridSiam-CD 在该集训练和测试的 IoU 为 **81.80** | 验证跨地区表现。训练标签由地形矢量数据生成，验证和测试经人工核验。使用 [Binary 版本][fotcode] 检测建筑新增和拆除 |
| CLCD 耕地变化 | [ChangeFlow 表 2 与附录][flow]用 1,440 / 480 / 480 块 256² 图像，F1 **84.50**。预训练 DINOv3-L，5 步求解、5 次采样集成 | 如果论文声称适用于不同地物，用它检验能否识别耕地变化。集成成本计入推理 |
| [JL1-CD][jl] | 5,000 对亚米级图。[TriFusion-CD 表 1][tri]采用 4,000 / 1,000 训练／测试，**79.54 / 66.04**。预训练 MobileSAM 与 CLIP，内部还使用类别词表和自动提示 | 适合按变化面积分组验证。该结果另有语言先验，单列为扩展参考 |
| DSIFN-CD | [BMD-CD 表 1][bmd] 报 **97.80 / 95.70**，具体清单待对齐。另一个[统一基准表 3][bench]用随机 60 / 20 / 20，ImageNet 预训练 U-Net SiamConc 报 **85.69 mIoU** | 城市地表多类型变化。两种指标和划分均不同，不能用前后两个数估计方法进步 |

### 2.4 四套数据上的六指标原表

[DCAFNet，Remote Sensing 2026，§4、表 2–5、11–12][dcaf] 使用 ImageNet 预训练 MobileNetV2，四套数据都报告了六项指标。下表是一种方法的完整结果，适合作为自己实验表的模板。WHU 使用 7,434 对切片随机按 8∶1∶1 划分。

| 数据集 | Precision | Recall | F1 | IoU | OA | κ × 100 |
|---|---:|---:|---:|---:|---:|---:|
| LEVIR-CD | 92.77 | 90.79 | **91.75** | 84.76 | 99.17 | 91.33 |
| SYSU-CD | 86.45 | 79.41 | **82.78** | 70.62 | 92.21 | 77.76 |
| WHU-CD | 96.30 | 92.50 | **94.37** | 89.33 | 99.49 | 94.11 |
| CDD | 98.00 | 98.50 | **98.25** | 96.57 | 99.58 | 98.01 |

SYSU 上 Precision 比 Recall 高 7.04 个点。如果自己的基线也出现这种差距，先看漏掉了哪些变化。继续压制误报，可能把细路和小建筑一起抹掉。

### 2.5 换一个测试场景，排名还成立吗？

**视角能改变结论。** [S2Looking 发布论文表 3–4][s2paper]中，BiT 在完整数据上 F1 为 61.85，在 ±15° 近天底子集上为 77.38，两套实验相差 15.53 个点。STANet-PAM 在 LEVIR-CD+ 上比 DTCDSCN 高 1.71 个点，在 S2Looking 上却低 11.30 个点。该论文沿用了各模型的默认训练方式和不同输入尺寸，这里只用于判断数据难度。

**建筑变化在新地区也可能失效。** [FOTBCD 表 4][fot]采用冻结的 DINOv3-SAT 和 ImageNet 预训练 ResNet34，统一训练 50,000 步。每行仅在左侧数据集训练，三列均为变化 IoU（%）。

| 训练来源 | 测法国 FOTBCD-Binary | 测 LEVIR-CD+ | 测 WHU-CD |
|---|---:|---:|---:|
| FOTBCD-Binary | **81.80** | 29.84 | 69.74 |
| LEVIR-CD+ | 30.03 | **73.65** | 54.32 |
| WHU-CD | 34.17 | 21.27 | **89.39** |

**连是否冻结编码器都可能选反。** [DLV-CD 表 7][dlv]中，用 WHU 训练时，全量微调的域内 F1 为 77.43，冻结为 77.19。直接迁移至 LEVIR 时，全量微调为 68.57，冻结为 72.27。建议在源域验证集选模并固定阈值，互测建筑数据。只要主张跨区域有效，就为迁移结果单列一张表。

## 3. 近年的进展改变了哪些研究选择

### 3.1 从预训练中获得什么

| 路线 | 代表工作与证据 | 对轻量化的启发 |
|---|---|---|
| 只保留有用的浅层 | [TinyCD][tiny] 截取 ImageNet 预训练 EfficientNet-B4 的前几层。表 6 中拼接卷积版为 368,468 参数、1.75 GFLOPs、LEVIR F1 91.06，原版为 285,128、1.45、91.05 | 少约 22.6% 参数、17.1% 运算，F1 相差 0.01。这是轻量化取舍的直接例子 |
| 扩大时空感受野 | [ChangeMamba 2024 表 III][cm]用状态空间模型交互两期信息，[官方实现][cmcode]载入 ImageNet 预训练 VMamba。SYSU 上 Tiny / Small / Base 的 F1 为 81.29 / 82.83 / 83.11 | 先确定错误是否真的需要远距离信息，再考虑引入扫描算子。其 LEVIR 实验使用的是带加号的版本 |
| 把预训练任务做得更接近变化检测 | [SChanger 2025 表 XV][sc]先用 Inria 单时相建筑提取权重初始化。相同模型换成 WHU-Mix 预训练，LEVIR 为 92.56 对 92.87，SYSU 为 84.05 对 84.17。[Changen2][chg]则先学习合成时序变化 | 比较预训练来源时锁定网络与训练步数。新数据更多，迁移到目标任务的收益仍需要测量 |
| 同一架构换预训练 | [MTP 表 VIII][mtp]中 InternImage-XL + U-Net 以 ImageNet 初始化时，WHU / LEVIR / CDD 的 F1 为 95.33 / 92.46 / 98.37。再经遥感多任务预训练为 95.59 / 92.54 / 98.33 | 分别变化 +0.26、+0.08、−0.04。若结构只涨零点几个点，必须先控制初始化差异 |
| 使用冻结的视觉基础模型 | [ChangeDINO][din]把 DINOv3 的语义信息与轻骨干的空间细节结合。[ViT4CD 2026 表 I][vit]只用简洁的时相拼接、绝对差和卷积完成比较 | 强特征配简单解码器是有竞争力的对照。可把大模型留在训练端，当作教师 |
| 学习如何比较和定位变化 | [ChangeJEPA 项目表 1][jepa]固定 I-JEPA 初始化和解码器，比较直接匹配与预测后再比较。SYSU 的 P 从 84.26 到 86.37，R 从 85.34 到 85.22，F1 从 84.80 到 85.79 | 增益主要来自减少误报。好的消融能指出方法修复了哪一类错误 |
| 把速度或稳定性作为主要结果 | [AdaDINO 表 V][ada]在 A800 上把每层 16 个前馈块保留 6 个，吞吐从 11.00 到 15.48 对/秒，SYSU F1 从 86.12 到 85.29。[FAF-CD][faf]还比较了不同扰动下的性能 | 同一模型可提供多个运行点。报告加速伴随的精度变化，也报告轻微错位、亮度变化下的退化 |

### 3.2 轻量模型应该对标谁

精度列为各论文的变化类 F1。参数为全网规模，运算量照录各自论文。不同论文对乘加、插值和特殊算子的计数不同，部署结论以同机重测为准。

| 模型 | BCD 训练前的权重 | 总参数 M | 原报 GFLOPs | LEVIR | SYSU | WHU（测试对数） | CDD |
|---|---|---:|---:|---:|---:|---:|---:|
| [TinyCD][tiny] | ImageNet，截断 EfficientNet-B4 | 0.285 | 1.45 | 91.05 | — | 91.74（744） | — |
| [FIFLNet][fifl] | ImageNet-1K，截断 EfficientNet-B7 | 0.56 | 1.66 | 91.51 | 82.19（7∶1∶2） | — | — |
| [SChanger-small][sc] | Inria 建筑提取 | **0.607** | 6.242 | **92.45** | **84.58** | 93.15（2,760） | 95.75 |
| [SChanger-base][sc] | 同上 | 2.370 | 18.275 | 92.87 | 84.17 | 93.20（2,760） | 97.62 |
| [TRSR-Net][trsr] | ImageNet，MobileNetV2 | 4.25 | 3.99 | 91.66 | 84.25 | — | — |
| [EAFH-Net][eafh] | ImageNet，MobileNetV2 | 4.81 | 2.93 | 91.74 | 84.28 | 95.07（762） | — |
| [ESIFCD][esif] | Inria，另用无标注图像预训练 | 17.68 | 12.33 | 93.19 | 83.48 | 95.30（未列数量） | 95.95 |
| [DCAFNet][dcaf] | ImageNet，MobileNetV2 | 27.61 | 50.17 | 91.75 | 82.78 | 94.37（随机 8∶1∶1） | 98.25 |
| [ViT4CD-B][vit] | 冻结 DINOv3-B | 89.13 | 111.75 | 92.33 | 84.64 | 95.28（744） | — |
| [ViT4CD-L][vit] | 冻结 DINOv3-L | 306.70 | 347.06 | 92.34 | 84.91 | 95.41（744） | — |

**百万参数以内，SChanger-small 是优先复现的精度基线。** 同一架构覆盖四套主数据和两套扩展数据，有可追溯的初始化、训练配置和评测脚本。若追求极低运算量，TinyCD 和 FIFLNet 更值得先看。FIFLNet 两套数据均按 7∶1∶2 划分，SYSU 结果不能直接减去上表的 6∶2∶2 成绩。若目标设备允许约 4M 参数，可加 TRSR-Net 与 EAFH-Net。

[TRSR-Net 主实验与表 2][trsr]采用 40,000 步、batch 32、256² 输入。RTX 4080 上 batch 1 为 26.79 ± 4.11 ms/对，峰值 GPU 已分配显存 41.46 MiB。同文另有从零训练的五种子实验，这里只取明确预训练的主实验。

三种“轻”要分开写。ViT4CD-B 只训练 3.47M 参数，部署仍需 89.13M。EAFH-Net 比 small 参数多但原报运算量低。DCAFNet 表 12 中 ChangeMamba 为 45.74 GFLOPs、14.40 ms，DCAFNet 为 50.17 GFLOPs、6.14 ms。只给参数表或 FLOPs 表都无法说明实际响应时间。

### 3.3 一套统一评测给出的反例

[2026 年十数据集基准的表 2–4][bench]在同一评测框架中对比多种模型。下表只取 ImageNet-1K 初始化的四个模型。精度为该文的 **mIoU**，速度为单 GPU、每批一对 256² RGB 图的延迟。没有把该文包含其他模态的十集均值当作 RGB 成绩。

| 该文实现 | 参数 M | 单对延迟 ms | SYSU mIoU | CDD mIoU | LEVIR-CD+ mIoU |
|---|---:|---:|---:|---:|---:|
| CGNet | 33.68 | **6.02** | 72.79 | 79.24 | 55.92 |
| TinyCD | **0.29** | 9.30 | 72.98 | 85.01 | 72.54 |
| U-Net SiamConc | 40.35 | 10.39 | 76.56 | **94.07** | **74.78** |
| ChangeViT | 20.66 | 24.47 | **77.74** | 92.43 | 73.17 |

在这套实现里，CGNet 的权重远多于 TinyCD，单对推理却更快。U-Net SiamConc 仅比 TinyCD 多用 1.09 ms，SYSU 的 mIoU 高 3.58 个点。该文 LEVIR-CD+ 使用随机 60 / 20 / 20，不能与 10,192 / 5,568 那组拼榜。它也没有测 SChanger。**如果设备限制是模型文件大小，优先和 TinyCD 比。如果限制是响应时间，至少加一个预训练 U-Net 或 CGNet 同机测速。**

## 4. 六个指标怎么测，怎样判断提分有效

按整套测试集累加像素级混淆矩阵，正类为变化。TP 为正确检出的变化，FP 为误报，FN 为漏报，TN 为正确识别的未变化。令 `N = TP + FP + FN + TN`。

| 指标 | 计算，先用 0–1 小数 | 回答的问题 |
|---|---|---|
| Precision | `TP / (TP + FP)` | 报出来的变化有多少是真的 |
| Recall | `TP / (TP + FN)` | 实际变化找到了多少 |
| F1 | `2TP / (2TP + FP + FN)` | 精确率和召回率的综合表现 |
| IoU | `TP / (TP + FP + FN)` | 变化区域的交并比 |
| OA | `(TP + TN) / N` | 全部像素有多少判对 |
| Cohen’s κ | `(OA − Pe) / (1 − Pe)` | 扣除随机一致性后的表现 |

`Pe = [(TP + FP)(TP + FN) + (TN + FN)(TN + FP)] / N²`。展示时前五列乘 100，κ 若乘 100 要标在表头。保留无变化切片上的误报，忽略标签按数据集定义剔除。

- **同一组计数下，F1 与 IoU 排序完全相同。** `IoU = F1 / (2 − F1)`，例如 F1 为 92% 时 IoU 约为 85.19%。逐图平均或跨随机种子平均后，不宜用一个均值反推另一个均值。
- **确认是变化类。** [Rolih 等，表 S1][rol]在同一组预测上，LEVIR 变化类 F1 为 91.5，两类平均 mF1 为 95.5。SYSU 对应 82.1 和 88.6。mIoU 同理。[ChangeFlow 数据统计][flow]中 LEVIR 未变化像素占 95.3%，全判未变化就能取得很高 OA，同时变化召回为零。
- **先量波动。** [Rolih 等，§III-B、补充材料 S4][rol]中，Swin-T 三个随机种子的 LEVIR F1 为 91.0 ± 0.1，SYSU 为 82.0 ± 0.2。自己的基线要独立测量。例如，三个配对增益为 +0.4、−0.2、+0.1，平均 +0.1 只说明结果有波动。
- **比较最接近的简化版。** [DCAFNet 表 8][dcaf]在 LEVIR 上的线性门控已达 91.68，完整 DGFI 得到 91.75。评价这个门控的直接增益是 0.07 个点，不能把整套网络的提升都归给它。

## 5. 建议课题与实验设计

### 5.1 已有工作做到哪里，研究问题还剩什么

| 已有工作 | 已经验证的内容 | 对选题的约束 |
|---|---|---|
| [STCD 表 8][stcd] | 比较输入端拼接、编码后融合、独立解码后再融合，文中编码后融合更好 | 改变融合层级已有先例，需说明合并时保留了哪些信息 |
| [LightCDNet，Remote Sensing 2023][lcdn]、[BTC][rol] | 前者使用预训练 MobileNetV2、分层特征融合和单路反卷积解码。后者对共享编码特征按层相减，再用 UPerNet 解码 | 共享编码加单路解码可以直接作为对照 |
| [FACDNet 表 6][facd] | ImageNet-1K 预训练模型在 LEVIR 上，绝对差、有符号差、正负方向分开表示分别为 91.92、91.95、92.04 F1 | 单纯替换差分函数已有相近实验。更有用的问题是跨尺度相加时，哪些信息被抵消了 |
| [ESIFCD][esif]、[TRSR-Net][trsr] | 分别研究了可重参数化大核、多头门控，以及双时相响应融合、上下文与边缘校准 | 大核、门控、边缘分支都要和简单替代方案等成本比较 |

[官方 SChanger 网络][scnet]有五级解码。每一级都保留两路特征，用时相融合模块 TFM 产生该尺度的变化图，再把五张图送入 `head6`。共享权重只存一份，但同一层要处理两期特征。**可检验的问题是高分辨率双路计算省掉后，粗尺度和细尺度的变化方向相反时，应保留两份证据，还是让它们互相抵消？**

### 5.2 计算开销与本机前向试验

按[作者训练代码][sctrain]中的 small 通道数 `[8, 16, 32, 40, 48, 48]` 和网络结构搭建等尺寸的 PyTorch 前向原型。原型有 607,305 个参数。每对 256² 输入的卷积乘加约 5.358 GMAC，其中 `decoder4 + decoder5` 为 1.749 GMAC，占 32.6%。将这两级的双路计算变成单路，解码块本身可省 0.875 GMAC。共享参数不会随执行次数减半。

| 前向原型 | 与双路结构相比的改动 | 卷积 GMAC/对 | CPU 中位数 ms/对 | 四分位区间 ms | 中位延迟变化 |
|---|---|---:|---:|---:|---:|
| A 双路 | 两期分别经过共享层 | 5.358 | 1,203.8 | 1,156–1,354 | 基准 |
| B 合批 | 两期沿 batch 维合批过编码器和共享解码块，时相交互仍分开 | 5.358 | 1,214.1 | 1,147–1,360 | +0.9% |
| C 末两级单路 | 保留 Bi4、Bi5 的双路交互，跳接特征求差后再送入单路解码 | 4.467 | 1,000.3 | 923–1,104 | −16.9% |
| D 跳接也改单路 | 在 C 的基础上，将跳接差分前移至 Bi4、Bi5 之前，后两级注意力也按单路计算 | 4.008 | 880.0 | 824–1,002 | −26.9% |
| E 单路配合批 | D 加上其余共享双路层的合批 | 4.008 | 944.0 | 863–1,020 | −21.6% |

**先训练 C。** 它保留原先的双时相注意力，更容易判断精度损失来自哪里。D 还改变了注意力的输入，适合另做对照。B 在本机没有明显加速。C 的结果支持把 15% 作为首轮目标，把 25% 留给进一步压缩的版本。

**测量条件。** 本机报告为 Intel Core i7-9750H，PyTorch 2.9.0 CPU，4 个算子内线程、1 个算子间线程，FP32，评估与推理模式。固定一对合成 RGB 张量，batch 1，每轮随机排列五种前向，每种预热 10 次、计时 40 次，取各自中位数相对 A 的变化。C–E 在首次合并时先对深层两路求绝对差再上采样，最后两级预测头跳过双输入 TFM。卷积计数含压缩激励分支，未计归一化、插值、激活和逐元素操作，与论文原报 GFLOPs 分列。

这组试验只测结构开销，使用随机权重，没有训练或测量 F1。绝对时间受运行环境影响，不能外推到 GPU 或边缘设备。文末附可复现的前向代码。

### 5.3 隔离跨尺度差分抵消

选最后一级做机制实验。保留前四级和 `Bi5`，令 `d = U(A4) − U(B4)`，其中 `U` 是原有的双线性上采样，`A4、B4` 为两期第 4 级解码特征。令 `s = A5_skip − B5_skip`，两项是 `Bi5` 处理后的跳接特征。比较两个同通道的单路输入。

- **先分别取绝对值**，`X = abs(d) + abs(s)`。保留两个尺度的变化幅度。
- **先相加再取绝对值**，`Y = abs(d + s)`。允许反向差分抵消。

同号时两者相同。异号时 `X − Y = 2 × min(abs(d), abs(s))`。例如一个通道上粗层差分为 +3、细层为 −2，X 为 5，Y 为 1。如果这个位置对应轻微错位的屋顶轮廓，Y 可能减少误报。如果它对应一栋小建筑，Y 也可能漏检。为隔离这个因素，X 和 Y 都先完成上采样，不能把 `U(abs(A4−B4))` 当作 `abs(d)`。第 5.2 节的速度试验与这里的机制实验用途不同。

```mermaid
flowchart TD
    A["第 4 级两期解码特征"] --> B["先分别上采样，再求有符号差 d"]
    C["Bi5 处理后的两期跳接特征"] --> D["求有符号差 s"]
    B --> E["X 分别取绝对值再相加"]
    D --> E
    B --> F["Y 相加后取绝对值"]
    D --> F
    E --> G["任选一种输入，单路 decoder5"]
    F --> G
    G --> H["末级预测和原来四级预测一起送入 head6"]
    H --> I["全图 F1、小目标召回、边界误报"]
```

*图 1　最后一级的两种对照。X 和 Y 分别训练、分别部署，推理时只运行一条。*

[源码的 LFTM](https://github.com/zhouziyu-cn/SChanger/blob/main/cd/SChanger.py#L43-L68) 已能处理单张量。把 X 或 Y 送入 `decoder5`，保留 `head5` 的 3×3 预测层和 `head6`，沿用原来的多尺度监督。全局 `single_stream=True` 用于单图预训练，不能直接用它代替双时相输入。末级对称也不保证之前的网络对交换时相完全不变。

**怎样验证解释。** 用固定的原版基线提取 d、s，按通道对 `X−Y` 求均值，得到每个像素的抵消量。按训练集分位数确定高抵消区域，对所有候选使用相同分组，并在真实边界、未变化背景和小目标内分别看 FP、FN。比较 X 与 Y 在干净输入和单侧偏移下的区别。如果收益与抵消量没有对应关系，或仅靠阈值变化就能复现，保留观察到的速度结果，不把改善归因于差分抵消。

**大模型蒸馏作为备选。** 如果剩下的问题是阴影、纹理误报，先确认 [ChangeDINO][dincode] 在相同划分的验证集上能正确处理这些样本。教师固定，只对训练图生成软目标，学生独立载入 Inria 权重并始终接受真实掩膜监督。比较常规像素蒸馏和仅对教师判断正确的困难背景蒸馏，另设无教师的困难负例加权对照。部署只保留学生。教师生成成本计入训练时间。已有 [MTKD-CD][jl] 按变化面积分配教师、[LEDGNet][edge] 做多尺度边缘蒸馏，单独使用“大模型教小模型”不足以说明新意。

### 5.4 怎样决定继续做还是停

| 实验 | 应控制的变量 | 决定下一步的证据 |
|---|---|---|
| 基线与速度对照 | 先训练原版，评估时另测合批，再训练等延迟的窄双路解码器。编码器沿用同一初始化 | 给出速度、精度和误差位置。训练时合批会影响 BatchNorm 统计，单纯测速只在评估态切换 |
| 前移融合位置 | 把 `head5` 里拼接、1×1 卷积、层归一化、GELU 这套操作前移到 `decoder5` 之前，按通道调整投影 | 作为保留融合方式的对照，用来区分提前融合与更换算子带来的收益 |
| 末级 X 与 Y | 固定 Bi5、插值方式、解码器宽度、预测头和训练步数 | 等成本下谁更少误报，谁更少漏小目标。记录三种子的配对差值 |
| 扩到两级 | 采用胜出的末级规则，再比较保留和简化 Bi4、Bi5。在两路首次合并后，后续层只处理单路深层特征 | 对照第 5.2 节的 C 与 D，判断加速是否值得对应的精度变化 |
| 可选蒸馏 | 对同一学生比较无蒸馏、难例加权、全图蒸馏、选择性蒸馏 | 等召回率比较误报，同时报告固定阈值主结果 |

**两种有价值的结果，选一种主张即可。** 下列阈值用于安排项目时间，学界没有统一的录用分数线。

- **速度优先。** 全网按 1M 参数以内设计。以同机同预算下原版和等价合批版中更快的一个为基准，首轮争取单对中位延迟下降 15%，进阶目标 25%。LEVIR、SYSU 各自 F1 损失控制在 0.3 个点以内，并检查小目标召回。假如基线复现到论文水平，对应约 **92.15 / 84.28**。如果只复现到 91.8 / 83.7，就按这组实测值算相对变化，并报告与论文的差距。
- **精度优先。** 匹配参数规模，延迟增加不超过 5%，争取主攻数据集的平均 F1 提高 0.5 个点，另一主集基本持平。按原文 small 推算，单集目标为 LEVIR **92.95** 或 SYSU **85.08**。若主张改善边界，预先规定边界指标和速度约束，允许全图 F1 持平。

两条路线都先用验证集筛选。最终将 A、最强简单对照、最终方案在相同三个种子上配对重训，报告每个种子的差值及均值 ± 标准差。若提升与波动相当、不同种子频繁反向，增加种子或收窄结论。跨数据集都不占优、速度也没改善时，停止叠模块，回到误差分析。

### 5.5 给轻量化增加三组有解释力的测量

**延迟与资源。** 首轮默认单卡、batch = 1、每次两张 3×256×256，单尺度、单次前向，关闭测试时增强（TTA）。记录设备、框架版本、精度模式、是否编译。用推理模式预热 100 次，正式测量 1,000 对，GPU 计时用 CUDA Events 并同步。报告中位数、P95 毫秒/对、吞吐量、峰值推理显存、总参数、可训练参数和每对图的 GMACs。按 1 MAC = 2 FLOPs 换算乘加部分，单独注明未统计的算子。共享参数只计一次，两期前向都计运算。内部放大、滑窗重叠或多步采样都计入时间。另测一张 1024² 原图对从切块到拼回掩膜的耗时。如主张端侧可用，还要在目标 CPU 或边缘设备实测。

**小目标与边界。** 推理时按原图拼回再算连通域，只有切片时注明统计单位。用训练集确定面积分组，例如 ≤64、65–256、>256 像素。对每组真实变化区域，统计被正确找回的变化像素占比和区域数量，另报 1、3 像素容差的边界 F1。边界匹配分别计算落在真值边界容差内的预测边界比例，以及反向匹配比例，再取调和平均。

[AdaDINO 表 IV][ada]给出了为什么要保留完整掩膜的实证。在 SYSU 排除 2 像素边界带后，F1 从 86.12 升到 87.95，但 69 个面积为 1–16 像素的变化区域中有 65 个被完全排除。排除边界可用于定位错误，主结果仍用全图。

**伪变化与泛化。** 将第二期图分别做单独亮度扰动和水平平移 1、2、4 像素。以第一期坐标系的原标签为准，平移后只计共同有效区。对同一有效区记录干净与扰动 F1 的差及未变化像素误报率。把人工扰动结果与真实侧视数据结果分开。若要主张跨域泛化，另做 LEVIR 训练、WHU 测试，固定源域阈值和权重，目标域不调参。这一列与逐集全监督微调分开报告。

## 6. 第一轮实验可以直接怎样开始

### 6.1 先对齐预训练权重和数据

在 [SChanger 作者仓库][screpo]中，`train.py` 的 `--model small` 对应 [training_configs.json][sccfg] 的 `weights/pretraining/schanger_small_pretrain.pth`。[训练脚本][sctrain]默认在创建优化器之前加载初始化权重，缺本地文件时尝试按配置下载。看启动日志中的 `Initialized from` 和缺失键，确认共享编码器确实被载入。改了预测头可以有新增参数。每个新结构和随机种子都从同一份预训练权重开始。

三个集合分别按 `train/A、train/B、train/label` 组织，`val` 和 `test` 同理，三者文件主名对应。LEVIR 训练保留 445 对原图，由训练脚本在线随机裁成 256²。建议把 64 对验证图预切成 1,024 对非重叠块，因为训练中的验证直接读取原尺寸，而[单独评测脚本][sceval]按 256² 分块。测试可保留 128 对原图。SYSU 使用现成 256² 切片。两期与标签做相同几何变换，掩膜用最近邻插值。

**两个容易混淆的权重。** `evaluation/evaluate.py` 默认读取的是已完成 BCD 训练的模型，适合复核数据和指标。`train.py` 的初始化文件来自单时相预训练。论文表 VIII 的 small 在 WHU 为 93.15，作者在[评测说明][sce]中用已发布权重复测得到 93.5141。写表时把论文值、权重复测值、自己重训的均值分列。

### 6.2 用相同更新次数筛选想法

作者配置采用 batch 8、AdamW、学习率 0.0005、权重衰减 0.0002、预热后余弦衰减、EMA、BCE + Dice。每轮每对训练样本抽一次，末尾不足一批时丢弃。由[配置][sccfg]和[加载器][sctrain]可算出下表。预训练本身的成本另算。

| 数据集 | 每轮更新 | 作者配置 | 建议首轮筛选 | 预热 / 验证间隔 |
|---|---:|---:|---:|---:|
| LEVIR 原图训练 | 445 ÷ 8 向下取整为 55 | 12,000 轮，660,000 次 | 900 轮，49,500 次 | 45 / 50 轮 |
| SYSU 切片训练 | 12,000 ÷ 8 = 1,500 | 450 轮，675,000 次 | 33 轮，49,500 次 | 2 / 3 轮 |

两边的完整训练更新次数接近。若改用 7,120 张预切块训练 LEVIR，每轮会变成 890 次更新，照抄 12,000 轮会把预算放大约 16 倍。短程筛选只在相同训练预算下比较方案。入围后延长训练，确认相对优势在收敛后仍然存在。

**短训筛选建议统一关闭 EMA，完整复现恢复作者设置。** [训练代码][sctrain]在加载预训练权重后复制出指数移动平均模型（EMA），每 8 步更新一次，衰减率 0.9998，从第一个优化步开始。49,500 步共更新 6,188 次，展开递推式后，初始参数的直接系数为 `0.9998^6188 ≈ 0.2900`，新预测头的初始值也在其中。这个比例描述参数加权，不能换算成 F1 损失。默认验证与 `best.pth` 使用 EMA，`last.pth` 的 `state_dict` 保存在线权重。短训两组统一用 `--no-ema`，有潜力的方案再与基线一同恢复默认 EMA 完整训练。

在作者仓库根目录、依赖已安装且数据按上文准备好时，建议从这两条命令起步。数据路径为示例。 改轮数时，预热轮数必须小于总轮数，并同步调整验证间隔。

```powershell
python train.py --dataset levir-cd --model small --data-root ./data/LEVIR-CD --epochs 900 --warmup-epochs 45 --eval-interval 50 --no-ema --seed 36 --output-dir ./outputs/levir-small-s36
python train.py --dataset sysu-cd --model small --data-root ./data/SYSU-CD --epochs 33 --warmup-epochs 2 --eval-interval 3 --no-ema --seed 36 --output-dir ./outputs/sysu-small-s36
```

训练按验证集变化类 F1 选择 `best.pth`。主比较固定概率 > 0.5 判变化。正式对比可用 36、42、73 三个种子，分别保存输出。完整复现时去掉上面两条命令中的 `--epochs`、`--warmup-epochs`、`--eval-interval` 和 `--no-ema`，另设输出目录。确定结构和预算后再评估测试集。下例评估原版 small 的指定权重，完整训练须换成相应路径。改过结构的模型要用相应构造函数加载，沿用同一套评测逻辑。

```powershell
python evaluation/evaluate.py --dataset levir-cd --model small --data-root ./data/LEVIR-CD --checkpoint ./outputs/levir-small-s36/best.pth --threshold 0.5
```

若算力紧张，可先用 [TinyCD 源码][tinycode]做低成本对照。默认启用预训练、允许主干微调。[训练脚本][tinytrain]为 LEVIR 和 WHU 给了不同学习率，且将 PyTorch、Python 和 NumPy 种子固定为 42。多次启动默认脚本不会形成独立种子。跨模型比较时，保留作者原配结果，再设统一预算的重训结果。

## 7. 论文更新很快，怎样安排研究节奏

**第一阶段先拿到可信的误差和耗时分布。** 第 1 周用作者权重对齐数据读取、变化类 F1 和速度，启动两套主集的基线训练。分别看误报面积最大、漏检最多、边界最差的验证样本，确认损失来自小目标、错位还是地物类别混淆。

**第 2–3 周先确定哪一步值得改。** 在目标设备上比较原版、等价合批与单路方案，再做末级前移融合、X 和 Y 三个对照。把抵消量最大的区域与真实变化及误报叠在一起看。若现象只在人工平移上成立，优先补真实视差数据。教师蒸馏留到确认教师确实减少错误后再做。

**第 4 周起做外部验证。** 固定结构后扩到 WHU 和 CDD。主张错位鲁棒性时加 S2Looking，主张地理泛化时加 FOTBCD-Binary。正式结果至少包含同机精度与延迟对照、配对种子消融、按目标大小和边界分组的结果，以及具有代表性的误报和漏检图。各阶段按实际算力顺延。

每周固定半小时查看 [arXiv 相关新稿](https://arxiv.org/search/?query=remote+sensing+change+detection&searchtype=all&order=-announced_date_first)、[CVF 会议论文](https://openaccess.thecvf.com/)、IEEE TGRS、ISPRS JPRS 和作者仓库。检索时轮换下面三组关键词。

- `"binary change detection" "LEVIR-CD" "SYSU-CD" pretrained`
- `"remote sensing change detection" lightweight latency distillation`
- `"change detection" "S2Looking" misregistration boundary small objects`

读新论文先看初始化和数据划分，再看最接近的消融与部署成本。遇到相近资源下更快更准的模型，把它加入对照。若新论文已经验证相同假设，检查它有没有覆盖小目标退化、真实视差和跨区域泛化。每月集中更新一次论文对照表，投稿前按同一口径再更新一次。

## 8. 证据范围与局限

- 本文是面向选题的定向综述。论文原表、预印本、作者评测与本机前向试验分开报告。第 5.2 节为手工搭建的结构原型，操作调度和内存分配可能与作者实现不同。它只用于筛选候选路径。没有做数据集训练、目标 GPU 测速或同协议全模型复测，训练示例与精度目标仍需实验验证。
- [SMD-Net §4.1、图 12](https://www.mdpi.com/2072-4292/14/7/1580)展示了其所用 CDD 训练和测试切片之间的空间重叠。CDD 高分只能说明对应版本上的结果，跨区域能力需独立实验支持。
- [Corley 等 §3.2][real]讨论了 WHU 的预处理风险，但其所引 [ChangeFormer issue #52](https://github.com/wgcban/ChangeFormer/issues/52) 的 164 / 192 指向 **DSIFN** 的一份清单。该比例不能归给 WHU，也不能推广到全部 DSIFN 版本。实际使用时核对源图归属和训练、测试样本清单，保留划分出处。
- [SChanger][sc] 用额外的建筑标签做预训练。相同网络换权重、不同网络换预训练任务、额外使用教师，回答的是三个不同问题。凡要归因给新结构，主对照应使用同一份初始化、同一训练预算和同一测试流程。

## 9. 优先阅读与复现入口

| 目的 | 建议阅读顺序 |
|---|---|
| 建立强基线 | [Rolih 等的训练与评测研究][rol] → [SChanger 表 III–VIII、XI、XV][sc] → [训练预设][sccfg]与[评测数据来源][sce] |
| 判断轻量化价值 | [TinyCD 表 6][tiny] → [DCAFNet 表 8、12][dcaf] → [ViT4CD 表 I][vit] |
| 找误差分析和新对照 | [ChangeJEPA 表 1][jepa] → [AdaDINO 表 IV–V][ada] → [BMD-CD 表 1–3][bmd] |
| 查重与选研究问题 | [STCD 表 8][stcd] → [FACDNet 表 6][facd] → [ESIFCD 原刊](https://doi.org/10.1109/ACCESS.2025.3612956) |
| 设计跨域实验 | [S2Looking 表 3–4][s2paper] → [FOTBCD 表 4][fot] → [DLV-CD 表 7][dlv] |
| 对照代码 | [SChanger][screpo] · [TinyCD](https://github.com/AndreaCodegoni/Tiny_model_4_CD) · [ChangeMamba][cmcode] · [ChangeDINO][dincode] · [PeftCD][peftcode] |

## 附录　复现第 5.2 节的 CPU 结构试验

<details>
<summary>展开 Python 代码。依赖 PyTorch 与 NumPy，无需数据集</summary>

保存代码后在独立 Python 进程中运行。A–E 对应第 5.2 节的五种前向路径。先统计卷积 MAC 并对照合批前后的输出，再移除计数钩子并随机交错计时。每行输出依次是延迟的第 25、50、75、95 百分位数（毫秒）和相对 A 的中位延迟变化（%）。原型以同一组参数切换路径，未调用的模块仍在内存中，因此只报告原型 A 的参数量。

```python
from collections import defaultdict
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(4)
torch.set_num_interop_threads(1)
torch.manual_seed(36)
C = [8, 16, 32, 40, 48, 48]


def conv_block(i, o, k, g=1, end=False):
    return nn.Sequential(
        nn.Conv2d(i, o, k, padding=k // 2, groups=g, bias=False),
        nn.BatchNorm2d(o, eps=0.001),
        nn.Identity() if end else nn.SiLU(),
    )


class LocalBlock(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        h = 6 * i
        self.expand_dw = nn.Sequential(conv_block(i, h, 1), conv_block(h, h, 3, h))
        self.se = nn.Sequential(
            nn.Conv2d(h, i // 4, 1), nn.SiLU(), nn.Conv2d(i // 4, h, 1), nn.Sigmoid()
        )
        self.project = conv_block(h, o, 1, end=True)
        self.short = i == o

    def forward(self, x):
        t = self.expand_dw(x)
        y = self.project(self.se(t.mean((2, 3), keepdim=True)) * t)
        if self.short:
            y += x
        return y


class TemporalFusion(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.p = nn.Conv2d(c * 2, c, 1)
        self.g = nn.Parameter(torch.ones(c))
        self.b = nn.Parameter(torch.zeros(c))
        self.a = nn.GELU()

    def forward(self, x):
        u = self.p(torch.cat(x, 1))
        m = u.mean(1, keepdim=True)
        v = (u - m).pow(2).mean(1, keepdim=True)
        t = (u - m) / torch.sqrt(v + 1e-6)
        return self.a(self.g[:, None, None] * t + self.b[:, None, None])


class AttentionBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.bn = nn.BatchNorm2d(c)
        self.proj = nn.Sequential(nn.Conv2d(c, c, 1), nn.GELU())
        self.m = TemporalFusion(c)
        self.att = nn.Sequential(
            nn.Conv2d(c, c, 5, 1, 2, groups=c),
            nn.Conv2d(c, c, 7, 1, 9, groups=c, dilation=3),
            nn.Conv2d(c, c, 1),
        )
        self.out = nn.Conv2d(c, c, 1)
        self.s = nn.Parameter(torch.full((c,), 0.01))
        self.r = nn.Parameter(torch.full((c,), 0.01))
        self.mlp = nn.Sequential(
            nn.BatchNorm2d(c),
            nn.Conv2d(c, 4 * c, 1),
            nn.Conv2d(4 * c, 4 * c, 3, 1, 1, groups=4 * c),
            nn.GELU(),
            nn.Conv2d(4 * c, c, 1),
        )

    def forward(self, f):
        a = [self.bn(t) for t in f]
        p = [self.proj(t) for t in a]
        gate = self.att(self.m([t.clone() for t in p]) if len(f) == 2 else p[0])
        v = [self.out(t.clone() * gate) + z.clone() for t, z in zip(p, a)]
        y = [x + self.s[:, None, None] * t for x, t in zip(f, v)]
        return [x + self.r[:, None, None] * self.mlp(x) for x in y]


class TimingModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.rgb = conv_block(3, 8, 3)
        self.encoder = nn.ModuleList()
        self.decoder = nn.ModuleList()
        self.attention = nn.ModuleList()
        self.mix = nn.ModuleList()
        self.heads = nn.ModuleList()
        for a, b in zip(C, C[1:]):
            self.encoder.append(nn.Sequential(LocalBlock(a, b), LocalBlock(b, b)))
            self.decoder.append(nn.Sequential(LocalBlock(b, b), LocalBlock(b, a)))
            self.attention.append(AttentionBlock(b))
            self.mix.append(TemporalFusion(a))
            self.heads.append(nn.Conv2d(a, 1, 3, padding=1))
        self.final = nn.Conv2d(5, 1, 1)

    def forward(self, A, B, mode):
        merge_enc = mode in ["B", "E"]
        x = [torch.cat([A, B])] if merge_enc else [A, B]
        x = [self.rgb(t) for t in x]
        skips = []
        for j, layer in enumerate(self.encoder):
            x = [layer(F.max_pool2d(t, 2) if j else t) for t in x]
            skips.append(list(x[0].chunk(2)) if merge_enc else x)
        y = []
        maps = []
        for j in (4, 3, 2, 1, 0):
            skip = skips[j]
            if j < 2 and mode in ["D", "E"]:
                skip = [(skip[0] - skip[1]).abs()]
                if len(y) == 2:
                    y = [(y[0] - y[1]).abs()]
            v = self.attention[j](skip)
            if j < 2 and mode == "C":
                v = [(v[0] - v[1]).abs()]
                if len(y) == 2:
                    y = [(y[0] - y[1]).abs()]
            if y:
                v = [
                    F.interpolate(t, scale_factor=2, mode="bilinear", align_corners=True) + s
                    for t, s in zip(y, v)
                ]
            if len(v) == 2 and merge_enc:
                y = list(self.decoder[j](torch.cat(v)).chunk(2))
            else:
                y = [self.decoder[j](s) for s in v]
            mask = self.heads[j](self.mix[j](y) if len(y) == 2 else y[0])
            maps.append(F.interpolate(mask, (256, 256), mode="bilinear", align_corners=True))
        return self.final(torch.cat(maps, 1)).sigmoid()


net = TimingModel().eval()
u, v = [torch.randn(1, 3, 256, 256) for k in range(2)]


@torch.inference_mode()
def measure():
    print(
        torch.__version__,
        torch.get_num_threads(),
        sum(p.numel() for p in net.parameters()),
        flush=True,
    )
    values = {}
    modes = "ABCDE"
    for m in modes:
        calls = defaultdict(int)

        def record(name, layer, x, out):
            calls[".".join(name.split(".")[:2])] += out.numel() * layer.weight[0].numel()

        hooks = [
            layer.register_forward_hook(
                lambda layer, x, out, name=name: record(name, layer, x, out)
            )
            for name, layer in net.named_modules()
            if isinstance(layer, nn.Conv2d)
        ]
        values[m] = net(u, v, m)
        for hook in hooks:
            hook.remove()
        print(m, sum(calls.values()), dict(calls) if m == "A" else "", flush=True)
    print(
        "AB,DE errors",
        float((values["A"] - values["B"]).abs().max()),
        float((values["D"] - values["E"]).abs().max()),
        flush=True,
    )
    samples = {m: [] for m in modes}
    r = random.Random(36)
    for k in range(50):
        for m in r.sample(modes, len(modes)):
            t = time.perf_counter_ns()
            result = net(u, v, m)
            elapsed = (time.perf_counter_ns() - t) * 1.0e-6
            if k >= 10:
                samples[m].append(elapsed)
    for m in modes:
        a = np.asarray(samples[m])
        print(
            m,
            np.percentile(a, [25, 50, 75, 95]),
            "median change %",
            round(100 * (np.median(a) / np.median(samples["A"]) - 1), 2),
        )


measure()
```

</details>

[sc]: https://arxiv.org/html/2503.20734
[screpo]: https://github.com/zhouziyu-cn/SChanger
[sce]: https://github.com/zhouziyu-cn/SChanger/blob/main/evaluation/README.md
[scnet]: https://github.com/zhouziyu-cn/SChanger/blob/main/cd/SChanger.py#L432-L498
[sccfg]: https://github.com/zhouziyu-cn/SChanger/blob/main/training_configs.json
[sctrain]: https://github.com/zhouziyu-cn/SChanger/blob/main/train.py
[sceval]: https://github.com/zhouziyu-cn/SChanger/blob/main/evaluation/evaluate.py
[bmd]: https://arxiv.org/html/2609.27149v2
[sem]: https://arxiv.org/html/2606.09772v4
[aer]: https://www.mdpi.com/2072-4292/18/24/4358
[ada]: https://arxiv.org/html/2608.07982
[peft]: https://arxiv.org/html/2509.09572
[peftcode]: https://github.com/dyzy41/PeftCD
[din]: https://arxiv.org/html/2511.16322
[dincode]: https://github.com/chingheng0808/ChangeDINO
[cdd]: https://isprs-archives.copernicus.org/articles/XLII-2/565/2018/isprs-archives-XLII-2-565-2018.pdf#page=3
[faf]: https://arxiv.org/html/2606.03114v1
[vit]: https://arxiv.org/html/2612.32889v1
[tiny]: https://arxiv.org/pdf/2207.13159
[tinycode]: https://github.com/AndreaCodegoni/Tiny_model_4_CD/blob/main/models/change_classifier.py
[tinytrain]: https://github.com/AndreaCodegoni/Tiny_model_4_CD/blob/main/training.py#L186-L239
[real]: https://arxiv.org/pdf/2402.06994
[s2]: https://github.com/S2Looking/Dataset
[chg]: https://arxiv.org/html/2406.17998
[flow]: https://arxiv.org/html/2605.15375v3
[jl]: https://arxiv.org/abs/2502.13407
[tri]: https://www.mdpi.com/2072-4292/18/10/1572
[bench]: https://arxiv.org/html/2608.28247v1
[dcaf]: https://www.mdpi.com/2072-4292/18/16/2763
[cm]: https://arxiv.org/html/2404.03425
[cmcode]: https://github.com/VisionMamba/MambaCD
[jepa]: https://buddhi19.github.io/ChangeJEPA/
[eafh]: https://piurilabs.di.unimi.it/Papers/tgrs24tris.pdf
[rol]: https://arxiv.org/html/2507.03367
[edge]: https://isprs-annals.copernicus.org/articles/XI-3-2026/133/2026/isprs-annals-XI-3-2026-133-2026.html
[esif]: https://www.researchgate.net/publication/395783034_ESIFCD_A_Dual-Temporal_Cross-Domain_Fusion_Network_for_Remote_Sensing_Change_Detection
[mtp]: https://arxiv.org/pdf/2403.13430#page=10
[s2paper]: https://www.mdpi.com/2072-4292/13/24/5094
[fot]: https://arxiv.org/html/2601.22596v1
[fotcode]: https://github.com/abdelpy/FOTBCD-datasets
[dlv]: https://www.mdpi.com/2072-4292/18/16/2789
[fifl]: https://castjournals.cast.org.cn/joweb/zgtxtxxb/CN/1329401729717744282
[trsr]: https://link.springer.com/article/10.1007/s44443-026-01358-2
[stcd]: https://www.tandfonline.com/doi/full/10.1080/10095020.2022.2157762
[lcdn]: https://www.mdpi.com/2072-4292/15/4/928
[facd]: https://www.mdpi.com/2079-9292/15/11/2416
