# QuadTally-CD 网络命名与重名调研

**正式名称采用 QuadTally-CD，中文名为四像素格联合解码变化检测网络。** 论文和图表中保留连字符，代码类名写作 `QuadTallyCD`。A5 继续作为实验编号，便于对应前期结果。

## 名字和网络结构的关系

[最新 A5 方案](./SChanger-small之A5同召回下纯背景误报与纯变化漏检的联合优化研究.md)最有辨识度的地方，是在一个 2×2 格内一起回答两个问题。**有几个像素发生了变化？具体是哪几个？**

- **Quad** 指一格中的四个像素位置。每个位置有变化和未变化两种状态，整格共有 16 种二值组合。
- **Tally** 指格内变化像素的计数 K，取值为 0 到 4。网络给 16 种组合打分，从同一分布得到数量概率与四个位置的变化概率。
- **CD** 指 Change Detection，明确任务是双时相遥感图像变化检测。计数单位是像素，整图输出仍是二值变化掩膜。

以 K=2 为例，四个位置中选两个共有六种排布。数量分支能调整这六种排布作为一组的权重，位置分数决定组内哪种排布更可信。这正是[数量与位置联合解码](./SChanger-small局部变化像素数量与位置联合解码专项研究.md)的关键。

最新的双向纠错延续了这一区分。第二个视图提供格均值的变化，原视图的混合格概率限制向下修正，四个位置之间的分数差保持不变。后续若将纠错能力蒸馏回单次前向，名称仍能准确描述核心解码结构。若最终取消四位置联合建模、改用普通独立像素头，就需要重新判断名称是否贴切。

## 候选与重名情况

| 候选 | 对应含义 | 公开使用情况与取舍 |
|---|---|---|
| **QuadTally-CD** | 四像素格内的变化像素计数 | 未检出同名论文模型或 GitHub 仓库。短名出现在[图形渲染代码讨论](https://git.magicbean.dev/MagicBeanDev/Longshot/pulls/705)和 [SQL 示例](https://www.sqlservercentral.com/forums/topic/subtotal-help-in-recursive-query)中。视觉计数领域有 [TallyQA](https://arxiv.org/abs/1810.12440)，是视觉问答数据集。完整名称辨识度高 |
| **CountPos-CD** | Count 与 Position，数量和位置 | 未检出同名变化检测模型。已有 [CountPos](https://github.com/m-asjedh/CountPos) 和 [countPos](https://github.com/digitaIfabric/countPos) 仓库。机制表达直白，适合将来扩展到不同格大小的版本 |
| **CountShift-CD** | 数量信息引导整格分数平移 | 未检出同名变化检测模型。突出最新的纠错机制，但读者可能理解为直接预测数量差，且基础版并不需要双视图 |
| **CountLoc-CD** | 计数与定位 | 未检出同名变化检测模型。短名 [countloc](https://pypi.org/project/countloc/) 是代码行数统计工具，Loc 也容易让人联想到目标定位 |
| **GridCP-CD** | 格内 Count 与 Position | 检索到 [gridcp](https://arxiv.org/abs/2608.18695)，已用于在线变点检测。同样涉及变化检测，且 CP 容易被读作 change point |
| **QuadCount-CD** | 四像素格计数 | [QuadCount](https://accuris-usa.com/Products/quadcount-automated-cell-counter/) 已是自动细胞计数仪的名称。英文中的 cell 和 count 会进一步加重歧义 |
| **QuadMask-CD** | 四位置掩膜 | [Netflix VOID](https://github.com/Netflix/void-model/blob/main/VLM-MASK-REASONER/README.md) 已使用 quadmask 表示四种语义值的掩膜，容易与四分类混淆 |
| **LCPNet** | Local Count and Position Network | [同名论文](https://arxiv.org/abs/2607.04603)和[官方仓库](https://github.com/Tianfang-Zhang/LCPNet)已用于红外小目标检测，存在视觉模型全名冲突 |

**最有竞争力的两个名字是 QuadTally-CD 和 CountPos-CD。** 前者直接点出四个位置组成的基本单元，读者更容易把名字与结构图对应起来。后者更直接地写出两种预测量，也更适合可变格尺寸。现有 A5 的四个位置、五个数量值、十六种状态都来自固定的 2×2 设计，因此选 QuadTally-CD。论文题名再明确写出位置联合解码，补足短名只强调数量的局限。

## 论文与代码用法

**建议英文题名**

*QuadTally-CD: Joint Decoding of Changed-Pixel Counts and Locations for Lightweight Remote Sensing Change Detection*

**建议中文题名**

《QuadTally-CD：基于局部变化像素数量与位置联合解码的轻量化遥感图像变化检测》

**英文摘要首次介绍**

> We propose QuadTally-CD, a lightweight change detection network that jointly models how many pixels change within each 2 × 2 cell and which pixels they are.

方法部分标明模型以 [SChanger-small](https://github.com/zhouziyu-cn/SChanger) 为基础，保留前四级交互和解码，替换末级双流解码。正文用 QuadTally-CD 指代网络，在实验表中显式区分推理方式。

| 图表写法 | 对应前期方案 | 适用场景 |
|---|---|---|
| QuadTally-CD (base) | A5-17 | 单次前向，含 17 参数局部校准 |
| QuadTally-CD (dual-view) | A5-17 加非对称双向纠错 | 当前推荐的双视图实验，报告实际复查比例和延迟 |
| QuadTally-CD (student) | 单次前向纠错蒸馏 | 拟验证的学生版，训练后单列实测结果 |

推荐仓库名 `QuadTally-CD`，模型文件名 `quad_tally_cd.py`，类名 `QuadTallyCD`。讨论主模型时保留全名，避免缩写成含义不清的 QCD。

## 检索范围与局限

截至 2026 年 12 月 27 日，检索公开网页、学术论文全文索引和 GitHub 仓库名。对首选名与主要备选名额外检索 arXiv、IEEE Xplore、CVF、OpenReview 和 Hugging Face 的公开索引，组合使用 change detection、remote sensing、segmentation 和中文任务词。首选名覆盖 `QuadTally-CD`、`QuadTallyCD`、`QuadTally` 和 `Quad-Tally` 等写法。

未检出同名模型只代表本次公开检索结果。未公开项目与尚未收录的论文无法覆盖。双视图已做冻结特征实验，学生版仍待训练，现阶段不把单次推理速度或精度优势写进名称。
