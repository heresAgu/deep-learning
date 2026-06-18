# ViT（Vision Transformer）深度讲解

---

## 1. 为什么需要 ViT？

在 ViT 之前，计算机视觉领域一直被 CNN 统治。CNN 虽然成功，但也有固有问题：

| 问题 | 说明 |
|------|------|
| **感受野有限** | CNN 通过堆叠卷积层逐步扩大感受野，底层只能看到局部 |
| **归纳偏置强** | 默认假设相邻像素关系更密切，不适合所有场景 |
| **全局建模弱** | 相距较远的像素需要深层堆叠才能建立关系 |

**Transformer 在 NLP 的成功**给了启发：Self-Attention 天然能建模长距离依赖，且没有 CNN 的归纳偏置约束。
**那可不可能**，将transformer运用在cv领域？

> ViT 的回答：**一张图像就是由 16x16 图像块（Patch）组成的序列**，直接用标准 Transformer Encoder 来处理。

---

## 2. 核心思想：把图像看成序列
图像是二维的 怎么将它变成像文本一样的东西呢？

NLP 中 Transformer 处理''词序列''。ViT 的创新：**把图像切分成固定大小的 Patch，每个 Patch 拉平后当作一个''词''，整张图就是一个''词序列''**。

> **一句话抓住本质：ViT 把''看图''变成了''读句子''——每个 Patch 相当于一个''词''，Transformer 负责理解这些''词''之间的关系。**

---

## 3. ViT 整体架构

ViT 的整体流程：
![vit](image/vit.jpg)
#### 下面通过动图来展示整体流程
![vit6](image/vit6.gif)
**不难发现，Encoder模块和transformer架构大体一致**
**在输入输出部分进行改进：**
>1. **图像分块（Patch）**：将 HxWxC 的图像切分为 N 个 PxPxC 的块
>2. **线性投影（Linear Projection）**：每个 Patch 展平后通过全连接层映射到 D 维
>3. **添加 Class Token**：在序列开头插入可学习的 [CLS] Token
>4. **位置编码（Position Embedding）**：为每个 Patch 添加位置信息
>5. **Transformer Encoder**：标准的多层 Encoder（MSA + MLP + LayerNorm + 残差连接） 
>**注意到 vit不是图片生成 所以不需要Decoder 类似BERT**
>6. **分类头**：取出 [CLS] Token 输出，通过 MLP Head 得到分类结果
### 对于 Encoder Block 结构
![vit4](image/vit4.png)
### 更详细的图稿如下
![vit9](image/vit9.jpg)
### 和transformer类似 不再阐述
>输入 ——> Layer Normalization ——> Multi-Head Self-Attention（MSA）——> 残差连接（+）——> Layer Normalization ——> MLP（两层全连接 + GELU） ——> 残差连接（+） ——> 输出
---

## 4.Embedding 模块 
![vit12](image/vit12.png)
### 整体结构如下图
![vit14](image/vit14.jpg)
### 4.1 Patch Embedding（图像分词）

#### 分块参数

![vit3](image/vit3.jpg)
| 参数 | 典型值 | 含义 |
|------|--------|------|
| 输入尺寸 | 224x224 | 标准 ImageNet 尺寸 |
| Patch 尺寸 (P) | 16x16 | 每个 Patch 大小 |
| Patch 数量 (N) | (224/16)^2 = 196 | 序列长度 |
| 嵌入维度 (D) | 768 | 类似 BERT-base |
| 通道数 (C) | 3 | RGB |

### 具体操作
**对于第一个方法**
>Step 1: 切分 Patch -> (196, 16, 16, 3)
Step 2: 展平 -> (196, 768)  每个 Patch 的 16x16x3 像素拉成一维
Step 3: 线性投影 -> (196, 768)  全连接层映射到 D 维
Step 4: 加位置编码 -> (196, 768)


 **实际实现用第二种方法，效果一致**：
 >用 Conv2d(in_ch=3, out_ch=D, kernel=16, stride=16) 即卷积核实现。其中，卷积核和步长都等于 Patch 尺寸，一次前向得到所有 Patch 的嵌入。

### 4.2  Class Token 与 Position Embedding

####  Class Token
##### 怎么理解为什么需要class token？
>我们打个比方：一个班级的“班长”
想象一下，你有一张图片，你把它切成了 16 个小方块（patch）。每个小方块就像一个学生，各自只知道自己的那一点点内容。
你想要得到一个 “全班的总印象”（整张图片的分类结果）。
你不能直接问某个学生，因为他只知道自己那一小块。
怎么办？你在班里放一个 班长（class token）。
班长一开始什么都不知道（就是一个随机初始化的向量），但他可以跟所有 16 个学生聊天（通过 self-attention），听完所有人的话之后，班长就知道了全班的情况。
最后，你只需要问班长：“咱们班属于哪个类别？” 班长就能告诉你答案。
class token 就是这个班长——它是一个额外的、可学习的虚拟令牌，专门用来汇聚全局信息，然后拿去分类。
##### 具体在 ViT 里是怎么做的？
>第一步：把图片切成 patch，得到 16 个 token
第二步：创建一个 class token（班长）
这个 class token 也是一个向量，长度和每个 patch token 一样（比如 768 维）。它一开始是随机初始化的，没有对应任何实际像素，纯粹是个占位符。
第三步：把 class token 拼到序列最前面，现在序列长度变成了 17。
第四步：加上位置编码，送入 Transformer。
第五步：经过 Transformer 的多层自注意力
在每一层注意力中，class token 的 query 会去关注所有 16 个 patch token（以及自己），从而吸收全局信息。
反过来，patch token 也会关注 class token，但没关系，最终我们只关心 class token 的输出。
第六步：取出 class token 的最终表示
我们把它单独拿出来：cls_repr = output[:, 0, :]。
这个向量现在已经包含了整张图片的全局信息。
第七步：用分类头（一个小 MLP）对这个向量做分类。

最终序列长度：**1（Class Token）+ 196（Patch Tokens）= 197**
*如下图*
![vit7](image/vit7.jpg)
####  Position Embedding

ViT 使用**可学习的一维位置编码**（Learnable 1D Position Embedding）
*如上图*
**注意，位置编码的形状为 (197, D) 与class token拼接完的向量相加**
  
原论文详细解释了Position Embedding的影响
![vit8](image/vit8.jpg)
**并且得到几个结论**
1. 有位置编码效果高于无位置编码
2. 一维位置编码(1-D)、二维位置编码(2-D)、相对位置编码(rel)效果基本一致 ，一维更简单、参数更少。**所以原论文默认使用1-D位置编码**


---
## 5. MLP Head 组件
### 整体框架如下
![vitl0](image/vit10.jpg)

## 6. vit-b/16整体模型展示
  [详细解释视频链接](https://www.bilibili.com/video/BV1Jh411Y7WQ/?spm_id_from=333.337.search-card.all.click&vd_source=68fea06af064d640fdbf7ca3bdd7ac03)
<img src="image/vit13.png" width="600" height="auto">
## 7. Transformer Encoder 的参数

### ViT 各规模配置

**一般的vit种类** 
<img src="image/vit2.jpg" width="600" height="auto">
| 模型 | Patch Size | Layers | Hidden D | MLP Dim | Heads | Params |
|------|-----------|--------|----------|---------|-------|--------|
| **ViT-Base** | 16 | 12 | 768 | 3072 | 12 | 86M |
| **ViT-Large** | 16 | 24 | 1024 | 4096 | 16 | 307M |
| **ViT-Huge** | 14 | 32 | 1280 | 5120 | 16 | 632M |

---


## 8. 关于Hybrid model cnn+vit混合模型
视频：[详细解释视频链接]
<img src="image/vit15.png" width="400" height="auto">

## 9. 训练特点

### 9.1 需要大规模数据

ViT 的关键发现：在中规模数据集上效果不如 CNN。

| 数据规模 | ViT vs CNN |
|---------|-----------|
| **小 (1M~10M)** | ViT < CNN（归纳偏置不足） |
| **中 (10M~100M)** | ViT ~ CNN |
| **大 (100M+)** | ViT > CNN（数据充分时学习能力更强） |

**原因**：CNN 有强归纳偏置（局部性、平移不变性），ViT 几乎没有，所有模式需从数据学习。

**关于归纳偏置**： 在建模时引入人的先验经验，不是从数据中学到的。（也就是我们提前设置的规律）
>**对于卷积操作来说**：每一层都有归纳偏置
>1. 局部性：图像特征是局部的 一个卷积核可以提取
>2. 平移不变性：卷积核可以在图片上平移，因为物体不管在图片的什么位置，它的特征不变

>**而对于VIT来说** ：
>1. 只有在第一步切分patch时使用了局部性
>2. 在多个patch用一个线性映射层时使用平移不变性


### 9.2 自监督学习的尝试
尝试采用和BERT一样的预训练方式：MLM 和 NSP
---

## 10. ViT 与 CNN 对比

| 维度 | CNN（如 ResNet） | ViT |
|------|-----------------|-----|
| **感受野** | 局部 -> 全局（逐层扩大） | 全局（第一层即全局） |
| **归纳偏置** | 强（局部性 + 平移不变性） | 弱（几乎没有） |
| **数据效率** | 高（小数据集也能学） | 低（需要大数据） |
| **计算效率** | 通常更省参数 | 需更多数据发挥优势 |
| **长距离依赖** | 弱（需深层堆叠） | 强（Self-Attention 天然处理） |
| **可解释性** | 特征图可视化 | Attention Map 可视化 |

> **一句话：CNN 通过逐步扩大视野来理解图像，ViT 通过一次性看到所有 Patch 的关系来理解图像。**

目前共识：**ViT 及变体已成主流**，CNN 在移动端仍高效，两者正融合（如 ConvNeXt）。

---



## 11. 常见 Q&A

**Q1：为什么用 [CLS] Token 而不是全局平均池化？**

两者效果相近，[CLS] Token 能自适应聚合有用信息，且与 BERT 保持一致更优雅。

**Q2：为什么用一维位置编码而不是二维？**

论文系统比较了多种方案，性能差异很小，一维更简单、参数更少。

**Q3：Patch Embedding 为什么用 Conv2d 实现？**

Conv2d 等价于对每个 Patch 做线性投影，GPU 高度优化，计算效率更高。

**Q4：ViT 能处理更大分辨率吗？**

可以，但需插值位置编码（因为 Patch 数量变了）。Swin Transformer 等改进了多分辨率方案。

**Q5：Attention Map 能告诉我们什么？**

ViT 第一层 Attention 已能捕捉全局结构，低层关注邻近，高层关注语义相关的远距离区域。

---

## 参考资料

- 视频1：[VIT（Vision Transformer）深度讲解 - RethinkFun](https://www.bilibili.com/video/BV15RDtYqE4r/)
- 视频2：[Vision Transformer(vit)网络详解](https://www.bilibili.com/video/BV1Jh411Y7WQ/?spm_id_from=333.337.search-card.all.click&vd_source=68fea06af064d640fdbf7ca3bdd7ac03)
- 论文：Dosovitskiy et al. *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale.* ICLR 2021.
- 扩展阅读：DeiT（Training data-efficient image transformers & distillation through attention）
- 扩展阅读：Swin Transformer: Hierarchical Vision Transformer using Shifted Windows
