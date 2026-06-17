# Transformer 模型完全入门指南

> 参考 3Blue1Brown 系列视频 *"Transformers (Attention is All You Need)"* 与 *"GPT - Attention in Large Language Models"*，面向零基础初学者整理。

---

## 目录

1. [为什么需要 Transformer？](#1-为什么需要-transformer)
2. [核心思想：注意力机制（Attention）](#2-核心思想注意力机制attention)
3. [Query、Key、Value —— 注意力三剑客](#3-querykeyvalue--注意力三剑客)
4. [Self-Attention（自注意力）](#4-self-attention自注意力)
5. [多头注意力（Multi-Head Attention）](#5-多头注意力multi-head-attention)
6. [位置编码（Positional Encoding）](#6-位置编码positional-encoding)
7. [Transformer 整体架构](#7-transformer-整体架构)
8. [为什么说 "Attention is All You Need"？](#8-为什么说-attention-is-all-you-need)
9. [从 Transformer 到 GPT](#9-从-transformer-到-gpt)
10. [常见 Q&A](#10-常见-qa)


## 1. 为什么需要 Transformer？

在 Transformer 出现之前，主要有两种序列建模方法：

| 模型 | 优点 | 缺点 |
|------|------|------|
| **RNN / LSTM** | 天然适合序列数据 | 无法并行，长距离依赖弱，容易梯度消失 |
| **CNN** | 可并行 | 感受野有限，需要堆叠很多层才能看到远处信息 |

**Transformer 的革命性在于：**

- 可以**并行处理整个序列**，训练速度远超 RNN
- 通过**自注意力机制**，任意两个位置的 token 可以直接交互，不存在"距离"问题
- 可扩展性极强——更大的数据 + 更大的模型 = 更好的效果（Scaling Law）

> 3Blue1Brown 说：*"Transformer 的核心洞察是——用成对比较（pairwise comparison）代替一步一步传递信息。"*

---

## 2. 核心思想：注意力机制（Attention）

### 直观理解

想象你在读一句话：

`
"这只猫因为太饿了，所以__它__跳上了桌子。"
`

要理解"它"指代什么，你需要回过头去看"猫"——这就是**注意力**。

Transformer 的注意力机制做的事情非常类似：

> **对每个词，让它"看"所有其他词，然后决定哪些词与它最相关，把这些信息融合进来。**

### 数学表达

\[
Attention(Q, K, V) = softmax(Q @ K^T / sqrt(d_k)) @ V
\]

每个符号的含义我们接下来逐一拆解。


## 3. Query、Key、Value —— 注意力三剑客

3Blue1Brown 用一个非常形象的比喻来解释 Q/K/V：

### 文件检索类比

| 概念 | 类比 | 作用 |
|------|------|------|
| **Query (Q)** | 你在搜索时输入的**查询词** | "我想找什么信息？" |
| **Key (K)** | 每个文件上的**标签** | "我包含什么信息？" |
| **Value (V)** | 文件里的**实际内容** | 最终要提取的信息 |

**流程：**

1. 每个词生成 Q、K、V 三个向量（通过学习得到的权重矩阵映射）
2. 对于某个位置 i，用它的 Q 与所有位置的 K 做点积，得到"相似度分数"
3. 用 softmax 将这些分数归一化成**注意力权重**
4. 用这些权重对 V 做加权求和，得到当前位置的**输出**

`
"我" -> 生成 Q  -> 与"爱"的 K 点积 -> 得分高 -> 注意力权重大
"我" -> 生成 Q  -> 与"你"的 K 点积 -> 得分高 -> 注意力权重大
"我" -> 生成 Q  -> 与"猫"的 K 点积 -> 得分低 -> 忽略
`

### 为什么除以 sqrt(d_k)？

- \(d_k\) 是 Key 向量的维度
- 点积的大小会随维度增大而增大
- 除以 \(sqrt(d_k)\) 是为了把方差控制在合理范围，避免 softmax 进入梯度饱和区

> 3Blue1Brown 的直观解释：
> *"如果点积太大，softmax 会几乎退化为 argmax——只选一个，忽略其余，失去了注意力分布的平滑性。"*

---

## 4. Self-Attention（自注意力）

### 含义

"自"的含义是：**Q、K、V 都来自同一个序列**。

- 每个词与句子中所有其他词计算注意力
- 输出是每个词融合了上下文信息后的新表示

### 无参数 vs 有参数

3Blue1Brown 分两步讲解：

1. **无参数的注意力**（仅 dot product + softmax）—— 只做匹配与重组，没有可学习参数
2. **有参数的注意力** —— 通过线性变换矩阵 \(W_Q\)、\(W_K\)、\(W_V\) 将原始词向量投影到 Q/K/V 空间，这样才能学到有意义的模式

### 计算演示（简化版）

假设序列长度为 3，每个词的向量维度为 4：

`
输入: [x1, x2, x3]
每个 x 乘以 \(W_Q\) 得到 Q: [q1, q2, q3]
每个 x 乘以 \(W_K\) 得到 K: [k1, k2, k3]
每个 x 乘以 \(W_V\) 得到 V: [v1, v2, v3]

对于位置 1:
  得分: q1.k1, q1.k2, q1.k3
  softmax -> [0.5, 0.3, 0.2]
  输出: 0.5*v1 + 0.3*v2 + 0.2*v3
`

输出 z1 已经包含了所有位置的信息，权重由"与位置 1 的相关性"决定。


## 5. 多头注意力（Multi-Head Attention）

### 为什么需要多头？

一个注意力头只能学到一种"相关性"模式。但句子中的关系是多样的：

- 语法关系：主语-动词
- 语义关系：指代消解
- 位置关系：相邻词

**多头注意力**就是并行运行 h 个不同的注意力头，每个头学习不同的关系模式。

### 流程

`
输入 -> 拆成 h 个头
        头1: Q1 K1 V1 -> Attention ->
        头2: Q2 K2 V2 -> Attention ->  拼接 -> 线性投影 -> 输出
        头h: Qh Kh Vh -> Attention ->
`

- 每个头的维度 \(d_k = d_{model} / h\)
- 最后拼接起来，通过一个线性层恢复原始维度

> 3Blue1Brown 形象地说：
> *"多头注意力就像派了多个不同的阅读员，每个人负责关注句子中不同种类的模式。"*

### 可视化（示意）

`
头1: "这[只]猫"     (关注修饰关系)
头2: "猫...它"      (关注指代关系)
头3: "太饿了"       (关注因果关系)
`

---

## 6. 位置编码（Positional Encoding）

### 问题

Self-Attention 是**置换不变**（Permutation Invariant）的：

\[
"我 爱 你" 和 "你 爱 我"
\]

如果不加位置信息，这两个序列在 self-attention 眼中是**完全一样的**！

### 解决方案

给每个词的输入向量加上一个**位置向量**（Positional Encoding）：

\[
input_i = word_embedding_i + position_encoding_i
\]

### 正弦波编码（原始论文方法）

\[
PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
\]

> 为什么用正弦波？
> - 值域在 [-1, 1]，与词嵌入尺度匹配
> - 不同频率的正弦波编码了不同粒度的位置信息
> - 模型可以**外推**到训练时未见过的序列长度

3Blue1Brown 对位置编码的可视化展示非常精彩：每个位置被映射到一个高维空间中的点，相邻位置的编码相近，远处位置的编码不同，形成了一个"位置指纹"。

> 3Blue1Brown 说：
> *"位置编码让每个词都知道自己在序列中的位置——就像摩天大楼里每一层都有编号。"*


## 7. Transformer 整体架构

### Encoder-Decoder 架构（原始论文）

`
                        输出序列
                           |
                      [Linear -> Softmax]
                           |
                      [Add & Norm]    <-- 残差连接 + 层归一化
                           |
                      [FFN]           <-- Feed-Forward Network
                           |
                      [Add & Norm]
                           |
                      [Multi-Head Attention]
                           |
                      [Add & Norm]
                           |
                      [Masked Multi-Head Attention]   (Decoder 专用)
                           |
                      [Positional Encoding]
                           |
                      输入序列 (Shifted Right)
`

### 每个子层的作用

| 层 | 说明 |
|----|------|
| **Self-Attention** | 让每个位置看到所有其他位置 |
| **Add & Norm** | 残差连接（解决深度退化）+ 层归一化（稳定训练） |
| **FFN** | 两层全连接网络（升维 -> ReLU -> 降维），为每个位置独立引入非线性 |
| **Masked Self-Attention** | Decoder 中不能看到未来的词（通过 attention mask 实现） |
| **Cross-Attention** | Decoder 中的 Q 来自 Decoder，K、V 来自 Encoder 输出 |

> 3Blue1Brown 把 Transformer 比作一个**信息处理工厂**：
> *"Attention 层负责交流信息，FFN 层负责处理信息——交替进行，层层递进。"*

---

## 8. 为什么说 "Attention is All You Need"？

论文标题传达的核心信息：

1. **完全抛弃循环和卷积** —— 只用注意力机制就能达到 SOTA
2. **注意力机制足够强大** —— 它可以建模任意长度的依赖关系
3. **并行才是未来** —— 不依赖时间步的顺序计算，充分利用 GPU

### Transformer vs RNN

| 对比维度 | RNN | Transformer |
|---------|-----|-------------|
| 计算方式 | 串行，逐步处理 | 并行，一步到位 |
| 长距离依赖 | 差（随距离指数衰减） | 好（任意位置直接连接） |
| 训练速度 | 慢（无法并行） | 快（充分利用 GPU） |
| 推理 O(1) | 是（单步） | 否（需缓存所有 K/V） |
| 位置建模 | 天然有序 | 需额外位置编码 |


## 9. 从 Transformer 到 GPT

### GPT = Generative Pre-trained Transformer

GPT 是 Transformer **Decoder** 的变体，去掉了 Encoder，专注于**自回归语言建模**。

### 关键创新

| 概念 | 说明 |
|------|------|
| **预训练 + 微调** | 先在海量文本上训练（预测下一个词），再针对特定任务微调 |
| **In-Context Learning** | 大模型不需要微调，给几个例子就能完成任务（few-shot） |
| **Scaling Law** | 模型越大、数据越多，效果越好——涌现出推理能力 |
| **因果掩码（Causal Mask）** | Decoder 只能看到左边的内容，不能"偷看"右边的词 |

### 3Blue1Brown 关于 GPT 的注意力可视化

3Blue1Brown 在 GPT 视频中展示了如何通过**注意力模式可视化**来理解模型的行为：

- 每个注意力头会在不同层关注不同类型的模式（句法、语义、指代）
- 低层注意力更关注相邻词和局部语法
- 高层注意力关注更抽象的语义关系和远距离依赖

---

## 10. 常见 Q&A

### Q1: Attention 的计算复杂度是多少？

O(n^2 * d)

其中 n 是序列长度，d 是向量维度。平方复杂度是 Transformer 处理长序列的主要瓶颈。

### Q2: Transformer 如何处理变长输入？

通过 **Padding**（填充）和 **Mask**（掩码）：
- 短序列补零到统一长度
- Attention mask 让模型忽略填充的位置

### Q3: 为什么 Transformer 需要 Layer Norm 而不是 Batch Norm？

- Layer Norm 对每个样本做归一化，不受 batch size 影响
- NLP 中序列长度变化大，Batch Norm 不稳定
- Layer Norm 对每个位置的输出做归一化

### Q4: 什么是 Cross-Attention？

Decoder 中的一种注意力：
- Q 来自 Decoder（当前要生成的词）
- K、V 来自 Encoder（输入句子的表示）
- 让 Decoder 在生成每个词时"回看"输入句子

### Q5: 有哪些知名的 Transformer 变体？

| 模型 | 特点 |
|------|------|
| BERT | Encoder-only，双向上下文 |
| GPT 系列 | Decoder-only，单向因果模型 |
| T5 | Encoder-Decoder，text-to-text 统一框架 |
| ViT | 把 Transformer 用在图像上 |


---

## 总结

**三个关键洞察：**

1. **注意力机制**让每个词直接与所有词交互，打破序列的顺序束缚
2. **Query/Key/Value** 的抽象类比（搜索-标签-内容）提供了一种通用的信息检索范式
3. **并行+堆叠+缩放**使得模型可以随着数据规模的增长而持续提升能力

> 最后引用 3Blue1Brown 的一句话作为总结：
> *"Transformer 的美妙之处在于，一个简单的想法——让每个词与所有其他词交互——再加上足够的规模，就能产生出令人惊叹的智能行为。"*

---

## 参考来源

- Vaswani et al., *"Attention Is All You Need"* (NeurIPS 2017)
- 3Blue1Brown YouTube: *"Transformers (Attention is All You Need)"* series
- 3Blue1Brown YouTube: *"GPT - Attention in Large Language Models"*
- Jay Alammar: *"The Illustrated Transformer"*

---

*本文参考 3Blue1Brown 的讲解框架，面向零基础学习者入门 Transformer。*

