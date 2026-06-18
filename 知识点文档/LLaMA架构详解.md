# LLaMA 架构详解
LLaMA（Large Language Model Meta AI ）是由Meta（前身为Facebook）开发的一种大规模语言模型，旨在提高自然语言处理（NLP）任务的性能。LLaMA基于Transformer架构，并经过大规模数据训练，以便在多种语言任务中表现出色。

**本文将由五部分构成：**
1.  [LLaMA模型结构](#1-llama模型结构)
2.  [预归一化](#2-提前归一化)
3.  [注意力机制](#2-提前归一化)
4.  [激活函数](#4-激活函数)
5.  [位置编码](#5-位置编码)

## 1. LLaMA模型结构
与GPT模型类似，LLaMA使用的是transformer的Decoder结构，但是基于Decoder做了多个改进。
###  结构图对比
![ll](image/llama2.jpg)
左侧是transformer结构图，右侧是LLaMA结构图
从大体流程上，LLaMA的结构与前者相似。
但LLaMA做出了如下改进：

- **LLaMA将归一化提前**：从右图对比，**RMS Norm** （对应Transformer架构的Layer Norm）提前到注意力机制模块前。
- **注意力机制模块不同**：前者是多头注意力，后者采用GMA（Grouped Multi-Query Attention）配上KV Cache。
- **激活函数不同**：前者使用ReLU函数，LLaMA用**SwiGLU函数**替换。
- **位置编码不同**：删除绝对位置编码（与GPTneo类似），添加**旋转位置嵌入（RoPE）**。
  
我们将从LLaMA的改进的这四个方面展开，而对于transformer的结构不再阐述。
## 2. 提前归一化
介于LLaMA的归一化函数不同 ，我们先从 RMS Norm 展开 。
### RMS Norm
归一化用于提高模型稳定性，加快收敛速度并改善模型泛化性能。
Transformer主要采用 *Batch Norm* 和 *Layer Norm*
![ll3](image/llama3.jpg)
以层归一化（Layer Norm）为例子，它是将一个输入序列的所有特征进行归一化，使得每个样本的激活值在特征维度上有均值为0，方差为1的分布，公式如下：
\[\hat{x}_i = \frac{x_i - \mu}{\sigma + \epsilon}\]
其中，\(\mu\)是均值，\(\sigma\)是标准差， \(\epsilon\)是一个很小的数避免除以零。
**而从 RMS Norm 来看**：
RMS Norm 是简化版的层归一化，它通过均方根（Root Mean Square）计算得到归一化尺度，不需要计算均值和标准差。公式如下：
\[\hat{x}_i = \frac{x_i}{\sqrt{\frac{1}{n} \sum_{j=1}^{n} x_j^2 + \epsilon}}\]
与层归一化相比，RMS Norm 减少了计算复杂度，同时保持了良好的归一化效果。
**我们将视角转回LLaMA**
**为什么选择RMSNorm？**
在LLaMA中，选择RMSNorm有几个原因：
1. 提高训练效率：RMSNorm计算更高效。
2. 提高训练稳定性和泛化性能：研究得到，RMSNorm有更加稳定的训练过程。
3. 预归一化的优势：LLaMA采用提前归一化，便于将归一化模块放在注意力模块前。而**通过实验得到RMSNorm预归一化的效果更好**。

## 3. 注意力机制模块
### 分组查询注意力（GQA）
分组查询注意力（Group Query Attention ，简称GQA）作为一种改进的多头自注意力机制，在LLaMA 3中得到应用。
![ll4](image/llama4.jpg)
#### Multi-Head Attention
传统transformer的多头注意力机制
![ll5](image/llama5.jpg)
1. **查询 (Query)、键 (Key) 和值 (Value) 向量：**
   $$Q = XW_Q, \quad K = XW_K, \quad V = XW_V$$
   其中，$W_Q$、$W_K$ 和 $W_V$ 分别是查询、键和值的投影矩阵。

2. **自注意力计算：**
   $$A = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right) V$$
   其中，$d_k$ 为查询和键向量的维度。

3. **多头组合：**
   $$\text{Multi-Head}(Q, K, V) = \text{Concat}(\text{head}_1, \dots, \text{head}_h) W_O$$
   其中，$\text{head}_i = \text{Attention}(QW_{Q_i}, KW_{K_i}, VW_{V_i})$，$W_O$ 是输出矩阵。
   
推理时的痛点：生成第 t 个 token，要把每一层、每一个头的 K 和 V 都缓存起来，序列越长缓存越大。因此引出下者。
#### Multi-Query Attention 更加激进
所有 Query 头共用「同一套」K 和 V
![ll7](image/llama7.jpg)
1. **查询向量相互独立：** 
   $$Q = XW_Q$$

2. **只有一对键向量和值向量：**
   $$K = XW_K, \quad V = XW_V$$

3. **自注意力计算：**
   $$A_i = \text{softmax}\left(\frac{QW_Q K^T}{\sqrt{d_k}}\right) V$$

4. **组合：**
   $$\text{Multi-Query}(Q, K, V) = \text{Concat}(A_1, \dots, A_h) W_O$$

它仍然有多头，但K/V合成单份，导致部分需要attention精细分布的任务质量下降。
因此，LLaMA选了个折中方案。
#### Grouped-Query Attention (GQA) / Grouped Multi-Query Attention — 折中 
GQA结合两者的有点，通过分组的形式共享键和值投影。结构如下：
![ll6](image/llama6.jpg)
1. **查询向量：**
   $$Q = XW_Q$$
2. **分组的键和值向量：**
   将总计 $N$ 个注意力头划分为 $G$ 组，每组共享相同的键和值投影：
   $$K_g = XW_{K_g}, \quad V_g = XW_{V_g}, \quad g = 1, \dots, G$$
3. **组内自注意力计算：**
   $$A_{g,i} = \text{softmax}\left(\frac{QW_{Q_{g,i}} K_g^T}{\sqrt{d_k}}\right) V_g$$
4. **组合：**
   $$\text{Grouped-Query}(Q, K, V) = \text{Concat}(A_{1,1}, \dots, A_{G, h/G}) W_O$$
**一方面减少键和值的内存和计算开销，另一方面在性能上保持和多头自注意力相当。**
### KVCache
什么是KVCache？
>Key-Value Cache 是一种缓存自注意力机制中的键和值的策略，显著加速推理过程。**说白了就是一个缓存器。**

为什么要它？
>首先需要知道，LLM多进行**推理工作**。而推理工作中存在大量重复计算。
对于每个新的输入，模型可能会**重复计算键和值**，这在长文本生成和对话中尤其明显。
因此，我们需要Cache来缓存先前计算的键和值，从而提高推理效率。

那么KVCache是怎么工作的？
如图：
![ll8](image/llama8.jpg)
1. **初始化缓存**：初始化一个空的键和值缓存。

2. **计算当前输入的键和值**：
   $$K_t = X_t W_K, \quad V_t = X_t W_V$$

3. **更新缓存**：将我们计算的新的键和值追加到KVCache中去。

4. **自注意力计算**：在新的键和值上进行自注意力计算：
   $$A = \text{softmax}\left(\frac{Q K^T_{\text{cache}}}{\sqrt{d_k}}\right) V_{\text{cache}}$$

5. **清理缓存**：
   在某些情况下（如达到上下文长度上限），需要清理缓存或进行部分替换。

KVCache分为 **Prefill阶段**和**Decode阶段**两种KVCache，不过这里不做展开。

## 4. 激活函数
LLaMA在其前馈层采用了特殊的激活函数————**SwiGLU**。负责引入非线性，使模型能够学习复杂的数据模式。
*那么，为什么要用这个函数呢？*
### 常见激活函数
我们从几个常见的激活函数展开：
#### ReLU(Rectified Linear Unit)
![ll9](image/llama9.jpg)
ReLU使目前使用最广泛的激活函数之一，公式如下：
\[\text{ReLU}(x) = \max(0,x)\]
不难发现其两个特点：
- 计算简单，梯度为0或1
- 反向传播时，可能导致“神经元死亡”的问题
  
因此为了解决这个问题，引入GeLU。
#### GELU(Gaussian Error Linear Unit)
GELU 是一种基于高斯分布的激活函数，在GPT-3等模型中使用。公式如下：
$$GELU(x) = x \cdot 0.5 \cdot (1 + \text{erf}(\frac{x}{\sqrt{2}}))$$
其中，erf是误差函数。
特点：与ReLU相比，GELU具有更平滑的激活曲线，能提供更高性能。
![ll10](image/llama10.png)
#### Swish
Swish也是一种平滑且连续的激活函数，公式如下：
$$\text{Swish}(x) = x \cdot \sigma(x)$$
其中，\(\sigma(x) = \frac{1}{1+e^{-x}}\) 为标准Sigmoid函数。
![ll11](image/llama11.jpg)
Swish通常比ReLU表现更好。
#### GLU(Gated Linear Unit)
GLU设计灵感来自门控机制，通过引入门控操作来控制信息的流动。
该操作可以看作是引入了一种动态的选择机制，把输入分成“值”和“门”两部分，用门的 sigmoid 输出来控制哪些值通过、哪些被抑制。
计算公式如下：
$$GLU(X) = (X \cdot W_1 + b_1) \odot \sigma(X \cdot W_2 + b_2)$$

其中：

- $X$ 是输入特征。
- $W_1, W_2$ 是两个不同的权重矩阵。
- $b_1, b_2$ 是偏置。
- $\sigma$ 是 Sigmoid 函数，作为门控信号的激活函数。
- $\odot$ 表示元素级别的乘法（Hadamard 积）。
![ll12](image/llama12.jpg)
在 GLU 中，输入特征 $X$ 被分成两个部分：

1. **线性部分**：$X \cdot W_1 + b_1$
2. **门控部分**：$\sigma(X \cdot W_2 + b_2)$

门控部分使用 Sigmoid 函数输出一个介于 0 和 1 之间的权重矩阵，从而选择性地让部分信息通过。

因此，GLU 实际上是在<u>学习一种信息过滤机制，以根据输入数据的特征动态调整信息的流动。</u>
对比其他激活函数特点：
- 能够动态进行信息的选择
- 提升性能
### SwiGLU函数
SwiGLU（Swish-Gated Linear Unit） 是一种结合<u>Swish激活函数和GLU机制</u>的激活函数。公式如下：
$$\text{SwiGLU}(x) = (\text{Swish}(W_1x)) \cdot (W_2x)$$
其中：
- $W_1$ 和 $W_2$ 分别是输入 $x$ 的两个线性变换矩阵。
- $\text{Swish}(z) = z \cdot \sigma(z)$，其中 $\sigma(z)$ 是标准的 Sigmoid 函数。

我们将SwiGLU 与 GLU 函数对比：
$$GLU(X) = (X \cdot W_1 + b_1) \odot \sigma(X \cdot W_2 + b_2)$$
实际上，就是将开始输入的x的线性变化稍微修改，以及将GLU中的非线性函数Sigmoid换成Swish。
因此，该公式可以理解为：
1. 对输入 $x$ 进行两次线性变换。
2. 将其中一个结果通过 Swish 激活函数。
3. 将两个结果逐元素相乘，形成最终输出。

SwiGLU激活函数需要进行三次矩阵乘法运算（类似GLU），相对与传统激活函数计算复杂度更高。
然而，研究发现，尽管计算量增加，SwiGLU带来的性能提升显著：
- **更好的泛化性能**：SwiGLU在处理复杂的文本数据时表现出更好的泛化能力。
- **稳定的梯度流**：Swish激活函数平滑的曲线特性有助于稳定梯度，减少梯度消失和爆炸的可能性。


## 5. 位置编码
传统的绝对位置编码和相对位置编码方案各有优缺点，然而RoPE（Rotary Position Embedding）作为一种新型的位置编码方案，平衡了绝对和相对位置编码的优点。
### 传统的位置编码
常见的两种位置编码：
- **绝对位置编码 (Absolute Positional Encoding)**：为序列中的每个位置提供一个固定的嵌入。
- **相对位置编码 (Relative Positional Encoding)**：表示序列中每两个 token 之间的相对位置信息。
  
绝对位置编码的特性

绝对位置编码是指在序列中的每个位置直接关联一个固定的嵌入。
例如，Transformer中常用的正弦-余弦绝对位置编码如下：
$$
PE_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i/d}}\right) \\
PE_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i/d}}\right)
$$

其中，$pos$ 表示序列中的位置，$d$ 表示嵌入维度。
这种方法通过给定的位置索引为每个位置提供唯一的编码，确保模型能够理解token之间的顺序。

相对位置编码的特性

相对位置编码关注的是序列中两个token之间的相对距离，而非绝对位置。
相对位置编码可以帮助模型在不同长度的输入序列之间共享信息，具体实现方式多种多样。例如，在 Transformer-XL模型中：

$$
A_{ij} = Q_i \cdot K_j + Q_i \cdot r_{i-j}
$$

其中，$r_{i-j}$ 表示相对距离的嵌入，确保模型对不同长度的输入都能够表现良好。
### RoPE
RoPE结合了绝对和相对位置编码的优点。
它使用旋转矩阵对每个位置编码，并直接将相对位置引入自注意力操作中。
#### 旋转矩阵（Rotation Matrix
![ll13](image/llama13.jpg)
通过
$$R_{\theta} = \begin{bmatrix}
\cos \theta & -\sin \theta \\
\sin \theta & \cos \theta
\end{bmatrix}
$$
我们得到 $v' = R_{\theta} v_0$，也就是将整个二维向量旋转$\theta$度。

*为什么是用旋转呢？*
答案是：**旋转不改变向量长度，保留了绝对位置信息（长度）**。


*但是我们的Q，K张量远超二维，怎么处理？*
答案是，我们将**一个向量拆分成多个长度为2的子向量**。

#### RoPE的数学公式
假设输入向量为 $x \in \mathbb{R}^d$，其第 $i$ 个位置的编码向量可以表示为：

$$
x'_i = \text{RoPE}(x_i, i)
$$
$$
\text{RoPE}(x_i, i) = R(i)x_i
$$

这里的旋转矩阵 $R(i)$ 用二维旋转矩阵的张量乘积进行定义。

**将向量 $x_i$ 拆分为一系列长度为2的子向量 $(x_{i,2k}, x_{i,2k+1})$，**

其旋转形式为：

$$
R(i) \begin{bmatrix} x_{i,2k} \\ x_{i,2k+1} \end{bmatrix} = \begin{bmatrix} \cos(\theta_k i) & -\sin(\theta_k i) \\ \sin(\theta_k i) & \cos(\theta_k i) \end{bmatrix} \begin{bmatrix} x_{i,2k} \\ x_{i,2k+1} \end{bmatrix}
$$

其中：

$$
\theta_k = \frac{10000^{-2k/d}}{\pi}
$$

经过RoPE编码后的输入向量与旋转矩阵结合，使得位置信息被直接嵌入到输入向量中。
>观察这个式子，不难看出：
>- 随着k（当前维度）的不断增大，变化的角度$\theta_k$会不断减小，导致越高维度的向量较先前的相对位置变化会越小。
>- 同时,它的旋转矩阵对于任何一个张量的计算方式是一样的。

旋转矩阵如下：
$$
\mathbf{R}_{\Theta,m}^{d} = \begin{pmatrix}
\cos m\theta_1 & -\sin m\theta_1 & 0 & 0 & \cdots & 0 & 0 \\
\sin m\theta_1 & \cos m\theta_1 & 0 & 0 & \cdots & 0 & 0 \\
0 & 0 & \cos m\theta_2 & -\sin m\theta_2 & \cdots & 0 & 0 \\
0 & 0 & \sin m\theta_2 & \cos m\theta_2 & \cdots & 0 & 0 \\
\vdots & \vdots & \vdots & \vdots & \ddots & \vdots & \vdots \\
0 & 0 & 0 & 0 & \cdots & \cos m\theta_{d/2} & -\sin m\theta_{d/2} \\
0 & 0 & 0 & 0 & \cdots & \sin m\theta_{d/2} & \cos m\theta_{d/2}
\end{pmatrix}
$$
其中，$m$代表词的排序（比如第一个词，第二个词……），$d$表示该层的维度。

*那怎么理解它能够将位置编码特性保存下来？换句话说，Attention模块怎么识别他们的先后顺序的？*

#### RoPE的相对位置编码特性

结论肯定是：**在自注意力计算中，RoPE能够引入相对位置信息。**

令 $q_i$ 和 $k_j$ 分别表示位置 $i$ 和 $j$ 处的查询和键向量，经过 RoPE 编码后，其点积为：

$$
\langle q'_i, k'_j \rangle = \langle R(i)\,q_i,\; R(j)\,k_j \rangle = \langle q_i,\; R(j-i)\,k_j \rangle
$$
这说明，**通过矩阵$R(j-i)$，我们可以直接判断 $q_i$ 和 $k_j$ 的相对位置**，因为一个维度（比如说$i$）的$m$（词的排序）是不同的，导致旋转矩阵$R(j-i)$是唯一的。

因此，通过 RoPE 编码，查询和键向量之间的相对位置信息直接被融入自注意力操作中。






  













