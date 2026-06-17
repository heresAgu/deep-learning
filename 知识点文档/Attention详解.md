# Transformer架构中的Multi-Head Attention解析
## transformer基本结构
![trans](https://i-blog.csdnimg.cn/img_convert/8eaa61e136c492a201b0756c6a2c10ea.png "trans")

>不难发现 其中包含三个*Multi-Head Attention*
>1. 对于Encoder（左侧）来说 实际上是Self-Attention（自注意力计算）
>2. 对于Decoder（右侧）来说 有两个Multi-Head Attention 
>   下方的是Masked Attention 
>   上方是Cross Attention（即得到Encoder向量的Attention）

##### 我们不妨以Self-Attention为例 展开Attention的计算方式

# 自注意力的计算
![attn]( image/attention1.jpg "attn")
将输入向量 *X* 通过\(W_Q\)， \(W_K\) ，\(W_V\) 三个权重矩阵 得到三个向量Q，K，V
>*怎么理解这三个向量？*
>假设我们有一句话  : *"我今天吃了一碗面"* 
>那么当我用 *"吃"* 这个词去和其他词比对时 实际上就是用 *Q* 来和其他向量计算
>此时, *K* 就是 *Q* 对其他词的标签
>我们用*Q*乘上*K*的转置 得到一个数字 即为相似度: **相关性分数**
>值向量 *V* 就是当前这个词的内容 

![attn2]( image/attention2.jpg "attn2")
>接着求输出向量
>查询向量\(Q_i\)与每一个\(K_j\)求点积(即矩阵转置) 得到一组 相关系数
>相关系数除去$\sqrt{d_k}$ 其中\(d_k\) 是查询向量的维度 
>通过 *Softmax* 函数 最后将每个值向量分别与结果加权求和 
>最后的输出向量就是值向量的权重加和
#### 公式如下图
![attn3]( image/attention3.jpg "atten3" ) 
>对于同一个*Self-Attention*模块 它们的 \(W_Q\)， \(W_K\) ，\(W_V\) 三个权重矩阵是相同的
>所以我们可以把 \(X_i\) 拼接起来 通过一次矩阵计算就得到输出矩阵
>当然 对于Multi-Head Attention 权重矩阵自然不一致

# 从Self-Attn到Multi-Head Attn（多头注意力机制）
![attn4](image/attention4.jpg "attn4")
#### 这里有两个细节
1. 多头注意力得到的\(Z_i\)是怎么得到最终\(Z\)的？
>**多头输出的“合成”，本质就是这两步**：（1）同token的各头向量首尾拼接；（2）过一个可学习的融合矩阵 Wo。
>**如果每个头都用完整的 d_model维张量**
假设 d_model=512，有 8 个头。如果每个头都直接用原始的 512 维向量做注意力计算，那么：
每个头都需要自己的 Q、K、V 线性层，每个线性层都是 512→512。
8 个头就有 8 组独立的 Q/K/V 线性层，总共 24 个 512×512的矩阵。
每个头输出也是 512 维，8 个 512 维的输出拼起来就是 8×512=4096维，远超原始维度，后续层根本无法处理。
后果：参数量爆炸，计算量剧增，而且输出维度不匹配，无法堆叠多层。
**多头注意力的真正意图：分而治之**
原始设计是：把 d_model维的空间切成 n_heads个低维子空间，每个子空间只负责捕捉一种特定的关系模式（比如位置关系、语义角色、语法依赖等）。
每个头的输入维度是 d_k = d_model / n_heads，远小于 d_model。
每个头在自己的低维子空间内计算注意力，学习局部的、专精的模式。
最后把所有头的输出拼接起来，重新融合成完整的 d_model维表示。
2. 从transformer结构来看,为什么需要位置信息?
>**从原理上看**：如果把输入序列 X = [x₁, x₂, x₃]换成打乱版 X' = [x₃, x₁, x₂]：
新位置的 Q₁' = x₃·Wq（原 Q₃），K₂' = x₁·Wk（原 K₁）……
整个 score矩阵只是跟着行列重排了一下
softmax 后的权重也一样只是重排
输出向量序列 = 原输出序列的对应置换
也就是说：**Attention 只关心"哪些 token 之间相似"，完全不记录"谁在第几位""谁在谁前面"。**
因此 在transformer框架中我们在 *input embedding* 后加入了位置信息
**那么把位置信息加在哪里？**
方式 A：加到输入 embedding 上（原始 Transformer / BERT）
方式 B：RoPE 旋转（现代 LLM：GPT / LLaMA）
不在输入加，而是在算 Qi·Kjᵀ时，让 Q、K 按位置旋转





