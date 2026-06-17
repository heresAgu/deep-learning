# Transformer 模型结构详解
## Transformer 整体架构
### Encoder-Decoder 架构（原始论文）
transformerEncoder和Decoder两个结构组成
左侧是Encoder 而右侧是Decoder

![trans](https://i-blog.csdnimg.cn/img_convert/8eaa61e136c492a201b0756c6a2c10ea.png "trans")





## *Encoder*
### 图示
![enco](https://img-blog.csdnimg.cn/19e9cfe77343480aba14eaa55209b005.png?x-oss-process=image/watermark,type_d3F5LXplbmhlaQ,shadow_50,text_Q1NETiBAbWluZ3FpYW5fY2h1,size_18,color_FFFFFF,t_70,g_se,x_16 "enco") 

>实际上 在seq2seq中 Encoder要做的就是 给一排向量，输出另外一排向量
>而对于transformer的Encoder 用的就是self-attention

### 我们先看Encoder结构

![enco2](https://img-blog.csdnimg.cn/img_convert/31146b13687262622c41d12b4554ccf4.png#pic_center "enco2")

一个block可以看成一个单位 而实际上不能叫做layer 
因为一个block中有多个layer在工作
一个block的大致过程是 self-attention + FC（fully connected）全连接得到一个blcok的输出结果

### 当然 实际上self-attention -> FC过程十分复杂 结构如图
![enco3](https://img-blog.csdnimg.cn/7228a501b0f643c0a41ae1f795a42875.png?x-oss-process=image/watermark,type_d3F5LXplbmhlaQ,shadow_50,text_Q1NETiBAbWluZ3FpYW5fY2h1,size_18,color_FFFFFF,t_70,g_se,x_16 "enco3")

>一个block中 self-attention得到的向量a，需要经过*residual*过程
>而*residual*实际上就是原来的向量b加上向量a
>这个过程有Resnet的感觉


接着是Norm 也就是*normalization*归一化/标准化 
>怎么理解：就是把神经网络中间层的激活值"拉到差不多的尺度范围" 让训练更稳定、更快、更容易收敛 ​
>本质上是在某一维度上做 减均值 ÷ 标准差​ 的操作
一般最经典的是*Batch Normalization*
>在transformer架构中 这里用的是*Layer Normalization*
当然 还有*Instance Norm，Group Norm，RMSNorm*等多种Norm

### 此时Norm的输出 才是FC的输入
>而FC中也有*residual*架构 也有一轮Norm 最终得到一个向量结果
>这才是Encoder中一个block的输出 seq2seq结构
### 现在我们回过头来看Encoder的结构图
![enco](https://img-blog.csdnimg.cn/19e9cfe77343480aba14eaa55209b005.png?x-oss-process=image/watermark,type_d3F5LXplbmhlaQ,shadow_50,text_Q1NETiBAbWluZ3FpYW5fY2h1,size_18,color_FFFFFF,t_70,g_se,x_16 "enco") 
#### 整体流程
1. 我们在输入*Inputs*后，通过*Input Embedding*将tokens转为张量（向量）
2. *Positional Encoding*(位置编码) 用来输入位置信息
>为什么需要位置编码？
>Transformer 光靠 self-attention 根本分不清 A 和 B 的区别。​ 它看到的只是"一堆词的集合"，不知道谁在第几位、谁在谁前面。
>而语言是强顺序依赖的——"我吃苹果"≠"苹果吃我"。
>所以必须把位置信息注入进去。
>后面谈及self-attention结构时会再谈及

3. *Multi-Head Attention* （多头注意力机制）即以*Self-Attention*为结构基础单元 从多个特征产生多个向量
>因为语言是复杂的 单个*attention*远不能得到结果 多个*attention*可以注意动宾、主谓、句法等多个方面
>当然 *Attention* 的具体计算后面会提及

4. Add+Norm 这就是上述的 Residual 过程和 Layer Norm 过程
5. *Feed Forward Network* 前馈网络 即FC的具体过程
>关于FFN计算后续会谈及

6. Add+Norm 上述一致
7. *N 即多个 block
##### 以后学习的BERT 就是transformer的Encoder架构



## *Decoder*
### 分类：目前主流有两种Decoder
   1. Autoregressive（自回归）
   2. Not Autoregressive
![deco](image/decoder.jpg "deco")
> AT：基于前面生成的结果一个一个字生成 无法控制生成长度 
>而 NAT 每个词同步生成 长度可控制
>也可以通过classifier 输出词的长度
>但 NAT 实际表现效果较差
#### 因此我们还是以AT为例 展开介绍Decoder
### Self-Attention机制
![deco2](image/decoder2.jpg "deco2")
>具体内容在**attention详解部分** 不再展开
### Decoder的大致流程
实际上 Decoder的过程和Encoder相似 如下图
![deco4](image/decoder4.jpg "deco4")
>假如将Cross-Attention模块去掉 ,Encoder和Decoder相似

![deco5](image/decoder5.jpg "deco5")
>**自回归模型**
第一步：模型只给了一个起始信号 BEGIN.模型经过计算，预测出最有可能的第一个词是 機（对应上方的黄色柱子，即概率最大值）。
第二步：模型把 BEGIN和刚刚生成的 機拼在一起，作为输入，预测下一个词是 器。
第三步：模型把 BEGIN、機、器拼在一起，预测出 學。
以此类推……

**在了解完Decoder的大致流程后 我们展开Decoder的具体细节**
## Cross-Attention 结构图
![deco6](image/decoder6.jpg "deco6")
对于下方的 **Masked Attention** 模块 
>1. 当前位置只能查看左侧的词 
>2. Query (q′) 通常只与下方输入产生的 Key (k) 计算相似度 保证模型不会“偷看”未来的词

对于 **Cross Attention** 模块
>1. Encoder 把源语言（图中的语音波形）转换成了一组 Key (k1,k2,k3) 和 Value (v1,v2,v3)。
>2. 使用 q′ (第一步中经过 Masked Self-Attention 更新后的向量) 得到记忆力权重
>3. 拿到权重 α′后，与对应的 Value (v) 相乘并相加，得到最终的绿色向量 v′

对于 **FC**（全连接层）预测下一词的概率
**从整体来看 这是一个block模块 Decoder由多个block组成**
*这里就有一个问题：对于多层的block，q′都是和Encoder的最终输出做记忆力权重吗？*
>在原始论文上是 
不过如今也有对不同Encoder层的结果进行求权重的研究


