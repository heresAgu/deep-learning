# BERT 详解 
### Bidirectional Encoder Representation from Transformers

---

## 一、背景与动机

### 1.1 为什么需要 BERT？

- 传统 NLP 任务（分类、序列标注、QA 等）需要大量标注数据，成本高昂。
- 预训练模型（如 ELMo、GPT）已展示了无监督预训练 + 微调范式的巨大潜力，但仍存在局限：
  - **ELMo**：使用双向 LSTM，但只是浅层拼接，不是真正的双向。
  - **GPT**：使用 Transformer Decoder，单向（left-to-right）注意力，无法同时利用上下文信息。

### 1.2 BERT 的核心贡献
- **深层双向预训练**：通过 **Masked Language Model (MLM)** 实现真正的双向上下文建模。
- **Next Sentence Prediction (NSP)**：学习句子级别的关系。
- 在 11 项 NLP 任务上刷新 SOTA，开启 "Pre-train + Fine-tune" 时代。

---

## 二、BERT 模型架构

### 2.1 整体结构
- BERT 使用 **Transformer Encoder** 作为基础模块。
![bert1](image/bert1.jpg "bert1")
- 两个版本：
  - **BERT-base**：L=12, H=768, A=12, 总参数量 ~110M
  - **BERT-large**：L=24, H=1024, A=16, 总参数量 ~340M
  - 其中 L = Transformer 层数，H = 隐藏层维度，A = 多头注意力头数

### 2.2 输入表示（WordPiece + 特殊 Token）
![bert2](image/bert2.jpg)
| 组成部分 | 说明 |
|---------|------|
| **Token Embeddings** | 使用 30,000 词表的 WordPiece 分词 |
| **Segment Embeddings** | 区分两个句子（Sentence A vs Sentence B） |
| **Position Embeddings** | 学习得到的位置编码（最大长度 512） |
| **[CLS] Token** | 句子开头的特殊 Token，用于分类任务 |
| **[SEP] Token** | 句子分隔符，标记句子边界 |
| **[MASK] Token** | 预训练时遮挡的 Token |

- 最终输入 = Token Embedding + Segment Embedding + Position Embedding  **三个张量相加**

### 2.3 与 Transformer 原版差异
- BERT 只使用 **Encoder** 部分（不包含 Decoder）。
- 激活函数使用 **GELU** 而非 ReLU。
- 优化器使用 **AdamW**（带权重衰减的 Adam）。
- transformer中的Embedding由两部分组成：word Embeddings 和 Position Embeddings
  而BERT 中使用三个Embeddings  
---

## 三、预训练任务
#### 首先区分从零训练和预训练
我们做的transformer是：从零训练（Training from Scratch）
>随机初始化权重 → 用翻译数据直接训练 → 翻译模型
>就是昨天那一套：模型一开始什么都不会（随机权重），然后在 23 万句翻译数据上学习，最终学会翻译。

预训练（Pre-training）是另一回事
>第一步：在海量文本上学语言知识（无监督） → 得到一个"基础模型"
>第二步：在这个基础上用少量翻译数据微调 → 翻译模型
>像 ChatGPT、BERT、T5 都是先预训练的。比如：
>预训练阶段：让模型读维基百科、新闻等海量文本，学会语法、语义、世界知识
>微调阶段：再用少量翻译数据教它做翻译

为什么我们没用预训练？
>因为你的 Transformer 是"小模型"，从零训练就够了。
>预训练通常是百亿级参数、TB 级数据、几百张 GPU 才做的事。像 ChatGPT 的预训练成本是千万美元级别。

打个比方
| |	你的做法|	预训练做法|
|--------|--------|-----|
|类比|	直接学做川菜	|先学完烹饪学校全部课程，再专攻川菜
|数据需求|	23 万句翻译|	几十亿词通用文本 + 少量翻译
|训练成本	|1 小时，1 张卡	|几个月，上千张卡
|效果|	只会翻译|	翻译 + 写作 + 问答都会

所以没涉及预训练很正常——你那 23 万句的数据量，从零训练就是了。

### 3.1 Masked Language Model (MLM)

- **思想**：随机遮挡 15% 的 Token，让模型根据上下文预测被遮挡的词。
- **具体策略**（对选中的 15% 的 Token）：
  - 80% 概率替换为 `[MASK]` :*my dog is hairy -> my dog is [MASK]*
  - 10% 概率替换为随机词  :*my dog is hairy -> my dog is apple*
  - 10% 概率保持不变 :*my dog is hairy -> my dog is hairy*
- **为什么要这样做？**
  - 如果全部替换为 `[MASK]`，则微调阶段看不到 `[MASK]`，产生 mismatch。
  - 加入随机词和不变词，迫使模型保持上下文表达能力。
  - 尽可能模拟学习原始语言说话的样子。
- **缺点**：15% 的遮挡率导致每个 batch 只学习少量 Token，收敛较慢。

### 3.2 Next Sentence Prediction (NSP)

- **任务**：判断句子 B 是否是句子 A 的下一句。
- **数据构造**：
  - 正样本：真实连续句子对（50%）
  - 负样本：随机搭配的句子对（50%）
- **输出**：使用 `[CLS]` Token 的最终隐状态做二分类。
- **作用**：帮助模型理解句子间的关系，对 QA、NLI 等任务至关重要。

---

## 四、微调（Fine-tuning）

### 4.1 通用流程
1. 加载预训练好的 BERT 权重。
2. 根据下游任务添加简单的输出层（线性分类器）。
3. 用少量标注数据对整个模型进行端到端微调。

### 4.2 不同任务的适配方式

| 任务类型 | 输入构造 | 输出层 |
|---------|---------|-------|
| **文本分类**（情感分析等） | `[CLS] + 句子` | 取 `[CLS]` 输出接全连接层 |
| **序列标注**（NER、POS） | `[CLS] + 句子` | 每个 Token 输出接分类层 |
| **QA / 阅读理解** | `[CLS] + 问题 + [SEP] + 文章` | 预测答案起始和结束位置 |
| **文本蕴含 (NLI)** | `[CLS] + 前提 + [SEP] + 假设` | `[CLS]` 输出做三分类 |

### 4.3 微调特点
- 微调非常高效：通常在单 GPU 上几小时即可完成。
- 只需很少的特定层参数（通常 1 个线性层），大部分参数共享自预训练。
- 超参数敏感：学习率通常设为 2e-5 ~ 5e-5。


---



## 五、BERT 的影响与局限性

### 5.1 深远影响
- **开创 Pre-train + Fine-tune 范式**：几乎统治了 2019-2021 年的 NLP 领域。
- **衍生模型井喷**：RoBERTa、ALBERT、DistilBERT、SpanBERT、ELECTRA 等。
- **启发了跨模态模型**：Visual BERT、VideoBERT 等。
- **推动了更大规模模型的发展**：GPT-3、T5 等。

### 5.2 局限性
1. **预训练代价高昂**：需要大量 TPU/GPU 资源和时间。
2. **MLM 训练效率低**：每次只预测 15% 的 Token。
3. **最大输入长度限制**：512 个 Token，对长文档不友好。
4. **静态 Masking**：BERT 的 masking 在数据预处理阶段完成（而非动态 masking），每个 epoch 相同——RoBERTa 改进为动态 masking。
5. **NSP 的有效性争议**：后续工作（如 RoBERTa）发现取消 NSP 在某些任务上效果更好。

---

## 六、关键知识点总结

| 知识点 | 核心要点 |
|-------|---------|
| **核心创新** | MLM + NSP 实现双向预训练 |
| **模型架构** | Transformer Encoder 多层堆叠 |
| **分词方式** | WordPiece（30k 词表） |
| **输入表示** | Token + Segment + Position Embedding 求和 |
| **预训练数据** | BooksCorpus + Wikipedia（33亿词） |
| **微调方式** | 加载预训练权重 + 简单分类层 + 端到端训练 |
| **关键超参数** | LR 2e-5~5e-5，Batch Size 16/32 |
| **主要贡献** | 通用语义表示 + 双向上下文理解 |

---

