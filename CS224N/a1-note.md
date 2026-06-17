# CS224N Assignment 1 — Exploring Word Vectors 笔记

## Part 1：基于计数的词向量（Count-Based Word Vectors）

### 整体流程

原始影评文本
    ↓
Q1.1 提取所有不重复的词 → 得到一个词表
    ↓
Q1.2 构建共现矩阵 → 每个词用一个超长向量表示（维数 = 词表大小）
    ↓
Q1.3 SVD 降维 → 把超长向量压缩到 2 维 同时尽量保留高维向量的距离关系
    ↓
Q1.4 画散点图 → 每个词变成图上的一个点 二维
    ↓
Q1.5 看图分析 → 找聚类、找异常

### Q1.1 distinct_words（2 分）

**做了什么：** 把语料库所有出现过的单词取出来，去重、排序。

**为什么：** 后面需要用词表来定位共现矩阵的行和列。

**关键代码：**
`python
flat_list = [word for doc in corpus for word in doc]
unique_words = set(flat_list)
corpus_words = sorted(unique_words)
n_corpus_words = len(corpus_words)
`

### Q1.2 compute_co_occurrence_matrix（3 分）

**做了什么：** 构建一个 词表大小 × 词表大小 的矩阵，M[中心词][上下文词] 记录它们在指定窗口内共同出现的次数。

**核心思想：** “You shall know a word by the company it keeps”（Firth, 1957）—— 一个词的意思由它周围的词定义。

**窗口机制：** 以每个词为中心，取前后 n 个词（默认 n=4）作为上下文。边缘位置窗口自动收缩。

**为什么：** 将单词表示为高维向量，相似的词（同义词、相关词）会有相似的共现模式。

### Q1.3 
educe_to_k_dim（1 分）

**做了什么：** 用 TruncatedSVD（截断奇异值分解）把共现矩阵从高维降到 2 维。

**为什么：** 原始共现矩阵维度 = 词表大小（几千维），没法直接画图。SVD 在尽量保留向量间距离关系的前提下压缩维度。

**关键代码：**
`python
svd = TruncatedSVD(n_components=k, n_iter=n_iters)
M_reduced = svd.fit_transform(M)
`

### Q1.4 plot_embeddings（1 分）

**做了什么：** 把 2 维词向量画成散点图，每个点标上对应的单词。

**为什么：** 可视化才能肉眼观察词与词之间的关系。

### Q1.5 分析（3 分）

**做了什么：** 观察散点图，找聚类、找异常。

**核心结论：**
- 语义相近的词（如 large / massive / huge；fascinating / good / interesting）会聚在一起
- 有些语义相关的词（如 movie / story）可能距离较远 —— 反映共现矩阵仅基于局部窗口共现，语义捕捉有限

### 一句话总结

> 共现矩阵 = 用“邻居词”来定义每个词的意思；SVD = 把定义压缩成 2 个数字以便画出来看。
