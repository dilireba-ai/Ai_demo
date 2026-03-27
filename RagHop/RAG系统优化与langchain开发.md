

## 第一部分：主流 RAG 架构讲解 — Native / Advanced / Modular RAG

### 一、RAG 的基本概念回顾

RAG（Retrieval-Augmented Generation，检索增强生成）是一种将**外部知识检索**与**大语言模型生成能力**结合的技术框架。  
它解决了模型“知识截止”、“幻觉输出”和“难以解释”等问题。

通俗一点理解：

> 传统大模型像一个“记忆有限的专家”；RAG 就是在他身边配一个“智能助理”，帮他从资料库里找出相关内容，然后再由专家总结回答。

* * *

### 二、Native RAG：最基础的检索增强架构

#### 架构流程

1. 用户输入问题

2. 通过向量化检索，从知识库找到最相似的文档

3. 将检索结果拼接到提示词中

4. 调用大模型生成回答

#### 通俗示例

假设我们问模型：“介绍一下RAG的核心流程。”  
系统内部会做以下几步：

```python
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import FAISS
from langchain.llms import OpenAI
from langchain.chains import RetrievalQA

# 1. 建立向量知识库
embeddings = OpenAIEmbeddings()
vector_store = FAISS.from_texts(["RAG是一种检索增强的生成架构", 
                                 "它结合了检索系统和生成模型"], embeddings)

# 2. 构建检索问答链
qa = RetrievalQA.from_chain_type(
    llm=OpenAI(),
    retriever=vector_store.as_retriever()
)

# 3. 运行
print(qa.run("RAG的作用是什么？"))
```

👉 输出结果：

```
RAG能让模型结合外部资料进行回答，减少幻觉，提高知识准确性。
```

#### 优点

* 简单、快速、易上手

* 适合文档类知识问答

#### 缺点

* 检索结果直接拼接，容易出现“信息干扰”

* 上下文长度有限，召回的文档越多效果越差

* 不支持模块化优化（如 reranker、chunk 优化）

* * *

### 三、Advanced RAG：增强版检索与生成协同架构

Advanced RAG 在基础版的基础上，加入了更多“精细化组件”：  
例如：

* **重排序（Reranking）**：用模型判断哪些检索结果最相关

* **查询改写（Query Rewriting）**：对用户问题进行改写以提升检索命中率

* **摘要压缩（Summarization）**：对检索结果摘要化，提高输入效率

* **多阶段融合（Multi-hop）**：可跨多个知识点综合回答

#### 实际应用场景

如在**金融报表问答系统**中：  
用户提问“2023年利润同比增长多少？”  
Advanced RAG 会：

1. 自动改写问题为“2023利润同比增长率是多少？”

2. 从多个财报 PDF 中召回片段

3. 用 reranker 选出包含“利润同比”关键字的最佳片段

4. 将片段摘要成一句核心信息再送给 LLM 生成最终答案。

#### 简化实现示例（伪代码）

```python
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import LLMChainExtractor

compressor = LLMChainExtractor.from_llm(OpenAI())
retriever = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=vector_store.as_retriever()
)

qa_advanced = RetrievalQA.from_chain_type(
    llm=OpenAI(),
    retriever=retriever
)
```

这个版本能在保证信息完整的同时减少噪声输入，提高答案的准确率。

#### 优点

* 模块间可优化（rerank、压缩、query rewrite）

* 对复杂问题的多跳推理更强

* 更适合企业内部问答、政策文件解析

#### 缺点

* 结构复杂、延迟更高

* 需较多算力与模型调用

* * *

### 四、Modular RAG：模块化可扩展架构

Modular RAG 是目前企业项目中的主流方向，它把整个流程拆成独立模块，方便替换和升级。

#### 模块划分

| 模块       | 作用      | 可替换组件示例                   |
| -------- | ------- | ------------------------- |
| 文本清洗     | 保证数据质量  | PyMuPDF, Unstructured.io  |
| 向量化      | 把文本转为向量 | BGE, OpenAI, Instructor   |
| 检索器      | 检索候选文档  | FAISS, Milvus, Weaviate   |
| Reranker | 重排文档    | Cohere, BAAI/bge-reranker |
| 上下文压缩    | 提取重点    | LLM summarizer            |
| 回答生成     | 最终答案生成  | Qwen2, GPT-4, DeepSeek    |

#### 示例：组合式架构

```python
def modular_rag_pipeline(query):
    # 1. Query 改写
    rewritten = query_rewrite(query)

    # 2. 检索候选文档
    docs = retriever.search(rewritten)

    # 3. 重排序
    top_docs = reranker.rank(docs)

    # 4. 压缩
    compressed = summarizer.summarize(top_docs)

    # 5. 生成回答
    return llm.generate_answer(query, compressed)
```

#### 优点

* 可针对不同任务组合最佳模块

* 支持企业多模态数据（图像、结构化表、日志）

* 可与工作流工具（如 RAGFlow、LangGraph）集成

#### 实际企业案例

👉 在制造业企业质量管理系统中，Modular RAG 常用于：

* 检索设备故障日志

* 自动生成维修建议报告

* 结合视觉识别报告形成多模态分析

* * *

### 五、小结对比

| 架构类型         | 特点      | 适用场景          | 示例工具                    |
| ------------ | ------- | ------------- | ----------------------- |
| Native RAG   | 基础版、一体式 | FAQ 问答、小型知识库  | LangChain, FAISS        |
| Advanced RAG | 加强检索精度  | 财报分析、长文档摘要    | Reranker, Query Rewrite |
| Modular RAG  | 模块可替换   | 企业级知识系统、多模态检索 | RAGFlow, LangGraph      |



## 第二部分：RAG 各个节点的优化技巧详解

### a. 原始数据的质量决定 RAG 的效果

RAG 的表现不仅取决于模型能力，更取决于**知识库中数据的质量**。  
一句话总结：

> “输入脏数据，输出垃圾答案。”  
> 所以数据清洗与处理，是所有高质量 RAG 系统的核心起点。

* * *

### i. 原始数据的清理方法

#### （1）去除无效文本内容

很多 PDF、Word 文档会包含页眉页脚、页码、重复版权声明，这些都会在检索时干扰相似度计算。  
我们通常用正则表达式或分块策略来清除。

**代码示例：使用正则表达式清除噪声字符**

```python
import re

def clean_text(text):
    """清理文本中的控制字符与重复空格"""
    # 移除控制符（如回车、制表符、非打印字符）
    text = re.sub(r'[\x00-\x08\x0B-\x0C\x0E-\x1F]', '', text)
    # 移除多余空格
    text = re.sub(r'\s+', ' ', text)
    # 去除页码、特殊符号
    text = re.sub(r'第\d+页', '', text)
    return text.strip()

sample = "第1页\nThis is a sample report. ©2024 Company.\n\n\n"
print(clean_text(sample))
```

👉 输出：

```
This is a sample report. ©2024 Company.
```

#### （2）分段（Chunking）优化

RAG 检索依赖文本块（chunk）向量化。  
Chunk 太大 → 检索不准；Chunk 太小 → 上下文不完整。  
经验上：

* 普通文本：300~500 tokens 一块；

* 结构化报告或规范文件：200~300 tokens 一块；

* 技术论文：400~800 tokens 一块（保持语义完整）。

**示例：LangChain 自动分块**

```python
from langchain.text_splitter import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=80)
texts = splitter.split_text("原始文档的长文本内容……")
print(f"共分成 {len(texts)} 段，每段约 {len(texts[0])} 字符")
```

* * *

### ii. 图片 / 表格数据的处理

现实中的知识库不仅有纯文本，还有大量 PDF 表格、图片报告、流程图、扫描件。  
这些非结构化数据需要转换为模型可理解的文字或结构化形式。

#### （1）表格数据提取

使用 **Camelot** 或 **pdfplumber** 可提取表格为 CSV，方便结构化入库。

```python
import pdfplumber

with pdfplumber.open("report.pdf") as pdf:
    first_page = pdf.pages[0]
    table = first_page.extract_table()
    for row in table:
        print(row)
```

👉 输出：

```
['年份', '收入', '利润']
['2023', '120亿', '15亿']
['2024', '145亿', '21亿']
```

#### （2）图片中的文字（OCR）

可用 **PaddleOCR** 或 **TesseractOCR** 提取扫描件文字。

```python
from paddleocr import PaddleOCR

ocr = PaddleOCR(use_angle_cls=True, lang="ch")
result = ocr.ocr("scanned_page.jpg")
for line in result[0]:
    print(line[1][0])  # 输出识别文字
```

👉 输出：

```
2024年度财务报告
收入总额：145亿人民币
```

#### （3）多模态数据的进一步利用

当企业文档包含图表（例如损益折线图），可以使用 `ChartOCR` 或 `PlotDigitizer` 提取数据点，再与文本说明合并入知识库。  
这属于**多模态 RAG（Multi-modal RAG）** 的前置处理部分。

* * *

### iii. 文档处理辅助工具

原始数据通常来源多样（Word、PDF、PPT、HTML等），不同格式需要不同的处理方式。以下是三个常见且实用的辅助工具。

* * *

#### （1）PyMuPDF

**功能**：从 PDF 中提取文本、图片、表格坐标，适合技术报告和财务文档。  
**优势**：轻量、解析速度快、支持中英文。

**示例：提取 PDF 段落文本**

```python
import fitz  # PyMuPDF

doc = fitz.open("report.pdf")
for page in doc:
    text = page.get_text()
    print(text[:100])  # 打印每页前100个字符
```

**应用场景：**

* 抽取财报内容用于金融 RAG

* 提取政策文档中的条款内容

* 清除页眉页脚、页码并分块入库

* * *

#### （2）RAGFlow

**功能**：开源的可视化 RAG 工作流平台（由 DataCanvas 发布）。  
**优势**：模块化拖拽、支持自动 chunk、embedding、向量库连接（Milvus / FAISS）。  
**特色点：**

* 适合企业内部快速构建 RAG 流程

* 支持多格式数据接入（docx、csv、pdf、html）

* 自带 Embedding + QA 流程调优功能

**实际使用举例：**  
在 RAGFlow 界面上传多个政策 PDF 文件，系统自动：

1. 使用 PyMuPDF 抽取正文；

2. 用内置文本分块器分片；

3. 向量化入库；

4. 自动生成知识问答节点。

整个流程几乎无需代码，适合非技术人员使用。

* * *

#### （3）Unstructured.io

**功能**：专为多格式文档清洗与结构化的 Python 库。  
它能识别文档内部的标题、正文、表格、列表等结构，并输出 JSON 格式，非常适合后续的向量化处理。

**示例：处理复杂文档结构**

```python
from unstructured.partition.pdf import partition_pdf

elements = partition_pdf(filename="contract.pdf")
for el in elements[:5]:
    print(el.category, el.text[:50])
```

👉 输出：

```
Title 项目合同协议书
List 项目周期：2024-2025
Narrative 本合同由甲方与乙方共同签订...
```

**优势说明：**

* 自动识别文档层级结构

* 可过滤页眉、页脚、图例等无效部分

* 兼容 Markdown / HTML 输出格式

**应用场景：**

* 法律合同、政策法规类文档清洗

* 技术说明书自动知识化

* 大批量文档格式统一处理

* * *

### 小结

| 任务     | 推荐工具                           | 作用           |
| ------ | ------------------------------ | ------------ |
| 文本清洗   | 正则表达式 / LangChain TextSplitter | 去除噪声、分块优化    |
| 表格提取   | pdfplumber / Camelot           | 结构化数值内容      |
| 图片文字   | PaddleOCR / Tesseract          | OCR提取文字      |
| PDF文本  | PyMuPDF                        | 提取正文内容       |
| 工作流化   | RAGFlow                        | 自动化RAG流程     |
| 多格式结构化 | Unstructured.io                | 标题/表格/列表自动识别 |



## b. 数据分块策略（大小、语义、指定格式）、添加元数据

数据分块（Chunking）是 RAG 系统性能优化的关键环节。  
RAG 检索的单位不是整篇文档，而是“被切成块的语义片段”。  
好的分块策略能显著提高召回率与问答准确度。

* * *

### （1）按大小分块

最常见、最基础的方式，根据字数或 tokens 数进行定长切分。

**示例：**

```python
from langchain.text_splitter import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
texts = splitter.split_text("这是一段很长的政策文件内容……")
print(f"生成 {len(texts)} 个文本块")
```

**优点：**

* 简单易用，适合一般文档

* 兼容性强，便于批量构建知识库

**缺点：**

* 可能会把一句完整的语义拆开（语义断裂）

* 段落上下文关系丢失

* * *

### （2）按语义分块

语义分块会基于文本逻辑结构（标题、列表、句号等）来决定切分位置。  
例如政策文件可按“章节/条款”划分；科研论文可按“节”划分。

**示例：使用 Unstructured.io 自动语义分块**

```python
from unstructured.partition.pdf import partition_pdf
elements = partition_pdf("policy.pdf")
for e in elements:
    print(e.category, e.text[:40])
```

输出：

```
Title: 第二章 资金分配
Narrative: 各地应严格按照中央财政补助标准执行……
```

**优点：**

* 保留语义完整性

* 更适合政策、合同、规范类文本

**缺点：**

* 对格式化文档依赖较强

* 提取速度略慢

* * *

### （3）按指定格式分块

对表格、代码、对话等特殊内容，可指定格式标签进行分块。  
如：

* 表格独立存储

* 代码块加标签 `<code>...</code>`

* 对话块加 speaker 信息

**示例：**

```python
if "table" in block_type:
    metadata["type"] = "table"
elif "code" in block_type:
    metadata["type"] = "code"
```

这样在后续检索阶段，就能根据“type=table”来过滤掉不需要的段落。

* * *

### （4）添加元数据（Metadata）

每个文本块除了正文，还应附带元信息，帮助后续检索和解释。

常见元数据字段：

| 字段        | 含义   | 示例                       |
| --------- | ---- | ------------------------ |
| source    | 来源文件 | "annual_report_2024.pdf" |
| page      | 页码   | 12                       |
| section   | 章节名  | "财务分析"                   |
| type      | 内容类型 | "表格"、"正文"                |
| timestamp | 时间戳  | 2024-03-12               |

**示例：**

```python
docs = [
    {"text": "2024年利润增长15%", 
     "metadata": {"source": "annual_report.pdf", "page": 8, "section": "利润分析"}}
]
```

👉 这些信息在 RAG 中可用于：

* 检索结果溯源（知道答案来自哪个文件）

* 检索过滤（只查“section=政策解读”）

* 前端展示增强（可在回答中附“出处引用”）

* * *

## c. Advanced-RAG：RAG进阶使用技巧

### i. 索引优化

索引是检索的“地图”。构建方式决定了后续查找的速度与准确率。

* * *

#### （1）滑动窗口方法

当文本中语义连续时，可以采用**滑动窗口（Sliding Window）**重叠分块，避免语义被截断。

**示例：**

```python
splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=100)
texts = splitter.split_text(long_text)
```

这样每个片段会重叠100字符，保证上下文连续。

**应用场景：**

* 技术规范、专利说明、法律条款

* 一句话跨多句表达关键语义时

* * *

#### （2）细粒度分段

在同一页或章节中，可以先粗分块，再进行二级切分。  
例如：

1. 按章节切；

2. 章节内再按句号或换行分小段。

**好处：**

* 检索时召回更精准；

* 可在 rerank 阶段动态组合上下文。

* * *

#### （3）合并元数据

将来源、标题、时间、标签等元信息写入索引中，以增强语义检索。  
例如在 Milvus 或 FAISS 中将 metadata 一同存入向量库：

```python
vector_store.add_texts(
    texts=["利润同比增长15%"],
    metadatas=[{"source": "report.pdf", "section": "财务摘要"}]
)
```

这能让模型回答时引用正确来源。

* * *

### ii. 预检索过程

#### （1）查询构建

原始用户问题往往模糊，需先转化为更明确的检索查询。  
例如：

| 原问题         | 改写后查询                  |
| ----------- | ---------------------- |
| “今年利润怎么样？”  | “2024年利润同比增长率是多少？”     |
| “政策支持哪些行业？” | “2024年中央财政支持的重点行业有哪些？” |

**代码实现（LLM改写查询）**

```python
prompt = f"请将以下问题改写为适合文档检索的精确查询：{query}"
query_rewrite = llm.generate(prompt)
```

* * *

#### （2）查询优化（重写、分解、扩展）

复杂问题可分为多子问题，分别检索后再汇总。  
例如：

> “比较2023与2024年的研发投入变化”  
> → 拆解为  
> ① 检索2023研发投入  
> ② 检索2024研发投入  
> ③ 由 LLM 计算变化。

**伪代码：**

```python
q1, q2 = split_query("比较2023与2024年的研发投入变化")
a1, a2 = retrieve(q1), retrieve(q2)
final = llm.summarize(a1, a2)
```

* * *

#### （3）查询路径

在多知识库系统中（如政策库、财报库、日志库），可以定义“查询路径”：

```python
if "政策" in query:
    retriever = policy_vector_db
elif "利润" in query:
    retriever = finance_vector_db
```

这可以显著提升检索效率与相关性。

* * *

### iii. 检索后过程

#### （1）重新排序块（Rerank）

Reranker 是 Advanced-RAG 的标志组件。  
它通过语义模型（如 `bge-reranker-large`）重新评估检索结果相关度。

**示例：**

```python
from FlagEmbedding import FlagReranker

reranker = FlagReranker("BAAI/bge-reranker-large")
scores = reranker.compute_score(["用户问题"], docs)
top_docs = sorted(zip(docs, scores), key=lambda x: -x[1])[:3]
```

输出：最相关的前3个文档块。

**应用效果：**

* 降低错误召回；

* 保证输入给大模型的上下文最优。

* * *

#### （2）上下文压缩

当检索结果太长时，可以使用 LLM 对上下文摘要化，压缩成“精华内容”。

**示例：**

```python
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import LLMChainExtractor

compressor = LLMChainExtractor.from_llm(OpenAI())
retriever = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=vector_store.as_retriever()
)
```

**效果：**

* 减少输入 tokens 成本；

* 避免模型被长文本干扰；

* 更聚焦核心信息。

* * *

### ✅ 小结

| 阶段   | 技术手段                | 关键目标     | 示例工具                         |
| ---- | ------------------- | -------- | ---------------------------- |
| 数据分块 | 按大小 / 语义 / 格式 / 元数据 | 保证检索粒度合适 | LangChain, Unstructured.io   |
| 索引优化 | 滑动窗口、细粒度分段、合并元数据    | 提升召回率    | FAISS, Milvus                |
| 预检索  | 查询改写、优化、路径          | 提高检索命中率  | LLM, LangChain               |
| 检索后  | Reranker, 上下文压缩     | 提升最终回答质量 | bge-reranker, LLM summarizer |



## d. 提升检索准确率的方法

RAG的检索模块就像“信息雷达”，精度越高，后续生成越稳。  
准确率低的系统往往表现为：

> 模型“答非所问”、“答偏题”或“引用错误内容”。

所以提高检索准确率的核心是：  
**优化检索策略 + 解决召回问题。**

* * *

### i. 检索策略（从小到大、分层合并、混合检索）

#### （1）从小到大检索（Narrow → Expand）

优先在高相关知识库中检索，小范围召回后再扩大范围。

**示例：**

```python
def hierarchical_search(query):
    # 一级：高优先级知识库
    docs_primary = retriever_primary.get_relevant_documents(query)
    if not docs_primary:
        # 二级：全局知识库
        docs_secondary = retriever_global.get_relevant_documents(query)
        return docs_secondary
    return docs_primary
```

**应用场景：**  
如公司内部有多个部门文档库，可先查“财务知识库”，查不到再查“综合库”。

* * *

#### （2）分层合并检索（Layered Merge）

对不同数据类型（政策、表格、公告）分别检索，然后按得分融合。

**示例：**

```python
results_text = retriever_text.similarity_search(query)
results_table = retriever_table.similarity_search(query)
merged = results_text + results_table
final = sorted(merged, key=lambda x: x.score, reverse=True)
```

这种方式能有效融合多模态结果，提升召回覆盖率。

* * *

#### （3）混合检索（Hybrid Search）

同时结合：

* **语义检索（Embedding Similarity）**

* **关键词检索（BM25 / Elasticsearch）**

**原因：**

> 语义检索理解意思，但可能漏掉关键词；  
> 关键词检索精确匹配，但语义弱。  
> 混合检索结合两者优势。

**示例：**

```python
semantic_results = vector_store.similarity_search(query, k=5)
keyword_results = bm25_search(query, k=5)
combined = rerank(semantic_results + keyword_results)
```

**案例说明：**  
在法规类问答中，“征收标准”这类关键词特别关键，BM25检索能补足语义召回的不足。

* * *

### ii. 检索问题与解决方案

| 问题     | 典型表现            | 解决方案                  |
| ------ | --------------- | --------------------- |
| 召回太少   | 模型回答模糊、频繁“我不确定” | 扩展检索范围、增加query重写      |
| 召回过多   | 上下文太杂、答非所问      | 使用reranker过滤、上下文压缩    |
| 噪声干扰   | 模型引用错误片段        | 添加元数据过滤、提高chunk质量     |
| 新旧版本混乱 | 回答引用旧文档         | 增加时间戳过滤，优先最新数据        |
| 用户问题含糊 | 模型找不到对应资料       | 启用LLM Query Rewrite模块 |

**实战技巧**：

* 对于模糊问题 → 用 **LLM 改写查询**

* 对于多目标问题 → 用 **Multi-query Expansion**

* 对于大型知识库 → 用 **索引时间戳过滤 + 权重重排**

* * *

## e. 检索后置处理技术

RAG的后处理是“让模型少出错”的关键阶段。  
检索后文本往往需要**过滤、压缩、排序**，才能保证输入给LLM的内容精准。

* * *

### i. 重新排序（Rerank）

**作用：** 对检索结果进行语义重排，让最相关的段落排在前面。  
主流方法是使用跨编码器（Cross-Encoder）模型进行“语义相关度打分”。

**常用模型：**

* BAAI/bge-reranker-large

* Cohere rerank

* M3E reranker

**示例：**

```python
from FlagEmbedding import FlagReranker
reranker = FlagReranker("BAAI/bge-reranker-large")
scores = reranker.compute_score(["什么是碳中和政策"], retrieved_docs)
top_docs = sorted(zip(retrieved_docs, scores), key=lambda x: -x[1])[:3]
```

**优势：**

* 显著提升相关度；

* 避免“高分但无关”问题；

* 是 Advanced-RAG 标配模块。

* * *

### ii. 压缩 / 校正（Compression & Correction）

当检索结果太多、信息重复时，可通过 **压缩（Summarization）** 与 **校正（Validation）** 来提炼核心内容。

#### （1）上下文压缩

通过小模型或LLM生成简版摘要，仅保留核心信息：

```python
from langchain.retrievers.document_compressors import LLMChainExtractor
compressor = LLMChainExtractor.from_llm(OpenAI())
compressed_docs = compressor.compress_documents(retrieved_docs)
```

**效果：**  
减少输入tokens成本，提高回答速度。

#### （2）语义校正

对多个文档的内容进行一致性校验（例如矛盾检测、日期冲突等），可使用模型自检：

```python
prompt = f"请检查以下两段内容是否存在矛盾：{text1}\n{text2}"
result = llm.generate(prompt)
```

**实际应用场景：**

* 检测不同版本文件是否一致；

* 过滤掉过期或重复信息。

* * *

## f. LLM内容生成的稳定性优化

生成阶段的目标是“稳定、可控、可解释”。  
主要优化方向包括：**Prompt模板设计** 与 **Self-RAG机制**。

* * *

### i. Prompt提示词设计

Prompt设计决定了模型“怎么用检索结果回答问题”。

#### （1）标准结构

```
你是一名专业助手。
根据以下检索到的资料，回答用户问题。
资料：
{context}
问题：
{question}
请用简洁、准确、条理清晰的语言回答。
```

#### （2）技巧

| 技巧               | 说明       | 示例              |
| ---------------- | -------- | --------------- |
| Role Prompt      | 指定角色语气   | “你是一名政策研究专家”    |
| Chain-of-Thought | 引导模型思考过程 | “请逐步分析理由再给出结论”  |
| Constraint       | 明确回答范围   | “仅基于资料回答，不自行编造” |
| Style            | 统一输出格式   | “用项目符号列出要点”     |

#### （3）Prompt模板示例（LangChain风格）

```python
from langchain.prompts import PromptTemplate

prompt = PromptTemplate(
    template="""
你是一位领域专家。
请基于以下资料回答问题：
资料：{context}
问题：{question}
要求：回答基于事实，分点列出。
""",
    input_variables=["context", "question"]
)
```

* * *

### ii. Self-RAG（自反馈检索增强生成）

Self-RAG 是一种让模型**自检和自纠**的增强生成方式。  
流程如下：

1. 模型先根据检索结果生成答案；

2. 再自我评估答案可信度；

3. 若得分不足，则触发二次检索或重新生成。

**伪代码流程：**

```python
answer = llm.generate(context, query)
score = llm.evaluate_answer(answer, query)

if score < 0.7:
    context_new = retriever.get_relevant_documents(query + " 更多细节")
    answer = llm.generate(context_new, query)
```

**实际案例：**  
在金融问答场景中，当模型第一次回答“利润增长15%”时，Self-RAG可能检测到引用年份不明确，然后自动补充检索“2024年利润增长率”，再输出更准的结果。

**优点：**

* 自动纠错；

* 提升事实一致性；

* 减少幻觉（hallucination）。

* * *

### ✅ 小结

| 模块    | 核心技术               | 作用        | 工具示例                         |
| ----- | ------------------ | --------- | ---------------------------- |
| 检索优化  | 分层/混合检索、Query优化    | 提升召回准确率   | FAISS, BM25, LangChain       |
| 检索后处理 | Rerank, 压缩, 校正     | 精简输入，减少噪声 | BGE-Reranker, LLM summarizer |
| 生成优化  | Prompt设计, Self-RAG | 稳定输出、减少幻觉 | LangChain, GPT, DeepSeek     |



**3. RAG 检索结果评估**  
包含：  
a. 评估指标（召回率、准确率、响应相关性）  
b. 手动构建测试集  
c. 主流评估框架（RAGAS、Phoenix、TruLens）  
d. 评估结果的应用（优化策略与系统构建）

这一部分是课程中**“RAG 系统性能监控与改进”**模块的核心内容，用来讲清楚：

> 如何判断一个 RAG 系统“好不好用”，以及如何根据评估结果持续优化。

* * *

## 3. RAG 检索结果评估

RAG 系统的评估目标是回答三个问题：

1. 模型检索到的信息是否**正确且相关**？

2. 模型生成的答案是否**符合事实**？

3. 整个系统在**稳定性与泛化性**上表现如何？

* * *

### a. 评估指标：召回率、准确率、响应相关性

#### （1）召回率 Recall

衡量系统是否“漏掉”相关内容。

> 举例：  
> 系统该召回10个相关段落，但只召回了8个 → 召回率 = 0.8



#### （2）准确率 Precision

衡量系统召回的内容是否“都是对的”。

> 比如系统召回了10条，有7条真正相关 → 准确率 = 0.7



#### （3）F1值

平衡召回率与准确率，用于整体衡量检索质量

#### （4）响应相关性（Relevance）

衡量检索结果与问题的语义匹配程度。  
通常由模型或人工评分（如1-5分制）：

| 分数  | 含义           |
| --- | ------------ |
| 5   | 与问题高度相关，直接回答 |
| 3   | 有部分相关信息      |
| 1   | 无关内容或噪声      |

#### （5）事实一致性（Faithfulness）

检查生成的回答是否忠实于原文资料。  
例如模型回答“增长20%”而资料中写“15%”，则不一致。

**工具：**  
RAGAS 和 TruLens 都能自动计算该指标（见后文）。

* * *

### b. 手动构建“问题—标准答案”测试集

为了客观评估 RAG 系统，需要先建立一套 **人工测试集（Golden Dataset）**。

#### （1）构建步骤

1. **收集高质量问答样本**：从真实用户问题或FAQ中选取

2. **标注标准答案**：由专家人工给出正确答案

3. **定义检索范围**：明确每个问题应该在哪个文档中找到

4. **存储成 JSON / CSV 格式**

**示例：**

```json
[
  {
    "question": "2024年公司利润增长多少？",
    "reference": "利润同比增长15%，主要来自海外市场扩张。",
    "ground_truth": "公司2024年利润同比增长约15%。"
  },
  {
    "question": "碳中和政策的主要目标是什么？",
    "reference": "实现2030年前碳达峰、2060年前碳中和。",
    "ground_truth": "中国计划2030年前碳达峰、2060年前碳中和。"
  }
]
```

#### （2）工具推荐

* 可使用 `pandas` 生成 CSV 格式

* 或结合 **LangChain Evaluation Framework** 自动化测试

**代码示例：**

```python
import pandas as pd

data = [
    {"question": "2024利润增长多少？", "answer": "15%", "ground_truth": "15%"},
    {"question": "政策目标是什么？", "answer": "2030达峰，2060中和", "ground_truth": "2030达峰，2060中和"}
]
df = pd.DataFrame(data)
df.to_csv("rag_evalset.csv", index=False)
```

* * *

### c. 评估框架（RAGAS、Phoenix、TruLens）

#### （1）RAGAS（Retrieval-Augmented Generation Assessment Suite）

由 Hugging Face 开源，用于**自动化评估RAG系统质量**。

**评估指标包括：**

* Faithfulness（事实一致性）

* Context Precision / Recall（上下文准确与召回）

* Answer Relevance（回答相关性）

* Context Relevance（上下文相关性）

**典型用法：**

```python
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevance
from datasets import Dataset

data = {
    "question": ["什么是碳中和？"],
    "contexts": [["碳中和是指二氧化碳排放量与吸收量相抵消"]],
    "answer": ["碳中和是二氧化碳排放与吸收平衡的状态"],
    "ground_truth": ["碳中和是排放量与吸收量相抵消"]
}
dataset = Dataset.from_dict(data)
results = evaluate(dataset, metrics=[faithfulness, answer_relevance])
print(results)
```

👉 输出：

```
{'faithfulness': 0.93, 'answer_relevance': 0.89}
```

**特点：**

* 结构清晰，可直接量化结果；

* 支持自定义指标；

* 可集成进LangChain pipeline。

* * *

#### （2）Phoenix

由 Arize AI 开发的可视化 RAG 调试与评估平台。  
**功能：**

* 可直接上传问题与答案；

* 自动打分 + 可视化 Embedding 分布；

* 支持查看不同版本模型间的评估对比。

**适合场景：**  
企业内部模型调优、版本对比、可视化报告。

* * *

#### （3）TruLens

TruEra 出品的开源 RAG/LLM 评估工具。  
支持对 RAG pipeline 中的各个阶段打分，包括：

* 检索相关性

* 回答忠实度（Faithfulness）

* 语言流畅度（Fluency）

**示例：**

```python
from trulens_eval import Feedback, Tru
tru = Tru()

f_relevance = Feedback(llm_relevance, name="context_relevance")
f_faithful = Feedback(llm_faithfulness, name="faithfulness")
```

它可以直接嵌入你的 RAG 调用逻辑，实现“边运行边评估”。

* * *

### d. 评估结果的应用

#### i. 优化分块策略、嵌入模型、检索算法

通过对评估指标（如召回率、准确率）进行分析，可以反向优化系统设计：

| 问题表现  | 对应优化方向                                   |
| ----- | ---------------------------------------- |
| 召回率低  | 调整分块策略（chunk更小、更语义化）                     |
| 精准率低  | 替换embedding模型（如 bge-large 替代 OpenAI Ada） |
| 答非所问  | 增加 reranker 模块                           |
| 输出不稳定 | 引入 Self-RAG、上下文压缩                        |
| 响应慢   | 向量索引采用 HNSW 结构或 Milvus ANN 加速            |

**实战技巧：**

* 每轮调参后重新跑评估集；

* 通过可视化查看分块和检索分布；

* 自动保存每轮评分（如 `results_v1.2.csv`）。

* * *

#### ii. 构建高性能 RAG 系统

最终目标是让评估体系成为 **RAG 系统持续优化的闭环**：

**流程示意：**

```
数据清洗 → 分块 → 向量化 → 检索 → 生成 → 评估 → 优化
```

**自动化评估示例（伪代码）**

```python
for version in ["bge-small", "bge-large", "text-embedding-3"]:
    rag_system = build_rag(version)
    scores = run_ragas_eval(rag_system, testset)
    log_to_dashboard(version, scores)
```

这样你就能清楚地比较不同模型、不同参数下的效果差异。

**可视化建议：**

* 用 **TruLens Dashboard** 或 **Phoenix Panel** 展示指标趋势；

* 建立内部“RAG质量评分表”，长期追踪。

* * *

### ✅ 小结

| 模块    | 关键点                       | 代表工具                       |
| ----- | ------------------------- | -------------------------- |
| 评估指标  | 召回率、准确率、相关性、忠实度           | 通用统计方法                     |
| 测试集构建 | 问题-标准答案配对                 | pandas, JSON               |
| 自动化框架 | RAGAS / Phoenix / TruLens | 量化 + 可视化                   |
| 应用优化  | 分块、embedding、算法调整         | LangChain + FAISS + Milvus |

**4. 复杂检索策略和范式**  
包含：  
a. GraphRAG  
b. Contextual Retrieval  
c. 多模态 RAG  
d. Agentic-RAG

这是RAG课程体系中最“进阶”的部分，重点在于：

> 让模型从“检索文本”进化为“理解知识、语境与多模态世界”的高级RAG系统。

* * *

## 4. 复杂检索策略和范式

RAG 已不再局限于“文档+问答”的简单架构。  
当面对多模态数据、长上下文、多跳推理时，需要引入更强的检索范式：

* **GraphRAG**：让知识“联网”；

* **Contextual Retrieval**：让对话“有记忆”；

* **多模态 RAG**：让检索“看得懂图片和视频”；

* **Agentic-RAG**：让系统“会思考、会规划”。

* * *

### a. GraphRAG（图谱增强检索）

GraphRAG 是通过**图结构（Graph）**增强语义检索的一种新型RAG形式。  
它将知识点之间的“关系”显式建模，用于实现更智能的问答。

* * *

#### i. 利用图结构增强语义检索

传统RAG依靠向量相似度，而GraphRAG通过“节点-关系”结构找出隐含关联。

> 举例：  
> 用户问：“张三负责的项目与李四的合作成果是什么？”  
> 普通RAG只会找文本片段；  
> GraphRAG则能沿着关系链追溯“张三→项目A→李四→论文B”。

**核心思路：**

1. 先对文档做实体识别（Person、Org、Event、Date等）；

2. 建立节点（实体）与边（关系）；

3. 检索时不仅按语义相似度，还按关系路径搜索。

**示例：Neo4j 构建知识图谱**

```python
from py2neo import Graph, Node, Relationship

graph = Graph("bolt://localhost:7687", auth=("neo4j", "password"))
alice = Node("Person", name="张三")
bob = Node("Person", name="李四")
project = Node("Project", name="项目A")
graph.create(Relationship(alice, "参与", project))
graph.create(Relationship(bob, "合作", project))
```

这样，当RAG接到查询“张三和李四的合作项目”时，可以先通过图数据库快速检索出相关实体节点，再回调原文内容生成答案。

* * *

#### ii. 构建知识图谱，实现更精准的知识问答

知识图谱可以看作“语义索引”的高维结构版本。  
**优势：**

* 支持“多跳推理”问题（A 与 B 的关系、原因链条）；

* 支持“语义聚合”（某主题下所有实体）；

* 支持事实验证（是否存在矛盾）。

**案例：**  
在金融RAG系统中，图谱节点可包括：

* 企业 → 产品 → 市场份额 → 财报 → 投资关系  
    从而回答：“哪些企业同时在新能源汽车和储能领域布局？”

**常用工具链：**

* 图谱构建：Neo4j / ArangoDB / TigerGraph

* 图谱检索：GraphGPT / GraphRAG / KGLangChain

* 向量+图混合：Knowledge Graph + FAISS

* * *

### b. Contextual Retrieval（上下文增强检索）

Contextual Retrieval 是一种面向多轮对话与上下文语义理解的RAG检索策略。  
它让模型在检索时理解“上下文逻辑”和“语义连续性”。

* * *

#### i. 基于上下文和多轮对话的高级检索策略

在连续问答场景中，用户的问题往往省略关键信息：

> 用户：“这家公司去年利润是多少？”  
> 模型需要结合上文的“这家公司=小鹏汽车”。

**解决方案：**

1. 对对话历史做语义记忆；

2. 自动合成“上下文扩展查询”；

3. 再执行检索。

**代码示例（LangChain Memory 模式）**

```python
from langchain.chains import ConversationalRetrievalChain
qa = ConversationalRetrievalChain.from_llm(
    llm=OpenAI(),
    retriever=vector_store.as_retriever()
)
chat_history = [("小鹏2024年营收是多少？", "约350亿")]
result = qa({"question": "利润呢？", "chat_history": chat_history})
print(result["answer"])
```

**效果：**  
模型自动识别“利润”指的是“小鹏2024年利润”，检索更精准。

* * *

#### ii. 实现对结构化数据的精准检索

对于表格类数据，可通过“结构化上下文绑定”让模型检索特定列、特定时间段的数据。

**示例：**

```python
query = "2023年新能源补贴支出"
retrieval_filter = {"year": 2023, "category": "新能源"}
results = vector_db.similarity_search_with_filter(query, filter=retrieval_filter)
```

**应用场景：**

* 财务分析类RAG

* 政策与时间敏感问答

* 动态上下文问答系统

* * *

### c. 多模态 RAG

多模态 RAG 将文本、图像、音频、视频等信息一并引入检索。

> 不再局限“文字问文字”，而是“文字问图像”“图像问视频”。

* * *

#### i. 融合图像、视频等多模态信息

多模态RAG的核心是“多模态特征对齐”（Feature Alignment）。  
常见方式：

* 使用 CLIP / EVA-CLIP 提取图文向量；

* 使用 BLIP-2 / Qwen2-VL / Florence2 等多模态模型做embedding；

* 向量统一存储在同一检索空间中。

**示例：**

```python
from sentence_transformers import SentenceTransformer
model = SentenceTransformer("clip-ViT-B-32")
image_emb = model.encode(["image.jpg"])
text_emb = model.encode(["展示新能源电池结构图"])
```

这样，就能实现：

> “找出文档中与这张电池图最相关的技术描述。”

* * *

#### ii. 实现更全面的信息融合与理解

多模态RAG让检索不仅限于文字理解，还能处理：

* 产品外观与技术文档对齐；

* 视频会议内容与会议纪要融合；

* 医学影像与诊断报告联动。

**案例：**  
在医疗RAG系统中：

* 影像→用 CLIP 模型抽取embedding；

* 报告→用文本embedding；

* 检索→找到相似影像+报告对；

* 输出→医生可读的诊断摘要。

**代表项目：**

* Qwen2-VL, LLaVA-Next, MiniGPT-5

* CLIP+FAISS 组合检索系统

* DeepSeek-VL 结构化视频理解

* * *

### d. Agentic-RAG（智能体驱动RAG）

Agentic-RAG 是当前最前沿的检索范式。  
它引入 **智能体（Agent）** 的概念，让模型具备“规划、执行、再检索”的能力。

* * *

#### i. 基于 Agent 的检索和生成策略

与传统RAG单次检索不同，Agentic-RAG 可以动态决定：

* 是否重新检索；

* 检索哪些数据源；

* 何时停止检索。

**工作流程：**

1. 用户提问

2. Agent 分析问题 → 决定检索策略

3. 调用RAG检索 → 生成部分答案

4. 自我反思是否需要补检

5. 最终生成回答

**示例：**

```python
from langchain.agents import initialize_agent, Tool
tools = [retrieval_tool, calculator_tool]
agent = initialize_agent(tools, llm=OpenAI(), agent_type="zero-shot-react-description")
agent.run("帮我查一下2024年新能源补贴政策，并计算平均补贴额")
```

* * *

#### ii. Agent 作为检索控制器，实现智能检索与生成

Agent 可以根据任务类型选择不同检索策略：

* 对“事实类问题” → 精确检索；

* 对“推理类问题” → 多步检索 + 逻辑生成；

* 对“综合类问题” → 多模态融合检索。

它相当于在RAG系统外层加了一层“大脑”，让系统有“决策力”。

* * *

#### iii. 动态检索路径（Dynamic Retrieval Planning）

传统RAG是固定流程；Agentic-RAG能在运行时动态规划：

> “根据当前问题→先查哪个库→再看是否补查→决定是否生成”。

**示例逻辑：**

```python
if "计算" in query:
    agent.use("数值数据库")
elif "政策" in query:
    agent.use("政策知识库")
else:
    agent.use("综合库")
```

**典型应用场景：**

* 企业级问答机器人（如企业内部多部门知识整合）

* 科研资料自动综述系统

* 智能报告生成系统

* * *

### ✅ 小结

| 范式                   | 核心特征    | 优势        | 典型场景        |
| -------------------- | ------- | --------- | ----------- |
| GraphRAG             | 图谱+关系检索 | 多跳推理、精准问答 | 知识图谱、企业关系网  |
| Contextual Retrieval | 上下文感知检索 | 多轮对话理解    | 智能客服、问答机器人  |
| 多模态 RAG              | 图像/视频融合 | 视觉与文本融合理解 | 医疗影像、工业检测   |
| Agentic-RAG          | 智能体动态检索 | 自主规划与控制   | 企业知识中枢、科研系统 |



**5. Graph RAG 工作原理与应用实战**  
**6. 实战：基于 GraphRAG 构建一个可进行知识推理和问答的 RAG 系统**

这部分是整个课程中**最具实践价值**的模块，会让学员真正理解 GraphRAG 的内部逻辑，并能动手搭建出一个“小型知识图谱问答系统”。  
我将按照教学结构分为讲解原理 → 给出图解式处理流程 → 提供完整可运行的实战案例。

* * *

## 5. Graph RAG 工作原理与应用实战

### a. Graph RAG 的工作原理

GraphRAG（Graph-based Retrieval-Augmented Generation）是一种基于**知识图谱结构化语义检索**的增强型RAG。  
相比传统RAG仅基于“文本相似度”，GraphRAG能基于**实体关系和语义网络**进行推理式检索。

* * *

#### i. 查询处理（Query Processing）

当用户输入问题时，系统会先进行语义分析和实体识别。

> 例如问题：“小鹏汽车与宁德时代的合作领域有哪些？”  
> 系统识别出两个实体：

* 实体A：小鹏汽车（公司）

* 实体B：宁德时代（公司）  
    关键词：合作、领域

系统随后将问题转化为可在图数据库中执行的查询（如Cypher语句）。

**示例：**

```python
MATCH (a:Company {name:"小鹏汽车"})-[:合作]->(b:Company {name:"宁德时代"})
RETURN b.合作领域
```

这一步相当于把自然语言问题转化为“结构化问题”。

* * *

#### ii. 图遍历（Graph Traversal）

系统通过遍历图谱结构，找到与查询实体相关的节点与关系。  
例如：

```
小鹏汽车 —合作→ 宁德时代 —供应→ 电池
```

遍历的目标是找到：

* 直接关系（如合作、投资）

* 间接关系（如供应链、合资企业）

这种“图遍历”让模型能够做**多跳推理（multi-hop reasoning）**。

* * *

#### iii. 子图检索（Subgraph Retrieval）

根据遍历结果，系统会提取出一个与问题相关的**局部子图（subgraph）**。  
这个子图包含若干节点与边，是问题所需知识的语义范围。

**示意：**

```
节点数：20  
边数：35  
包含主题：合作项目、电池研发、产业链
```

**代码示例：**

```python
query = """
MATCH p=(a:Company {name:'小鹏汽车'})-[r:合作|供应*1..2]-(b)
RETURN p LIMIT 10
"""
results = graph.run(query).data()
```

* * *

#### iv. 信息整合（Information Aggregation）

系统将子图中的文本信息（如项目描述、合同摘要、新闻报道）提取出来，并整合为一个“检索上下文”。  
这一步相当于把“结构化图谱结果”转为“文本上下文”，供LLM阅读。

**示例：**

```python
context = """
小鹏汽车与宁德时代自2021年起合作电池供应，
双方共同研发新一代高效磷酸铁锂电池，
合作内容包括技术共享与专利授权。
"""
```

* * *

#### v. 响应生成（Answer Generation）

最后，大语言模型（LLM）基于整合后的上下文生成答案。  
此时Prompt通常包括：

```
你是一名产业分析助手。
根据以下图谱检索内容，回答问题：
{context}
问题：{question}
请用事实和逻辑推理给出结论。
```

**输出示例：**

```
小鹏汽车与宁德时代主要在电池研发和供应领域展开合作，
包括磷酸铁锂技术共研与能量密度提升项目。
```

* * *

### b. Graph RAG 处理流程

下面是 GraphRAG 的标准处理流程图（逻辑讲解版）：

```
① 用户问题输入  
    ↓
② 语义理解与实体识别  
    ↓
③ 图数据库查询（Cypher / SPARQL）  
    ↓
④ 图遍历与子图抽取  
    ↓
⑤ 信息整合（将图中节点描述合并为上下文）  
    ↓
⑥ LLM生成答案（带推理）
```

每一步都可以替换为不同技术组件：

| 阶段   | 技术工具                       | 说明         |
| ---- | -------------------------- | ---------- |
| 实体识别 | spaCy / LLaMA / HanLP      | 提取公司、人名、事件 |
| 图谱存储 | Neo4j / ArangoDB / RDF     | 保存节点与关系    |
| 检索语句 | Cypher / SPARQL            | 执行多跳查询     |
| 文本聚合 | LangChain DocumentCombiner | 整理子图说明     |
| 答案生成 | GPT / DeepSeek / Qwen2     | 生成推理式回答    |

* * *

## 6. 实战：基于 GraphRAG 构建一个可进行知识推理和问答的 RAG 系统

下面我们通过一个可运行的简化案例，构建一个**具备推理能力的 GraphRAG 系统**。

* * *

### Step 1：准备数据

我们构建一个简单的产业知识库，包含企业、产品和合作关系。

```python
data = [
    ("小鹏汽车", "合作", "宁德时代"),
    ("宁德时代", "供应", "电池"),
    ("小鹏汽车", "生产", "G9车型"),
    ("G9车型", "使用", "宁德时代电池")
]
```

* * *

### Step 2：创建图数据库（Neo4j 示例）

```python
from py2neo import Graph, Node, Relationship

graph = Graph("bolt://localhost:7687", auth=("neo4j", "password"))

for h, r, t in data:
    head = Node("Entity", name=h)
    tail = Node("Entity", name=t)
    rel = Relationship(head, r, tail)
    graph.merge(head, "Entity", "name")
    graph.merge(tail, "Entity", "name")
    graph.create(rel)
```

执行后，Neo4j 控制台即可查看可视化关系网络。

* * *

### Step 3：执行子图检索

```python
query = """
MATCH p=(a:Entity {name:'小鹏汽车'})-[r*1..2]-(b)
RETURN p LIMIT 5
"""
results = graph.run(query).data()
```

此时系统获取与“小鹏汽车”相关的所有两跳以内关系。

* * *

### Step 4：整合检索信息

```python
context = """
小鹏汽车与宁德时代合作生产电动车，
使用宁德时代提供的动力电池。
G9车型采用磷酸铁锂电池技术。
"""
question = "小鹏汽车与宁德时代的合作内容是什么？"
```

* * *

### Step 5：调用LLM生成答案

```python
from openai import OpenAI
client = OpenAI()

prompt = f"""
根据以下事实，回答问题：
{context}
问题：{question}
请用简洁、准确的语言说明。
"""

response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role":"user","content":prompt}]
)
print(response.choices[0].message.content)
```

👉 输出结果：

```
小鹏汽车与宁德时代在电动车电池研发与供应方面展开合作，
包括电池技术联合开发和动力电池供应。
```

* * *

### Step 6：加入知识推理功能（多跳问答）

GraphRAG 的优势之一是支持“间接关系推理”：

> 问题：“G9 车型使用的电池来自哪家公司？”  
> 系统通过路径：

```
G9 → 使用 → 宁德时代电池 → 供应商 → 宁德时代
```

自动推理出答案。

**示例查询：**

```python
query = """
MATCH p=(a:Entity {name:'G9车型'})-[*1..3]-(b:Entity)
WHERE b.name CONTAINS '公司'
RETURN p
"""
```

系统会生成一个解释性答案，例如：

```
G9 车型使用的电池由宁德时代供应。
```

* * *

### ✅ 实战总结

| 模块   | 功能           | 示例工具                   |
| ---- | ------------ | ---------------------- |
| 知识建模 | 定义节点与关系      | Neo4j / ArangoDB       |
| 实体抽取 | 自动识别人名、机构、事件 | spaCy / HanLP / GPT    |
| 图谱查询 | 多跳逻辑检索       | Cypher / SPARQL        |
| 信息融合 | 整合子图说明       | LangChain 文本合成器        |
| 答案生成 | 基于图谱上下文生成    | GPT / DeepSeek / Qwen2 |
| 应用场景 | 知识问答、推理、关系发现 | 企业知识中台、科研助手            |



## 1. 基于 API 开发 AI 大模型应用存在的问题

直接通过 OpenAI、阿里通义、智谱 GLM 等 API 开发虽然方便，但在实际工程落地中会遇到一系列限制。

* * *

### a. API 开发大模型应用的困境

#### （1）上下文长度受限

API 传入的上下文（context window）有限，比如：

* GPT-4-Turbo：128K tokens

* Qwen2：64K tokens

* DeepSeek-V2：32K tokens

在需要调用多个文档、长会话、多轮推理时，会造成：

* 信息被截断；

* 模型“遗忘”上文；

* 响应不完整。

#### （2）无法记忆与状态管理

API 调用是无状态的（stateless），模型不会自动记住用户的历史对话，需要开发者手动维护 `chat_history`。

#### （3）无法灵活控制流程

大模型 API = “输入 Prompt → 输出答案”。  
而企业级系统往往需要：

* 检索 → 过滤 → 重排序 → 多轮生成；

* 条件判断、异常处理、函数调用；

* 多模态处理（文本、图像、结构化数据）。

这些都超出了单次 API 的能力。

#### （4）成本与效率问题

* API 每次调用都重新计算 embedding、生成结果；

* 缺乏缓存与复用；

* 并发控制难度高，尤其在多用户环境下。

#### （5）缺乏可扩展架构

API 调用无法轻松整合：

* 向量数据库；

* 知识库检索；

* 工具调用（Tool Use）；

* Agent 智能体逻辑。

这就是为什么我们需要专门的“开发框架”。

* * *

### b. LangChain 是什么？它能做什么？

LangChain 是当前最流行的大模型应用开发框架之一。  
核心定位是：**“让语言模型成为可编程的组件”**。

#### 功能核心：

| 模块              | 功能            | 示例                     |
| --------------- | ------------- | ---------------------- |
| LLMs            | 接入各种大模型       | OpenAI, Qwen, DeepSeek |
| Prompts         | 模板化提示词        | 支持变量与多层嵌套              |
| Chains          | 组合调用逻辑        | “检索 → 总结 → 回答”         |
| Agents          | 具备思考与调用工具的智能体 | 自动规划检索路径               |
| Memory          | 对话记忆          | 保存上下文历史                |
| Tools & Plugins | 扩展能力          | 搜索、数据库、代码执行            |

#### 举例说明：

```python
from langchain.llms import OpenAI
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate

prompt = PromptTemplate(
    template="请用一句话解释{concept}。",
    input_variables=["concept"]
)

chain = LLMChain(llm=OpenAI(), prompt=prompt)
print(chain.run("LangChain"))
```

输出：

```
LangChain 是一个帮助你构建大模型应用的框架。
```

* * *

### c. 大语言模型开发框架的价值

| 问题        | 框架带来的解决方案                |
| --------- | ------------------------ |
| 上下文短、信息丢失 | Memory 机制与RAG增强          |
| API流程单一   | Chains与Graph控制多阶段逻辑      |
| 缺乏知识库     | 集成向量数据库（如FAISS、Pinecone） |
| 缺乏扩展性     | 插件化、模块化架构（LLM+Tool）      |
| 版本难维护     | Prompt模板化与可视化调试          |

**通俗理解：**  
LangChain 不是取代 API，而是帮你从“单次问答”进化到“多步骤智能系统”。

* * *

## 2. 常见的 AI 大模型应用开发框架

目前主流框架可以分为三类：

| 类型    | 代表框架       | 核心特征           |
| ----- | ---------- | -------------- |
| 通用框架  | LangChain  | 模块最全，生态最大      |
| 数据索引型 | LlamaIndex | 强调知识检索与文档索引    |
| 流程控制型 | LangGraph  | 强调有状态、可视化、复杂逻辑 |

* * *

### a. LangChain

LangChain 提供最完整的组件生态，用于快速搭建：

* RAG系统

* 智能客服

* Agent系统

* 知识库问答平台

它支持各种“积木式”组合：

> Prompt → Retrieval → Rerank → Generation → Memory

**生态整合：**

* 向量库：FAISS / Weaviate / Milvus

* 工具插件：Google Search、SQL、Python REPL

* 模型兼容：OpenAI / Anthropic / 通义千问 / DeepSeek

* * *

### b. LlamaIndex

原名 **GPT Index**，专注于“文档检索与索引”。  
它擅长处理大规模知识库，并可与 LangChain 配合使用。

#### 典型用途：

* 构建 RAG 知识库；

* 支持分层索引（Tree Index、List Index、Keyword Table Index）；

* 支持增量更新与多源文档。

**示例：**

```python
from llama_index import VectorStoreIndex, SimpleDirectoryReader

docs = SimpleDirectoryReader("data/").load_data()
index = VectorStoreIndex.from_documents(docs)
query_engine = index.as_query_engine()
print(query_engine.query("介绍一下公司战略"))
```

* * *

### c. LangGraph

LangGraph 是 LangChain 的“可视化与流程控制增强版”。  
它使用“有向图（DAG）”结构组织复杂推理与状态机流程。

#### 关键特性：

* 支持条件分支与循环；

* 支持并发任务与异步节点；

* 可构建“动态检索—生成”链路（如 Agentic RAG）。

**示例（流程可视化）：**

```
[用户输入] → [检索模块] → [摘要模块] → [LLM生成模块]
```

LangGraph 更适合企业项目中：

* 任务复杂（多Agent协作）；

* 需要状态管理与可视化监控。

* * *

### d. LangChain 与生态工具的关系

LangChain 并不是孤立存在的，它常与其他框架协作，构成完整生态闭环。

* * *

#### i. LangChain + LlamaIndex = 最强的 RAG 能力

* LlamaIndex 负责文档加载与索引；

* LangChain 负责检索、生成、Rerank、Prompt控制。

**架构示意：**

```
文档 → LlamaIndex 构建索引 → LangChain 检索增强 → 大模型生成答案
```

**适用场景：**  
企业知识库问答、法规检索系统、内部文档助手。

* * *

#### ii. LangChain + LangGraph = 更复杂的流程控制

LangGraph 相当于 LangChain 的“流程引擎扩展”：  
能让开发者显式定义逻辑节点（如“条件判断”“多Agent协作”）。

**应用案例：**

* 智能助理执行多任务；

* 动态RAG（不同问题调用不同知识库）；

* 企业内部自动报告系统。

* * *

#### iii. LangChain + Weaviate / Pinecone = 完整的知识检索方案

* **LangChain**：负责检索逻辑与Prompt生成；

* **Weaviate / Pinecone**：负责高性能向量存储与相似度搜索。

**示意：**

```
[文档] → embedding 向量化 → Pinecone存储
用户查询 → LangChain检索 → Pinecone召回 → LLM生成答案
```

**Pinecone 优势：**

* 支持上亿级向量数据；

* 实时插入与删除；

* 可按命名空间划分知识库。

* * *

### ✅ 小结

| 框架                    | 核心功能       | 特点        | 推荐场景         |
| --------------------- | ---------- | --------- | ------------ |
| **LangChain**         | 流程编排与工具集成  | 模块丰富、生态最大 | 综合类RAG、Agent |
| **LlamaIndex**        | 文档索引与知识库构建 | 检索能力强     | RAG底层索引      |
| **LangGraph**         | 状态机与流程可视化  | 逻辑清晰、可并发  | 多Agent系统     |
| **Weaviate/Pinecone** | 向量数据库      | 高性能、支持过滤  | 大规模知识检索      |

一个**LangChain + LangGraph** 的“流程可控的 Agentic-RAG”最小可跑示例（含**查询改写 → 检索 → 简单重排 → 压缩 → 生成 → 自评回跳**的闭环）。  

```python
# app.py
# pip install -U langchain langchain-openai langchain-community langgraph faiss-cpu
# export OPENAI_API_KEY=sk-xxx

from __future__ import annotations
from typing import List, TypedDict, Literal
from dataclasses import asdict

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

from langgraph.graph import StateGraph, START, END


# -----------------------------
# 0) 数据与向量库（可换 Pinecone/Weaviate）
# -----------------------------
raw_docs = [
    Document(page_content="RAG 是检索增强生成。基础流程：检索->拼接上下文->大模型回答。"),
    Document(page_content="Advanced RAG 常加入查询改写、reranker、上下文压缩，多跳检索更强。"),
    Document(page_content="GraphRAG 通过知识图谱做多跳推理，适合关系问答。"),
    Document(page_content="为了提高检索命中率，可以用滑动窗口分块，chunk_size=400, overlap=100。"),
    Document(page_content="企业实战里常用 LangChain + LangGraph 做流程编排与状态控制。"),
]

splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=100)
docs = splitter.split_documents(raw_docs)

emb = OpenAIEmbeddings()
vectordb = FAISS.from_documents(docs, emb)
retriever = vectordb.as_retriever(search_kwargs={"k": 6})

# -----------------------------
# 1) LangGraph 的全局“状态”
# -----------------------------
class RAGState(TypedDict, total=False):
    question: str
    rewritten: str
    docs: List[Document]
    context: str
    answer: str
    need_more: bool
    iterations: int

# -----------------------------
# 2) LLM
# -----------------------------
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# -----------------------------
# 3) 各节点实现
# -----------------------------
def rewrite_node(state: RAGState) -> RAGState:
    """查询改写（让检索更准）"""
    tpl = ChatPromptTemplate.from_messages([
        ("system", "你是检索查询改写器。请把用户问题改写成适合文档检索的短查询，不要编造信息。"),
        ("user", "问题：{q}\n请输出：改写后的检索式（尽量包含年份/关键实体/指标名称）。")
    ])
    msg = tpl.format_messages(q=state["question"])
    rewritten = llm.invoke(msg).content.strip()
    return {"rewritten": rewritten}

def retrieve_node(state: RAGState) -> RAGState:
    """检索（基于改写后的查询；若无则用原问）"""
    q = state.get("rewritten") or state["question"]
    docs = retriever.get_relevant_documents(q)
    return {"docs": docs}

def simple_rerank_node(state: RAGState) -> RAGState:
    """非常简化的 Rerank（用 Embedding 对每段再打分排序）"""
    q = state.get("rewritten") or state["question"]
    q_vec = emb.embed_query(q)

    def score(d: Document):
        return sum(a*b for a, b in zip(q_vec, emb.embed_query(d.page_content)))

    ranked = sorted(state["docs"], key=score, reverse=True)
    # 取前3段，避免上下文过长
    return {"docs": ranked[:3]}

def compress_node(state: RAGState) -> RAGState:
    """上下文压缩成“事实要点清单”，降低噪声"""
    tpl = ChatPromptTemplate.from_messages([
        ("system", "你是信息压缩器。请从下面文档片段中抽取与用户问题直接相关的**事实要点**，用项目符号列出，保留原术语，不要发挥。"),
        ("user", "问题：{q}\n文档：\n{ctx}")
    ])
    ctx = "\n\n---\n".join(d.page_content for d in state["docs"])
    msg = tpl.format_messages(q=state["question"], ctx=ctx)
    context = llm.invoke(msg).content.strip()
    return {"context": context}

def generate_node(state: RAGState) -> RAGState:
    """基于压缩上下文生成最终答案"""
    tpl = ChatPromptTemplate.from_messages([
        ("system", "你是资深RAG讲师。仅基于给定上下文回答，分点陈述，若无依据要明确说明。"),
        ("user", "问题：{q}\n上下文：\n{ctx}")
    ])
    msg = tpl.format_messages(q=state["question"], ctx=state["context"])
    ans = llm.invoke(msg).content.strip()
    return {"answer": ans}

def self_eval_node(state: RAGState) -> RAGState:
    """自评：若信心不足，则回跳继续检索一轮（最多2轮）"""
    tpl = ChatPromptTemplate.from_messages([
        ("system", "你是答案评估器。评分标准：是否基于上下文、是否覆盖关键点、是否有明确结论。0-100分。仅输出一个数字。"),
        ("user", "问题：{q}\n上下文：{ctx}\n答案：{a}")
    ])
    msg = tpl.format_messages(q=state["question"], ctx=state["context"], a=state["answer"])
    score_text = llm.invoke(msg).content.strip()
    try:
        score = int("".join(ch for ch in score_text if ch.isdigit()))
    except:
        score = 50
    iters = state.get("iterations", 0) + 1
    need_more = (score < 75) and (iters < 2)
    return {"need_more": need_more, "iterations": iters}

def decide_next(state: RAGState) -> Literal["loop", "__end__"]:
    return "loop" if state.get("need_more") else "__end__"

# -----------------------------
# 4) 装配 LangGraph
# -----------------------------
graph = StateGraph(RAGState)
graph.add_node("rewrite", rewrite_node)
graph.add_node("retrieve", retrieve_node)
graph.add_node("rerank", simple_rerank_node)
graph.add_node("compress", compress_node)
graph.add_node("generate", generate_node)
graph.add_node("self_eval", self_eval_node)

# 主干：改写 → 检索 → rerank → 压缩 → 生成 → 自评
graph.add_edge(START, "rewrite")
graph.add_edge("rewrite", "retrieve")
graph.add_edge("retrieve", "rerank")
graph.add_edge("rerank", "compress")
graph.add_edge("compress", "generate")
graph.add_edge("generate", "self_eval")

# 条件回跳：自评不达标 → 回到 retrieve；否则结束
graph.add_conditional_edges("self_eval", decide_next, {
    "loop": "retrieve",
    "__end__": END
})

app = graph.compile()

# -----------------------------
# 5) 试跑
# -----------------------------
if __name__ == "__main__":
    question = "什么是 Advanced RAG？它与基础 RAG 的关键区别有哪些？"
    state: RAGState = {"question": question, "iterations": 0}
    final = app.invoke(state)
    print("\n=== 改写后的检索式 ===")
    print(final.get("rewritten", ""))
    print("\n=== 压缩上下文 ===")
    print(final.get("context", ""))
    print("\n=== 最终答案 ===")
    print(final.get("answer", ""))
    print("\n=== 迭代轮次 ===", final.get("iterations", 0))
```

### 这个示例体现了什么？

* **LangChain 负责能力积木**：retriever、prompt、LLM 调用、text splitter 等。

* **LangGraph 负责流程编排**：把各步骤变成节点，支持**条件分支**与**回跳**（`add_conditional_edges`），实现一个小型 **Agentic-RAG**。

* **可替换点**
  
  * 向量库：把 FAISS 换成 Pinecone/Weaviate（`vectordb = Pinecone(...)`）。
  
  * Rerank：替换为 `BAAI/bge-reranker-large` 等 Cross-Encoder。
  
  * LLM：可切换到 Qwen/DeepSeek 或本地 Ollama。



# 一、为什么要把它们组合起来？

* **LlamaIndex（LI）**：偏“**知识侧**”。擅长做**文档加载、结构化解析、索引构建与维护**（多源、多格式、分层索引、增量更新）。它把“原始资料 → 可检索索引/QueryEngine”这件事做到极致。

* **LangChain（LC）**：偏“**编排侧**”。擅长**流程控制、Agent/工具调用、对话记忆、评测、观测**，能把“检索→重排→压缩→生成→自评回跳”等复杂链路编排出来。

**组合收益**

1. LI 把知识库做“干净、可控、可更新”；

2. LC 把“怎么问、怎么用、怎么管控”做成流程，能接入 Rerank、Self-RAG、函数/数据库等；

3. 工程上**解耦**：知识变化只重建索引，流程变化只改链路。

* * *

# 二、典型架构与适配关系

```
数据接入  →  LlamaIndex Loader/Parser
清洗分块  →  LlamaIndex Node / Metadata（表/图/多模态）
索引构建  →  VectorIndex / TreeIndex / KeywordTableIndex（LI）
检索接口  →  LI QueryEngine / Retriever（导出为 LC Retriever）
流程编排  →  LangChain（Rewrite → Retrieve → Rerank → Compress → Generate → Self-Eval）
评估监控  →  RAGAS / TruLens / Phoenix（LC 侧集成）
部署加速  →  向量库（Pinecone/Weaviate/Milvus）+ 缓存 + 并发/限流
```

**三种常见接法**

1. **LI 负责索引 & 检索，LC 负责编排**（最常见）
   
   * `index.as_retriever()` 直接塞给 LC 的 RetrievalQA/Agent。

2. **LI 只做索引，检索在 LC 侧做混合检索**（语义 + BM25 + Rerank）。

3. **双通道**：LI 出结构化答案（表格/节点），LC 负责汇总与生成（多知识源融合）。

* * *

# 三、业务场景与应用案例

## 1）金融：年报/研报问答 + 合规核查（强结构化）

* **痛点**：年报长、指标口径多版本；问一句“2023 研发费用率？”需要跨多文档校对。

* **方案**：
  
  * LI：PDF → 表/文本混合解析，给 Node 加上 `year, item, company` 元数据；`VectorIndex + KeywordTableIndex` 组合。
  
  * LC：
    
    * Query Rewrite（补全“公司/年份/口径”）；
    
    * Hybrid 检索（向量 + BM25）→ Rerank（bge-reranker）；
    
    * Context Compression → 生成；
    
    * **Self-RAG** 检测指标口径矛盾，必要时二次检索。

* **产出**：问“2023 营收同比？”，返回“同比 + 引用页码/表名”，并提示“21Q4 调整口径差异”。

* **KPI**：Context-Recall ≥ 0.85，Faithfulness ≥ 0.9；一问平均 token 成本下降 30%。

## 2）制造：设备运维知识助手（多源与增量更新）

* **痛点**：手册、维修记录、报警日志、BOM 表格混在一起，版本频繁更新。

* **方案**：
  
  * LI：目录监听/增量构建；将**手册PDF**、**CMMS 工单**、**报警CSV**一并入索引；为每段绑定`device_id/part_no/severity`。
  
  * LC：根据问题自动选库（报警→日志索引；更换步骤→手册索引），并能调用**SQL/REST 工具**查询最新备件库存。

* **产出**：生成“更换步骤 + 扭矩/警告 + 备件库存/工单链接”。

* **KPI**：一次解决率（FCR）↑、平均定位时间（MTTD）↓、平均修复时间（MTTR）↓。

## 3）法务：合同条款检索与差异审阅（精准定位）

* **痛点**：比对“本次协议 vs 历史母版/竞对合同”，定位差异条款与风险点。

* **方案**：
  
  * LI：段落级索引 + `clause_type, party, jurisdiction` 元数据；支持**KeywordTableIndex**定位条款。
  
  * LC：Rerank → 生成“差异清单/红线提醒/引用出处”；支持**一键出审阅摘要**。

* **KPI**：条款召回率、关键风险漏报率、律师审阅时间节约率。

## 4）医疗：临床路径/器械说明 + 图文联动（多模态 RAG）

* **痛点**：影像/器械图示 + 指南文本对齐，医生要看“证据 + 页码”。

* **方案**：
  
  * LI：图像经 CLIP/EVA-CLIP 提embedding，与指南文本共同入库；
  
  * LC：根据问题走**图像相似度**或**文本**通道，再融合生成带“图示定位”的回答。

* **KPI**：检索 Top-1 命中率、病例辅助决策时间、医生满意度。

## 5）客服/售前：复杂产品知识与对话（上下文记忆 + 工具调用）

* **痛点**：规格/SKU/版本繁多，售前咨询需要组合计算（价格、可选件、交期）。

* **方案**：
  
  * LI：SKU 规格表/FAQ/手册入库；
  
  * LC：对话记忆用户上下文；必要时调用**定价计算器/库存 API**，并做**Self-Eval** 保证报价基于事实。

* **KPI**：转化率、平均响应时延、信息准确率。

* * *

# 四、最小联动代码（LlamaIndex 索引 → LangChain 编排）

```python
# pip install llama-index-core llama-index-readers-file
# pip install langchain langchain-openai langchain-community faiss-cpu

import os
os.environ["OPENAI_API_KEY"] = "sk-xxx"

# 1) LlamaIndex：加载 & 构建索引
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader
from llama_index.core.node_parser import SimpleNodeParser
from llama_index.core import StorageContext

docs = SimpleDirectoryReader(input_dir="./kb").load_data()
parser = SimpleNodeParser.from_defaults(chunk_size=500, chunk_overlap=100)
nodes = parser.get_nodes_from_documents(docs)

index = VectorStoreIndex(nodes)                 # 也可接 Pinecone/Weaviate/Milvus
li_retriever = index.as_retriever(similarity_top_k=6)  # 导出检索器

# 2) LangChain：把 LI 的 retriever 接入 LC 的链
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains import RetrievalQA

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

prompt = ChatPromptTemplate.from_messages([
    ("system", "你是企业知识助手。仅基于提供的上下文回答，列出引用出处。"),
    ("user", "问题：{query}\n上下文：{context}")
])

# 关键：把 LlamaIndex retriever 适配为 LangChain retriever
class LIRetrieverAsLC:
    def __init__(self, li_retriever):
        self.li_retriever = li_retriever
    def get_relevant_documents(self, query):
        results = self.li_retriever.retrieve(query)
        # 适配为 LC 的 Document
        from langchain_core.documents import Document
        return [Document(page_content=r.get_text(), metadata=r.metadata) for r in results]

lc_retriever = LIRetrieverAsLC(li_retriever)

qa = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=lc_retriever,
    chain_type="stuff",  # 可插压缩/MapReduce
)

print(qa.run("解释一下Advanced RAG的关键组成，并给出处"))
```

> **升级点**
> 
> * 在 LC 侧串上 **Reranker（BAAI/bge-reranker）** 与 **ContextualCompression**；
> 
> * LI 侧改为 **TreeIndex + VectorIndex** 的**分层检索**；
> 
> * 引入 **Self-RAG** 节点：评分 < 阈值自动二次检索；
> 
> * 接 **Pinecone/Weaviate** 提升规模与过滤能力（按 `company/year/doctype`）。

* * *

# 五、落地指标（KPI）与评估闭环

* **检索类**：Context-Recall、Context-Precision、Top-k 命中率、平均检索时延。

* **生成类**：Faithfulness（忠实度）、Answer Relevance、可读性、事实错误率。

* **业务类**：FCR（一次解决率）、转化率、工单关闭时间、节约人力。

* **成本/性能**：Avg tokens/question、P95 延迟、GPU/CPU 利用率、索引重建时间。

> 用 **RAGAS/TruLens** 做离线评测；**Phoenix/自建Dashboard** 做在线监控；每次改索引/改流程，走一遍回归评估。

* * *

# 六、常见坑与规避

1. **只做语义检索** → 法规/指标类题漏召回：
   
   * **混合检索**（向量+BM25），并引入 Rerank。

2. **chunk 粒度不当**：
   
   * 规范/合同比较**小块+重叠**；年报类适中；日志类按事件切块。

3. **元数据缺失**：
   
   * 一定为每段加 `year/company/section/page/type`，用于过滤与溯源。

4. **增量更新缺位**：
   
   * 用 LI 的增量管线；按文档 ID/哈希比对差异。

5. **幻觉未管控**：
   
   * Prompt 明确“只基于上下文”，加 **Self-RAG** 与**引用标注**。

* * *

# 七、选型建议（什么时候特别适合 LC + LI？）

* **资料源复杂/更新频繁**（LI 强项：索引与增量）；

* **流程复杂/需工具调用/多回合决策**（LC 强项：编排与 Agent）；

* **强合规/强溯源**（LI 元数据 + LC 引用与审计）；

* **要做 A/B 实验与持续评估**（LC 生态里评测/监控组件丰富）。



# 0. 总览：为什么选这两种向量库？

* **Weaviate**：内置 **BM25** + 语义向量检索 + **Hybrid（BM25+向量）**，天然支持**结构化Schema**、**属性过滤**、**多租户/命名空间**、**向量器插件**；非常适合“文档检索 + 结构化字段过滤 + 关键词很重要”的企业检索。

* **Pinecone**：托管化/无运维，高并发、低延迟、超大规模；支持**Serverless**、**向量命名空间**，并可做**稀疏+稠密混合检索**（Hybrid，配合BM25/SPLADE稀疏向量）；非常适合海量数据与线上业务。

> **LangChain 的角色**：把“索引→检索→Rerank→压缩→生成→自评”的流程编排起来，并对两类向量库提供统一封装（`VectorStore`/`Retriever`/`Runnable`），方便你随时替换底座。

* * *

# 1. 目标架构（标准企业版 RAG）

```
[数据源]  PDF/Word/HTML/CSV/图片
   │
[清洗分块]  去噪/正则/语义分块/元数据  (LangChain/Unstructured)
   │
[嵌入]  text-embedding / bge-large / jina / e5
   │
[向量库]  Weaviate 或 Pinecone
   │           ├─ 属性过滤（company/year/type）
   │           ├─ Hybrid：BM25 + Vector（Weaviate内建 / Pinecone 稀疏稠密）
   │           └─ 命名空间/多租户
[检索编排] LangChain：Rewrite → Retrieve → (Hybrid) → Rerank → Compress
   │
[生成] LLM (Qwen/GPT/DeepSeek) + 引用出处 + Self-RAG 自检回跳
   │
[评估与运维] RAGAS/TruLens/Phoenix + 指标看板 + 版本A/B
```

* * *

# 2. 数据建模与分块（通用）

**元数据建议**（极其关键）  
`{"source": "xxx.pdf", "page": 12, "section": "财务摘要", "company": "XPENG", "year": 2024, "doctype": "annual_report", "lang":"zh"}`

**分块建议**

* 合同/规范：chunk_size=300~400，overlap=80~120

* 年报/报告：chunk_size=400~600，overlap=80

* 日志/FAQ：按条目/事件分块

* 图片/表格：文本化后单独 `type="table"|"figure"`

**示例（清洗+分块）**

```python
from langchain.text_splitter import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
def make_docs(text, meta):
    return [{"page_content": t, "metadata": meta} for t in splitter.split_text(text)]
```

* * *

# 3A. Weaviate 方案（内置 BM25 + Hybrid）

## 3A-1. 安装与初始化

```python
# pip install weaviate-client langchain langchain-openai
import weaviate, os
from langchain_openai import OpenAIEmbeddings

WEAVIATE_URL = "http://localhost:8080"   # or SaaS endpoint
client = weaviate.Client(WEAVIATE_URL)
emb = OpenAIEmbeddings()  # or BGE
```

## 3A-2. Schema（类）设计

```python
schema = {
  "classes": [{
    "class": "DocChunk",
    "vectorizer": "none",   # 我们用外部embedding
    "properties": [
      {"name":"text", "dataType":["text"]},
      {"name":"source","dataType":["text"]},
      {"name":"page","dataType":["number"]},
      {"name":"company","dataType":["text"]},
      {"name":"year","dataType":["int"]},
      {"name":"doctype","dataType":["text"]}
    ]
  }]
}
client.schema.delete_all()
client.schema.create(schema)
```

## 3A-3. 写入（分块→嵌入→批量导入）

```python
chunks = make_docs(long_text, {"source":"annual_2024.pdf","page":8,"company":"XPENG","year":2024,"doctype":"annual"})
with client.batch as batch:
    batch.batch_size = 128
    for c in chunks:
        vec = emb.embed_query(c["page_content"])
        client.batch.add_data_object(
            {"text": c["page_content"], **c["metadata"]},
            "DocChunk",
            vector=vec
        )
```

## 3A-4. 检索（语义 / BM25 / Hybrid）

```python
question = "2024年XPENG营收与增长率？"
qvec = emb.embed_query(question)

# 语义向量检索 + 过滤
near_vec = {"vector": qvec}
where = {"path":["company"], "operator":"Equal", "valueText":"XPENG"}
res_vec = client.query.get("DocChunk", ["text","source","page","year"]) \
    .with_near_vector(near_vec).with_where(where).with_limit(8).do()

# BM25关键字检索
res_bm25 = client.query.get("DocChunk", ["text","source","page"]) \
    .with_bm25(query=question).with_where(where).with_limit(8).do()

# Hybrid（Weaviate 自动融合BM25+向量）
res_hybrid = client.query.get("DocChunk", ["text","source","page","year"]) \
    .with_hybrid(query=question, alpha=0.5) \
    .with_where(where).with_limit(8).do()
```

> `alpha` 越靠近 1 越偏向向量，越靠近 0 越偏向BM25。  
> **强烈建议**：法规/指标/数字类问答使用 `hybrid`，能显著减少漏召回。

## 3A-5. 接入 LangChain（WeaviateVectorStore）

```python
from langchain_community.vectorstores import Weaviate
from langchain.chains import RetrievalQA
from langchain_openai import ChatOpenAI

store = Weaviate(client, index_name="DocChunk", text_key="text", embedding=emb)
retriever = store.as_retriever(search_type="similarity", search_kwargs={"k":6, "where_filter": where})

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
qa = RetrievalQA.from_chain_type(llm=llm, retriever=retriever, chain_type="stuff")
print(qa.run(question))
```

**Hybrid 在 LangChain**：目前常用做法是**调用 client 的 hybrid 查询拿到 id → 再回填到 LC 文档**（或写一个自定义 Retriever 调用 `with_hybrid`），即可把“BM25+向量”的结果输送给 LC 后续环节（Rerank/压缩/生成）。

* * *

# 3B. Pinecone 方案（大规模/Serverless/稀疏+稠密混合）

## 3B-1. 初始化与索引

```python
# pip install pinecone-client langchain langchain-openai
import os, pinecone
from langchain_openai import OpenAIEmbeddings

emb = OpenAIEmbeddings()  # 维度通常 1536/3072，按具体模型
pc = pinecone.Pinecone(api_key=os.environ["PINECONE_API_KEY"])

index_name = "kb-index"
if index_name not in [i.name for i in pc.list_indexes()]:
    pc.create_index(name=index_name, dimension=1536, metric="cosine")  # 维度按embedding模型
index = pc.Index(index_name)
```

## 3B-2. 写入

```python
from uuid import uuid4
docs = make_docs(long_text, {"source":"annual_2024.pdf","page":8,"company":"XPENG","year":2024})
vectors = []
for d in docs:
    vectors.append({
        "id": str(uuid4()),
        "values": emb.embed_query(d["page_content"]),
        "metadata": d["metadata"] | {"text": d["page_content"]}
    })
index.upsert(vectors=vectors)
```

## 3B-3. 语义检索 + 过滤

```python
query = "2024年XPENG营收与增长率？"
qv = emb.embed_query(query)
res = index.query(
    vector=qv, top_k=8, include_metadata=True, 
    filter={"company":{"$eq":"XPENG"}, "year":{"$eq":2024}}
)
for match in res["matches"]:
    print(match["score"], match["metadata"]["text"][:80])
```

## 3B-4. Hybrid（稀疏+稠密）

Pinecone 支持把**稀疏向量**（BM25/SPLADE）与**稠密向量**一起检索（同一次 `query` 传 `sparse_values` + `vector`），在不接 Elasticsearch 的情况下也能做 Hybrid。实现要点：

* 用 BM25/SPLADE 生成稀疏向量（`indices`+`values`）。

* upsert 与 query 时都可带 `sparse_values`。

> 这里给**概念代码**（真实稀疏向量需外部BM25/SPLADE库生成）：

```python
sparse = {"indices":[1, 42, 203], "values":[0.7, 0.4, 0.3]}  # 伪示例
res_hybrid = index.query(
    vector=qv,
    sparse_vector=sparse,
    top_k=8,
    include_metadata=True,
    filter={"company":{"$eq":"XPENG"}}
)
```

## 3B-5. 接入 LangChain（Pinecone VectorStore）

```python
from langchain_community.vectorstores import Pinecone as LCPinecone
from langchain.chains import RetrievalQA
from langchain_openai import ChatOpenAI

store = LCPinecone(index, emb, text_key="text", namespace="kb_v1")  # 可用命名空间分租户/版本
retriever = store.as_retriever(search_kwargs={"k":6, "filter":{"company":{"$eq":"XPENG"}}})
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
qa = RetrievalQA.from_chain_type(llm=llm, retriever=retriever, chain_type="stuff")
print(qa.run(query))
```

* * *

# 4. 检索后处理：Rerank + 压缩 + 引用

**Rerank（强烈推荐）**

```python
# pip install FlagEmbedding
from FlagEmbedding import FlagReranker
reranker = FlagReranker("BAAI/bge-reranker-large")

def rerank_docs(question, docs, topk=3):
    pairs = [(question, d.page_content) for d in docs]
    scores = reranker.compute_score(pairs)
    ranked = [d for _, d in sorted(zip(scores, docs), key=lambda x: -x[0])]
    return ranked[:topk]
```

**压缩（Contextual Compression）**

```python
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import LLMChainExtractor
from langchain_openai import ChatOpenAI
compressor = LLMChainExtractor.from_llm(ChatOpenAI(model="gpt-4o-mini", temperature=0))
compressed_retriever = ContextualCompressionRetriever(
    base_retriever=retriever, base_compressor=compressor
)
```

**引用（溯源）**  
把 `source/page/section` 带入生成模板，强制模型给出处：

```python
tmpl = """你是企业知识助手。仅基于上下文回答；每个要点后标注[来源: {source}, p.{page}]。
问题：{q}
上下文：
{ctx}
"""
```

* * *

# 5. 生成与自检（Self-RAG）

**生成**

```python
from langchain_core.prompts import ChatPromptTemplate
prompt = ChatPromptTemplate.from_messages([
  ("system","仅基于上下文回答，分点列出，并给出引用。若缺证据明确说明。"),
  ("user","问题：{q}\n上下文：\n{ctx}")
])
```

**自评回跳（不达标再检索）**

```python
def self_score(q, ctx, ans) -> int:
    judge = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    msg = f"请对答案是否基于上下文、是否覆盖关键点打0-100分：\n问题:{q}\n上下文:{ctx}\n答案:{ans}\n只输出数字"
    return int(''.join(ch for ch in judge.invoke(msg).content if ch.isdigit()) or 0)

score = self_score(q, ctx, ans)
if score < 75:
    # 二次：改写查询/放宽过滤/增大k → 再Rerank → 再生成
    ...
```

* * *

# 6. 典型业务落地与配置建议

| 业务           | 数据特征       | 推荐底座         | 关键配置                                                                    |
| ------------ | ---------- | ------------ | ----------------------------------------------------------------------- |
| **法规/合同**    | 强关键词、结构化条款 | **Weaviate** | `with_hybrid(alpha≈0.3~0.5)` + `where_filter`；chunk小 + overlap大；强Rerank |
| **年报/研报**    | 长文、多维过滤    | 两者皆可         | 元数据(公司/年份/节)，按年份降权旧文；Hybrid（Weaviate）或 Pinecone 稀疏稠密                    |
| **海量FAQ/客服** | 高并发、海量     | **Pinecone** | 命名空间分租户；Serverless/低延迟；混合检索（若可用稀疏）                                      |
| **运维知识/日志**  | 增量频繁、属性过滤  | 两者皆可         | 文档监听增量、过滤（device_id/severity），Rerank + 压缩                               |

**KPI**

* 检索：Recall、Precision、Top-k 命中率、P95延迟

* 生成：Faithfulness、Answer Relevance、引用覆盖率

* 业务：FCR/转化率/MTTR/工单关闭时长

* 成本：平均tokens/问、索引大小、写入/重建时长

* * *

# 7. 常见坑位与规避

1. **只用纯向量**导致数字/术语漏召回 → 用 **Hybrid**（Weaviate 内建；Pinecone 用稀疏+稠密/或接 ES BM25）。

2. **分块不当** → 合同/规范用小块+重叠，报告中等块；保持语义完整。

3. **元数据缺失** → 最少包含 `source/page/section/company/year/type`，否则无法过滤/溯源。

4. **无 Rerank** → 直接把 k=10 送 LLM 噪声大、成本高；加 **bge-reranker** 效果显著。

5. **更新机制缺位** → 做增量（文档哈希比对）；旧文降权或过滤。

6. **无评估闭环** → RAGAS/TruLens 固化离线集；上生产后接 Phoenix/自建看板。



# 3. 了解 LangChain 框架的整体架构与核心组件

> 一句话：LangChain = 把“大模型 + 数据 + 工具 + 流程”模块化，帮助你**可编排、可观测、可扩展**地搭建 RAG/Agent 等应用。

## a. 模型 I/O 封装（LLM/Chat/Embeddings/OutputParser）

* **输入**：Prompt 模板（变量化）、消息（system/user/assistant）

* **输出**：原文字符串、结构化对象（用 Pydantic/JSONSchema）

* **常见类**：`ChatOpenAI`、`PromptTemplate`、`ChatPromptTemplate`、`StrOutputParser`、`JsonOutputParser`

**示例：模板 + 结构化输出**

```python
# pip install -U langchain langchain-openai pydantic
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field

class Summary(BaseModel):
    bullets: list[str] = Field(..., description="3-5个要点")

parser = PydanticOutputParser(pydantic_object=Summary)
format_instructions = parser.get_format_instructions()

prompt = ChatPromptTemplate.from_messages([
    ("system", "你是专业总结助手，输出符合JSON格式。"),
    ("user", "请从下面文本提炼要点：{text}\n{format_instructions}")
])

chain = prompt | ChatOpenAI(model="gpt-4o-mini", temperature=0) | parser
res = chain.invoke({"text": "Advanced RAG 包含 Query Rewrite、Rerank、压缩等。", 
                    "format_instructions": format_instructions})
print(res)  # Summary(bullets=[...])
```

## b. 数据连接（Loaders / Document / TextSplitter / VectorStore / Retriever）

* **加载**：`DocumentLoader`（本地/云端），得到 `Document(page_content, metadata)`

* **切分**：`TextSplitter`（递归/句子/Markdown/代码）

* **向量库**：`FAISS / Weaviate / Pinecone / Milvus`

* **检索器**：`vectorstore.as_retriever(k=…)`；混合检索可自定义 Retriever

## c. 对话历史管理（Memory）

* **短期记忆**：把最近几轮对话拼接进 Prompt

* **长期记忆**：持久化到 DB（Redis/PG/向量库），需要时检索回放

* **常见**：`ConversationBufferMemory`、`ConversationSummaryMemory`、`ConversationBufferWindowMemory`

**示例：窗口记忆**

```python
from langchain.memory import ConversationBufferWindowMemory
from langchain_openai import ChatOpenAI
from langchain.chains import ConversationChain

memory = ConversationBufferWindowMemory(k=3, return_messages=True)
chat = ConversationChain(llm=ChatOpenAI(), memory=memory, verbose=False)

print(chat.run("我叫小李。"))
print(chat.run("记住我最关心RAG。"))
print(chat.run("我刚才说我关心什么？"))  # 会从Memory取回“RAG”
```

## d. 架构封装（Chain / Agent）

* **Chain**：按固定流程把多个步骤串起来（如：Rewrite→Retrieve→Rerank→Generate）

* **Agent**：让模型能“思考-选择工具-执行-反思”，适合不确定流程与多数据源

**最小 Chain（RAG）**

```python
from langchain.chains import RetrievalQA
qa = RetrievalQA.from_chain_type(llm=ChatOpenAI(), retriever=my_retriever, chain_type="stuff")
qa.run("什么是Advanced RAG？")
```

**最小 Agent（工具调用）**

```python
from langchain.agents import initialize_agent, Tool

def calc(query: str) -> str:
    return str(eval(query))  # 演示，生产不要直接eval

tools = [Tool(name="Calculator", func=calc, description="算术表达式")]
agent = initialize_agent(tools, ChatOpenAI(temperature=0), agent_type="zero-shot-react-description")
print(agent.run("(2+3)*4 等于多少？"))
```

## e. Callbacks（可观测、日志与链路追踪）

* 作用：标准化地**记录每个节点的输入/输出/耗时/错误**，接第三方监控（如 LangSmith、TruLens）

* 接口：实现 `BaseCallbackHandler`，在 `on_llm_start/ on_llm_end/ on_chain_end…` 里打点

**示例：自定义回调**

```python
from langchain.callbacks.base import BaseCallbackHandler

class PrintCallback(BaseCallbackHandler):
    def on_llm_end(self, response, **kwargs):
        print("LLM tokens:", response.llm_output.get("token_usage", {}))

llm = ChatOpenAI(callbacks=[PrintCallback()], temperature=0)
print(llm.invoke("用一句话解释RAG"))
```

* * *

# 4. LangChain 各个功能组件的使用

## a. 模型 / I.O 封装功能演示

### i. 多轮对话 Session 封装

* **需求**：为每个用户维护独立会话（含历史与会话ID）

* **做法**：在外层用 `session_id` 作为 key，把 `Memory` 存到缓存/DB

```python
from collections import defaultdict
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationChain

sessions = defaultdict(lambda: ConversationChain(
    llm=ChatOpenAI(), memory=ConversationBufferMemory(return_messages=True)
))

def chat(session_id, text):
    return sessions[session_id].run(text)

print(chat("u1", "你好，我是张三"))
print(chat("u1", "我最关心RAG优化"))
print(chat("u2", "你好"))  # 新会话
```

### ii. Prompt 提示词模板

* **变量化**、**可复用**、**可A/B测试**

```python
from langchain_core.prompts import ChatPromptTemplate
prompt = ChatPromptTemplate.from_messages([
    ("system","你是资深RAG讲师，清晰、简洁、引用事实。"),
    ("user","请解释：{topic}，并举2个工程化做法")
])
chain = prompt | ChatOpenAI(temperature=0)
print(chain.invoke({"topic": "Reranker 的作用"}).content)
```

### iii. 结构化输出

见 3a 的 Pydantic 示例；也可用 `JsonOutputParser` 强制 JSON。

* * *

## b. Function Calling 功能演示（工具型函数的可控调用）

* 让 LLM 决定是否、何时以及用什么参数调用你的函数（如计算器、DB查询、HTTP接口）

```python
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain.agents import AgentExecutor, create_openai_functions_agent
from langchain_core.prompts import ChatPromptTemplate

@tool
def stock_price(symbol: str) -> str:
    "返回股票当前价格（示例固定值）"
    prices = {"AAPL": 182.3, "TSLA": 250.1}
    return str(prices.get(symbol.upper(), "未知"))

tools = [stock_price]
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
prompt = ChatPromptTemplate.from_messages([
    ("system","你是金融助手，遇到询价时请调用工具。"),
    ("user","TSLA 当前价格？")
])

agent = create_openai_functions_agent(llm, tools, prompt)
executor = AgentExecutor(agent=agent, tools=tools, verbose=True)
print(executor.invoke({"input": "TSLA 当前价格？"})["output"])
```

> 生产中把工具实现替换为真实行情/数据库查询即可。

* * *

## c. 数据连接功能演示

### i. 文档加载器（Loaders）

```python
# pip install unstructured[all] pdfminer.six
from langchain_community.document_loaders import UnstructuredFileLoader
loader = UnstructuredFileLoader("docs/annual_report.pdf")
docs = loader.load()  # -> [Document(page_content, metadata)]
```

### ii. 文档处理器（清洗/切分/正则）

```python
import re
from langchain.text_splitter import RecursiveCharacterTextSplitter

def clean_text(t: str) -> str:
    t = re.sub(r'[\x00-\x08\x0B-\x0C\x0E-\x1F]', '', t)
    t = re.sub(r'\s+', ' ', t)
    return t.strip()

raw = docs[0].page_content
docs[0].page_content = clean_text(raw)

splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
chunks = splitter.split_documents(docs)
```

### iii. 向量库与向量检索

```python
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

emb = OpenAIEmbeddings()
vs = FAISS.from_documents(chunks, emb)
retriever = vs.as_retriever(search_kwargs={"k": 6})
print([d.metadata for d in retriever.get_relevant_documents("2024年营收？")])
```

> 替换成 Weaviate/Pinecone 时，只需换 `VectorStore` 构造即可；混合检索参见你上一节的实现。

* * *

## d. 对话历史管理

### i. 历史记录载入（持久化）

把 Memory 存到 Redis / Postgres / 文件。示例：把最近 N 轮对话写入/读取本地 JSON。

```python
import json, os
from langchain.memory import ConversationBufferWindowMemory
mem = ConversationBufferWindowMemory(k=5, return_messages=True)

def save_mem(path="mem.json"):
    with open(path, "w", encoding="utf-8") as f:
        json.dump([m.content for m in mem.chat_memory.messages], f, ensure_ascii=False)

def load_mem(path="mem.json"):
    if os.path.exists(path):
        with open(path,"r",encoding="utf-8") as f:
            msgs = json.load(f)
        for i, txt in enumerate(msgs):
            role = "ai" if i%2 else "human"
            mem.chat_memory.add_message({"type": role, "data": {"content": txt}})
```

### ii. 过滤带标识的历史记录

场景：**切换用户/话题隔离**；或**过滤敏感历史**。

```python
def filter_history(messages, allow_tags={"public"}):
    return [m for m in messages if (m.additional_kwargs.get("tag") in allow_tags)]
```

### iii. Chain 链式调用（把历史 + 检索 + 生成串起来）

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough

prompt = ChatPromptTemplate.from_messages([
    ("system","你是企业知识助手，只基于检索上下文回答。"),
    ("human","{question}\n\n上下文：\n{context}")
])

def format_docs(docs):
    return "\n\n---\n".join([d.page_content for d in docs])

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | ChatOpenAI(temperature=0)
)

print(rag_chain.invoke("Advanced RAG 包含哪些关键环节？").content)
```

* * *

## 小结与落地建议

* **优先梳理数据到检索路径**：Loader→清洗→分块→Embedding→VectorStore→Retriever

* **严格加元数据**：`source/page/section/company/year/type`，方便过滤与溯源

* **必备后处理**：Rerank + 压缩（Contextual Compression）

* **稳定性**：结构化输出、Function Calling 控制外部工具、Self-RAG 自检回跳

* **可观测**：Callbacks + 外部评估（RAGAS/TruLens），配合日志与监控

# 一、LangServe 是什么？

LangServe 是 LangChain 官方的**服务化框架**，把任何 `Runnable`（Prompt→LLM、RAG 链、Agent、工具调用等）一键挂成 REST API/流式接口，内置：

* `POST /{route}/invoke`：单次调用

* `POST /{route}/stream`：Server-Sent Events 流式

* `POST /{route}/batch`：批量

* `GET /{route}/input_schema`、`/output_schema`：自动Schema

* * *

# 二、目录结构（建议）

```
rag-api/
├─ app.py                # LangServe 入口
├─ chain_rag.py          # 你的链/Agent（可拆分）
├─ data/                 # 文档或索引（可选）
├─ requirements.txt
├─ .env                  # OPENAI_API_KEY 等
└─ Dockerfile            # 生产部署（可选）
```

`requirements.txt`

```
langchain
langchain-openai
langserve[all]        # 包含 fastapi + sse-starlette + pydantic v2 适配
faiss-cpu             # 可选，做本地向量库
```

* * *

# 三、最小可跑版（Hello, LangServe）

`app.py`

```python
# uvicorn app:app --host 0.0.0.0 --port 8000 --reload
import os
from fastapi import FastAPI
from langserve import add_routes
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

os.environ.setdefault("OPENAI_API_KEY", "sk-...")  # 也可用 .env 管理

# 1) 定义一个最简单的链（Prompt → LLM）
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是简洁的中文助理，用3点回答。"),
    ("user", "请用要点解释：{topic}")
])
chain = prompt | ChatOpenAI(model="gpt-4o-mini", temperature=0)

# 2) 暴露为 REST
app = FastAPI(title="LangServe Demo")
add_routes(app, chain, path="/explain")   # /explain/invoke, /explain/stream, /explain/batch
```

**启动**

```bash
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

**调用示例**

```bash
# 单次
curl -X POST http://localhost:8000/explain/invoke \
  -H "Content-Type: application/json" \
  -d '{"input": {"topic": "Advanced RAG 的关键组件"}}'

# 流式（SSE）
curl -N -X POST http://localhost:8000/explain/stream \
  -H "Content-Type: application/json" \
  -d '{"input": {"topic": "GraphRAG 如何做多跳推理"}}'
```

* * *

# 四、RAG 实战版（带检索、可直接用）

`chain_rag.py`

```python
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.runnables import RunnablePassthrough

# ==== 准备知识库（内存示例；生产可换 Pinecone/Weaviate） ====
RAW = """
RAG（检索增强生成）基础流程：检索候选片段→拼接上下文→LLM回答。
Advanced RAG 增强：查询改写、Rerank、上下文压缩、多跳检索、自评回跳。
GraphRAG 利用知识图谱进行关系遍历与子图检索，擅长多跳推理与溯源。
"""
splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=80)
docs = splitter.create_documents([RAW], metadatas=[{"source":"course_note.md"}])

emb = OpenAIEmbeddings()
vs = FAISS.from_documents(docs, emb)
retriever = vs.as_retriever(search_kwargs={"k": 4})

# ==== 定义 Prompt ====
prompt = ChatPromptTemplate.from_messages([
    ("system",
     "你是RAG讲师。仅基于上下文回答，分点列出，并在每点末尾给出[来源: {source}]。若缺证据，要说“依据不足”。"),
    ("user", "问题：{question}\n\n上下文：\n{context}")
])

def format_docs(docs):
    lines = []
    for d in docs:
        src = d.metadata.get("source", "unknown")
        lines.append(f"{d.page_content}\n(来源: {src})")
    return "\n---\n".join(lines)

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# ==== LCEL：问题→检索→格式化→提示词→生成 ====
rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
)

# 对外导出：rag_chain 即可被 LangServe add_routes() 使用
RAG_CHAIN = rag_chain
```

`app.py`

```python
import os
from fastapi import FastAPI
from langserve import add_routes
from chain_rag import RAG_CHAIN

os.environ.setdefault("OPENAI_API_KEY", "sk-...")

app = FastAPI(title="RAG API with LangServe")
add_routes(app, RAG_CHAIN, path="/rag")
```

**测试**

```bash
# 单次
curl -X POST http://localhost:8000/rag/invoke \
  -H "Content-Type: application/json" \
  -d '{"input": "Advanced RAG 的关键环节是什么？"}'

# 流式
curl -N -X POST http://localhost:8000/rag/stream \
  -H "Content-Type: application/json" \
  -d '{"input": "GraphRAG 如何实现多跳检索？"}'

# 批量
curl -X POST http://localhost:8000/rag/batch \
  -H "Content-Type: application/json" \
  -d '{"inputs": ["什么是RAG？", "Advanced RAG 的组件？"]}'
```

**返回结构（典型）**

```json
{
  "output": "• …[来源: course_note.md]\n• …[来源: course_note.md]"
}
```

> 说明
> 
> * 所有 LangServe 路由均采用统一包体：`{"input": {...}}` 或 `{"input": "字符串"}`；批量为 `{"inputs": [...]}`
> 
> * `/input_schema` 与 `/output_schema` 可自动给出 JSONSchema，便于前端/对接方校验

* * *

# 五、生产部署（Docker + Uvicorn/Gunicorn）

`Dockerfile`

```dockerfile
FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
ENV PORT=8000
ENV PYTHONUNBUFFERED=1

# 健康检查、超时、并发都建议在编排层控制
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
```

**构建与运行**

```bash
docker build -t rag-api:latest .
docker run -p 8000:8000 --env OPENAI_API_KEY=sk-xxx rag-api:latest
```

> 也可用 **gunicorn**（多 worker + UvicornWorker）进一步提升并发：  
> `gunicorn -k uvicorn.workers.UvicornWorker app:app -w 4 -b 0.0.0.0:8000 --timeout 120`

* * *

# 六、安全与稳态（务必实装）

* **鉴权**：
  
  * 网关/API Key、JWT、或 mTLS；在 `FastAPI` 中用 `Depends(oauth2_scheme)`。

* **速率限制**：
  
  * 接入 NGINX/Envoy/Gateway 或 `slowapi` 做 per-ip/per-token 限流。

* **CORS**：
  
  * 前端直连时开启 `fastapi.middleware.cors.CORSMiddleware`。

* **超时与重试**：
  
  * LLM/向量库调用设置 `timeout`、`retries`；对流式接口设置客户端/网关超时。

* **日志与追踪**：
  
  * 打开 LangChain Callbacks、接入 LangSmith/TruLens/Phoenix；记录 `request_id`、耗时、token 使用量。

* **可配置化**：
  
  * 用 `.env` 管理 `MODEL_NAME`、`TEMPERATURE`、`TOP_K`、`INDEX_NS` 等，避免硬编码。

* **热更新/冷启动**：
  
  * 向量库或索引较大时，容器启动阶段完成加载；探针对外暴露 `/healthz`。

* **数据合规**：
  
  * 日志脱敏（电话/邮箱/身份证）+ 访问审计；回答里保留引用溯源。

* * *

# 七、常见问题（FAQ）

1. **怎么换 Pinecone/Weaviate？**  
    把 `FAISS` 替换为对应 VectorStore（`langchain_community.vectorstores.Pinecone/Weaviate`），并在启动时初始化客户端即可；`RAG_CHAIN` 其他部分不变。

2. **怎么做 Hybrid 检索？**
   
   * Weaviate：用 client 的 `.with_hybrid()` 自定义一个 Retriever；
   
   * Pinecone：在 query 传 `sparse_vector`（BM25/SPLADE）+ 稠密向量，或接 ES 做 BM25，再把 id 取回补文。

3. **怎么做 Rerank 与压缩？**
   
   * 在 `RAG_CHAIN` 里把 `retriever` 换成 `ContextualCompressionRetriever`；
   
   * 或检索后先过 `bge-reranker` 再拼 `context`。

4. **怎么让前端 WebSocket？**  
    LangServe 默认 SSE 流式，Web 直接用 `EventSource`；如需 WS，自己加 `websocket` 路由，或在网关层转。

* * *

# 八、你可以直接用的“上线清单”

* API 路由：`/rag/invoke`、`/rag/stream`、`/rag/batch`、`/rag/input_schema`

* 健康检查：`/healthz`，探测向量库连通性与模型可用性

* ENV 配置：API Key、模型名、检索 `k`、Rerank/压缩开关

* 鉴权与限流：JWT / API-Key / NGINX 限速

* 观测：请求日志、token 账单、P95 时延、错误率

* 评估闭环：RAGAS/TruLens + 每日离线回归集

* 异常兜底：无结果时返回“依据不足 + 建议补充信息”


