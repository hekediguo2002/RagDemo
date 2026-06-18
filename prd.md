# Resume-RAG-Demo 技术方案

## 项目简介

开发一个本地运行的人才简历知识库 Demo。

核心目标：

- PDF简历自动导入
- OCR识别
- DeepSeek结构化整理
- 本地FAISS向量检索
- Python控制台问答
- **不使用Docker**
- **不使用venv**
- 适配MacBook Pro 2015

---

# 一、系统架构

```text
datas/*.pdf
    │
    ▼

updateknowledge.py

    │
    ├── Agent1 数据采集
    │
    ├── Agent2 数据整理
    │
    └── Agent3 数据入库

    │
    ▼

vectorstore/

    │
    ▼

main.py

    │
    ▼

控制台问答
```

---

# 二、技术选型

| 模块 | 技术 |
|--------|--------|
| PDF解析 | MarkItDown |
| OCR识别 | PaddleOCR |
| LLM整理 | DeepSeek API |
| Embedding | nomic-embed-text（Ollama） |
| 向量库 | FAISS |
| RAG框架 | LangChain |
| 文件解析 | PyMuPDF |
| 对话模式 | Python CLI |

---

# 二点一、本地配置

DeepSeek、Ollama、检索参数从项目根目录 `.env` 文件读取。

## .env示例

```text
DEEPSEEK_API_KEY=你的DeepSeek API Key
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-chat

OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_EMBED_MODEL=nomic-embed-text
RAG_TOP_K=20
CHUNK_MAX_CHARS=1200
```

## 配置规则

```text
优先读取系统环境变量

如果系统环境变量不存在

则读取本地 .env 文件
```

项目提供：

```text
.env.example
```

复制为：

```bash
cp .env.example .env
```

---

# 三、目录结构

```text
resume-rag-demo/

├── datas/
│   ├── 张三.pdf
│   ├── 李四.pdf
│   └── ...
│
├── markdown/
│
├── json/
│
├── vectorstore/
│
├── agents/
│   ├── collector_agent.py
│   ├── organize_agent.py
│   └── index_agent.py
│
├── rag/
│   ├── embedding.py
│   ├── faiss_store.py
│   └── qa.py
│
├── prompts/
│   └── resume_extract.txt
│
├── .env.example
│
├── config.py
│
├── updateknowledge.py
│
└── main.py
```

---

# 四、Agent1：数据采集Agent

## 目标

从PDF提取简历内容。

## 工作流程

```text
PDF
 │
 ▼
PyMuPDF
 │
 ▼
判断是否存在文本层

 ├── 有文本
 │
 ▼
 MarkItDown

 └── 无文本
     ▼
 PaddleOCR
```

**如果pdf中有图片，也需要使用PaddleOCR提取图片中的文字**

## 输出

```json
{
  "file_name": "张三.pdf",
  "content": "markdown内容"
}
```

## 保存位置

```text
markdown/
```

## 控制台打印

Agent1采集完成后，需要在控制台打印输出：

```text
[Agent1] Collecting: 张三.pdf
  markdown -> markdown/张三.md
  collected content:
    markdown内容
```

---

# 五、Agent2：数据整理Agent

## 目标

统一简历格式。

## 输入

```markdown
张三

Java高级开发工程师

6年经验

技能：

Java
SpringBoot
Redis

项目经历：

聚合支付平台
...
```

## Prompt

```text
你是一名资深HR。

请将以下简历整理成标准JSON。

字段：

姓名
手机号
邮箱
学历
学校
专业
工作年限
城市
目标岗位

技能列表

工作经历

项目经历

证书

要求：

只返回JSON

不要输出Markdown

不要输出解释
```

## 输出

```json
{
  "name": "张三",
  "phone": "138xxxx",
  "education": "本科",
  "years": 6,
  "city": "上海",
  "target_position": "Java高级开发工程师",
  "skills": [
    "Java",
    "SpringBoot",
    "Redis",
    "Kafka"
  ],
  "work_experience": [],
  "projects": []
}
```

## 保存位置

```text
json/
```

## 控制台打印

Agent2整理完成后，需要在控制台打印输出：

```text
[Agent2] Organizing: 张三.pdf
  json -> json/张三.json
  organized json:
    {
      "name": "张三",
      "skills": [...]
    }
```

---

# 六、Agent3：数据入库Agent

## Embedding模型

```bash
ollama pull nomic-embed-text
```

入库前需要检查Ollama服务可用：

```bash
ollama serve
ollama list
```

如果服务不可用、模型不存在或Ollama返回502，需要在控制台输出明确错误：

```text
Ollama 服务不可用，无法生成简历向量。
当前配置 OLLAMA_BASE_URL=http://localhost:11434
请先启动 Ollama：ollama serve
然后确认模型已下载：ollama pull nomic-embed-text
```

## LangChain配置

```python
from langchain_ollama import OllamaEmbeddings

embedding = OllamaEmbeddings(
    model="nomic-embed-text"
)
```

## 向量库

```python
FAISS
```

## 保存位置

```text
vectorstore/
```

## 控制台打印

Agent3入库时，需要打印每一个即将写入FAISS的chunk：

```text
[Agent3] Indexing chunk 1/4 candidate=张三 type=basic
    张三
    本科
    上海
    6年工作经验

[Agent3] Indexing chunk 2/4 candidate=张三 type=skills
    技能:
    Java
    SpringBoot
    Redis
```

---

# 七、Chunk切分策略

## 原则

不要整份简历直接Embedding。

必须按照业务结构拆分。

列表型内容必须继续按条目拆分：

```text
每段工作经历单独一个chunk

每个项目经历单独一个chunk

超长chunk继续按 CHUNK_MAX_CHARS 二次切分
```

默认：

```text
CHUNK_MAX_CHARS=1200
```

避免Ollama返回：

```text
the input length exceeds the context length
```

### Chunk1：基础信息

```text
张三

本科

上海

6年工作经验

Java高级开发工程师
```

### Chunk2：技能信息

```text
Java
SpringBoot
Redis
Kafka
MySQL
Docker
```

### Chunk3：工作经历

```text
XX科技

高级Java工程师

负责支付系统开发
```

### Chunk4：项目经历

```text
项目：

聚合支付平台

职责：

支付网关开发
清结算开发
风控系统开发
```

---

# 八、Metadata设计

```json
{
  "candidate_name": "张三",
  "education": "本科",
  "years": 6,
  "city": "上海",
  "chunk_type": "project"
}
```

---

# 九、updateknowledge.py

## 功能

遍历 datas 目录。

自动完成：

```text
PDF
 ↓
Agent1采集
 ↓
控制台打印采集内容
 ↓
Agent2整理
 ↓
控制台打印JSON内容
 ↓
Agent3入库
 ↓
控制台打印每个chunk
 ↓
FAISS索引更新
```

## 执行

```bash
python updateknowledge.py
```

## 工作流

```text
遍历 datas/

        │

        ▼

Agent1

        │

        ▼

Markdown

        │

        ▼

Agent2

        │

        ▼

JSON

        │

        ▼

Agent3

        │

        ▼

FAISS

        │

        ▼

保存索引
```

---

# 十、main.py

## 功能

加载向量库并进入问答模式。

## 启动

```bash
python main.py
```

## 加载

```text
vectorstore/
```

## 对话

```text
Resume RAG Started

请输入问题：

>
```

## 示例问题

```text
找5年以上Java开发工程师

找熟悉Redis的人

找有支付系统经验的人

找AI Agent经验的人

找RAG项目经验的人

找有Kafka经验的人
```

---

# 十一、检索流程

```text
用户问题

     │

     ▼

Embedding

     │

     ▼

FAISS Top20

     │

     ▼

DeepSeek分析总结

     │

     ▼

最终答案
```

---

# 十二、准确率优化

## 优化1：结构化提取

保证以下字段单独保存：

```text
技能

工作经历

项目经历
```

---

## 优化2：Chunk拆分

拆分：

```text
基础信息

技能

工作经历

项目经历
```

不要整份简历一个Chunk。

---

## 优化3：查询改写

用户：

```text
找支付系统经验的人
```

先交给DeepSeek改写：

```text
寻找参与过：

支付平台
聚合支付
支付网关
清结算系统

开发经验的候选人
```

然后再进行检索。

---

## 优化4：Metadata加权

排序时增加：

```text
工作年限

学历

城市
```

权重。

---

# 十三、FAISS存储结构

```text
vectorstore/

├── index.faiss
└── index.pkl
```

---

# 十四、硬件评估

当前设备：

```text
MacBook Pro Retina 15

Mid 2015

Intel Core i7-4770HQ

16GB RAM

30GB剩余空间
```

## nomic-embed-text

```text
300MB ~ 600MB
```

## 1000份简历

```text
约50MB
```

## 5000份简历

```text
约300MB
```

## 总占用

```text
Python
+
Ollama
+
FAISS

< 2GB
```

适合长期运行。

---

# 十五、开发阶段规划

## Phase 1

实现基础功能：

```text
PDF解析

DeepSeek整理

FAISS入库

控制台问答
```

预计：

```text
1~2天
```

---

## Phase 2

优化检索：

```text
查询改写

Metadata排序
```

预计：

```text
1天
```

---

## Phase 3

Hybrid Search

```text
BM25

+

FAISS
```

预计：

```text
1天
```

---

# 十六、最终技术栈

```text
MarkItDown

+

PaddleOCR

+

DeepSeek API

+

LangChain

+

Ollama

+

nomic-embed-text

+

FAISS

+

Python CLI
```

---

# 十七、V1最终推荐方案

```text
datas/*.pdf

↓
MarkItDown + PaddleOCR

↓
DeepSeek结构化整理

↓
JSON标准简历

↓
Chunk切分

↓
nomic-embed-text

↓
FAISS

↓
DeepSeek总结回答

↓
控制台输出
```

该方案非常适合 MacBook Pro 2015（16GB内存）运行，开发简单、资源占用低、检索准确率高，适合作为本地简历知识库 Demo 的第一版实现。
