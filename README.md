# Resume RAG Demo

本项目根据 `prd.md` 实现一个本地运行的人才简历知识库 Demo。

## 功能

- 从 `datas/*.pdf` 自动导入 PDF 简历
- 使用 PyMuPDF 判断文本层
- 有文本层时优先用 MarkItDown 转 Markdown
- 无文本层或 PDF 内嵌图片时尝试 PaddleOCR 识别
- 使用 DeepSeek 将简历整理为标准 JSON
- 按基础信息、技能、工作经历、项目经历拆分 chunk
- 使用 Ollama `nomic-embed-text` 生成 embedding
- 使用 FAISS 保存本地向量索引
- 通过 `main.py` 控制台问答

## 准备

不需要 Docker，不需要 venv。

```bash
pip install -r requirements.txt
ollama pull nomic-embed-text
ollama serve
```

配置 DeepSeek。项目会自动读取根目录的 `.env` 文件：

```bash
cp .env.example .env
```

然后编辑 `.env`：

```text
DEEPSEEK_API_KEY=你的 DeepSeek API Key
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-chat
CHUNK_MAX_CHARS=1200
```

未配置 `DEEPSEEK_API_KEY` 时，程序会使用本地正则兜底整理简历，并输出本地检索摘要；效果不如 DeepSeek，但可用于流程验证。

执行 `python updateknowledge.py` 时，控制台会打印：

- Agent1 数据采集后的 Markdown 内容
- Agent2 数据整理后的标准 JSON
- Agent3 每一个即将入库的 chunk 内容和 metadata 摘要

## 使用

把 PDF 简历放入 `datas/`：

```bash
python updateknowledge.py
python main.py
```

如果 Agent3 入库时报 Ollama 相关错误，先确认：

```bash
ollama serve
ollama pull nomic-embed-text
ollama list
```

`OLLAMA_BASE_URL` 默认是 `http://localhost:11434`。如果 Ollama 运行在其他地址，需要在 `.env` 中修改。
如果出现 `the input length exceeds the context length`，说明 chunk 过长，可以调小 `.env` 中的 `CHUNK_MAX_CHARS` 后重新执行 `python updateknowledge.py`。

示例问题：

```text
找5年以上Java开发工程师
找熟悉Redis的人
找有支付系统经验的人
找AI Agent经验的人
找RAG项目经验的人
找有Kafka经验的人
```

## 目录

```text
datas/          PDF简历
markdown/       Agent1输出
json/           Agent2输出
vectorstore/    FAISS索引
agents/         采集、整理、入库 Agent
rag/            embedding、FAISS、QA
prompts/        DeepSeek Prompt
```
