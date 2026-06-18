"""Console QA over the local resume vector store."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from config import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL, TOP_K
from rag.faiss_store import FaissStore


class ResumeQA:
    def __init__(self) -> None:
        self.store = FaissStore().load()

    def ask(self, question: str) -> str:
        rewritten = rewrite_query(question)
        docs_with_scores = self.store.similarity_search_with_score(rewritten, k=TOP_K)
        ranked_docs = rank_with_metadata(question, docs_with_scores)
        context = format_context(ranked_docs)
        if not context:
            return "没有检索到相关候选人。"
        return answer_with_deepseek(question, rewritten, context) if DEEPSEEK_API_KEY else local_answer(context)


def rewrite_query(question: str) -> str:
    if not DEEPSEEK_API_KEY:
        return local_query_expand(question)

    try:
        from openai import OpenAI
    except Exception:
        return local_query_expand(question)

    client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)
    prompt = (
        "你是招聘检索助手。请将用户问题改写为适合简历向量检索的查询，"
        "补充同义岗位、技能和项目关键词。只输出改写后的查询。"
    )
    response = client.chat.completions.create(
        model=DEEPSEEK_MODEL,
        messages=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": question},
        ],
        temperature=0.2,
    )
    return (response.choices[0].message.content or question).strip()


def local_query_expand(question: str) -> str:
    expansions = {
        "支付": "支付平台 聚合支付 支付网关 清结算 风控",
        "AI Agent": "AI Agent 智能体 LangChain 工具调用 工作流",
        "RAG": "RAG 检索增强生成 向量库 知识库 Embedding",
        "Redis": "Redis 缓存 分布式锁",
        "Kafka": "Kafka 消息队列 MQ",
        "Java": "Java SpringBoot Spring Cloud 微服务",
    }
    extra = [value for key, value in expansions.items() if key.lower() in question.lower()]
    return question + ("\n" + "\n".join(extra) if extra else "")


def rank_with_metadata(question: str, docs_with_scores: list[tuple[Any, float]]) -> list[tuple[Any, float]]:
    preferred_years = extract_min_years(question)
    preferred_city = extract_city(question)
    ranked: list[tuple[Any, float]] = []
    education_weight = {"博士": 0.12, "硕士": 0.1, "研究生": 0.09, "本科": 0.06, "大专": 0.03, "专科": 0.03}

    for doc, score in docs_with_scores:
        metadata = doc.metadata or {}
        bonus = 0.0
        years = int(metadata.get("years") or 0)
        education = str(metadata.get("education") or "")
        city = str(metadata.get("city") or "")

        if preferred_years and years >= preferred_years:
            bonus += 0.15
        if preferred_city and preferred_city in city:
            bonus += 0.12
        bonus += education_weight.get(education, 0.0)

        ranked.append((doc, float(score) - bonus))

    ranked.sort(key=lambda item: item[1])
    return ranked


def extract_min_years(question: str) -> int:
    import re

    match = re.search(r"(\d+)\s*年以上", question)
    if match:
        return int(match.group(1))
    match = re.search(r"(\d+)\s*年", question)
    return int(match.group(1)) if match else 0


def extract_city(question: str) -> str:
    cities = ("北京", "上海", "广州", "深圳", "杭州", "南京", "苏州", "成都", "武汉", "西安", "长沙", "重庆")
    for city in cities:
        if city in question:
            return city
    return ""


def format_context(ranked_docs: list[tuple[Any, float]]) -> str:
    seen: set[tuple[str, str, str]] = set()
    lines: list[str] = []
    for doc, score in ranked_docs:
        metadata = doc.metadata or {}
        key = (
            str(metadata.get("candidate_name", "")),
            str(metadata.get("chunk_type", "")),
            doc.page_content[:80],
        )
        if key in seen:
            continue
        seen.add(key)
        lines.append(
            "候选人: {candidate_name}\n学历: {education}\n年限: {years}\n城市: {city}\n片段类型: {chunk_type}\n相关度: {score:.4f}\n内容:\n{content}".format(
                candidate_name=metadata.get("candidate_name", ""),
                education=metadata.get("education", ""),
                years=metadata.get("years", ""),
                city=metadata.get("city", ""),
                chunk_type=metadata.get("chunk_type", ""),
                score=score,
                content=doc.page_content,
            )
        )
    return "\n\n---\n\n".join(lines)


def answer_with_deepseek(question: str, rewritten: str, context: str) -> str:
    from openai import OpenAI

    client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)
    prompt = (
        "你是资深招聘顾问。基于检索到的简历片段回答用户问题。"
        "请列出匹配候选人、匹配原因、关键技能/项目证据。不要编造未出现在上下文中的信息。"
    )
    response = client.chat.completions.create(
        model=DEEPSEEK_MODEL,
        messages=[
            {"role": "system", "content": prompt},
            {
                "role": "user",
                "content": f"原始问题:\n{question}\n\n改写查询:\n{rewritten}\n\n检索上下文:\n{context}",
            },
        ],
        temperature=0.2,
    )
    return (response.choices[0].message.content or "").strip()


def local_answer(context: str) -> str:
    grouped: dict[str, list[str]] = defaultdict(list)
    current_name = ""
    for line in context.splitlines():
        if line.startswith("候选人:"):
            current_name = line.split(":", 1)[1].strip() or "未知候选人"
        elif line.startswith("内容:"):
            continue
        elif current_name and line.strip() and not line.startswith(("学历:", "年限:", "城市:", "片段类型:", "相关度:")):
            grouped[current_name].append(line.strip())

    if not grouped:
        return context

    lines = ["未配置 DEEPSEEK_API_KEY，以下为本地检索摘要："]
    for name, snippets in grouped.items():
        lines.append(f"\n{name}")
        for snippet in snippets[:6]:
            lines.append(f"- {snippet}")
    return "\n".join(lines)
