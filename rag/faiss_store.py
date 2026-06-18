"""FAISS persistence and resume chunking helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from config import CHUNK_MAX_CHARS, VECTORSTORE_DIR
from rag.embedding import get_embedding


def _document_class():
    try:
        from langchain_core.documents import Document
    except Exception:
        from langchain.schema import Document
    return Document


class FaissStore:
    def __init__(self, persist_dir: Path = VECTORSTORE_DIR) -> None:
        self.persist_dir = persist_dir
        self.embedding = get_embedding()

    def build(self, resumes: list[dict[str, Any]]) -> Any:
        documents = []
        for resume in resumes:
            documents.extend(resume_to_documents(resume))

        if not documents:
            raise RuntimeError("No resume chunks generated. Put PDF files in datas/ and rerun updateknowledge.py.")

        try:
            from langchain_community.vectorstores import FAISS
        except Exception as exc:
            raise RuntimeError("Missing dependency: langchain-community/faiss-cpu. Install requirements.txt first.") from exc

        try:
            store = FAISS.from_documents(documents, self.embedding)
        except Exception as exc:
            raise RuntimeError(
                "调用 Ollama 生成 embedding 失败。\n"
                "请确认：\n"
                "1. Ollama 服务正在运行：ollama serve\n"
                "2. embedding 模型已下载：ollama pull nomic-embed-text\n"
                "3. .env 中 OLLAMA_BASE_URL 指向正确地址，默认 http://localhost:11434\n"
                f"原始错误：{exc}"
            ) from exc
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        store.save_local(str(self.persist_dir))
        return store

    def load(self) -> Any:
        try:
            from langchain_community.vectorstores import FAISS
        except Exception as exc:
            raise RuntimeError("Missing dependency: langchain-community/faiss-cpu. Install requirements.txt first.") from exc

        if not (self.persist_dir / "index.faiss").exists():
            raise FileNotFoundError("vectorstore/index.faiss not found. Run python updateknowledge.py first.")
        return FAISS.load_local(
            str(self.persist_dir),
            self.embedding,
            allow_dangerous_deserialization=True,
        )


def resume_to_documents(resume: dict[str, Any]) -> list[Any]:
    Document = _document_class()
    metadata_base = {
        "candidate_name": resume.get("name", ""),
        "education": resume.get("education", ""),
        "years": int(resume.get("years") or 0),
        "city": resume.get("city", ""),
        "target_position": resume.get("target_position", ""),
    }
    documents = []
    documents.extend(_documents_from_text(Document, _basic_info_text(resume), metadata_base, "basic"))
    documents.extend(_documents_from_group(Document, "技能", resume.get("skills", []), metadata_base, "skills"))
    documents.extend(_documents_from_items(Document, "工作经历", resume.get("work_experience", []), metadata_base, "work"))
    documents.extend(_documents_from_items(Document, "项目经历", resume.get("projects", []), metadata_base, "project"))
    documents.extend(_documents_from_items(Document, "证书", resume.get("certificates", []), metadata_base, "certificate"))
    return documents


def _documents_from_group(Document: Any, title: str, values: Any, metadata_base: dict[str, Any], chunk_type: str) -> list[Any]:
    text = _list_text(title, values)
    return _documents_from_text(Document, text, metadata_base, chunk_type)


def _documents_from_items(Document: Any, title: str, values: Any, metadata_base: dict[str, Any], chunk_type: str) -> list[Any]:
    items = values if isinstance(values, list) else ([values] if values else [])
    documents = []
    for item_index, item in enumerate(items, start=1):
        item_text = _item_text(title, item)
        documents.extend(
            _documents_from_text(
                Document,
                item_text,
                {**metadata_base, "item_index": item_index},
                chunk_type,
            )
        )
    return documents


def _documents_from_text(Document: Any, text: str, metadata_base: dict[str, Any], chunk_type: str) -> list[Any]:
    documents = []
    for part_index, part in enumerate(_split_text(text), start=1):
        metadata = {
            **metadata_base,
            "chunk_type": chunk_type,
            "chunk_part": part_index,
            "chunk_chars": len(part),
        }
        documents.append(Document(page_content=part, metadata=metadata))
    return documents


def _basic_info_text(resume: dict[str, Any]) -> str:
    fields = [
        resume.get("name"),
        resume.get("education"),
        resume.get("school"),
        resume.get("major"),
        resume.get("city"),
        f"{resume.get('years')}年工作经验" if resume.get("years") else "",
        resume.get("target_position"),
        resume.get("phone"),
        resume.get("email"),
    ]
    return "\n".join(str(item) for item in fields if item)


def _list_text(title: str, values: Any) -> str:
    items = _flatten_values(values)
    if not items:
        return ""
    return title + ":\n" + "\n".join(items)


def _item_text(title: str, value: Any) -> str:
    items = _flatten_values(value)
    if not items:
        return ""
    return title + ":\n" + "\n".join(items)


def _split_text(text: str) -> list[str]:
    text = text.strip()
    if not text:
        return []
    if len(text) <= CHUNK_MAX_CHARS:
        return [text]

    parts: list[str] = []
    current: list[str] = []
    current_len = 0
    for line in text.splitlines():
        if len(line) > CHUNK_MAX_CHARS:
            if current:
                parts.append("\n".join(current).strip())
                current = []
                current_len = 0
            parts.extend(line[index : index + CHUNK_MAX_CHARS] for index in range(0, len(line), CHUNK_MAX_CHARS))
            continue

        next_len = current_len + len(line) + (1 if current else 0)
        if current and next_len > CHUNK_MAX_CHARS:
            parts.append("\n".join(current).strip())
            current = [line]
            current_len = len(line)
        else:
            current.append(line)
            current_len = next_len

    if current:
        parts.append("\n".join(current).strip())
    return [part for part in parts if part]


def _flatten_values(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, dict):
        lines = []
        for key, item in value.items():
            if item in (None, "", []):
                continue
            lines.append(f"{key}: {item}")
        return lines
    if isinstance(value, list):
        lines = []
        for item in value:
            lines.extend(_flatten_values(item))
        return lines
    return [str(value)]
