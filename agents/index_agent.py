"""Agent3: convert structured resumes into a local FAISS index."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from rag.faiss_store import FaissStore


@dataclass
class IndexResult:
    resume_count: int
    chunk_count: int


class IndexAgent:
    def __init__(self) -> None:
        self.store = FaissStore()

    def index(self, resumes: list[dict[str, Any]]) -> IndexResult:
        from rag.faiss_store import resume_to_documents

        chunk_count = 0
        for resume in resumes:
            documents = resume_to_documents(resume)
            chunk_count += len(documents)
            for index, document in enumerate(documents, start=1):
                metadata = document.metadata or {}
                print(
                    "[Agent3] Indexing chunk "
                    f"{index}/{len(documents)} "
                    f"candidate={metadata.get('candidate_name', '')} "
                    f"type={metadata.get('chunk_type', '')} "
                    f"item={metadata.get('item_index', '-')} "
                    f"part={metadata.get('chunk_part', '-')} "
                    f"chars={metadata.get('chunk_chars', len(document.page_content))}"
                )
                print(_indent_block(document.page_content))

        self.store.build(resumes)
        return IndexResult(resume_count=len(resumes), chunk_count=chunk_count)


def _indent_block(text: str) -> str:
    if not text.strip():
        return "    <empty>"
    return "\n".join(f"    {line}" for line in text.splitlines())
