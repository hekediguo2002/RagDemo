"""Build or refresh the local resume knowledge base."""

from __future__ import annotations

import json
from pathlib import Path

from agents.collector_agent import CollectorAgent
from agents.index_agent import IndexAgent
from agents.organize_agent import OrganizeAgent
from config import DATAS_DIR, JSON_DIR, ensure_directories


def main() -> None:
    ensure_directories()
    pdf_files = sorted(DATAS_DIR.glob("*.pdf"))
    if not pdf_files:
        print(f"No PDF files found in {DATAS_DIR}")
        print("Put resumes into datas/ and rerun: python updateknowledge.py")
        return

    collector = CollectorAgent()
    organizer = OrganizeAgent()
    resumes = []

    for pdf_path in pdf_files:
        print(f"[Agent1] Collecting: {pdf_path.name}")
        collected = collector.collect(pdf_path)
        print(f"  markdown -> {collected.output_path}")
        print("  collected content:")
        print(_indent_block(collected.content))

        print(f"[Agent2] Organizing: {pdf_path.name}")
        organized = organizer.organize(collected.file_name, collected.content)
        print(f"  json -> {organized.output_path}")
        print("  organized json:")
        print(_indent_block(json.dumps(organized.data, ensure_ascii=False, indent=2)))
        resumes.append(organized.data)

    print("[Agent3] Building FAISS index")
    try:
        result = IndexAgent().index(resumes)
    except RuntimeError as exc:
        print(f"[Agent3] 入库失败：{exc}")
        return
    print(f"Indexed {result.resume_count} resumes, {result.chunk_count} chunks.")
    print("vectorstore/index.faiss and vectorstore/index.pkl updated.")


def load_json_resumes() -> list[dict]:
    resumes = []
    for path in sorted(JSON_DIR.glob("*.json")):
        resumes.append(json.loads(Path(path).read_text(encoding="utf-8")))
    return resumes


def _indent_block(text: str) -> str:
    if not text.strip():
        return "    <empty>"
    return "\n".join(f"    {line}" for line in text.splitlines())


if __name__ == "__main__":
    main()
