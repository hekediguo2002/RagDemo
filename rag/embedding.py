"""Embedding factory for Ollama nomic-embed-text."""

from __future__ import annotations

import json
import urllib.error
import urllib.request

from config import OLLAMA_BASE_URL, OLLAMA_EMBED_MODEL


def get_embedding():
    ensure_ollama_ready()

    try:
        from langchain_ollama import OllamaEmbeddings
    except Exception as exc:
        raise RuntimeError("Missing dependency: langchain-ollama. Install requirements.txt first.") from exc

    return OllamaEmbeddings(model=OLLAMA_EMBED_MODEL, base_url=OLLAMA_BASE_URL)


def ensure_ollama_ready() -> None:
    tags_url = f"{OLLAMA_BASE_URL.rstrip('/')}/api/tags"
    try:
        with urllib.request.urlopen(tags_url, timeout=5) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise RuntimeError(
            "Ollama 服务不可用，无法生成简历向量。\n"
            f"当前配置 OLLAMA_BASE_URL={OLLAMA_BASE_URL}\n"
            "请先启动 Ollama：ollama serve\n"
            f"然后确认模型已下载：ollama pull {OLLAMA_EMBED_MODEL}"
        ) from exc
    except Exception as exc:
        raise RuntimeError(f"Ollama 状态检查失败：{exc}") from exc

    models = payload.get("models", [])
    names = {model.get("name", "") for model in models if isinstance(model, dict)}
    model_found = any(
        name == OLLAMA_EMBED_MODEL or name.startswith(f"{OLLAMA_EMBED_MODEL}:")
        for name in names
    )
    if not model_found:
        installed = ", ".join(sorted(name for name in names if name)) or "无"
        raise RuntimeError(
            f"Ollama 未安装 embedding 模型：{OLLAMA_EMBED_MODEL}\n"
            f"当前已安装模型：{installed}\n"
            f"请执行：ollama pull {OLLAMA_EMBED_MODEL}"
        )
