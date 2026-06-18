"""Agent1: collect readable resume content from PDF files."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import fitz

from config import MARKDOWN_DIR


@dataclass
class CollectedResume:
    file_name: str
    content: str
    output_path: Path


class CollectorAgent:
    """Extract text from PDF resumes with text-layer and OCR support."""

    def __init__(self, output_dir: Path = MARKDOWN_DIR) -> None:
        self.output_dir = output_dir
        self._ocr: Any | None = None

    def collect(self, pdf_path: Path) -> CollectedResume:
        if pdf_path.suffix.lower() != ".pdf":
            raise ValueError(f"Only PDF files are supported: {pdf_path}")

        text_layer = self._extract_text_layer(pdf_path)
        markdown_text = self._extract_with_markitdown(pdf_path) if text_layer.strip() else ""
        image_text = self._extract_images_with_ocr(pdf_path)

        content_parts = [
            markdown_text.strip() or text_layer.strip(),
            image_text.strip(),
        ]
        content = "\n\n".join(part for part in content_parts if part).strip()
        if not content:
            raise RuntimeError(f"No readable content extracted from {pdf_path.name}")

        self.output_dir.mkdir(parents=True, exist_ok=True)
        output_path = self.output_dir / f"{pdf_path.stem}.md"
        output_path.write_text(content, encoding="utf-8")

        return CollectedResume(
            file_name=pdf_path.name,
            content=content,
            output_path=output_path,
        )

    def _extract_text_layer(self, pdf_path: Path) -> str:
        parts: list[str] = []
        with fitz.open(pdf_path) as doc:
            for page in doc:
                text = page.get_text("text").strip()
                if text:
                    parts.append(text)
        return "\n\n".join(parts)

    def _extract_with_markitdown(self, pdf_path: Path) -> str:
        try:
            from markitdown import MarkItDown
        except Exception:
            return ""

        try:
            result = MarkItDown().convert(str(pdf_path))
            return getattr(result, "text_content", "") or ""
        except Exception:
            return ""

    def _extract_images_with_ocr(self, pdf_path: Path) -> str:
        images = self._render_pages_for_ocr(pdf_path)
        image_bytes = self._extract_embedded_images(pdf_path)
        all_images = images + image_bytes
        if not all_images:
            return ""

        ocr = self._get_ocr()
        if ocr is None:
            return ""

        texts: list[str] = []
        for image in all_images:
            temp_path = self._write_temp_image(image)
            try:
                result = ocr.ocr(temp_path, cls=True)
            except TypeError:
                result = ocr.ocr(temp_path)
            except Exception:
                continue
            finally:
                Path(temp_path).unlink(missing_ok=True)
            texts.extend(self._flatten_ocr_result(result))
        return "\n".join(dict.fromkeys(texts))

    def _write_temp_image(self, image: bytes) -> str:
        with NamedTemporaryFile(suffix=".png", delete=False) as temp_file:
            temp_file.write(image)
            return temp_file.name

    def _render_pages_for_ocr(self, pdf_path: Path) -> list[bytes]:
        rendered: list[bytes] = []
        with fitz.open(pdf_path) as doc:
            for page in doc:
                if page.get_text("text").strip():
                    continue
                pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
                rendered.append(pix.tobytes("png"))
        return rendered

    def _extract_embedded_images(self, pdf_path: Path) -> list[bytes]:
        images: list[bytes] = []
        with fitz.open(pdf_path) as doc:
            for page in doc:
                for image_info in page.get_images(full=True):
                    xref = image_info[0]
                    try:
                        image = doc.extract_image(xref)
                    except Exception:
                        continue
                    data = image.get("image")
                    if data:
                        images.append(data)
        return images

    def _get_ocr(self) -> Any | None:
        if self._ocr is not None:
            return self._ocr

        try:
            from paddleocr import PaddleOCR
        except Exception:
            return None

        try:
            self._ocr = PaddleOCR(use_angle_cls=True, lang="ch", show_log=False)
        except TypeError:
            self._ocr = PaddleOCR(use_angle_cls=True, lang="ch")
        except Exception:
            return None
        return self._ocr

    def _flatten_ocr_result(self, result: Any) -> list[str]:
        texts: list[str] = []
        if not result:
            return texts

        def walk(value: Any) -> None:
            if isinstance(value, str):
                if value.strip():
                    texts.append(value.strip())
                return
            if isinstance(value, tuple) and len(value) >= 2 and isinstance(value[1], (tuple, list)):
                maybe_text = value[1][0] if value[1] else ""
                if isinstance(maybe_text, str) and maybe_text.strip():
                    texts.append(maybe_text.strip())
                return
            if isinstance(value, (list, tuple)):
                for item in value:
                    walk(item)

        walk(result)
        return texts


def collect_resume(pdf_path: Path) -> CollectedResume:
    return CollectorAgent().collect(pdf_path)
