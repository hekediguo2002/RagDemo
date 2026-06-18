"""Agent2: normalize resume markdown into structured JSON."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from config import (
    DEEPSEEK_API_KEY,
    DEEPSEEK_BASE_URL,
    DEEPSEEK_MODEL,
    JSON_DIR,
    PROMPTS_DIR,
)


DEFAULT_RESUME: dict[str, Any] = {
    "name": "",
    "phone": "",
    "email": "",
    "education": "",
    "school": "",
    "major": "",
    "years": 0,
    "city": "",
    "target_position": "",
    "skills": [],
    "work_experience": [],
    "projects": [],
    "certificates": [],
}


@dataclass
class OrganizedResume:
    file_name: str
    data: dict[str, Any]
    output_path: Path


class OrganizeAgent:
    """Use DeepSeek to convert raw resume content into normalized JSON."""

    def __init__(self, output_dir: Path = JSON_DIR, prompt_path: Path | None = None) -> None:
        self.output_dir = output_dir
        self.prompt_path = prompt_path or PROMPTS_DIR / "resume_extract.txt"

    def organize(self, file_name: str, content: str) -> OrganizedResume:
        data = self._organize_with_deepseek(content) if DEEPSEEK_API_KEY else self._heuristic_extract(content)
        data = self._normalize(data)

        self.output_dir.mkdir(parents=True, exist_ok=True)
        output_path = self.output_dir / f"{Path(file_name).stem}.json"
        output_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

        return OrganizedResume(file_name=file_name, data=data, output_path=output_path)

    def organize_markdown_file(self, markdown_path: Path) -> OrganizedResume:
        content = markdown_path.read_text(encoding="utf-8")
        return self.organize(markdown_path.name, content)

    def _organize_with_deepseek(self, content: str) -> dict[str, Any]:
        try:
            from openai import OpenAI
        except Exception as exc:
            raise RuntimeError("Missing dependency: openai. Install requirements.txt first.") from exc

        prompt = self.prompt_path.read_text(encoding="utf-8")
        client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)
        response = client.chat.completions.create(
            model=DEEPSEEK_MODEL,
            messages=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": content},
            ],
            temperature=0.1,
            response_format={"type": "json_object"},
        )
        text = response.choices[0].message.content or "{}"
        return self._parse_json(text)

    def _parse_json(self, text: str) -> dict[str, Any]:
        try:
            value = json.loads(text)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", text, flags=re.S)
            if not match:
                raise
            value = json.loads(match.group(0))
        if not isinstance(value, dict):
            raise ValueError("DeepSeek did not return a JSON object.")
        return value

    def _heuristic_extract(self, content: str) -> dict[str, Any]:
        lines = [line.strip() for line in content.splitlines() if line.strip()]
        joined = "\n".join(lines)

        phone = self._first_match(r"(?<!\d)(1[3-9]\d{9})(?!\d)", joined)
        email = self._first_match(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", joined)
        years_text = self._first_match(r"(\d+)\s*年(?:工作)?经验", joined)
        years = int(years_text) if years_text else 0

        education = ""
        for candidate in ("博士", "硕士", "研究生", "本科", "大专", "专科", "高中"):
            if candidate in joined:
                education = candidate
                break

        skills = self._extract_section_items(lines, ("技能", "专业技能", "技能列表"))
        projects = self._extract_section_blocks(lines, ("项目经历", "项目经验", "项目"))
        work_experience = self._extract_section_blocks(lines, ("工作经历", "工作经验", "任职经历"))

        return {
            **DEFAULT_RESUME,
            "name": lines[0] if lines else "",
            "phone": phone,
            "email": email,
            "education": education,
            "years": years,
            "target_position": self._guess_position(lines),
            "skills": skills,
            "work_experience": work_experience,
            "projects": projects,
        }

    def _normalize(self, data: dict[str, Any]) -> dict[str, Any]:
        aliases = {
            "姓名": "name",
            "手机号": "phone",
            "邮箱": "email",
            "学历": "education",
            "学校": "school",
            "专业": "major",
            "工作年限": "years",
            "城市": "city",
            "目标岗位": "target_position",
            "技能列表": "skills",
            "工作经历": "work_experience",
            "项目经历": "projects",
            "证书": "certificates",
        }
        normalized = dict(DEFAULT_RESUME)
        for key, value in data.items():
            normalized[aliases.get(key, key)] = value

        normalized["years"] = self._coerce_years(normalized.get("years"))
        for key in ("skills", "work_experience", "projects", "certificates"):
            normalized[key] = self._coerce_list(normalized.get(key))
        for key in ("name", "phone", "email", "education", "school", "major", "city", "target_position"):
            value = normalized.get(key, "")
            normalized[key] = "" if value is None else str(value).strip()
        return normalized

    def _coerce_years(self, value: Any) -> int:
        if isinstance(value, (int, float)):
            return int(value)
        if isinstance(value, str):
            match = re.search(r"\d+", value)
            return int(match.group(0)) if match else 0
        return 0

    def _coerce_list(self, value: Any) -> list[Any]:
        if value is None or value == "":
            return []
        if isinstance(value, list):
            return value
        if isinstance(value, str):
            return [item.strip() for item in re.split(r"[,，、\n]", value) if item.strip()]
        return [value]

    def _extract_section_items(self, lines: list[str], headings: tuple[str, ...]) -> list[str]:
        block = self._section_lines(lines, headings)
        items: list[str] = []
        for line in block:
            cleaned = re.sub(r"^[\-*•\d.、\s]+", "", line).strip()
            for item in re.split(r"[,，、/|；;]", cleaned):
                if item.strip():
                    items.append(item.strip())
        return list(dict.fromkeys(items))

    def _extract_section_blocks(self, lines: list[str], headings: tuple[str, ...]) -> list[str]:
        block = self._section_lines(lines, headings)
        return [line for line in block if len(line) > 1]

    def _section_lines(self, lines: list[str], headings: tuple[str, ...]) -> list[str]:
        start = None
        for index, line in enumerate(lines):
            if any(heading in line for heading in headings):
                start = index + 1
                break
        if start is None:
            return []
        end = len(lines)
        stop_words = ("基础信息", "个人信息", "教育经历", "工作经历", "项目经历", "技能", "证书", "自我评价")
        for index in range(start, len(lines)):
            if any(word in lines[index] for word in stop_words) and index > start:
                end = index
                break
        return lines[start:end]

    def _guess_position(self, lines: list[str]) -> str:
        title_words = ("工程师", "开发", "架构师", "产品", "运营", "测试", "算法", "数据", "经理", "顾问")
        for line in lines[:8]:
            if any(word in line for word in title_words):
                return line
        return ""

    def _first_match(self, pattern: str, text: str) -> str:
        match = re.search(pattern, text)
        if not match:
            return ""
        return match.group(1) if match.lastindex else match.group(0)


def organize_resume(file_name: str, content: str) -> OrganizedResume:
    return OrganizeAgent().organize(file_name, content)
