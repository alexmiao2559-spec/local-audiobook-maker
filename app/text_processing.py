from __future__ import annotations

import re
from dataclasses import asdict, dataclass


CHAPTER_RE = re.compile(
    r"^\s*(第[零〇一二三四五六七八九十百千万\d]+[章节回集部卷篇].{0,40}|"
    r"chapter\s+\d+.{0,60}|"
    r"第\s*\d+\s*[章节].{0,40}|"
    r"\d{1,3}[\.、]\s*\S.{0,40})\s*$",
    re.IGNORECASE,
)

SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?；;])")


@dataclass
class Chapter:
    title: str
    text: str


@dataclass
class Chunk:
    index: int
    chapter_index: int
    chapter_title: str
    text: str
    char_count: int

    def to_dict(self) -> dict:
        return asdict(self)


def clean_text(raw: str) -> str:
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{4,}", "\n\n\n", text)

    lines = [line.strip() for line in text.splitlines()]
    cleaned: list[str] = []
    for line in lines:
        if not line:
            cleaned.append("")
            continue
        if re.fullmatch(r"[-_—=]{3,}", line):
            continue
        if re.fullmatch(r"\d{1,4}", line):
            continue
        cleaned.append(line)

    text = "\n".join(cleaned)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_chapters(text: str) -> list[Chapter]:
    lines = text.splitlines()
    chapters: list[Chapter] = []
    current_title = "正文"
    current_lines: list[str] = []

    for line in lines:
        stripped = line.strip()
        is_heading = bool(stripped and CHAPTER_RE.match(stripped) and len(stripped) <= 80)
        if is_heading and current_lines:
            chapters.append(Chapter(title=current_title, text="\n".join(current_lines).strip()))
            current_title = stripped
            current_lines = []
            continue
        if is_heading and not current_lines and current_title == "正文":
            current_title = stripped
            continue
        current_lines.append(line)

    if current_lines:
        chapters.append(Chapter(title=current_title, text="\n".join(current_lines).strip()))

    return [chapter for chapter in chapters if chapter.text.strip()] or [Chapter(title="正文", text=text)]


def chunk_chapters(chapters: list[Chapter], max_chars: int) -> list[Chunk]:
    max_chars = max(40, min(max_chars, 4000))
    chunks: list[Chunk] = []
    for chapter_index, chapter in enumerate(chapters, start=1):
        parts = _split_paragraphs(chapter.text, max_chars)
        for part in parts:
            chunks.append(
                Chunk(
                    index=len(chunks) + 1,
                    chapter_index=chapter_index,
                    chapter_title=chapter.title,
                    text=part,
                    char_count=len(part),
                )
            )
    return chunks


def _split_paragraphs(text: str, max_chars: int) -> list[str]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    current = ""

    for paragraph in paragraphs:
        paragraph = re.sub(r"\s*\n\s*", "\n", paragraph).strip()
        if len(paragraph) > max_chars:
            for piece in _split_long_text(paragraph, max_chars):
                current = _append_or_flush(chunks, current, piece, max_chars)
            continue
        current = _append_or_flush(chunks, current, paragraph, max_chars)

    if current.strip():
        chunks.append(current.strip())
    return chunks


def _append_or_flush(chunks: list[str], current: str, piece: str, max_chars: int) -> str:
    if not current:
        return piece
    candidate = f"{current}\n\n{piece}"
    if len(candidate) <= max_chars:
        return candidate
    chunks.append(current.strip())
    return piece


def _split_long_text(text: str, max_chars: int) -> list[str]:
    sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(text) if s.strip()]
    if len(sentences) <= 1:
        return [text[i : i + max_chars] for i in range(0, len(text), max_chars)]

    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        if len(sentence) > max_chars:
            if current:
                chunks.append(current.strip())
                current = ""
            chunks.extend(sentence[i : i + max_chars] for i in range(0, len(sentence), max_chars))
            continue
        if not current:
            current = sentence
            continue
        if len(current) + len(sentence) <= max_chars:
            current += sentence
        else:
            chunks.append(current.strip())
            current = sentence
    if current:
        chunks.append(current.strip())
    return chunks
