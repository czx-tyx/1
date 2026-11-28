"""按标题与段落切分长文档，保留标题路径以改善长文档召回。"""
from __future__ import annotations

import re
from dataclasses import dataclass

from app.config import settings
from app.schemas import Chunk, RawDocument

_HEADING_RE = re.compile(r"^(?:#{1,6}\s+|\d+(?:\.\d+)*[\s、.]|第[一二三四五六七八九十]+[章节篇])")


@dataclass(slots=True)
class _Unit:
    text: str
    heading: str


def _extract_units(text: str) -> list[_Unit]:
    units: list[_Unit] = []
    heading = ""
    buf: list[str] = []
    length = 0

    def flush() -> None:
        nonlocal buf, length
        if buf:
            units.append(_Unit("\n".join(buf).strip(), heading))
            buf, length = [], 0

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if _HEADING_RE.match(stripped) and len(stripped) < 120:
            flush()
            heading = re.sub(r"^#{1,6}\s*", "", stripped).strip()[:80]
            continue
        buf.append(stripped)
        length += len(stripped)
        if length >= settings.chunk_size:
            flush()
    flush()
    return units


def chunk_document(
    raw: RawDocument,
    size: int | None = None,
    overlap: int | None = None,
    max_chunks: int | None = None,
) -> list[Chunk]:
    size = size or settings.chunk_size
    overlap = overlap if overlap is not None else settings.chunk_overlap
    max_chunks = max_chunks or settings.max_chunks_per_doc
    units = _extract_units(raw.text)
    if not units:
        return []

    # 把零散短行打包到接近目标长度，减少碎片化 chunk。
    packed: list[_Unit] = []
    current: list[str] = []
    current_heading = units[0].heading
    current_len = 0
    for unit in units:
        if current and (unit.heading != current_heading or current_len + len(unit.text) > size):
            packed.append(_Unit("\n".join(current).strip(), current_heading))
            current, current_len = [], 0
        current_heading = unit.heading
        current.append(unit.text)
        current_len += len(unit.text) + 1
    if current:
        packed.append(_Unit("\n".join(current).strip(), current_heading))

    chunks: list[Chunk] = []
    previous_tail = ""
    for unit in packed:
        body = unit.text
        while len(body) > size:
            part = body[:size]
            text = (previous_tail + "\n" + part) if previous_tail else part
            chunks.append(_build_chunk(raw, text, unit.heading, len(chunks)))
            previous_tail = part[-overlap:] if overlap else ""
            body = body[size:]
        if body.strip():
            text = (previous_tail + "\n" + body.strip()) if previous_tail else body.strip()
            chunks.append(_build_chunk(raw, text, unit.heading, len(chunks)))
            previous_tail = text[-overlap:] if overlap else ""
        if len(chunks) >= max_chunks:
            break
    return chunks[:max_chunks]


def _build_chunk(raw: RawDocument, text: str, heading: str, index: int) -> Chunk:
    return Chunk(
        chunk_id=f"{raw.doc_id}::{index}",
        doc_id=raw.doc_id,
        title=raw.title,
        text=text,
        source_type=raw.source_type,
        heading=heading,
        path=raw.path,
        metadata=dict(raw.metadata),
    )


def chunk_all(documents: list[RawDocument]) -> list[Chunk]:
    chunks: list[Chunk] = []
    for raw in documents:
        chunks.extend(chunk_document(raw))
    return chunks
