"""多格式解析层：PDF / Word / Excel / Markdown / 文本 / 工单 JSON / 代码文件。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.config import settings
from app.schemas import RawDocument, SourceType

TEXT_SUFFIXES = {".md", ".txt", ".markdown", ".rst"}
CODE_SUFFIXES = {".py", ".js", ".ts", ".java", ".go", ".rs", ".sql", ".sh", ".yaml", ".yml", ".toml"}


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def load_file(path: Path) -> RawDocument:
    suffix = path.suffix.lower()
    title = path.stem
    if suffix == ".pdf":
        from pypdf import PdfReader  # 延迟导入，减少启动开销

        reader = PdfReader(str(path))
        pages = [page.extract_text() or "" for page in reader.pages]
        title = str(reader.metadata.title or title) if reader.metadata else title
        text = "\n".join(pages)
    elif suffix == ".docx":
        from docx import Document as DocxDocument

        doc = DocxDocument(str(path))
        parts = [p.text for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells]
                if any(cells):
                    parts.append(" | ".join(cells))
        text = "\n".join(parts)
    elif suffix in {".xlsx", ".xlsm"}:
        from openpyxl import load_workbook

        wb = load_workbook(str(path), read_only=True, data_only=True)
        parts: list[str] = []
        for ws in wb.worksheets:
            parts.append(f"## 工作表：{ws.title}")
            rows = list(ws.iter_rows(values_only=True))
            if not rows:
                continue
            header = [str(c) if c is not None else "" for c in rows[0]]
            parts.append(" | ".join(header))
            for row in rows[1:]:
                cells = [str(c) if c is not None else "" for c in row]
                parts.append(" | ".join(f"{h}={v}" for h, v in zip(header, cells) if v))
        wb.close()
        text = "\n".join(parts)
    elif suffix in TEXT_SUFFIXES or suffix in CODE_SUFFIXES:
        text = _read_text(path)
    else:
        text = _read_text(path)
    return RawDocument(
        doc_id=f"file::{path.stem}",
        title=title,
        text=text,
        source_type="code" if suffix in CODE_SUFFIXES else "document",
        path=str(path),
        metadata={"suffix": suffix, "bytes": path.stat().st_size},
    )


def load_documents(directory: Path | None = None) -> list[RawDocument]:
    directory = directory or (settings.data_dir / "documents")
    docs: list[RawDocument] = []
    if not directory.exists():
        return docs
    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.suffix.lower() not in {".json"}:
            try:
                doc = load_file(path)
                if doc.text.strip():
                    docs.append(doc)
            except Exception as exc:  # 单个文件解析失败不影响整体
                print(f"[ingest] 跳过 {path.name}: {exc}")
    return docs


def load_tickets(directory: Path | None = None) -> list[RawDocument]:
    directory = directory or (settings.data_dir / "tickets")
    tickets: list[RawDocument] = []
    if not directory.exists():
        return tickets
    for path in sorted(directory.glob("*.json")):
        try:
            payload: Any = json.loads(_read_text(path))
        except json.JSONDecodeError as exc:
            print(f"[ingest] 工单 JSON 解析失败 {path.name}: {exc}")
            continue
        items = payload if isinstance(payload, list) else payload.get("tickets", [])
        for item in items:
            if not isinstance(item, dict):
                continue
            ticket_id = str(item.get("id") or item.get("ticket_id") or path.stem)
            title = str(item.get("title") or ticket_id)
            lines = [f"工单编号：{ticket_id}", f"标题：{title}"]
            for key, value in item.items():
                if key in {"id", "ticket_id", "title"} or value in (None, ""):
                    continue
                lines.append(f"{key}：{json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value}")
            tickets.append(
                RawDocument(
                    doc_id=f"ticket::{ticket_id}",
                    title=title,
                    text="\n".join(lines),
                    source_type="ticket",
                    path=str(path),
                    metadata={"status": item.get("status", ""), "priority": item.get("priority", "")},
                )
            )
    return tickets


def load_code(directory: Path | None = None) -> list[RawDocument]:
    directory = directory or (settings.data_dir / "code")
    files: list[RawDocument] = []
    if not directory.exists():
        return files
    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.suffix.lower() in CODE_SUFFIXES | {".json"}:
            try:
                doc = load_file(path)
            except Exception:
                continue
            doc.doc_id = f"code::{path.relative_to(directory).as_posix()}"
            doc.source_type = "code"
            files.append(doc)
    return files


def load_all() -> tuple[list[RawDocument], list[RawDocument], list[RawDocument]]:
    docs = load_documents()
    tickets = load_tickets()
    code = load_code()
    return docs, tickets, code
