"""公共启动逻辑：解析语料 → 切分 → 构建混合索引。"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.ingestion.loaders import load_all  # noqa: E402
from app.ingestion.chunking import chunk_all  # noqa: E402
from app.retrieval.hybrid import retriever  # noqa: E402


def build_index(verbose: bool = True) -> dict:
    docs, tickets, code = load_all()
    raw = docs + tickets + code
    chunks = chunk_all(raw)
    retriever.fit(chunks)
    stats = retriever.stats()
    stats.update({
        "documents": len(docs),
        "tickets": len(tickets),
        "code_files": len(code),
    })
    if verbose:
        print(
            f"[index] 文档 {len(docs)} / 工单 {len(tickets)} / 代码 {len(code)}，"
            f"切分块 {len(chunks)}，构建耗时 {stats['build_ms']}ms"
        )
    return stats


if __name__ == "__main__":
    import json

    print(json.dumps(build_index(), ensure_ascii=False, indent=2))
