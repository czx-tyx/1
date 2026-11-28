"""双路召回 + RRF 融合 + 重排的统一检索入口。"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from app.config import settings
from app.schemas import Chunk, ScoredChunk, SourceType
from app.retrieval.bm25 import BM25Index
from app.retrieval.vector import VectorIndex
from app.retrieval.rerank import build_reranker


@dataclass(slots=True)
class HybridRetriever:
    bm25: BM25Index = field(default_factory=lambda: BM25Index(settings.bm25_k1, settings.bm25_b))
    vector: VectorIndex = field(default_factory=VectorIndex)
    reranker: Any = field(default_factory=build_reranker)
    chunks: list[Chunk] = field(default_factory=list)
    built_at: float = 0.0
    build_ms: float = 0.0

    @property
    def indexed(self) -> bool:
        return bool(self.chunks)

    @property
    def size(self) -> int:
        return len(self.chunks)

    def fit(self, chunks: list[Chunk]) -> "HybridRetriever":
        started = time.perf_counter()
        self.chunks = chunks
        self.bm25.fit(chunks).set_types([c.source_type for c in chunks])
        self.vector.fit(chunks)
        self.reranker = build_reranker()
        self.built_at = time.time()
        self.build_ms = (time.perf_counter() - started) * 1000
        return self

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        use_rerank: bool = True,
        source_type: SourceType | None = None,
        use_bm25: bool = True,
        use_vector: bool = True,
    ) -> list[ScoredChunk]:
        """返回已按最终分数降序排列的候选块。

        use_bm25 / use_vector 用于评测里的消融实验，正常问答保持双路开启。
        """
        if not self.indexed:
            return []
        top_k = top_k or settings.top_k
        candidate_k = max(top_k * 3, settings.candidate_k)
        allowed: set[int] | None = None
        if source_type is not None:
            allowed = {i for i, c in enumerate(self.chunks) if c.source_type == source_type}
            if not allowed:
                return []

        lists: list[list[tuple[int, float]]] = []
        raw_bm25: dict[int, float] = {}
        raw_vector: dict[int, float] = {}
        if use_bm25:
            bm25_hits = self.bm25.search(query, candidate_k, source_type, allowed)
            raw_bm25 = dict(bm25_hits)
            lists.append(bm25_hits)
        if use_vector:
            vec_hits = self.vector.search(query, candidate_k, source_type, allowed)
            raw_vector = dict(vec_hits)
            lists.append(vec_hits)
        if not lists:
            return []

        # Reciprocal Rank Fusion：对排名而非分数融合，避免两路分数量纲差异。
        fused: dict[int, float] = {}
        for hits in lists:
            for rank, (idx, _) in enumerate(hits, 1):
                fused[idx] = fused.get(idx, 0.0) + 1.0 / (settings.rrf_k + rank)

        pool_k = candidate_k if use_rerank else top_k
        pool = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[:pool_k]
        candidates = [
            ScoredChunk(
                chunk=self.chunks[idx],
                score=rrf,
                bm25_score=raw_bm25.get(idx, 0.0),
                vector_score=raw_vector.get(idx, 0.0),
                rrf_score=rrf,
            )
            for idx, rrf in pool
        ]
        if use_rerank:
            return self.reranker.rerank(query, candidates, top_k)
        for rank, c in enumerate(candidates, 1):
            c.rank = rank
        return candidates

    def stats(self) -> dict[str, Any]:
        return {
            "indexed": self.indexed,
            "chunks": self.size,
            "bm25_docs": self.bm25.size,
            "vector": self.vector.stats(),
            "reranker": self.reranker.stats() if hasattr(self.reranker, "stats") else str(self.reranker),
            "build_ms": round(self.build_ms, 2),
            "rrf_k": settings.rrf_k,
            "source_types": sorted({c.source_type for c in self.chunks}),
        }


retriever = HybridRetriever()
