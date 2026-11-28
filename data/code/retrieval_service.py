"""检索服务示意代码：双路召回 + RRF 融合 + 重排。"""
from dataclasses import dataclass


@dataclass
class RetrievalConfig:
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    rrf_k: int = 60
    candidate_k: int = 30
    top_k: int = 5
    use_cross_encoder: bool = False


def rrf_fuse(rank_lists: list[list[str]], k: int = 60) -> dict[str, float]:
    fused: dict[str, float] = {}
    for ranks in rank_lists:
        for rank, doc_id in enumerate(ranks, 1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + rank)
    return fused


class RetrievalService:
    def __init__(self, config: RetrievalConfig):
        self.config = config

    def search(self, query: str) -> list[str]:
        bm25_hits = self.bm25_search(query, self.config.candidate_k)
        vector_hits = self.vector_search(query, self.config.candidate_k)
        fused = rrf_fuse([bm25_hits, vector_hits], self.config.rrf_k)
        ranked = sorted(fused, key=fused.get, reverse=True)[: self.config.candidate_k]
        return self.rerank(query, ranked)[: self.config.top_k]

    def bm25_search(self, query: str, top_k: int) -> list[str]:
        raise NotImplementedError

    def vector_search(self, query: str, top_k: int) -> list[str]:
        raise NotImplementedError

    def rerank(self, query: str, candidates: list[str]) -> list[str]:
        return candidates
