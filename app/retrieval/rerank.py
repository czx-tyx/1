"""重排层：默认离线多特征重排，可选交叉编码器 cross-encoder 精排。"""
from __future__ import annotations

from typing import Any

from app.config import settings
from app.schemas import ScoredChunk
from app.retrieval.tokenizer import tokenize


def _minmax(values: list[float]) -> list[float]:
    if not values:
        return []
    lo, hi = min(values), max(values)
    if hi - lo < 1e-9:
        return [1.0] * len(values)
    return [(v - lo) / (hi - lo) for v in values]


class FeatureReranker:
    """无需 GPU 的确定性重排器：融合排名、两路原始分、词覆盖与结构特征。"""

    name = "feature-reranker"

    def __init__(self, weights: tuple[float, float, float, float, float] | None = None):
        self.weights = weights or settings.rerank_weights
        total = sum(self.weights) or 1.0
        self.weights = tuple(w / total for w in self.weights)

    def rerank(self, query: str, candidates: list[ScoredChunk], top_k: int) -> list[ScoredChunk]:
        if not candidates:
            return []
        q_tokens = set(tokenize(query))
        rrf = _minmax([c.rrf_score for c in candidates])
        bm25 = _minmax([c.bm25_score for c in candidates])
        vec = _minmax([c.vector_score for c in candidates])
        coverage: list[float] = []
        structural: list[float] = []
        low_q = query.lower()
        for c in candidates:
            text = c.chunk.display.lower()
            tokens = set(tokenize(text))
            coverage.append(len(q_tokens & tokens) / max(1, len(q_tokens)))
            score = 0.0
            if low_q and low_q in text:
                score += 0.5
            if c.chunk.title and c.chunk.title.lower() in text:
                score += 0.2
            if c.chunk.heading and c.chunk.heading.lower() in low_q:
                score += 0.3
            structural.append(min(1.0, score))
        for i, c in enumerate(candidates):
            features = (rrf[i], bm25[i], vec[i], coverage[i], structural[i])
            c.rerank_score = sum(w * f for w, f in zip(self.weights, features))
            c.score = c.rerank_score
        ranked = sorted(candidates, key=lambda c: c.rerank_score, reverse=True)[:top_k]
        for rank, c in enumerate(ranked, 1):
            c.rank = rank
        return ranked

    def stats(self) -> dict[str, Any]:
        return {"name": self.name, "weights": list(self.weights)}


class CrossEncoderReranker:
    """可选：使用 bge-reranker 等交叉编码器对 query-chunk pair 精排。"""

    name = "cross-encoder"

    def __init__(self, model_name: str | None = None):
        from sentence_transformers import CrossEncoder  # type: ignore

        self._model = CrossEncoder(model_name or settings.cross_encoder_model)

    def rerank(self, query: str, candidates: list[ScoredChunk], top_k: int) -> list[ScoredChunk]:
        if not candidates:
            return []
        pairs = [(query, c.chunk.display) for c in candidates]
        scores = self._model.predict(pairs)
        for c, s in zip(candidates, scores):
            c.rerank_score = float(s)
            c.score = c.rerank_score
        ranked = sorted(candidates, key=lambda c: c.rerank_score, reverse=True)[:top_k]
        for rank, c in enumerate(ranked, 1):
            c.rank = rank
        return ranked

    def stats(self) -> dict[str, Any]:
        return {"name": self.name, "model": settings.cross_encoder_model}


def build_reranker():
    if settings.use_cross_encoder:
        try:
            return CrossEncoderReranker()
        except Exception as exc:  # pragma: no cover - 依赖可选
            print(f"[rerank] 交叉编码器不可用，降级为特征重排: {exc}")
    return FeatureReranker()
