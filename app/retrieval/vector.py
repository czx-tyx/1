"""向量召回路：默认离线 TF-IDF 稀疏向量（L2 归一 + 同义词扩展），
可选切换到 sentence-transformers 真正的稠密语义向量。

两条路共用同一个接口，切换只由配置决定，检索融合层无需改动。
"""
from __future__ import annotations

import heapq
import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from app.config import settings
from app.schemas import Chunk, SourceType
from app.retrieval.tokenizer import expand_query


@dataclass(slots=True)
class VectorIndex:
    mode: str = "tfidf"  # tfidf | sentence-transformers
    vocab: dict[str, int] = field(default_factory=dict)
    idf: np.ndarray | None = None
    doc_vecs: list[dict[int, float]] = field(default_factory=list)
    dense_vecs: np.ndarray | None = None
    _types: list[SourceType] = field(default_factory=list)
    _model: Any = None

    @property
    def size(self) -> int:
        return len(self.doc_vecs)

    def fit(self, chunks: list[Chunk], force_mode: str | None = None) -> "VectorIndex":
        self.mode = force_mode or ("sentence-transformers" if settings.use_sentence_transformers else "tfidf")
        self._types = [c.source_type for c in chunks]
        if self.mode == "sentence-transformers":
            self._fit_dense(chunks)
        else:
            self._fit_sparse(chunks)
        return self

    # -------------------------- 稀疏 TF-IDF --------------------------
    def _fit_sparse(self, chunks: list[Chunk]) -> None:
        tokenized: list[Counter[str]] = []
        df: Counter[str] = Counter()
        vocab: dict[str, int] = {}
        for chunk in chunks:
            tf = Counter(expand_query(chunk.display))
            tokenized.append(tf)
            for token in tf:
                df[token] += 1
                if token not in vocab:
                    vocab[token] = len(vocab)
        self.vocab = vocab
        n = max(1, len(chunks))
        self.idf = np.array(
            [math.log(1.0 + n / (1.0 + df.get(token, 0))) for token in vocab], dtype=np.float32
        )
        self.doc_vecs = []
        for tf in tokenized:
            vec = {self.vocab[t]: (1.0 + math.log(c)) * float(self.idf[self.vocab[t]])
                   for t, c in tf.items() if t in self.vocab}
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            self.doc_vecs.append({k: v / norm for k, v in vec.items()})
        self.dense_vecs = None
        self._model = None

    def _sparse_query(self, query: str) -> dict[int, float]:
        if self.idf is None:
            return {}
        tf = Counter(expand_query(query))
        vec = {self.vocab[t]: (1.0 + math.log(c)) * float(self.idf[self.vocab[t]])
               for t, c in tf.items() if t in self.vocab}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {k: v / norm for k, v in vec.items()}

    # ---------------------- 可选稠密语义向量 --------------------------
    def _fit_dense(self, chunks: list[Chunk]) -> None:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
        except ImportError as exc:  # pragma: no cover - 依赖可选
            raise RuntimeError(
                "已开启 USE_SENTENCE_TRANSFORMERS，请先 pip install -r requirements-llm.txt"
            ) from exc
        self._model = SentenceTransformer(settings.sentence_transformer_model)
        texts = [c.display for c in chunks] or [""]
        vecs = self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        self.dense_vecs = np.asarray(vecs, dtype=np.float32)
        self.doc_vecs = []
        self.vocab = {}
        self.idf = None

    def _dense_query(self, query: str) -> np.ndarray:
        vec = self._model.encode([query], normalize_embeddings=True, show_progress_bar=False)  # type: ignore[union-attr]
        return np.asarray(vec, dtype=np.float32)[0]

    # ------------------------------ 检索 ------------------------------
    def search(
        self,
        query: str,
        top_k: int = 30,
        source_type: SourceType | None = None,
        allowed_ids: set[int] | None = None,
    ) -> list[tuple[int, float]]:
        if not self.size:
            return []
        if self.mode == "sentence-transformers":
            return self._search_dense(query, top_k, source_type, allowed_ids)
        q_vec = self._sparse_query(query)
        if not q_vec:
            return []
        scores: dict[int, float] = {}
        for idx, doc in enumerate(self.doc_vecs):
            if allowed_ids is not None and idx not in allowed_ids:
                continue
            if source_type is not None and self._types and self._types[idx] != source_type:
                continue
            small, big = (q_vec, doc) if len(q_vec) <= len(doc) else (doc, q_vec)
            sim = sum(v * big.get(k, 0.0) for k, v in small.items())
            if sim > 0:
                scores[idx] = sim
        return heapq.nlargest(top_k, scores.items(), key=lambda kv: kv[1])

    def _search_dense(self, query, top_k, source_type, allowed_ids) -> list[tuple[int, float]]:
        assert self.dense_vecs is not None
        q = self._dense_query(query)
        sims = self.dense_vecs @ q
        pairs = []
        for idx, sim in enumerate(sims):
            if allowed_ids is not None and idx not in allowed_ids:
                continue
            if source_type is not None and self._types and self._types[idx] != source_type:
                continue
            if float(sim) > 0:
                pairs.append((idx, float(sim)))
        return heapq.nlargest(top_k, pairs, key=lambda kv: kv[1])

    def stats(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "vectors": self.size,
            "vocab_size": len(self.vocab),
            "dim": int(self.dense_vecs.shape[1]) if self.dense_vecs is not None else len(self.vocab),
        }
