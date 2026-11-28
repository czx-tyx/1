"""Okapi BM25 精确召回路（稀疏关键词）。"""
from __future__ import annotations

import heapq
import math
from collections import Counter
from dataclasses import dataclass, field

from app.schemas import Chunk, SourceType
from app.retrieval.tokenizer import tokenize


@dataclass(slots=True)
class BM25Index:
    k1: float = 1.5
    b: float = 0.75
    doc_tokens: list[dict[str, int]] = field(default_factory=list)
    doc_len: list[int] = field(default_factory=list)
    postings: dict[str, list[tuple[int, int]]] = field(default_factory=dict)
    avgdl: float = 0.0

    @property
    def size(self) -> int:
        return len(self.doc_tokens)

    def fit(self, chunks: list[Chunk]) -> "BM25Index":
        self.doc_tokens = []
        self.doc_len = []
        self.postings = {}
        for idx, chunk in enumerate(chunks):
            tf = Counter(tokenize(chunk.display))
            self.doc_tokens.append(dict(tf))
            self.doc_len.append(sum(tf.values()))
            for token, freq in tf.items():
                self.postings.setdefault(token, []).append((idx, freq))
        self.avgdl = (sum(self.doc_len) / len(self.doc_len)) if self.doc_len else 0.0
        return self

    def idf(self, token: str) -> float:
        """词项逆文档频率；未登录词按最高稀有度处理。"""
        plist = self.postings.get(token)
        if not plist:
            return max(0.01, 1.0 + math.log((len(self.doc_tokens) + 0.5) / 0.5))
        n = max(1, len(self.doc_tokens))
        return max(0.01, 1.0 + math.log((n - len(plist) + 0.5) / (len(plist) + 0.5)))

    def weighted_coverage(self, query: str, text: str) -> float:
        """IDF 加权的查询词覆盖率：稀有词命中才有价值，常见虚词权重低。

        这是拒答判定的绝对证据强度，不随候选池内的相对排名变化。
        """
        q_tokens = set(tokenize(query))
        if not q_tokens:
            return 0.0
        doc_tokens = set(tokenize(text))
        weights = {token: self.idf(token) for token in q_tokens}
        total = sum(weights.values()) or 1.0
        return sum(w for token, w in weights.items() if token in doc_tokens) / total

    def search(
        self,
        query: str,
        top_k: int = 30,
        source_type: SourceType | None = None,
        allowed_ids: set[int] | None = None,
    ) -> list[tuple[int, float]]:
        if not self.doc_tokens:
            return []
        q_tokens = set(tokenize(query))
        if not q_tokens:
            return []
        n = len(self.doc_tokens)
        scores: dict[int, float] = {}
        for token in q_tokens:
            plist = self.postings.get(token)
            if not plist:
                continue
            idf = max(0.01, 1.0 + math.log((n - len(plist) + 0.5) / (len(plist) + 0.5)))
            for idx, tf in plist:
                if allowed_ids is not None and idx not in allowed_ids:
                    continue
                dl = self.doc_len[idx] or 1
                denom = tf + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1))
                scores[idx] = scores.get(idx, 0.0) + idf * (tf * (self.k1 + 1)) / denom
        if source_type is not None:
            scores = {idx: s for idx, s in scores.items() if self._types and self._types[idx] == source_type}
        return heapq.nlargest(top_k, scores.items(), key=lambda kv: kv[1])

    # source_type 过滤需要类型数组；由 HybridRetriever 注入，避免把 Chunk 全量塞进索引。
    _types: list[SourceType] = field(default_factory=list)

    def set_types(self, types: list[SourceType]) -> "BM25Index":
        self._types = types
        return self
