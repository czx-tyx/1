"""内部数据结构与 API 契约。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, Field

SourceType = Literal["document", "ticket", "code"]


# ----------------------------- 内部数据 -----------------------------
@dataclass(slots=True)
class RawDocument:
    doc_id: str
    title: str
    text: str
    source_type: SourceType
    path: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    text: str
    source_type: SourceType
    heading: str = ""
    path: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def display(self) -> str:
        head = f"[{self.title}" + (f" / {self.heading}" if self.heading else "") + "]"
        return f"{head} {self.text}"


@dataclass(slots=True)
class ScoredChunk:
    chunk: Chunk
    score: float
    bm25_score: float = 0.0
    vector_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: float = 0.0
    rank: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk.chunk_id,
            "doc_id": self.chunk.doc_id,
            "title": self.chunk.title,
            "heading": self.chunk.heading,
            "source_type": self.chunk.source_type,
            "path": self.chunk.path,
            "text": self.chunk.text,
            "score": round(self.score, 4),
            "bm25_score": round(self.bm25_score, 4),
            "vector_score": round(self.vector_score, 4),
            "rrf_score": round(self.rrf_score, 4),
            "rerank_score": round(self.rerank_score, 4),
        }


@dataclass(slots=True)
class ToolResult:
    tool: str
    query: str
    ok: bool
    evidence: list[ScoredChunk] = field(default_factory=list)
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool": self.tool,
            "query": self.query,
            "ok": self.ok,
            "message": self.message,
            "evidence": [e.to_dict() for e in self.evidence],
        }


@dataclass(slots=True)
class AgentStep:
    step: int
    sub_question: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    tool_results: list[ToolResult] = field(default_factory=list)
    self_check: str = ""
    passed: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "sub_question": self.sub_question,
            "tool_calls": self.tool_calls,
            "tool_results": [r.to_dict() for r in self.tool_results],
            "self_check": self.self_check,
            "passed": self.passed,
        }


@dataclass(slots=True)
class AgentAnswer:
    question: str
    answer: str
    no_answer: bool
    confidence: float
    steps: list[AgentStep] = field(default_factory=list)
    citations: list[dict[str, Any]] = field(default_factory=list)
    elapsed_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.answer,
            "no_answer": self.no_answer,
            "confidence": round(self.confidence, 4),
            "steps": [s.to_dict() for s in self.steps],
            "citations": self.citations,
            "elapsed_ms": round(self.elapsed_ms, 2),
        }


# ----------------------------- API -----------------------------
class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, description="检索问题")
    top_k: int = Field(default=5, ge=1, le=50)
    use_rerank: bool = True
    source_type: SourceType | None = None


class SearchResponse(BaseModel):
    query: str
    results: list[dict[str, Any]]
    latency_ms: float
    rerank_used: bool


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    max_steps: int = Field(default=6, ge=1, le=12)


class AskResponse(BaseModel):
    answer: str
    no_answer: bool
    confidence: float
    citations: list[dict[str, Any]]
    steps: list[dict[str, Any]]
    elapsed_ms: float


class IngestResponse(BaseModel):
    documents: int
    chunks: int
    tickets: int
    code_files: int
    elapsed_ms: float


class EvaluateRequest(BaseModel):
    limit: int = Field(default=0, ge=0, description="0 表示全量评测集")
    with_ablations: bool = True
    baseline: str | None = Field(default=None, description="基线报告路径，用于回归对比")


class HealthResponse(BaseModel):
    status: str
    version: str
    indexed: bool
    chunks: int
    uptime_s: float
