"""FastAPI 服务入口。"""
from __future__ import annotations

import json
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

from app import __version__
from app.config import settings
from app.agents.pipeline import AgenticPipeline, pipeline
from app.agents.tools import ToolRegistry
from app.evaluation.runner import EvaluationRunner
from app.ingestion.chunking import chunk_all
from app.ingestion.loaders import load_all
from app.retrieval.hybrid import retriever
from app.schemas import (
    AskRequest, AskResponse, EvaluateRequest, HealthResponse,
    IngestResponse, SearchRequest, SearchResponse,
)

START_TIME = time.time()
INDEX_INFO: dict = {}
agent = pipeline

PAGE = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>智能研发知识库与多智能体问答平台</title>
<style>body{font-family:system-ui;margin:40px auto;max-width:900px;color:#1f2937}
h1{font-size:24px}textarea,input{width:100%;box-sizing:border-box;padding:10px;margin:8px 0}
button{padding:10px 18px;cursor:pointer}pre{background:#f3f4f6;padding:14px;overflow:auto;border-radius:8px}
small{color:#6b7280}</style></head><body>
<h1>智能研发知识库与多智能体问答平台</h1>
<small>BM25 + 向量双路召回 / RRF 融合 / 重排 / Agentic RAG / 46 项自动评测</small>
<h3>问答</h3><textarea id="q" rows="3">混合检索架构设计里的 RRF 融合是怎么做的</textarea>
<button onclick="ask()">提问</button><pre id="out"></pre>
<h3>检索</h3><input id="s" value="页面卡顿 同义改写 召回"><button onclick="search()">检索</button><pre id="sout"></pre>
<script>
async function ask(){const q=document.getElementById('q').value;const r=await fetch('/ask',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question:q})});document.getElementById('out').textContent=JSON.stringify(await r.json(),null,2)}
async function search(){const q=document.getElementById('s').value;const r=await fetch('/search',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({query:q,top_k:5})});document.getElementById('sout').textContent=JSON.stringify(await r.json(),null,2)}
</script></body></html>"""


def build_index() -> dict:
    docs, tickets, code = load_all()
    chunks = chunk_all(docs + tickets + code)
    retriever.fit(chunks)
    info = retriever.stats()
    info.update({"documents": len(docs), "tickets": len(tickets), "code_files": len(code)})
    return info


@asynccontextmanager
async def lifespan(_: FastAPI):
    global INDEX_INFO
    INDEX_INFO = build_index()
    print(f"[startup] 索引就绪：{INDEX_INFO['chunks']} 个切分块")
    yield


app = FastAPI(title="智能研发知识库与多智能体问答平台", version=__version__, lifespan=lifespan)


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    return PAGE


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok" if retriever.indexed else "degraded",
        version=__version__,
        indexed=retriever.indexed,
        chunks=retriever.size,
        uptime_s=round(time.time() - START_TIME, 2),
    )


@app.get("/stats")
def stats() -> dict:
    return {**INDEX_INFO, "uptime_s": round(time.time() - START_TIME, 2), "data_dir": str(settings.data_dir)}


@app.post("/ingest", response_model=IngestResponse)
def ingest() -> IngestResponse:
    started = time.perf_counter()
    info = build_index()
    global INDEX_INFO
    INDEX_INFO = info
    return IngestResponse(
        documents=info["documents"], chunks=info["chunks"],
        tickets=info["tickets"], code_files=info["code_files"],
        elapsed_ms=(time.perf_counter() - started) * 1000,
    )


@app.post("/search", response_model=SearchResponse)
def search(req: SearchRequest) -> SearchResponse:
    started = time.perf_counter()
    hits = retriever.retrieve(
        req.query, top_k=req.top_k, use_rerank=req.use_rerank, source_type=req.source_type
    )
    return SearchResponse(
        query=req.query,
        results=[h.to_dict() for h in hits],
        latency_ms=(time.perf_counter() - started) * 1000,
        rerank_used=req.use_rerank,
    )


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    answer = agent.answer(req.question, max_steps=req.max_steps)
    return AskResponse(
        answer=answer.answer, no_answer=answer.no_answer, confidence=answer.confidence,
        citations=answer.citations, steps=[s.to_dict() for s in answer.steps],
        elapsed_ms=answer.elapsed_ms,
    )


@app.post("/evaluate")
def evaluate(req: EvaluateRequest) -> dict:
    if not retriever.indexed:
        raise HTTPException(status_code=503, detail="索引尚未构建")
    runner = EvaluationRunner(retriever, AgenticPipeline(retriever))
    report = runner.evaluate(limit=req.limit, with_ablations=req.with_ablations, baseline_path=req.baseline)
    return report


@app.get("/evaluation/latest")
def latest_evaluation() -> dict:
    path = settings.output_dir / "eval_report_latest.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="尚无评测报告，请先调用 /evaluate")
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/tools")
def tools() -> list[dict]:
    return ToolRegistry(retriever).schemas()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="0.0.0.0", port=8000)
