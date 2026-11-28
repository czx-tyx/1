"""核心链路回归测试。"""
from __future__ import annotations

import pytest

from app.agents.pipeline import AgenticPipeline
from app.evaluation.metrics import METRIC_SPECS
from app.retrieval.hybrid import retriever
from app.retrieval.tokenizer import tokenize, expand_query
from scripts.bootstrap import build_index


@pytest.fixture(scope="module", autouse=True)
def index():
    build_index(verbose=False)


def test_tokenizer_chinese_bigrams():
    tokens = tokenize("页面卡顿")
    assert "页面" in tokens and "面卡" in tokens and "卡顿" in tokens


def test_synonym_expansion():
    expanded = expand_query("页面卡顿")
    assert "延迟" in expanded or "响应" in expanded


def test_bm25_and_vector_both_hit():
    hits = retriever.retrieve("RRF 融合 重排模型", top_k=5)
    assert hits
    assert any(h.bm25_score > 0 for h in hits)
    assert any(h.vector_score > 0 for h in hits)


def test_rerank_scores_sorted():
    hits = retriever.retrieve("无答案拒答阈值", top_k=5, use_rerank=True)
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)


def test_agent_answer_with_citations():
    result = AgenticPipeline(retriever).answer("混合检索架构设计里 RRF 融合是怎么做的")
    assert result.answer
    assert result.citations
    assert not result.no_answer


def test_agent_no_answer():
    result = AgenticPipeline(retriever).answer("量子色动力学在知识库里的部署方案是什么")
    assert result.no_answer


def test_metric_count():
    assert len(METRIC_SPECS) == 46
    assert len({spec[0] for spec in METRIC_SPECS}) == 46


def test_api_health():
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"
