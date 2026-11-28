"""LLM 适配层：启用时走 OpenAI 兼容 Function Calling；未启用时用本地确定性策略。"""
from __future__ import annotations

import re
from typing import Any

import httpx

from app.config import settings


class LLMClient:
    def __init__(self) -> None:
        self.enabled = bool(settings.use_llm and settings.llm_api_key)
        self._client = httpx.Client(timeout=settings.llm_timeout) if self.enabled else None

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        if not self.enabled or self._client is None:
            raise RuntimeError("LLM 未启用：设置 USE_LLM=true 与 LLM_API_KEY 后可用")
        payload: dict[str, Any] = {
            "model": settings.llm_model,
            "messages": messages,
            "temperature": 0.1,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        response = self._client.post(f"{settings.llm_base_url.rstrip('/')}/chat/completions", json=payload)
        response.raise_for_status()
        data = response.json()
        return data["choices"][0]["message"]

    def close(self) -> None:
        if self._client is not None:
            self._client.close()


_SPLIT_RE = re.compile(r"[；;]|同时|并且|另外|此外|以及|分别是?")
_NOISE_RE = re.compile(r"^(请问|帮我|麻烦|请)|(吗|呢|啊|吧)$")


def decompose(question: str, max_steps: int = 6) -> list[str]:
    """本地问题拆解：按并列/追问标记切分，单跳问题保持一步。"""
    parts = [p.strip() for p in _SPLIT_RE.split(question) if p.strip()]
    if len(parts) < 2:
        parts = [p.strip() for p in re.split(r"[?？]", question) if len(p.strip()) >= 4]
    cleaned: list[str] = []
    for part in parts:
        part = _NOISE_RE.sub("", part).strip(" 。,.?？，；;：:")
        if len(part) >= 4 and part not in cleaned:
            cleaned.append(part)
    return (cleaned or [question])[:max_steps]


def rephrase(question: str) -> str:
    """自检失败后的改写：去掉口语词与问句后缀，突出实体与关键约束。"""
    text = re.sub(r"请问|帮我|麻烦|一下|到底|究竟|能告诉我", "", question)
    text = re.sub(r"是什么|有哪些|怎么样|如何|为什么|多少|呢|吗|？|\?", " ", text)
    text = re.sub(r"\s+", " ", text).strip(" ，,。.")
    return text if len(text) >= 4 else question


def evidence_coverage(question: str, evidence_text: str) -> float:
    """问题关键词在证据中的覆盖率（用于无答案判定与自检）。"""
    from app.retrieval.tokenizer import tokenize

    q_tokens = {t for t in tokenize(question) if len(t) > 1}
    if not q_tokens:
        return 0.0
    e_tokens = set(tokenize(evidence_text))
    return len(q_tokens & e_tokens) / len(q_tokens)


def extractive_answer(question: str, evidence: list[Any], no_answer: bool) -> str:
    """无 LLM 时的抽取式回答：保留原文证据与引用编号，不做生成式发挥。"""
    if no_answer or not evidence:
        return f"未在知识库中找到与「{question}」相关的可靠依据，建议补充更具体的关键词或人工确认。"
    lines: list[str] = []
    for idx, item in enumerate(evidence[:5], 1):
        text = re.sub(r"\s+", " ", item.chunk.text).strip()
        if len(text) > 220:
            text = text[:220] + "…"
        source = item.chunk.title or item.chunk.path or item.chunk.doc_id
        lines.append(f"[{idx}] {text}（来源：{source}）")
    header = f"根据 {min(len(evidence), 5)} 条检索依据，回答「{question}」："
    return header + "\n" + "\n".join(lines)
