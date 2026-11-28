"""Agentic RAG 主流程：问题拆解 → 多轮工具检索 → 结果自检 → 带引用回答。"""
from __future__ import annotations

import json
import re
import time
from typing import Any

from app.config import settings
from app.retrieval.hybrid import HybridRetriever, retriever
from app.schemas import AgentAnswer, AgentStep, ScoredChunk, ToolResult
from app.agents.llm import LLMClient, decompose, evidence_coverage, extractive_answer, rephrase
from app.agents.tools import ToolRegistry, flatten_evidence

_PLAN_SYSTEM = (
    "You are a research planner. Break the user question into minimal independent sub-questions. "
    "Return ONLY a JSON array of strings, at most 5 items. Single-hop questions return one item."
)
_ANSWER_SYSTEM = (
    "You answer strictly from the provided evidence. Cite evidence ids like [1]. "
    "If evidence is insufficient, say so explicitly. Never invent facts."
)


class AgenticPipeline:
    def __init__(self, retriever: HybridRetriever, llm: LLMClient | None = None, tools: ToolRegistry | None = None):
        self.retriever = retriever
        self.llm = llm or LLMClient()
        self.tools = tools or ToolRegistry(retriever)

    # ------------------------------ 规划 ------------------------------
    def _plan(self, question: str, max_steps: int) -> list[str]:
        if not self.llm.enabled:
            return decompose(question, max_steps)
        try:
            message = self.llm.chat([
                {"role": "system", "content": _PLAN_SYSTEM},
                {"role": "user", "content": question},
            ])
            raw = message.get("content") or ""
            match = re.search(r"\[[\s\S]*?\]", raw)
            if match:
                parsed = json.loads(match.group())
                if isinstance(parsed, list) and parsed:
                    return [str(p) for p in parsed][:max_steps]
        except Exception as exc:
            print(f"[agent] LLM 规划失败，降级本地拆解: {exc}")
        return decompose(question, max_steps)

    # ---------------------------- 工具执行 ----------------------------
    def _call_tools(self, sub_question: str, llm_messages: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
        if llm_messages is not None and self.llm.enabled:
            try:
                message = self.llm.chat(llm_messages, tools=self.tools.schemas())
                calls = []
                for tool_call in message.get("tool_calls") or []:
                    func = tool_call.get("function", {})
                    try:
                        args = json.loads(func.get("arguments") or "{}")
                    except json.JSONDecodeError:
                        args = {}
                    calls.append({"name": func.get("name", ""), "arguments": args})
                if calls:
                    return calls[: settings.max_tool_calls_per_step]
            except Exception as exc:
                print(f"[agent] LLM Function Calling 失败，降级本地路由: {exc}")
        return self.tools.route_local(sub_question)

    # ---------------------------- 结果自检 ----------------------------
    def _self_check(self, sub_question: str, evidence: list[ScoredChunk]) -> tuple[bool, str]:
        if not evidence:
            return False, "没有检索到证据"
        coverage = max(evidence_coverage(sub_question, e.chunk.display) for e in evidence[:5])
        strength = self._strength(sub_question, evidence)
        if strength < settings.no_answer_coverage:
            return False, f"IDF 加权证据强度 {strength:.2f} 低于阈值，疑似无答案"
        if coverage < 0.12:
            return False, f"关键词覆盖率 {coverage:.2f} 偏低，疑似答非所问"
        return True, f"证据强度 {strength:.2f}，关键词覆盖率 {coverage:.2f}"

    def _strength(self, question: str, evidence: list[ScoredChunk]) -> float:
        """绝对证据强度：取前 5 条证据中最高的 IDF 加权覆盖率。"""
        if not evidence:
            return 0.0
        return max(
            self.retriever.bm25.weighted_coverage(question, e.chunk.display)
            for e in evidence[:5]
        )

    def _retry(self, sub_question: str) -> tuple[list[dict[str, Any]], list[ToolResult]]:
        rewritten = rephrase(sub_question)
        calls = [
            {"name": name, "arguments": {"query": rewritten, "top_k": 8}}
            for name in self.tools.names()
        ]
        results = [self.tools.call(call["name"], call["arguments"]) for call in calls]
        return calls, results

    # ---------------------------- 答案合成 ----------------------------
    def _synthesize(self, question: str, evidence: list[ScoredChunk], no_answer: bool) -> str:
        fallback = extractive_answer(question, evidence, no_answer)
        if not self.llm.enabled or no_answer or not evidence:
            return fallback
        context = "\n".join(
            f"[{i}] {e.chunk.title} / {e.chunk.heading}: {e.chunk.text[:600]}"
            for i, e in enumerate(evidence[:8], 1)
        )
        try:
            message = self.llm.chat([
                {"role": "system", "content": _ANSWER_SYSTEM},
                {"role": "user", "content": f"问题：{question}\n\n证据：\n{context}"},
            ])
            content = (message.get("content") or "").strip()
            return content or fallback
        except Exception as exc:
            print(f"[agent] LLM 答案合成失败，降级抽取式回答: {exc}")
            return fallback

    # ------------------------------ 主入口 ----------------------------
    def answer(self, question: str, max_steps: int | None = None) -> AgentAnswer:
        started = time.perf_counter()
        max_steps = max_steps or settings.max_agent_steps
        sub_questions = self._plan(question, max_steps)
        steps: list[AgentStep] = []
        all_evidence: list[ScoredChunk] = []
        coverages: list[float] = []
        strengths: list[float] = []

        for index, sub in enumerate(sub_questions, 1):
            messages: list[dict[str, Any]] | None = None
            if self.llm.enabled:
                messages = [
                    {"role": "system", "content": "Use the provided tools to gather evidence for the sub-question."},
                    {"role": "user", "content": sub},
                ]
            calls = self._call_tools(sub, messages)
            results = [self.tools.call(call["name"], call.get("arguments") or {}) for call in calls]
            evidence = flatten_evidence(results)
            passed, check_msg = self._self_check(sub, evidence)

            if not passed:
                retry_calls, retry_results = self._retry(sub)
                calls.extend(retry_calls)
                results.extend(retry_results)
                retry_evidence = flatten_evidence(retry_results)
                if len(retry_evidence) > len(evidence):
                    evidence = retry_evidence
                passed, retry_msg = self._self_check(sub, evidence)
                check_msg = f"{check_msg}；改写重试：{retry_msg}"

            steps.append(AgentStep(
                step=index,
                sub_question=sub,
                tool_calls=calls,
                tool_results=results,
                self_check=check_msg,
                passed=passed,
            ))
            all_evidence.extend(evidence)
            if evidence:
                coverages.append(max(evidence_coverage(sub, e.chunk.display) for e in evidence[:5]))
                strengths.append(self._strength(sub, evidence))

        # 去重并按最终分数排序
        seen: set[str] = set()
        merged: list[ScoredChunk] = []
        for ev in sorted(all_evidence, key=lambda e: e.score, reverse=True):
            if ev.chunk.chunk_id in seen:
                continue
            seen.add(ev.chunk.chunk_id)
            merged.append(ev)

        best_strength = max(strengths) if strengths else 0.0
        coverage = sum(coverages) / len(coverages) if coverages else 0.0
        passed_ratio = sum(1 for s in steps if s.passed) / max(1, len(steps))
        no_answer = (
            not merged
            or best_strength < settings.no_answer_coverage
            or passed_ratio < 0.5
        )
        confidence = min(0.99, 0.6 * best_strength + 0.4 * coverage) if not no_answer else 0.0
        answer = self._synthesize(question, merged, no_answer)
        citations = [
            {
                "index": i,
                "chunk_id": ev.chunk.chunk_id,
                "doc_id": ev.chunk.doc_id,
                "title": ev.chunk.title,
                "heading": ev.chunk.heading,
                "source_type": ev.chunk.source_type,
                "path": ev.chunk.path,
                "score": round(ev.score, 4),
            }
            for i, ev in enumerate(merged[:8], 1)
        ]
        return AgentAnswer(
            question=question,
            answer=answer,
            no_answer=no_answer,
            confidence=confidence,
            steps=steps,
            citations=citations,
            elapsed_ms=(time.perf_counter() - started) * 1000,
        )


pipeline = AgenticPipeline(retriever)
