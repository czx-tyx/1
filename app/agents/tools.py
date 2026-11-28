"""Function Calling 工具集：代码库检索、工单检索、文档检索。"""
from __future__ import annotations

from typing import Any, Callable

from app.config import settings
from app.retrieval.hybrid import HybridRetriever
from app.schemas import ScoredChunk, SourceType, ToolResult

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_documents",
            "description": "检索研发文档、设计说明、规范、FAQ 等知识库文档。用于回答概念、流程、方案类问题。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "检索关键词或子问题"},
                    "top_k": {"type": "integer", "description": "返回条数，默认 5", "default": 5},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_tickets",
            "description": "检索历史工单/缺陷记录。用于查某类故障是否出现过、处理结论、责任人或状态。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "检索关键词或子问题"},
                    "top_k": {"type": "integer", "description": "返回条数，默认 5", "default": 5},
                    "status": {"type": "string", "description": "可选状态过滤，如 已解决 / 处理中"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_codebase",
            "description": "检索代码库与配置文件。用于查函数实现、参数配置、部署脚本或错误码。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "检索关键词、函数名或配置名"},
                    "top_k": {"type": "integer", "description": "返回条数，默认 5", "default": 5},
                },
                "required": ["query"],
            },
        },
    },
]


class ToolRegistry:
    """把三个业务工具统一注册为可调用函数，并生成 OpenAI 兼容的 schema。"""

    def __init__(self, retriever: HybridRetriever):
        self.retriever = retriever
        self._handlers: dict[str, Callable[..., ToolResult]] = {
            "search_documents": self._search_documents,
            "search_tickets": self._search_tickets,
            "search_codebase": self._search_codebase,
        }

    def names(self) -> list[str]:
        return list(self._handlers)

    def schemas(self) -> list[dict[str, Any]]:
        return TOOL_SCHEMAS

    def _run(self, query: str, source_type: SourceType, top_k: int, status: str | None = None) -> ToolResult:
        top_k = max(1, min(int(top_k or 5), 20))
        evidence = self.retriever.retrieve(query, top_k=top_k, source_type=source_type)
        if status:
            evidence = [e for e in evidence if str(e.chunk.metadata.get("status", "")) == status]
        tool_names: dict[SourceType, str] = {
            "document": "search_documents", "ticket": "search_tickets", "code": "search_codebase"
        }
        if not evidence:
            return ToolResult(
                tool=tool_names[source_type],
                query=query,
                ok=False,
                message=f"未在{source_type}类数据源中找到与「{query}」相关的证据。",
            )
        top = evidence[0]
        return ToolResult(
            tool=tool_names[source_type],
            query=query,
            ok=True,
            evidence=evidence,
            message=f"命中 {len(evidence)} 条，最高分 {top.score:.3f}",
        )

    def _search_documents(self, query: str, top_k: int = 5, **_: Any) -> ToolResult:
        return self._run(query, "document", top_k)

    def _search_tickets(self, query: str, top_k: int = 5, status: str | None = None, **_: Any) -> ToolResult:
        return self._run(query, "ticket", top_k, status)

    def _search_codebase(self, query: str, top_k: int = 5, **_: Any) -> ToolResult:
        return self._run(query, "code", top_k)

    def call(self, name: str, arguments: dict[str, Any] | None = None) -> ToolResult:
        handler = self._handlers.get(name)
        if handler is None:
            return ToolResult(tool=name, query="", ok=False, message=f"未知工具：{name}")
        args = arguments or {}
        try:
            return handler(**args)
        except Exception as exc:  # 工具异常不能拖垮整个 Agent
            return ToolResult(tool=name, query=str(args.get("query", "")), ok=False, message=f"工具执行失败：{exc}")

    def route_local(self, question: str, top_k: int = 5) -> list[dict[str, Any]]:
        """无 LLM 时的确定性路由：按关键词选择工具，仍走同一套 Function Calling 接口。"""
        low = question.lower()
        calls: list[dict[str, Any]] = []
        ticket_hint = any(k in low for k in ("工单", "缺陷", "bug", "issue", "报障", "故障单", "状态"))
        code_hint = any(k in low for k in ("代码", "源码", "函数", "配置", "脚本", "dockerfile", "接口实现", "端点"))
        doc_hint = any(k in low for k in ("文档", "方案", "规范", "流程", "设计", "说明", "指标", "召回", "重排"))
        if ticket_hint:
            calls.append({"name": "search_tickets", "arguments": {"query": question, "top_k": top_k}})
        if code_hint:
            calls.append({"name": "search_codebase", "arguments": {"query": question, "top_k": top_k}})
        if doc_hint or not calls:
            calls.append({"name": "search_documents", "arguments": {"query": question, "top_k": top_k}})
        return calls[: settings.max_tool_calls_per_step]


def flatten_evidence(results: list[ToolResult]) -> list[ScoredChunk]:
    seen: set[str] = set()
    merged: list[ScoredChunk] = []
    for result in results:
        for ev in sorted(result.evidence, key=lambda e: e.score, reverse=True):
            if ev.chunk.chunk_id in seen:
                continue
            seen.add(ev.chunk.chunk_id)
            merged.append(ev)
    return sorted(merged, key=lambda e: e.score, reverse=True)
