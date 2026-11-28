"""端到端冒烟测试：检索、单跳问答、多跳问答、无答案拒答。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.bootstrap import build_index  # noqa: E402
from app.agents.pipeline import AgenticPipeline  # noqa: E402
from app.retrieval.hybrid import retriever  # noqa: E402

QUESTIONS = [
    "混合检索架构设计里的 RRF 融合和重排模型是怎么做的",
    "检索页面卡顿这个工单的处理结论是什么，以及无答案拒答策略的阈值是多少",
    "量子色动力学在知识库里的部署方案是什么",
]


def main() -> None:
    build_index()
    agent = AgenticPipeline(retriever)
    print("=== 纯检索 Top3 ===")
    for hit in retriever.retrieve("页面卡顿 同义改写 召回", top_k=3):
        print(f"- [{hit.rank}] {hit.chunk.title} / {hit.chunk.heading}  score={hit.score:.3f}")
    for question in QUESTIONS:
        result = agent.answer(question)
        print("\n=== 问答 ===")
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2)[:4000])


if __name__ == "__main__":
    main()
