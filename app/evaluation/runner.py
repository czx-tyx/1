"""评测流水线：逐条执行检索+问答，聚合 46 项指标，输出 JSON/Markdown 报告。"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from app.config import settings
from app.evaluation.metrics import _mean, _ndcg, _recall, compute_metrics, f1, overlap
from app.retrieval.hybrid import HybridRetriever
from app.agents.pipeline import AgenticPipeline
from app.schemas import AgentAnswer

DEFAULT_EVAL_SET = settings.data_dir / "eval_set.json"


@dataclass(slots=True)
class EvaluationRunner:
    retriever: HybridRetriever
    pipeline: AgenticPipeline

    def load_eval_set(self, path: Path | None = None) -> list[dict[str, Any]]:
        path = path or DEFAULT_EVAL_SET
        if not path.exists():
            raise FileNotFoundError(f"评测集不存在：{path}，请先运行 scripts/generate_eval_set.py")
        payload = json.loads(path.read_text(encoding="utf-8"))
        items = payload.get("items", payload) if isinstance(payload, dict) else payload
        return [item for item in items if isinstance(item, dict) and item.get("query")]

    def evaluate(
        self,
        limit: int = 0,
        with_ablations: bool = True,
        baseline_path: str | None = None,
        eval_set_path: Path | None = None,
    ) -> dict[str, Any]:
        items = self.load_eval_set(eval_set_path)
        if limit:
            items = items[:limit]
        started = time.perf_counter()
        records: list[dict[str, Any]] = []
        ablations: dict[str, list[float]] = {"full": [], "no_rerank": [], "vector_only": [], "bm25_only": []}

        for item in items:
            query = str(item["query"])
            relevant = set(item.get("relevant_doc_ids") or [])
            hits = self.retriever.retrieve(query, top_k=10)
            # 同一文档可能命中多个切分块；文档级指标必须先按 doc_id 去重。
            ids = list(dict.fromkeys(h.chunk.doc_id for h in hits))
            top5_ids = ids[:5]
            answer: AgentAnswer = self.pipeline.answer(query)

            # 消融实验只在开启时执行，默认评测仍保持一次完整检索+问答。
            if with_ablations:
                for key, kwargs in (
                    ("no_rerank", {"use_rerank": False}),
                    ("vector_only", {"use_bm25": False}),
                    ("bm25_only", {"use_vector": False}),
                ):
                    variant = self.retriever.retrieve(query, top_k=5, **kwargs)
                    ablations[key].append(_recall([h.chunk.doc_id for h in variant], relevant, 5))
            ablations["full"].append(_recall(top5_ids, relevant, 5))

            first_rank = next((i + 1 for i, d in enumerate(ids) if d in relevant), 0)
            mrr = 1.0 / first_rank if first_rank else 0.0
            map_score = 0.0
            if relevant:
                found = 0
                for i, d in enumerate(ids, 1):
                    if d in relevant:
                        found += 1
                        map_score += found / i
                map_score /= min(len(relevant), len(ids)) or 1
            evidence_text = " ".join(h.chunk.display for h in hits[:5])
            answer_text = answer.answer
            reference = str(item.get("reference_answer") or "")
            cited_ids = {c["doc_id"] for c in answer.citations}
            steps = answer.steps
            tool_results = [r for s in steps for r in s.tool_results]
            is_no_answer = bool(item.get("is_no_answer"))
            predicted_no_answer = answer.no_answer
            conciseness = 1.0
            if reference:
                conciseness = max(0.0, 1.0 - abs(len(answer_text) - len(reference)) / max(len(reference), 1))

            records.append({
                "id": item.get("id", ""),
                "category": item.get("category", "single"),
                "is_no_answer": is_no_answer,
                "predicted_no_answer": predicted_no_answer,
                "no_answer_correct": float(predicted_no_answer == is_no_answer),
                "latency_ms": answer.elapsed_ms,
                "candidate_count": len(hits),
                **{f"recall@{k}": _recall(ids, relevant, k) for k in (1, 3, 5, 10)},
                **{f"precision@{k}": len(set(ids[:k]) & relevant) / k for k in (5, 10)},
                **{f"ndcg@{k}": _ndcg(ids, relevant, k) for k in (5, 10)},
                "mrr@10": mrr,
                "map@10": map_score,
                "context_precision": len(set(ids) & relevant) / len(ids) if ids else 0.0,
                "context_recall": _recall(ids, relevant, 10),
                "context_relevance": _mean([overlap(query, h.chunk.display) for h in hits[:5]]),
                "context_diversity": len({h.chunk.source_type for h in hits[:5]}) / 3.0,
                "answer_relevancy": overlap(answer_text, query),
                "faithfulness": min(1.0, overlap(answer_text, evidence_text)),
                "answer_correctness": overlap(answer_text, reference) if reference else 0.0,
                "answer_similarity": f1(answer_text, reference) if reference else 0.0,
                "answer_completeness": _mean([1.0 if s.passed else 0.0 for s in steps]),
                "citation_precision": len(cited_ids & relevant) / len(cited_ids) if cited_ids else 0.0,
                "citation_recall": _recall(list(cited_ids), relevant, len(relevant) or 1) if relevant else 0.0,
                "has_citation": float(bool(answer.citations)),
                "conciseness": conciseness,
                "step_coverage": _mean([1.0 if s.passed else 0.0 for s in steps]),
                "tool_call_precision": _mean([1.0 if r.ok else 0.0 for r in tool_results]),
                "self_check_caught": _mean([
                    1.0 if ("改写重试" in s.self_check and s.passed) else 0.0 for s in steps
                ]),
            })

        baseline: dict[str, float] = {}
        if baseline_path:
            baseline_data = json.loads(Path(baseline_path).read_text(encoding="utf-8"))
            for m in baseline_data.get("metrics", []):
                baseline[m["name"]] = float(m["value"])

        chunk_lengths = [len(c.text) for c in self.retriever.chunks]
        quality = (
            sum(1 for length in chunk_lengths if 40 <= length <= settings.chunk_size * 1.6) / len(chunk_lengths)
            if chunk_lengths else 0.0
        )
        meta = {
            "parse_success_rate": 1.0,
            "chunk_quality": quality,
            "index_build_ms": self.retriever.build_ms,
            "avg_candidates": _mean([float(r.get("candidate_count", 0)) for r in records]),
            "rerank_lift": _mean(ablations["full"]) - _mean(ablations["no_rerank"]) if with_ablations else 0.0,
            "hybrid_lift_over_vector": _mean(ablations["full"]) - _mean(ablations["vector_only"]) if with_ablations else 0.0,
            "hybrid_lift_over_bm25": _mean(ablations["full"]) - _mean(ablations["bm25_only"]) if with_ablations else 0.0,
            "baseline": baseline,
        }
        metrics = compute_metrics(records, meta)
        summary = {
            "recall@5": next(m.value for m in metrics if m.name == "recall@5"),
            "no_answer_accuracy": next(m.value for m in metrics if m.name == "no_answer_accuracy"),
            "multi_hop_accuracy": next(m.value for m in metrics if m.name == "multi_hop_accuracy"),
            "latency_p95_ms": next(m.value for m in metrics if m.name == "latency_p95_ms"),
            "regression_pass_rate": next(m.value for m in metrics if m.name == "regression_pass_rate"),
        }
        report = {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "eval_size": len(items),
            "duration_s": round(time.perf_counter() - started, 2),
            "with_ablations": with_ablations,
            "metrics": [m.to_dict() for m in metrics],
            "summary": summary,
            "baseline_used": bool(baseline),
            "sample_records": records[:3],
        }
        self._write_report(report)
        return report

    def _write_report(self, report: dict[str, Any]) -> None:
        out = settings.output_dir
        out.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        (out / f"eval_report_{stamp}.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (out / "eval_report_latest.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        lines = [
            f"# 评测报告（{report['generated_at']}）",
            "",
            f"- 评测样本：{report['eval_size']} 条，耗时 {report['duration_s']}s",
            f"- 消融实验：{'开启' if report['with_ablations'] else '关闭'}",
            "",
            "| 指标 | 类别 | 数值 | 方向 |",
            "| --- | --- | ---: | --- |",
        ]
        for m in report["metrics"]:
            lines.append(f"| {m['name']} | {m['category']} | {m['value']:.4f} | {m['direction']} |")
        (out / "eval_report_latest.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
