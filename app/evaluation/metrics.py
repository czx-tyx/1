"""46 项自动化指标。

说明：未配置 LLM Judge 时，RAGAS 常见的 faithfulness / answer_relevancy /
context_precision / context_recall 使用可复现的离线代理算法（词项覆盖、引用归属）；
配置 LLM 后可接入真实 RAGAS Judge。所有指标都给出明确方向，便于回归对比。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from app.retrieval.tokenizer import tokenize

# (name, category, direction, description)
METRIC_SPECS: tuple[tuple[str, str, str, str], ...] = (
    ("recall@1", "检索", "higher", "Top1 命中相关文档的比例"),
    ("recall@3", "检索", "higher", "Top3 召回率"),
    ("recall@5", "检索", "higher", "Top5 召回率"),
    ("recall@10", "检索", "higher", "Top10 召回率"),
    ("precision@5", "检索", "higher", "Top5 结果的相关文档占比"),
    ("precision@10", "检索", "higher", "Top10 结果的相关文档占比"),
    ("mrr@10", "检索", "higher", "首个相关结果排名倒数"),
    ("map@10", "检索", "higher", "Top10 平均精度均值"),
    ("ndcg@5", "检索", "higher", "Top5 归一化折损累计增益"),
    ("ndcg@10", "检索", "higher", "Top10 归一化折损累计增益"),
    ("hit_rate@1", "检索", "higher", "至少命中一条相关文档的 Top1 比例"),
    ("hit_rate@5", "检索", "higher", "至少命中一条相关文档的 Top5 比例"),
    ("context_precision", "RAGAS", "higher", "送入生成器的上下文相关比例"),
    ("context_recall", "RAGAS", "higher", "相关文档被送入上下文的比例"),
    ("context_relevance", "RAGAS", "higher", "查询与上下文的词项相关度"),
    ("context_diversity", "检索", "higher", "上下文覆盖的数据源类型数"),
    ("answer_relevancy", "RAGAS", "higher", "答案与问题的相关度"),
    ("faithfulness", "RAGAS", "higher", "答案陈述被证据支持的比例"),
    ("answer_correctness", "生成", "higher", "答案与参考答案的一致度"),
    ("answer_similarity", "生成", "higher", "答案与参考答案的词项 F1"),
    ("answer_completeness", "生成", "higher", "多跳问题的要点覆盖度"),
    ("citation_precision", "生成", "higher", "引用中相关文档占比"),
    ("citation_recall", "生成", "higher", "相关文档被引用比例"),
    ("no_answer_accuracy", "无答案", "higher", "可答/不可答判断正确率"),
    ("hallucination_rate", "RAGAS", "lower", "无证据支撑的陈述比例"),
    ("groundedness", "生成", "higher", "答案至少带一条引用的比例"),
    ("conciseness", "生成", "higher", "答案长度相对参考答案的合理性"),
    ("step_coverage", "Agent", "higher", "拆解后各子问题取得证据的比例"),
    ("tool_call_precision", "Agent", "higher", "有效工具调用占比"),
    ("self_check_catch_rate", "Agent", "higher", "自检拦截低质证据的比例"),
    ("synonym_robustness", "鲁棒性", "higher", "同义改写类问题的 Recall@5"),
    ("paraphrase_robustness", "鲁棒性", "higher", "陈述改写类问题的 Recall@5"),
    ("long_doc_recall", "鲁棒性", "higher", "长文档场景的 Recall@5"),
    ("multi_hop_accuracy", "Agent", "higher", "多跳问题答案正确率"),
    ("no_answer_false_positive", "无答案", "lower", "可答问题被误判为无答案的比例"),
    ("no_answer_recall", "无答案", "higher", "无答案场景正确拒答比例"),
    ("latency_p95_ms", "工程", "lower", "端到端 P95 延迟"),
    ("throughput_qps", "工程", "higher", "单进程理论 QPS"),
    ("parse_success_rate", "工程", "higher", "文档解析成功率"),
    ("chunk_quality", "工程", "higher", "切分块长度合理率"),
    ("index_build_ms", "工程", "lower", "索引构建耗时"),
    ("avg_candidates", "工程", "higher", "平均送入重排的候选数"),
    ("rerank_lift", "消融", "higher", "重排带来的 Recall@5 提升"),
    ("hybrid_lift_over_vector", "消融", "higher", "相对纯向量路的 Recall@5 提升"),
    ("hybrid_lift_over_bm25", "消融", "higher", "相对纯 BM25 路的 Recall@5 提升"),
    ("regression_pass_rate", "回归", "higher", "相对基线未退化指标占比"),
)

assert len(METRIC_SPECS) == 46


@dataclass(slots=True)
class MetricResult:
    name: str
    category: str
    value: float
    direction: str
    description: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "category": self.category,
            "value": round(self.value, 4),
            "direction": self.direction,
            "description": self.description,
        }


def overlap(a: str, b: str) -> float:
    ta, tb = set(tokenize(a)), set(tokenize(b))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta)


def f1(a: str, b: str) -> float:
    ta, tb = set(tokenize(a)), set(tokenize(b))
    if not ta or not tb:
        return 0.0
    precision = len(ta & tb) / len(ta)
    recall = len(ta & tb) / len(tb)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _recall(ids: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 1.0
    return len(set(ids[:k]) & relevant) / len(relevant)


def _ndcg(ids: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 1.0
    dcg = sum(1.0 / math.log2(i + 2) for i, doc in enumerate(ids[:k]) if doc in relevant)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(k, len(relevant))))
    return dcg / ideal if ideal else 0.0


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(math.ceil(p * len(ordered))) - 1)
    return ordered[max(0, idx)]


def compute_metrics(records: list[dict[str, Any]], meta: dict[str, Any]) -> list[MetricResult]:
    """records: runner 产生的逐条信号字典；meta: 索引/解析等全局信号。"""
    n = max(1, len(records))
    get = lambda key: [float(r.get(key, 0.0)) for r in records]  # noqa: E731

    values: dict[str, float] = {}
    for k in (1, 3, 5, 10):
        values[f"recall@{k}"] = _mean(get(f"recall@{k}"))
        values[f"hit_rate@{k}"] = _mean([1.0 if r.get(f"recall@{k}", 0) > 0 else 0.0 for r in records])
    for k in (5, 10):
        values[f"precision@{k}"] = _mean(get(f"precision@{k}"))
        values[f"ndcg@{k}"] = _mean(get(f"ndcg@{k}"))
    values["mrr@10"] = _mean(get("mrr@10"))
    values["map@10"] = _mean(get("map@10"))
    values["context_precision"] = _mean(get("context_precision"))
    values["context_recall"] = _mean(get("context_recall"))
    values["context_relevance"] = _mean(get("context_relevance"))
    values["context_diversity"] = _mean(get("context_diversity"))
    values["answer_relevancy"] = _mean(get("answer_relevancy"))
    values["faithfulness"] = _mean(get("faithfulness"))
    values["answer_correctness"] = _mean(get("answer_correctness"))
    values["answer_similarity"] = _mean(get("answer_similarity"))
    values["answer_completeness"] = _mean(get("answer_completeness"))
    values["citation_precision"] = _mean(get("citation_precision"))
    values["citation_recall"] = _mean(get("citation_recall"))
    values["no_answer_accuracy"] = _mean(get("no_answer_correct"))
    values["hallucination_rate"] = 1.0 - values["faithfulness"]
    values["groundedness"] = _mean(get("has_citation"))
    values["conciseness"] = _mean(get("conciseness"))
    values["step_coverage"] = _mean(get("step_coverage"))
    values["tool_call_precision"] = _mean(get("tool_call_precision"))
    values["self_check_catch_rate"] = _mean(get("self_check_caught"))

    for key, category in (("synonym", "synonym_robustness"), ("paraphrase", "paraphrase_robustness"),
                          ("long_doc", "long_doc_recall"), ("multi_hop", "multi_hop_accuracy")):
        subset = [r for r in records if r.get("category") == key]
        values[category] = _mean(get_for(subset, "answer_correctness" if key == "multi_hop" else "recall@5"))

    answerable = [r for r in records if not r.get("is_no_answer")]
    no_answer_items = [r for r in records if r.get("is_no_answer")]
    values["no_answer_false_positive"] = _mean([1.0 if r.get("predicted_no_answer") else 0.0 for r in answerable])
    values["no_answer_recall"] = _mean([1.0 if r.get("predicted_no_answer") else 0.0 for r in no_answer_items])

    latencies = get("latency_ms")
    values["latency_p95_ms"] = _percentile(latencies, 0.95)
    values["throughput_qps"] = 1000.0 / max(1.0, _mean(latencies))
    values["parse_success_rate"] = float(meta.get("parse_success_rate", 1.0))
    values["chunk_quality"] = float(meta.get("chunk_quality", 1.0))
    values["index_build_ms"] = float(meta.get("index_build_ms", 0.0))
    values["avg_candidates"] = float(meta.get("avg_candidates", 0.0))
    values["rerank_lift"] = float(meta.get("rerank_lift", 0.0))
    values["hybrid_lift_over_vector"] = float(meta.get("hybrid_lift_over_vector", 0.0))
    values["hybrid_lift_over_bm25"] = float(meta.get("hybrid_lift_over_bm25", 0.0))

    baseline = meta.get("baseline") or {}
    if baseline:
        checks = []
        for spec in METRIC_SPECS:
            name = spec[0]
            if name not in baseline:
                continue
            old = float(baseline[name])
            new = values[name]
            checks.append(new >= old - 1e-6 if spec[2] == "higher" else new <= old + 1e-6)
        values["regression_pass_rate"] = sum(checks) / len(checks) if checks else 1.0
    else:
        values["regression_pass_rate"] = 1.0

    return [
        MetricResult(name, category, values.get(name, 0.0), direction, description)
        for name, category, direction, description in METRIC_SPECS
    ]


def get_for(records: list[dict[str, Any]], key: str) -> list[float]:
    return [float(r.get(key, 0.0)) for r in records]
