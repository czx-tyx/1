# RAGAS 评测指标说明

## 自动化流水线
每次代码或索引改动自动执行 46 项指标，覆盖检索、RAGAS 生成质量、Agent 行为、鲁棒性、工程性能与消融对比六大类。人工验证耗时由 3 小时压缩至 8 分钟，支撑 9 轮迭代。

## 核心指标
- 检索类：Recall@1/3/5/10、Precision@5/10、MRR@10、MAP@10、NDCG@5/10、HitRate、上下文多样性。
- RAGAS 类：faithfulness（忠实度）、answer_relevancy（答案相关性）、context_precision（上下文精确率）、context_recall（上下文召回率）、hallucination_rate（幻觉率）。
- 生成类：answer_correctness、answer_similarity、citation_precision、citation_recall、groundedness。
- Agent 类：step_coverage、tool_call_precision、self_check_catch_rate、multi_hop_accuracy。
- 无答案类：no_answer_accuracy、no_answer_false_positive、no_answer_recall。
- 工程类：latency_p95_ms、throughput_qps、parse_success_rate、index_build_ms。

## Judge 策略
配置 LLM 后使用 RAGAS 的真实 LLM Judge；未配置时使用可复现的离线代理指标（词项覆盖、引用归属），保证 CI 在无外网环境也能跑通。

## 回归判定
提供 baseline 报告路径时，逐项比较 46 项指标；未退化比例即 regression_pass_rate。
