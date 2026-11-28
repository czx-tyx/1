# 知识库运营 FAQ

## 如何新增文档
把 PDF、Word、Excel 或 Markdown 放入 data/documents 目录，调用 POST /ingest 重建索引。索引重建是原子替换，查询期间不需要停机。

## 检索效果差怎么办
先确认问题里是否包含文档中的专有名词或编号；如果是同义改写，检查同义词表是否覆盖该表达。长文档问题可以补上章节标题。必要时把 CANDIDATE_K 从 30 调到 50。

## 为什么回答是拒答
证据分低于 0.16 或关键词覆盖率低于 0.12 时会触发拒答。可以补充更具体的关键词，或确认文档是否真的收录在知识库中。

## 工单和代码也会进索引吗
会。工单 JSON 放在 data/tickets，代码与配置放在 data/code，分别对应 search_tickets 与 search_codebase 两个工具。

## 如何看评测结果
POST /evaluate 执行后在 data/reports 生成 JSON 和 Markdown 报告；eval_report_latest.json 始终指向最近一次结果，可作为下一轮回归的 baseline。
