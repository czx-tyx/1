"""生成 320 条领域评测集（单跳 / 同义改写 / 长文档 / 多跳 / 无答案）。

说明：示例语料是演示数据，脚本按确定性模板从真实入库文件生成问题与相关文档标注；
替换为业务语料后重新运行即可生成对应领域的评测集。
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings
from app.ingestion.loaders import load_code, load_documents, load_tickets

KEYWORDS: dict[str, list[str]] = {
    "混合检索架构设计": ["BM25 与向量双路召回", "RRF 融合", "重排模型", "Recall@5 提升", "无答案误答率"],
    "Agentic_RAG_多跳问答方案": ["问题拆解", "多轮检索", "结果自检", "Function Calling 三个工具", "多跳正确率"],
    "RAGAS_评测指标说明": ["46 项指标", "faithfulness 忠实度", "answer_relevancy", "回归判定", "人工验证耗时"],
    "FastAPI_服务部署手册": ["QPS 45", "P95 延迟", "Docker 部署", "接口列表", "配置项"],
    "文档解析与切分规范": ["PDF Word Excel 解析", "切分块 420 字符", "重叠 70 字符", "标题前缀", "扫描版 PDF"],
    "无答案拒答策略": ["拒答阈值 0.16", "关键词覆盖率", "误答率 23% 降至 9%", "拒答文案"],
    "研发效能年度报告_长文档": ["评测体系", "Agent 能力建设", "检索平台建设", "下一年规划", "问题与不足"],
    "知识库运营FAQ": ["新增文档", "检索效果差怎么办", "拒答原因", "工单和代码索引", "查看评测结果"],
    "接口鉴权与权限设计": ["Bearer Token", "角色权限", "文档级权限过滤", "审计记录"],
    "缓存与性能优化": ["延迟分布", "LRU 缓存", "容量规划", "稠密向量按需加载"],
}

NO_ANSWER_TEMPLATES = [
    "量子色动力学在知识库里的部署方案是什么",
    "公司 2035 年的 Mars  colony 排期如何",
    "请给出不存在的配置参数 quantum_cache_size 的默认值",
    "谁在 1999 年提交了这个仓库的 GraphQL 迁移工单",
    "内部区块链钱包的私钥轮换规范在哪里",
    "请解释外星语言机器翻译模块的评测指标",
]


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=320)
    parser.add_argument("--output", type=str, default=str(settings.data_dir / "eval_set.json"))
    args = parser.parse_args()

    docs = load_documents()
    tickets = load_tickets()
    code = load_code()
    if not docs and not tickets:
        raise SystemExit("没有找到语料，请先放入 data/documents 或 data/tickets")

    doc_map = {d.doc_id: d for d in docs}
    ticket_map = {t.doc_id: t for t in tickets}
    code_map = {c.doc_id: c for c in code}
    all_sources = list(doc_map.values()) + list(ticket_map.values()) + list(code_map.values())
    long_doc_id = next((d.doc_id for d in docs if "长文档" in d.title), docs[0].doc_id)

    items: list[dict] = []
    seen: set[str] = set()

    def add(query: str, relevant: list[str], category: str, reference: str = "", no_answer: bool = False) -> None:
        q = clean(query)
        if not q or q in seen:
            return
        seen.add(q)
        items.append({
            "id": f"EVAL-{len(items) + 1:04d}",
            "query": q,
            "relevant_doc_ids": relevant,
            "reference_answer": clean(reference)[:400],
            "category": category,
            "is_no_answer": no_answer,
        })

    # 1) 单跳：每个文档按关键词生成多条
    for doc in all_sources:
        keys = KEYWORDS.get(doc.title, [doc.title])
        for key in keys:
            add(f"{key} 的说明是什么", [doc.doc_id], "single", doc.text[:300])
        add(f"请介绍一下{doc.title}", [doc.doc_id], "single", doc.text[:300])

    # 2) 同义改写：用检索同义词替换问法
    synonym_pairs = [
        ("页面卡顿", "接口响应延迟"), ("检索", "搜索"), ("工单", "缺陷"),
        ("文档", "知识库"), ("重排", "排序"), ("召回率", "查全率"),
        ("报错", "异常"), ("部署", "上线"), ("评测", "评估"),
    ]
    for source in all_sources:
        text = source.text
        for original, synonym in synonym_pairs:
            if original in text:
                add(f"关于{synonym}的处理方案，{source.title}里怎么说的", [source.doc_id], "synonym", text[:300])

    # 3) 陈述改写
    for source in all_sources:
        add(f"帮我梳理一下{source.title}的关键要点", [source.doc_id], "paraphrase", source.text[:300])
        add(f"{source.title}中有哪些值得关注的内容", [source.doc_id], "paraphrase", source.text[:300])

    # 4) 长文档章节
    long_doc = doc_map[long_doc_id]
    for section in KEYWORDS["研发效能年度报告_长文档"]:
        add(f"年度报告里的{section}部分讲了什么", [long_doc_id], "long_doc", long_doc.text[:400])

    # 5) 多跳：两两组合，跨文档 / 工单 / 代码
    rng = random.Random(42)
    pairs = list(zip(all_sources[::2], all_sources[1::2]))
    for left, right in pairs:
        add(
            f"{left.title}的结论是什么，以及{right.title}有哪些关键点",
            [left.doc_id, right.doc_id],
            "multi_hop",
            f"{left.text[:180]} {right.text[:180]}",
        )

    # 6) 工单专项
    for ticket in ticket_map.values():
        add(f"{ticket.title}的处理结论是什么", [ticket.doc_id], "single", ticket.text[:300])
        add(f"历史上关于{ticket.metadata.get('status', '')}的工单有哪些", [ticket.doc_id], "single", ticket.text[:300])

    # 7) 补充问法：同一事实的不同表述，用于检验改写鲁棒性
    for source in all_sources:
        keys = KEYWORDS.get(source.title, [source.title])
        for key in keys:
            add(f"从知识库里查一下{key}的具体结论", [source.doc_id], "paraphrase", source.text[:300])
            add(f"{key}对应的处理方案是什么", [source.doc_id], "single", source.text[:300])
        add(f"有没有关于{source.title}的记录", [source.doc_id], "paraphrase", source.text[:300])

    # 8) 无答案
    for query in NO_ANSWER_TEMPLATES:
        for suffix in ("", "，请给出准确出处", "，相关指标是多少", "，谁负责维护", "，有没有历史工单", "，文档在哪里", "，配置怎么写"):
            add(query + suffix, [], "no_answer", "", no_answer=True)

    rng.shuffle(items)
    items = items[: args.count]
    for i, item in enumerate(items, 1):
        item["id"] = f"EVAL-{i:04d}"

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "count": len(items),
        "categories": sorted({i["category"] for i in items}),
        "items": items,
    }
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"评测集已生成：{output}（{len(items)} 条）")


if __name__ == "__main__":
    main()
