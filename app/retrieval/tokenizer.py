"""中英混合分词与同义词扩展。

不依赖 jieba：中文采用「单字 + 二元字组」，英文/数字按词切分。
二元字组对中文同义改写和词序变化有天然鲁棒性；同义词表则补足
「卡顿/延迟」「工单/缺陷」这类字面无交集的表达。
"""
from __future__ import annotations

import re
from functools import lru_cache

_TOKEN_RE = re.compile(r"[\u4e00-\u9fff]+|[a-zA-Z][a-zA-Z0-9_.\-]*|\d+(?:\.\d+)?")

# 概念组：组内任意表达可互相扩展，用于向量路的语义近似。
SYNONYM_GROUPS: tuple[tuple[str, ...], ...] = (
    ("延迟", "卡顿", "慢", "耗时", "响应时间", "性能"),
    ("检索", "搜索", "查找", "召回", "查询"),
    ("重排", "排序", "rerank", "精排"),
    ("工单", "缺陷", "issue", "bug", "报障"),
    ("文档", "知识库", "wiki", "资料"),
    ("接口", "api", "endpoint", "服务端点"),
    ("部署", "上线", "发布", "deploy"),
    ("报错", "异常", "失败", "故障", "error"),
    ("评测", "评估", "评价", "evaluation"),
    ("向量", "embedding", "语义", "稠密"),
    ("分词", "切词", "tokenize"),
    ("容器", "docker", "镜像", "container"),
    ("权限", "鉴权", "认证", "auth", "登录"),
    ("缓存", "cache", "redis"),
    ("索引", "index", "建库"),
    ("拆解", "分解", "多跳", "multi hop"),
    ("忠实度", "faithfulness", "幻觉", "编造"),
    ("召回率", "recall", "查全率"),
    ("准确率", "precision", "查准率"),
)

_SYNONYM_MAP: dict[str, tuple[str, ...]] = {}
for _group in SYNONYM_GROUPS:
    for _term in _group:
        _SYNONYM_MAP[_term.lower()] = tuple(t for t in _group if t != _term)


@lru_cache(maxsize=200_000)
def tokenize(text: str) -> tuple[str, ...]:
    """中英混合分词，返回小写 token 元组（带缓存）。"""
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(text.lower()):
        word = match.group()
        if "\u4e00" <= word[0] <= "\u9fff":
            if len(word) == 1:
                tokens.append(word)
            else:
                tokens.extend(word)
                tokens.extend(word[i:i + 2] for i in range(len(word) - 1))
        else:
            tokens.append(word)
    return tuple(tokens)


@lru_cache(maxsize=100_000)
def expand_query(text: str) -> tuple[str, ...]:
    """向量路使用的查询扩展：原词 + 同义词组的 token。"""
    base = tokenize(text)
    extra: list[str] = []
    low = text.lower()
    for term, synonyms in _SYNONYM_MAP.items():
        if term in low or term in base:
            for syn in synonyms:
                extra.extend(tokenize(syn))
    return tuple(dict.fromkeys(base + tuple(extra)))


def term_frequencies(tokens: list[str] | tuple[str, ...]) -> dict[str, int]:
    tf: dict[str, int] = {}
    for token in tokens:
        tf[token] = tf.get(token, 0) + 1
    return tf
