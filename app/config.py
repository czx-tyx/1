"""全局配置：全部支持环境变量覆盖，容器内无需改代码即可切换模型。"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, str(default)))
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(slots=True)
class Settings:
    # 路径
    root: Path = ROOT
    data_dir: Path = field(default_factory=lambda: Path(_env("DATA_DIR", str(ROOT / "data"))))
    index_dir: Path = field(default_factory=lambda: Path(_env("INDEX_DIR", str(ROOT / "data" / "index"))))
    output_dir: Path = field(default_factory=lambda: Path(_env("OUTPUT_DIR", str(ROOT / "data" / "reports"))))

    # 解析 / 切分
    chunk_size: int = _env_int("CHUNK_SIZE", 420)
    chunk_overlap: int = _env_int("CHUNK_OVERLAP", 70)
    max_chunks_per_doc: int = _env_int("MAX_CHUNKS_PER_DOC", 120)

    # BM25
    bm25_k1: float = _env_float("BM25_K1", 1.5)
    bm25_b: float = _env_float("BM25_B", 0.75)

    # 向量召回
    vector_dim: int = _env_int("VECTOR_DIM", 256)
    use_sentence_transformers: bool = _env_bool("USE_SENTENCE_TRANSFORMERS", False)
    sentence_transformer_model: str = _env("ST_MODEL", "BAAI/bge-small-zh-v1.5")

    # 融合 / 重排
    rrf_k: int = _env_int("RRF_K", 60)
    candidate_k: int = _env_int("CANDIDATE_K", 30)
    top_k: int = _env_int("TOP_K", 5)
    use_cross_encoder: bool = _env_bool("USE_CROSS_ENCODER", False)
    cross_encoder_model: str = _env("CROSS_ENCODER_MODEL", "BAAI/bge-reranker-base")
    rerank_weights: tuple[float, float, float, float, float] = (0.30, 0.24, 0.20, 0.16, 0.10)

    # 无答案判定：重排分是相对分，只用于排序；拒答使用 IDF 加权覆盖率的绝对分。
    no_answer_threshold: float = _env_float("NO_ANSWER_THRESHOLD", 0.16)
    no_answer_coverage: float = _env_float("NO_ANSWER_COVERAGE", 0.34)

    # Agent
    max_agent_steps: int = _env_int("MAX_AGENT_STEPS", 6)
    max_tool_calls_per_step: int = _env_int("MAX_TOOL_CALLS_PER_STEP", 2)
    use_llm: bool = _env_bool("USE_LLM", False)
    llm_api_key: str = _env("LLM_API_KEY", "")
    llm_base_url: str = _env("LLM_BASE_URL", "https://api.openai.com/v1")
    llm_model: str = _env("LLM_MODEL", "gpt-4o-mini")
    llm_timeout: float = _env_float("LLM_TIMEOUT", 30.0)

    # 评测
    eval_limit: int = _env_int("EVAL_LIMIT", 0)  # 0 = 全量
    eval_with_ablations: bool = _env_bool("EVAL_WITH_ABLATIONS", True)
    metric_count: int = 46

    def ensure_dirs(self) -> None:
        for d in (self.data_dir, self.index_dir, self.output_dir,
                  self.data_dir / "documents", self.data_dir / "tickets", self.data_dir / "code"):
            d.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_dirs()
