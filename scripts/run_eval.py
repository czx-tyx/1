"""命令行执行 46 项指标评测。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.bootstrap import build_index  # noqa: E402
from app.agents.pipeline import AgenticPipeline  # noqa: E402
from app.evaluation.runner import EvaluationRunner  # noqa: E402
from app.retrieval.hybrid import retriever  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--no-ablation", action="store_true")
    parser.add_argument("--baseline", type=str, default=None)
    parser.add_argument("--eval-set", type=str, default=None)
    args = parser.parse_args()

    build_index()
    runner = EvaluationRunner(retriever, AgenticPipeline(retriever))
    report = runner.evaluate(
        limit=args.limit,
        with_ablations=not args.no_ablation,
        baseline_path=args.baseline,
        eval_set_path=Path(args.eval_set) if args.eval_set else None,
    )
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    print(f"完整报告：{Path('data/reports/eval_report_latest.json').resolve()}")


if __name__ == "__main__":
    main()
