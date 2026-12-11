"""CLI entrypoint for reproducible offline evaluation and retrieval ablation studies."""

import argparse
import asyncio
import sys
from pathlib import Path

from app.evals.runner import (
    load_eval_dataset,
    render_ablation_markdown,
    render_markdown_report,
    run_evaluation,
    run_retrieval_ablation,
)
from app.rag.reranker import LexicalCrossTermReranker


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the reproducible RAG, agent, and retrieval ablation suite."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("../evals/datasets/platform_eval_v1.json"),
        help="Path to the pinned JSON evaluation dataset.",
    )
    parser.add_argument(
        "--ablation",
        action="store_true",
        help="Run retrieval ablation comparing dense, keyword FTS, hybrid RRF, and reranking.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional output path to write the full JSON report.",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=None,
        help="Optional output path to write the Markdown summary report.",
    )
    return parser.parse_args()


async def _main() -> int:
    args = _parse_args()
    dataset = load_eval_dataset(args.dataset)

    if args.ablation:
        ablation = await run_retrieval_ablation(dataset)
        markdown = render_ablation_markdown(ablation)
        if args.output_json is not None:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(ablation.model_dump_json(indent=2) + "\n", encoding="utf-8")
        if args.output_md is not None:
            args.output_md.parent.mkdir(parents=True, exist_ok=True)
            args.output_md.write_text(markdown, encoding="utf-8")
        sys.stdout.write(markdown)
        return 0

    report = await run_evaluation(
        dataset,
        retrieval_mode="hybrid",
        reranker=LexicalCrossTermReranker(),
    )
    markdown = render_markdown_report(report)

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")

    if args.output_md is not None:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(markdown, encoding="utf-8")

    sys.stdout.write(markdown)
    return 0 if report.all_targets_passed else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(_main()))
