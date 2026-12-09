"""CLI entrypoint for executing the reproducible offline evaluation suite."""

import argparse
import asyncio
import sys
from pathlib import Path

from app.evals.runner import load_eval_dataset, render_markdown_report, run_evaluation


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the reproducible RAG, agent, and prompt-injection evaluation suite."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("../evals/datasets/platform_eval_v1.json"),
        help="Path to the pinned JSON evaluation dataset.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional output path to write the full JSON evaluation report.",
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
    report = await run_evaluation(dataset)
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
