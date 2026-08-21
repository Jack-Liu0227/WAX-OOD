"""CLI for the composition-aligned ten-task Random-CV versus ``R_x`` result."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Sequence

from .random_cv_integration import load_integration_config, run_integration, smoke_config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/random_cv_rx_composition_aligned.yaml"),
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--max-inner-candidates", type=int)
    parser.add_argument("--bootstrap-replicates", type=int)
    parser.add_argument("--thread-count", type=int)
    parser.add_argument("--smoke", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_integration_config(args.config)
    if args.output_dir is not None:
        config = replace(config, output_dir=args.output_dir.resolve(strict=False))
    if args.max_inner_candidates is not None:
        config = replace(config, max_inner_candidates=args.max_inner_candidates)
    if args.bootstrap_replicates is not None:
        config = replace(config, bootstrap_replicates=args.bootstrap_replicates)
    if args.thread_count is not None:
        config = replace(config, thread_count=args.thread_count)
    if args.smoke:
        config = smoke_config(config)
    result = run_integration(config)
    print(
        json.dumps(
            {
                "output_dir": str(result.output_dir),
                "task_count": len(result.task_metrics),
                "fold_count": len(result.fold_metrics),
                "inner_tuning_rows": len(result.inner_tuning),
                "figures": [str(path) for path in result.figures],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
