"""CLI for the CatBoost Random-CV versus Extrapolation ``R_x`` analysis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from .core import (
    DEFAULT_BOOTSTRAP_REPLICATES,
    DEFAULT_TASKS,
    AnalysisConfig,
    run_analysis,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = PROJECT_ROOT / "output" / "random_cv_rx_analysis" / "catboost_nested_cv"
DEFAULT_RX = PROJECT_ROOT / "output" / "yx_severity_map" / "csv" / "yx_severity_summary.csv"
DEFAULT_SPLITS = PROJECT_ROOT / "output" / "ood_splits"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--split-root", type=Path, default=DEFAULT_SPLITS)
    parser.add_argument("--rx-summary", type=Path, default=DEFAULT_RX)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--tasks", default=",".join(DEFAULT_TASKS))
    parser.add_argument("--inner-splits", type=int, default=3)
    parser.add_argument("--thread-count", type=int, default=1)
    parser.add_argument("--max-inner-candidates", type=int, default=None)
    parser.add_argument("--bootstrap-replicates", type=int, default=DEFAULT_BOOTSTRAP_REPLICATES)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    parser.add_argument("--model-seed", type=int, default=42)
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument("--no-figures", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    tasks = tuple(value.strip() for value in args.tasks.split(",") if value.strip())
    config = AnalysisConfig(
        project_root=args.project_root,
        split_root=args.split_root,
        rx_summary_path=args.rx_summary,
        output_dir=args.output_dir,
        tasks=tasks,
        inner_splits=args.inner_splits,
        model_seed=args.model_seed,
        thread_count=args.thread_count,
        max_inner_candidates=args.max_inner_candidates,
        bootstrap_replicates=args.bootstrap_replicates,
        bootstrap_seed=args.bootstrap_seed,
        dpi=args.dpi,
        render_figures=not args.no_figures,
    )
    result = run_analysis(config)
    summary = {
        "output_dir": str(config.output_dir),
        "tasks": list(tasks),
        "task_count": len(result.task_metrics),
        "fold_count": len(result.fold_metrics),
        "model_file_count": len(result.model_paths),
        "figure_count": len([path for path in result.output_paths if path.suffix == ".png"]),
        "task_metrics": result.task_metrics.to_dict(orient="records"),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
