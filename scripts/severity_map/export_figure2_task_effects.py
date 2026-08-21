"""Export raw-scale task-specific Figure 2b sensitivity analyses."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from severity_map.task_effects import analyze_task_effects, export_task_effects, load_model_runs

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = (
    PROJECT_ROOT
    / "output"
    / "paper_figures"
    / "wx_wy_wax_framework_v6"
    / "source_data"
    / "model_runs_raw_nrmse.csv"
)
DEFAULT_OUTPUT = PROJECT_ROOT / "output" / "paper_figures" / "figure2_task_effects"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-valid-bootstrap", type=int, default=1900)
    parser.add_argument("--grid-points", type=int, default=80)
    parser.add_argument("--dpi", type=int, default=600)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    model_runs = load_model_runs(args.input_csv)
    bundle = analyze_task_effects(
        model_runs,
        bootstrap_replicates=args.bootstrap,
        seed=args.seed,
        min_valid_bootstrap=args.min_valid_bootstrap,
        grid_points=args.grid_points,
    )
    outputs = export_task_effects(bundle, args.output_dir, dpi=args.dpi)
    print(
        json.dumps(
            {
                "input": str(args.input_csv),
                "output_dir": str(args.output_dir),
                "outputs": [str(path) for path in outputs],
                "statistics": bundle.statistics,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
