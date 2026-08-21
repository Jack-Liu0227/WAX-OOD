from __future__ import annotations

import argparse
from pathlib import Path

from .loco_cluster_reporting import FIGURE_DPI, write_loco_cluster_performance_report


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build per-task LOCO cluster prediction parity plots for calibration."
    )
    parser.add_argument(
        "--database",
        type=Path,
        default=PROJECT_ROOT / "output" / "ood_wax_error" / "local_support.duckdb",
        help="Read-only aligned prediction cache.",
    )
    parser.add_argument(
        "--figure5-summary",
        type=Path,
        default=(
            PROJECT_ROOT
            / "output"
            / "calibration"
            / "explainer"
            / "evidence"
            / "task_protocol_method_summary.csv"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "output" / "calibration" / "loco_cluster_performance",
    )
    parser.add_argument(
        "--analysis-id",
        default="local_support_v3_coupling_conditioned",
    )
    parser.add_argument("--dpi", type=int, default=FIGURE_DPI)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.dpi <= 0:
        raise SystemExit("--dpi must be positive")
    output = write_loco_cluster_performance_report(
        args.database,
        args.figure5_summary,
        args.output_dir,
        analysis_id=args.analysis_id,
        dpi=args.dpi,
    )
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
