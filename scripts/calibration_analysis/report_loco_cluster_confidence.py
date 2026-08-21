from __future__ import annotations

import argparse
from pathlib import Path

from .loco_cluster_confidence_reporting import write_loco_cluster_confidence_report
from .loco_cluster_reporting import FIGURE_DPI

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Add confidence encoding to per-task LOCO cluster parity plots."
    )
    parser.add_argument(
        "--calibration-samples",
        type=Path,
        default=(
            PROJECT_ROOT
            / "output"
            / "calibration"
            / "aggregate"
            / "all_sample_level_calibration.csv"
        ),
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
        "--figure-manifest",
        type=Path,
        default=(
            PROJECT_ROOT
            / "output"
            / "calibration"
            / "explainer"
            / "evidence"
            / "figure_manifest.json"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=(
            PROJECT_ROOT
            / "output"
            / "calibration"
            / "calibration_loco_cluster_confidence"
        ),
    )
    parser.add_argument("--dpi", type=int, default=FIGURE_DPI)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.dpi <= 0:
        raise SystemExit("--dpi must be positive")
    output = write_loco_cluster_confidence_report(
        args.calibration_samples,
        args.figure5_summary,
        args.figure_manifest,
        args.output_dir,
        dpi=args.dpi,
    )
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
