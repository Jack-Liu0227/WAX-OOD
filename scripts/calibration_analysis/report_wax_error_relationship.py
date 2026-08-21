from __future__ import annotations

import argparse
from pathlib import Path

from .wax_error_relationship_reporting import write_wax_error_relationship_report


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Build the calibration WaX-error relationship overview and LOCO task audit."
        )
    )
    parser.add_argument(
        "--database",
        type=Path,
        default=PROJECT_ROOT / "output" / "ood_wax_error" / "local_support.duckdb",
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
        default=(
            PROJECT_ROOT
            / "output"
            / "calibration"
            / "calibration_wax_error_relationship"
        ),
    )
    parser.add_argument(
        "--analysis-id", default="local_support_v3_coupling_conditioned"
    )
    parser.add_argument("--bootstrap", type=int, default=2_000)
    parser.add_argument("--seed", type=int, default=20_260_815)
    parser.add_argument("--dpi", type=int, default=600)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.bootstrap <= 0:
        raise SystemExit("--bootstrap must be positive")
    if args.dpi <= 0:
        raise SystemExit("--dpi must be positive")
    output = write_wax_error_relationship_report(
        args.database,
        args.figure5_summary,
        args.output_dir,
        analysis_id=args.analysis_id,
        bootstrap=args.bootstrap,
        seed=args.seed,
        dpi=args.dpi,
    )
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
