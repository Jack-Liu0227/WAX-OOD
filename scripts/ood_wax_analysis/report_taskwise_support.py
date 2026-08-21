from __future__ import annotations

import argparse
from pathlib import Path

from .taskwise_support_reporting import write_taskwise_support_audit


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build the taskwise LOCO confidence-WaX comparison audit."
    )
    parser.add_argument(
        "--database",
        type=Path,
        default=PROJECT_ROOT / "output" / "ood_wax_error" / "local_support.duckdb",
    )
    parser.add_argument(
        "--confidence-summary",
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
            / "ood_wax_error"
            / "taskwise_support_audit"
        ),
    )
    parser.add_argument(
        "--analysis-id", default="local_support_v3_coupling_conditioned"
    )
    parser.add_argument("--bootstrap", type=int, default=2_000)
    parser.add_argument("--seed", type=int, default=20_260_813)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.bootstrap <= 0:
        raise SystemExit("--bootstrap must be positive")
    output = write_taskwise_support_audit(
        args.database,
        args.confidence_summary,
        args.output_dir,
        analysis_id=args.analysis_id,
        bootstrap=args.bootstrap,
        seed=args.seed,
    )
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
