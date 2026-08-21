from __future__ import annotations

import argparse
from pathlib import Path

from .local_support_reporting import write_local_support_report


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build the task-equal local-support report.")
    parser.add_argument(
        "--database",
        type=Path,
        default=PROJECT_ROOT / "output" / "ood_wax_error" / "local_support.duckdb",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "output" / "ood_wax_error",
    )
    parser.add_argument("--analysis-prefix", default="local_support_v3")
    parser.add_argument("--bootstrap", type=int, default=2_000)
    parser.add_argument("--min-environment-n", type=int, default=10)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    output = write_local_support_report(
        args.database,
        args.output_dir,
        analysis_prefix=args.analysis_prefix,
        bootstrap=args.bootstrap,
        min_environment_n=args.min_environment_n,
    )
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
