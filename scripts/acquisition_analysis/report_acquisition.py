from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from scripts.acquisition_analysis.reporting import (
    write_acquisition_reports,
    write_secondary_acquisition_report,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Summarize and plot a completed acquisition run.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--task-id", action="append", dest="task_ids")
    parser.add_argument("--secondary", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    output = (
        write_secondary_acquisition_report(args.run_dir)
        if args.secondary
        else write_acquisition_reports(args.run_dir, expected_tasks=args.task_ids)
    )
    print(f"acquisition report outputs: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
