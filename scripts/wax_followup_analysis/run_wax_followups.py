from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from typing import Sequence

from scripts.wax_followup_analysis import FollowupConfig, run_followup_workflow


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate final WaX role, U-WaX sensitivity, and LOCO subgroup analyses."
    )
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--force", action="store_true", help="recompute cached analyses")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = FollowupConfig.default(args.project_root)
    if args.force:
        config = replace(config, force=True)
    output = run_followup_workflow(config)
    print(f"WaX follow-up outputs: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
