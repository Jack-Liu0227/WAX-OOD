"""Design full-vector alloy candidates and publish experiment-ready reports."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from wax_causal_discovery.novel_config import load_novel_design_config
from wax_causal_discovery.novel_workflow import (
    refresh_novelty_audit_from_retained,
    render_novel_reports_from_retained,
    run_novel_design,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--no-reports",
        action="store_true",
        help="fit/select and retain compact audit artifacts without rendering reports",
    )
    mode.add_argument(
        "--reports-only",
        action="store_true",
        help="render reports from the two retained candidate CSVs without regenerating pools",
    )
    mode.add_argument(
        "--refresh-audit",
        action="store_true",
        help="refresh novelty-search queries for retained candidates without regenerating pools",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_novel_design_config(args.config)
    if args.refresh_audit:
        path = refresh_novelty_audit_from_retained(config)
        print(json.dumps({"novelty_audit": str(path)}, indent=2))
        return 0
    if args.reports_only:
        generated = render_novel_reports_from_retained(config)
        print(json.dumps({"generated": [str(path) for path in generated]}, indent=2))
        return 0
    result = run_novel_design(config, render_reports=not args.no_reports)
    print(
        json.dumps(
            {
                "single_candidates": len(result.single_candidates),
                "pareto_candidates": len(result.pareto_candidates),
                "models": [str(path) for path in result.models],
                "generated": [str(path) for path in result.generated],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
