from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

if __package__ in {None, ""}:
    _PROJECT_ROOT = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(_PROJECT_ROOT))
    sys.path.insert(0, str(_PROJECT_ROOT / "src"))

from scripts.acquisition_analysis.model_comparison_reporting import (  # noqa: E402
    generate_model_comparison_report,
    validate_reporting_outputs,
)
from wax.acquisition.schema import load_model_comparison_config  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build statistics and publication figures for model comparison.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--validate", action="store_true", help="validate all generated tables and exports")
    parser.add_argument("--no-review-update", action="store_true", help="do not update WAX_latest_results_review.md")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_model_comparison_config(args.config)
    output = generate_model_comparison_report(config, update_review=not args.no_review_update)
    print(f"model-comparison report: {output}")
    if args.validate:
        print(json.dumps(validate_reporting_outputs(config), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
