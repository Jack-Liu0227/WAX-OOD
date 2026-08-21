"""Export WaX attribution sensitivity for independent target-tail fractions."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from severity_map.extrapolation_sensitivity import (
    DEFAULT_ANALYSIS_ID,
    DEFAULT_THRESHOLDS,
    export_sensitivity_bundle,
    parse_thresholds,
    prepare_sensitivity_analysis,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB = PROJECT_ROOT / "wax_error_relationship" / "data" / "results.duckdb"
DEFAULT_OUTPUT = (
    PROJECT_ROOT
    / "output"
    / "paper_figures"
    / "wx_wy_wax_extrapolation_thresholds"
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--analysis-id", default=DEFAULT_ANALYSIS_ID)
    parser.add_argument(
        "--thresholds",
        default=",".join(str(value) for value in DEFAULT_THRESHOLDS),
        help="Ascending comma-separated target-tail fractions",
    )
    parser.add_argument("--sample-map-feature-limit", type=int, default=15)
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    thresholds = parse_thresholds(args.thresholds)
    bundle = prepare_sensitivity_analysis(
        PROJECT_ROOT,
        args.db,
        args.analysis_id,
        thresholds,
        args.sample_map_feature_limit,
    )
    outputs = export_sensitivity_bundle(bundle, args.output_dir, args.dpi)
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "thresholds": list(thresholds),
                "figure_count": len([path for path in outputs if path.suffix == ".png"]),
                "summary_rows": len(bundle.summary),
                "audit_20pct": bundle.audit_20pct,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
