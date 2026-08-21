"""Run the configured WaX-guided causal materials-discovery workflow."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from wax_causal_discovery.config import load_config
from wax_causal_discovery.workflow import run_analysis


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    bundle = run_analysis(load_config(args.config))
    print(
        json.dumps(
            {
                "analysis_name": "wax_causal_discovery",
                "output_dir": str(bundle.output_dir),
                "tasks": sorted(bundle.statistics["tasks"]),
                "wax_causal_regions": int(
                    (bundle.local_design_regions.get("status", pd.Series(dtype=str)) == "wax_causal_candidate").sum()
                ),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
