"""Run the configured WaX-guided causal materials-discovery workflow."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import pandas as pd

from wax_causal_discovery.config import load_config
from wax_causal_discovery.workflow import run_analysis


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--output-root",
        type=Path,
        help="override the configured publication root (useful for verified staging runs)",
    )
    parser.add_argument(
        "--model-root",
        type=Path,
        help="override the configured compact replay root",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = load_config(args.config)

    def resolve(path: Path) -> Path:
        return path.resolve() if path.is_absolute() else (config.project_root / path).resolve()

    if args.output_root is not None:
        config = replace(config, output_root=resolve(args.output_root))
    if args.model_root is not None:
        config = replace(config, model_root=resolve(args.model_root))
    bundle = run_analysis(config)
    print(
        json.dumps(
            {
                "analysis_name": "wax_causal_discovery",
                "output_dir": str(bundle.output_dir),
                "tasks": list(bundle.statistics["tasks"]),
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
