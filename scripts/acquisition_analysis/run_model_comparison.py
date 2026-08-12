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

from wax.acquisition.runner import (  # noqa: E402
    run_model_comparison,
    smoke_validate_models,
    validate_model_comparison,
)
from wax.acquisition.schema import load_model_comparison_config  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the full-factorial five-model WaX acquisition comparison."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command, help_text in (
        ("plan", "validate the fixed design and print expected work"),
        ("smoke", "validate real manifests and finite five-model committee predictions"),
        ("tune", "run/resume T0-only tuning and stop before acquisition"),
        ("run", "run/resume the complete acquisition experiment"),
        ("validate", "validate completed output tables and invariants"),
    ):
        child = subparsers.add_parser(command, help=help_text)
        child.add_argument("--config", required=True, help="model-comparison YAML config")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_model_comparison_config(args.config)
    if args.command == "plan":
        print(
            json.dumps(
                {
                    "config_hash": config.config_hash,
                    "models": list(config.models),
                    "policies": list(config.policies),
                    "task_count": len(config.task_ids),
                    "fold_count": len(config.folds),
                    "partition_count": len(config.partition.partition_seeds),
                    "committee_size": len(config.committee.seeds),
                    "expected_trajectory_count": config.expected_trajectory_count,
                    "output_dir": str(config.output_dir),
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    if args.command == "validate":
        print(json.dumps(validate_model_comparison(config), indent=2, sort_keys=True))
        return 0
    if args.command == "smoke":
        print(json.dumps(smoke_validate_models(config), indent=2, sort_keys=True))
        return 0
    output = run_model_comparison(config, tune_only=args.command == "tune")
    print(f"model-comparison outputs: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
