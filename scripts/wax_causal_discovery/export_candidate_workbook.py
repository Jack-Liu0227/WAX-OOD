"""Export predicted material candidates to one shareable Excel workbook."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from wax_causal_discovery.candidate_workbook import (
    CandidateWorkbookDataset,
    CandidateWorkbookTask,
    build_candidate_workbook,
)
from wax_causal_discovery.config import AnalysisConfig, load_config

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "wax_causal_discovery" / "all_tasks.yaml"
DEFAULT_INPUT_ROOT = (
    PROJECT_ROOT / "output" / "paper_figures" / "wax_causal_discovery" / "novel_design"
)
DEFAULT_OUTPUT = DEFAULT_INPUT_ROOT / "candinates" / "wax_candidate_results.xlsx"

# Display order and labels are workflow presentation choices, not reusable library assumptions.
_SHEET_LAYOUT = (
    ("hea", "HEA", None),
    ("steel", "Steel", None),
    ("matbench_steel", "Matbench Steel", "composition"),
    ("ti", "Titanium", None),
    ("al", "Aluminum", None),
)


def _dataset_specs(config: AnalysisConfig) -> tuple[CandidateWorkbookDataset, ...]:
    configured = {dataset.dataset_id: dataset for dataset in config.datasets}
    required = [dataset_id for dataset_id, _, _ in _SHEET_LAYOUT]
    missing = [dataset_id for dataset_id in required if dataset_id not in configured]
    if missing:
        raise ValueError(
            "candidate workbook config is missing datasets: " + ", ".join(missing)
        )
    return tuple(
        CandidateWorkbookDataset(
            dataset_id=dataset_id,
            source_path=configured[dataset_id].path,
            sheet_name=sheet_name,
            sample_id_column=configured[dataset_id].sample_id_column,
            tasks=tuple(
                CandidateWorkbookTask(
                    task_id=task.task_id,
                    target_column=task.target_column,
                    objective=task.objective,
                )
                for task in configured[dataset_id].tasks
            ),
            composition_string_column=composition_string_column,
        )
        for dataset_id, sheet_name, composition_string_column in _SHEET_LAYOUT
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Export Pareto and single-property candidates to one validated Excel workbook."
        )
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--pareto-candidates",
        type=Path,
        default=DEFAULT_INPUT_ROOT / "pareto_candidates.csv",
    )
    parser.add_argument(
        "--single-property-candidates",
        type=Path,
        default=DEFAULT_INPUT_ROOT / "single_property_candidates.csv",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--composition-tolerance",
        type=float,
        default=0.01,
        help="Maximum absolute deviation from 100 in percentage points (default: 0.01).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    config = load_config(args.config)
    output_path = build_candidate_workbook(
        candidate_paths=(args.pareto_candidates, args.single_property_candidates),
        datasets=_dataset_specs(config),
        output_path=args.output,
        composition_tolerance=args.composition_tolerance,
    )
    print(f"Exported candidate workbook: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
