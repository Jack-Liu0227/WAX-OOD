"""Prepare public inputs under Model_Results, leaving the source datasets unchanged."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from scripts._shared.contracts import InputBundle

ROOT = Path(__file__).resolve().parents[2]


def output_path(raw: str | Path) -> Path:
    path = Path(raw).resolve()
    protected = (
        "OOD",
        "datasets",
        "models",
        "manuscript",
        "archive",
        "src",
        "scripts",
        "configs",
        "Model_Results/v1",
    )
    if path == ROOT or any(
        path == (ROOT / name).resolve() or path.is_relative_to((ROOT / name).resolve())
        for name in protected
    ):
        raise ValueError(f"Output overlaps protected input/code: {path}")
    return path


def main(argv: list[str] | None = None) -> int:
    selected = list(argv) if argv is not None else sys.argv[1:]
    if selected and selected[0] == 'diagnostics':
        from scripts.plotting.split_diagnostics import run_cli
        return run_cli(selected[1:], project_root=ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="step", required=True)
    from scripts.data_processing.generation import build_argument_parser, generate

    commands.add_parser("splits", parents=[build_argument_parser()], add_help=False)
    summaries = commands.add_parser("model-results", help="Collect four category CSV summaries")
    summaries.add_argument("--inputs", type=Path, default=ROOT / "Model_Results/v1")
    summaries.add_argument("--output-root", type=Path, default=ROOT / "Model_Results/summary")
    structures = commands.add_parser("structures", help="Convert one structure CSV to a new file")
    structures.add_argument("--input", type=Path, required=True)
    structures.add_argument("--output", type=Path, required=True)
    structures.add_argument("--column", default="structure_as_dict")
    representations = commands.add_parser(
        "representations", help="Cache configured feature vectors and projection"
    )
    representations.add_argument("--input", type=Path, required=True)
    representations.add_argument(
        "--backend", choices=("composition", "ofm", "text_embedding"), required=True
    )
    representations.add_argument("--structure-column", default="structure")
    representations.add_argument("--text-column", default="structure_description")
    representations.add_argument("--text-model", default="sentence-transformers/all-MiniLM-L6-v2")
    representations.add_argument("--seed", type=int, default=42)
    representations.add_argument(
        "--output-root", type=Path, default=ROOT / "Model_Results/processed/representation_cache"
    )
    diagnostics = commands.add_parser(
        "diagnostics", help="Plot target distributions for prepared splits"
    )
    diagnostics.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args(selected)
    if args.step == "splits":
        args.output_root = output_path(args.output_root)
        result = generate(args, project_root=ROOT)
        print(json.dumps({"generated": len(result), "outputs": result}, ensure_ascii=False))
    elif args.step == "model-results":
        from scripts.data_processing.model_results import summarize_model_results

        print(
            json.dumps(
                summarize_model_results(InputBundle(args.inputs), output_path(args.output_root))
            )
        )
    elif args.step == "structures":
        from scripts.data_processing.structure_conversion import rewrite_structure_column

        print(
            json.dumps(
                rewrite_structure_column(args.input, output_path(args.output), column=args.column)
            )
        )
    elif args.step == "representations":
        import pandas as pd

        from scripts.data_processing.representations import build_structure_representation

        result = build_structure_representation(
            pd.read_csv(args.input, dtype={"ID": str}),
            backend=args.backend,
            structure_column=args.structure_column,
            text_column=args.text_column,
            text_model=args.text_model,
            random_state=args.seed,
            cache_dir=output_path(args.output_root),
        )
        print(
            json.dumps(
                {
                    "rows": len(result.matrix),
                    "features": list(result.feature_names),
                    "metadata": result.metadata,
                }
            )
        )
    else:
        from scripts.plotting.split_diagnostics import run_cli

        return run_cli(args.arguments, project_root=ROOT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
