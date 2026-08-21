"""CLI for the composition-only elastic-modulus representation audit."""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
for import_root in (PROJECT_ROOT, SRC_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from scripts.elastic_modulus_rx_analysis.config import load_config  # noqa: E402
from scripts.elastic_modulus_rx_analysis.workflow import run_analysis  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "elastic_modulus_rx_analysis.yaml",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--smoke", action="store_true", help="run a 300-row protocol smoke test")
    parser.add_argument(
        "--skip-structural",
        action="store_true",
        help="skip conditional OFM/local-structure diagnostics (smoke/diagnostic use only)",
    )
    return parser


def _smoke_config(config):
    output = (config.output_dir.parent / "smoke").resolve(strict=False)
    input_dir = output / "_inputs"
    input_dir.mkdir(parents=True, exist_ok=True)
    tasks = []
    for task in config.tasks:
        frame = pd.read_csv(task.data_path).head(300)
        path = input_dir / task.data_path.name
        frame.to_csv(path, index=False, encoding="utf-8")
        tasks.append(replace(task, data_path=path))
    split = replace(
        config.split_settings,
        loco_cluster_count=3,
        sparse_candidate_pool_size=50,
        sparse_cluster_count=3,
        pca_components=10,
    )
    inference = replace(
        config.inference,
        bootstrap_replicates=20,
        permutation_replicates=50,
        max_pair_draws=2_000,
        bootstrap_pair_draws=64,
        permutation_pair_pool=2_000,
        structural_bootstrap_replicates=20,
    )
    return replace(
        config,
        output_dir=output,
        splits_dir=output / "splits",
        tasks=tuple(tasks),
        split_settings=split,
        inference=inference,
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    if args.output_dir is not None:
        output = args.output_dir.resolve(strict=False)
        config = replace(config, output_dir=output, splits_dir=output / "splits")
    if args.smoke:
        config = _smoke_config(config)
    output = run_analysis(config, run_structural=not args.skip_structural and not args.smoke)
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
