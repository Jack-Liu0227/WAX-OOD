from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

import pandas as pd

if __package__ in {None, ""}:
    _PROJECT_ROOT = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(_PROJECT_ROOT))
    sys.path.insert(0, str(_PROJECT_ROOT / "src"))

from scripts.wax_followup_analysis.config import FollowupConfig  # noqa: E402
from scripts.wax_followup_analysis.role_subgroup_workflow import (  # noqa: E402
    run_role_subgroup_workflow,
)
from scripts.wax_followup_analysis.roles import load_w1_role_tables  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build composition/processing LOCO source-cluster results from cached WaX."
    )
    parser.add_argument("--project-root", default=".")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = FollowupConfig.default(args.project_root)
    role_tables = load_w1_role_tables(config)
    cluster_path = config.source_data_dir / "cluster_wax.csv"
    if not cluster_path.is_file():
        raise FileNotFoundError(cluster_path)
    run_role_subgroup_workflow(
        config,
        w1_split=role_tables["role_split_wide"],
        cluster_wax=pd.read_csv(cluster_path),
    )
    print(config.role_subgroup_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
