from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.data_processing.target_distributions import (  # noqa: E402,F401
    DATA_COLUMNS,
    SUMMARY_COLUMNS,
    build_group_distribution_data,
    build_argument_parser,
    generate_distribution_reports,
    load_group_partitions,
    render_group_plot,
    run_cli,
    summarize_group,
)


def main(argv: list[str] | None = None) -> int:
    return run_cli(argv, project_root=PROJECT_ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
