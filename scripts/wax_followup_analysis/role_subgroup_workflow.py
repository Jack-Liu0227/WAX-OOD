from __future__ import annotations

import json

import pandas as pd

from .config import FollowupConfig
from .io import atomic_json, write_tables
from .role_subgroup_plots import (
    plot_cluster_role_burden,
    plot_cluster_role_contribution,
)
from .role_subgroups import (
    compute_role_subgroup_tables,
    validate_role_subgroup_tables,
)


README = """# Composition/processing LOCO subgroup results

This directory separates the existing LOCO source-cluster WaX relevance into
composition and processing feature roles without changing the optimal coupling.

## Figures

- `figures/figure_cluster_role_contribution.png`: the first two rows show the source
  cluster's composition and processing contribution divided by the fold-specific
  total `W_x`. The third row shows their sum, which recovers the original overall
  cluster-pooled relevance share.
- `figures/figure_cluster_role_burden.png`: the first two rows show the source
  cluster's within-role relevance share divided by its training mass share. The
  third row shows the original overall transport burden. Values above one indicate
  disproportionate transport workload within the displayed role or overall.

Rows are held-out test clusters and columns are source training clusters. Diagonal
cells are unavailable by LOCO construction. The figures include only Al, HEA and Ti,
because each has both composition and processing variables. Matbench steel and Steel
remain in the source tables and database for overall LOCO auditing, but are excluded
from this composition/processing comparison. Role-specific burdens are normalized
within each role and are not additive, so composition burden plus processing burden
does not equal total burden.

## Source data

- `source_data/source_sample_role_wax.csv`: source-sample relevance by physical role.
- `source_data/cluster_role_wax.csv`: cluster-level contribution and role burden.
- `source_data/cluster_role_audit.csv`: conservation, normalization and cache audits.

The same three tables are registered in `../data/wax_followups.duckdb`.

## Interpretation boundary

These values decompose relevance under the fixed optimal coupling. They are not
causal importance, prediction confidence, or guaranteed acquisition utility.
"""


def run_role_subgroup_workflow(
    config: FollowupConfig,
    *,
    w1_split: pd.DataFrame,
    cluster_wax: pd.DataFrame,
) -> tuple[dict[str, pd.DataFrame], dict[str, object]]:
    for directory in (
        config.role_subgroup_root,
        config.role_subgroup_source_data_dir,
        config.role_subgroup_figure_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)

    tables = compute_role_subgroup_tables(config, w1_split, cluster_wax)
    validation = validate_role_subgroup_tables(tables)
    validation.update(
        {
            "analysis_id": config.analysis_id,
            "distance_definition": "W1(p=1,q=2)",
            "figure_rows": ["composition", "process", "total"],
            "figure_x_spaces": ["Al", "HEA", "Ti"],
            "excluded_from_role_comparison_figures": ["Matbench steel", "Steel"],
            "total_contribution_definition": "overall cluster relevance / fold W_x",
            "total_burden_definition": (
                "overall cluster relevance share / source training mass share"
            ),
            "shared_x_task_groups": json.dumps(
                {
                    "Al": ["al_uts"],
                    "HEA": ["hea_el", "hea_uts"],
                    "Matbench steel": ["matbench_steel_ys"],
                    "Steel": ["steel_el", "steel_uts"],
                    "Ti": ["ti_el", "ti_uts"],
                },
                sort_keys=True,
            ),
        }
    )
    write_tables(
        config,
        tables,
        source_data_dir=config.role_subgroup_source_data_dir,
    )
    plot_cluster_role_contribution(
        tables["cluster_role_wax"],
        config.role_subgroup_figure_dir / "figure_cluster_role_contribution.png",
    )
    plot_cluster_role_burden(
        tables["cluster_role_wax"],
        config.role_subgroup_figure_dir / "figure_cluster_role_burden.png",
    )
    (config.role_subgroup_root / "README.md").write_text(README, encoding="utf-8")
    atomic_json(config.role_subgroup_root / "validation_summary.json", validation)
    return tables, validation
