from __future__ import annotations

import pandas as pd

from scripts.acquisition_analysis.model_comparison_reporting import (
    _task_trajectory_source,
)


def test_task_trajectory_source_reuses_deduplicated_small_pool_budgets():
    rows = []
    for fold in (0, 1):
        for acquisition_seed, offset in ((101, 0.0), (211, 0.02)):
            trajectory_id = f"random-{fold}-{acquisition_seed}"
            for budget_count, relative_mae in (
                (0, 1.0),
                (1, 0.9 + offset),
                (2, 0.8 + offset),
                (4, 0.7 + offset),
            ):
                rows.append(
                    {
                        "trajectory_id": trajectory_id,
                        "task_id": "task",
                        "loco_cluster": fold,
                        "partition_seed": 17,
                        "model_name": "sklearn_rf",
                        "policy": "random",
                        "budget_count": budget_count,
                        "budget_fraction": budget_count / 8,
                        "pool_size_initial": 8,
                        "relative_mae": relative_mae,
                    }
                )

    source = _task_trajectory_source(
        pd.DataFrame(rows),
        (0.0, 0.05, 0.1, 0.2, 0.4),
    )

    five_percent = source.loc[source["budget_anchor"].eq(0.05)].iloc[0]
    ten_percent = source.loc[source["budget_anchor"].eq(0.1)].iloc[0]
    assert five_percent["mean_relative_mae"] == ten_percent["mean_relative_mae"]
    assert five_percent["mean_actual_budget_fraction"] == 0.125
    assert five_percent["block_count"] == 2
    assert five_percent["raw_trajectory_count"] == 4
    assert five_percent["repeat_count_per_block"] == 2
