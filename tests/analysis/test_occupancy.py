from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
from scripts.analysis.occupancy import Q_VALUES, build_row_weights, compute_occupancy_sweep


def _synthetic_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "task_id": ["task_a", "task_a", "task_a", "task_b", "task_b", "task_b"],
            "protocol": ["p1", "p2", "p2", "p1", "p2", "p2"],
            "Rx": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "Ry": [6.0, 5.0, 4.0, 3.0, 2.0, 1.0],
        }
    )


def test_task_protocol_cells_have_equal_total_weight() -> None:
    frame = _synthetic_frame()
    weights, cell_sizes = build_row_weights(frame, ("task_id", "protocol"), "weighted")
    weighted = frame.assign(row_weight=weights)
    totals = weighted.groupby(["task_id", "protocol"], sort=True)["row_weight"].sum()
    assert totals.nunique() == 1
    assert totals.iloc[0] == 1.5
    assert weights.sum() == len(frame)
    assert cell_sizes.tolist() == [1, 2, 2, 1, 2, 2]


def test_weighted_bootstrap_is_reproducible_with_fixed_seed() -> None:
    frame = _synthetic_frame()
    first = compute_occupancy_sweep(
        frame,
        q_values=(0.5, 0.8),
        weighting="weighted",
        group_columns=("task_id", "protocol"),
        bootstrap_replicates=100,
        seed=42,
    )[0]
    second = compute_occupancy_sweep(
        frame,
        q_values=(0.5, 0.8),
        weighting="weighted",
        group_columns=("task_id", "protocol"),
        bootstrap_replicates=100,
        seed=42,
    )[0]
    pd.testing.assert_frame_equal(first, second)


def test_strict_exceedance_and_weighted_expected_ratio() -> None:
    frame = _synthetic_frame()
    results, high_x, high_y, weights, _ = compute_occupancy_sweep(
        frame,
        q_values=(0.5, 0.8),
        weighting="weighted",
        group_columns=("task_id", "protocol"),
        bootstrap_replicates=100,
        seed=42,
    )
    q80 = results.loc[np.isclose(results["q"], 0.8)].iloc[0]
    assert np.all((frame["Rx"].to_numpy() > q80["threshold_x"]) == high_x)
    assert np.all((frame["Ry"].to_numpy() > q80["threshold_y"]) == high_y)
    assert np.isclose(
        q80["expected_count_independent"], q80["n_high_x"] * q80["n_high_y"] / len(frame)
    )
    assert np.isclose(
        q80["occupancy_ratio"], q80["observed_count"] / q80["expected_count_independent"]
    )
    assert np.isclose(weights.sum(), len(frame))


def test_existing_unweighted_baselines_remain_stable() -> None:
    composition_path = (
        REPOSITORY_ROOT
        / "Model_Results/v1/reference/Figure_S2/source_data/Figure_S2a_composition.csv"
    )
    composition = pd.read_csv(composition_path, encoding="utf-8-sig")
    composition = composition.loc[composition["method_short"].ne("RandCV")].copy()
    composition_result = compute_occupancy_sweep(
        composition, Q_VALUES, weighting="unweighted", group_columns=("task_id", "method_short")
    )[0]
    composition_q80 = composition_result.loc[np.isclose(composition_result["q"], 0.8)].iloc[0]
    assert composition_q80["observed_count"] == 9
    assert composition_q80["expected_count_independent"] == 7.6
    assert composition_q80["independence_null_lower95"] == 3
    assert composition_q80["independence_null_upper95"] == 12
    eight_path = REPOSITORY_ROOT / "Model_Results/v1/support/framework/environment_severity_raw.csv"
    eight = pd.read_csv(eight_path, encoding="utf-8-sig")
    eight_result = compute_occupancy_sweep(
        eight, Q_VALUES, weighting="unweighted", group_columns=("task_id", "base_strategy")
    )[0]
    eight_q80 = eight_result.loc[np.isclose(eight_result["q"], 0.8)].iloc[0]
    assert eight_q80["observed_count"] == 1
    assert eight_q80["expected_count_independent"] == 3.2
    assert eight_q80["independence_null_lower95"] == 1
    assert eight_q80["independence_null_upper95"] == 6
