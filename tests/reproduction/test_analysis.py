import numpy as np
import pandas as pd
import pytest

from scripts.analysis.model_ranking import model_comparisons
from scripts.analysis.occupancy import compute_occupancy_sweep
from scripts.analysis.regression import fit, shapley
from scripts.analysis.training_size import hierarchical_interval, random_baseline_summary


def test_unrelated_polymer_models_keep_sample_identities_and_mae_selection() -> None:
    rows = []
    for model, error in [("oak", 1.0), ("pine", 2.0), ("birch", 3.0)]:
        for index, target in enumerate([10.0, 20.0, 30.0]):
            rows.append(
                {
                    "task": "polymer_viscosity",
                    "protocol": "time_holdout",
                    "split_type": "temporal",
                    "subset": "future",
                    "model": model,
                    "fold": "winter",
                    "sample_id": f"batch-00{index}",
                    "true_value": target,
                    "predicted_value": target + error,
                }
            )
    predictions = pd.DataFrame(rows)
    actual = model_comparisons(
        predictions,
        family_candidates={"adaptive": ["oak", "pine"]},
        fixed_methods={"birch": "direct"},
    )
    assert actual.selected_model.tolist() == ["oak", "birch"]
    assert actual.mae.tolist() == [1.0, 3.0]
    assert actual["rank"].tolist() == [1.0, 2.0]
    changed = predictions.copy()
    changed.loc[changed.model.eq("pine") & changed.sample_id.eq("batch-000"), "sample_id"] = (
        "another-batch"
    )
    with pytest.raises(ValueError, match="identities"):
        model_comparisons(
            changed,
            family_candidates={"adaptive": ["oak", "pine"]},
            fixed_methods={"birch": "direct"},
        )


def test_unrelated_sensor_regression_closes_shapley_variance() -> None:
    rng = np.random.default_rng(12)
    x, z = rng.normal(size=(2, 80))
    frame = pd.DataFrame(
        {
            "acidity": x,
            "humidity": z,
            "viscosity": 2 + 3 * x - 4 * z,
            "laboratory": np.repeat(["north", "south"], 40),
        }
    )
    result = fit(frame, "viscosity", ["acidity", "humidity"], {"laboratory": "lab"})
    np.testing.assert_allclose(result.coefficients[["acidity", "humidity"]], [3, -4], atol=1e-12)
    assert result.r2 == pytest.approx(1)
    shares = shapley(
        frame,
        "viscosity",
        {"chemistry": ["acidity"], "weather": ["humidity"]},
        {"laboratory": "lab"},
    )
    assert sum(shares.values()) == pytest.approx(1)
    assert shares["residual"] == pytest.approx(0, abs=1e-12)


def test_repeat_bootstrap_rejects_identity_loss_and_balances_tasks() -> None:
    frame = pd.DataFrame(
        {
            "task_id": ["orchard"] * 3 + ["forest"] * 3,
            "repeat_id": [0, 1, 2] * 2,
            "loss": [1.0, 2.0, 3.0, 10.0, 20.0, 30.0],
        }
    )
    point, low, high, tasks, repeats = hierarchical_interval(
        frame, "loss", rng=np.random.default_rng(2), iterations=500
    )
    assert point == pytest.approx(11)
    assert low < point < high
    assert (tasks, repeats) == (2, 3)
    with pytest.raises(ValueError, match="balanced"):
        hierarchical_interval(frame.iloc[:-1], "loss", rng=np.random.default_rng(2), iterations=20)


def test_occupancy_accepts_unrelated_configured_group_names() -> None:
    rng = np.random.default_rng(4)
    frame = pd.DataFrame(
        {
            "Rx": rng.uniform(1, 4, 24),
            "Ry": rng.uniform(1, 8, 24),
            "orchard": np.repeat(["a", "b"], 12),
            "season": np.tile(["wet", "dry"], 12),
        }
    )
    result, _, _, weights, _ = compute_occupancy_sweep(
        frame,
        [0.5, 0.8, 0.9],
        weighting="weighted",
        group_columns=["orchard", "season"],
        bootstrap_replicates=100,
        seed=7,
    )
    assert weights.sum() == pytest.approx(24)
    assert (result.observed_count.diff().dropna() <= 0).all()
    assert (result.independence_null_lower95 <= result.independence_null_upper95).all()


def test_random_baseline_counts_one_run_once_across_failure_axes() -> None:
    rows = []
    for repeat in range(3):
        for axis in ["time", "space"]:
            rows.append(
                {
                    "task_id": "sensor_lag",
                    "display_method": "local_fit",
                    "model": "oak",
                    "training_fraction": 0.3,
                    "repeat_id": repeat,
                    "random_cv_mae": 1.0 + repeat,
                    "failure_axis": axis,
                }
            )
    result = random_baseline_summary(pd.DataFrame(rows), iterations=100, seed=2)
    assert result.repeat_count.iloc[0] == 3
    assert result.mean_random_cv_mae.iloc[0] == 2
