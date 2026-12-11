"""Figure statistics retain paired identities and treat seeds as the replicate."""

import gzip
import json
import sqlite3

import numpy as np
import pandas as pd
import pytest

from scripts.campaign.figure_data import (
    initial_model_scorecard,
    paired_effects,
    paired_strategy_effects,
    seed_summary,
)


def test_seed_summary_does_not_count_models_as_independent_replicates():
    frame = pd.DataFrame({"group": ["optical"] * 6, "seed": [1, 1, 2, 2, 3, 3],
                          "value": [0, 2, 2, 4, 4, 6]})
    result = seed_summary(frame, ["group"], "value").iloc[0]
    assert result.n_seeds == 3
    assert result["mean"] == 3
    assert result["std"] == 2
    assert result.ci_low < result["mean"] < result.ci_high


def test_literal_factorial_effects_and_missing_pair_failure():
    frame = pd.DataFrame({
        "task_id": ["Ceramic-Response"] * 4, "model_id": ["smooth"] * 4,
        "acquisition_rule": ["ei"] * 4, "case": ["blank-region"] * 4,
        "scenario": ["S3"] * 4, "seed": [81] * 4,
        "policy": ["ei", "set_ry", "set_rx", "set_sa_bo"],
        "normalized_discovery_auc": [0.1, 0.2, 0.4, 0.6],
    })
    result = paired_effects(frame).iloc[0]
    np.testing.assert_allclose(result[["ry_gain", "rx_gain", "full_gain", "interaction"]]
                               .to_numpy(dtype=float), [0.1, 0.3, 0.5, 0.1])
    with pytest.raises(ValueError, match="all four policies"):
        paired_effects(frame.iloc[:-1])


def test_paired_strategy_effects_keep_literal_policy_to_ei_differences():
    policies = ["random", "greedy", "ei", "ucb", "ei_global", "set_ry_grid", "set_ry",
                "set_ry_bidir", "set_rx", "set_rx_fixed", "set_sa_bo"]
    frame = pd.DataFrame({
        "task_id": ["Optical-gap"] * len(policies), "model_id": ["ridge"] * len(policies),
        "acquisition_rule": ["ei"] * len(policies), "case": ["hidden-pore"] * len(policies),
        "scenario": ["S3"] * len(policies), "seed": [7] * len(policies),
        "policy": policies, "normalized_discovery_auc": [0.1, 0.2, 0.3, 0.4, 0.5,
                                                            0.55, 0.6, 0.65, 0.7, 0.8, 0.9],
    })
    result = paired_strategy_effects(frame)
    assert result.policy.tolist() == [policy for policy in policies if policy != "ei"]
    assert result.baseline.eq("ei").all()
    assert result.gain.tolist() == pytest.approx([-0.2, -0.1, 0.1, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6])
    with pytest.raises(ValueError, match="all 11 policies"):
        paired_strategy_effects(frame.loc[frame.policy.ne("ucb")])


def test_initial_scorecard_uses_saved_l0_predictions_and_retains_two_model_concordance(tmp_path):
    database = tmp_path / "runs.sqlite"
    metrics = []
    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE runs (run_key TEXT, calibration_observations BLOB)")
        for model, mean, auc_standard, auc_full in [
            ("interpolator", [1.0, 2.0], 0.8, 0.2),
            ("extrapolator", [-5.0, -6.0], 0.2, 0.8),
        ]:
            observations = pd.DataFrame({
                "sample_id": ["ceramic-1", "ceramic-2"], "mu": mean, "sigma_raw": 1.0,
                "actual_y": [1.0, 2.0], "target_denominator": 2.0, "round": 1,
                "split_type": ["frontier", "cluster"], "train_ids_sha256": "frozen-L0",
            })
            key = json.dumps(["Optical-gap", model, "ei", "hidden-region", 81, "set_ry"])
            connection.execute("INSERT INTO runs VALUES (?, ?)",
                               (key, gzip.compress(observations.to_csv(index=False).encode())))
            for policy, auc in (("ei", auc_standard), ("set_sa_bo", auc_full)):
                metrics.append({"task_id": "Optical-gap", "model_id": model,
                                "acquisition_rule": "ei", "case": "hidden-region", "seed": 81,
                                "policy": policy, "normalized_discovery_auc": auc})
    scores, concordance = initial_model_scorecard(database, pd.DataFrame(metrics))
    assert scores.initial_train_ids_sha256.eq("frozen-L0").all()
    assert concordance.n_models.eq(2).all()
    tau = concordance.set_index("policy").kendall_tau
    assert tau["ei"] == 1
    assert tau["set_sa_bo"] == -1
