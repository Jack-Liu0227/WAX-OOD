"""Synthetic dataset-agnostic tests for the campaign package ensuring zero leakage and correct contracts."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits

from campaign import (
    CampaignSettings,
    compute_coverage,
    compute_drift_trajectory,
    error_diagnostics,
    initial_indices,
    make_cases,
    paired_comparisons,
    prepare_data,
    simulate,
    summarize_campaign,
)
from campaign.policies import (
    create_policy,
)


@pytest.fixture
def synthetic_spec():
    return {
        "id_column": "specimen_id",
        "target": "dielectric_constant",
        "property_columns": ["dielectric_constant", "loss_tangent"],
        "feature_roles": {
            "ceramic_grain_size": "composition",
            "sintering_temp": "processing",
            "dwell_time": "processing",
        },
        "identity_columns": [
            "ceramic_grain_size",
            "sintering_temp",
            "dwell_time",
            "fabrication_route",
        ],
        "top_fraction": 0.10,
        "high_quantile": 0.80,
        "clusters": {"count": 3, "seed": 42, "n_init": 10},
    }


@pytest.fixture
def synthetic_frame():
    rng = np.random.default_rng(12345)
    n = 60
    ids = [f"CERAMIC_{i:03d}" for i in range(n)]
    grain = rng.uniform(0.1, 5.0, size=n)
    temp = rng.uniform(1000, 1400, size=n)
    dwell = rng.uniform(1.0, 6.0, size=n)
    # Target property depends on features
    target = 20.0 + 5.0 * grain + 0.05 * (temp - 1000) + 1.5 * dwell + rng.normal(0, 0.5, size=n)
    loss = rng.uniform(0.001, 0.05, size=n)
    route = ["spark_plasma" if i % 2 == 0 else "hot_press" for i in range(n)]

    return pd.DataFrame({
        "specimen_id": ids,
        "ceramic_grain_size": grain,
        "sintering_temp": temp,
        "dwell_time": dwell,
        "fabrication_route": route,
        "dielectric_constant": target,
        "loss_tangent": loss,
    })


def test_prepare_data_deduplication_and_provenance(synthetic_frame, synthetic_spec):
    # Append duplicate measurement
    dup = synthetic_frame.iloc[[0]].copy()
    dup["specimen_id"] = "CERAMIC_DUP_0"
    dup["dielectric_constant"] += 4.0  # Measured higher on repeat
    combined = pd.concat([synthetic_frame, dup], ignore_index=True)

    with threadpool_limits(limits=1):
        data = prepare_data(combined, synthetic_spec)

    assert len(data.ids) == 60  # Deduplicated back to unique identities
    assert data.provenance.iloc[0]["repeat_count"] == 2
    assert "CERAMIC_DUP_0" in data.provenance.iloc[0]["source_ids"]
    assert data.targets[0] == pytest.approx(synthetic_frame.iloc[0]["dielectric_constant"] + 2.0)
    assert len(np.unique(data.clusters)) == 3
    assert int(data.top.sum()) == 6  # 10% of 60


def test_prepare_data_boundary_validations(synthetic_frame, synthetic_spec):
    # Reject missing required identity
    bad_spec = synthetic_spec.copy()
    bad_spec["identity_columns"] = ["ceramic_grain_size"]
    with pytest.raises(ValueError, match="Identity columns must include"):
        prepare_data(synthetic_frame, bad_spec)

    # Reject target leakage in features
    leak_spec = synthetic_spec.copy()
    leak_spec["feature_roles"] = {**synthetic_spec["feature_roles"], "dielectric_constant": "processing"}
    with pytest.raises(ValueError, match="Target and property columns"):
        prepare_data(synthetic_frame, leak_spec)

    # Reject NaN in identity columns
    nan_id_frame = synthetic_frame.copy()
    nan_id_frame.loc[0, "fabrication_route"] = np.nan
    with pytest.raises(ValueError, match="Missing values in identity columns"):
        prepare_data(nan_id_frame, synthetic_spec)

    # Reject non-finite target
    nan_target_frame = synthetic_frame.copy()
    nan_target_frame.loc[0, "dielectric_constant"] = np.nan
    with pytest.raises(ValueError, match="Campaign features and target must contain finite"):
        prepare_data(nan_target_frame, synthetic_spec)


def test_scenario_generation_and_initial_partition(synthetic_frame, synthetic_spec):
    with threadpool_limits(limits=1):
        data = prepare_data(synthetic_frame, synthetic_spec)

    cases, _skipped = make_cases(data, batch_size=3, scenarios=("S1", "S2", "S3"))
    assert any(c["scenario"] == "S1" for c in cases)
    assert any(c["scenario"] == "S2" for c in cases)
    assert any(c["scenario"] == "S3" for c in cases)

    for case in cases:
        init_idx = initial_indices(data, case, seed=1, initial_fraction=0.30, min_samples=3)
        assert len(init_idx) > 3
        # L0 must never contain top alloys
        assert not data.top[init_idx].any()
        if case["scenario"] == "S1":
            assert not data.high[init_idx].any()
        else:
            hidden = case["hidden_cluster"]
            assert not np.any(data.clusters[init_idx] == hidden)
            if case["scenario"] == "S3":
                assert not data.high[init_idx].any()


def test_coverage_scorer_unaffected_by_unmeasured_outliers():
    labelled = pd.DataFrame({"feat_1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]})
    # Single candidate near labelled
    cand_near = pd.DataFrame({"feat_1": [3.5]})
    cov_near = compute_coverage(labelled, cand_near, neighbors=2, quantile=0.95)

    # Candidate with extreme outlier
    cand_with_outlier = pd.DataFrame({"feat_1": [3.5, 100000.0]})
    cov_outlier = compute_coverage(labelled, cand_with_outlier, neighbors=2, quantile=0.95)

    assert cov_near.ratios[0] == pytest.approx(cov_outlier.ratios[0])
    assert cov_near.threshold == pytest.approx(cov_outlier.threshold)
    assert cov_near.loo_median_distance == pytest.approx(cov_outlier.loo_median_distance)
    assert cov_outlier.covered[0] and not cov_outlier.covered[1]


def test_policies_and_cluster_diversity():
    ids = np.array([f"C_{i}" for i in range(6)])
    mu = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0])
    sigma = np.array([1.0, 2.0, 1.0, 2.0, 1.0, 2.0])
    ratios = np.array([0.5, 0.8, 1.2, 1.5, 2.0, 2.5])
    # 0, 1 covered; 2, 3, 4, 5 uncovered
    covered = np.array([True, True, False, False, False, False])
    # Clusters: candidates 4 and 5 share cluster 1; candidate 3 is in cluster 2
    clusters = np.array([0, 0, 0, 2, 1, 1])

    rng = np.random.default_rng(42)

    # Random
    p_rand = create_policy("random")
    b_rand, _ = p_rand.select_batch(ids, mu, sigma, ratios, covered, clusters, batch_size=2, incumbent=25.0, rng=rng)
    assert len(b_rand) == 2

    # Greedy
    p_greedy = create_policy("greedy")
    b_greedy, _ = p_greedy.select_batch(ids, mu, sigma, ratios, covered, clusters, batch_size=2, incumbent=25.0, rng=rng)
    np.testing.assert_array_equal(b_greedy, [5, 4])

    # UCB
    p_ucb = create_policy("ucb", kappa=2.0)
    b_ucb, _ = p_ucb.select_batch(ids, mu, sigma, ratios, covered, clusters, batch_size=2, incumbent=25.0, rng=rng)
    np.testing.assert_array_equal(b_ucb, [5, 4])

    # EI
    p_ei = create_policy("ei")
    b_ei, _ = p_ei.select_batch(ids, mu, sigma, ratios, covered, clusters, batch_size=2, incumbent=25.0, rng=rng)
    np.testing.assert_array_equal(b_ei, [5, 4])

    # Coverage-aware batch acquisition with cluster diversity (max 1 per cluster in uncovered)
    # If quota=2 uncovered: highest mu uncovered is 5 (cluster 1, mu=60). Next is 4 (cluster 1, mu=50, skipped!),
    # then 3 (cluster 2, mu=40, chosen!).
    p_sa = create_policy("state_aware", kappa=1.0, rho=0.5, max_per_cluster=1)
    b_sa, _reasons = p_sa.select_batch(ids, mu, sigma, ratios, covered, clusters, batch_size=4, incumbent=25.0, rng=rng)
    # 2 uncovered (5 and 3), 2 covered (1 and 0)
    assert set(b_sa[:2]) == {5, 3}  # 4 was skipped due to cluster 1 diversity!
    assert 4 not in b_sa[:2]


def test_simulation_closed_loop_and_metrics(synthetic_frame, synthetic_spec):
    with threadpool_limits(limits=1):
        data = prepare_data(synthetic_frame, synthetic_spec)

    case = {"case": "S1_top20", "scenario": "S1", "hidden_cluster": None}
    initial = initial_indices(data, case, seed=42, initial_fraction=0.30, min_samples=3)

    settings = CampaignSettings(
        batch_size=3,
        rounds=3,
        initial_fraction=0.30,
        pool_budget_fraction=0.50,
        neighbors=3,
        coverage_quantile=0.95,
        exploration_fraction=0.33,
    )

    model_spec = {"name": "rf", "parameters": {"n_estimators": 10, "max_depth": 3}}

    result = simulate(
        data,
        initial,
        case=case,
        seed=1,
        policy_name="state_aware",
        model_spec=model_spec,
        settings=settings,
        record_scores=True,
    )

    assert len(result.selections) == 9  # 3 rounds * 3 batch_size
    assert result.selections["sample_id"].is_unique
    assert not set(data.ids[initial]).intersection(result.selections["sample_id"])

    # Verify metrics
    summary = summarize_campaign(result.rounds, result.selections)
    assert len(summary) == 1
    assert 0.0 <= summary.iloc[0]["normalized_discovery_auc"] <= 1.0

    diag = error_diagnostics(result.selections)
    assert len(diag) > 0

    drift = compute_drift_trajectory(data, result.rounds, result.selections)
    assert len(drift) > 0
    assert "Rx" in drift.columns and "Ry" in drift.columns


def test_paired_comparisons_and_p_adjustment():
    # Construct artificial metrics table across seeds
    rows = []
    cases = ["S1_top20", "S2_cluster_1"]
    for case in cases:
        for seed in range(1, 11):
            rows.append({"case": case, "scenario": "S1", "hidden_cluster": None, "seed": seed, "policy": "state_aware", "normalized_discovery_auc": 0.60 + 0.01 * seed})
            rows.append({"case": case, "scenario": "S1", "hidden_cluster": None, "seed": seed, "policy": "ucb", "normalized_discovery_auc": 0.50 + 0.01 * seed})
            rows.append({"case": case, "scenario": "S1", "hidden_cluster": None, "seed": seed, "policy": "greedy", "normalized_discovery_auc": 0.45 + 0.01 * seed})

    metrics_df = pd.DataFrame(rows)
    comp_df = paired_comparisons(metrics_df, target_policy="state_aware", comparators=("ucb", "greedy"))

    assert len(comp_df) == 4  # 2 cases * 2 comparators
    assert (comp_df["mean_auc_difference"] > 0).all()
    assert (comp_df["median_bootstrap_95_low"] > 0).all()
    assert "holm_adjusted_p" in comp_df.columns
    assert "bh_fdr_p" in comp_df.columns
