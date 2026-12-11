"""Unit tests for Set-level Severity-Aware Bayesian Optimization (Set-SA-BO)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from campaign.adaptation import (
    compute_adaptive_exploration_weight,
)
from campaign.calibration import (
    AsymmetricCalibration,
    BidirectionalCalibration,
    CalibrationSettings,
    fit_asymmetric_calibration,
    fit_bidirectional_calibration,
)
from campaign.coverage import (
    prototype_coverage_gain,
    set_covariate_severity,
)
from campaign.data import prepare_data
from campaign.engine import CampaignSettings, UncertaintySettings, simulate
from campaign.policies import SET_POLICIES, select_set_batch
from campaign.severity import (
    directional_target_severity,
    set_target_severity,
    signed_target_severity,
)


def test_directional_target_severity() -> None:
    """Test directional extrapolation severity r_y^dir focusing on positive deviations."""
    reference_y = np.array([10.0, 20.0, 30.0, 40.0, 50.0])  # median = 30.0, den = 17.5
    candidates = np.array([10.0, 30.0, 47.5, 65.0])
    res = directional_target_severity(candidates, reference_y)

    assert res.denominator == pytest.approx(17.5)
    assert res.ratios[0] == pytest.approx(0.0)  # 10 <= 30
    assert res.ratios[1] == pytest.approx(0.0)  # 30 <= 30
    assert res.ratios[2] == pytest.approx(1.0)  # (47.5 - 30) / 17.5 = 1.0
    assert res.ratios[3] == pytest.approx(2.0)  # (65.0 - 30) / 17.5 = 2.0

    signed = signed_target_severity(candidates, reference_y)
    assert signed.ratios[0] == pytest.approx((10.0 - 30.0) / 17.5)
    assert signed.ratios[1] == pytest.approx(0.0)
    assert signed.ratios[2] == pytest.approx(1.0)
    assert signed.ratios[3] == pytest.approx(2.0)


def test_set_target_severity() -> None:
    """Test set-level Wasserstein target severity."""
    reference_y = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    # Exact match distribution
    r_y_same = set_target_severity(reference_y, reference_y)
    assert r_y_same == pytest.approx(0.0, abs=1e-5)

    # Shifted distribution
    shifted_y = reference_y + 20.0
    r_y_shifted = set_target_severity(shifted_y, reference_y)
    assert r_y_shifted > 0.0


def test_prototype_coverage_gain_submodularity() -> None:
    """Test prototype Wasserstein coverage gain produces valid positive marginal gains."""
    rng = np.random.default_rng(42)
    # 50 candidates in 3D feature space
    pool_x = rng.normal(0, 1, size=(50, 3))
    # 10 labeled samples
    labelled_x = rng.normal(0, 1, size=(10, 3))

    gains = prototype_coverage_gain(
        current_x=labelled_x,
        candidate_x=pool_x,
        pool_x=pool_x,
        k_proto=10,
        seed=42,
    )
    assert len(gains) == 50
    assert np.all(np.isfinite(gains))
    assert np.all(gains >= 0.0)
    assert np.max(gains) > 0.0


def test_set_covariate_severity() -> None:
    """Test set-level covariate shift calculation."""
    rng = np.random.default_rng(42)
    labelled_x = pd.DataFrame(rng.normal(0, 1, size=(20, 2)), columns=["x1", "x2"])
    # Pool close to labeled
    pool_close = pd.DataFrame(rng.normal(0, 1, size=(30, 2)), columns=["x1", "x2"])
    # Pool far away
    pool_far = pd.DataFrame(rng.normal(10, 1, size=(30, 2)), columns=["x1", "x2"])

    r_x_close = set_covariate_severity(labelled_x, pool_close)
    r_x_far = set_covariate_severity(labelled_x, pool_far)

    assert r_x_close >= 0.0
    assert r_x_far > r_x_close


def test_adaptive_exploration_weight() -> None:
    """Test adaptive weight wt ramp-up behavior."""
    # Under tau_low -> wt = 0
    assert compute_adaptive_exploration_weight(1.0, tau_low=1.15, tau_high=2.50) == 0.0
    assert compute_adaptive_exploration_weight(1.15, tau_low=1.15, tau_high=2.50) == 0.0

    # Above tau_high -> wt = rho_max
    assert compute_adaptive_exploration_weight(2.50, rho_max=0.35, tau_low=1.15, tau_high=2.50) == 0.35
    assert compute_adaptive_exploration_weight(3.50, rho_max=0.35, tau_low=1.15, tau_high=2.50) == 0.35

    # Intermediate value
    mid_rx = (1.15 + 2.50) / 2.0
    mid_wt = compute_adaptive_exploration_weight(mid_rx, rho_max=0.35, tau_low=1.15, tau_high=2.50)
    assert mid_wt == pytest.approx(0.35 / 2.0)


def test_fit_asymmetric_calibration() -> None:
    """Test disjoint fit_split / cal_split asymmetric conformal calibration."""
    rng = np.random.default_rng(123)
    n = 60
    sample_ids = [f"sample_{i}" for i in range(n)]
    y_true = rng.uniform(10, 50, size=n)
    # Under-predicting for high values (bias)
    y_base = y_true - 0.2 * np.maximum(y_true - 30.0, 0.0) + rng.normal(0, 1, size=n)
    sigma_base = np.full(n, 2.0)

    observations = pd.DataFrame({
        "sample_id": sample_ids,
        "split_type": ["random"] * n,
        "actual_y": y_true,
        "mu": y_base,
        "sigma_raw": sigma_base,
        "absolute_error": np.abs(y_true - y_base),
        "r_y_dir": np.maximum(0.0, y_base - np.median(y_true)) / 10.0,
    })

    settings = CalibrationSettings(level=0.90)

    cal, _ = fit_asymmetric_calibration(
        observations, settings, target_scale=10.0, seed=42,
    )

    assert isinstance(cal, AsymmetricCalibration)
    assert cal.q_lo > 0.0
    assert cal.q_hi > 0.0
    assert cal.lambda_y >= 0.0

    # Test prediction on new candidates
    mu_cand = np.array([25.0, 45.0])
    sigma_cand = np.array([2.0, 2.0])
    r_y_cand = np.array([0.0, 2.5])

    mu_adj, sigma_upper, low, high = cal.predict_interval(mu_cand, sigma_cand, r_y_cand)

    assert len(mu_adj) == 2
    assert np.all(high > low)
    assert np.all(sigma_upper > 0.0)
    # High r_y candidate should receive non-negative bias adjustment
    assert mu_adj[1] >= mu_cand[1]


def test_fit_bidirectional_calibration_and_continuous_slope() -> None:
    """Test signed bidirectional bias calibration and continuous OOF slope fitting."""
    rng = np.random.default_rng(404)
    n = 90
    sample_ids = [f"ceramic_{i}" for i in range(n)]
    r_signed = np.linspace(-2.5, 2.5, n)
    mu_base = 30.0 + 10.0 * r_signed
    # Bidirectional shrinkage bias (over-predicts low tail, under-predicts high tail) + heteroscedastic noise
    noise_scale = 0.5 * (1.0 + 1.8 * np.abs(r_signed))
    y_true = mu_base + 3.0 * r_signed + rng.normal(0.0, noise_scale)
    sigma_base = np.full(n, 0.5)

    observations = pd.DataFrame({
        "sample_id": sample_ids,
        "split_type": ["random"] * n,
        "actual_y": y_true,
        "mu": mu_base,
        "sigma_raw": sigma_base,
        "absolute_error": np.abs(y_true - mu_base),
        "r_y_signed": r_signed,
        "r_y_dir": np.maximum(0.0, r_signed),
    })

    for mode in ("oof_huber", "oof_winkler_continuous"):
        settings = CalibrationSettings(level=0.90, scale_fit_mode=mode, lambda_max=10.0)
        cal, _ = fit_bidirectional_calibration(observations, settings, target_scale=10.0, seed=11)
        assert isinstance(cal, BidirectionalCalibration)
        assert cal.lambda_y > 0.2
        assert cal.metadata["scale_fit_mode"] == mode
        assert cal.metadata["bias_mode"] == "isotonic_signed"

        mu_cand = np.array([10.0, 30.0, 50.0])
        sigma_cand = np.array([0.5, 0.5, 0.5])
        r_cand = np.array([-2.0, 0.0, 2.0])
        mu_adj, sigma_upper, low, high = cal.predict_interval(mu_cand, sigma_cand, r_cand)
        assert np.all(high > low)
        assert np.all(sigma_upper > 0.0)
        # Low tail corrected downward, high tail corrected upward
        assert mu_adj[0] < mu_cand[0]
        assert mu_adj[2] > mu_cand[2]
        # Tails wider than center due to positive continuous lambda_y
        assert (high[0] - low[0]) > (high[1] - low[1])
        assert (high[2] - low[2]) > (high[1] - low[1])


def test_select_set_batch() -> None:
    """Test greedy submodular joint acquisition and prototype coverage selection."""
    rng = np.random.default_rng(42)
    n_pool = 30
    ids = np.array([f"id_{i}" for i in range(n_pool)])
    ei_scores = rng.uniform(0.0, 5.0, size=n_pool)

    def dummy_gain_fn(_chosen: np.ndarray) -> np.ndarray:
        return np.ones(n_pool)

    # wt = 0.0 (pure EI)
    chosen_ei, reasons_ei = select_set_batch(
        ids=ids,
        acquisition_scores=ei_scores,
        prototype_gain_fn=dummy_gain_fn,
        batch_size=4,
        w_t=0.0,
    )
    assert len(chosen_ei) == 4
    # The top 4 EI indices should be selected
    expected_top4 = np.lexsort((ids, -ei_scores))[:4]
    assert np.array_equal(chosen_ei, expected_top4)
    assert all("set_exploitation" in r for r in reasons_ei)

    # wt = 0.35 (joint exploration)
    chosen_joint, reasons_joint = select_set_batch(
        ids=ids,
        acquisition_scores=ei_scores,
        prototype_gain_fn=dummy_gain_fn,
        batch_size=4,
        w_t=0.35,
    )
    assert len(chosen_joint) == 4
    assert len(np.unique(chosen_joint)) == 4
    assert len(reasons_joint) == 4


def test_simulate_set_policies_end_to_end() -> None:
    """Run simulate() across all SET_POLICIES on synthetic data and verify outputs."""
    rng = np.random.default_rng(2026)
    n_samples = 60
    n_features = 3
    x_data = rng.normal(0, 1, size=(n_samples, n_features))
    y_data = 2.0 * x_data[:, 0] - x_data[:, 1] + rng.normal(0, 0.2, size=n_samples)

    frame = pd.DataFrame({
        "id": [f"id_{i}" for i in range(n_samples)],
        "target": y_data,
        "f_0": x_data[:, 0],
        "f_1": x_data[:, 1],
        "f_2": x_data[:, 2],
    })

    spec = {
        "id_column": "id",
        "target": "target",
        "feature_roles": {"f_0": "composition", "f_1": "processing", "f_2": "processing"},
        "identity_columns": ["f_0", "f_1", "f_2"],
        "top_fraction": 0.15,
        "high_quantile": 0.70,
    }

    data = prepare_data(frame, spec)
    initial = np.arange(25)
    case = {"name": "syn_test", "scenario": "S1"}
    model_spec = {"name": "rf", "parameters": {"n_estimators": 10}}
    campaign_settings = CampaignSettings(rounds=2, batch_size=2)
    uncertainty_settings = UncertaintySettings()

    for policy in sorted(SET_POLICIES):
        res = simulate(
            data,
            initial,
            case=case,
            seed=42,
            policy_name=policy,
            model_spec=model_spec,
            settings=campaign_settings,
            uncertainty=uncertainty_settings,
        )
        assert len(res.selections) == 4
        assert len(res.rounds) == 3  # round 0, 1, 2
        assert "winkler_score" in res.selections.columns
        assert "w_t" in res.selections.columns
        assert "r_x_pool" in res.selections.columns
        assert "w_t" in res.rounds.columns
        assert "r_x_pool" in res.rounds.columns
