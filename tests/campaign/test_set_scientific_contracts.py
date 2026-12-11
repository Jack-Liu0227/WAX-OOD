"""Literal transport and calibration behaviors, independent of alloy task identities."""

import json

import numpy as np
import pandas as pd
import pytest

from campaign.calibration import (
    CalibrationSettings,
    collect_observations,
    fit_asymmetric_calibration,
    fit_bidirectional_calibration,
    internal_splits,
)
from campaign.coverage import build_prototype_coverage, set_covariate_transport
from campaign.engine import SetLevelSettings, UncertaintySettings
from campaign.policies import select_set_batch


def test_set_transport_matches_literal_wasserstein_on_uncompressed_support():
    labelled = pd.DataFrame({"pore_volume": [0.0, 0.0, 2.0, 2.0]})
    query = pd.DataFrame({"pore_volume": [2.0, 4.0]})
    result = set_covariate_transport(labelled, query, baseline=1.0, prototype_count=8)
    assert result.distance == pytest.approx(2.0)
    assert result.ratio == pytest.approx(2.0)
    assert result.baseline == 1.0


def test_prototype_gains_obey_literal_diminishing_returns_and_island_selection():
    labelled = np.array([[0.0]])
    pool = np.array([[2.0], [10.0]])
    surface = build_prototype_coverage(labelled, pool, pool)
    np.testing.assert_allclose(surface.gains(np.array([], dtype=int)), [2.0, 5.0])
    np.testing.assert_allclose(surface.gains(np.array([0])), [0.0, 4.0])
    assert surface.cost(np.array([], dtype=int)) == pytest.approx(6.0)
    assert surface.cost(np.array([1])) == pytest.approx(1.0)
    selected, _ = select_set_batch(np.array(["edge", "island"]), np.array([1.0, 0.0]),
                                  surface.gains, 1, 0.8)
    np.testing.assert_array_equal(selected, [1])


def _calibration_observations():
    rng = np.random.default_rng(702)
    severity = np.linspace(0, 4, 80)
    mean = 5 + severity
    actual = mean + 2 * severity + rng.normal(0, 0.8, len(mean))
    return pd.DataFrame({
        "sample_id": [f"ceramic-{i}" for i in range(len(mean))],
        "mu": mean, "actual_y": actual, "sigma_raw": np.ones(len(mean)),
        "absolute_error": np.abs(actual - mean),
        "r_y_dir": severity,
        "r_y_signed": severity - 2.0,
    })


def test_calibration_ids_cannot_change_bias_or_cv_scale_and_repeats_do_not_multiply_scores():
    observations = _calibration_observations()
    settings = CalibrationSettings()
    original, annotated = fit_asymmetric_calibration(observations, settings, target_scale=2, seed=13)
    mutated = observations.copy()
    calibration_ids = set(annotated.loc[annotated.calibration_role.eq("cal_split"), "sample_id"])
    mutated.loc[mutated.sample_id.isin(calibration_ids), "actual_y"] += 50
    mutated["absolute_error"] = np.abs(mutated.actual_y - mutated.mu)
    changed, _ = fit_asymmetric_calibration(mutated, settings, target_scale=2, seed=13)
    np.testing.assert_allclose(changed.bias_model.y_thresholds_, original.bias_model.y_thresholds_)
    assert changed.lambda_y == original.lambda_y
    assert changed.metadata["lambda_cv_scores"] == original.metadata["lambda_cv_scores"]
    assert changed.q_hi > original.q_hi
    assert original.metadata["finite_sample_quantile"]
    assert original.metadata["coverage_guarantee"].startswith("none_under_adaptive")
    assert original.metadata["scale_fit_mode"] == "oof_huber"
    repeated, _ = fit_asymmetric_calibration(pd.concat([observations] * 3), settings,
                                             target_scale=2, seed=13)
    assert repeated.lambda_y == pytest.approx(original.lambda_y, abs=1e-12)
    assert repeated.q_hi == pytest.approx(original.q_hi)
    assert repeated.q_lo == pytest.approx(original.q_lo)

    grid_settings = CalibrationSettings(scale_fit_mode="grid_cv")
    grid_cal, _ = fit_asymmetric_calibration(observations, grid_settings, target_scale=2, seed=13)
    assert len(json.loads(grid_cal.metadata["lambda_cv_scores"])) == len(grid_settings.lambda_grid)

    bidir_orig, bidir_ann = fit_bidirectional_calibration(
        observations, settings, target_scale=2, seed=13,
    )
    bidir_cal_ids = set(bidir_ann.loc[bidir_ann.calibration_role.eq("cal_split"), "sample_id"])
    bidir_mut = observations.copy()
    bidir_mut.loc[bidir_mut.sample_id.isin(bidir_cal_ids), "actual_y"] += 50
    bidir_mut["absolute_error"] = np.abs(bidir_mut.actual_y - bidir_mut.mu)
    bidir_chg, _ = fit_bidirectional_calibration(bidir_mut, settings, target_scale=2, seed=13)
    np.testing.assert_allclose(
        bidir_chg.bias_model.y_thresholds_, bidir_orig.bias_model.y_thresholds_,
    )
    assert bidir_chg.lambda_y == bidir_orig.lambda_y
    assert bidir_chg.q_hi > bidir_orig.q_hi


def test_invalid_transport_and_exploration_settings_are_rejected():
    with pytest.raises(ValueError, match="finite"):
        set_covariate_transport(pd.DataFrame({"p": [0, 1, 2, 3]}), pd.DataFrame({"p": [np.nan]}))
    with pytest.raises(ValueError, match="ordered"):
        SetLevelSettings(tau_low=3, tau_high=2)
    parsed = UncertaintySettings.from_dict({"set_level": {"rho_max": 0.4, "prototype_count": 16}})
    assert parsed.set_level.rho_max == 0.4
    assert parsed.set_level.prototype_count == 16


def test_constant_frontier_training_split_is_recorded_and_usable_splits_survive():
    features = pd.DataFrame({"porosity_index": np.r_[np.linspace(0, 1, 18),
                                                       np.linspace(10, 15, 6)]})
    targets = np.r_[np.zeros(18), np.arange(1.0, 7.0)]
    ids = np.asarray([f"ceramic-{index:02}" for index in range(len(targets))])
    settings = CalibrationSettings(cluster_count=2, random_folds=2)

    splits = internal_splits(features, targets, ids, settings, seed=1, neighbors=2)
    skipped_frontiers = [split for split in splits if split[0] == "frontier" and split[4]]
    assert [(split[1], split[4]) for split in skipped_frontiers] == [
        ("0.3", "constant_internal_training_target")
    ]
    assert {split[0] for split in splits if not split[4]} == {"frontier", "cluster", "random"}

    observations = collect_observations(
        features, targets, ids, {"name": "rf", "parameters": {"n_estimators": 4}},
        settings, seed=1, neighbors=2,
    )
    skipped = observations.loc[observations.split_status.eq("skipped")]
    assert list(zip(skipped.split_type, skipped.split_id, skipped.split_skip_reason)) == [
        ("frontier", "0.3", "constant_internal_training_target"),
        ("cluster", "1", "constant_internal_training_target"),
    ]
    used = observations.loc[observations.split_status.eq("used")]
    assert used.groupby("split_type").sample_id.nunique().gt(0).all()
    assert used.n_internal_train_target_unique.min() > 1
    assert len(json.loads(skipped.iloc[0].held_out_ids)) > 0

    calibration = _calibration_observations()
    calibration["split_status"] = "used"
    calibration = pd.concat([calibration, skipped.iloc[[0]]], ignore_index=True, sort=False)
    _, annotated = fit_asymmetric_calibration(calibration, settings, target_scale=2, seed=13)
    assert annotated.calibration_role.eq("skipped_split").sum() == 1


def test_internal_calibration_rejects_when_each_split_type_is_degenerate():
    features = pd.DataFrame({"surface_measure": np.linspace(0, 1, 20)})
    targets = np.full(len(features), 3.0)
    ids = np.asarray([f"sample-{index:02}" for index in range(len(targets))])
    with pytest.raises(ValueError, match="No usable internal calibration split"):
        internal_splits(features, targets, ids, CalibrationSettings(cluster_count=2),
                        seed=5, neighbors=2)


def test_internal_small_cluster_training_partition_is_audited_without_changing_random_folds():
    features = pd.DataFrame({"density_marker": np.r_[np.linspace(0, 0.01, 28), 10.0, 11.0]})
    targets = np.arange(len(features), dtype=float)
    ids = np.asarray([f"ceramic-{index:02}" for index in range(len(targets))])
    splits = internal_splits(features, targets, ids, CalibrationSettings(cluster_count=2),
                             seed=7, neighbors=5)
    exclusions = [split for split in splits if split[4]]
    assert len(exclusions) == 1
    assert exclusions[0][0] == "cluster"
    assert exclusions[0][4] == "train_count_2_not_greater_than_neighbors_5"
    held = np.concatenate([split[3] for split in splits if split[0] == "random"])
    np.testing.assert_array_equal(np.sort(held), np.arange(len(features)))
