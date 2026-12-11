from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits

from campaign import CampaignSettings, UncertaintySettings, initial_indices, prepare_data, simulate
from campaign.adaptation import GateSettings, fit_gate
from campaign.calibration import (
    CalibrationSettings,
    conformal_quantile,
    fit_calibration,
)
from campaign.evaluation import coverage_table, evaluate_campaign, hypothesis_tests
from campaign.policies import METHOD_NAMES, select_score_batch
from campaign.severity import target_severity
from campaign.weighted_conformal import weighted_conformal_quantiles
from model import fit_model, load_model


def test_target_severity_hand_calculation_and_affine_invariance():
    reference = np.array([0.0, 2, 4])
    result = target_severity(np.array([2.0, 6]), reference)
    assert result.denominator == 3
    np.testing.assert_allclose(result.ratios, [4 / 9, 4 / 3])
    np.testing.assert_allclose(result.ratios, target_severity(
        np.array([2.0, 6]) * 10 + 33, reference * 10 + 33
    ).ratios)
    with pytest.raises(ValueError, match="constant"):
        target_severity(np.array([4.0]), np.ones(8))


def test_conformal_order_statistic_and_insufficient_samples():
    assert conformal_quantile(np.arange(1, 10)) == 9
    assert conformal_quantile(np.arange(1, 20)) == 18
    with pytest.raises(ValueError, match="Too few"):
        conformal_quantile(np.arange(8))


def test_weighted_conformal_keeps_candidate_mass_at_infinity():
    scores = np.array([1, 2, 9])
    weights = np.array([2, 4, 2])
    candidates = np.array([1, 2, 3])
    expected = [9, 9, np.inf]
    np.testing.assert_array_equal(
        weighted_conformal_quantiles(scores, weights, candidates, level=0.8), expected,
    )
    np.testing.assert_array_equal(
        weighted_conformal_quantiles(scores, weights * 10, candidates * 10, level=0.8), expected,
    )
    np.testing.assert_array_equal(
        weighted_conformal_quantiles(np.arange(1, 10), np.ones(9), np.array([1.])), [9],
    )


def test_known_heteroscedastic_law_and_independent_coverage():
    rng = np.random.default_rng(700)
    count = 1600
    target_ratio = np.exp(rng.uniform(-1, 2, count))
    covariate_ratio = np.exp(rng.uniform(-1, 2, count))
    sigma = rng.uniform(0.5, 2, count)
    scale = sigma * np.exp(0.2) * target_ratio**0.6 * covariate_ratio**0.2
    error = np.abs(rng.normal(size=count)) * scale
    observations = pd.DataFrame({
        "sample_id": [f"optical-{index}" for index in range(count)],
        "sigma_raw": sigma, "absolute_error": error, "r_y_hat": target_ratio,
        "r_x": covariate_ratio, "realized_r_y": target_ratio, "split_type": "random",
    })
    settings = CalibrationSettings(prior_strength=1)
    fitted, annotated = fit_calibration(observations, settings, target_scale=1, seed=11)
    assert abs(fitted.coefficients[1] - 0.6) < 0.15
    assert abs(fitted.coefficients[2] - 0.2) < 0.15
    measured = np.abs(rng.normal(size=count)) * scale
    calibrated_half_width = fitted.quantile * fitted.scale(sigma, target_ratio, covariate_ratio)
    assert 0.86 < np.mean(measured <= calibrated_half_width) < 0.95
    roles = annotated.groupby("sample_id").calibration_role.nunique()
    assert roles.eq(1).all()


def test_gate_collapse_no_collapse_and_insufficient_evidence():
    rng = np.random.default_rng(9)
    sigma = np.tile(np.arange(1.0, 81), 2)
    table = pd.DataFrame({
        "sample_id": [f"c{index}" for index in range(160)],
        "split_type": "cluster", "r_x": np.repeat([0.8, 2.5], 80),
        "sigma_raw": sigma,
        "absolute_error": np.concatenate([np.arange(1.0, 81), rng.permutation(80)]),
    })
    settings = GateSettings(bootstrap_iterations=100)
    threshold, _, status = fit_gate(table, settings, seed=3)
    assert threshold == 2
    assert status == "correlation_not_supported"
    table.absolute_error = table.sigma_raw
    threshold, _, _ = fit_gate(table, settings, seed=3)
    assert threshold == float("inf")
    threshold, _, status = fit_gate(table.iloc[:3], settings, seed=3)
    assert threshold == float("inf")
    assert status == "insufficient_evidence"
    table.loc[table.r_x.eq(2.5), "absolute_error"] = rng.permutation(80)
    threshold, bins, _ = fit_gate(table.iloc[77:], settings, seed=3)
    assert bins.iloc[0].status == "insufficient_evidence"
    assert threshold == 2


def test_gate_acquisition_and_quota_use_ei_not_ucb():
    chosen, reasons = select_score_batch(
        "ei_gate_raw", np.array(["a", "b", "c", "d"]), np.array([100, 50, 40, 30]),
        np.array([0.0, 2, 1, 99]), np.array([True, True, False, False]),
        np.array([0, 0, 1, 1]), batch_size=2, exploration_fraction=0.5,
        max_per_cluster=1,
    )
    np.testing.assert_array_equal(chosen, [2, 1])
    assert reasons == ["unsupported_mean_diverse", "supported_acquisition"]


def test_word_split_uses_composition_and_keeps_high_labels_eligible_in_s2():
    frame = pd.DataFrame({
        "id": [str(index) for index in range(20)],
        "mix": np.repeat([0.0, 1.0], 10),
        "process": np.tile(np.arange(10.0), 2),
        "strength": np.concatenate((np.arange(10., 20.), np.arange(10.))),
    })
    data = prepare_data(frame, {
        "id_column": "id", "target": "strength",
        "identity_columns": ["mix", "process"],
        "feature_roles": {"mix": "composition", "process": "processing"},
        "clusters": {"count": 2, "seed": 42, "n_init": 10},
    }, composition_clusters=True)
    assert data.clusters[:10].tolist() == [data.clusters[0]] * 10
    assert data.clusters[10:].tolist() == [data.clusters[10]] * 10
    assert data.clusters[0] != data.clusters[10]
    for scenario in ("S1", "S2", "S3"):
        case = {"scenario": scenario, "hidden_cluster": data.clusters[10]}
        initial = initial_indices(data, case, 2, 0.99, word_protocol=True)
        if scenario in {"S2", "S3"}:
            assert (data.clusters[initial] != case["hidden_cluster"]).all()
        if scenario in {"S1", "S3"}:
            assert (data.targets[initial] <= data.high_threshold).all()
        if scenario == "S2":
            assert data.top[initial].any()


def test_method_names_use_canonical_names():
    assert METHOD_NAMES == {
        "random": "Random", "greedy": "Greedy", "ucb": "UCB", "ei": "Standard BO",
        "state_aware": "Coverage-aware batch acquisition",
        "state_aware_nn": "Nearest-neighbor distance ablation",
        "ei_global": "Global recalibration",
        "ei_severity": "Severity calibration", "ei_gate_raw": "Gate only",
        "ei_gate_severity": "Full SA-BO",
        "ei_shift_weighted": "Shift-weighted conformal",
    }


@pytest.fixture
def unrelated_data():
    rng = np.random.default_rng(88)
    count = 100
    frame = pd.DataFrame({
        "specimen": [f"photonic-{index}" for index in range(count)],
        "pore_radius": rng.normal(size=count), "firing_time": rng.normal(size=count),
    })
    frame["band_gap"] = 10 + frame.pore_radius * 2 + frame.firing_time + rng.normal(size=count)
    spec = {"id_column": "specimen", "target": "band_gap", "property_columns": ["band_gap"],
            "feature_roles": {"pore_radius": "composition", "firing_time": "processing"},
            "identity_columns": ["pore_radius", "firing_time"],
            "clusters": {"count": 3, "seed": 42, "n_init": 10}}
    with threadpool_limits(limits=1):
        return prepare_data(frame, spec)


def test_all_methods_closed_loop_pre_reveal_predictions_and_hypothesis_tables(unrelated_data):
    settings = CampaignSettings(rounds=2, batch_size=3, neighbors=3)
    model_spec = {"name": "rf", "parameters": {"n_estimators": 5, "max_depth": 3}}
    configuration = {"calibration": {"cluster_count": 3, "random_folds": 3},
                     "gate": {"bootstrap_iterations": 40}}
    tables, histories = [], []
    for policy in METHOD_NAMES:
        with threadpool_limits(limits=1):
            result = simulate(
                unrelated_data, np.arange(50), case={"case": "S1_top20", "scenario": "S1",
                                                     "hidden_cluster": None},
                seed=1, policy_name=policy, model_spec=model_spec, settings=settings,
                record_scores=True, uncertainty=UncertaintySettings.from_dict(configuration),
            )
        assert len(result.selections) == 6
        assert result.selections.policy.eq(policy).all()
        assert result.selections.n_train_before.tolist() == [50] * 3 + [53] * 3
        assert "actual_y" not in result.candidate_scores
        if policy in ("ei_global", "ei_severity", "ei_gate_raw", "ei_gate_severity",
                      "ei_shift_weighted"):
            assert not result.calibration_observations.empty
            for _, group in result.calibration_observations.groupby("round"):
                for _, row in group.iterrows():
                    assert row.sample_id not in json.loads(row.train_ids)
                    assert set(json.loads(row.train_ids)) <= set(unrelated_data.ids[:50]) | set(
                        result.selections.loc[
                            result.selections["round"].lt(row["round"]), "sample_id"
                        ]
                    )
        else:
            assert result.calibration_observations.empty
        before = result.candidate_scores.loc[result.candidate_scores.selected].set_index(
            ["round", "sample_id"]
        ).sort_index()
        after = result.selections.set_index(["round", "sample_id"]).sort_index()
        np.testing.assert_array_equal(before.mu, after.mu)
        np.testing.assert_array_equal(before.sigma, after.sigma)
        if policy in ("ei", "ei_gate_raw"):
            np.testing.assert_array_equal(after.sigma_used, after.sigma_raw)
        if policy == "ei_global":
            np.testing.assert_array_equal(after.sigma_used, after.sigma_global)
        if policy in ("ei_severity", "ei_gate_severity"):
            np.testing.assert_array_equal(after.sigma_used, after.sigma_cal)
        if policy == "ei_shift_weighted":
            assert after.n_model_train_before.tolist() == [37] * 3 + [39] * 3
            np.testing.assert_array_equal(after.sigma_used, after.sigma_weighted)
        tables.append(result.selections.assign(task_id="optics-gap"))
        histories.append(result.rounds.assign(task_id="optics-gap"))
    selections = pd.concat(tables)
    metrics = evaluate_campaign(pd.concat(histories), selections)
    coverage, annotated = coverage_table(selections)
    tests = hypothesis_tests(metrics, annotated)
    assert len(metrics) == 11
    first_round = selections.loc[selections["round"].eq(1)]
    assert first_round.train_ids_sha256.nunique() == 1
    assert first_round.model_seed.nunique() == 1
    assert set(tests.hypothesis) == {"H1a", "H2"}
    assert tests.p_value.isna().all()
    assert coverage.n.min() > 0


def test_catboost_ensemble_uncertainty_and_roundtrip(tmp_path):
    pytest.importorskip("catboost")
    features = pd.DataFrame({"electron_count": np.arange(30.0),
                             "pore_size": np.sin(np.arange(30.0))})
    model = fit_model({"name": "catboost_ensemble", "parameters": {
        "members": 3, "iterations": 10, "depth": 2,
    }}, features, np.arange(30.0)**2, sample_ids=[f"p{index}" for index in range(30)], seed=3)
    prediction = model.predict_distribution(features)
    assert (prediction.std > 0).any()
    path = tmp_path / "ensemble.joblib"
    model.save(path)
    restored = load_model(path).predict_distribution(features)
    np.testing.assert_array_equal(prediction.mean, restored.mean)
    np.testing.assert_array_equal(prediction.std, restored.std)


@pytest.mark.parametrize("policy_name", ["ei_gate_severity", "ei_shift_weighted"])
def test_hidden_labels_cannot_change_first_batch(unrelated_data, policy_name):
    from dataclasses import replace

    altered = unrelated_data.targets.copy()
    altered[50:] += 99999
    settings = CampaignSettings(rounds=1, batch_size=3, neighbors=3)
    arguments = {"case": {"case": "unseen", "scenario": "S2", "hidden_cluster": 0},
                 "seed": 2, "policy_name": policy_name,
                 "model_spec": {"name": "rf", "parameters": {"n_estimators": 4}},
                 "settings": settings, "record_scores": True,
                 "uncertainty": UncertaintySettings.from_dict({
                     "calibration": {"cluster_count": 3, "random_folds": 3},
                     "gate": {"bootstrap_iterations": 20},
                 })}
    with threadpool_limits(limits=1):
        original = simulate(unrelated_data, np.arange(50), **arguments)
        changed = simulate(replace(unrelated_data, targets=altered), np.arange(50), **arguments)
    pd.testing.assert_frame_equal(original.candidate_scores, changed.candidate_scores)
    assert original.selections.sample_id.tolist() == changed.selections.sample_id.tolist()


def test_workflow_atomic_resume_and_fingerprint(tmp_path, unrelated_data):
    import sqlite3

    import yaml

    from scripts.campaign.run import read_run_tables, run

    features = unrelated_data.features.copy()
    features.insert(0, "specimen", [f"{index:04d}" for index in range(len(features))])
    features["band_gap"] = unrelated_data.targets
    source = tmp_path / "source.csv"
    features.to_csv(source, index=False)
    task = {
        "task_id": "optical-gap", "raw_data": str(source),
        "data": {"id_column": "specimen", "target": "band_gap",
                 "feature_roles": {"pore_radius": "composition", "firing_time": "processing"},
                 "identity_columns": ["pore_radius", "firing_time"],
                 "clusters": {"count": 3, "seed": 42, "n_init": 10}},
        "model": {"name": "rf", "parameters": {"n_estimators": 4}},
        "campaign": {"rounds": 1, "batch_size": 2, "neighbors": 3,
                     "initial_fraction": 0.8},
    }
    task_path = tmp_path / "task.yaml"
    task_path.write_text(yaml.safe_dump(task), encoding="utf-8")
    config = {"schema_version": 3, "output": str(tmp_path / "result"),
              "task_configs": [str(task_path)], "models": [{"id": "rf"}],
              "seeds": [1], "scenarios": ["S1"],
              "policies": ["random", "ei", "state_aware", "ei_gate_severity", "ei_shift_weighted"],
              "uncertainty": {"calibration": {"cluster_count": 3, "random_folds": 3},
                          "gate": {"bootstrap_iterations": 20}}}
    config_path = tmp_path / "comparison.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with threadpool_limits(limits=1):
        output = run(config_path)
        first = read_run_tables(output / "data/campaign.sqlite", "selections")
        run(config_path, resume=True)
    second = read_run_tables(output / "data/campaign.sqlite", "selections")
    pd.testing.assert_frame_equal(first, second)
    assert first.sample_id.str.len().eq(4).all()
    with sqlite3.connect(output / "data/campaign.sqlite") as connection:
        assert connection.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 5
    assert (output / "reported/campaign_report_zh.md").is_file()
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["result_scope"] == "configured_matrix"
    images = list(output.glob("*/task_curves/*.png"))
    assert images and all(image.stat().st_size > 0 for image in images)
    assert not any(output.rglob("*.pdf"))
    config["seeds"] = [2]
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match="fingerprint"):
        run(config_path, resume=True)
    report = (output / "reported/campaign_report_zh.md").read_text(encoding="utf-8")
    for name in METHOD_NAMES.values():
        assert name in report


def test_curated_task_binds_evidence_and_refuses_missing_audit(tmp_path):
    """Curated tasks record raw retention evidence in the campaign identity."""
    import yaml

    from scripts._shared.io import atomic_csv, atomic_json, sha256
    from scripts.campaign.run import run

    features = pd.DataFrame({
        "specimen": [f"O{index}" for index in range(18)],
        "source_id": [f"O{index}" for index in range(18)],
        "radiation_hours": (np.arange(18, dtype=float) + 1) * 0.75,
        "porosity": np.arange(18, dtype=float),
        "transmission": np.arange(18, dtype=float) ** 2 + 1,
    })
    features["process_state"] = features.porosity.mod(2).astype(str)
    path = tmp_path / "raw.csv"
    atomic_csv(path, features)
    decisions = pd.DataFrame({
        "source_id": features.specimen,
        "decision_class": "retain_raw",
        "reason": "table reviewed",
        "evidence_id": "E0",
    })
    references = pd.DataFrame({
        "evidence_id": ["E0"], "source_type": ["csv"],
        "locator": ["current table"], "review_status": ["table_checked"],
    })
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    atomic_csv(evidence / "decisions.csv", decisions)
    atomic_csv(evidence / "references.csv", references)
    atomic_csv(evidence / "audit.csv", decisions.assign(status="active"))
    atomic_csv(evidence / "quarantine.csv", decisions.iloc[:0])
    manifest = {
        "output_sha256": sha256(path),
        "id_column": "source_id", "clean_id_column": "clean_id",
        "target_columns": ["transmission"],
        "artifact_sha256": {file.name: sha256(file) for file in evidence.glob("*.csv")},
    }
    atomic_json(evidence / "manifest.json", manifest)
    task = {
        "task_id": "ceramic-optical-transmission",
        "raw_data": str(path),
        "data": {
            "id_column": "source_id", "target": "transmission",
            "feature_roles": {"porosity": "composition", "radiation_hours": "processing"},
            "identity_columns": ["porosity", "radiation_hours", "process_state"],
            "duplicate_policy": "forbid",
            "clusters": {"count": 2, "seed": 1, "n_init": 2},
        },
        "model": {"name": "rf", "parameters": {"n_estimators": 4}},
        "campaign": {"rounds": 1, "batch_size": 2, "neighbors": 3, "initial_fraction": 0.5},
        "curation": {"manifest": str(evidence / "manifest.json"),
                     "artifacts": ["decisions.csv", "references.csv", "audit.csv", "quarantine.csv"]},
    }
    task_path = tmp_path / "task.yaml"
    task_path.write_text(yaml.safe_dump(task), encoding="utf-8")
    config = {
        "schema_version": 3, "protocol": "legacy_comparison",
        "output": str(tmp_path / "bundle"), "task_configs": [str(task_path)],
        "models": [{"id": "rf"}], "seeds": [1], "scenarios": ["S1"], "policies": ["random"],
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with threadpool_limits(limits=1):
        output = run(config_path)
    source_evidence, evidence = evidence, output / "curation_evidence" / task["task_id"]
    assert (evidence / "audit.csv").is_file()
    (source_evidence / "audit.csv").unlink()
    with pytest.raises(FileNotFoundError, match="audit.csv"):
        run(config_path, resume=True)
    assert (evidence / "audit.csv").is_file()


def test_h3_pairs_clusters_within_seed_and_retains_misses():
    rows = []
    for seed in range(1, 7):
        for case in ("missing_ceramic_1", "missing_ceramic_2"):
            for policy in ("ei", "ei_global", "ei_severity", "ei_gate_raw", "ei_gate_severity"):
                rows.append({"task_id": "ceramic", "model_id": "ensemble",
                             "acquisition_rule": "ei", "scenario": "S3", "case": case,
                             "seed": seed, "policy": policy,
                             "hidden_discovery_auc": 0.8 if policy in {"ei_gate_raw", "ei_gate_severity"} else 0.2,
                             "restricted_first_top_in_cluster_budget": 4 if policy == "ei_gate_severity" else 20})
    empty_selected = pd.DataFrame(columns=[*rows[0], "realized_r_y_bin", "covered_90"])
    result = hypothesis_tests(pd.DataFrame(rows), empty_selected)
    assert len(result) == 8
    assert result.n_paired_seeds.eq(6).all()
    assert result.p_value.notna().all()
    hidden = result.loc[result.endpoint.eq("hidden_discovery_auc")]
    assert (hidden.mean_difference >= 0).all()
    assert hidden.loc[hidden.comparison.str.startswith(("Gate only vs", "Full SA-BO vs")),
                      "mean_difference"].gt(0).all()


def test_strategy_hypotheses_pair_every_policy_to_standard_ei():
    policies = ["random", "greedy", "ei", "ucb", "ei_global", "set_ry", "set_rx",
                "set_rx_fixed", "set_sa_bo"]
    rows = []
    for scenario in ("S1", "S2", "S3"):
        for seed in range(1, 7):
            for index, policy in enumerate(policies):
                rows.append({
                    "task_id": "Ti-UTS", "model_id": "rf", "acquisition_rule": "ei",
                    "scenario": scenario, "case": f"{scenario}_cluster_1", "seed": seed,
                    "policy": policy, "normalized_discovery_auc": 0.1 + index / 100 + seed / 1000,
                    "hidden_discovery_auc": 0.2 + index / 100 + seed / 1000,
                    "restricted_first_top_budget": 75 - index,
                    "restricted_first_top_in_cluster_budget": 75 - index,
                })
    selected = pd.DataFrame(columns=[*rows[0], "realized_r_y_bin", "covered_90"])
    result = hypothesis_tests(pd.DataFrame(rows), selected)
    comparisons = result.loc[result.endpoint.ne("high_minus_low_coverage")]
    assert len(comparisons) == 48
    assert comparisons.comparison.str.endswith(" vs Standard BO").all()
    assert comparisons.loc[comparisons.comparison.str.startswith("Greedy vs"), "scenario"].nunique() == 3
    assert comparisons.loc[comparisons.comparison.str.startswith("UCB vs"), "scenario"].nunique() == 3
    assert comparisons.p_value.notna().all()
    assert comparisons.bh_adjusted_p.notna().all()
