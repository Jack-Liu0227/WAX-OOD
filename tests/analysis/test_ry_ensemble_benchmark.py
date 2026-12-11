import numpy as np
import pandas as pd
import pytest
import yaml

from scripts.analysis import benchmark_ry_ensemble as workflow
from scripts.analysis.benchmark_ry_ensemble import _paired_comparisons, _paired_summary


def test_paired_summary_reports_candidate_deltas_against_random_forest():
    metrics = pd.DataFrame(
        [
            {"seed": 1, "evaluation_split": "ood", "model": "single_rf", "mae": 10.0, "rmse": 12.0},
            {"seed": 1, "evaluation_split": "ood", "model": "ensemble", "mae": 8.0, "rmse": 9.0},
            {"seed": 2, "evaluation_split": "ood", "model": "single_rf", "mae": 11.0, "rmse": 13.0},
            {"seed": 2, "evaluation_split": "ood", "model": "ensemble", "mae": 9.0, "rmse": 10.0},
        ]
    )

    result = _paired_summary(metrics).iloc[0]

    assert result["model"] == "ensemble"
    assert result["mae_delta_mean"] == -2.0
    assert result["rmse_delta_mean"] == -3.0
    assert result["mae_wins"] == 2


def test_paired_comparisons_contrasts_ry_method_with_equal_ablation():
    metrics = pd.DataFrame(
        [
            {"seed": seed, "evaluation_split": "ood", "model": model,
             "mae": value, "rmse": value * 1.2}
            for seed, delta in ((1, -2.0), (2, -1.0), (3, 0.0))
            for model, value in (("ensemble_equal", 10.0),
                                 ("ensemble_ry_only", 10.0 + delta))
        ]
    )

    result = _paired_comparisons(
        metrics, candidate="ensemble_ry_only", references=("ensemble_equal",)
    ).iloc[0]

    assert result["reference_model"] == "ensemble_equal"
    assert result["mae_delta_mean"] == -1.0
    assert result["mae_wins"] == 2


@pytest.mark.parametrize("repeats", [1, 5])
def test_benchmark_ood_is_disjoint_and_keeps_tied_targets_together(tmp_path, monkeypatch, repeats):
    target = np.repeat(np.arange(20, dtype=float), repeats)
    frame = pd.DataFrame(
        {"specimen": [f"p-{index}" for index in range(len(target))],
         "signal": np.arange(len(target)), "response": target}
    )
    data_path = tmp_path / "observations.csv"
    frame.to_csv(data_path, index=False)
    specification = {"name": "ry_weighted_ensemble", "parameters": {"members": [
        {"name": "rf", "parameters": {"n_estimators": 2}}
    ]}}
    spec_path = tmp_path / "model.yaml"
    spec_path.write_text(yaml.safe_dump(specification), encoding="utf-8")
    pairs = []

    class FakeModel:
        member_specs = specification["parameters"]["members"]

        def __init__(self, training):
            self.training = training
            self.calibration_rows = []
            self.last_batch_weights = np.empty(0, dtype=float)
            self.last_estimated_ry = 1.0

        def predict_member_distributions(self, testing):
            pairs.append((self.training.index.to_numpy(), testing.index.to_numpy()))
            return np.zeros((1, len(testing))), np.ones((1, len(testing)))

        def predict(self, testing):
            return np.zeros(len(testing))

        def predict_weighted(self, testing, *, mode):
            self.last_batch_weights = np.ones((1, len(testing)))
            self.last_estimated_ry = 1.0
            from model.base import Prediction
            return Prediction(np.zeros(len(testing)), np.ones(len(testing)), "fixture")

        def ry_error_profile(self):
            return pd.DataFrame()

        def ry_bin_summary(self):
            return pd.DataFrame()

    monkeypatch.setattr(workflow, "fit_model", lambda spec, x, y, **kwargs: FakeModel(x))
    workflow.benchmark(
        data_path=data_path, specification_path=spec_path, output_dir=tmp_path / "results",
        target_column="response", id_column="specimen", feature_columns=("signal",), seeds=(11,),
        test_fraction=0.21,
    )

    assert len(pairs) == 3
    for training, testing in pairs:
        assert set(training).isdisjoint(testing)
        assert set(training) | set(testing) == set(range(len(target)))
    training, testing = pairs[1]
    assert target[training].max() < target[testing].min()
    training, testing = pairs[2]
    assert target[training].min() > target[testing].max()
    membership = pd.read_csv(tmp_path / "results" / "raw" / "split_membership.csv")
    assert len(membership) == len(target) * 3
    metrics = pd.read_csv(tmp_path / "results" / "raw" / "seed_metrics.csv")
    assert {"single_rf", "member_rf", "ensemble_ry_only", "ensemble_equal"} <= set(metrics["model"])


def test_benchmark_cli_writes_report_and_pngs_to_unversioned_output(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data = pd.DataFrame(
        {"specimen": [f"s-{index}" for index in range(32)],
         "signal": np.arange(32), "response": np.arange(32) ** 2}
    )
    data.to_csv("observations.csv", index=False)
    specification = {
        "name": "ry_weighted_ensemble",
        "parameters": {"members": [
            {"name": "rf", "parameters": {"n_estimators": 2}},
            {"name": "ridge", "parameters": {}},
        ]},
    }
    (tmp_path / "model.yaml").write_text(yaml.safe_dump(specification), encoding="utf-8")

    assert workflow.main([
        "--data", "observations.csv", "--specification", "model.yaml", "--target", "response",
        "--id-column", "specimen", "--features", "signal", "--seeds", "11", "12",
    ]) == 0
    output_dir = tmp_path / "output" / "ry_ensemble_benchmark" / "observations"
    assert (output_dir / "ry_error_profile.csv").exists()
    assert (output_dir / "ry_bin_summary.csv").exists()
    assert (output_dir / "rf_comparison.png").exists()
    assert (output_dir / "ablation_comparison.png").exists()


def test_benchmark_records_uncorrected_ablation_when_bias_correction_enabled(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data = pd.DataFrame(
        {"specimen": [f"s-{index}" for index in range(32)],
         "signal": np.arange(32), "response": np.arange(32) ** 2}
    )
    data.to_csv("observations.csv", index=False)
    specification = {
        "name": "ry_weighted_ensemble",
        "parameters": {
            "members": [
                {"name": "rf", "parameters": {"n_estimators": 2}},
                {"name": "extra_trees", "parameters": {"n_estimators": 2}},
            ],
            "bias_correction": "isotonic_signed",
        },
    }
    (tmp_path / "model.yaml").write_text(yaml.safe_dump(specification), encoding="utf-8")

    assert workflow.main([
        "--data", "observations.csv", "--specification", "model.yaml", "--target", "response",
        "--id-column", "specimen", "--features", "signal", "--seeds", "11",
    ]) == 0
    output_dir = tmp_path / "output" / "ry_ensemble_benchmark" / "observations"
    ablation = pd.read_csv(output_dir / "ablation_deltas.csv")
    assert {"ensemble_equal", "ensemble_ry_uncorrected"} == set(ablation["reference_model"])
    assert (output_dir / "ablation_comparison.png").exists()
