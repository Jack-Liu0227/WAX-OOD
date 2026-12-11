"""End-to-end tests for the multi-model OOD comparison benchmark on synthetic data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from model.base import Prediction, RegressionModel
from scripts.benchmarks.model_comparison import runner


class _StubLocalTabPFN(RegressionModel):
    def fit(self, x: pd.DataFrame, y: np.ndarray, *, sample_ids: list[str]) -> _StubLocalTabPFN:
        self._training(x, y, sample_ids)
        self.mean_val = float(np.mean(y))
        return self

    def predict_distribution(self, x: pd.DataFrame) -> Prediction:
        self._inputs(x)
        return Prediction(np.full(len(x), self.mean_val), np.full(len(x), 1.0), "stub")


class _StubLLMProp(RegressionModel):
    numeric = False

    def fit(self, x: pd.DataFrame, y: np.ndarray, *, sample_ids: list[str]) -> _StubLLMProp:
        self._training(x, y, sample_ids)
        assert list(x.columns) == ["process_note"]
        self.mean_val = float(np.mean(y))
        return self

    def predict_distribution(self, x: pd.DataFrame) -> Prediction:
        self._inputs(x)
        return Prediction(np.full(len(x), self.mean_val), None, "unavailable")


def test_benchmark_runs_end_to_end_on_unrelated_polymer_datasets_and_resumes(tmp_path, monkeypatch):
    rng = np.random.default_rng(123)
    n_rows = 45
    ratio = np.linspace(0.1, 0.9, n_rows)
    temp = np.linspace(80.0, 200.0, n_rows) + rng.normal(0.0, 5.0, size=n_rows)
    modulus = 100.0 * ratio + 0.5 * temp + rng.normal(0.0, 1.5, size=n_rows)

    polymer_with_text = pd.DataFrame(
        {
            "polymer_id": [f"poly-{i:03d}" for i in range(n_rows)],
            "monomer_ratio": ratio,
            "cure_temp": temp,
            "process_note": [f"cured at {t:.1f} C with ratio {r:.2f}" for t, r in zip(temp, ratio)],
            "tensile_modulus": modulus,
        }
    )
    polymer_numeric_only = polymer_with_text.drop(columns=["process_note"])

    csv_text = tmp_path / "polymer_text.csv"
    csv_num = tmp_path / "polymer_numeric.csv"
    polymer_with_text.to_csv(csv_text, index=False)
    polymer_numeric_only.to_csv(csv_num, index=False)

    models_yaml = tmp_path / "models.yaml"
    models_yaml.write_text(
        yaml.safe_dump(
            {
                "models": [
                    {
                        "id": "approach_b_ridge",
                        "family": "approach_b",
                        "modality": "numeric",
                        "specification": {
                            "name": "ry_weighted_ensemble",
                            "parameters": {
                                "members": [{"name": "ridge", "parameters": {"alpha": 1.0}}],
                                "partition_mode": "quantile_gradient",
                                "subset_fraction": 0.20,
                                "include_random_partition": True,
                                "train_fractions": [1.0],
                                "ood_tail_fractions": [0.2, 0.6, 1.0],
                                "repeats": 1,
                            },
                        },
                    },
                    {
                        "id": "rf",
                        "family": "numeric",
                        "modality": "numeric",
                        "specification": {
                            "name": "rf",
                            "parameters": {"n_estimators": 8, "min_samples_leaf": 2},
                        },
                    },
                    {
                        "id": "tabpfn_local",
                        "family": "tabpfn",
                        "modality": "numeric",
                        "specification": {"name": "tabpfn_local", "parameters": {}},
                    },
                    {
                        "id": "llmprop_t5",
                        "family": "llmprop",
                        "modality": "text_only",
                        "specification": {
                            "name": "llmprop",
                            "parameters": {"text_columns": ["process_note"]},
                        },
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    benchmark_yaml = tmp_path / "benchmark.yaml"
    out_dir = tmp_path / "benchmark_output"
    benchmark_yaml.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "output": str(out_dir),
                "models_config": str(models_yaml),
                "seeds": [5, 6],
                "test_fraction": 0.2,
                "extreme_tail_fraction": 0.1,
                "cluster_count": 3,
                "split_names": ["ID_random_holdout", "OOD_low_to_high", "LOCO_cluster"],
                "tasks": [
                    {
                        "task_id": "polymer_text_task",
                        "data_path": str(csv_text),
                        "id_column": "polymer_id",
                        "target_column": "tensile_modulus",
                        "text_columns": ["process_note"],
                        "feature_columns": ["monomer_ratio", "cure_temp"],
                    },
                    {
                        "task_id": "polymer_numeric_task",
                        "data_path": str(csv_num),
                        "id_column": "polymer_id",
                        "target_column": "tensile_modulus",
                        "text_columns": [],
                        "feature_columns": ["monomer_ratio", "cure_temp"],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    real_fit_model = runner.fit_model

    def fake_fit_model(spec, x, y, *, sample_ids, seed):
        if spec["name"] == "tabpfn_local":
            return _StubLocalTabPFN("tabpfn_local", spec["parameters"], seed).fit(
                x, y, sample_ids=sample_ids
            )
        if spec["name"] == "llmprop":
            return _StubLLMProp("llmprop", spec["parameters"], seed).fit(
                x, y, sample_ids=sample_ids
            )
        return real_fit_model(spec, x, y, sample_ids=sample_ids, seed=seed)

    monkeypatch.setattr(runner, "fit_model", fake_fit_model)

    assert runner.main(["--config", str(benchmark_yaml)]) == 0

    assert (out_dir / "summary_metrics.csv").exists()
    assert (out_dir / "cross_task_summary.csv").exists()
    assert (out_dir / "paired_comparisons.csv").exists()
    assert (out_dir / "approach_b_ry_profile.csv").exists()
    assert (out_dir / "approach_b_weights.csv").exists()
    assert (out_dir / "manifest.json").exists()

    status = pd.read_csv(out_dir / "run_status.csv")
    no_text_status = status.loc[
        status["task_id"].eq("polymer_numeric_task") & status["model_id"].eq("llmprop_t5"),
        "status",
    ].iloc[0]
    assert no_text_status == "skipped_no_text_column"

    paired = pd.read_csv(out_dir / "paired_comparisons.csv")
    assert set(paired["candidate_model"]) == {"approach_b_ridge"}
    assert {"rf", "tabpfn_local"} <= set(paired["reference_model"])

    figures = list((out_dir / "figures").iterdir())
    assert figures
    assert all(p.suffix == ".png" and p.stat().st_size > 0 for p in figures)
    assert not any(p.suffix in {".pdf", ".svg", ".eps", ".tif", ".tiff"} for p in figures)

    # Verify disjoint splits
    membership = pd.read_csv(out_dir / "raw" / "polymer_text_task" / "split_membership.csv")
    for (_, _), grp in membership.groupby(["seed", "evaluation_split"]):
        train_ids = set(grp.loc[grp["role"].eq("train"), "sample_id"])
        test_ids = set(grp.loc[grp["role"].eq("test"), "sample_id"])
        assert train_ids.isdisjoint(test_ids)

    # Verify --resume uses cached predictions without error
    assert runner.main(["--config", str(benchmark_yaml), "--resume"]) == 0
    resumed_status = pd.read_csv(Path(out_dir) / "run_status.csv")
    assert "resumed_from_cache" in set(resumed_status["status"])
