"""Verify parallel execution equivalence, default jobs=10, and pause/resume checkpoints."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from model import fit_model
from scripts._shared.parallel import DEFAULT_JOBS
from scripts.analysis import benchmark_ry_ensemble as ry_bench
from scripts.benchmarks.model_comparison import runner as model_runner
from scripts.data_processing.generation import build_argument_parser as gen_parser


def test_default_jobs_is_ten_across_cli_parsers() -> None:
    assert DEFAULT_JOBS == 10
    assert gen_parser().parse_args([]).jobs == 10


def test_ry_ensemble_parallel_matches_sequential() -> None:
    rng = np.random.default_rng(7)
    n_rows = 40
    x = pd.DataFrame({"f1": rng.normal(size=n_rows), "f2": rng.uniform(size=n_rows)})
    y = 3.0 * x["f1"].to_numpy() + 0.5 * x["f2"].to_numpy()
    ids = [f"s-{i:03d}" for i in range(n_rows)]
    base_params = {
        "members": [{"name": "ridge", "parameters": {"alpha": 1.0}}],
        "partition_mode": "quantile_gradient",
        "subset_fraction": 0.25,
        "include_random_partition": True,
        "train_fractions": [1.0],
        "ood_tail_fractions": [0.2, 0.6, 1.0],
        "repeats": 1,
    }
    seq = fit_model(
        {"name": "ry_weighted_ensemble", "parameters": {**base_params, "n_jobs": 1}},
        x,
        y,
        sample_ids=ids,
        seed=42,
    )
    par = fit_model(
        {"name": "ry_weighted_ensemble", "parameters": {**base_params, "n_jobs": 2}},
        x,
        y,
        sample_ids=ids,
        seed=42,
    )
    np.testing.assert_allclose(seq.predict(x), par.predict(x), atol=1e-12)


def test_model_comparison_parallel_and_partial_resume(tmp_path: Path) -> None:
    rng = np.random.default_rng(19)
    n_rows = 45
    x1 = np.linspace(0.0, 1.0, n_rows)
    x2 = rng.normal(size=n_rows)
    y = 10.0 * x1 + 2.0 * x2 + rng.normal(0.0, 0.2, size=n_rows)
    csv_path = tmp_path / "toy.csv"
    pd.DataFrame(
        {"sample_id": [f"id-{i:03d}" for i in range(n_rows)], "x1": x1, "x2": x2, "y": y}
    ).to_csv(csv_path, index=False)

    models_yaml = tmp_path / "models.yaml"
    models_yaml.write_text(
        yaml.safe_dump(
            {
                "models": [
                    {
                        "id": "ridge",
                        "family": "numeric",
                        "modality": "numeric",
                        "specification": {"name": "ridge", "parameters": {"alpha": 1.0}},
                    },
                    {
                        "id": "approach_b_ridge",
                        "family": "approach_b",
                        "modality": "numeric",
                        "specification": {
                            "name": "ry_weighted_ensemble",
                            "parameters": {
                                "members": [{"name": "ridge", "parameters": {"alpha": 1.0}}],
                                "partition_mode": "none",
                                "train_fractions": [1.0],
                                "ood_tail_fractions": [0.2, 0.6, 1.0],
                                "repeats": 1,
                            },
                        },
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    bench_yaml = tmp_path / "bench.yaml"
    seq_out = tmp_path / "seq_out"
    par_out = tmp_path / "par_out"
    base_cfg = {
        "schema_version": 1,
        "output": str(seq_out),
        "models_config": str(models_yaml),
        "seeds": [1, 2],
        "test_fraction": 0.2,
        "extreme_tail_fraction": 0.1,
        "cluster_count": 3,
        "split_names": ["ID_random_holdout", "OOD_low_to_high"],
        "tasks": [
            {
                "task_id": "toy",
                "data_path": str(csv_path),
                "id_column": "sample_id",
                "target_column": "y",
                "text_columns": [],
                "feature_columns": ["x1", "x2"],
            }
        ],
    }
    bench_yaml.write_text(yaml.safe_dump(base_cfg), encoding="utf-8")
    assert model_runner.main(["--config", str(bench_yaml), "--jobs", "1"]) == 0
    assert model_runner.main(["--config", str(bench_yaml), "--output", str(par_out), "--jobs", "2"]) == 0

    pd.testing.assert_frame_equal(
        pd.read_csv(seq_out / "raw_seed_metrics.csv").drop(columns=["fit_seconds", "predict_seconds"]),
        pd.read_csv(par_out / "raw_seed_metrics.csv").drop(columns=["fit_seconds", "predict_seconds"]),
    )
    pd.testing.assert_frame_equal(
        pd.read_csv(seq_out / "approach_b_ry_profile.csv"),
        pd.read_csv(par_out / "approach_b_ry_profile.csv"),
    )

    # Simulate interruption mid-model: delete one predictions CSV and drop one cell from sqlite.
    (par_out / "raw" / "toy" / "predictions_approach_b_ridge.csv").unlink()
    with sqlite3.connect(par_out / "checkpoint.sqlite") as conn:
        conn.execute(
            "DELETE FROM cells WHERE model_id = 'approach_b_ridge' AND seed = 2 AND evaluation_split = 'OOD_low_to_high'"
        )
    assert (
        model_runner.main(
            ["--config", str(bench_yaml), "--output", str(par_out), "--jobs", "2", "--resume"]
        )
        == 0
    )
    pd.testing.assert_frame_equal(
        pd.read_csv(seq_out / "raw_seed_metrics.csv").drop(columns=["fit_seconds", "predict_seconds"]),
        pd.read_csv(par_out / "raw_seed_metrics.csv").drop(columns=["fit_seconds", "predict_seconds"]),
    )
    pd.testing.assert_frame_equal(
        pd.read_csv(seq_out / "approach_b_weights.csv"),
        pd.read_csv(par_out / "approach_b_weights.csv"),
    )


def test_ry_benchmark_parallel_and_resume(tmp_path: Path) -> None:
    data = pd.DataFrame(
        {
            "specimen": [f"s-{i}" for i in range(32)],
            "signal": np.arange(32, dtype=float),
            "response": np.arange(32, dtype=float) ** 2,
        }
    )
    data_path = tmp_path / "obs.csv"
    data.to_csv(data_path, index=False)
    spec_path = tmp_path / "spec.yaml"
    spec_path.write_text(
        yaml.safe_dump(
            {
                "name": "ry_weighted_ensemble",
                "parameters": {
                    "members": [
                        {"name": "rf", "parameters": {"n_estimators": 4}},
                        {"name": "ridge", "parameters": {}},
                    ]
                },
            }
        ),
        encoding="utf-8",
    )
    seq_out = tmp_path / "seq"
    par_out = tmp_path / "par"
    common = [
        "--data",
        str(data_path),
        "--specification",
        str(spec_path),
        "--target",
        "response",
        "--id-column",
        "specimen",
        "--features",
        "signal",
        "--seeds",
        "11",
        "12",
    ]
    assert ry_bench.main([*common, "--output", str(seq_out), "--jobs", "1"]) == 0
    assert ry_bench.main([*common, "--output", str(par_out), "--jobs", "2"]) == 0
    pd.testing.assert_frame_equal(
        pd.read_csv(seq_out / "raw" / "seed_metrics.csv"),
        pd.read_csv(par_out / "raw" / "seed_metrics.csv"),
    )

    with sqlite3.connect(par_out / "benchmark.sqlite") as conn:
        conn.execute(
            "DELETE FROM splits WHERE seed = 12 AND evaluation_split = 'OOD_high_to_low'"
        )
    assert ry_bench.main([*common, "--output", str(par_out), "--jobs", "2", "--resume"]) == 0
    pd.testing.assert_frame_equal(
        pd.read_csv(seq_out / "raw" / "seed_metrics.csv"),
        pd.read_csv(par_out / "raw" / "seed_metrics.csv"),
    )
