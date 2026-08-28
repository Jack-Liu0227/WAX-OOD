from __future__ import annotations

from pathlib import Path

import pandas as pd

from severity_map.artifacts import sha256_file
from severity_map.model_partitioning import (
    ModelPartitionDestination,
    load_partitioned_model_evaluation,
    partition_model_evaluation,
)
from severity_map.representation_model_evaluation import ModelEvaluationResult


def _synthetic_evaluation(root: Path) -> ModelEvaluationResult:
    rows: list[dict[str, object]] = []
    environments: list[tuple[str, str, str, str]] = []
    for task_index in range(8):
        for fold_index in range(5):
            environments.append((f"reference-{task_index}", "RandomCV", f"fold_{fold_index}", "native"))
    for representation in ("ofm", "composition_fraction_v1"):
        for task in ("target-kappa", "target-gamma"):
            for fold_index in range(5):
                environments.append((task, "RandomCV", f"fold_{fold_index}", representation))
            environments.append((task, "Extrapolation", "single", representation))
    for index, (task, protocol, fold, representation) in enumerate(environments):
        relative_model = Path("models") / f"model_{index}.cbm"
        relative_preprocessor = Path("models") / f"preprocessor_{index}.joblib"
        model = root / relative_model
        preprocessor = root / relative_preprocessor
        model.parent.mkdir(parents=True, exist_ok=True)
        model.write_bytes(f"model-{index}".encode())
        preprocessor.write_bytes(f"preprocessor-{index}".encode())
        rows.append(
            {
                "task_id": task,
                "protocol": protocol,
                "fold": fold,
                "representation_id": representation,
                "model_path": relative_model.as_posix(),
                "preprocessor_path": relative_preprocessor.as_posix(),
                "model_sha256": sha256_file(model),
                "preprocessor_sha256": sha256_file(preprocessor),
                "model_seed": 42 + index,
            }
        )
    manifest = pd.DataFrame.from_records(rows)
    common = manifest[["task_id", "protocol", "fold", "representation_id"]].copy()
    predictions = common.copy()
    predictions["sample_id"] = [f"sample-{index}" for index in range(len(common))]
    predictions["y_true"] = 1.0
    predictions["y_pred"] = 1.1
    fold_metrics = common.copy()
    fold_metrics["mae"] = 0.1
    inner_tuning = common.copy()
    inner_tuning["candidate_index"] = 0
    task_metrics = (
        common.drop(columns="fold")
        .drop_duplicates()
        .assign(fold_count=1, pooled_rmse=0.1)
        .reset_index(drop=True)
    )
    transformed = {
        (row.task_id, row.protocol, row.fold, row.representation_id): pd.DataFrame({"x": [1.0]})
        for row in common.itertuples(index=False)
    }
    return ModelEvaluationResult(
        predictions=predictions,
        fold_metrics=fold_metrics,
        task_metrics=task_metrics,
        inner_tuning=inner_tuning,
        model_manifest=manifest,
        transformed_tests=transformed,
    )


def test_model_artifacts_partition_12_12_40_and_reload(tmp_path: Path) -> None:
    source = tmp_path / "source"
    evaluation = _synthetic_evaluation(source)
    destinations = {
        "ofm": ModelPartitionDestination(
            tmp_path / "output" / "ofm" / "model_training",
            tmp_path / "output" / "ofm" / "predictions" / "predictions.csv",
        ),
        "composition": ModelPartitionDestination(
            tmp_path / "output" / "composition" / "model_training",
            tmp_path / "output" / "composition" / "predictions" / "predictions.csv",
        ),
        "shared_native": ModelPartitionDestination(
            tmp_path / "output" / "comparison" / "shared_native_model_runs",
            tmp_path
            / "output"
            / "comparison"
            / "shared_native_model_runs"
            / "predictions.csv",
        ),
    }
    expected = {"ofm": 12, "composition": 12, "shared_native": 40}
    partitioned = partition_model_evaluation(
        evaluation,
        source_component_dir=source,
        destinations=destinations,
        representation_routes={
            "ofm": "ofm",
            "composition_fraction_v1": "composition",
            "native": "shared_native",
        },
        expected_model_counts=expected,
    )
    assert {key: len(value.model_manifest) for key, value in partitioned.results.items()} == expected
    assert sum(expected.values()) == 64
    assert all(
        set(result.model_manifest["artifact_materialization"]) == {"hardlink+hardlink"}
        for result in partitioned.results.values()
    )

    loaded = load_partitioned_model_evaluation(destinations, expected_model_counts=expected)
    assert len(loaded.model_manifest) == 64
    assert set(loaded.model_manifest["partition_id"]) == set(expected)
    assert set(loaded.model_manifest["model_seed"]) == set(
        evaluation.model_manifest["model_seed"]
    )
