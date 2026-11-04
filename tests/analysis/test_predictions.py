from __future__ import annotations

import csv
import json
from pathlib import Path

import pandas as pd
import pytest

from scripts.data_processing.partitions import discover_split_jobs
from scripts.data_processing.predictions import (
    PredictionCatalog,
    load_aligned_predictions,
    normalize_prediction_frame,
)


def _write_split(tmp_path: Path, *, strategy: str = "target_extrapolation") -> Path:
    split_dir = tmp_path / "splits" / "Al" / "aluminum" / "UTS" / strategy
    data_dir = split_dir / "split_data"
    data_dir.mkdir(parents=True)
    train = pd.DataFrame({"ID": [1, 2], "Al(wt%)": [90.0, 91.0], "UTS(MPa)": [400, 410]})
    test = pd.DataFrame({"ID": [3, 4], "Al(wt%)": [92.0, 93.0], "UTS(MPa)": [420, 430]})
    train.to_csv(data_dir / "train.csv", index=False)
    test.to_csv(data_dir / "test.csv", index=False)
    summary = {
        "x_space_feature_columns": ["Al(wt%)"],
        "x_space_feature_roles": {"Al(wt%)": "composition"},
    }
    manifest = {
        "alloy_type": "Al",
        "data_file": "datasets/Al_Alloys/aluminum.csv",
        "target_column": "UTS(MPa)",
        "split_strategy": strategy,
        "is_multi_fold": False,
        "split": {
            "train_file": str(data_dir / "train.csv"),
            "test_file": str(data_dir / "test.csv"),
            "summary_file": str(data_dir / "summary.json"),
            "split_summary": summary,
            "train_identity": {"row_count": 2, "row_hash": "train", "ids": [1, 2]},
            "test_identity": {"row_count": 2, "row_hash": "test", "ids": [3, 4]},
        },
    }
    (data_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (split_dir / "split_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return tmp_path / "splits"


def _write_index(tmp_path: Path, relative_path: str, *, model: str = "catboost") -> Path:
    index = tmp_path / "OOD" / "summary" / "predictions_index.csv"
    index.parent.mkdir(parents=True)
    with index.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["mode", "model", "scenario", "path"])
        writer.writeheader()
        writer.writerow(
            {
                "mode": "pure_ood",
                "model": model,
                "scenario": "target_extrapolation",
                "path": relative_path,
            }
        )
    return index


@pytest.mark.parametrize(
    "frame",
    [
        pd.DataFrame({"ID": [1], "UTS(MPa)_Actual": [10], "UTS(MPa)_Predicted": [9]}),
        pd.DataFrame({"ID": [1], "True_UTSMPa": [10], "Pred_UTSMPa": [9], "set": ["OODTest"]}),
        pd.DataFrame({"ID": [1], "UTS(MPa)_true": [10], "UTS(MPa)_predicted": [9]}),
    ],
)
def test_prediction_schemas_are_normalized(frame: pd.DataFrame) -> None:
    output = normalize_prediction_frame(frame, "UTS(MPa)")
    assert output.to_dict(orient="records") == [{"sample_id": "1", "y_true": 10, "y_pred": 9}]


def test_catalog_aligns_ids_and_actual_values(tmp_path: Path) -> None:
    splits_root = _write_split(tmp_path)
    relative = "results/pure_ood/traditional_ml/catboost/target_extrapolation/Al/aluminum/UTS(MPa)/target_extrapolation/tradition/predictions/test_predictions.csv"
    prediction = tmp_path / "OOD" / relative
    prediction.parent.mkdir(parents=True)
    pd.DataFrame(
        {
            "ID": [4, 3],
            "Dataset": ["OODTest", "OODTest"],
            "UTS(MPa)_Actual": [430, 420],
            "UTS(MPa)_Predicted": [425, 415],
        }
    ).to_csv(prediction, index=False)
    index = _write_index(tmp_path, relative)
    job = discover_split_jobs(splits_root, project_root=tmp_path)[0]
    catalog = PredictionCatalog.from_index(index, ood_root=tmp_path / "OOD")
    test = pd.read_csv(job.test_path)
    aligned, candidate = load_aligned_predictions(job, "catboost", catalog, test)
    assert aligned["sample_id"].tolist() == ["3", "4"]
    assert candidate.path == prediction.resolve()


def test_actual_mismatch_is_rejected(tmp_path: Path) -> None:
    splits_root = _write_split(tmp_path)
    relative = "results/pure_ood/traditional_ml/catboost/target_extrapolation/Al/aluminum/UTS(MPa)/target_extrapolation/tradition/predictions/test_predictions.csv"
    prediction = tmp_path / "OOD" / relative
    prediction.parent.mkdir(parents=True)
    pd.DataFrame(
        {"ID": [3, 4], "UTS(MPa)_Actual": [999, 430], "UTS(MPa)_Predicted": [415, 425]}
    ).to_csv(prediction, index=False)
    index = _write_index(tmp_path, relative)
    job = discover_split_jobs(splits_root, project_root=tmp_path)[0]
    catalog = PredictionCatalog.from_index(index, ood_root=tmp_path / "OOD")
    with pytest.raises(FileNotFoundError, match="actual targets differ"):
        load_aligned_predictions(job, "catboost", catalog, pd.read_csv(job.test_path))


def test_test_index_fallback_maps_to_split_ids() -> None:
    frame = pd.DataFrame(
        {"__test_index__": [1, 0], "UTS(MPa)_true": [20, 10], "UTS(MPa)_predicted": [19, 11]}
    )
    output = normalize_prediction_frame(
        frame, "UTS(MPa)", sample_ids_by_test_index=("sample-a", "sample-b")
    )
    assert output["sample_id"].tolist() == ["sample-b", "sample-a"]


def test_fewshot_catalog_excludes_non_gpt54_predictions(tmp_path: Path) -> None:
    ood_root = tmp_path / "OOD"
    index = ood_root / "summary" / "predictions_index.csv"
    index.parent.mkdir(parents=True)
    paths = [
        "results/pure_ood/fewshot_gpt54/target_extrapolation/ti_uts_target_extrapolation/kilig/DeepSeek-R1-0528/predictions.csv",
        "results/pure_ood/fewshot_gpt54/target_extrapolation/ti_uts_target_extrapolation/kilig/gpt-5.4/predictions.csv",
    ]
    for relative in paths:
        path = ood_root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("ID,x_true,x_predicted\n1,1,1\n", encoding="utf-8")
    with index.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["mode", "model", "scenario", "path"])
        writer.writeheader()
        for relative in paths:
            writer.writerow(
                {
                    "mode": "pure_ood",
                    "model": "fewshot_gpt54",
                    "scenario": "target_extrapolation",
                    "path": relative,
                }
            )
    catalog = PredictionCatalog.from_index(index, ood_root=ood_root)
    assert len(catalog.candidates) == 1
    assert "gpt-5.4" in catalog.candidates[0].relative_path


def test_alloy_filter_prunes_unrelated_manifest_families_before_json_loading(
    tmp_path: Path,
) -> None:
    splits_root = _write_split(tmp_path)
    unrelated = splits_root / "MatbenchLogGvrh" / "task" / "split_manifest.json"
    unrelated.parent.mkdir(parents=True)
    unrelated.write_text("not valid JSON", encoding="utf-8")
    jobs = discover_split_jobs(splits_root, project_root=tmp_path, alloys=("Al",))
    assert len(jobs) == 1
    assert jobs[0].alloy == "Al"
