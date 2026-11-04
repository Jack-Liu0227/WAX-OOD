from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.analysis.severity import WSettings
from scripts.analysis.severity_workflow import compute_split_table
from scripts.data_processing.severity_splits import SeveritySplit, discover_splits, load_frames

FEATURES = ["Ni", "Cr", "temp"]
TARGET = "UTS(MPa)"


def write_split_csv(path: Path, offset: float, rows: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "ID": [f"{path.stem}-{index}" for index in range(rows)],
            "Ni": rng.normal(10.0 + offset, 0.5, rows),
            "Cr": rng.normal(18.0 + offset, 0.5, rows),
            "temp": rng.normal(1050.0 + 20.0 * offset, 5.0, rows),
            TARGET: rng.normal(800.0 + 40.0 * offset, 10.0, rows),
        }
    ).to_csv(path, index=False)


def write_manifest(root: Path, strategy: str, *, folds: int, offset: float, seed: int) -> Path:
    directory = root / "Ti" / "titanium" / "UTS(MPa)" / strategy
    directory.mkdir(parents=True, exist_ok=True)
    summary = {
        "x_space_feature_columns": FEATURES,
        "x_space_feature_roles": {name: "composition" for name in FEATURES},
    }
    payload: dict[str, object] = {
        "alloy_type": "Ti",
        "data_file": "titanium_Processed_cleaned.csv",
        "target_column": TARGET,
        "split_strategy": strategy,
        "is_multi_fold": folds > 1,
    }
    if folds > 1:
        entries = []
        for index in range(folds):
            base = directory / "folds" / f"fold_{index}" / "split_data"
            write_split_csv(base / "train.csv", 0.0, 24, seed + index)
            write_split_csv(base / "test.csv", offset, 12, seed + 100 + index)
            entries.append(
                {
                    "fold_index": index,
                    "train_file": str(base / "train.csv"),
                    "test_file": str(base / "test.csv"),
                    "split_summary": summary,
                }
            )
        payload["folds"] = entries
    else:
        base = directory / "split_data"
        write_split_csv(base / "train.csv", 0.0, 24, seed)
        write_split_csv(base / "test.csv", offset, 12, seed + 100)
        payload["split"] = {
            "train_file": str(base / "train.csv"),
            "test_file": str(base / "test.csv"),
            "split_summary": summary,
        }
    manifest = directory / "split_manifest.json"
    manifest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return manifest


@pytest.fixture()
def splits_root(tmp_path: Path) -> Path:
    root = tmp_path / "ood_splits"
    write_manifest(root, "random_cv_baseline", folds=2, offset=0.0, seed=1)
    write_manifest(root, "loco", folds=2, offset=4.0, seed=200)
    write_manifest(root, "target_extrapolation", folds=1, offset=8.0, seed=400)
    write_manifest(root, "hybrid_extrapolation_loco", folds=1, offset=4.0, seed=600)
    return root


def test_discovery_skips_hybrid_and_expands_folds(splits_root: Path, tmp_path: Path) -> None:
    splits = discover_splits(splits_root, project_root=tmp_path)
    assert {split.method_short for split in splits} == {"RandCV", "LOCO", "Extra."}
    assert not any("hybrid" in split.strategy for split in splits)
    folds = sorted(split.fold for split in splits if split.method_short == "RandCV")
    assert folds == ["fold_0", "fold_1"]
    assert all(split.feature_columns == tuple(FEATURES) for split in splits)
    train, test = load_frames(splits[0])
    assert not train.empty and (not test.empty)


def test_method_filter_is_respected(splits_root: Path, tmp_path: Path) -> None:
    splits = discover_splits(splits_root, project_root=tmp_path, methods=["LOCO"])
    assert {split.method_short for split in splits} == {"LOCO"}
    with pytest.raises(ValueError, match="no pure-OOD splits"):
        discover_splits(splits_root, project_root=tmp_path, tasks=["Al-UTS"])


def test_external_representation_features_align_by_stable_id(tmp_path: Path) -> None:
    train_path = tmp_path / "train.csv"
    test_path = tmp_path / "test.csv"
    pd.DataFrame({"ID": ["b", "a"], TARGET: [2.0, 1.0]}).to_csv(train_path, index=False)
    pd.DataFrame({"ID": ["c"], TARGET: [3.0]}).to_csv(test_path, index=False)
    feature_path = tmp_path / "x_space_features.parquet"
    pd.DataFrame({"ID": ["a", "b", "c"], "ofm_0000": [10.0, 20.0, 30.0]}).to_parquet(
        feature_path, index=False
    )
    split = SeveritySplit(
        manifest_path=tmp_path / "split_manifest.json",
        alloy="Matbench",
        dataset="toy",
        target=TARGET,
        strategy="loco",
        method_short="LOCO",
        task_id="toy",
        fold="single",
        train_path=train_path,
        test_path=test_path,
        feature_columns=("ofm_0000",),
        representation_id="ofm",
        representation_kind="ofm",
        trace_features_path=feature_path,
    )
    train, test = load_frames(split)
    assert train["ofm_0000"].tolist() == [20.0, 10.0]
    assert test["ofm_0000"].tolist() == [30.0]


def test_cache_avoids_recomputation(
    splits_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import scripts.analysis.severity_workflow as workflow

    splits = discover_splits(splits_root, project_root=tmp_path, methods=["LOCO"])
    cache = tmp_path / "cache"
    settings = WSettings()
    first = compute_split_table(splits, settings, cache_dir=cache)
    assert len(list(cache.glob("*.json"))) == len(splits)

    def fail(*args: object, **kwargs: object) -> None:
        raise AssertionError("cached splits must not be recomputed")

    monkeypatch.setattr(workflow, "split_distances", fail)
    second = compute_split_table(splits, settings, cache_dir=cache)
    pd.testing.assert_frame_equal(
        first.sort_values(["fold", "space"]).reset_index(drop=True),
        second.sort_values(["fold", "space"]).reset_index(drop=True),
    )
    with pytest.raises(AssertionError, match="must not be recomputed"):
        compute_split_table(splits, settings, cache_dir=cache, force=True)
