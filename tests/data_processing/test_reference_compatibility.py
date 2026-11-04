from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from reference_helpers import (
    assert_frames_identical,
    load_reference_manifest,
    resolve_reference_artifact,
)

from scripts.data_processing import OODSplitConfig, PreparedFold, PreparedSplit, split_ood

AL_REFERENCE_STRATEGIES = (
    "target_extrapolation",
    "sparse_x_single",
    "sparse_y_single",
    "sparse_x_cluster",
    "sparse_y_cluster",
    "loco",
    "random_cv_baseline",
    "hybrid_extrapolation_sparse_x_single",
    "hybrid_extrapolation_sparse_y_single",
    "hybrid_extrapolation_sparse_x_cluster",
    "hybrid_extrapolation_sparse_y_cluster",
    "hybrid_extrapolation_loco",
    "hybrid_extrapolation_random_cv",
)


def _config_from_manifest(manifest: dict[str, Any], processing_cols: list[str]) -> OODSplitConfig:
    params = manifest["method_params"]
    return OODSplitConfig(
        strategy=manifest["split_strategy"],
        target_col=manifest["target_column"],
        random_state=int(manifest["random_state"]),
        processing_cols=processing_cols,
        test_size=float(params.get("test_size", 0.2)),
        outer_test_size=float(params.get("outer_test_size", 0.2)),
        extrapolation_side=str(params.get("extrapolation_side", "low_to_high")),
        sparse_candidate_pool_size=int(params.get("sparse_candidate_pool_size", 500)),
        sparse_cluster_count=int(params.get("sparse_cluster_count", 5)),
        sparse_samples_per_cluster=int(params.get("sparse_samples_per_cluster", 1)),
        sparse_kde_bandwidth=params.get("sparse_kde_bandwidth"),
        sparse_neighbors_per_seed=int(params.get("sparse_neighbors_per_seed", 5)),
        loco_cluster_count=int(params.get("loco_cluster_count", 5)),
        baseline_num_folds=int(params.get("baseline_num_folds", 5)),
    )


def _assert_split_matches_entry(
    split: PreparedSplit, entry: dict[str, Any], reference_root: Path, manifest_path: Path
) -> None:
    assert split.train_label == entry["train_label"]
    assert split.test_label == entry["test_label"]
    assert split.summary == entry["split_summary"]
    reference_train = pd.read_csv(
        resolve_reference_artifact(reference_root, manifest_path, entry["train_file"])
    )
    reference_test = pd.read_csv(
        resolve_reference_artifact(reference_root, manifest_path, entry["test_file"])
    )
    assert_frames_identical(split.train_df, reference_train)
    assert_frames_identical(split.test_df, reference_test)
    for name, raw_path in entry.get("test_set_files", {}).items():
        assert name in split.test_sets
        reference_test_set = pd.read_csv(
            resolve_reference_artifact(reference_root, manifest_path, raw_path)
        )
        assert_frames_identical(split.test_sets[name], reference_test_set)


def _assert_result_matches_manifest(
    result: PreparedSplit | list[PreparedFold],
    manifest: dict[str, Any],
    reference_root: Path,
    manifest_path: Path,
) -> None:
    if manifest["is_multi_fold"]:
        assert isinstance(result, list)
        assert len(result) == manifest["fold_count"]
        by_index = {fold.fold_index: fold for fold in result}
        for expected_fold in manifest["folds"]:
            actual_fold = by_index[expected_fold["fold_index"]]
            assert actual_fold.held_out_cluster_id == expected_fold["held_out_cluster_id"]
            _assert_split_matches_entry(
                actual_fold.split, expected_fold, reference_root, manifest_path
            )
    else:
        assert isinstance(result, PreparedSplit)
        _assert_split_matches_entry(result, manifest["split"], reference_root, manifest_path)


@pytest.mark.golden
@pytest.mark.slow
@pytest.mark.parametrize("strategy", AL_REFERENCE_STRATEGIES)
def test_aluminum_strategies_match_bert_ml_reference(
    strategy: str,
    project_root: Path,
    reference_root: Path,
    dataset_catalog: dict[str, dict[str, object]],
) -> None:
    manifest_path, manifest = load_reference_manifest(
        reference_root, "Al", "aluminum", "UTS(MPa)", strategy
    )
    assert manifest_path.exists()
    dataset = dataset_catalog["Al"]
    frame = pd.read_csv(project_root / str(dataset["raw_data"]))
    config = _config_from_manifest(manifest, [str(value) for value in dataset["processing_cols"]])
    result = split_ood(frame, config)
    _assert_result_matches_manifest(result, manifest, reference_root, manifest_path)


def _top_level_reference_manifests(reference_root: Path) -> list[Path]:
    manifests: list[Path] = []
    for path in reference_root.rglob("split_manifest.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if payload.get("schema_version") == 1 and "method_params" in payload:
            manifests.append(path)
    return sorted(manifests)


@pytest.mark.golden
@pytest.mark.slow
@pytest.mark.skipif(
    os.environ.get("OOD_GOLDEN_FULL") != "1",
    reason="set OOD_GOLDEN_FULL=1 to recompute the complete BERT_ML reference matrix",
)
def test_full_reference_matrix(
    project_root: Path, reference_root: Path, dataset_catalog: dict[str, dict[str, object]]
) -> None:
    for manifest_path in _top_level_reference_manifests(reference_root):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        alloy_type = manifest["alloy_type"]
        dataset = dataset_catalog[alloy_type]
        frame = pd.read_csv(project_root / str(dataset["raw_data"]))
        config = _config_from_manifest(
            manifest, [str(value) for value in dataset["processing_cols"]]
        )
        result = split_ood(frame, config)
        _assert_result_matches_manifest(result, manifest, reference_root, manifest_path)


def test_reference_manifest_artifact_paths_are_resolvable(reference_root: Path) -> None:
    manifest_path, manifest = load_reference_manifest(
        reference_root, "Al", "aluminum", "UTS(MPa)", "target_extrapolation"
    )
    train_path = resolve_reference_artifact(
        reference_root, manifest_path, manifest["split"]["train_file"]
    )
    test_path = resolve_reference_artifact(
        reference_root, manifest_path, manifest["split"]["test_file"]
    )
    assert train_path.exists()
    assert test_path.exists()
