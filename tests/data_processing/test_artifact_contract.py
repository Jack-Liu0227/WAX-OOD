from __future__ import annotations

import json

from scripts.data_processing import OODSplitConfig, PreparedSplit, split_ood
from scripts.data_processing.artifacts import build_split_output_dir, write_split_bundle

TARGET_EXTRAPOLATION_PARAMS = {
    "split_strategy": "target_extrapolation",
    "test_size": 0.2,
    "extrapolation_side": "low_to_high",
}
HYBRID_SPARSE_X_SINGLE_PARAMS = {
    "split_strategy": "hybrid_extrapolation_sparse_x_single",
    "test_size": 0.2,
    "outer_test_size": 0.2,
    "inner_strategy": "sparse_x_single",
    "sparse_candidate_pool_size": 500,
    "sparse_cluster_count": 5,
    "sparse_samples_per_cluster": 1,
    "sparse_kde_bandwidth": None,
}
LOCO_PARAMS = {"split_strategy": "loco", "test_size": 0.2, "loco_cluster_count": 4}


def test_writer_uses_direct_strategy_directory_and_manifest_contract(
    tmp_path, synthetic_alloy_df
) -> None:
    result = split_ood(
        synthetic_alloy_df,
        OODSplitConfig(
            strategy="target_extrapolation",
            target_col="UTS(MPa)",
            processing_cols=["Solution Temperature(℃)", "Solution Time(h)"],
        ),
    )
    assert isinstance(result, PreparedSplit)
    output_dir = build_split_output_dir(
        tmp_path / "output" / "ood_splits",
        "Synthetic",
        "datasets/synthetic.csv",
        "UTS(MPa)",
        "target_extrapolation",
    )
    assert output_dir.name == "target_extrapolation"
    manifest = write_split_bundle(
        output_dir,
        result,
        alloy_type="Synthetic",
        data_file="datasets/synthetic.csv",
        target_column="UTS(MPa)",
        method_name="target_extrapolation",
        method_params=TARGET_EXTRAPOLATION_PARAMS,
        random_state=42,
    )
    manifest_path = output_dir / "split_manifest.json"
    assert manifest_path.exists()
    assert json.loads(manifest_path.read_text(encoding="utf-8")) == manifest
    assert manifest["schema_version"] == 1
    assert manifest["output_dir"] == str(output_dir)
    assert manifest["is_multi_fold"] is False
    assert "combined_test_file" not in manifest["split"]
    assert "test_set_files" not in manifest["split"]
    assert manifest["split"]["train_identity"]["row_count"] == 48
    assert manifest["split"]["test_identity"]["row_count"] == 12
    split_dir = output_dir / "split_data"
    assert (split_dir / "train_low.csv").exists()
    assert (split_dir / "test_high.csv").exists()
    assert (split_dir / "split_summary.json").exists()
    assert (split_dir / "trace" / "x_space_features.parquet").exists()
    assert (split_dir / "trace" / "projection_overview.png").exists()
    from PIL import Image

    with Image.open(split_dir / "trace" / "projection_overview.png") as picture:
        assert picture.format == "PNG"
        assert all(abs(value - 600) < 0.05 for value in picture.info["dpi"])


def test_writer_records_hybrid_test_sets(tmp_path, synthetic_alloy_df) -> None:
    result = split_ood(
        synthetic_alloy_df,
        OODSplitConfig(
            strategy="hybrid_extrapolation_sparse_x_single",
            target_col="UTS(MPa)",
            processing_cols=["Solution Temperature(℃)", "Solution Time(h)"],
            sparse_candidate_pool_size=500,
            sparse_cluster_count=5,
        ),
    )
    assert isinstance(result, PreparedSplit)
    output_dir = build_split_output_dir(
        tmp_path,
        "Synthetic",
        "datasets/synthetic.csv",
        "UTS(MPa)",
        "hybrid_extrapolation_sparse_x_single",
    )
    assert output_dir.name == "hybrid_extrapolation_sparse_x_single"
    manifest = write_split_bundle(
        output_dir,
        result,
        alloy_type="Synthetic",
        data_file="datasets/synthetic.csv",
        target_column="UTS(MPa)",
        method_name="hybrid_extrapolation_sparse_x_single",
        method_params=HYBRID_SPARSE_X_SINGLE_PARAMS,
        random_state=42,
    )
    entry = manifest["split"]
    assert entry["combined_test_file"] == entry["test_file"]
    assert set(entry["test_set_files"]) == {"test_extrapolation_high20", "test_inner_ood"}
    assert entry["test_set_identities"]["test_extrapolation_high20"]["row_count"] == 12
    assert entry["test_set_identities"]["test_inner_ood"]["row_count"] == 5


def test_writer_records_multi_fold_layout(tmp_path, synthetic_alloy_df) -> None:
    result = split_ood(
        synthetic_alloy_df,
        OODSplitConfig(
            strategy="loco",
            target_col="UTS(MPa)",
            processing_cols=["Solution Temperature(℃)", "Solution Time(h)"],
            loco_cluster_count=4,
        ),
    )
    assert isinstance(result, list)
    output_dir = build_split_output_dir(
        tmp_path, "Synthetic", "datasets/synthetic.csv", "UTS(MPa)", "loco"
    )
    manifest = write_split_bundle(
        output_dir,
        result,
        alloy_type="Synthetic",
        data_file="datasets/synthetic.csv",
        target_column="UTS(MPa)",
        method_name="loco",
        method_params=LOCO_PARAMS,
        random_state=42,
    )
    assert manifest["is_multi_fold"] is True
    assert manifest["fold_count"] == 4
    for fold_index in range(4):
        assert (
            output_dir / "folds" / f"fold_{fold_index}" / "split_data" / "split_summary.json"
        ).exists()
