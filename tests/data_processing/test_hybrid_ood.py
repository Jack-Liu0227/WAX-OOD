from __future__ import annotations

from collections import Counter

from scripts.data_processing import OODSplitConfig, PreparedSplit, split_ood

PROCESSING_COLS = ["Solution Temperature(℃)", "Solution Time(h)"]


def test_hybrid_sparse_keeps_outer_and_inner_test_sets_separate(synthetic_alloy_df) -> None:
    result = split_ood(
        synthetic_alloy_df,
        OODSplitConfig(
            strategy="hybrid_extrapolation_sparse_x_single",
            target_col="UTS(MPa)",
            processing_cols=PROCESSING_COLS,
            outer_test_size=0.2,
            sparse_candidate_pool_size=30,
            sparse_cluster_count=3,
            sparse_samples_per_cluster=1,
        ),
    )
    assert isinstance(result, PreparedSplit)
    outer = result.test_sets["test_extrapolation_high20"]
    inner = result.test_sets["test_inner_ood"]
    assert len(outer) == 12
    assert len(inner) == 3
    assert set(outer["ID"]).isdisjoint(inner["ID"])
    assert set(outer["ID"]).union(inner["ID"]) == set(result.test_df["ID"])
    sorted_targets = synthetic_alloy_df.sort_values("UTS(MPa)")
    assert set(outer["ID"]) == set(sorted_targets.tail(12)["ID"])


def test_hybrid_loco_inner_folds_cover_each_non_outer_row_once(synthetic_alloy_df) -> None:
    folds = split_ood(
        synthetic_alloy_df,
        OODSplitConfig(
            strategy="hybrid_extrapolation_loco",
            target_col="UTS(MPa)",
            processing_cols=PROCESSING_COLS,
            outer_test_size=0.2,
            loco_cluster_count=4,
        ),
    )
    assert isinstance(folds, list)
    outer_ids = set(folds[0].split.test_sets["test_extrapolation_high20"]["ID"])
    assert all(
        set(fold.split.test_sets["test_extrapolation_high20"]["ID"]) == outer_ids for fold in folds
    )
    inner_ids = [
        value for fold in folds for value in fold.split.test_sets["test_inner_ood"]["ID"].tolist()
    ]
    expected_inner = set(synthetic_alloy_df["ID"]).difference(outer_ids)
    assert Counter(inner_ids) == Counter(expected_inner)
