from __future__ import annotations

from collections import Counter

from scripts.data_processing import OODSplitConfig, PreparedSplit, split_ood

PROCESSING_COLS = ["Solution Temperature(℃)", "Solution Time(h)"]


def test_target_extrapolation_is_a_complete_high_tail_partition(synthetic_alloy_df) -> None:
    result = split_ood(
        synthetic_alloy_df,
        OODSplitConfig(
            strategy="target_extrapolation", target_col="UTS(MPa)", processing_cols=PROCESSING_COLS
        ),
    )
    assert isinstance(result, PreparedSplit)
    assert len(result.train_df) == 48
    assert len(result.test_df) == 12
    assert result.train_df["UTS(MPa)"].max() <= result.test_df["UTS(MPa)"].min()
    assert set(result.train_df["ID"]).isdisjoint(result.test_df["ID"])


def test_sparse_single_selects_one_sample_per_cluster(synthetic_alloy_df) -> None:
    result = split_ood(
        synthetic_alloy_df,
        OODSplitConfig(
            strategy="sparse_x_single",
            target_col="UTS(MPa)",
            processing_cols=PROCESSING_COLS,
            sparse_candidate_pool_size=30,
            sparse_cluster_count=3,
            sparse_samples_per_cluster=1,
        ),
    )
    assert isinstance(result, PreparedSplit)
    assert len(result.test_df) == 3
    assert result.summary["sparse_cluster_count_actual"] == 3
    assert result.trace is not None
    assert sorted(result.trace.selected_test_rows["cluster_id"].tolist()) == [0, 1, 2]


def test_loco_folds_cover_every_row_once(synthetic_alloy_df) -> None:
    folds = split_ood(
        synthetic_alloy_df,
        OODSplitConfig(
            strategy="loco",
            target_col="UTS(MPa)",
            processing_cols=PROCESSING_COLS,
            loco_cluster_count=4,
        ),
    )
    assert isinstance(folds, list)
    assert len(folds) == 4
    test_ids = [value for fold in folds for value in fold.split.test_df["ID"].tolist()]
    assert Counter(test_ids) == Counter(synthetic_alloy_df["ID"].tolist())


def test_random_cv_is_explicitly_a_baseline(synthetic_alloy_df) -> None:
    folds = split_ood(
        synthetic_alloy_df,
        OODSplitConfig(
            strategy="random_cv_baseline",
            target_col="UTS(MPa)",
            processing_cols=PROCESSING_COLS,
            baseline_num_folds=5,
        ),
    )
    assert isinstance(folds, list)
    assert len(folds) == 5
    assert all(fold.split.summary["split_mode"] == "random_cv" for fold in folds)
