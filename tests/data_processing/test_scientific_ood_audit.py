from __future__ import annotations

from scripts.data_processing import OODSplitConfig, PreparedSplit, split_ood


def test_x_space_excludes_ids_metadata_target_and_other_properties(synthetic_alloy_df) -> None:
    result = split_ood(
        synthetic_alloy_df,
        OODSplitConfig(
            strategy="sparse_x_single",
            target_col="UTS(MPa)",
            processing_cols=["Solution Temperature(℃)", "Solution Time(h)"],
            sparse_candidate_pool_size=30,
            sparse_cluster_count=3,
        ),
    )
    assert isinstance(result, PreparedSplit)
    selected = set(result.summary["x_space_feature_columns"])
    assert selected == {
        "Al(wt%)",
        "Cu(wt%)",
        "Mg(wt%)",
        "Solution Temperature(℃)",
        "Solution Time(h)",
    }
    assert "ID" not in selected
    assert "References" not in selected
    assert "UTS(MPa)" not in selected
    assert "YS(MPa)" not in selected
    assert result.summary["excluded_property_columns"] == ["YS(MPa)"]


def test_sparse_test_rows_come_from_low_density_candidate_pool(synthetic_alloy_df) -> None:
    result = split_ood(
        synthetic_alloy_df,
        OODSplitConfig(
            strategy="sparse_y_single",
            target_col="UTS(MPa)",
            processing_cols=["Solution Temperature(℃)", "Solution Time(h)"],
            sparse_candidate_pool_size=20,
            sparse_cluster_count=4,
        ),
    )
    assert isinstance(result, PreparedSplit)
    assert result.trace is not None
    candidate_ids = set(result.trace.candidate_pool["__row_id__"])
    selected_ids = set(result.trace.selected_test_rows["__row_id__"])
    assert selected_ids.issubset(candidate_ids)
    threshold = result.trace.density_scores.nsmallest(20, "selection_density")[
        "selection_density"
    ].max()
    assert result.trace.selected_test_rows["selection_density"].max() <= threshold
