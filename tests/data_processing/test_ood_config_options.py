from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from scripts.data_processing import OODSplitConfig


def test_yaml_cluster_options_are_strict_but_sparse_and_loco_may_differ() -> None:
    with pytest.raises(ValueError, match="sparse_cluster_count must be 5 or 50"):
        OODSplitConfig(
            strategy="loco", target_col="y", sparse_cluster_count=3, enforce_cluster_options=True
        )
    config = OODSplitConfig(
        strategy="loco",
        target_col="y",
        sparse_cluster_count=5,
        loco_cluster_count=50,
        enforce_cluster_options=True,
    )
    assert config.sparse_cluster_count != config.loco_cluster_count


def test_matbench_yaml_cluster_mapping_and_alloy_defaults() -> None:
    root = Path(__file__).resolve().parents[2]
    datasets = yaml.safe_load((root / "configs" / "datasets.yaml").read_text(encoding="utf-8"))[
        "datasets"
    ]
    for name in ("MatbenchLogGvrh", "MatbenchLogKvrh"):
        assert datasets[name]["sparse"]["sparse_cluster_count"] == 50
        assert datasets[name]["loco"]["loco_cluster_count"] == 50
    assert datasets["MatbenchSteels"]["sparse"]["sparse_cluster_count"] == 5
    assert datasets["MatbenchSteels"]["loco"]["loco_cluster_count"] == 5
    assert {
        name for name in datasets if name.startswith("Matbench")
    } == {"MatbenchSteels", "MatbenchLogGvrh", "MatbenchLogKvrh"}
    for name in ("Ti", "Al", "Al2", "HEA", "Steel"):
        assert datasets[name]["sparse"]["sparse_cluster_count"] == 5
        assert datasets[name]["loco"]["loco_cluster_count"] == 5
    assert datasets["Al2"]["raw_data"] == "datasets/Al_Alloys/aluminum_clean_final.csv"
    assert datasets["Al2"]["task_id"] == "Al2-UTS"
