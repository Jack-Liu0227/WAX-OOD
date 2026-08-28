from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from scripts.elastic_modulus_rx_analysis.config import load_config
from scripts.elastic_modulus_rx_analysis.workflow import (
    _load_paired_source_identity,
    _source_distances,
    _structural_descriptors,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_schema_v3_config_declares_layout_grid_and_publication_contract() -> None:
    config = load_config(PROJECT_ROOT / "configs" / "elastic_modulus_rx_analysis.yaml")
    assert config.schema_version == 3
    assert config.database_null_replicates == 10_000
    assert config.permutation_replicates == 10_000
    assert config.bootstrap_replicates == 2_000
    assert config.inner_splits == 3
    assert len(config.model_candidates) == 8
    assert config.dpi == 600
    assert config.output_dir.name == "elastic_modulus_rx_analysis"
    assert config.splits_root.name == "ood_splits"
    assert config.result_directories == {
        "ofm": "ofm",
        "composition": "composition",
        "comparison": "comparison",
    }
    assert {profile.profile_id for profile in config.profiles} == {"ofm", "composition"}
    assert config.high_tail_fraction == 0.2
    assert set(config.performance_label_offsets) == {"pooled_r2", "pooled_nrmse"}
    assert all(
        set(offsets) == set(config.task_order)
        for offsets in config.performance_label_offsets.values()
    )
    assert all(task.id_column is None for task in config.tasks)


def test_schema_v3_distance_cache_deduplicates_shared_native_profile_rows(
    tmp_path: Path,
) -> None:
    config = load_config(PROJECT_ROOT / "configs" / "elastic_modulus_rx_analysis.yaml")
    config = replace(config, output_dir=tmp_path / "elastic_modulus_rx_analysis")
    columns = {
        "method_short": ["RandCV", "RandCV"],
        "fold": ["fold_0", "fold_0"],
        "space": ["X-space", "X-space"],
        "split_w": [1.0, 2.0],
    }
    ofm = pd.DataFrame(
        {
            **columns,
            "task_id": ["reference-task", "paired-task"],
            "representation_id": ["native", "ofm"],
        }
    )
    composition = pd.DataFrame(
        {
            **columns,
            "task_id": ["reference-task", "paired-task"],
            "representation_id": ["native", "composition_fraction_v1"],
        }
    )
    for profile, table in (("ofm", ofm), ("composition", composition)):
        path = config.result_dir(profile) / "csv" / "split_distances.csv"
        path.parent.mkdir(parents=True)
        table.to_csv(path, index=False)
    combined = _source_distances(config, False, migrate_legacy_layout=False)
    assert len(combined) == 3
    assert set(combined["representation_id"]) == {
        "native",
        "ofm",
        "composition_fraction_v1",
    }


def test_schema_v3_structural_cache_replays_by_shared_sample_id(tmp_path: Path) -> None:
    config = load_config(PROJECT_ROOT / "configs" / "elastic_modulus_rx_analysis.yaml")
    config = replace(config, output_dir=tmp_path / "elastic_modulus_rx_analysis")
    identity = pd.DataFrame({"sample_id": ["sample-a", "sample-b"]})
    cache = config.result_dir("comparison") / "chemistry" / "structural_features.csv"
    cache.parent.mkdir(parents=True)
    pd.DataFrame(
        {
            "sample_id": ["sample-b", "sample-a"],
            "density_g_cm3": [2.0, 1.0],
            "volume_per_atom_a3": [20.0, 10.0],
            "packing_fraction": [0.6, 0.5],
            "mean_coordination": [8.0, 7.0],
            "sd_coordination": [1.2, 1.1],
        }
    ).to_csv(cache, index=False)
    replayed = _structural_descriptors(config, identity, smoke=False)
    assert replayed["sample_id"].tolist() == ["sample-a", "sample-b"]
    assert replayed["density_g_cm3"].tolist() == [1.0, 2.0]


@pytest.mark.parametrize(
    "second_structures",
    (["beta", "alpha"], ["alpha", "changed"]),
    ids=("reordered", "mismatched"),
)
def test_paired_source_identity_rejects_structure_misalignment(
    tmp_path: Path,
    second_structures: list[str],
) -> None:
    config = load_config(PROJECT_ROOT / "configs" / "elastic_modulus_rx_analysis.yaml")
    paths = (tmp_path / "first.csv", tmp_path / "second.csv")
    pd.DataFrame({"structure": ["alpha", "beta"], "first_target": [1.0, 2.0]}).to_csv(
        paths[0], index=False
    )
    pd.DataFrame({"structure": second_structures, "second_target": [3.0, 4.0]}).to_csv(
        paths[1], index=False
    )
    tasks = (
        replace(config.tasks[0], data_path=paths[0], target_column="first_target", id_column=None),
        replace(config.tasks[1], data_path=paths[1], target_column="second_target", id_column=None),
    )
    with pytest.raises(ValueError, match="canonical structures differ at source index"):
        _load_paired_source_identity(replace(config, tasks=tasks))
