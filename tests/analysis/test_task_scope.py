from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.data_processing.partitions import SplitJob
from scripts.data_processing.task_scope import (
    TaskScope,
    apply_task_scope,
    base_strategy,
    load_task_scope,
    normalized_subset,
    task_display_name,
    task_id_for,
)


@pytest.mark.parametrize(
    ("alloy", "target", "expected"),
    [
        ("Al", "UTS(MPa)", "al_uts"),
        ("HEA", "El(%)", "hea_el"),
        ("HEA", "YS(MPa)", "hea_ys"),
        ("MatbenchSteels", "yield strength", "matbench_steel_ys"),
        ("Steel", "YS(MPa)", "steel_ys"),
        ("Ti", "UTS(MPa)", "ti_uts"),
    ],
)
def test_task_ids_are_semantic(alloy: str, target: str, expected: str) -> None:
    assert task_id_for(alloy, target) == expected


def test_task_display_names_are_english() -> None:
    job = SimpleNamespace(alloy="Al", target="UTS(MPa)")
    assert task_display_name(job) == "Al - UTS"


def test_task_scope_excludes_only_requested_steel_tasks(tmp_path: Path) -> None:
    path = tmp_path / "scope.yaml"
    path.write_text(
        "\nincluded_tasks:\n  - hea_uts\n  - matbench_steel_ys\n  - steel_uts\nexcluded_tasks:\n  - hea_ys\n  - steel_ys\n".strip(),
        encoding="utf-8",
    )
    scope = load_task_scope(path)
    assert scope.allows("matbench_steel_ys")
    assert not scope.allows("hea_ys")
    assert not scope.allows("steel_ys")


def test_task_scope_rejects_unknown_task(tmp_path: Path) -> None:
    path = tmp_path / "scope.yaml"
    path.write_text("included_tasks: [unknown_task]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown tasks"):
        load_task_scope(path)


def test_strategy_and_hybrid_subset_normalization() -> None:
    assert base_strategy("hybrid_extrapolation_sparse_x_single") == "sparse_x_single"
    assert base_strategy("random_cv_baseline") == "random_cv"
    assert normalized_subset("test_inner_ood") == "inner_ood"
    assert normalized_subset("test_extrapolation_high20") == "extrapolation"


def test_explicit_scope_skips_unclassified_split_families(tmp_path: Path) -> None:

    def job(alloy: str, target: str) -> SplitJob:
        return SplitJob(
            manifest_path=tmp_path / alloy / "split_manifest.json",
            mode="pure_ood",
            alloy=alloy,
            dataset=alloy,
            target=target,
            strategy="target_extrapolation",
            scenario="target_extrapolation",
            fold_index=None,
            train_path=tmp_path / alloy / "train.csv",
            test_path=tmp_path / alloy / "test.csv",
            feature_columns=("x",),
            feature_roles={"x": "composition"},
            train_identity={},
            test_identity={},
            test_subsets={},
        )

    scope = TaskScope(frozenset({"al_uts"}), frozenset())
    selected = apply_task_scope(
        [job("MatbenchLogGvrh", "log10(G_VRH)"), job("Al", "UTS(MPa)")], scope
    )
    assert [item.alloy for item in selected] == ["Al"]
