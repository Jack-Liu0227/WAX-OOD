from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from severity_map.representation_profiles import (
    RepresentationProfileSpec,
    build_fold_severity_table,
    compose_representation_profile,
    validate_profile_pair,
)


def _rows(representation: str, task: str, loco_folds: int) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for method, folds in (
        ("RandCV", ("fold_0", "fold_1")),
        ("LOCO", tuple(f"zone_{index}" for index in range(loco_folds))),
        ("Extra.", ("single",)),
    ):
        for index, fold in enumerate(folds):
            for space, base in (("X-space", 2.0), ("Y-space", 3.0)):
                rows.append(
                    {
                        "task_id": task,
                        "method_short": method,
                        "fold": fold,
                        "space": space,
                        "split_w": base * (1 + index),
                        "train_n": 8,
                        "test_n": 2 if fold == "fold_0" else 6,
                        "representation_id": representation,
                        "representation_kind": "unrelated_descriptor",
                        "status": "ok",
                    }
                )
    return pd.DataFrame.from_records(rows)


def test_fold_table_preserves_variable_folds_and_weighted_reference() -> None:
    source = pd.concat(
        [
            _rows("sensor_grid", "orchard_yield", 3),
            _rows("spectral_bins", "river_flow", 7),
        ],
        ignore_index=True,
    )
    folds = build_fold_severity_table(source)
    assert len(folds) == (2 + 3 + 1) + (2 + 7 + 1)
    orchard_random = folds[
        folds["task_id"].eq("orchard_yield") & folds["method_short"].eq("RandCV")
    ]
    assert orchard_random["fold"].tolist() == ["fold_0", "fold_1"]
    assert np.isclose(orchard_random["Wx_random"].iloc[0], (2 * 2 + 4 * 6) / 8)
    assert np.isclose(
        np.average(orchard_random["Rx"], weights=orchard_random["test_n"]),
        1.0,
    )


def test_profile_selection_is_dataset_agnostic_and_pair_validated() -> None:
    source = pd.concat(
        [
            _rows("sensor_grid", "orchard_yield", 3),
            _rows("spectral_bins", "orchard_yield", 3),
            _rows("sensor_grid", "river_flow", 7),
            _rows("spectral_bins", "river_flow", 7),
        ],
        ignore_index=True,
    )
    first = RepresentationProfileSpec(
        "field_primary",
        {"orchard_yield": "sensor_grid", "river_flow": "spectral_bins"},
        ("river_flow", "orchard_yield"),
    )
    second = RepresentationProfileSpec(
        "field_sensitivity",
        {"orchard_yield": "spectral_bins", "river_flow": "sensor_grid"},
        ("river_flow", "orchard_yield"),
    )
    first_folds, first_summary = compose_representation_profile(source, first)
    second_folds, _ = compose_representation_profile(source, second)
    validate_profile_pair(first_folds, second_folds)
    assert first_folds["task_id"].iloc[0] == "river_flow"
    assert first_summary.groupby("task_id").size().to_dict() == {
        "orchard_yield": 3,
        "river_flow": 3,
    }


def test_fold_table_rejects_missing_baseline_duplicate_and_nonfinite() -> None:
    base = _rows("sensor_grid", "orchard_yield", 2)
    with pytest.raises(ValueError, match="requires a RandCV baseline"):
        build_fold_severity_table(base[~base["method_short"].eq("RandCV")])
    with pytest.raises(ValueError, match="duplicate fold-space"):
        build_fold_severity_table(pd.concat([base, base.iloc[[0]]], ignore_index=True))
    broken = base.copy()
    broken.loc[0, "split_w"] = np.inf
    with pytest.raises(ValueError, match="non-finite"):
        build_fold_severity_table(broken)
