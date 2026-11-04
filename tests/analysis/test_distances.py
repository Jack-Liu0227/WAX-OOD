from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.analysis.severity import (
    WSettings,
    joint_median_imputed,
    split_distances,
    weighted_fold_mean,
    x_space_distance,
    y_space_distance,
)

FEATURES = ("Ni", "Cr", "temp")
TARGET = "UTS(MPa)"


def make_frame(offset: float, rows: int = 6, *, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "ID": [f"s{offset:g}-{index}" for index in range(rows)],
            "Ni": rng.normal(10.0 + offset, 0.5, rows),
            "Cr": rng.normal(18.0 + offset, 0.5, rows),
            "temp": rng.normal(1050.0 + 20.0 * offset, 5.0, rows),
            TARGET: rng.normal(800.0 + 40.0 * offset, 10.0, rows),
        }
    )


def test_identical_distributions_give_zero_distance() -> None:
    frame = make_frame(0.0, seed=1)
    x = x_space_distance(frame, frame.copy(), FEATURES)
    y = y_space_distance(frame, frame.copy(), TARGET)
    assert x.distance == pytest.approx(0.0, abs=1e-09)
    assert y.distance == pytest.approx(0.0, abs=1e-09)
    assert x.dimension == len(FEATURES)
    assert y.dimension == 1


def test_larger_shift_gives_larger_distance() -> None:
    train = make_frame(0.0, seed=2)
    near = x_space_distance(train, make_frame(1.0, seed=3), FEATURES).distance
    far = x_space_distance(train, make_frame(6.0, seed=3), FEATURES).distance
    assert far > near > 0.0


def test_x_space_uses_every_native_feature() -> None:
    """Wx must be computed on the raw columns, not a reduced subspace."""
    train = make_frame(0.0, seed=4)
    test = make_frame(2.0, seed=5)
    full = x_space_distance(train, test, FEATURES, keep_feature_relevance=True)
    assert full.feature_relevance is not None
    assert tuple(full.feature_relevance.index) == FEATURES
    assert full.feature_relevance.sum() == pytest.approx(full.distance, rel=1e-08)
    partial = x_space_distance(train, test, FEATURES[:2])
    assert full.distance != pytest.approx(partial.distance)


def test_y_space_is_scale_invariant_under_standardization() -> None:
    train = make_frame(0.0, seed=6)
    test = make_frame(3.0, seed=7)
    scaled_train = train.assign(**{TARGET: train[TARGET] * 1000.0})
    scaled_test = test.assign(**{TARGET: test[TARGET] * 1000.0})
    base = y_space_distance(train, test, TARGET).distance
    scaled = y_space_distance(scaled_train, scaled_test, TARGET).distance
    assert scaled == pytest.approx(base, rel=1e-08)


def test_y_space_uses_training_sample_standard_deviation() -> None:
    train = pd.DataFrame({TARGET: [0.0, 2.0]})
    test = pd.DataFrame({TARGET: [4.0]})
    result = y_space_distance(train, test, TARGET)
    scale = np.std([0.0, 2.0], ddof=1)
    standardized_train = np.asarray([-1.0 / scale, 1.0 / scale])
    standardized_test = 3.0 / scale
    expected = np.abs(standardized_train - standardized_test).mean()
    assert result.distance == pytest.approx(expected, abs=1e-12)


def test_legacy_y_joint_scaling_is_available_without_changing_trainref_default() -> None:
    train = pd.DataFrame({TARGET: [0.0, 2.0]})
    test = pd.DataFrame({TARGET: [100.0]})
    trainref = y_space_distance(train, test, TARGET).distance
    joint = y_space_distance(train, test, TARGET, WSettings(y_fit_scope="joint")).distance
    assert joint < trainref


def test_y_space_rejects_zero_training_variance() -> None:
    train = pd.DataFrame({TARGET: [2.0, 2.0]})
    test = pd.DataFrame({TARGET: [3.0]})
    with pytest.raises(ValueError, match="sample standard deviation"):
        y_space_distance(train, test, TARGET)


def test_split_distances_returns_both_spaces() -> None:
    train = make_frame(0.0, seed=8)
    test = make_frame(2.0, seed=9)
    result = split_distances(
        train, test, feature_columns=FEATURES, target_column=TARGET, settings=WSettings()
    )
    assert set(result) == {"X-space", "Y-space"}
    assert result["X-space"].test_n == len(test)
    assert result["Y-space"].train_n == len(train)


def test_joint_median_fills_from_both_sides() -> None:
    train = make_frame(0.0, seed=10)
    test = make_frame(1.0, seed=11)
    train.loc[0, "Ni"] = np.nan
    train_filled, test_filled = joint_median_imputed(train, test, FEATURES)
    combined_median = pd.concat([train["Ni"], test["Ni"]]).median(skipna=True)
    assert train_filled.loc[0, "Ni"] == pytest.approx(combined_median)
    assert not test_filled.isna().any().any()


def test_all_nan_column_raises() -> None:
    train = make_frame(0.0, seed=12)
    test = make_frame(1.0, seed=13)
    train["Ni"] = np.nan
    test["Ni"] = np.nan
    with pytest.raises(ValueError, match="no finite values"):
        joint_median_imputed(train, test, FEATURES)


def test_weighted_fold_mean_weights_by_test_size() -> None:
    values = pd.Series([1.0, 3.0])
    counts = pd.Series([10, 30])
    assert weighted_fold_mean(values, counts) == pytest.approx(2.5)
    assert np.isnan(weighted_fold_mean(pd.Series([np.nan]), pd.Series([5])))
    assert weighted_fold_mean(values, pd.Series([0, 30])) == pytest.approx(3.0)
