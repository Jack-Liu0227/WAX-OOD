import numpy as np
import pandas as pd
import pytest
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from wax.config import PreprocessConfig
from wax.preprocessing import prepare_inputs


def test_prepare_inputs_jointly_scales_and_preserves_indices_and_weights() -> None:
    source = pd.DataFrame(
        {"Ni": [1.0, 3.0], "Cr": [10.0, 14.0], "mass": [1.0, 3.0]}, index=["s1", "s2"]
    )
    target = pd.DataFrame(
        {"Ni": [5.0, 7.0], "Cr": [18.0, 22.0], "mass": [2.0, 2.0]}, index=["t1", "t2"]
    )
    prepared = prepare_inputs(
        source,
        target,
        feature_cols=["Ni", "Cr"],
        source_weights="mass",
        target_weights="mass",
        config=PreprocessConfig(),
    )
    combined = np.vstack([prepared.source, prepared.target])
    np.testing.assert_allclose(combined.mean(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(combined.std(axis=0), 1.0, atol=1e-12)
    np.testing.assert_allclose(prepared.source_weights, [0.25, 0.75])
    np.testing.assert_allclose(prepared.target_weights, [0.5, 0.5])
    assert prepared.source_index.tolist() == ["s1", "s2"]
    assert prepared.target_index.tolist() == ["t1", "t2"]
    assert prepared.feature_names == ("Ni", "Cr")


def test_missing_values_require_an_explicit_policy() -> None:
    source = pd.DataFrame({"Ni": [1.0, np.nan], "Cr": [2.0, 4.0]})
    target = pd.DataFrame({"Ni": [3.0], "Cr": [6.0]})
    with pytest.raises(ValueError, match="missing"):
        prepare_inputs(source, target, feature_cols=["Ni", "Cr"], config=PreprocessConfig())
    median = prepare_inputs(
        source,
        target,
        feature_cols=["Ni", "Cr"],
        config=PreprocessConfig(scaler="none", missing="median"),
    )
    assert median.raw_source[1, 0] == 2.0
    custom = prepare_inputs(
        source,
        target,
        feature_cols=["Ni", "Cr"],
        config=PreprocessConfig(
            scaler="none", missing="custom", custom_imputer=SimpleImputer(strategy="mean")
        ),
    )
    assert custom.raw_source[1, 0] == 2.0


def test_drop_policy_removes_rows_and_renormalizes_weights() -> None:
    source = pd.DataFrame(
        {"Ni": [1.0, np.nan, 3.0], "Cr": [2.0, 4.0, 6.0], "mass": [1.0, 8.0, 3.0]},
        index=["keep-1", "drop", "keep-2"],
    )
    target = pd.DataFrame({"Ni": [5.0], "Cr": [8.0], "mass": [2.0]}, index=["target"])
    prepared = prepare_inputs(
        source,
        target,
        feature_cols=["Ni", "Cr"],
        source_weights="mass",
        target_weights="mass",
        config=PreprocessConfig(scaler="none", missing="drop"),
    )
    assert prepared.source_index.tolist() == ["keep-1", "keep-2"]
    np.testing.assert_allclose(prepared.source_weights, [0.25, 0.75])


@pytest.mark.parametrize("mode", ["robust", "minmax"])
def test_builtin_scalers_fit_on_the_joint_distribution(mode: str) -> None:
    source = pd.DataFrame({"x": [0.0, 2.0]})
    target = pd.DataFrame({"x": [4.0, 6.0]})
    prepared = prepare_inputs(
        source, target, feature_cols=["x"], config=PreprocessConfig(scaler=mode)
    )
    assert prepared.source.shape == (2, 1)
    assert np.isfinite(np.vstack([prepared.source, prepared.target])).all()


def test_custom_scaler_is_cloned_and_fitted_jointly() -> None:
    scaler = StandardScaler(with_std=False)
    source = pd.DataFrame({"x": [0.0, 2.0]})
    target = pd.DataFrame({"x": [4.0, 6.0]})
    prepared = prepare_inputs(
        source,
        target,
        feature_cols=["x"],
        config=PreprocessConfig(scaler="custom", custom_scaler=scaler),
    )
    np.testing.assert_allclose(np.vstack([prepared.source, prepared.target]).mean(), 0.0)
    assert not hasattr(scaler, "mean_")


def test_median_imputation_keeps_a_feature_that_is_missing_everywhere() -> None:
    source = pd.DataFrame({"x": [np.nan, np.nan]})
    target = pd.DataFrame({"x": [np.nan]})
    with pytest.warns(UserWarning, match="constant features"):
        prepared = prepare_inputs(
            source,
            target,
            feature_cols=["x"],
            config=PreprocessConfig(scaler="none", missing="median"),
        )
    assert prepared.source.shape == (2, 1)
    assert prepared.target.shape == (1, 1)
    assert np.isfinite(prepared.source).all()
