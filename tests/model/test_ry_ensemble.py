import numpy as np
import pandas as pd
import pytest

from model import RyWeightedEnsembleRegressor, fit_model, load_model


def test_ry_ensemble_calibrates_quantitatively_and_roundtrips(tmp_path):
    x = pd.DataFrame(
        {
            "feature_a": np.linspace(-3.0, 3.0, 30),
            "feature_b": np.sin(np.linspace(-3.0, 3.0, 30)),
        }
    )
    y = 1.5 * x["feature_a"].to_numpy() ** 2 + 0.5 * x["feature_b"].to_numpy()
    ids = [f"sample-{index}" for index in range(len(x))]
    specification = {
        "name": "ry_weighted_ensemble",
        "parameters": {
            "members": [
                {"name": "rf", "parameters": {"n_estimators": 5}},
                {"name": "ridge", "parameters": {}},
                {"name": "extra_trees", "parameters": {"n_estimators": 6}},
            ],
            "validation_fraction": 0.2,
            "train_fractions": [0.7, 1.0],
            "ood_tail_fractions": [0.2, 0.5, 1.0],
            "repeats": 2,
        },
    }
    model = fit_model(specification, x, y, sample_ids=ids, seed=19)
    assert isinstance(model, RyWeightedEnsembleRegressor)
    prediction = model.predict_distribution(x)
    assert np.isfinite(prediction.require_std()).all()
    assert (prediction.require_std() > 0).any()
    assert np.isfinite(prediction.mean).all()
    assert len(model.calibration_rows) == 2 * 2 * (1 + 2 * 3) * 6 * 3
    assert len(model.environment_rows) == 2 * 2 * (1 + 2 * 3) * 3
    assert all(row["environment_id"] for row in model.calibration_rows)
    np.testing.assert_allclose(model.last_batch_weights.sum(axis=0), np.ones(len(x)))
    assert (model.last_batch_weights >= 0).all()
    assert model.last_estimated_ry > 0
    joint_weights = model.last_batch_weights.copy()

    profile = model.ry_error_profile()
    assert set(profile["member_name"]) == {"rf", "ridge", "extra_trees"}
    assert (profile["ry_exponent"] >= 0).all()
    bin_summary = model.ry_bin_summary()
    assert not bin_summary.empty
    assert {"predicted_nrmse", "ensemble_weight"} <= set(bin_summary.columns)

    ry_weights = model.weights_for_ry(np.asarray([1.0, 4.0, 8.0]), mode="ry_only")
    assert ry_weights.shape == (3, 3)
    np.testing.assert_allclose(ry_weights.sum(axis=0), np.ones(3))
    np.testing.assert_allclose(model.predict(x.iloc[[0]]), model.predict_distribution(x.iloc[[0]]).mean)

    equal_prediction = model.predict_weighted(x, mode="equal")
    expected_equal = model.predict_member_distributions(x)[0].mean(axis=0)
    np.testing.assert_allclose(equal_prediction.mean, expected_equal)

    path = tmp_path / "ry_ensemble.joblib"
    model.save(path)
    restored = load_model(path)
    np.testing.assert_allclose(prediction.mean, restored.predict(x))
    np.testing.assert_allclose(prediction.std, restored.predict_distribution(x).std)
    restored.predict_weighted(x, mode="ry_only")
    np.testing.assert_allclose(joint_weights, restored.last_batch_weights)


def test_ry_ensemble_shifts_weight_from_rf_to_ridge_on_linear_ood_extrapolation():
    rng = np.random.default_rng(7)
    x_train = pd.DataFrame({"signal": np.linspace(0.0, 10.0, 60)})
    y_train = 2.0 * x_train["signal"].to_numpy() + rng.normal(0.0, 0.25, size=60)
    ids = [f"obs-{i}" for i in range(len(x_train))]
    specification = {
        "name": "ry_weighted_ensemble",
        "parameters": {
            "members": [
                {"name": "rf", "parameters": {"n_estimators": 20}},
                {"name": "ridge", "parameters": {"alpha": 0.1}},
            ],
            "validation_fraction": 0.2,
            "train_fractions": [1.0],
            "ood_tail_fractions": [0.2, 0.4, 0.6, 0.8, 1.0],
            "repeats": 2,
        },
    }
    model = fit_model(specification, x_train, y_train, sample_ids=ids, seed=11)
    assert isinstance(model, RyWeightedEnsembleRegressor)
    profile = model.ry_error_profile().set_index("member_name")
    assert profile.loc["rf", "ry_exponent"] > profile.loc["ridge", "ry_exponent"]

    x_id = pd.DataFrame({"signal": np.linspace(1.0, 9.0, 16)})
    model.predict_weighted(x_id, mode="ry_only")
    ry_id = model.last_estimated_ry
    w_id = model.last_batch_weights[:, 0].copy()

    x_ood = pd.DataFrame({"signal": np.linspace(13.0, 20.0, 16)})
    model.predict_weighted(x_ood, mode="ry_only")
    ry_ood = model.last_estimated_ry
    w_ood = model.last_batch_weights[:, 0].copy()

    assert ry_ood > ry_id
    assert w_ood[1] > w_id[1]
    assert w_ood[1] > w_ood[0]


def test_quantile_gradient_partition_mode_creates_random_plus_ten_slices_without_full_model():
    x_train = pd.DataFrame({"signal": np.linspace(0.0, 10.0, 100)})
    y_train = 1.5 * x_train["signal"].to_numpy() ** 2 + 2.0
    ids = [f"alloy-{i}" for i in range(len(x_train))]
    specification = {
        "name": "ry_weighted_ensemble",
        "parameters": {
            "members": [{"name": "ridge", "parameters": {"alpha": 1.0}}],
            "partition_mode": "quantile_gradient",
            "subset_fraction": 0.10,
            "include_random_partition": True,
            "validation_fraction": 0.2,
            "train_fractions": [1.0],
            "ood_tail_fractions": [0.2, 0.5, 1.0],
            "repeats": 1,
        },
    }
    model = fit_model(specification, x_train, y_train, sample_ids=ids, seed=13)
    assert isinstance(model, RyWeightedEnsembleRegressor)
    partition_names = [spec["partition_name"] for spec in model.expert_specs]
    assert partition_names[0] == "random"
    assert partition_names[1] == "quantile_01_low"
    assert partition_names[-1] == "quantile_10_high"
    assert "full" not in partition_names
    assert len(model.members) == 11

    profile = model.ry_error_profile()
    assert len(profile) == 11
    pred = model.predict_weighted(x_train.iloc[80:], mode="ry_only")
    assert np.isfinite(pred.mean).all()
    np.testing.assert_allclose(model.last_batch_weights.sum(axis=0), np.ones(20))


def test_quantile_gradient_partition_fraction_controls_slice_count():
    model = RyWeightedEnsembleRegressor(
        "ry_weighted_ensemble",
        {
            "members": [{"name": "rf", "parameters": {"n_estimators": 3}}],
            "partition_mode": "quantile_gradient",
            "subset_fraction": 0.20,
            "include_random_partition": True,
        },
        seed=5,
    )
    assert [spec["partition_name"] for spec in model.expert_specs] == [
        "random",
        "quantile_01_low",
        "quantile_02",
        "quantile_03",
        "quantile_04",
        "quantile_05_high",
    ]


def test_confidence_replicates_parameter_is_rejected():
    with pytest.raises(ValueError, match="confidence_replicates has been removed"):
        RyWeightedEnsembleRegressor(
            "ry_weighted_ensemble",
            {"members": [{"name": "rf", "parameters": {}}], "confidence_replicates": 2},
            seed=3,
        )


def test_power_law_curve_increases_monotonically_with_ry():
    model = RyWeightedEnsembleRegressor(
        "ry_weighted_ensemble",
        {"members": [{"name": "ridge", "parameters": {}}]},
        seed=5,
    )
    model.target_scale = 2.0
    model.calibration_rows = [
        {"member_id": "member_0", "environment_id": f"e_{i}",
         "split_family": "random" if ry <= 1 else "ood",
         "Ry": ry, "squared_error": (2.0 * ry) ** 2, "absolute_error": 2.0 * ry}
        for i, ry in enumerate((0.8, 1.0, 2.0, 4.0, 8.0))
    ]
    model._fit_ry_error_models()
    nrmse = model.predict_member_nrmse(np.asarray([1.0, 2.0, 4.0, 8.0]))[0]
    assert np.all(np.diff(nrmse) > 0)
    np.testing.assert_allclose(nrmse, [1.0, 2.0, 4.0, 8.0], rtol=1e-5)


def test_isotonic_signed_bias_correction_reduces_two_sided_ood_shrinkage_and_roundtrips(tmp_path):
    rng = np.random.default_rng(23)
    x_vals = np.linspace(-2.5, 2.5, 50)
    x_train = pd.DataFrame({"signal": x_vals})
    y_train = 4.0 * x_vals + rng.normal(0.0, 0.1, size=len(x_vals))
    ids = [f"tr-{i}" for i in range(len(x_train))]
    base_params = {
        "members": [
            {"name": "rf", "parameters": {"n_estimators": 20, "min_samples_leaf": 2}},
            {"name": "extra_trees", "parameters": {"n_estimators": 20, "min_samples_leaf": 2}},
        ],
        "validation_fraction": 0.2,
        "train_fractions": [1.0],
        "ood_tail_fractions": [0.2, 0.5, 1.0],
        "repeats": 2,
    }
    raw_model = fit_model(
        {"name": "ry_weighted_ensemble", "parameters": {**base_params, "bias_correction": "none"}},
        x_train,
        y_train,
        sample_ids=ids,
        seed=29,
    )
    corr_model = fit_model(
        {
            "name": "ry_weighted_ensemble",
            "parameters": {**base_params, "bias_correction": "isotonic_signed"},
        },
        x_train,
        y_train,
        sample_ids=ids,
        seed=29,
    )
    assert isinstance(corr_model, RyWeightedEnsembleRegressor)
    assert corr_model.training_metadata["calibration"]["schema_version"] == 6
    assert "ensemble" in corr_model.bias_calibrators

    x_low = pd.DataFrame({"signal": np.linspace(-3.5, -2.7, 8)})
    y_low = 4.0 * x_low["signal"].to_numpy()
    raw_low = raw_model.predict(x_low)
    corr_low = corr_model.predict(x_low)
    assert (corr_model.last_bias_correction < 0).all()
    assert np.mean(np.abs(y_low - corr_low)) < np.mean(np.abs(y_low - raw_low))

    x_high = pd.DataFrame({"signal": np.linspace(2.7, 3.5, 8)})
    y_high = 4.0 * x_high["signal"].to_numpy()
    raw_high = raw_model.predict(x_high)
    corr_high = corr_model.predict(x_high)
    assert (corr_model.last_bias_correction > 0).all()
    assert np.mean(np.abs(y_high - corr_high)) < np.mean(np.abs(y_high - raw_high))

    path = tmp_path / "corrected_ry_ensemble.joblib"
    corr_model.save(path)
    restored = load_model(path)
    np.testing.assert_allclose(corr_high, restored.predict(x_high))
    np.testing.assert_allclose(corr_model.last_bias_correction, restored.last_bias_correction)


def test_isotonic_directional_with_uncertainty_calibration_keeps_equal_mode_uncorrected():
    rng = np.random.default_rng(31)
    x_train = pd.DataFrame({"signal": np.linspace(0.0, 5.0, 40)})
    y_train = 2.0 * x_train["signal"].to_numpy() + rng.normal(0.0, 0.2, size=40)
    ids = [f"s-{i}" for i in range(len(x_train))]
    model = fit_model(
        {
            "name": "ry_weighted_ensemble",
            "parameters": {
                "members": [
                    {"name": "rf", "parameters": {"n_estimators": 10}},
                    {"name": "ridge", "parameters": {"alpha": 1.0}},
                ],
                "validation_fraction": 0.2,
                "train_fractions": [1.0],
                "ood_tail_fractions": [0.2, 0.5, 1.0],
                "repeats": 2,
                "bias_correction": "isotonic_directional",
                "calibrate_uncertainty": True,
                "bias_fit_fraction": 0.5,
                "lambda_grid": [0.0, 0.5, 1.0],
            },
        },
        x_train,
        y_train,
        sample_ids=ids,
        seed=17,
    )
    assert isinstance(model, RyWeightedEnsembleRegressor)
    x_test = pd.DataFrame({"signal": np.linspace(5.2, 6.5, 10)})
    pred = model.predict_weighted(x_test, mode="ry_only")
    assert pred.uncertainty_kind == "set_ry_calibrated_asymmetric_scale"
    assert (model.last_bias_correction >= 0).all()
    assert np.all(pred.require_std() > 0)
    cal_meta = model.training_metadata["calibration"]["bias_calibration"]["ensemble"]
    assert {"bias_knots", "lambda_y", "q_lo", "q_hi"} <= set(cal_meta)

    eq_pred = model.predict_weighted(x_test, mode="equal")
    expected_eq = model.predict_member_distributions(x_test)[0].mean(axis=0)
    np.testing.assert_allclose(eq_pred.mean, expected_eq)
    np.testing.assert_allclose(model.last_bias_correction, np.zeros(len(x_test)))


def test_member_bias_scope_calibrates_each_member_independently():
    x_train = pd.DataFrame({"signal": np.linspace(-2.0, 2.0, 30)})
    y_train = 3.0 * x_train["signal"].to_numpy()
    ids = [f"m-{i}" for i in range(len(x_train))]
    model = fit_model(
        {
            "name": "ry_weighted_ensemble",
            "parameters": {
                "members": [
                    {"name": "rf", "parameters": {"n_estimators": 8}},
                    {"name": "extra_trees", "parameters": {"n_estimators": 8}},
                ],
                "validation_fraction": 0.2,
                "train_fractions": [1.0],
                "ood_tail_fractions": [0.2, 0.6, 1.0],
                "repeats": 1,
                "bias_correction": "isotonic_signed",
                "bias_scope": "member",
            },
        },
        x_train,
        y_train,
        sample_ids=ids,
        seed=5,
    )
    assert isinstance(model, RyWeightedEnsembleRegressor)
    assert set(model.bias_calibrators) == {"member_0", "member_1"}
    pred = model.predict_distribution(pd.DataFrame({"signal": np.linspace(2.2, 3.0, 6)}))
    assert np.isfinite(pred.mean).all()
    assert (model.last_bias_correction > 0).all()


def test_bias_correction_parameter_validation():
    base_members = [{"name": "rf", "parameters": {}}]
    with pytest.raises(ValueError, match="bias_correction must be one of"):
        RyWeightedEnsembleRegressor(
            "ry_weighted_ensemble",
            {"members": base_members, "bias_correction": "invalid"},
            seed=1,
        )
    with pytest.raises(ValueError, match="bias_scope must be one of"):
        RyWeightedEnsembleRegressor(
            "ry_weighted_ensemble",
            {"members": base_members, "bias_scope": "invalid"},
            seed=1,
        )
    with pytest.raises(ValueError, match="bias_fit_fraction must be below one"):
        RyWeightedEnsembleRegressor(
            "ry_weighted_ensemble",
            {
                "members": base_members,
                "bias_correction": "isotonic_signed",
                "calibrate_uncertainty": True,
                "bias_fit_fraction": 1.0,
            },
            seed=1,
        )
