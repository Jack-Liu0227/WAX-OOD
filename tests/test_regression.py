from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from regression import (
    RelationSpec,
    bootstrap_relation,
    cluster_bootstrap,
    decompose_variance,
    design,
    fit,
    fit_relation,
    predict_partial_response,
    residualize,
    shapley,
    standardize,
)


def _synthetic_fermentation_frame(seed: int = 19) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    sites = ["north", "south"]
    reactors = ["r1", "r2", "r3"]
    for site_idx, site in enumerate(sites):
        for batch_idx in range(6):
            batch_id = f"{site}_b{batch_idx}"
            flow = rng.uniform(0.5, 4.0)
            temp_delta = rng.uniform(-2.0, 2.0)
            catalyst_a = rng.normal()
            catalyst_b = 0.6 * catalyst_a + rng.normal(scale=0.4)
            for reac_idx, reactor in enumerate(reactors):
                noise = rng.normal(scale=0.15)
                yield_loss = (
                    2.5
                    + 1.2 * site_idx
                    - 0.7 * reac_idx
                    + 0.9 * flow
                    - 1.4 * temp_delta
                    + 0.35 * flow * temp_delta
                    + 0.8 * catalyst_a
                    - 0.5 * catalyst_b
                    + noise
                )
                rows.append(
                    {
                        "site_id": site,
                        "reactor_id": reactor,
                        "batch_id": batch_id,
                        "flow_rate": flow,
                        "temp_delta": temp_delta,
                        "catalyst_a": catalyst_a,
                        "catalyst_b": catalyst_b,
                        "sample_weight": rng.uniform(0.5, 2.5),
                        "yield_loss": yield_loss,
                    }
                )
    return pd.DataFrame(rows)


def test_fit_and_shapley_are_dataset_agnostic() -> None:
    frame = pd.DataFrame(
        {
            "response_signal": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "geometry_code": [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
            "process_rate": [1.0, 1.5, 2.0, 2.5, 3.0, 3.5],
            "environment": ["e0", "e0", "e1", "e1", "e2", "e2"],
        }
    )
    result = fit(frame, "response_signal", ["geometry_code", "process_rate"], {"environment": "env"})
    assert result.rank >= 2
    shares = shapley(
        frame,
        "response_signal",
        {"geometry": ["geometry_code"], "process": ["process_rate"]},
        {"environment": "env"},
    )
    assert np.isclose(sum(shares.values()), 1.0)


@pytest.mark.parametrize("use_weights", [False, True])
def test_fwl_and_full_ols_match_exactly(use_weights: bool) -> None:
    frame = _synthetic_fermentation_frame(seed=7)
    predictors = ["flow_rate", "temp_delta", "catalyst_a", "catalyst_b"]
    effects = {"site_id": "site", "reactor_id": "reactor"}
    weights = "sample_weight" if use_weights else None

    fwl_fit = fit_relation(frame, "yield_loss", predictors, effects, weights=weights, use_fwl=True)
    full_fit = fit_relation(frame, "yield_loss", predictors, effects, weights=weights, use_fwl=False)

    assert fwl_fit.used_fwl is True
    assert full_fit.used_fwl is False
    assert fwl_fit.df_residual == full_fit.df_residual
    assert fwl_fit.rank == full_fit.rank
    assert fwl_fit.baseline_rank == full_fit.baseline_rank
    np.testing.assert_allclose(fwl_fit.coefficients, full_fit.coefficients, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(
        fwl_fit.effect_coefficients, full_fit.effect_coefficients, atol=1e-10, rtol=1e-10
    )
    np.testing.assert_allclose(fwl_fit.residuals, full_fit.residuals, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(fwl_fit.fitted, full_fit.fitted, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(fwl_fit.standard_errors, full_fit.standard_errors, atol=1e-10)
    np.testing.assert_allclose(fwl_fit.t_values, full_fit.t_values, atol=1e-10)
    np.testing.assert_allclose(fwl_fit.p_values, full_fit.p_values, atol=1e-10)
    assert fwl_fit.r2 == pytest.approx(full_fit.r2, abs=1e-12)
    assert fwl_fit.adj_r2 == pytest.approx(full_fit.adj_r2, abs=1e-12)
    assert fwl_fit.rmse == pytest.approx(full_fit.rmse, abs=1e-12)


def test_relation_spec_standardize_interactions_and_nested_shapley() -> None:
    frame = _synthetic_fermentation_frame(seed=11)
    spec = RelationSpec(
        target="yield_loss",
        predictors=("z_flow_rate", "z_temp_delta", "z_catalyst_a", "z_catalyst_b"),
        effects={"site_id": "site", "reactor_id": "reactor"},
        interactions={"flow_x_temp": ("z_flow_rate", "z_temp_delta")},
        standardize_fields=("flow_rate", "temp_delta", "catalyst_a", "catalyst_b"),
        environment_col="batch_id",
        blocks={
            "Flow": ("z_flow_rate",),
            "Temperature": ("z_temp_delta",),
            "Catalyst": ("z_catalyst_a", "z_catalyst_b"),
            "Interaction": ("flow_x_temp",),
        },
        nested_blocks={
            "Catalyst": {
                "cat_a": ("z_catalyst_a",),
                "cat_b": ("z_catalyst_b",),
            }
        },
    )
    rel_fit = fit_relation(frame, spec)
    assert "flow_x_temp" in rel_fit.coefficients.index
    assert rel_fit.r2 > 0.9

    decomp = decompose_variance(frame, spec)
    total = decomp.baseline_r2 + sum(decomp.shares.values()) + decomp.residual_r2
    assert total == pytest.approx(1.0, abs=1e-12)
    assert sum(decomp.nested_shares["Catalyst"].values()) == pytest.approx(
        decomp.shares["Catalyst"], abs=1e-12
    )

    legacy_prepared, _ = standardize(
        frame, ["flow_rate", "temp_delta", "catalyst_a", "catalyst_b"], environment="batch_id"
    )
    legacy_prepared["flow_x_temp"] = legacy_prepared["z_flow_rate"] * legacy_prepared["z_temp_delta"]
    legacy_shares = shapley(
        legacy_prepared,
        "yield_loss",
        spec.blocks,
        spec.effects,
    )
    for key, value in decomp.shares.items():
        assert value == pytest.approx(legacy_shares[key], abs=1e-12)


def test_bootstrap_relation_and_partial_response() -> None:
    frame = _synthetic_fermentation_frame(seed=23)
    predictors = ("flow_rate", "temp_delta")
    effects = {"reactor_id": "reactor"}

    boot_fwl = bootstrap_relation(
        frame,
        "yield_loss",
        predictors,
        effects,
        cluster="batch_id",
        strata="site_id",
        replicates=30,
        seed=5,
        use_fwl=True,
    )
    boot_full = bootstrap_relation(
        frame,
        "yield_loss",
        predictors,
        effects,
        cluster="batch_id",
        strata="site_id",
        replicates=30,
        seed=5,
        use_fwl=False,
    )
    np.testing.assert_allclose(boot_fwl.draws.to_numpy(), boot_full.draws.to_numpy(), atol=1e-10)
    assert set(boot_fwl.summary.columns) == {
        "predictor",
        "estimate",
        "std_error",
        "ci_low",
        "ci_high",
        "bootstrap_p",
    }

    legacy_draws = cluster_bootstrap(
        frame,
        "yield_loss",
        predictors,
        effects,
        cluster="batch_id",
        strata="site_id",
        replicates=30,
        seed=5,
    )
    full_fit = fit(frame, "yield_loss", predictors, effects)
    mat = design(frame, predictors, effects)
    curve = predict_partial_response(
        full_fit,
        mat,
        vary_predictor="flow_rate",
        grid=[1.0, 2.0, 3.0],
        zero_predictors=("temp_delta",),
        draws=legacy_draws,
    )
    assert list(curve.columns) == ["flow_rate", "estimate", "ci_low", "ci_high"]
    assert (curve["ci_low"] <= curve["estimate"]).all()
    assert (curve["estimate"] <= curve["ci_high"]).all()


def test_validation_errors_are_explicit() -> None:
    frame = _synthetic_fermentation_frame(seed=3)
    with pytest.raises(ValueError, match="nonconstant"):
        constant = frame.copy()
        constant["yield_loss"] = 1.0
        residualize(constant, "yield_loss", ["flow_rate"])

    with pytest.raises(ValueError, match="strictly positive"):
        bad_w = frame.copy()
        bad_w.loc[0, "sample_weight"] = 0.0
        fit_relation(bad_w, "yield_loss", ["flow_rate"], weights="sample_weight")

    with pytest.raises(ValueError, match="rank-deficient"):
        collinear = frame.copy()
        collinear["dup_site"] = collinear["site_id"]
        residualize(
            collinear,
            "yield_loss",
            ["flow_rate"],
            effects={"site_id": "s1", "dup_site": "s2"},
        )
