from __future__ import annotations

import numpy as np
import pandas as pd

from wax_causal_discovery.candidate_design import (
    CandidateDesignConfig,
    FeatureSpec,
    ObjectiveSpec,
    _pareto_mask,
    design_novel_candidates,
)


def _formulation_specs() -> tuple[FeatureSpec, ...]:
    return (
        FeatureSpec(
            name="pigment_pct",
            role="composition",
            unit="pct",
            lower=0.0,
            upper=60.0,
            reference_component="carrier_pct",
            replacement_strategy="reference_component",
        ),
        FeatureSpec(
            name="binder_pct",
            role="composition",
            unit="pct",
            lower=0.0,
            upper=60.0,
            reference_component="carrier_pct",
            replacement_strategy="reference_component",
        ),
        FeatureSpec(
            name="carrier_pct",
            role="composition",
            unit="pct",
            lower=0.0,
            upper=100.0,
        ),
        FeatureSpec(
            name="cure_temp_k",
            role="process",
            unit="K",
            lower=300.0,
            upper=500.0,
        ),
    )


def test_single_property_design_composes_closed_full_vectors_and_three_strata() -> None:
    feature_order = ("pigment_pct", "binder_pct", "carrier_pct", "cure_temp_k")
    observed = pd.DataFrame(
        {
            "pigment_pct": [5.0, 10.0, 15.0, 20.0],
            "binder_pct": [25.0, 25.0, 30.0, 30.0],
            "carrier_pct": [70.0, 65.0, 55.0, 50.0],
            "cure_temp_k": [330.0, 350.0, 370.0, 390.0],
        }
    )
    proposals = pd.DataFrame(
        {
            "candidate_id": ["ink_a", "ink_b", "ink_c", "ink_d", "invalid_negative"],
            "pigment_pct": [27.0, 32.0, 38.0, 44.0, 80.0],
            "binder_pct": [28.0, 30.0, 26.0, 24.0, 30.0],
            # Deliberately wrong: the module must compose the reference component.
            "carrier_pct": [999.0, 999.0, 999.0, 999.0, 999.0],
            "cure_temp_k": [410.0, 420.0, 430.0, 440.0, 450.0],
            "predicted_adhesion": [8.2, 9.5, 9.0, 8.8, 12.0],
            "uncertainty_adhesion": [0.2, 0.6, 0.3, 0.4, 0.1],
            "mechanism_score": [0.4, 0.2, 0.95, 0.5, 1.0],
            "literature_mentions": [2, 1000, 0, 1, 9999],
        }
    )

    result = design_novel_candidates(
        observed,
        proposals,
        feature_order=feature_order,
        feature_specs=_formulation_specs(),
        objective_specs=(
            ObjectiveSpec(
                task_id="adhesion",
                direction="maximize",
                prediction_column="predicted_adhesion",
                uncertainty_column="uncertainty_adhesion",
            ),
        ),
        config=CandidateDesignConfig(near_duplicate_distance=1e-6),
    )

    assert result.status == "ok"
    assert result.selected["selection_role"].tolist() == [
        "robust",
        "mechanism",
        "frontier",
    ]
    assert result.selected["candidate_id"].is_unique
    assert result.selected["near_duplicate_threshold"].eq(1e-6).all()
    assert result.selected["novelty_distance"].gt(
        result.selected["near_duplicate_threshold"]
    ).all()
    assert result.selected.loc[:, list(feature_order)].notna().all().all()
    composition_sum = result.ranking[["pigment_pct", "binder_pct", "carrier_pct"]].sum(axis=1)
    assert composition_sum.round(10).eq(100.0).all()
    assert result.ranking["carrier_pct"].ge(0.0).all()
    assert result.ranking.iloc[0]["candidate_id"] == "ink_b"
    assert (
        result.rejections.set_index("candidate_id").loc["invalid_negative", "reason"]
        == "negative_reference_component"
    )


def test_two_property_design_selects_three_distinct_robust_pareto_anchors() -> None:
    feature_order = ("pulse_width_ms", "cure_temp_k")
    observed = pd.DataFrame(
        {
            "pulse_width_ms": [1.0, 2.0, 3.0, 4.0],
            "cure_temp_k": [310.0, 330.0, 350.0, 370.0],
        }
    )
    proposals = pd.DataFrame(
        {
            "candidate_id": ["end_a", "balance_b", "knee_c", "end_d", "dominated_e"],
            "pulse_width_ms": [5.0, 6.0, 7.0, 8.0, 9.0],
            "cure_temp_k": [390.0, 400.0, 410.0, 420.0, 430.0],
            "predicted_load_capacity": [10.0, 8.0, 6.0, 3.0, 5.0],
            "uncertainty_load_capacity": [0.5, 0.5, 0.5, 0.5, 0.5],
            "predicted_bend_life": [2.0, 5.0, 7.0, 10.0, 3.0],
            "uncertainty_bend_life": [0.5, 0.5, 0.5, 0.5, 0.5],
            "mechanism_score": [0.2, 0.4, 0.8, 0.3, 0.1],
            # A dominated literature favourite must remain dominated.
            "literature_citations": [0, 0, 0, 0, 1_000_000],
        }
    )
    specs = (
        FeatureSpec("pulse_width_ms", "process", "ms", 0.0, 10.0),
        FeatureSpec("cure_temp_k", "process", "K", 300.0, 500.0),
    )

    result = design_novel_candidates(
        observed,
        proposals,
        feature_order=feature_order,
        feature_specs=specs,
        objective_specs=(
            ObjectiveSpec(
                "load_capacity",
                "maximize",
                "predicted_load_capacity",
                "uncertainty_load_capacity",
            ),
            ObjectiveSpec(
                "bend_life",
                "maximize",
                "predicted_bend_life",
                "uncertainty_bend_life",
            ),
        ),
        config=CandidateDesignConfig(near_duplicate_distance=1e-6),
    )

    assert result.status == "ok"
    assert result.selected["selection_role"].tolist() == [
        "strength-end",
        "knee",
        "ductility-end",
    ]
    assert result.selected["candidate_id"].tolist() == ["end_a", "knee_c", "end_d"]
    assert result.selected["candidate_id"].is_unique
    assert result.selected["pareto"].all()
    assert not bool(result.ranking.set_index("candidate_id").loc["dominated_e", "pareto"])


def test_default_novelty_filter_is_deterministic_and_ignores_literature_fields() -> None:
    feature_order = ("mixing_speed_rpm", "drying_time_min")
    observed = pd.DataFrame(
        {
            "mixing_speed_rpm": [100.0, 200.0, 300.0],
            "drying_time_min": [10.0, 20.0, 30.0],
        }
    )
    proposals = pd.DataFrame(
        {
            "candidate_id": ["exact", "near", "novel_a", "novel_b", "novel_c", "novel_d"],
            "mixing_speed_rpm": [200.0, 201.0, 400.0, 460.0, 520.0, 580.0],
            "drying_time_min": [20.0, 20.1, 40.0, 46.0, 52.0, 58.0],
            "predicted_coating_uniformity": [9.9, 9.8, 8.0, 7.5, 7.0, 6.5],
            "uncertainty_coating_uniformity": [0.1, 0.1, 0.2, 0.2, 0.2, 0.2],
            "mechanism_score": [0.0, 0.0, 0.2, 0.9, 0.4, 0.3],
            "literature_relevance": [9999, 9998, 0, 1, 2, 3],
        }
    )
    specs = (
        FeatureSpec("mixing_speed_rpm", "process", "rpm", 0.0, 1000.0),
        FeatureSpec("drying_time_min", "process", "min", 0.0, 100.0),
    )
    objective = (
        ObjectiveSpec(
            "coating_uniformity",
            "maximize",
            "predicted_coating_uniformity",
            "uncertainty_coating_uniformity",
        ),
    )

    forward = design_novel_candidates(
        observed,
        proposals,
        feature_order=feature_order,
        feature_specs=specs,
        objective_specs=objective,
    )
    changed = proposals.sample(frac=1.0, random_state=73).copy()
    changed["literature_relevance"] = [1_000_000, -4, 7, 12, 3, 88]
    shuffled = design_novel_candidates(
        observed,
        changed,
        feature_order=feature_order,
        feature_specs=specs,
        objective_specs=objective,
    )

    assert forward.status == shuffled.status == "ok"
    assert forward.selected[["candidate_id", "selection_role"]].to_dict("records") == (
        shuffled.selected[["candidate_id", "selection_role"]].to_dict("records")
    )
    reasons = forward.rejections.set_index("candidate_id")["reason"]
    assert reasons["exact"] == "exact_duplicate_observed"
    assert reasons["near"] == "near_duplicate_observed"


def test_all_duplicate_proposals_return_explicit_no_feasible_reason() -> None:
    observed = pd.DataFrame({"flow_rate": [1.0, 2.0, 3.0]})
    proposals = pd.DataFrame(
        {
            "candidate_id": ["same_a", "same_b"],
            "flow_rate": [1.0, 2.01],
            "predicted_porosity": [0.2, 0.1],
            "uncertainty_porosity": [0.01, 0.01],
            "mechanism_score": [0.2, 0.3],
        }
    )

    result = design_novel_candidates(
        observed,
        proposals,
        feature_order=("flow_rate",),
        feature_specs=(FeatureSpec("flow_rate", "process", "mL/min", 0.0, 10.0),),
        objective_specs=(
            ObjectiveSpec(
                "porosity",
                "minimize",
                "predicted_porosity",
                "uncertainty_porosity",
            ),
        ),
    )

    assert result.status == "no_feasible"
    assert result.selected.empty
    assert result.reason == "no_novel_candidates_after_observed_deduplication"


def test_numeric_like_fields_are_normalized_before_deterministic_ranking() -> None:
    observed = pd.DataFrame({"feed_rate": [1.0, 2.0, 3.0]})
    proposals = pd.DataFrame(
        {
            "candidate_id": ["low", "high", "middle", "frontier"],
            "feed_rate": ["5", "7", "9", "11"],
            "predicted_density": ["4", "4", "4", "4"],
            "uncertainty_density": ["0.2", "0.2", "0.2", "0.2"],
            "mechanism_score": ["2", "10", "9", "1"],
        }
    )

    result = design_novel_candidates(
        observed,
        proposals,
        feature_order=("feed_rate",),
        feature_specs=(FeatureSpec("feed_rate", "process", "mm/s", 0.0, 20.0),),
        objective_specs=(
            ObjectiveSpec(
                "density",
                "maximize",
                "predicted_density",
                "uncertainty_density",
            ),
        ),
        config=CandidateDesignConfig(near_duplicate_distance=1e-6),
    )

    assert result.status == "ok"
    assert result.ranking.iloc[0]["candidate_id"] == "high"
    assert result.ranking["mechanism_score"].dtype.kind in "fi"


def test_proportional_remainder_closes_nonnegative_compositions() -> None:
    feature_order = ("solids_fraction", "liquid_fraction", "stirring_hz")
    observed = pd.DataFrame(
        {
            "solids_fraction": [0.2, 0.4, 0.6],
            "liquid_fraction": [0.8, 0.6, 0.4],
            "stirring_hz": [2.0, 4.0, 6.0],
        }
    )
    proposals = pd.DataFrame(
        {
            "candidate_id": ["slurry_a", "slurry_b", "slurry_c", "slurry_d", "invalid"],
            "solids_fraction": [2.0, 3.0, 4.0, 5.0, -0.1],
            "liquid_fraction": [8.0, 7.0, 6.0, 5.0, 1.1],
            "stirring_hz": [8.0, 10.0, 12.0, 14.0, 16.0],
            "predicted_settling_time": [8.0, 7.5, 7.0, 6.5, 10.0],
            "uncertainty_settling_time": [0.2, 0.2, 0.2, 0.2, 0.1],
            "mechanism_score": [0.2, 0.9, 0.4, 0.3, 1.0],
        }
    )
    specs = (
        FeatureSpec(
            "solids_fraction",
            "composition",
            "fraction",
            0.0,
            1.0,
            replacement_strategy="proportional_remainder",
        ),
        FeatureSpec(
            "liquid_fraction",
            "composition",
            "fraction",
            0.0,
            1.0,
            replacement_strategy="proportional_remainder",
        ),
        FeatureSpec("stirring_hz", "process", "Hz", 0.0, 20.0),
    )

    result = design_novel_candidates(
        observed,
        proposals,
        feature_order=feature_order,
        feature_specs=specs,
        objective_specs=(
            ObjectiveSpec(
                "settling_time",
                "minimize",
                "predicted_settling_time",
                "uncertainty_settling_time",
            ),
        ),
        config=CandidateDesignConfig(closure_total=1.0, near_duplicate_distance=1e-6),
    )

    assert result.status == "ok"
    assert result.ranking[["solids_fraction", "liquid_fraction"]].sum(axis=1).eq(1.0).all()
    assert result.ranking[["solids_fraction", "liquid_fraction"]].ge(0.0).all().all()
    assert (
        result.rejections.set_index("candidate_id").loc["invalid", "reason"]
        == "negative_composition_component:solids_fraction"
    )


def test_two_objective_fast_pareto_mask_matches_pairwise_definition() -> None:
    rng = np.random.default_rng(731)
    utilities = np.round(rng.normal(size=(250, 2)), 1)
    expected = np.ones(len(utilities), dtype=bool)
    for index, current in enumerate(utilities):
        dominates = np.all(utilities >= current, axis=1) & np.any(
            utilities > current, axis=1
        )
        dominates[index] = False
        expected[index] = not bool(dominates.any())

    np.testing.assert_array_equal(_pareto_mask(utilities), expected)
