from __future__ import annotations

import numpy as np
import pandas as pd

from severity_map.diversity_reference import (
    database_null_diversity,
    exclusive_composition_contrasts,
    overlap_aware_structural_contrasts,
    overlap_memberships,
    tail_sensitivity_membership,
)


def _memberships() -> tuple[np.ndarray, np.ndarray]:
    left = np.array([True, True, True, True, False, False, False, False, False, False])
    right = np.array([False, False, True, True, True, True, False, False, False, False])
    return left, right


def test_database_relative_metrics_and_overlap_groups() -> None:
    composition = pd.DataFrame(
        {
            "nutrient_alpha": [1, 1, 0, 0, 1, 0, 1, 0, 1, 0],
            "nutrient_beta": [0, 1, 1, 0, 0, 1, 0, 1, 0, 1],
            "nutrient_gamma": [0, 0, 0, 1, 1, 1, 0, 0, 1, 1],
        }
    )
    a, b = _memberships()
    groups = overlap_memberships(a, b)
    assert {name: int(values.sum()) for name, values in groups.items()} == {
        "high_a": 4,
        "high_b": 4,
        "a_only": 2,
        "b_only": 2,
        "both": 2,
        "neither": 4,
    }
    result = database_null_diversity(
        composition,
        groups,
        replicates=20,
        pair_draws=8,
        seed=4,
    )
    required = {
        "observed",
        "full_database",
        "null_mean",
        "null_ci_low",
        "null_ci_high",
        "delta_vs_null",
        "ratio_vs_null",
        "z_score",
        "p_value_two_sided",
        "q_value_two_sided",
    }
    assert required.issubset(result.summary.columns)
    assert {
        "normalized_element_entropy",
        "effective_elements",
        "chemical_system_entropy",
        "bray_curtis_dispersion",
        "jaccard_dispersion",
    }.issubset(set(result.summary["metric"]))
    assert result.null_draws["sample_count"].nunique() == 2
    exclusive = exclusive_composition_contrasts(
        composition,
        a,
        b,
        bootstrap_replicates=20,
        permutation_replicates=40,
        pair_draws=8,
        seed=5,
    )
    assert len(exclusive) == 10
    assert exclusive[["bootstrap_ci_low", "bootstrap_ci_high", "q_value_two_sided"]].notna().all().all()


def test_overlap_structural_inference_and_nested_tails() -> None:
    a, b = _memberships()
    descriptors = pd.DataFrame(
        {"stem_height": np.arange(10.0), "leaf_width": np.arange(10.0) ** 2}
    )
    contrasts = overlap_aware_structural_contrasts(
        descriptors,
        a,
        b,
        bootstrap_replicates=50,
        permutation_replicates=100,
        seed=7,
    )
    counts = (
        contrasts[contrasts["record_type"].eq("group_summary")]
        .groupby("group")["sample_count"]
        .first()
        .to_dict()
    )
    assert counts == {"a_only": 2, "b_only": 2, "both": 2, "neither": 4}
    inferential = contrasts[contrasts["record_type"].eq("exclusive_contrast")]
    columns = ["ci_low", "ci_high", "permutation_p_value_two_sided", "q_value_two_sided"]
    assert inferential[columns].notna().all().all()
    membership = tail_sensitivity_membership(
        {"harvest_mass": np.arange(20.0)}, fractions=(0.1, 0.2, 0.3)
    )
    assert membership.groupby("tail_fraction")["in_high_tail"].sum().to_dict() == {
        0.1: 2,
        0.2: 4,
        0.3: 6,
    }
