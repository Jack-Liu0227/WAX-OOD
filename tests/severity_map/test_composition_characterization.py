from __future__ import annotations

import pandas as pd
import pytest

from severity_map.composition_characterization import (
    assess_directional_concentration,
    characterize_composition_groups,
    element_composition_contrast,
    element_enrichment_vs_complement,
)


def _unrelated_composition() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "quartzium": [0.9, 0.8, 0.7, 0.6, 0.0, 0.0, 0.1, 0.1],
            "amber": [0.1, 0.2, 0.3, 0.4, 0.2, 0.1, 0.1, 0.0],
            "verdant": [0.0, 0.0, 0.0, 0.0, 0.8, 0.9, 0.8, 0.9],
        }
    )


def test_characterization_is_dataset_agnostic_and_frequency_auditable() -> None:
    composition = _unrelated_composition()
    first = [True, True, True, True, False, False, False, False]
    second = [False, False, False, False, True, True, True, True]
    tables = characterize_composition_groups(
        composition,
        {"complete": [True] * len(composition), "phase_morning": first, "phase_evening": second},
        sample_ids=[f"specimen-{index}" for index in range(len(composition))],
    )
    assert set(tables.element_frequency["element"]) == {"quartzium", "amber", "verdant"}
    assert set(tables.group_summary["group"]) == {"complete", "phase_morning", "phase_evening"}
    morning_quartzium = tables.element_frequency[
        tables.element_frequency["group"].eq("phase_morning")
        & tables.element_frequency["element"].eq("quartzium")
    ].iloc[0]
    assert morning_quartzium["occurrence_count"] == 4
    assert morning_quartzium["occurrence_frequency"] == 1.0
    assert tables.chemical_system_frequency.groupby("group")["frequency"].sum().eq(1.0).all()
    assert tables.per_material["sample_id"].is_unique


def test_element_inference_requires_disjoint_groups_and_applies_fdr() -> None:
    composition = _unrelated_composition()
    first = [True, True, True, True, False, False, False, False]
    second = [False, False, False, False, True, True, True, True]
    contrast = element_composition_contrast(
        composition,
        first,
        second,
        label_a="phase_morning",
        label_b="phase_evening",
    )
    assert contrast["groups_disjoint"].all()
    assert contrast[["occurrence_q_value", "atomic_fraction_q_value"]].notna().all().all()
    enrichment = element_enrichment_vs_complement(
        composition,
        {"phase_morning": first, "phase_evening": second},
    )
    assert set(enrichment["contrast"]) == {
        "phase_morning_minus_complement",
        "phase_evening_minus_complement",
    }
    with pytest.raises(ValueError, match="disjoint"):
        element_composition_contrast(composition, first, [True] * len(composition))


def test_directional_concentration_assessment_supports_and_rejects_from_tables() -> None:
    supported = pd.DataFrame(
        {
            "metric": ["chemical_system_entropy", "bray_curtis_dispersion"],
            "difference_a_only_minus_b_only": [-0.3, -0.1],
            "q_value_two_sided": [0.01, 0.02],
        }
    )
    result = assess_directional_concentration(supported)
    assert result["status"] == "supported"
    assert result["supported"] is True

    rejected = supported.copy()
    rejected.loc[1, "difference_a_only_minus_b_only"] = 0.1
    rejected_result = assess_directional_concentration(rejected)
    assert rejected_result["status"] == "not_supported"
    assert rejected_result["supported"] is False
