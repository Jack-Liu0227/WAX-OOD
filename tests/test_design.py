"""Synthetic end-to-end tests for the reverse design module."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from design import (
    DesignBatch,
    DesignConstraints,
    MonotonicityDirection,
    SlotType,
    audit_experimental_results,
    compute_top_subset_attribution,
    evaluate_feature_behavior,
    ingest_experimental_feedback,
    propose_design_batch,
)


@pytest.fixture
def synthetic_material_dataset() -> pd.DataFrame:
    """Create synthetic dataset with completely unrelated names as required by AGENTS.md."""
    np.random.seed(42)
    n_samples = 40

    # Ingredients (composition) summing to 100
    comp_a = np.random.uniform(5.0, 25.0, n_samples)
    comp_b = np.random.uniform(10.0, 30.0, n_samples)
    comp_matrix = 100.0 - comp_a - comp_b  # Balance

    # Processing features
    thermal_duration = np.random.uniform(1.0, 24.0, n_samples)
    thermal_intensity = np.random.uniform(300.0, 900.0, n_samples)

    # Target property: strongly positively driven by comp_a and thermal_duration, negatively by comp_b
    target_metric = (
        2.5 * comp_a
        - 1.8 * comp_b
        + 0.8 * thermal_duration
        + 0.05 * thermal_intensity
        + np.random.normal(0, 2.0, n_samples)
    )

    df = pd.DataFrame({
        "SAMPLE_CODE": [f"SYNTH_{i:03d}" for i in range(n_samples)],
        "elem_alpha": comp_a,
        "elem_beta": comp_b,
        "matrix_base": comp_matrix,
        "proc_time_hr": thermal_duration,
        "proc_temp_c": thermal_intensity,
        "yield_performance": target_metric,
    })
    return df


def test_attribution_and_behavior(synthetic_material_dataset: pd.DataFrame) -> None:
    """Test that WaX attribution correctly identifies dominant contributors and behaviors."""
    df = synthetic_material_dataset
    feature_cols = ["elem_alpha", "elem_beta", "matrix_base", "proc_time_hr", "proc_temp_c"]
    target_col = "yield_performance"

    profile = compute_top_subset_attribution(
        df,
        target_col=target_col,
        feature_cols=feature_cols,
        top_fraction=0.15,
        maximize=True,
    )

    assert profile.wasserstein_distance > 0.0
    assert len(profile.ranked_features) == len(feature_cols)
    assert set(profile.feature_shares.keys()) == set(feature_cols)
    assert sum(profile.feature_shares.values()) == pytest.approx(1.0, rel=1e-3)

    behaviors = evaluate_feature_behavior(
        df,
        target_col=target_col,
        profile=profile,
        feature_cols=feature_cols,
    )

    assert "elem_alpha" in behaviors
    assert "elem_beta" in behaviors
    # elem_alpha should be classified as POSITIVE monotonicity under 80% credible band
    assert behaviors["elem_alpha"].direction == MonotonicityDirection.POSITIVE
    # elem_beta should be classified as NEGATIVE monotonicity
    assert behaviors["elem_beta"].direction == MonotonicityDirection.NEGATIVE


def test_propose_design_batch_and_constraints(synthetic_material_dataset: pd.DataFrame) -> None:
    """Test end-to-end generation and constraint enforcement."""
    df = synthetic_material_dataset
    feature_cols = ["elem_alpha", "elem_beta", "matrix_base", "proc_time_hr", "proc_temp_c"]
    target_col = "yield_performance"

    constraints = DesignConstraints(
        composition_elements=["elem_alpha", "elem_beta", "matrix_base"],
        balance_element="matrix_base",
        simplex_sum=100.0,
        bounds={
            "elem_alpha": (0.0, 40.0),
            "elem_beta": (0.0, 40.0),
            "matrix_base": (40.0, 95.0),
            "proc_time_hr": (0.5, 48.0),
            "proc_temp_c": (200.0, 1000.0),
        },
        max_relative_step=0.25,
    )

    batch = propose_design_batch(
        df,
        target_col=target_col,
        feature_cols=feature_cols,
        constraints=constraints,
        top_fraction=0.15,
        maximize=True,
        n_exploitation=2,
        n_probing=1,
        id_column="SAMPLE_CODE",
    )

    assert isinstance(batch, DesignBatch)
    assert len(batch.candidates) == 3

    # Verify slot types
    exp_cands = [c for c in batch.candidates if c.slot_type == SlotType.EXPLOITATION]
    prb_cands = [c for c in batch.candidates if c.slot_type == SlotType.EXPLORATION]
    assert len(exp_cands) == 2
    assert len(prb_cands) == 1

    # Check simplex conservation for all generated candidates
    for cand in batch.candidates:
        comp_sum = cand.values["elem_alpha"] + cand.values["elem_beta"] + cand.values["matrix_base"]
        assert comp_sum == pytest.approx(100.0, abs=1e-3)
        assert cand.values["matrix_base"] >= 40.0

    # Test export to dataframe
    manifest_df = batch.to_dataframe()
    assert len(manifest_df) == 3
    assert "slot_type" in manifest_df.columns
    assert "elem_alpha" in manifest_df.columns


def test_feedback_loop_and_audit(synthetic_material_dataset: pd.DataFrame) -> None:
    """Test wet-lab feedback ingestion and hypothesis auditing."""
    df = synthetic_material_dataset
    feature_cols = ["elem_alpha", "elem_beta", "matrix_base", "proc_time_hr", "proc_temp_c"]
    target_col = "yield_performance"

    constraints = DesignConstraints(
        composition_elements=["elem_alpha", "elem_beta", "matrix_base"],
        balance_element="matrix_base",
        simplex_sum=100.0,
    )

    batch = propose_design_batch(
        df,
        target_col=target_col,
        feature_cols=feature_cols,
        constraints=constraints,
        top_fraction=0.15,
        maximize=True,
        n_exploitation=1,
        n_probing=1,
        id_column="SAMPLE_CODE",
    )

    c_exp = next(c for c in batch.candidates if c.slot_type == SlotType.EXPLOITATION)
    c_prb = next(c for c in batch.candidates if c.slot_type == SlotType.EXPLORATION)

    # Simulate wet-lab measurement feedback
    measured_feedback = {
        c_exp.candidate_id: 120.0,
        c_prb.candidate_id: 115.0,
    }
    parent_lookup = {
        c_exp.parent_id: 100.0,
        c_prb.parent_id: 100.0,
    }

    audits = audit_experimental_results(
        batch,
        measured_results=measured_feedback,
        parent_lookup=parent_lookup,
        maximize=True,
    )
    assert len(audits) == 2
    assert audits[0].hypothesis_confirmed is True

    # Ingest feedback into dataset
    updated_df = ingest_experimental_feedback(
        df,
        batch,
        measured_feedback,
        target_col=target_col,
        id_column="SAMPLE_CODE",
    )
    assert len(updated_df) == len(df) + 2
    assert c_exp.candidate_id in updated_df["SAMPLE_CODE"].values
