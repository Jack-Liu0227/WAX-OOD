"""Validated extension points for mechanism data and experimental feedback."""

from __future__ import annotations

import pandas as pd

from .config import DatasetSpec


def extension_status(dataset: DatasetSpec, frame: pd.DataFrame) -> pd.DataFrame:
    mediator_missing = [name for name in dataset.mediator_columns if name not in frame]
    mechanism_available = bool(dataset.mediator_columns) and not mediator_missing
    feedback_available = bool(
        dataset.experimental_feedback_path
        and dataset.experimental_feedback_path.is_file()
    )
    return pd.DataFrame(
        [
            {
                "dataset_id": dataset.dataset_id,
                "stage": "mechanism",
                "status": "available" if mechanism_available else "not_available",
                "details": "" if mechanism_available else f"missing mediators: {','.join(mediator_missing) or 'not configured'}",
            },
            {
                "dataset_id": dataset.dataset_id,
                "stage": "experimental_active_learning",
                "status": "available" if feedback_available else "not_available",
                "details": str(dataset.experimental_feedback_path or "experimental feedback not configured"),
            },
        ]
    )


def build_experiment_candidates(
    regions: pd.DataFrame, evidence: pd.DataFrame
) -> pd.DataFrame:
    """Materialize proposed validation points without pretending experiments occurred."""
    if regions.empty:
        return pd.DataFrame()
    accepted = {
        "wax_causal_candidate": 1,
        "source_validation_unavailable": 2,
        "weak_source_support": 3,
        "direction_conflict": 4,
    }
    candidates = regions[regions["status"].isin(accepted)].copy()
    if candidates.empty:
        return pd.DataFrame()
    candidates["priority_tier"] = candidates["status"].map(accepted).astype(int)
    candidates["proposed_value_low"] = candidates["wax_overlap_low"].where(
        candidates["wax_overlap_low"].notna(), candidates["response_range_low"]
    )
    candidates["proposed_value_high"] = candidates["wax_overlap_high"].where(
        candidates["wax_overlap_high"].notna(), candidates["response_range_high"]
    )
    candidates["experimental_status"] = "proposed_not_tested"
    candidates["causal_proof"] = False
    evidence_columns = ["task_id", "feature_name", "evidence_grade", "allowed_wording"]
    return candidates.merge(
        evidence.loc[:, evidence_columns].drop_duplicates(["task_id", "feature_name"]),
        on=["task_id", "feature_name"],
        how="left",
    ).sort_values(["priority_tier", "task_id", "feature_name"], kind="stable")
