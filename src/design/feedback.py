"""Wet-lab experimental feedback ingestion and hypothesis auditing."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import pandas as pd

from .contracts import DesignBatch, MonotonicityDirection, SlotType


@dataclass(frozen=True)
class HypothesisAudit:
    """Audit result of how experimental feedback compares to the initial hypothesis."""

    candidate_id: str
    slot_type: SlotType
    target_feature: str | None
    parent_target: float | None
    measured_target: float
    delta_target: float | None
    hypothesis_confirmed: bool
    conclusion: str


def audit_experimental_results(
    batch: DesignBatch,
    measured_results: Mapping[str, float],
    parent_lookup: Mapping[str, float] | None = None,
    maximize: bool = True,
) -> list[HypothesisAudit]:
    """Audit candidate results against the initial attribution and monotonicity hypothesis.

    Parameters
    ----------
    batch : DesignBatch
        The proposed design batch.
    measured_results : Mapping[str, float]
        Mapping from candidate_id to actual wet-lab measured target property.
    parent_lookup : Mapping[str, float] | None
        Mapping from parent_id to parent measured target.
    maximize : bool
        Optimization direction.
    """
    audits: list[HypothesisAudit] = []
    parents = parent_lookup or {}

    for cand in batch.candidates:
        if cand.candidate_id not in measured_results:
            continue
        meas = measured_results[cand.candidate_id]
        p_val = parents.get(cand.parent_id) if cand.parent_id else None
        delta = (meas - p_val) if p_val is not None else None

        confirmed = False
        conclusion = ""

        if cand.slot_type == SlotType.EXPLOITATION:
            # Expectation: measured property improves or stays competitive
            if delta is not None:
                is_improvement = (delta > 0) if maximize else (delta < 0)
                confirmed = is_improvement
                conclusion = (
                    f"Exploitation {'succeeded' if is_improvement else 'failed'}: "
                    f"delta={delta:+.2f} relative to parent."
                )
            else:
                conclusion = "Measured value recorded (no parent baseline available)."
        elif cand.slot_type == SlotType.EXPLORATION:
            # Probing slot: check if directional step confirmed the expected gradient
            feat = cand.target_feature
            behavior = batch.feature_behaviors.get(feat) if feat else None
            if delta is not None and behavior is not None:
                if behavior.direction == MonotonicityDirection.POSITIVE:
                    is_pos = (delta > 0) if maximize else (delta < 0)
                    confirmed = is_pos
                    conclusion = (
                        f"Probing on {feat}: positive trend {'confirmed' if is_pos else 'refuted (possible turning point/cliff)'}."
                    )
                elif behavior.direction == MonotonicityDirection.NEGATIVE:
                    is_neg = (delta < 0) if maximize else (delta > 0)
                    confirmed = is_neg
                    conclusion = (
                        f"Probing on {feat}: negative trend {'confirmed' if is_neg else 'refuted'}."
                    )
                else:
                    conclusion = f"Probing on uncertain axis {feat} established empirical benchmark: delta={delta:+.2f}."
            else:
                conclusion = f"Probing measured value={meas:.2f} recorded."

        audits.append(
            HypothesisAudit(
                candidate_id=cand.candidate_id,
                slot_type=cand.slot_type,
                target_feature=cand.target_feature,
                parent_target=p_val,
                measured_target=meas,
                delta_target=delta,
                hypothesis_confirmed=confirmed,
                conclusion=conclusion,
            )
        )

    return audits


def ingest_experimental_feedback(
    current_df: pd.DataFrame,
    batch: DesignBatch,
    measured_results: Mapping[str, float],
    *,
    target_col: str,
    id_column: str = "ID",
) -> pd.DataFrame:
    """Merge wet-lab measurements back into the dataset to form the basis for the next cycle.

    Parameters
    ----------
    current_df : pd.DataFrame
        Existing dataset.
    batch : DesignBatch
        The executed design batch.
    measured_results : Mapping[str, float]
        New wet-lab experimental measurements (candidate_id -> target_value).
    target_col : str
        Name of the target property column.
    id_column : str
        Name of sample identifier column.
    """
    new_rows = []
    for cand in batch.candidates:
        if cand.candidate_id in measured_results:
            row_dict = dict(cand.values)
            row_dict[id_column] = cand.candidate_id
            row_dict[target_col] = measured_results[cand.candidate_id]
            new_rows.append(row_dict)

    if not new_rows:
        return current_df.copy()

    new_df = pd.DataFrame(new_rows)
    updated_df = pd.concat([current_df, new_df], ignore_index=True)
    return updated_df
