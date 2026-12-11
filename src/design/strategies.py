"""Dual-track candidate generation strategies: Exploitation and Active Probing."""

from __future__ import annotations

import uuid
from collections.abc import Mapping

import numpy as np
import pandas as pd

from .constraints import DesignConstraints
from .contracts import (
    Candidate,
    FeatureBehavior,
    MonotonicityDirection,
    SlotType,
)


def generate_exploitation_candidates(
    parent_df: pd.DataFrame,
    *,
    behaviors: Mapping[str, FeatureBehavior],
    constraints: DesignConstraints,
    n_candidates: int = 2,
    step_fraction: float = 0.10,
    id_column: str = "ID",
) -> list[Candidate]:
    """Generate confident candidates stepping along supported monotonic axes.

    Parameters
    ----------
    parent_df : pd.DataFrame
        Top-performing parent alloys from which to advance.
    behaviors : Mapping[str, FeatureBehavior]
        Feature behavior classifications.
    constraints : DesignConstraints
        Physical and simplex constraints.
    n_candidates : int
        Number of exploitation candidates to generate.
    step_fraction : float
        Fractional step size along verified axes.
    id_column : str
        Name of ID column if present.
    """
    # Identify usable monotonic axes that are supported
    usable_axes = [
        (feat, b)
        for feat, b in behaviors.items()
        if b.is_supported and b.direction in (MonotonicityDirection.POSITIVE, MonotonicityDirection.NEGATIVE)
    ]

    if not usable_axes:
        # Fallback to general high-attribution positive/negative even if mildly extrapolative
        usable_axes = [
            (feat, b)
            for feat, b in behaviors.items()
            if b.direction in (MonotonicityDirection.POSITIVE, MonotonicityDirection.NEGATIVE)
        ]

    candidates: list[Candidate] = []
    n_parents = len(parent_df)
    if n_parents == 0:
        return candidates

    for idx in range(n_candidates):
        parent_row = parent_df.iloc[idx % n_parents]
        parent_id = str(parent_row[id_column]) if id_column in parent_row else f"parent_{idx}"
        
        # Start from parent feature values
        cand_values = {}
        for col in parent_df.columns:
            if col == id_column:
                continue
            val = parent_row[col]
            if isinstance(val, (int, float, np.number)):
                cand_values[col] = float(val)

        rationale_parts = []
        # Advance along usable axes
        for feat, b in usable_axes:
            cur_val = cand_values.get(feat, 0.0)
            span = (b.reliable_range[1] - b.reliable_range[0])
            if span <= 1e-6:
                span = abs(cur_val) if abs(cur_val) > 1e-4 else 1.0
            delta = span * step_fraction * (1.0 + 0.2 * (idx // n_parents))

            if b.direction == MonotonicityDirection.POSITIVE:
                cand_values[feat] = cur_val + delta
                rationale_parts.append(f"{feat}:+{delta:.2f} (80% credible positive slope)")
            elif b.direction == MonotonicityDirection.NEGATIVE:
                cand_values[feat] = max(0.0, cur_val - delta)
                rationale_parts.append(f"{feat}:-{delta:.2f} (80% credible negative slope)")

        # Apply constraints
        parent_vals_dict = {k: cand_values[k] for k in cand_values}
        adjusted_values = constraints.apply(cand_values, parent_values=parent_vals_dict)

        cid = f"EXP-{uuid.uuid4().hex[:6]}"
        rationale = "Exploitation: " + "; ".join(rationale_parts) if rationale_parts else "Exploitation: parent baseline"

        candidates.append(
            Candidate(
                candidate_id=cid,
                slot_type=SlotType.EXPLOITATION,
                values=adjusted_values,
                rationale=rationale,
                parent_id=parent_id,
            )
        )

    return candidates


def generate_probing_candidates(
    parent_df: pd.DataFrame,
    *,
    behaviors: Mapping[str, FeatureBehavior],
    constraints: DesignConstraints,
    n_candidates: int = 1,
    step_fraction: float = 0.20,
    id_column: str = "ID",
) -> list[Candidate]:
    """Generate orthogonal 1D probing candidates along high-attribution novel/uncertain axes.

    Parameters
    ----------
    parent_df : pd.DataFrame
        Top parent alloy(s) to serve as stable baseline.
    behaviors : Mapping[str, FeatureBehavior]
        Feature behaviors with attribution shares and support status.
    constraints : DesignConstraints
        Constraints ensuring physical and simplex validity.
    n_candidates : int
        Number of probing candidates.
    step_fraction : float
        Magnitude of exploratory step.
    id_column : str
        Name of ID column.
    """
    # Sort features by attribution share descending
    probing_candidates_features = sorted(
        behaviors.keys(),
        key=lambda k: behaviors[k].attribution_share,
        reverse=True,
    )
    # Prefer axes that are unsupported or uncertain/non-monotonic
    target_axes = [
        f for f in probing_candidates_features
        if (not behaviors[f].is_supported) or (behaviors[f].direction in (MonotonicityDirection.UNCERTAIN, MonotonicityDirection.NON_MONOTONIC))
    ]
    if not target_axes:
        # If all are supported and monotonic, probe the highest-share axis to test limits
        target_axes = probing_candidates_features

    candidates: list[Candidate] = []
    if parent_df.empty or not target_axes:
        return candidates

    parent_row = parent_df.iloc[0]
    parent_id = str(parent_row[id_column]) if id_column in parent_row else "parent_best"

    base_values = {}
    for col in parent_df.columns:
        if col == id_column:
            continue
        val = parent_row[col]
        if isinstance(val, (int, float, np.number)):
            base_values[col] = float(val)

    for idx in range(n_candidates):
        target_feat = target_axes[idx % len(target_axes)]
        b = behaviors[target_feat]

        cand_values = dict(base_values)
        cur_val = cand_values.get(target_feat, 0.0)
        span = (b.reliable_range[1] - b.reliable_range[0])
        if span <= 1e-6:
            span = abs(cur_val) if abs(cur_val) > 1e-4 else 1.0

        # Determine probing direction: if positive trend, step upward out of range; if negative, downward
        direction_sign = -1.0 if b.direction == MonotonicityDirection.NEGATIVE else 1.0
        delta = span * step_fraction * direction_sign

        cand_values[target_feat] = cur_val + delta

        # Keep other features fixed, allowing only the balance element to adjust for simplex
        adjusted_values = constraints.apply(cand_values, parent_values=base_values)

        cid = f"PRB-{uuid.uuid4().hex[:6]}"
        rationale = (
            f"Active Probing: Orthogonal step on high-attribution axis {target_feat} "
            f"(share={b.attribution_share:.1%}, status={b.direction.value}, "
            f"supported={b.is_supported}) to map turning point / eliminate uncertainty."
        )

        candidates.append(
            Candidate(
                candidate_id=cid,
                slot_type=SlotType.EXPLORATION,
                values=adjusted_values,
                target_feature=target_feat,
                rationale=rationale,
                parent_id=parent_id,
            )
        )

    return candidates
