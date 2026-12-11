"""Top-level orchestrator for WaX attribution-guided reverse design."""

from __future__ import annotations

import uuid
from collections.abc import Sequence

import numpy as np
import pandas as pd

from .attribution import compute_top_subset_attribution
from .constraints import DesignConstraints
from .contracts import DesignBatch
from .monotonicity import evaluate_feature_behavior
from .strategies import generate_exploitation_candidates, generate_probing_candidates


def propose_design_batch(
    df: pd.DataFrame,
    *,
    target_col: str,
    feature_cols: Sequence[str],
    constraints: DesignConstraints | None = None,
    top_fraction: float = 0.10,
    maximize: bool = True,
    n_exploitation: int = 2,
    n_probing: int = 1,
    id_column: str = "ID",
    batch_id: str | None = None,
) -> DesignBatch:
    """Generate an actionable batch of material candidates balancing exploitation and active probing.

    Parameters
    ----------
    df : pd.DataFrame
        Current experimental/historical dataset.
    target_col : str
        Name of property column to optimize.
    feature_cols : Sequence[str]
        Features to consider (composition, processing).
    constraints : DesignConstraints | None
        Physical and simplex constraints.
    top_fraction : float, default=0.10
        Top fraction defining high-performance subset.
    maximize : bool, default=True
        Optimization direction.
    n_exploitation : int, default=2
        Number of confident exploitation candidates.
    n_probing : int, default=1
        Number of orthogonal probing candidates.
    id_column : str
        Name of unique sample identifier column.
    batch_id : str | None
        Identifier for the batch.
    """
    # 1. Step 1: Compute WaX attribution on Top n% subset
    attribution_profile = compute_top_subset_attribution(
        df,
        target_col=target_col,
        feature_cols=feature_cols,
        top_fraction=top_fraction,
        maximize=maximize,
    )

    # 2. Step 2: Evaluate 80% credible range monotonicity and support status
    behaviors = evaluate_feature_behavior(
        df,
        target_col=target_col,
        profile=attribution_profile,
        feature_cols=attribution_profile.key_features,
    )

    # 3. Extract top-performing parent alloys
    clean_df = df.dropna(subset=[target_col] + list(feature_cols)).copy()
    sorted_df = clean_df.sort_values(by=target_col, ascending=not maximize).reset_index(drop=True)
    n_top = max(2, int(np.ceil(len(sorted_df) * top_fraction)))
    top_parents = sorted_df.iloc[:n_top]

    active_constraints = constraints or DesignConstraints()

    # 4. Generate exploitation candidates (Track 1)
    exp_candidates = generate_exploitation_candidates(
        top_parents,
        behaviors=behaviors,
        constraints=active_constraints,
        n_candidates=n_exploitation,
        id_column=id_column,
    )

    # 5. Generate active probing candidates (Track 2)
    prb_candidates = generate_probing_candidates(
        top_parents,
        behaviors=behaviors,
        constraints=active_constraints,
        n_candidates=n_probing,
        id_column=id_column,
    )

    all_candidates = exp_candidates + prb_candidates
    bid = batch_id or f"BATCH-{uuid.uuid4().hex[:8]}"

    return DesignBatch(
        batch_id=bid,
        candidates=all_candidates,
        attribution_profile=attribution_profile,
        feature_behaviors=behaviors,
        metadata={
            "target_col": target_col,
            "top_fraction": top_fraction,
            "n_exploitation": n_exploitation,
            "n_probing": n_probing,
            "total_candidates": len(all_candidates),
        },
    )
