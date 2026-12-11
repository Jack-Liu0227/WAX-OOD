"""WaX attribution engine for Top n% high-performance subset analysis."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from wax.decomposition import decompose
from wax.pipeline import WaxPipeline

from .contracts import AttributionProfile


def compute_top_subset_attribution(
    df: pd.DataFrame,
    *,
    target_col: str,
    feature_cols: Sequence[str],
    top_fraction: float = 0.10,
    maximize: bool = True,
    share_threshold: float = 0.05,
    cumulative_share_threshold: float = 0.80,
    pipeline: WaxPipeline | None = None,
    metadata: dict[str, Any] | None = None,
) -> AttributionProfile:
    """Analyze which features drive the distribution shift from Base to Top n%.

    Parameters
    ----------
    df : pd.DataFrame
        The dataset containing features and target property.
    target_col : str
        Name of the target property column.
    feature_cols : Sequence[str]
        Feature columns to analyze (composition, processing).
    top_fraction : float, default=0.10
        Proportion of samples defining the high-performance subset (e.g. 0.10 for Top 10%).
    maximize : bool, default=True
        Whether higher target values are better.
    share_threshold : float, default=0.05
        Minimum individual share of transport work to be considered a key feature.
    cumulative_share_threshold : float, default=0.80
        Cumulative share cutoff for selecting primary driver features.
    pipeline : WaxPipeline | None
        Optional configured WaxPipeline instance.
    metadata : dict | None
        Optional metadata to attach to the profile.
    """
    if df.empty:
        raise ValueError("Input dataframe is empty.")
    if target_col not in df.columns:
        raise KeyError(f"Target column {target_col!r} not in dataframe.")
    for col in feature_cols:
        if col not in df.columns:
            raise KeyError(f"Feature column {col!r} not in dataframe.")

    clean_df = df.dropna(subset=[target_col] + list(feature_cols)).copy()
    n_samples = len(clean_df)
    if n_samples < 5:
        raise ValueError(f"Insufficient valid samples ({n_samples}) for attribution analysis.")

    n_top = max(2, int(np.ceil(n_samples * top_fraction)))
    if n_top >= n_samples:
        n_top = n_samples - 1

    # Sort by target
    sorted_df = clean_df.sort_values(by=target_col, ascending=not maximize).reset_index(drop=True)
    top_df = sorted_df.iloc[:n_top].copy()
    base_df = sorted_df.iloc[n_top:].copy()

    cutoff_val = float(top_df[target_col].min() if maximize else top_df[target_col].max())

    # Execute WaX analysis: base_df is source (origin), top_df is target (destination)
    pipe = pipeline or WaxPipeline()
    wax_result = pipe.analyze(
        source_df=base_df,
        target_df=top_df,
        feature_cols=feature_cols,
    )
    tables = decompose(wax_result)
    feature_level = tables.feature_level.copy()

    # Calculate relative shares of transport work
    total_relevance = feature_level["relevance"].sum()
    if total_relevance <= 0.0 or np.isnan(total_relevance):
        shares = {feat: 1.0 / len(feature_cols) for feat in feature_cols}
        w_dist = 0.0
    else:
        feature_level["share"] = feature_level["relevance"] / total_relevance
        shares = dict(zip(feature_level["feature"], feature_level["share"]))
        w_dist = float(wax_result.distance)

    # Rank features descending by share
    ranked = sorted(shares.keys(), key=lambda k: shares[k], reverse=True)

    # Select key features: either individual share >= threshold or within cumulative threshold
    key_feats = []
    cum_share = 0.0
    for f in ranked:
        s = shares[f]
        if s >= share_threshold or cum_share < cumulative_share_threshold:
            key_feats.append(f)
            cum_share += s
        else:
            break

    meta = metadata or {}
    meta.update({
        "n_total": n_samples,
        "n_top": len(top_df),
        "n_base": len(base_df),
        "target_col": target_col,
    })

    return AttributionProfile(
        top_cutoff_value=cutoff_val,
        top_fraction=top_fraction,
        wasserstein_distance=w_dist,
        feature_shares=shares,
        ranked_features=ranked,
        key_features=key_feats,
        metadata=meta,
    )
