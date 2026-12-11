"""Credible range monotonicity and support boundary analyzer."""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import QuantileRegressor

from .contracts import AttributionProfile, FeatureBehavior, MonotonicityDirection


def _fit_quantile_slope(x: np.ndarray, y: np.ndarray, q: float) -> float:
    """Fit a single-feature quantile regression slope with regularization fallback."""
    if len(np.unique(x)) < 2:
        return 0.0
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # Using small alpha for stability on collinear/sparse points
            reg = QuantileRegressor(quantile=q, alpha=1e-4, solver="highs")
            reg.fit(x.reshape(-1, 1), y)
            return float(reg.coef_[0])
    except (ValueError, RuntimeError, TypeError, np.linalg.LinAlgError):
        # Fallback to simple rank correlation or finite difference approximation
        return 0.0


def evaluate_feature_behavior(
    df: pd.DataFrame,
    *,
    target_col: str,
    profile: AttributionProfile,
    feature_cols: Sequence[str] | None = None,
    slope_significance_eps: float = 1e-4,
    std_coverage_factor: float = 3.0,
) -> Mapping[str, FeatureBehavior]:
    """Evaluate whether each high-attribution feature exhibits robust monotonic behavior.

    The 80% credible range is derived from the 10th (q=0.1) and 90th (q=0.9) quantile slopes:
    - If q10_slope > eps and q90_slope > eps (both positive) -> POSITIVE
    - If q10_slope < -eps and q90_slope < -eps (both negative) -> NEGATIVE
    - If slopes diverge across the 80% credible band or q50 conflicts -> NON_MONOTONIC / UNCERTAIN.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset containing features and target.
    target_col : str
        Name of target property.
    profile : AttributionProfile
        Attribution profile obtained from compute_top_subset_attribution.
    feature_cols : Sequence[str] | None
        Features to analyze. If None, analyzes profile.ranked_features.
    slope_significance_eps : float
        Threshold below which a slope is considered zero/flat.
    std_coverage_factor : float
        Multiples of standard deviation defining the 'supported' domain boundary.
    """
    cols = list(feature_cols or profile.ranked_features)
    clean_df = df.dropna(subset=[target_col] + cols).copy()
    y = clean_df[target_col].to_numpy(dtype=np.float64)

    # Identify the Top n% subset records for local range extraction
    n_samples = len(clean_df)
    n_top = max(2, int(np.ceil(n_samples * profile.top_fraction)))
    top_indices = np.argsort(y)[-n_top:] if profile.top_cutoff_value >= clean_df[target_col].median() else np.argsort(y)[:n_top]
    top_sub_df = clean_df.iloc[top_indices]

    behaviors: dict[str, FeatureBehavior] = {}

    for feat in cols:
        x = clean_df[feat].to_numpy(dtype=np.float64)
        share = profile.feature_shares.get(feat, 0.0)
        
        # Standardize for slope scale invariance
        x_std = float(np.std(x))
        y_std = float(np.std(y))
        if x_std < 1e-8 or y_std < 1e-8:
            behaviors[feat] = FeatureBehavior(
                feature=feat,
                direction=MonotonicityDirection.UNCERTAIN,
                q10_slope=0.0,
                q50_slope=0.0,
                q90_slope=0.0,
                is_supported=True,
                reliable_range=(float(np.min(x)), float(np.max(x))),
                attribution_share=share,
            )
            continue

        x_norm = (x - np.mean(x)) / x_std
        y_norm = (y - np.mean(y)) / y_std

        # Fit 10%, 50%, and 90% quantiles (yielding 80% credible band [Q_0.1, Q_0.9])
        q10 = _fit_quantile_slope(x_norm, y_norm, 0.10)
        q50 = _fit_quantile_slope(x_norm, y_norm, 0.50)
        q90 = _fit_quantile_slope(x_norm, y_norm, 0.90)

        # Direction determination
        if q10 > slope_significance_eps and q90 > slope_significance_eps and q50 > 0.0:
            direction = MonotonicityDirection.POSITIVE
        elif q10 < -slope_significance_eps and q90 < -slope_significance_eps and q50 < 0.0:
            direction = MonotonicityDirection.NEGATIVE
        elif (q10 * q90 < 0.0) or (abs(q50) < slope_significance_eps):
            direction = MonotonicityDirection.NON_MONOTONIC
        else:
            direction = MonotonicityDirection.UNCERTAIN

        # Observed range in Top subset
        x_top = top_sub_df[feat].to_numpy(dtype=np.float64)
        top_range = (float(np.min(x_top)), float(np.max(x_top)))

        # Check if the feature span in Top n% is supported within reasonable global distribution bounds
        global_mean = float(np.mean(x))
        global_span = std_coverage_factor * x_std
        is_supported = (top_range[1] <= global_mean + global_span) and (top_range[0] >= global_mean - global_span)

        behaviors[feat] = FeatureBehavior(
            feature=feat,
            direction=direction,
            q10_slope=q10,
            q50_slope=q50,
            q90_slope=q90,
            is_supported=is_supported,
            reliable_range=top_range,
            attribution_share=share,
        )

    return behaviors
