from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy import stats

from .wax_compute import WaxComputation


LOCAL_SUPPORT_SCHEMA_VERSION = 1
DEFAULT_K_VALUES = (1, 5, 10)


def build_local_support_metrics(
    train: pd.DataFrame,
    test: pd.DataFrame,
    *,
    target: str,
    computation: WaxComputation,
    k_values: Iterable[int] = DEFAULT_K_VALUES,
) -> pd.DataFrame:
    """Return label-free X-support metrics plus an audit-only target extremity control."""

    source = np.asarray(computation.source_scaled, dtype=float)
    target_scaled = np.asarray(computation.target_scaled, dtype=float)
    if source.ndim != 2 or target_scaled.ndim != 2 or source.shape[1] != target_scaled.shape[1]:
        raise ValueError("source and target standardized coordinates do not align")
    if not np.isfinite(source).all() or not np.isfinite(target_scaled).all():
        raise ValueError("local-support coordinates must be finite")
    if len(target_scaled) != len(computation.sample_ids):
        raise ValueError("target coordinates do not align with sample IDs")

    distances = cdist(target_scaled, source, metric="euclidean")
    ordered = np.sort(distances, axis=1)
    output = pd.DataFrame({"sample_id": computation.sample_ids})
    for raw_k in k_values:
        k = int(raw_k)
        if k <= 0:
            raise ValueError("kNN support values must be positive")
        effective_k = min(k, source.shape[0])
        output[f"knn_distance_k{k}"] = ordered[:, :effective_k].mean(axis=1)
        output[f"knn_effective_k{k}"] = effective_k

    train_target = pd.to_numeric(train[target], errors="coerce").to_numpy(dtype=float)
    test_target = pd.to_numeric(test[target], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(train_target).all() or not np.isfinite(test_target).all():
        raise ValueError("target extremity requires finite train and test targets")
    scale = float(np.std(train_target, ddof=0))
    if scale <= np.finfo(float).eps:
        output["target_extremity"] = np.nan
        output["target_train_mean"] = float(np.mean(train_target))
        output["target_train_sd"] = scale
    else:
        center = float(np.mean(train_target))
        output["target_extremity"] = np.abs(test_target - center) / scale
        output["target_train_mean"] = center
        output["target_train_sd"] = scale
    return output


def partial_spearman(
    x: pd.Series,
    y: pd.Series,
    control: pd.Series,
) -> dict[str, float | int]:
    """Partial Spearman correlation using rank residuals and a t approximation."""

    frame = pd.DataFrame({"x": x, "y": y, "z": control}).apply(
        pd.to_numeric, errors="coerce"
    ).dropna()
    if len(frame) < 4 or any(frame[column].nunique() < 2 for column in frame):
        return {"n": len(frame), "spearman_r": np.nan, "spearman_p": np.nan}
    ranked = frame.rank(method="average")
    design = np.column_stack([np.ones(len(ranked)), ranked["z"].to_numpy(dtype=float)])
    residuals = []
    for column in ("x", "y"):
        values = ranked[column].to_numpy(dtype=float)
        coefficients, *_ = np.linalg.lstsq(design, values, rcond=None)
        residuals.append(values - design @ coefficients)
    if any(np.std(values, ddof=0) <= np.finfo(float).eps for values in residuals):
        return {"n": len(frame), "spearman_r": np.nan, "spearman_p": np.nan}
    correlation = float(np.corrcoef(residuals[0], residuals[1])[0, 1])
    correlation = float(np.clip(correlation, -1.0, 1.0))
    degrees = len(frame) - 3
    if degrees <= 0 or np.isclose(abs(correlation), 1.0):
        pvalue = 0.0 if np.isclose(abs(correlation), 1.0) else np.nan
    else:
        statistic = correlation * np.sqrt(degrees / (1.0 - correlation**2))
        pvalue = float(2.0 * stats.t.sf(abs(statistic), df=degrees))
    return {"n": len(frame), "spearman_r": correlation, "spearman_p": pvalue}
