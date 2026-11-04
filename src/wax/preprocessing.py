"""DataFrame validation, weighting, imputation, and joint scaling."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

from .config import PreprocessConfig


@dataclass(frozen=True)
class PreparedInputs:
    """Validated numerical arrays plus their source-table metadata."""

    source: np.ndarray
    target: np.ndarray
    raw_source: np.ndarray
    raw_target: np.ndarray
    source_weights: np.ndarray
    target_weights: np.ndarray
    source_index: pd.Index
    target_index: pd.Index
    feature_names: tuple[str, ...]
    scaler: Any | None
    preprocess_metadata: dict[str, Any]


def _select_features(frame: pd.DataFrame, feature_cols: Sequence[str], label: str) -> pd.DataFrame:
    missing = [column for column in feature_cols if column not in frame.columns]
    if missing:
        raise KeyError(f"{label} is missing feature columns: {missing}")
    selected = frame.loc[:, list(feature_cols)]
    non_numeric = selected.select_dtypes(exclude=[np.number]).columns.tolist()
    if non_numeric:
        raise TypeError(f"{label} has non-numeric feature columns: {non_numeric}")
    values = selected.to_numpy(dtype=float)
    if np.isinf(values).any():
        raise ValueError(f"{label} contains non-finite feature values")
    return selected


def _clone_component(component: Any) -> Any:
    try:
        return clone(component)
    except TypeError:
        import copy

        return copy.deepcopy(component)


def _subset_weight_spec(
    spec: str | pd.Series | Sequence[float] | np.ndarray | None,
    mask: np.ndarray,
) -> str | pd.Series | np.ndarray | None:
    if spec is None or isinstance(spec, str):
        return spec
    if isinstance(spec, pd.Series):
        return spec.iloc[np.flatnonzero(mask)]
    values = np.asarray(spec)
    if len(values) != len(mask):
        return values
    return values[mask]


def _weights_from_spec(
    frame: pd.DataFrame,
    spec: str | pd.Series | Sequence[float] | np.ndarray | None,
    label: str,
) -> np.ndarray:
    if spec is None:
        values = np.ones(len(frame), dtype=float)
    elif isinstance(spec, str):
        if spec not in frame.columns:
            raise KeyError(f"{label} weight column {spec!r} does not exist")
        values = frame[spec].to_numpy(dtype=float)
    elif isinstance(spec, pd.Series):
        values = spec.reindex(frame.index).to_numpy(dtype=float)
    else:
        values = np.asarray(spec, dtype=float)
    if values.ndim != 1 or len(values) != len(frame):
        raise ValueError(f"{label} weights must be one-dimensional with length {len(frame)}")
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError(f"{label} weights must be finite and non-negative")
    total = float(values.sum())
    if total <= 0:
        raise ValueError(f"{label} weights must have positive total mass")
    return values / total


def prepare_inputs(
    source_df: pd.DataFrame,
    target_df: pd.DataFrame,
    *,
    feature_cols: Sequence[str],
    source_weights: str | pd.Series | Sequence[float] | np.ndarray | None = None,
    target_weights: str | pd.Series | Sequence[float] | np.ndarray | None = None,
    config: PreprocessConfig | None = None,
) -> PreparedInputs:
    """Validate two empirical distributions and fit preprocessing reproducibly.

    ``fit_scope='joint'`` preserves the historical behavior.  With
    ``fit_scope='train'`` the source/training distribution is the sole fitting
    reference for imputation, low-variance filtering, and scaling.
    """

    config = config or PreprocessConfig()
    feature_names = tuple(feature_cols)
    original_feature_names = feature_names
    if not feature_names:
        raise ValueError("feature_cols must contain at least one column")
    if len(set(feature_names)) != len(feature_names):
        raise ValueError("feature_cols must not contain duplicates")
    if source_df.empty or target_df.empty:
        raise ValueError("source and target must both contain at least one row")

    source_frame = source_df.copy()
    target_frame = target_df.copy()
    source_selected = _select_features(source_frame, feature_names, "source")
    target_selected = _select_features(target_frame, feature_names, "target")

    source_nan = source_selected.isna().any(axis=1).to_numpy()
    target_nan = target_selected.isna().any(axis=1).to_numpy()
    has_missing = bool(source_nan.any() or target_nan.any())
    if config.missing == "raise" and has_missing:
        raise ValueError("source or target contains missing feature values")
    if config.missing == "drop":
        source_keep = ~source_nan
        target_keep = ~target_nan
        source_weights = _subset_weight_spec(source_weights, source_keep)
        target_weights = _subset_weight_spec(target_weights, target_keep)
        source_frame = source_frame.iloc[np.flatnonzero(source_keep)]
        target_frame = target_frame.iloc[np.flatnonzero(target_keep)]
        if source_frame.empty or target_frame.empty:
            raise ValueError("missing='drop' removed every row from source or target")
        source_selected = source_frame.loc[:, list(feature_names)]
        target_selected = target_frame.loc[:, list(feature_names)]

    source_mass = _weights_from_spec(source_frame, source_weights, "source")
    target_mass = _weights_from_spec(target_frame, target_weights, "target")

    raw_source = source_selected.to_numpy(dtype=float, copy=True)
    raw_target = target_selected.to_numpy(dtype=float, copy=True)
    imputer: Any | None = None
    if config.missing == "median":
        imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    elif config.missing == "custom":
        imputer = _clone_component(config.custom_imputer)
    elif not isinstance(config.missing, str):
        imputer = _clone_component(config.missing)
    fit_values = raw_source if config.fit_scope == "train" else np.vstack([raw_source, raw_target])
    if imputer is not None:
        imputer.fit(fit_values)
        raw_source = np.asarray(imputer.transform(raw_source), dtype=float)
        raw_target = np.asarray(imputer.transform(raw_target), dtype=float)
    if not np.isfinite(raw_source).all() or not np.isfinite(raw_target).all():
        raise ValueError("preprocessing left missing or non-finite feature values")

    combined = np.vstack([raw_source, raw_target])
    fit_values = raw_source if config.fit_scope == "train" else combined
    training_means = np.mean(raw_source, axis=0)
    training_scales = np.std(raw_source, axis=0, ddof=0)
    fit_means = np.mean(fit_values, axis=0)
    fit_scales = np.std(fit_values, axis=0, ddof=0)
    positive_scales = fit_scales[np.isfinite(fit_scales) & (fit_scales > 0.0)]
    relative_reference = float(np.median(positive_scales)) if positive_scales.size else 0.0
    variance_floor = max(
        float(config.variance_floor_abs),
        float(config.variance_floor_rel) * relative_reference,
    )
    apply_variance_filter = (
        config.fit_scope == "train"
        or config.variance_floor_abs > 0.0
        or config.variance_floor_rel > 0.0
    )
    excluded_mask = fit_scales <= variance_floor if apply_variance_filter else np.zeros_like(
        fit_scales, dtype=bool
    )
    excluded_features = [
        {
            "feature": feature_names[index],
            "reason": "zero_variance" if fit_scales[index] == 0.0 else "near_zero_variance",
            "training_scale": float(fit_scales[index]),
            "variance_floor": float(variance_floor),
        }
        for index in np.flatnonzero(excluded_mask)
    ]
    if excluded_features:
        warnings.warn(
            "features excluded by the training-reference variance policy: "
            f"{[entry['feature'] for entry in excluded_features]}",
            UserWarning,
        )
        active_mask = ~excluded_mask
        if not active_mask.any():
            raise ValueError("training-reference variance policy removed every feature")
        raw_source = raw_source[:, active_mask]
        raw_target = raw_target[:, active_mask]
        combined = np.vstack([raw_source, raw_target])
        fit_values = raw_source if config.fit_scope == "train" else combined
        feature_names = tuple(
            name for name, active in zip(feature_names, active_mask, strict=True) if active
        )
    else:
        constant = np.flatnonzero(np.ptp(combined, axis=0) == 0.0)
        if constant.size:
            names = [feature_names[index] for index in constant]
            warnings.warn(
                f"constant features have zero contribution after scaling: {names}", UserWarning
            )

    exclusion_by_feature = {
        str(entry["feature"]): str(entry["reason"]) for entry in excluded_features
    }
    feature_statistics = [
        {
            "feature": name,
            "training_mean": float(training_means[index]),
            "training_std": float(training_scales[index]),
            "fit_mean": float(fit_means[index]),
            "fit_std": float(fit_scales[index]),
            "active": name not in exclusion_by_feature,
            "exclusion_reason": exclusion_by_feature.get(name),
        }
        for index, name in enumerate(original_feature_names)
    ]

    scaler_options = {
        "standard": StandardScaler,
        "robust": RobustScaler,
        "minmax": MinMaxScaler,
    }
    if isinstance(config.scaler, str) and config.scaler in scaler_options:
        scaler: Any | None = scaler_options[config.scaler]()
    elif config.scaler == "custom":
        scaler = _clone_component(config.custom_scaler)
    elif not isinstance(config.scaler, str):
        scaler = _clone_component(config.scaler)
    elif config.scaler == "none":
        scaler = None
    else:
        raise ValueError(f"unsupported scaler {config.scaler!r}")
    if scaler is None:
        source = raw_source.copy()
        target = raw_target.copy()
    else:
        scaler.fit(fit_values)
        source = scaler.transform(raw_source)
        target = scaler.transform(raw_target)

    return PreparedInputs(
        source=np.asarray(source, dtype=float),
        target=np.asarray(target, dtype=float),
        raw_source=raw_source,
        raw_target=raw_target,
        source_weights=source_mass,
        target_weights=target_mass,
        source_index=source_frame.index.copy(),
        target_index=target_frame.index.copy(),
        feature_names=feature_names,
        scaler=scaler,
        preprocess_metadata={
            "scaler": config.scaler if isinstance(config.scaler, str) else type(config.scaler).__name__,
            "missing": config.missing if isinstance(config.missing, str) else type(config.missing).__name__,
            "imputer": None if imputer is None else type(imputer).__name__,
            "fit_scope": config.fit_scope,
            "variance_floor_abs": float(config.variance_floor_abs),
            "variance_floor_rel": float(config.variance_floor_rel),
            "variance_floor_effective": float(variance_floor),
            "excluded_features": excluded_features,
            "active_features": list(feature_names),
            "original_features": list(original_feature_names),
            "effective_dimension": len(feature_names),
            "feature_statistics": feature_statistics,
            "imputation_values": (
                None
                if imputer is None or not hasattr(imputer, "statistics_")
                else {
                    name: float(value)
                    for name, value in zip(
                        original_feature_names,
                        np.asarray(imputer.statistics_, dtype=float),
                        strict=True,
                    )
                }
            ),
        },
    )
