"""Density-based confidence scores fitted from retrieved reference samples."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.neighbors import KernelDensity
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class DensityConfidenceConfig:
    """Configuration for reference-only density confidence."""

    bandwidth: float | None = None
    kernel: str = "gaussian"
    scaler: str = "standard"
    lower_quantile: float = 1.0 / 3.0
    upper_quantile: float = 2.0 / 3.0

    def __post_init__(self) -> None:
        if self.bandwidth is not None and (not np.isfinite(self.bandwidth) or self.bandwidth <= 0):
            raise ValueError("bandwidth must be positive when supplied")
        if self.scaler not in {"none", "standard"}:
            raise ValueError("scaler must be 'none' or 'standard'")
        if not 0 <= self.lower_quantile < self.upper_quantile <= 1:
            raise ValueError("confidence quantiles must satisfy 0 <= lower < upper <= 1")


class DensityConfidenceEstimator:
    """Fit density on retrieved samples and score an independent test set.

    The estimator never uses test rows to fit preprocessing, estimate bandwidth,
    or determine tier cutoffs.  This prevents confidence leakage from the
    evaluated set into the retrieval reference.
    """

    def __init__(self, config: DensityConfidenceConfig | None = None) -> None:
        self.config = config or DensityConfidenceConfig()
        self._feature_names: tuple[str, ...] | None = None
        self._scaler: StandardScaler | None = None
        self._model: KernelDensity | None = None
        self._log_density_reference: np.ndarray | None = None
        self._thresholds: tuple[float, float] | None = None

    @property
    def feature_names(self) -> tuple[str, ...]:
        if self._feature_names is None:
            raise RuntimeError("estimator has not been fitted")
        return self._feature_names

    @property
    def thresholds(self) -> tuple[float, float]:
        if self._thresholds is None:
            raise RuntimeError("estimator has not been fitted")
        return self._thresholds

    def fit(self, retrieved: pd.DataFrame | np.ndarray, *, feature_cols: list[str] | tuple[str, ...] | None = None) -> DensityConfidenceEstimator:
        values, names = _as_matrix(retrieved, feature_cols)
        if len(values) < 2:
            raise ValueError("at least two retrieved samples are required")
        self._feature_names = names
        matrix = values
        if self.config.scaler == "standard":
            self._scaler = StandardScaler().fit(matrix)
            matrix = self._scaler.transform(matrix)
        bandwidth = self.config.bandwidth or _scott_bandwidth(matrix)
        self._model = KernelDensity(kernel=self.config.kernel, bandwidth=float(bandwidth)).fit(matrix)
        log_density = self._model.score_samples(matrix)
        self._log_density_reference = np.asarray(log_density, dtype=float)
        self._thresholds = (
            float(np.quantile(log_density, self.config.lower_quantile)),
            float(np.quantile(log_density, self.config.upper_quantile)),
        )
        return self

    def score(
        self,
        samples: pd.DataFrame | np.ndarray,
        *,
        feature_cols: list[str] | tuple[str, ...] | None = None,
    ) -> pd.DataFrame:
        """Return log-density and normalized confidence for query/test samples."""

        if self._model is None:
            raise RuntimeError("fit must be called before score")
        values, names = _as_matrix(samples, feature_cols, expected=self.feature_names)
        matrix = self._scaler.transform(values) if self._scaler is not None else values
        log_density = self._model.score_samples(matrix)
        reference = self._log_density_reference
        assert reference is not None
        reference_min = float(np.min(reference))
        reference_max = float(np.max(reference))
        span = max(reference_max - reference_min, np.finfo(float).eps)
        normalized = np.clip((log_density - reference_min) / span, 0.0, 1.0)
        output = pd.DataFrame(
            {
                "log_density": log_density,
                "density": np.exp(np.clip(log_density, -745.0, 709.0)),
                "confidence": normalized,
            }
        )
        if isinstance(samples, pd.DataFrame):
            output.index = samples.index.copy()
        output.attrs["feature_names"] = list(names)
        output.attrs["reference_size"] = len(reference)
        output.attrs["thresholds"] = list(self.thresholds)
        return output

    def assign_tiers(self, scores: pd.DataFrame) -> pd.DataFrame:
        """Assign High/Medium/Low tiers using reference-derived log-density cutoffs."""

        if "log_density" not in scores.columns:
            raise KeyError("scores must contain log_density")
        low, high = self.thresholds
        result = scores.copy()
        values = pd.to_numeric(result["log_density"], errors="coerce")
        result["confidence_tier"] = pd.Categorical(
            np.select(
                [values >= high, values >= low],
                ["High", "Medium"],
                default="Low",
            ),
            categories=["High", "Medium", "Low"],
            ordered=True,
        )
        return result

    def fit_score(
        self,
        retrieved: pd.DataFrame | np.ndarray,
        test: pd.DataFrame | np.ndarray,
        *,
        feature_cols: list[str] | tuple[str, ...] | None = None,
    ) -> pd.DataFrame:
        """Fit on retrieved rows and return confidence tiers for test rows."""

        return self.assign_tiers(self.fit(retrieved, feature_cols=feature_cols).score(test, feature_cols=feature_cols))


def _as_matrix(
    values: pd.DataFrame | np.ndarray,
    feature_cols: list[str] | tuple[str, ...] | None,
    *,
    expected: tuple[str, ...] | None = None,
) -> tuple[np.ndarray, tuple[str, ...]]:
    if isinstance(values, pd.DataFrame):
        names = tuple(feature_cols or values.columns.astype(str))
        if expected is not None and names != expected:
            names = expected
        missing = [name for name in names if name not in values.columns]
        if missing:
            raise KeyError(f"missing density features: {missing}")
        matrix = values.loc[:, list(names)].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    else:
        matrix = np.asarray(values, dtype=float)
        if matrix.ndim != 2:
            raise ValueError("density samples must be a two-dimensional matrix")
        names = expected or tuple(f"feature_{index}" for index in range(matrix.shape[1]))
    if matrix.ndim != 2 or matrix.shape[1] == 0:
        raise ValueError("density samples must contain at least one feature")
    if not np.isfinite(matrix).all():
        raise ValueError("density samples must contain finite numeric values")
    if expected is not None and matrix.shape[1] != len(expected):
        raise ValueError("density sample feature count does not match the fitted reference")
    return matrix, tuple(str(name) for name in names)


def _scott_bandwidth(matrix: np.ndarray) -> float:
    count, dimension = matrix.shape
    scale = float(np.mean(np.std(matrix, axis=0, ddof=0)))
    if not np.isfinite(scale) or scale <= 0:
        scale = 1.0
    return max(np.finfo(float).eps, scale * count ** (-1.0 / (dimension + 4.0)))


__all__ = ["DensityConfidenceConfig", "DensityConfidenceEstimator"]
