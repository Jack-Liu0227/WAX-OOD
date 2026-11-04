"""Immutable configuration objects used by :mod:`wax`."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


def _validate_order(name: str, value: float) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite; got {value!r}")
    if value < 1.0:
        raise ValueError(f"{name} must be >= 1; got {value!r}")
    return value


def _validate_positive(name: str, value: float) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite; got {value!r}")
    if value <= 0:
        raise ValueError(f"{name} must be positive; got {value!r}")
    return value


@dataclass(frozen=True)
class PreprocessConfig:
    """Joint source/target preprocessing configuration."""

    scaler: str | Any = "standard"
    missing: str | Any = "raise"
    fit_scope: str = "joint"
    variance_floor_abs: float = 0.0
    variance_floor_rel: float = 0.0
    custom_scaler: Any | None = None
    custom_imputer: Any | None = None

    def __post_init__(self) -> None:
        if isinstance(self.scaler, str) and self.scaler not in {"none", "standard", "robust", "minmax", "custom"}:
            raise ValueError("scaler must be one of none, standard, robust, minmax, custom, or an object")
        if isinstance(self.missing, str) and self.missing not in {"raise", "drop", "median", "custom"}:
            raise ValueError("missing must be one of raise, drop, median, custom, or an object")
        if self.fit_scope not in {"joint", "train"}:
            raise ValueError("fit_scope must be 'joint' or 'train'")
        if not math.isfinite(float(self.variance_floor_abs)) or self.variance_floor_abs < 0:
            raise ValueError("variance_floor_abs must be finite and non-negative")
        if not math.isfinite(float(self.variance_floor_rel)) or self.variance_floor_rel < 0:
            raise ValueError("variance_floor_rel must be finite and non-negative")
        if self.scaler == "custom" and self.custom_scaler is None:
            raise ValueError("custom_scaler is required when scaler='custom'")
        if self.missing == "custom" and self.custom_imputer is None:
            raise ValueError("custom_imputer is required when missing='custom'")


@dataclass(frozen=True)
class OTConfig:
    """Optimal transport distance configuration."""

    solver: str = "exact"
    p: float = 2.0
    q: float = 2.0
    reg: float | None = None
    tol: float = 1e-8
    max_iter: int = 1_000_000

    def __post_init__(self) -> None:
        if self.solver not in {"exact", "sinkhorn"}:
            raise ValueError("solver must be 'exact' or 'sinkhorn'")
        object.__setattr__(self, "p", _validate_order("p", self.p))
        object.__setattr__(self, "q", _validate_order("q", self.q))
        if self.reg is not None:
            object.__setattr__(self, "reg", _validate_positive("reg", self.reg))
        if self.solver == "sinkhorn" and self.reg is None:
            raise ValueError("reg is required when solver='sinkhorn'")
        object.__setattr__(self, "tol", _validate_positive("tol", self.tol))
        if self.max_iter <= 0:
            raise ValueError("max_iter must be positive")


@dataclass(frozen=True)
class AttributionConfig:
    """WaX relevance propagation and dense-result limits."""

    alpha: float | None = None
    beta: float | None = None
    max_dense_bytes: int = 1 << 30
    mode: str = "gradient"

    def __post_init__(self) -> None:
        if self.alpha is not None:
            object.__setattr__(self, "alpha", _validate_order("alpha", self.alpha))
        if self.beta is not None:
            object.__setattr__(self, "beta", _validate_order("beta", self.beta))
        if self.max_dense_bytes <= 0:
            raise ValueError("max_dense_bytes must be positive")
        if self.mode not in {"gradient", "coupling_conditioned"}:
            raise ValueError("mode must be 'gradient' or 'coupling_conditioned'")


@dataclass(frozen=True)
class UWaXConfig:
    """Configuration for U-WaX subspace analysis."""

    enabled: bool = True
    r: float = 3.0
    restarts: int = 5
    random_state: int | None = 0
    learning_rate: float = 1e-2
    max_iter: int = 1_000
    tol: float = 1e-7
    patience: int = 50

    def __post_init__(self) -> None:
        object.__setattr__(self, "r", _validate_order("r", self.r))
        if self.restarts <= 0 or self.max_iter <= 0 or self.patience <= 0:
            raise ValueError("restarts, max_iter, and patience must be positive")
        object.__setattr__(
            self, "learning_rate", _validate_positive("learning_rate", self.learning_rate)
        )
        object.__setattr__(self, "tol", _validate_positive("tol", self.tol))
