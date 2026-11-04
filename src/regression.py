"""Dataset-agnostic regression and variance-decomposition primitives.

The publication workflows use these functions for their table generation, while
the implementation deliberately knows nothing about a particular dataset or
figure.  Inputs are validated at the module seam so callers get deterministic
failures instead of silently coerced scientific data.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Fit:
    """Least-squares fit with labeled coefficients and fitted values."""

    coefficients: pd.Series
    fitted: np.ndarray
    r2: float
    rank: int


def _require_columns(frame: pd.DataFrame, columns: Sequence[str]) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise KeyError(f"missing required columns: {missing}")


def _numeric(frame: pd.DataFrame, columns: Sequence[str]) -> None:
    _require_columns(frame, columns)
    values = frame[list(columns)].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    if not np.isfinite(values).all():
        raise ValueError(f"columns must contain finite numeric values: {list(columns)}")


def design(
    frame: pd.DataFrame,
    predictors: Sequence[str],
    effects: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Build an intercept, numeric predictors, and optional fixed effects."""

    predictors = tuple(str(column) for column in predictors)
    effects = dict(effects or {})
    _numeric(frame, predictors)
    _require_columns(frame, tuple(effects))
    pieces = [pd.DataFrame({"Intercept": np.ones(len(frame))}, index=frame.index)]
    if predictors:
        pieces.append(frame.loc[:, list(predictors)].astype(float))
    for column, prefix in effects.items():
        if frame[column].isna().any():
            raise ValueError(f"fixed-effect identity contains missing values: {column}")
        pieces.append(pd.get_dummies(frame[column], prefix=prefix, drop_first=True, dtype=float))
    matrix = pd.concat(pieces, axis=1)
    if matrix.columns.duplicated().any():
        duplicated = matrix.columns[matrix.columns.duplicated()].tolist()
        raise ValueError(f"design matrix contains duplicate columns: {duplicated}")
    return matrix


def fit(
    frame: pd.DataFrame,
    response: str,
    predictors: Sequence[str],
    effects: Mapping[str, str] | None = None,
) -> Fit:
    """Fit a deterministic least-squares regression."""

    _numeric(frame, [response])
    matrix = design(frame, predictors, effects)
    x = matrix.to_numpy(float)
    y = frame[response].to_numpy(float)
    total = float(np.sum((y - y.mean()) ** 2))
    if total <= 0.0:
        raise ValueError("regression response must be nonconstant")
    coefficients, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    fitted = x @ coefficients
    r2 = 1.0 - float(np.sum((y - fitted) ** 2)) / total
    return Fit(
        coefficients=pd.Series(coefficients, index=matrix.columns, dtype=float),
        fitted=fitted,
        r2=float(r2),
        rank=int(rank),
    )


def standardize(
    frame: pd.DataFrame,
    fields: Sequence[str],
    *,
    environment: str,
) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    """Standardize environment-level predictors using one value per environment."""

    fields = tuple(str(field) for field in fields)
    _numeric(frame, fields)
    _require_columns(frame, [environment])
    if frame.groupby(environment, dropna=False)[list(fields)].nunique().ne(1).any().any():
        raise ValueError("predictors vary within one environment identity")
    unique = frame.drop_duplicates(environment)
    result = frame.copy()
    scaling: dict[str, dict[str, float]] = {}
    for field in fields:
        mean = float(unique[field].mean())
        sd = float(unique[field].std(ddof=0))
        if sd <= 0.0 or not np.isfinite(sd):
            raise ValueError(f"cannot standardize constant environment predictor: {field}")
        result[f"z_{field}"] = (result[field].astype(float) - mean) / sd
        scaling[field] = {"mean": mean, "population_sd": sd}
    return result, scaling


def cluster_bootstrap(
    frame: pd.DataFrame,
    response: str,
    predictors: Sequence[str],
    effects: Mapping[str, str] | None = None,
    *,
    cluster: str,
    strata: str,
    replicates: int,
    seed: int,
) -> pd.DataFrame:
    """Resample complete clusters within each stratum and refit the model."""

    if int(replicates) <= 0:
        raise ValueError("replicates must be positive")
    _numeric(frame, [response, *predictors])
    _require_columns(frame, [cluster, strata])
    if frame.groupby(cluster, dropna=False)[strata].nunique().gt(1).any():
        raise ValueError("each cluster must belong to exactly one stratum")
    matrix = design(frame, predictors, effects)
    x = matrix.to_numpy(float)
    y = frame[response].to_numpy(float)
    groups = [part[cluster].drop_duplicates().to_numpy() for _, part in frame.groupby(strata, sort=True)]
    indices = {
        key: np.flatnonzero(frame[cluster].eq(key).to_numpy())
        for key in frame[cluster].drop_duplicates()
    }
    rng = np.random.default_rng(int(seed))
    draws: list[np.ndarray] = []
    for _ in range(int(replicates)):
        rows = np.concatenate(
            [indices[key] for group in groups for key in rng.choice(group, len(group), replace=True)]
        )
        draws.append(np.linalg.lstsq(x[rows], y[rows], rcond=None)[0])
    return pd.DataFrame(draws, columns=matrix.columns)


def shapley(
    frame: pd.DataFrame,
    response: str,
    blocks: Mapping[str, Sequence[str]],
    effects: Mapping[str, str] | None = None,
) -> dict[str, float]:
    """Compute exact block-level R² Shapley contributions."""

    names = list(blocks)
    if not names:
        raise ValueError("at least one block is required")
    if len(set(names)) != len(names):
        raise ValueError("block names must be unique")
    scores: dict[frozenset[str], float] = {}
    for size in range(len(names) + 1):
        for subset in itertools.combinations(names, size):
            predictors = [field for name in subset for field in blocks[name]]
            scores[frozenset(subset)] = fit(frame, response, predictors, effects).r2
    shares = {"baseline": scores[frozenset()]}
    for name in names:
        others = [other for other in names if other != name]
        value = 0.0
        for size in range(len(others) + 1):
            weight = math.factorial(size) * math.factorial(len(names) - size - 1)
            weight /= math.factorial(len(names))
            for subset in itertools.combinations(others, size):
                key = frozenset(subset)
                value += weight * (scores[key | {name}] - scores[key])
        shares[name] = float(value)
    shares["residual"] = float(1.0 - scores[frozenset(names)])
    if not np.isclose(sum(shares.values()), 1.0, atol=1e-12):
        raise ValueError("block decomposition does not close to total variance")
    return shares


__all__ = ["Fit", "cluster_bootstrap", "design", "fit", "shapley", "standardize"]
