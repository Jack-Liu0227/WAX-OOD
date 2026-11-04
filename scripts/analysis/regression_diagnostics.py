"""Read-only specification and rank diagnostics for frozen manuscript regressions."""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np
import pandas as pd

CONTROLS = ("task_id", "model_id")
MAIN = ("z_Rx", "z_Ry", "interaction_raw")
BLOCKS = {
    "X": ("z_Rx",),
    "Y": ("z_Ry",),
    "W": ("z_pattern_distance", "z_hhi", "z_top1_share", "z_composition_share"),
    "I": ("interaction_raw",),
}
FULL = tuple(itertools.chain.from_iterable(BLOCKS.values()))


def design(
    frame: pd.DataFrame, predictors: tuple[str, ...], controls: tuple[str, ...]
) -> pd.DataFrame:
    pieces = [pd.DataFrame({"Intercept": np.ones(len(frame))}, index=frame.index)]
    pieces.append(frame[list(predictors)])
    for field in controls:
        pieces.append(pd.get_dummies(frame[field], prefix=field, drop_first=True, dtype=float))
    matrix = pd.concat(pieces, axis=1)
    if not np.isfinite(matrix.to_numpy(dtype=float)).all():
        raise ValueError("Non-finite design input")
    return matrix


def fit(
    frame: pd.DataFrame, predictors: tuple[str, ...], controls: tuple[str, ...] = CONTROLS
) -> tuple[dict[str, Any], np.ndarray]:
    matrix = design(frame, predictors, controls)
    x, y = (matrix.to_numpy(dtype=float), frame.nrmse.to_numpy(dtype=float))
    if not np.isfinite(y).all() or np.var(y) <= 0:
        raise ValueError("The response must be finite and nonconstant")
    beta, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    prediction = x @ beta
    r2 = 1.0 - float(np.sum((y - prediction) ** 2) / np.sum((y - y.mean()) ** 2))
    return (
        {
            "coef": dict(zip(matrix.columns, beta, strict=True)),
            "r2": r2,
            "rank": int(rank),
            "columns": x.shape[1],
        },
        prediction,
    )


def decompose(
    frame: pd.DataFrame,
    blocks: dict[str, tuple[str, ...]] | None = None,
    controls: tuple[str, ...] = CONTROLS,
    *,
    hierarchical: bool = False,
) -> dict[str, float]:
    blocks = BLOCKS if blocks is None else blocks
    names = list(blocks)
    values = {}
    for size in range(len(names) + 1):
        for subset in itertools.combinations(names, size):
            predictors = tuple(itertools.chain.from_iterable(blocks[key] for key in subset))
            if hierarchical and {"X", "Y"}.issubset(subset):
                predictors += ("interaction_raw",)
            values[frozenset(subset)] = fit(frame, predictors, controls)[0]["r2"]
    shares = {}
    for block in names:
        others = [x for x in names if x != block]
        share = 0.0
        for size in range(len(others) + 1):
            weight = math.factorial(size) * math.factorial(len(names) - size - 1)
            weight /= math.factorial(len(names))
            for subset in itertools.combinations(others, size):
                subset = frozenset(subset)
                share += weight * (values[subset | {block}] - values[subset])
        shares[block] = share
    full_r2 = values[frozenset(names)]
    result = {"baseline": values[frozenset()], **shares, "residual": 1 - full_r2}
    np.testing.assert_allclose(sum(result.values()), 1.0, atol=1e-12)
    return {**result, "full_r2": full_r2}


def bootstrap_rank_audit(
    frame: pd.DataFrame, predictors: tuple[str, ...], replicates: int, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    matrix = design(frame, predictors, ("model_id",))
    x, y = (matrix.to_numpy(float), frame.nrmse.to_numpy(float))
    ids = frame.environment_id.drop_duplicates().tolist()
    groups = [np.flatnonzero(frame.environment_id.eq(item).to_numpy()) for item in ids]
    rng = np.random.default_rng(seed)
    records, coefficients = ([], [])
    for replicate in range(replicates):
        selected = rng.choice(len(ids), size=len(ids), replace=True)
        rows = np.concatenate([groups[index] for index in selected])
        beta, _, rank, singular = np.linalg.lstsq(x[rows], y[rows], rcond=None)
        coefficients.append(beta)
        records.append(
            {
                "replicate": replicate,
                "unique_environments": len(set(selected)),
                "rank": int(rank),
                "columns": x.shape[1],
                "condition": float(singular[0] / singular[-1]),
            }
        )
    return (pd.DataFrame(records), pd.DataFrame(coefficients, columns=matrix.columns))
