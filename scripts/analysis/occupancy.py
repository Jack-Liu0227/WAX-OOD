from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import hypergeom

Q_VALUES = [index / 100 for index in range(50, 96)]
Q80 = 0.8
WEIGHTINGS = ("weighted", "unweighted")
RESULT_COLUMNS = (
    "q",
    "threshold_x",
    "threshold_y",
    "n_total",
    "n_high_x",
    "n_high_y",
    "high_fraction_x",
    "high_fraction_y",
    "observed_count",
    "expected_count_independent",
    "expected_count_nominal",
    "observed_fraction",
    "expected_fraction_independent",
    "expected_fraction_nominal",
    "observed_minus_expected",
    "occupancy_ratio",
    "relative_emptiness_candidate",
    "independence_null_lower95",
    "independence_null_upper95",
    "weighting",
)


def validate_columns(frame: pd.DataFrame, required: Iterable[str], path: Path) -> None:
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")


def validate_finite_numeric(frame: pd.DataFrame, columns: Iterable[str], path: Path) -> None:
    for column in columns:
        values = pd.to_numeric(frame[column], errors="coerce")
        if not np.isfinite(values.to_numpy(dtype=float)).all():
            raise ValueError(
                f"{path} contains missing, non-numeric, or non-finite values in {column}"
            )
        frame[column] = values.astype(float)


def build_row_weights(
    frame: pd.DataFrame, group_columns: Sequence[str], weighting: str
) -> tuple[np.ndarray, np.ndarray]:
    """Return row weights and cell sizes on a total-weight=n_total scale."""
    if weighting not in WEIGHTINGS:
        raise ValueError(f"unknown weighting: {weighting}")
    n_total = len(frame)
    if n_total == 0:
        raise ValueError("Cannot assign weights to an empty table")
    if weighting == "unweighted":
        return (np.ones(n_total, dtype=float), np.ones(n_total, dtype=int))
    if not group_columns:
        raise ValueError("weighted analysis requires task and protocol group columns")
    validate_columns(frame, group_columns, Path("included_data"))
    grouped = frame.groupby(list(group_columns), observed=True, sort=False, dropna=False)
    cell_sizes = grouped["Rx"].transform("size").to_numpy(dtype=int)
    n_cells = int(grouped.ngroups)
    if n_cells == 0 or (cell_sizes <= 0).any():
        raise ValueError("task x protocol cells must be non-empty")
    weights = n_total / (n_cells * cell_sizes.astype(float))
    if not np.isclose(weights.sum(), n_total, rtol=0, atol=1e-10):
        raise ValueError("weighted row weights do not sum to n_total")
    return (weights, cell_sizes)


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Weighted empirical-CDF linear interpolation using observation midpoints."""
    if not 0 <= q <= 1:
        raise ValueError(f"quantile must be in [0, 1], got {q}")
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if values.ndim != 1 or weights.ndim != 1 or values.size != weights.size:
        raise ValueError("values and weights must be one-dimensional and equally sized")
    if values.size == 0 or not np.isfinite(values).all() or (not np.isfinite(weights).all()):
        raise ValueError("weighted quantile inputs must be finite and non-empty")
    if (weights <= 0).any():
        raise ValueError("weighted quantile weights must be positive")
    order = np.argsort(values, kind="mergesort")
    ordered_values = values[order]
    ordered_weights = weights[order]
    positions = np.cumsum(ordered_weights) - 0.5 * ordered_weights
    return float(
        np.interp(
            q * ordered_weights.sum(),
            positions,
            ordered_values,
            left=ordered_values[0],
            right=ordered_values[-1],
        )
    )


def _weighted_independence_limits(
    rx: np.ndarray,
    ry: np.ndarray,
    weights: np.ndarray,
    q_values: Sequence[float],
    *,
    bootstrap_replicates: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Bootstrap joint counts from independent weighted empirical marginals."""
    if bootstrap_replicates < 100:
        raise ValueError("weighted bootstrap requires at least 100 replicates")
    probabilities = weights / weights.sum()
    rng = np.random.default_rng(seed)
    sample_x = rng.choice(rx, size=(bootstrap_replicates, rx.size), replace=True, p=probabilities)
    sample_y = rng.choice(ry, size=(bootstrap_replicates, ry.size), replace=True, p=probabilities)
    lower = np.empty(len(q_values), dtype=float)
    upper = np.empty(len(q_values), dtype=float)
    for index, q in enumerate(q_values):
        threshold_x = np.quantile(sample_x, q, axis=1, method="linear")
        threshold_y = np.quantile(sample_y, q, axis=1, method="linear")
        joint_counts = np.logical_and(
            sample_x > threshold_x[:, None], sample_y > threshold_y[:, None]
        ).sum(axis=1)
        lower[index], upper[index] = np.quantile(
            joint_counts.astype(float), [0.025, 0.975], method="linear"
        )
    return (lower, upper)


def compute_occupancy_sweep(
    included_data: pd.DataFrame,
    q_values: Sequence[float] = Q_VALUES,
    *,
    weighting: str = "unweighted",
    group_columns: Sequence[str] = (),
    bootstrap_replicates: int = 2000,
    seed: int = 42,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute one occupancy sweep and return results plus q=0.80 audit arrays."""
    validate_columns(included_data, ("Rx", "Ry"), Path("included_data"))
    if len(included_data) == 0:
        raise ValueError("Cannot compute occupancy for an empty table")
    rx = included_data["Rx"].to_numpy(dtype=float)
    ry = included_data["Ry"].to_numpy(dtype=float)
    n_total = len(included_data)
    weights, _ = build_row_weights(included_data, group_columns, weighting)
    q_values = tuple(float(q) for q in q_values)
    if not q_values or any(q < 0 or q > 1 for q in q_values):
        raise ValueError("q_values must be a non-empty sequence in [0, 1]")
    bootstrap_lower: np.ndarray | None = None
    bootstrap_upper: np.ndarray | None = None
    if weighting == "weighted":
        bootstrap_lower, bootstrap_upper = _weighted_independence_limits(
            rx, ry, weights, q_values, bootstrap_replicates=bootstrap_replicates, seed=seed
        )
    rows: list[dict[str, float | int | str]] = []
    q80_high_x = np.zeros(n_total, dtype=bool)
    q80_high_y = np.zeros(n_total, dtype=bool)
    for index, q in enumerate(q_values):
        if weighting == "weighted":
            threshold_x = weighted_quantile(rx, weights, q)
            threshold_y = weighted_quantile(ry, weights, q)
        else:
            threshold_x = float(np.quantile(rx, q, method="linear"))
            threshold_y = float(np.quantile(ry, q, method="linear"))
        high_x = rx > threshold_x
        high_y = ry > threshold_y
        high_joint = np.logical_and(high_x, high_y)
        n_high_x = float(np.dot(weights, high_x))
        n_high_y = float(np.dot(weights, high_y))
        observed_count = float(np.dot(weights, high_joint))
        expected_count = n_high_x * n_high_y / n_total
        nominal_expected = n_total * (1.0 - q) ** 2
        ratio = observed_count / expected_count if expected_count > 0 else float("nan")
        if weighting == "weighted":
            assert bootstrap_lower is not None and bootstrap_upper is not None
            lower95 = float(bootstrap_lower[index])
            upper95 = float(bootstrap_upper[index])
        else:
            lower95, upper95 = hypergeom.ppf(
                [0.025, 0.975], M=n_total, n=int(n_high_y), N=int(n_high_x)
            )
        rows.append(
            {
                "q": q,
                "threshold_x": threshold_x,
                "threshold_y": threshold_y,
                "n_total": n_total,
                "n_high_x": n_high_x,
                "n_high_y": n_high_y,
                "high_fraction_x": n_high_x / n_total,
                "high_fraction_y": n_high_y / n_total,
                "observed_count": observed_count,
                "expected_count_independent": expected_count,
                "expected_count_nominal": nominal_expected,
                "observed_fraction": observed_count / n_total,
                "expected_fraction_independent": expected_count / n_total,
                "expected_fraction_nominal": nominal_expected / n_total,
                "observed_minus_expected": observed_count - expected_count,
                "occupancy_ratio": ratio,
                "relative_emptiness_candidate": 1.0 - ratio,
                "independence_null_lower95": lower95,
                "independence_null_upper95": upper95,
                "weighting": weighting,
            }
        )
        if np.isclose(q, Q80):
            q80_high_x = high_x
            q80_high_y = high_y
    results = pd.DataFrame(rows, columns=RESULT_COLUMNS)
    if (results["observed_count"].diff().dropna() > 1e-10).any():
        raise ValueError("Observed joint-high counts are not monotonic across the q sweep")
    if not any(np.isclose(q, Q80) for q in q_values):
        raise ValueError("The q=0.80 audit point is missing from the q grid")
    return (
        results,
        q80_high_x,
        q80_high_y,
        weights,
        build_row_weights(included_data, group_columns, weighting)[1],
    )


def build_q80_members(
    included_data: pd.DataFrame,
    source_rows: np.ndarray,
    identity_columns: Sequence[str],
    group_columns: Sequence[str],
    q80_result: pd.Series,
    q80_high_x: np.ndarray,
    q80_high_y: np.ndarray,
    weights: np.ndarray,
    cell_sizes: np.ndarray,
    weighting: str,
) -> pd.DataFrame:
    validate_columns(included_data, identity_columns, Path("included_data"))
    if len(source_rows) != len(included_data):
        raise ValueError("source_rows must match included_data")
    audit = {"source_row": np.asarray(source_rows, dtype=int)}
    for column in identity_columns:
        audit[column] = included_data[column].to_numpy()
    audit.update(
        {
            "Rx": included_data["Rx"].to_numpy(float),
            "Ry": included_data["Ry"].to_numpy(float),
            "weighting": weighting,
            "cell_n": cell_sizes.astype(int),
            "row_weight": weights,
            "threshold_x_q80": float(q80_result["threshold_x"]),
            "threshold_y_q80": float(q80_result["threshold_y"]),
            "high_Rx_q80": q80_high_x,
            "high_Ry_q80": q80_high_y,
            "joint_high_q80": q80_high_x & q80_high_y,
        }
    )
    return pd.DataFrame(audit)
