"""Multi-threshold high-performance definitions and persistence scores."""

from __future__ import annotations

import numpy as np


def stable_top_count(n_samples: int, fraction: float) -> int:
    """Return the documented stable ``round(n * fraction)`` Top-k count."""
    if n_samples < 1:
        raise ValueError("n_samples must be positive")
    if not 0 < fraction < 1:
        raise ValueError("fraction must be in (0, 1)")
    return max(1, int(round(n_samples * fraction)))


def persistence_score(appearances: np.ndarray | list[bool]) -> float:
    values = np.asarray(appearances, dtype=bool)
    if values.size == 0:
        return float("nan")
    return float(values.mean())
