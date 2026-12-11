"""Uncertainty quantification via self-consistency sampling dispersion."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def compute_sampling_distribution(
    predictions_list: Sequence[dict[str, float | None]],
    target_columns: Sequence[str],
) -> tuple[dict[str, float], dict[str, float | None]]:
    """Compute mean and standard deviation across repeated generation samples."""
    means: dict[str, float] = {}
    stds: dict[str, float | None] = {}

    for col in target_columns:
        valid_vals = [
            pred[col]
            for pred in predictions_list
            if col in pred and pred[col] is not None and np.isfinite(pred[col])
        ]
        if not valid_vals:
            means[col] = np.nan
            stds[col] = None
        elif len(valid_vals) == 1:
            means[col] = float(valid_vals[0])
            stds[col] = None
        else:
            arr = np.asarray(valid_vals, dtype=float)
            means[col] = float(np.mean(arr))
            stds[col] = float(np.std(arr, ddof=1))

    return means, stds
