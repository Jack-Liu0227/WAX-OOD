from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from scripts._shared.contracts import validate_table


def hierarchical_interval(
    group: pd.DataFrame, metric: str, *, rng: np.random.Generator, iterations: int
) -> tuple[float, float, float, int, int]:
    validate_table(
        group, required=["task_id", "repeat_id"], numeric=[metric], keys=["task_id", "repeat_id"]
    )
    task_arrays = [
        part.sort_values("repeat_id", kind="stable")[metric].to_numpy(float)
        for _, part in group.groupby("task_id", sort=True)
    ]
    if not task_arrays or len({len(array) for array in task_arrays}) != 1:
        raise ValueError("Hierarchical bootstrap requires nonempty, balanced task repeats")
    values = np.stack(task_arrays)
    task_count, repeat_count = values.shape
    point = float(values.mean(axis=1).mean())
    task_indices = rng.integers(0, task_count, size=(iterations, task_count))
    repeat_indices = rng.integers(0, repeat_count, size=(iterations, task_count, repeat_count))
    sampled = values[task_indices[:, :, None], repeat_indices]
    low, high = np.quantile(sampled.mean(axis=(1, 2)), [0.025, 0.975])
    return (point, float(low), float(high), task_count, repeat_count)


def training_summary(
    data: pd.DataFrame,
    *,
    failure_axis: str,
    metric: str,
    methods: Sequence[str],
    fractions: Sequence[float],
    labels: Mapping[str, str],
    iterations: int,
    seed: int,
    stream_offset: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(np.random.SeedSequence([seed, stream_offset]))
    rows = []
    for method in methods:
        for fraction in fractions:
            group = data[
                data.display_method.eq(method)
                & data.failure_axis.eq(failure_axis)
                & np.isclose(data.training_fraction, fraction)
            ]
            point, low, high, task_count, repeat_count = hierarchical_interval(
                group, metric, rng=rng, iterations=iterations
            )
            rows.append(
                {
                    "source_method": method,
                    "display_method": labels[method],
                    "failure_axis": failure_axis,
                    "training_fraction": fraction,
                    "task_count": task_count,
                    "repeat_count_per_task": repeat_count,
                    f"mean_{metric}": point,
                    "ci95_low": low,
                    "ci95_high": high,
                    "bootstrap_iterations": iterations,
                    "bootstrap_seed": seed,
                    "bootstrap_stream": stream_offset,
                    "bootstrap_group_index": len(rows),
                }
            )
    return pd.DataFrame(rows)


def task_interval(
    values: np.ndarray, *, rng: np.random.Generator, iterations: int
) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("Task bootstrap requires finite task means")
    draws = rng.choice(values, size=(iterations, len(values)), replace=True).mean(axis=1)
    low, high = np.percentile(draws, [2.5, 97.5])
    return (float(values.mean()), float(low), float(high))


def random_baseline_summary(data: pd.DataFrame, *, iterations: int, seed: int) -> pd.DataFrame:
    """Deduplicate failure-axis rows before bootstrapping repeat-level baseline MAE."""
    run_keys = ["task_id", "display_method", "model", "training_fraction", "repeat_id"]
    validate_table(data, required=run_keys, numeric=["random_cv_mae"])
    if data.groupby(run_keys, dropna=False).random_cv_mae.nunique(dropna=False).gt(1).any():
        raise ValueError("Baseline MAE differs between failure axes for the same evaluation")
    working = data.drop_duplicates(run_keys)
    rng, rows = (np.random.default_rng(seed), [])
    keys = ["task_id", "display_method", "training_fraction"]
    for key, group in working.groupby(keys, dropna=False, sort=True):
        values = group.random_cv_mae.to_numpy(float)
        point, low, high = task_interval(values, rng=rng, iterations=iterations)
        rows.append(
            {
                **dict(zip(keys, key)),
                "repeat_count": len(values),
                "mean_random_cv_mae": point,
                "ci95_low": low,
                "ci95_high": high,
            }
        )
    return pd.DataFrame(rows)
