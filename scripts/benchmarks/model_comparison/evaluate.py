"""Metric aggregation and paired statistical comparisons for model comparison."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import t as student_t


def compute_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_train_std: float
) -> dict[str, float]:
    """Compute MAE, RMSE, NRMSE (scaled by training target std), and R²."""
    target = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    residual = target - pred
    rmse = float(np.sqrt(np.mean(residual**2)))
    mae = float(np.mean(np.abs(residual)))
    denom = float(np.sum((target - np.mean(target)) ** 2))
    scale = y_train_std if np.isfinite(y_train_std) and y_train_std > 0 else 1.0
    return {
        "mae": mae,
        "rmse": rmse,
        "nrmse": rmse / scale,
        "r2": float(1.0 - np.sum(residual**2) / denom) if denom > 0 else float("nan"),
    }


def summarize_metrics(raw_metrics: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-seed metrics by task, split, and model."""
    if raw_metrics.empty:
        return pd.DataFrame()
    return (
        raw_metrics.groupby(
            ["task_id", "evaluation_split", "model_id", "model_family"], sort=False
        )
        .agg(
            n_seeds=("seed", "nunique"),
            n_test_mean=("n_test", "mean"),
            mae_mean=("mae", "mean"),
            mae_std=("mae", "std"),
            rmse_mean=("rmse", "mean"),
            rmse_std=("rmse", "std"),
            nrmse_mean=("nrmse", "mean"),
            nrmse_std=("nrmse", "std"),
            r2_mean=("r2", "mean"),
            r2_std=("r2", "std"),
            fit_seconds_mean=("fit_seconds", "mean"),
        )
        .reset_index()
    )


def paired_comparisons(
    raw_metrics: pd.DataFrame,
    *,
    candidates: tuple[str, ...],
) -> pd.DataFrame:
    """Compare each candidate against every available baseline on shared task/split/seed."""
    if raw_metrics.empty:
        return pd.DataFrame()
    records: list[dict[str, Any]] = []
    for (task_id, split_name), group in raw_metrics.groupby(
        ["task_id", "evaluation_split"], sort=False
    ):
        pivoted = group.pivot(index="seed", columns="model_id", values=["mae", "rmse", "nrmse"])
        available_models = list(pivoted["mae"].columns)
        for cand in candidates:
            if cand not in available_models:
                continue
            for ref in available_models:
                if ref == cand:
                    continue
                valid_seeds = pivoted["mae"][[cand, ref]].dropna().index
                if len(valid_seeds) == 0:
                    continue
                row: dict[str, Any] = {
                    "task_id": task_id,
                    "evaluation_split": split_name,
                    "candidate_model": cand,
                    "reference_model": ref,
                    "n_seeds": len(valid_seeds),
                }
                for metric in ("mae", "rmse", "nrmse"):
                    delta = (
                        pivoted[metric].loc[valid_seeds, cand]
                        - pivoted[metric].loc[valid_seeds, ref]
                    )
                    half_width = (
                        float(
                            student_t.ppf(0.975, len(delta) - 1)
                            * delta.std(ddof=1)
                            / np.sqrt(len(delta))
                        )
                        if len(delta) > 1
                        else float("nan")
                    )
                    row[f"{metric}_delta_mean"] = float(delta.mean())
                    row[f"{metric}_delta_ci95_low"] = float(delta.mean() - half_width)
                    row[f"{metric}_delta_ci95_high"] = float(delta.mean() + half_width)
                    row[f"{metric}_wins"] = int((delta < 0).sum())
                records.append(row)
    return pd.DataFrame.from_records(records)


def summarize_across_tasks(summary: pd.DataFrame) -> pd.DataFrame:
    """Compute cross-task mean NRMSE and R² per split and model."""
    if summary.empty:
        return pd.DataFrame()
    return (
        summary.groupby(["evaluation_split", "model_id", "model_family"], sort=False)
        .agg(
            n_tasks=("task_id", "nunique"),
            nrmse_mean=("nrmse_mean", "mean"),
            nrmse_std_across_tasks=("nrmse_mean", "std"),
            r2_mean=("r2_mean", "mean"),
            fit_seconds_mean=("fit_seconds_mean", "mean"),
        )
        .reset_index()
    )
