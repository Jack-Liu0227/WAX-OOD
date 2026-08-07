"""Fold aggregation and RandCV normalization for three-space severity maps."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import BASELINE_METHOD, EXCLUDED_TASKS, method_rank, task_rank
from .distances import weighted_fold_mean

SPLIT_COLUMNS: tuple[str, ...] = (
    "task_key",
    "task_id",
    "alloy",
    "dataset",
    "target",
    "strategy",
    "method_short",
    "fold",
    "space",
    "split_w",
    "train_n",
    "test_n",
    "dimension",
    "representation_id",
    "representation_kind",
    "embedding_model",
    "status",
    "error",
)

SUMMARY_COLUMNS: tuple[str, ...] = (
    "task_key",
    "task_id",
    "alloy",
    "dataset",
    "target",
    "method_short",
    "representation_id",
    "representation_kind",
    "embedding_model",
    "Wy",
    "Wx",
    "Wz",
    "Wy_random",
    "Wx_random",
    "Wz_random",
    "Ry",
    "Rx",
    "Rz",
    "n_folds_y",
    "n_folds_x",
    "n_folds_z",
    "test_n_y",
    "test_n_x",
    "test_n_z",
)

_GROUP_KEYS: tuple[str, ...] = (
    "task_key",
    "task_id",
    "alloy",
    "dataset",
    "target",
    "method_short",
    "representation_id",
    "representation_kind",
    "embedding_model",
)


def _require_columns(frame: pd.DataFrame, columns: tuple[str, ...], label: str) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{label} is missing columns: {missing}")


def aggregate_folds(split_table: pd.DataFrame) -> pd.DataFrame:
    """Collapse per-fold split distances into one test-size-weighted W per space."""

    split_table = split_table.copy()
    defaults = {
        "representation_id": "native",
        "representation_kind": "native",
        # Keep legacy split tables groupable.  ``pd.NA`` in a pivot index is
        # silently dropped by pandas, which made pre-representation manifests
        # disappear from the summary.  A stable sentinel preserves the old
        # semantics while still distinguishing an explicitly configured model.
        "embedding_model": "none",
        "status": "ok",
        "error": None,
    }
    for column, value in defaults.items():
        if column not in split_table.columns:
            split_table[column] = value
    # Newer manifests may serialize an omitted model as null/empty.  Normalize
    # it before groupby/pivot so legacy and new rows use the same key.
    split_table["embedding_model"] = (
        split_table["embedding_model"]
        .astype("string")
        .fillna("none")
        .replace("", "none")
        .astype(object)
    )
    _require_columns(split_table, SPLIT_COLUMNS, "split table")
    if split_table.empty:
        return pd.DataFrame(columns=[*_GROUP_KEYS, "space", "split_w_mean", "n_folds", "test_n"])

    work = split_table[split_table["status"].astype(str).eq("ok")].copy()
    work["split_w"] = pd.to_numeric(work["split_w"], errors="coerce")
    work["test_n"] = pd.to_numeric(work["test_n"], errors="coerce")
    work = work[work["split_w"].notna() & work["test_n"].gt(0)].copy()
    if work.empty:
        return pd.DataFrame(columns=[*_GROUP_KEYS, "space", "split_w_mean", "n_folds", "test_n"])

    records: list[dict[str, object]] = []
    for keys, group in work.groupby([*_GROUP_KEYS, "space"], dropna=False, sort=False):
        records.append(
            {
                **dict(zip([*_GROUP_KEYS, "space"], keys)),
                "split_w_mean": weighted_fold_mean(group["split_w"], group["test_n"]),
                "n_folds": int(group["fold"].nunique()),
                "test_n": int(group["test_n"].sum()),
            }
        )
    return pd.DataFrame.from_records(records)


def build_severity_summary(split_table: pd.DataFrame) -> pd.DataFrame:
    """Pivot distances and divide each available space by its RandCV baseline."""

    folded = aggregate_folds(split_table)
    if folded.empty:
        return pd.DataFrame(columns=SUMMARY_COLUMNS)

    pivot = folded.pivot_table(
        index=list(_GROUP_KEYS),
        columns="space",
        values=["split_w_mean", "n_folds", "test_n"],
        aggfunc="first",
    )
    pivot.columns = [f"{metric}__{space}" for metric, space in pivot.columns]
    result = pivot.reset_index().rename(
        columns={
            "split_w_mean__Y-space": "Wy",
            "split_w_mean__X-space": "Wx",
            "split_w_mean__Z-space": "Wz",
            "n_folds__Y-space": "n_folds_y",
            "n_folds__X-space": "n_folds_x",
            "n_folds__Z-space": "n_folds_z",
            "test_n__Y-space": "test_n_y",
            "test_n__X-space": "test_n_x",
            "test_n__Z-space": "test_n_z",
        }
    )
    z_available = "Wz" in result.columns
    for column in (
        "Wy",
        "Wx",
        "Wz",
        "n_folds_y",
        "n_folds_x",
        "n_folds_z",
        "test_n_y",
        "test_n_x",
        "test_n_z",
    ):
        if column not in result.columns:
            result[column] = np.nan
    result = result[result["Wy"].notna() & result["Wx"].notna()].copy()
    if z_available:
        result = result[result["Wz"].notna()].copy()
    if result.empty:
        return pd.DataFrame(columns=SUMMARY_COLUMNS)

    baseline_keys = [
        "task_key",
        "representation_id",
        "representation_kind",
        "embedding_model",
    ]
    baseline = (
        result[result["method_short"].eq(BASELINE_METHOD)][[*baseline_keys, "Wy", "Wx", "Wz"]]
        .rename(columns={"Wy": "Wy_random", "Wx": "Wx_random", "Wz": "Wz_random"})
        .drop_duplicates(baseline_keys, keep="first")
    )
    result = result.merge(baseline, on=baseline_keys, how="left")
    valid = result["Wy_random"].gt(0) & result["Wx_random"].gt(0)
    if z_available:
        valid &= result["Wz_random"].gt(0)
    dropped = result[~valid]
    if not dropped.empty:
        missing = sorted(dropped["task_id"].astype(str).unique())
        raise ValueError(f"tasks without a positive {BASELINE_METHOD} baseline: {missing}")

    result["Ry"] = result["Wy"] / result["Wy_random"]
    result["Rx"] = result["Wx"] / result["Wx_random"]
    result["Rz"] = result["Wz"] / result["Wz_random"]
    for column in (
        "n_folds_y",
        "n_folds_x",
        "n_folds_z",
        "test_n_y",
        "test_n_x",
        "test_n_z",
    ):
        result[column] = pd.to_numeric(result[column], errors="coerce").fillna(0).astype(int)
    return order_rows(result[list(SUMMARY_COLUMNS)])


def order_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Sort by the figure's task order, then protocol order."""

    if frame.empty:
        return frame.reset_index(drop=True)
    work = frame.copy()
    work["_task_rank"] = work["task_id"].map(task_rank)
    work["_method_rank"] = work["method_short"].map(method_rank)
    work = work.sort_values(
        ["_task_rank", "task_id", "_method_rank", "method_short"], kind="stable"
    )
    return work.drop(columns=["_task_rank", "_method_rank"]).reset_index(drop=True)


def plottable_summary(summary: pd.DataFrame) -> pd.DataFrame:
    """Drop excluded tasks and non-positive ratios, then apply the figure order."""

    if summary.empty:
        return summary.copy()
    _require_columns(summary, ("task_id", "method_short", "Ry", "Rx"), "severity summary")
    work = summary[~summary["task_id"].astype(str).isin(EXCLUDED_TASKS)].copy()
    work["Ry"] = pd.to_numeric(work["Ry"], errors="coerce")
    work["Rx"] = pd.to_numeric(work["Rx"], errors="coerce")
    work = work[work["Ry"].gt(0) & work["Rx"].gt(0)].copy()
    return order_rows(work)


def plottable_yz_summary(summary: pd.DataFrame) -> pd.DataFrame:
    """Return formal rows with positive Y/Z severity ratios."""

    if summary.empty:
        return summary.copy()
    _require_columns(summary, ("task_id", "method_short", "Ry", "Rz"), "severity summary")
    work = summary[~summary["task_id"].astype(str).isin(EXCLUDED_TASKS)].copy()
    work["Ry"] = pd.to_numeric(work["Ry"], errors="coerce")
    work["Rz"] = pd.to_numeric(work["Rz"], errors="coerce")
    work = work[work["Ry"].gt(0) & work["Rz"].gt(0)].copy()
    return order_rows(work)
