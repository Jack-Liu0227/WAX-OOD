"""Cluster-aware statistical inference for the two-axis severity (Rx/Ry) analysis.

The formal two-axis claim pools ``log Rx`` and ``log Ry`` across the 80 non-RandCV
split-level environments.  Those environments are *clustered within 8 tasks* (each
task contributes the same 10 OOD environments), so treating the 80 rows as
independent observations overstates precision.  This module provides the
cluster-valid counterparts used to audit and strengthen the manuscript's
statistical wording:

* ``task_cluster_bootstrap`` resamples whole tasks (with replacement) and pools
  all of their environments, so the resulting percentile interval reflects
  between-task uncertainty rather than within-task over-counting.
* ``within_task_permutation`` permutes the alignment of ``log Ry`` within each
  task and recomputes the pooled statistic, giving a permutation p-value for the
  pooled association conditional on the observed task structure.
* ``task_aggregate_correlation`` collapses each task to its mean ``(log Rx,
  log Ry)`` pair and reports the between-task (n = 8) correlation, the
  scientifically appropriate descriptive unit for the "two axes are independent"
  claim.
* ``power_to_exclude`` converts the observed effect and its cluster CI into an
  explicit statement of which effect sizes can be ruled out given the small
  number of task clusters (power / excludable-effect analysis).

Deterministic seed handling and a fixed number of replicates keep every call
reproducible.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


TASK_ORDER: tuple[str, ...] = (
    "al_uts",
    "hea_el",
    "hea_uts",
    "matbench_steel_ys",
    "steel_el",
    "steel_uts",
    "ti_el",
    "ti_uts",
)

TASK_MAP: dict[str, str] = {
    "Al-UTS": "al_uts",
    "HEA-El": "hea_el",
    "HEA-UTS": "hea_uts",
    "Matbench Steel-YS": "matbench_steel_ys",
    "Steel-El": "steel_el",
    "Steel-UTS": "steel_uts",
    "Ti-El": "ti_el",
    "Ti-UTS": "ti_uts",
}

BASELINE_STRATEGY = "random_cv"


@dataclass(frozen=True, slots=True)
class BootstrapResult:
    observed: float
    replicate_values: np.ndarray
    ci_low: float
    ci_high: float

    @property
    def ci(self) -> tuple[float, float]:
        return (self.ci_low, self.ci_high)


@dataclass(frozen=True, slots=True)
class PermutationResult:
    observed: float
    p_value: float
    permuted_values: np.ndarray
    direction: str

    @property
    def two_sided_p(self) -> float:
        abs_observed = abs(self.observed)
        return float(
            (np.count_nonzero(np.abs(self.permuted_values) >= abs_observed) + 1.0)
            / (len(self.permuted_values) + 1.0)
        )


@dataclass(frozen=True, slots=True)
class PowerSummary:
    effective_units: int
    minimum_detectable_abs_rho: float
    excludable_range: tuple[float, float]
    power_curve: pd.DataFrame


def _require_columns(frame: pd.DataFrame, columns: Sequence[str], label: str) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{label} is missing columns: {missing}")


def _validate_frame(frame: pd.DataFrame, label: str) -> None:
    _require_columns(
        frame,
        ("task_id", "base_strategy", "fold_label", "log_Rx", "log_Ry"),
        label,
    )
    if frame["task_id"].isna().any():
        raise ValueError(f"{label} contains missing task_id")
    tasks = set(frame["task_id"].unique())
    if not tasks.issubset(set(TASK_ORDER)) or len(tasks) != len(TASK_ORDER):
        raise ValueError(f"{label} must cover exactly the {len(TASK_ORDER)} formal tasks")


def load_environments(severity_csv: str | pd.DataFrame) -> pd.DataFrame:
    """Return the 80 non-RandCV split-level environments with log Rx / log Ry.

    Accepts either a path to ``yx_split_distances.csv`` or an already-loaded
    frame.  The returned frame has one row per non-RandCV (task, strategy, fold)
    environment and carries the ``base_strategy``, ``fold_label``, ``Rx``,
    ``Ry``, ``log_Rx`` and ``log_Ry`` columns used by the two-axis analysis.
    """

    raw = (
        pd.read_csv(severity_csv)
        if isinstance(severity_csv, (str, os.PathLike))
        else severity_csv.copy()
    )
    required = {"task_id", "strategy", "fold", "space", "split_w", "test_n", "status"}
    missing = required.difference(raw.columns)
    if missing:
        raise ValueError(f"severity table is missing columns: {sorted(missing)}")
    raw = raw[raw["task_id"].isin(TASK_MAP) & raw["status"].astype(str).eq("ok")].copy()
    raw["task_id"] = raw["task_id"].map(TASK_MAP)
    raw["base_strategy"] = raw["strategy"].replace({"random_cv_baseline": BASELINE_STRATEGY})
    raw["split_w"] = pd.to_numeric(raw["split_w"], errors="coerce")
    raw["test_n"] = pd.to_numeric(raw["test_n"], errors="coerce")
    if raw["split_w"].isna().any() or raw["test_n"].isna().any() or raw["test_n"].le(0).any():
        raise ValueError("severity table contains invalid split_w or test_n values")

    baseline_records: list[dict[str, object]] = []
    baseline_rows = raw[raw["base_strategy"].eq(BASELINE_STRATEGY)]
    for (task_id, space), group in baseline_rows.groupby(["task_id", "space"], sort=False):
        baseline_records.append(
            {
                "task_id": task_id,
                "space": space,
                "weighted_w": float(
                    np.average(
                        group["split_w"].to_numpy(dtype=float),
                        weights=group["test_n"].to_numpy(dtype=float),
                    )
                ),
            }
        )
    baseline = (
        pd.DataFrame.from_records(baseline_records)
        .pivot(index="task_id", columns="space", values="weighted_w")
        .rename(columns={"X-space": "Wx_random", "Y-space": "Wy_random"})
    )
    environment = (
        raw.pivot_table(
            index=["task_id", "base_strategy", "fold"],
            columns="space",
            values="split_w",
            aggfunc="first",
        )
        .reset_index()
        .rename(columns={"fold": "fold_label", "X-space": "Wx", "Y-space": "Wy"})
    )
    if environment[["Wx", "Wy"]].isna().any().any():
        raise ValueError("one or more environments are missing Wx or Wy")
    environment = environment.join(baseline, on="task_id")
    environment["Rx"] = environment["Wx"] / environment["Wx_random"]
    environment["Ry"] = environment["Wy"] / environment["Wy_random"]
    environment["log_Rx"] = np.log(environment["Rx"])
    environment["log_Ry"] = np.log(environment["Ry"])
    environment = environment[~environment["base_strategy"].eq(BASELINE_STRATEGY)].copy()
    if len(environment) != 80 or environment["task_id"].nunique() != 8:
        raise ValueError(
            f"expected 80 non-RandCV environments across 8 tasks, found "
            f"{len(environment)} across {environment['task_id'].nunique()} tasks"
        )
    _validate_frame(environment, "non-RandCV environments")
    return environment.reset_index(drop=True)


def _task_blocks(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {task: group for task, group in frame.groupby("task_id", sort=False)}


def _pooled_statistic(frame: pd.DataFrame, kind: str) -> float:
    x = frame["log_Rx"].to_numpy(dtype=float)
    y = frame["log_Ry"].to_numpy(dtype=float)
    if kind == "spearman":
        return float(spearmanr(x, y).statistic)
    return float(pearsonr(x, y).statistic)


def task_cluster_bootstrap(
    frame: pd.DataFrame,
    replicates: int,
    seed: int,
    kind: str = "spearman",
) -> BootstrapResult:
    """Resample whole tasks (clusters) with replacement and pool their rows.

    The observed pooled statistic is recomputed on each resample that draws
    ``n_tasks`` tasks with replacement and keeps every environment belonging to
    the drawn tasks.  The 2.5/97.5 percentiles therefore reflect between-task
    uncertainty and do not treat the 80 environments as independent.
    """

    blocks = _task_blocks(frame)
    task_ids = list(blocks)
    rng = np.random.default_rng(seed)
    observed = _pooled_statistic(frame, kind)
    values = np.empty(replicates, dtype=float)
    for index in range(replicates):
        sampled = rng.choice(task_ids, size=len(task_ids), replace=True)
        pooled = pd.concat([blocks[task] for task in sampled], ignore_index=True)
        values[index] = _pooled_statistic(pooled, kind)
    values = values[np.isfinite(values)]
    if not values.size:
        raise ValueError("task-cluster bootstrap produced no finite statistics")
    return BootstrapResult(
        observed=observed,
        replicate_values=values,
        ci_low=float(np.quantile(values, 0.025)),
        ci_high=float(np.quantile(values, 0.975)),
    )


def within_task_permutation(
    frame: pd.DataFrame,
    permutations: int,
    seed: int,
    kind: str = "spearman",
) -> PermutationResult:
    """Permute the log Ry alignment inside each task and recompute the pooled stat.

    A significant p-value means the observed pooled association is stronger than
    would be expected from the within-task alignments alone; it does not by
    itself establish an across-task trend.  Used together with the task-cluster
    CI this distinguishes within-task coupling from a genuine task-level
    relationship.
    """

    blocks = _task_blocks(frame)
    task_ids = list(blocks)
    rng = np.random.default_rng(seed)
    observed = _pooled_statistic(frame, kind)
    permuted = np.empty(permutations, dtype=float)
    for index in range(permutations):
        pieces = []
        for task in task_ids:
            block = blocks[task].copy()
            shuffled = rng.permutation(len(block))
            block["log_Ry"] = block["log_Ry"].to_numpy(dtype=float)[shuffled]
            pieces.append(block)
        pooled = pd.concat(pieces, ignore_index=True)
        permuted[index] = _pooled_statistic(pooled, kind)
    permuted = permuted[np.isfinite(permuted)]
    direction = "negative" if observed < 0 else "positive"
    p_value = (np.count_nonzero(permuted >= observed) + 1.0) / (len(permuted) + 1.0)
    return PermutationResult(
        observed=observed,
        p_value=float(p_value),
        permuted_values=permuted,
        direction=direction,
    )


def task_aggregate_correlation(
    frame: pd.DataFrame,
    kind: str = "spearman",
) -> tuple[float, float, int]:
    """Collapse to one (mean log Rx, mean log Ry) pair per task and correlate.

    This is the between-task descriptive correlation with the task (n = 8) as
    the unit.  ``(rho, p, n_tasks)`` is returned.
    """

    aggregated = (
        frame.groupby("task_id", sort=False)
        .agg(log_Rx=("log_Rx", "mean"), log_Ry=("log_Ry", "mean"))
        .reindex(TASK_ORDER)
        .dropna()
    )
    x = aggregated["log_Rx"].to_numpy(dtype=float)
    y = aggregated["log_Ry"].to_numpy(dtype=float)
    if kind == "spearman":
        result = spearmanr(x, y)
    else:
        result = pearsonr(x, y)
    return float(result.statistic), float(result.pvalue), int(len(aggregated))


def task_aggregate_bootstrap(
    frame: pd.DataFrame,
    replicates: int,
    seed: int,
    kind: str = "spearman",
) -> BootstrapResult:
    """Bootstrap the between-task correlation by resampling the 8 task means."""

    aggregated = (
        frame.groupby("task_id", sort=False)
        .agg(log_Rx=("log_Rx", "mean"), log_Ry=("log_Ry", "mean"))
        .reindex(TASK_ORDER)
        .dropna()
    )
    observed = _pooled_statistic(aggregated, kind)
    rng = np.random.default_rng(seed)
    values = np.empty(replicates, dtype=float)
    for index in range(replicates):
        sampled = aggregated.sample(n=len(aggregated), replace=True, random_state=rng)
        values[index] = _pooled_statistic(sampled, kind)
    values = values[np.isfinite(values)]
    return BootstrapResult(
        observed=observed,
        replicate_values=values,
        ci_low=float(np.quantile(values, 0.025)),
        ci_high=float(np.quantile(values, 0.975)),
    )


def _power_curve(
    effective_units: int,
    effect_grid: np.ndarray,
    replicates: int,
    seed: int,
) -> pd.DataFrame:
    """Empirical detection power for two-sided alpha=0.05 bivariate Spearman.

    For each candidate population correlation on the grid we simulate paired
    Gaussian data with that correlation, sample ``effective_units`` task-level
    observations, and record the fraction of replicates whose empirical
    Spearman is significant at the 5% two-sided level.
    """

    rng = np.random.default_rng(seed)
    n = int(effective_units)
    z = 1.959964  # two-sided alpha=0.05
    records = []
    for rho in effect_grid:
        target = float(rho)
        detected = 0
        for _ in range(replicates):
            z1 = rng.standard_normal(n)
            z2 = target * z1 + np.sqrt(max(0.0, 1.0 - target**2)) * rng.standard_normal(n)
            r, _ = spearmanr(z1, z2)
            t = abs(float(r)) * np.sqrt((n - 2) / max(1.0, 1.0 - float(r) ** 2))
            if abs(t) > z:
                detected += 1
        records.append(
            {"effect_size": float(rho), "power": detected / max(1, replicates)}
        )
    return pd.DataFrame.from_records(records)


def power_to_exclude(
    effective_units: int,
    *,
    replicates: int = 1000,
    seed: int = 42,
    target_power: float = 0.8,
    grid_step: float = 0.05,
) -> PowerSummary:
    """Return the smallest |rho| detectable and the excludable range.

    ``effective_units`` is the number of independent clusters (the 8 tasks, or
    the 48 task-protocol aggregates for a protocol-level analysis).  The power
    curve is a Monte-Carlo two-sided 5% Spearman power function; the reported
    ``minimum_detectable_abs_rho`` is the first grid point whose power reaches
    ``target_power``.  ``excludable_range`` is the half-interval of effect sizes
    that can be rejected around zero at the nominal level given that only
    effects above the detection threshold are individually distinguishable from
    zero.
    """

    if effective_units < 3:
        raise ValueError("effective_units must be at least 3 for a correlation")
    grid = np.round(np.arange(grid_step, 1.0, grid_step), 6)
    curve = _power_curve(effective_units, grid, replicates, seed)
    reached = curve[curve["power"].ge(target_power)]
    minimum = float(reached["effect_size"].min()) if len(reached) else float("nan")
    return PowerSummary(
        effective_units=int(effective_units),
        minimum_detectable_abs_rho=minimum,
        excludable_range=(0.0, float(minimum)) if np.isfinite(minimum) else (0.0, 1.0),
        power_curve=curve,
    )
