"""Render per-strategy, per-dataset control charts comparing residuals and prediction widths."""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from joblib import delayed
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from PIL import Image
from scipy.stats import norm

from campaign.naming import method_label
from scripts._shared.io import atomic_csv, atomic_json, sha256
from scripts._shared.parallel import DEFAULT_JOBS, add_jobs_argument, run_parallel, validate_jobs

DEFAULT_CAMPAIGN = Path("output/campaign/strategy_comparison")
DEFAULT_OUTPUT = Path("output/campaign/iteration_residual_width")
DEFAULT_LEVEL = 0.9
Z_90 = float(norm.ppf((1.0 + DEFAULT_LEVEL) / 2.0))

SCENARIO_ORDER = ("random", "S1", "S2", "S3")
SCENARIO_TITLES = {
    "random": "Random (ID)",
    "S1": "S1: Target Shift",
    "S2": "S2: Cluster Shift",
    "S3": "S3: Compound Shift",
}
MODEL_LABELS = {
    "catboost_ensemble": "CatBoost",
    "rf": "Random Forest",
}
PREFERRED_POLICIES = (
    "random",
    "greedy",
    "ei",
    "ucb",
    "ei_global",
    "set_ry_grid",
    "set_ry",
    "set_ry_bidir",
    "set_rx",
    "set_rx_fixed",
    "set_sa_bo",
)
REQUIRED_COLUMNS = (
    "task_id",
    "model_id",
    "scenario",
    "case",
    "seed",
    "policy",
    "round",
    "batch_rank",
    "sample_id",
    "actual_y",
    "mu",
    "mu_used",
    "bias_correction",
    "sigma_raw",
    "sigma_used",
    "interval_low",
    "interval_high",
    "interval_width",
    "normalized_interval_width",
    "target_denominator",
    "covered_90",
    "outside_2sigma",
)
OPTIONAL_DTYPE = {"sample_id": str, "task_id": str, "case": str, "policy": str, "model_id": str}


def figure_filename(task_id: str) -> str:
    """Return a portable PNG filename for a task ID."""
    return re.sub(r"[^A-Za-z0-9_-]", "_", task_id) + ".png"


def _ordered_values(present: set[str], preferred: tuple[str, ...]) -> list[str]:
    ordered = [item for item in preferred if item in present]
    extras = sorted(present - set(ordered))
    return [*ordered, *extras]


def _model_label(model_id: str) -> str:
    return MODEL_LABELS.get(model_id, model_id.replace("_", " ").strip().title())


def _scenario_title(scenario: str) -> str:
    return SCENARIO_TITLES.get(scenario, scenario)


def resolve_target_labels(campaign: Path, config_path: Path | None = None) -> dict[str, str]:
    """Read target column names from campaign effective config or explicit matrix config."""
    candidates: list[dict[str, Any]] = []
    if config_path is not None and config_path.is_file():
        candidates.append(yaml.safe_load(config_path.read_text(encoding="utf-8-sig")))
    effective_path = campaign / "effective_config.json"
    if effective_path.is_file():
        candidates.append(json.loads(effective_path.read_text(encoding="utf-8")))

    labels: dict[str, str] = {}
    for cfg in candidates:
        for entry in cfg.get("task_configs", []):
            task_path = Path(entry)
            if not task_path.is_file():
                continue
            task_cfg = yaml.safe_load(task_path.read_text(encoding="utf-8-sig"))
            task_id = task_cfg.get("task_id")
            target = (task_cfg.get("data") or {}).get("target")
            if isinstance(task_id, str) and isinstance(target, str) and target.strip():
                labels.setdefault(task_id, target.strip())
        if labels:
            break
    return labels


def _enrich_selection_chunk(chunk: pd.DataFrame, *, z_raw: float) -> pd.DataFrame:
    """Compute signed residuals and raw/calibrated boundaries relative to raw surrogate mean."""
    enriched = chunk.copy()
    enriched["err_raw"] = enriched["actual_y"] - enriched["mu"]
    enriched["err_used"] = enriched["actual_y"] - enriched["mu_used"]
    enriched["abs_err_raw"] = np.abs(enriched["err_raw"])
    enriched["abs_err_used"] = np.abs(enriched["err_used"])
    enriched["raw_half"] = z_raw * enriched["sigma_raw"]
    enriched["raw_interval_width"] = 2.0 * enriched["raw_half"]
    enriched["raw_low_rel"] = -enriched["raw_half"]
    enriched["raw_high_rel"] = enriched["raw_half"]
    enriched["cal_low_rel"] = enriched["interval_low"] - enriched["mu"]
    enriched["cal_high_rel"] = enriched["interval_high"] - enriched["mu"]
    enriched["raw_covered_90"] = (enriched["abs_err_raw"] <= enriched["raw_half"]).astype(float)
    enriched["covered_90"] = enriched["covered_90"].astype(bool).astype(float)
    enriched["covered_2sigma"] = (~enriched["outside_2sigma"].astype(bool)).astype(float)
    denom = enriched["target_denominator"].astype(float)
    enriched["normalized_err_raw"] = np.where(denom > 0, enriched["err_raw"] / denom, np.nan)
    enriched["normalized_err_used"] = np.where(denom > 0, enriched["err_used"] / denom, np.nan)
    enriched["normalized_abs_err_raw"] = np.where(
        denom > 0, enriched["abs_err_raw"] / denom, np.nan
    )
    enriched["normalized_abs_err_used"] = np.where(
        denom > 0, enriched["abs_err_used"] / denom, np.nan
    )
    enriched["normalized_raw_interval_width"] = np.where(
        denom > 0, enriched["raw_interval_width"] / denom, np.nan
    )
    return enriched


def _stream_run_rounds(
    selections_path: Path,
    *,
    policies: set[str] | None,
    tasks: set[str] | None,
    z_raw: float,
    chunksize: int,
) -> pd.DataFrame:
    """Stream selections.csv into per-(task, model, scenario, case, seed, policy, round) rows."""
    group_cols = ["task_id", "model_id", "scenario", "case", "seed", "policy", "round"]
    metric_cols = [
        "err_raw",
        "err_used",
        "abs_err_raw",
        "abs_err_used",
        "interval_width",
        "raw_interval_width",
        "normalized_err_raw",
        "normalized_err_used",
        "normalized_abs_err_raw",
        "normalized_abs_err_used",
        "normalized_interval_width",
        "normalized_raw_interval_width",
        "raw_covered_90",
        "covered_90",
        "covered_2sigma",
    ]
    partial_frames: list[pd.DataFrame] = []
    for raw_chunk in pd.read_csv(
        selections_path,
        usecols=list(REQUIRED_COLUMNS),
        dtype=OPTIONAL_DTYPE,
        low_memory=False,
        chunksize=chunksize,
    ):
        if policies is not None:
            raw_chunk = raw_chunk.loc[raw_chunk["policy"].isin(policies)]
        if tasks is not None:
            raw_chunk = raw_chunk.loc[raw_chunk["task_id"].isin(tasks)]
        if raw_chunk.empty:
            continue
        chunk = _enrich_selection_chunk(raw_chunk, z_raw=z_raw)
        chunk["_n_obs"] = 1
        sums = chunk.groupby(group_cols, as_index=False, observed=True)[
            ["_n_obs", *metric_cols]
        ].sum()
        partial_frames.append(sums)

    if not partial_frames:
        raise ValueError("No matching selection rows found for the requested campaign filters")

    combined = pd.concat(partial_frames, ignore_index=True)
    aggregated = combined.groupby(group_cols, as_index=False, observed=True)[
        ["_n_obs", *metric_cols]
    ].sum()
    for col in metric_cols:
        aggregated[col] = aggregated[col] / aggregated["_n_obs"]
    return aggregated.rename(columns={"_n_obs": "n_batch"})


def select_representative_replicates(run_rounds: pd.DataFrame) -> pd.DataFrame:
    """Pick the replicate (case, seed) closest to the 20-seed mean raw & policy 90% coverage."""
    weighted = run_rounds.assign(
        _raw_hits=run_rounds["raw_covered_90"] * run_rounds["n_batch"],
        _cal_hits=run_rounds["covered_90"] * run_rounds["n_batch"],
        _two_sigma_hits=run_rounds["covered_2sigma"] * run_rounds["n_batch"],
    )
    run_cov = weighted.groupby(
        ["task_id", "model_id", "scenario", "policy", "case", "seed"],
        as_index=False,
        observed=True,
    ).agg(
        _raw_hits=("_raw_hits", "sum"),
        _cal_hits=("_cal_hits", "sum"),
        _two_sigma_hits=("_two_sigma_hits", "sum"),
        n_total=("n_batch", "sum"),
        n_rounds=("round", "nunique"),
    )
    run_cov["rep_raw_cov"] = run_cov["_raw_hits"] / run_cov["n_total"]
    run_cov["rep_cal_cov"] = run_cov["_cal_hits"] / run_cov["n_total"]
    run_cov["rep_2sigma_cov"] = run_cov["_two_sigma_hits"] / run_cov["n_total"]
    run_cov["rep_raw_missed"] = np.rint(run_cov["n_total"] - run_cov["_raw_hits"]).astype(int)
    run_cov["rep_cal_missed"] = np.rint(run_cov["n_total"] - run_cov["_cal_hits"]).astype(int)
    run_cov = run_cov.drop(columns=["_raw_hits", "_cal_hits", "_two_sigma_hits"])

    seed_cov = run_cov.groupby(
        ["task_id", "model_id", "scenario", "policy", "seed"], as_index=False, observed=True
    )[["rep_raw_cov", "rep_cal_cov", "rep_2sigma_cov"]].mean()

    avg_cov = (
        seed_cov.groupby(["task_id", "model_id", "scenario", "policy"], as_index=False, observed=True)
        .agg(
            avg_raw_cov=("rep_raw_cov", "mean"),
            avg_cal_cov=("rep_cal_cov", "mean"),
            avg_2sigma_cov=("rep_2sigma_cov", "mean"),
            n_seeds=("seed", "nunique"),
        )
    )

    merged = run_cov.merge(
        avg_cov, on=["task_id", "model_id", "scenario", "policy"], how="left", validate="many_to_one"
    )
    merged["cov_distance"] = (merged["rep_cal_cov"] - merged["avg_cal_cov"]).abs() + (
        merged["rep_raw_cov"] - merged["avg_raw_cov"]
    ).abs()
    merged["cal_cov_distance"] = (merged["rep_cal_cov"] - merged["avg_cal_cov"]).abs()

    ranked = merged.sort_values(
        ["task_id", "model_id", "scenario", "policy", "cov_distance", "cal_cov_distance", "seed", "case"]
    )
    return ranked.drop_duplicates(
        subset=["task_id", "model_id", "scenario", "policy"], keep="first"
    ).reset_index(drop=True)


def _stream_representative_points(
    selections_path: Path,
    representatives: pd.DataFrame,
    *,
    z_raw: float,
    chunksize: int,
) -> pd.DataFrame:
    """Extract all sequential candidate selections only for the chosen representative runs."""
    key_cols = ["task_id", "model_id", "scenario", "policy", "case", "seed"]
    rep_keys = representatives[key_cols].drop_duplicates()
    parts: list[pd.DataFrame] = []
    for raw_chunk in pd.read_csv(
        selections_path,
        usecols=list(REQUIRED_COLUMNS),
        dtype=OPTIONAL_DTYPE,
        low_memory=False,
        chunksize=chunksize,
    ):
        matched = raw_chunk.merge(rep_keys, on=key_cols, how="inner")
        if matched.empty:
            continue
        parts.append(_enrich_selection_chunk(matched, z_raw=z_raw))

    if not parts:
        raise ValueError("No rows matched representative replicate keys")

    points = pd.concat(parts, ignore_index=True).sort_values(
        ["policy", "task_id", "scenario", "model_id", "round", "batch_rank"]
    )
    points["exp_num"] = (
        points.groupby(["task_id", "model_id", "scenario", "policy", "case", "seed"], observed=True)
        .cumcount()
        + 1
    )
    ordered_cols = [
        "policy",
        "task_id",
        "model_id",
        "scenario",
        "case",
        "seed",
        "round",
        "batch_rank",
        "exp_num",
        "sample_id",
        "actual_y",
        "mu",
        "mu_used",
        "bias_correction",
        "err_raw",
        "err_used",
        "abs_err_raw",
        "abs_err_used",
        "sigma_raw",
        "sigma_used",
        "raw_low_rel",
        "raw_high_rel",
        "raw_interval_width",
        "cal_low_rel",
        "cal_high_rel",
        "interval_low",
        "interval_high",
        "interval_width",
        "normalized_interval_width",
        "target_denominator",
        "raw_covered_90",
        "covered_90",
        "outside_2sigma",
    ]
    return points[ordered_cols].reset_index(drop=True)


def summarize_20seeds(run_rounds: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Average hidden cases within seed first, then compute 20-seed and cross-task summaries."""
    seed_level = run_rounds.groupby(
        ["task_id", "model_id", "scenario", "policy", "seed", "round"],
        as_index=False,
        observed=True,
    ).mean(numeric_only=True)

    summary_cols = [
        "err_raw",
        "err_used",
        "abs_err_raw",
        "abs_err_used",
        "interval_width",
        "raw_interval_width",
        "normalized_err_raw",
        "normalized_err_used",
        "normalized_abs_err_raw",
        "normalized_abs_err_used",
        "normalized_interval_width",
        "normalized_raw_interval_width",
        "raw_covered_90",
        "covered_90",
        "covered_2sigma",
    ]
    group_keys = ["task_id", "model_id", "scenario", "policy", "round"]

    grouped = seed_level.groupby(group_keys, observed=True)
    summary = grouped["seed"].nunique().rename("n_seeds").to_frame()
    for col in summary_cols:
        series = grouped[col]
        summary[f"{col}_mean"] = series.mean()
        summary[f"{col}_std"] = series.std(ddof=1).fillna(0.0)
        summary[f"{col}_median"] = series.median()
        summary[f"{col}_q25"] = series.quantile(0.25)
        summary[f"{col}_q75"] = series.quantile(0.75)
        if col in {"interval_width", "normalized_interval_width"}:
            summary[f"{col}_p95"] = series.quantile(0.95)
    summary = summary.reset_index().sort_values(group_keys).reset_index(drop=True)

    norm_cols = [
        "normalized_err_raw_mean",
        "normalized_err_raw_median",
        "normalized_err_used_mean",
        "normalized_err_used_median",
        "normalized_abs_err_raw_mean",
        "normalized_abs_err_used_mean",
        "normalized_interval_width_mean",
        "normalized_interval_width_median",
        "normalized_raw_interval_width_mean",
        "normalized_raw_interval_width_median",
        "raw_covered_90_mean",
        "covered_90_mean",
        "covered_2sigma_mean",
    ]
    cross_task = (
        summary.groupby(["model_id", "scenario", "policy", "round"], as_index=False, observed=True)
        .agg(n_tasks=("task_id", "nunique"), **{col: (col, "mean") for col in norm_cols})
        .sort_values(["model_id", "scenario", "policy", "round"])
        .reset_index(drop=True)
    )
    return summary, cross_task


def _stair_step(
    xs: np.ndarray, lows: np.ndarray, highs: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build exact per-experiment step plateaus spanning [i - 0.5, i + 0.5]."""
    step_x = np.empty(2 * len(xs), dtype=float)
    step_lo = np.empty(2 * len(xs), dtype=float)
    step_hi = np.empty(2 * len(xs), dtype=float)
    step_x[0::2] = xs - 0.5
    step_x[1::2] = xs + 0.5
    step_lo[0::2] = lows
    step_lo[1::2] = lows
    step_hi[0::2] = highs
    step_hi[1::2] = highs
    return step_x, step_lo, step_hi


def _verify_png(path: Path) -> tuple[int, int]:
    """Verify exported PNG is non-empty, valid, and rendered at 600 dpi."""
    with Image.open(path) as image:
        if image.format != "PNG" or min(image.size) < 800:
            raise ValueError(f"Expected a non-empty PNG image: {path}")
        dpi = image.info.get("dpi", (0, 0))
        if any(float(value) < 599.0 for value in dpi):
            raise ValueError(f"Expected 600 dpi PNG output, got {dpi}: {path}")
        size = image.size
        image.verify()
    return size


def _plot_panel(
    ax: Axes,
    rep: pd.DataFrame,
    meta: pd.Series,
    *,
    model_label: str,
    scenario: str,
    unit_label: str,
    show_ylabel: bool,
    show_xlabel: bool,
    x_label_text: str,
) -> None:
    xs = rep["exp_num"].to_numpy(dtype=float)
    err = rep["err_raw"].to_numpy(dtype=float)
    raw_lo = rep["raw_low_rel"].to_numpy(dtype=float)
    raw_hi = rep["raw_high_rel"].to_numpy(dtype=float)
    cal_lo = rep["cal_low_rel"].to_numpy(dtype=float)
    cal_hi = rep["cal_high_rel"].to_numpy(dtype=float)
    outside_raw = (~rep["raw_covered_90"].astype(bool)).to_numpy(dtype=bool)

    sx, s_raw_lo, s_raw_hi = _stair_step(xs, raw_lo, raw_hi)
    _, s_cal_lo, s_cal_hi = _stair_step(xs, cal_lo, cal_hi)

    n_exp = int(xs.max())
    ticks = [t for t in range(10, n_exp + 1, 10)] if n_exp >= 30 else None

    ax.axhline(0.0, color="#CCCCCC", linewidth=0.8, zorder=0)
    if ticks:
        for gx in ticks:
            ax.axvline(gx, color="#EEEEEE", linewidth=0.7, zorder=0)

    ax.fill_between(sx, s_cal_lo, s_cal_hi, color="#D95F02", alpha=0.13, linewidth=0, zorder=1)
    ax.plot(sx, s_cal_lo, color="#C85A17", linewidth=1.25, zorder=2)
    ax.plot(sx, s_cal_hi, color="#C85A17", linewidth=1.25, zorder=2)

    ax.plot(sx, s_raw_lo, color="#7F8C8D", linestyle="--", linewidth=1.05, zorder=2)
    ax.plot(sx, s_raw_hi, color="#7F8C8D", linestyle="--", linewidth=1.05, zorder=2)

    if (~outside_raw).any():
        ax.scatter(xs[~outside_raw], err[~outside_raw], s=18, color="#1A1A1A", marker="o", zorder=4)
    if outside_raw.any():
        ax.scatter(
            xs[outside_raw],
            err[outside_raw],
            s=24,
            color="#B22222",
            marker="D",
            edgecolor="#800000",
            linewidth=0.4,
            zorder=5,
        )

    finite_vals = np.concatenate((err, raw_lo, raw_hi, cal_lo, cal_hi))
    finite_vals = finite_vals[np.isfinite(finite_vals)]
    y_all_lo = float(finite_vals.min()) if len(finite_vals) else -1.0
    y_all_hi = float(finite_vals.max()) if len(finite_vals) else 1.0
    span = max(y_all_hi - y_all_lo, 1e-6)
    typical_scale = float(np.median(np.abs(cal_hi - cal_lo))) if len(cal_hi) else 1.0
    med_err = float(np.median(np.abs(err))) if len(err) else 1.0
    use_symlog = span > 12.0 * max(typical_scale, med_err, 1e-6)
    if use_symlog:
        linthresh = max(2.0 * med_err, typical_scale, 1e-3)
        ax.set_yscale("symlog", linthresh=linthresh, linscale=0.8)
        lo_lim = y_all_lo * 1.25 if y_all_lo < 0 else -linthresh
        hi_lim = y_all_hi * 1.65 if y_all_hi > 0 else linthresh
        ax.set_ylim(lo_lim, hi_lim)
    else:
        ax.set_ylim(y_all_lo - 0.08 * span, y_all_hi + 0.25 * span)

    ax.set_xlim(0.2, n_exp + 0.8)
    if ticks:
        ax.set_xticks(ticks)
    else:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=7))
    ax.grid(axis="y", color="#EFEFEF", linewidth=0.6, zorder=0)

    case_tag = f"{meta['case']}, " if scenario in {"S2", "S3"} else ""
    symlog_tag = " [symlog]" if use_symlog else ""
    ax.set_title(
        f"{model_label} | {_scenario_title(scenario)} ({case_tag}seed {int(meta['seed'])}/{int(meta['n_seeds'])})",
        loc="left",
        pad=6,
    )
    n_total = int(meta["n_total"])
    n_seeds = int(meta["n_seeds"])
    ax.text(
        0.985,
        0.97,
        f"raw 90% missed {int(meta['rep_raw_missed'])}/{n_total} "
        f"({n_seeds}-seed avg: {float(meta['avg_raw_cov']) * 100:.1f}%)\n"
        f"policy 90% missed {int(meta['rep_cal_missed'])}/{n_total} "
        f"({n_seeds}-seed avg: {float(meta['avg_cal_cov']) * 100:.1f}%)",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.3,
        color="#222222",
        bbox={
            "boxstyle": "round,pad=0.22",
            "facecolor": "white",
            "edgecolor": "#E5E5E5",
            "linewidth": 0.5,
            "alpha": 0.90,
        },
    )
    if show_ylabel:
        ax.set_ylabel(f"Prediction error, {unit_label}{symlog_tag}")
    if show_xlabel:
        ax.set_xlabel(x_label_text)


def render_strategy_task_figure(
    out_path: Path,
    points_subset: pd.DataFrame,
    meta_subset: pd.DataFrame,
    *,
    task_id: str,
    policy: str,
    unit_label: str,
) -> dict[str, Any]:
    """Render one 600 dpi control-chart PNG for a (policy, task_id) pair."""
    scenarios = _ordered_values(set(meta_subset["scenario"].astype(str)), SCENARIO_ORDER)
    models = _ordered_values(
        set(meta_subset["model_id"].astype(str)), ("catboost_ensemble", "rf")
    )
    n_rows = max(1, len(scenarios))
    n_cols = max(1, len(models))

    fig_w = 7.0 * n_cols
    fig_h = 3.2 * n_rows + 1.6
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial"],
            "font.size": 8.5,
            "axes.titlesize": 9.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.5,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.7,
        }
    )

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_w, fig_h), sharex=True, squeeze=False)
    top_margin = 0.915 if n_rows >= 3 else 0.87
    bottom_margin = 0.085 if n_rows >= 3 else 0.14
    fig.subplots_adjust(
        left=0.065, right=0.98, top=top_margin, bottom=bottom_margin, wspace=0.19, hspace=0.29
    )

    round_counts = points_subset.groupby(
        ["model_id", "scenario", "case", "seed"], observed=True
    )["round"].nunique()
    batch_sizes = points_subset.groupby(
        ["model_id", "scenario", "case", "seed", "round"], observed=True
    ).size()
    if round_counts.nunique() == 1 and batch_sizes.nunique() == 1:
        x_label_text = (
            f"Experiment number ({int(round_counts.iloc[0])} batches of {int(batch_sizes.iloc[0])})"
        )
    else:
        x_label_text = "Experiment number"

    meta_indexed = meta_subset.set_index(["scenario", "model_id"])
    for r_idx, scenario in enumerate(scenarios):
        for c_idx, model_id in enumerate(models):
            ax = axes[r_idx, c_idx]
            if (scenario, model_id) not in meta_indexed.index:
                ax.set_visible(False)
                continue
            meta = meta_indexed.loc[(scenario, model_id)]
            rep = points_subset.loc[
                points_subset["scenario"].eq(scenario)
                & points_subset["model_id"].eq(model_id)
                & points_subset["case"].eq(meta["case"])
                & points_subset["seed"].eq(int(meta["seed"]))
            ].sort_values("exp_num")
            _plot_panel(
                ax,
                rep,
                meta,
                model_label=_model_label(model_id),
                scenario=scenario,
                unit_label=unit_label,
                show_ylabel=(c_idx == 0),
                show_xlabel=(r_idx == n_rows - 1),
                x_label_text=x_label_text,
            )

    handles = [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="None",
            markersize=5.2,
            color="#1A1A1A",
            label="measured minus raw predicted (inside raw 90% range)",
        ),
        Line2D(
            [],
            [],
            marker="D",
            linestyle="None",
            markersize=5.2,
            color="#B22222",
            label="outside the model's claimed raw 90% range",
        ),
        Line2D(
            [],
            [],
            color="#7F8C8D",
            linestyle="--",
            linewidth=1.2,
            label="raw model 90% range (±1.645σ_raw, pre-selection)",
        ),
        Patch(
            facecolor="#D95F02",
            alpha=0.18,
            edgecolor="#C85A17",
            linewidth=1.2,
            label="policy calibrated 90% range ([low, high] − μ_raw)",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.012),
        ncol=2,
        frameon=False,
        fontsize=8.3,
        columnspacing=2.2,
        handlelength=2.4,
    )

    display_policy = method_label(policy)
    n_seeds_max = int(meta_subset["n_seeds"].max())
    n_pts_max = int(meta_subset["n_total"].max())
    fig.suptitle(
        f"Control charts for {task_id} — {display_policy} ({policy}) vs. raw model uncertainty",
        fontsize=12.0,
        fontweight="bold",
        x=0.065,
        ha="left",
        y=0.968 if n_rows >= 3 else 0.955,
    )
    fig.text(
        0.065,
        0.942 if n_rows >= 3 else 0.910,
        f"Active scenarios × models; representative replicate per panel (closest to {n_seeds_max}-seed avg coverages); {n_pts_max} sequential points.",
        ha="left",
        fontsize=8.6,
        color="#333333",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.stem + ".tmp.png")
    try:
        fig.savefig(tmp_path, dpi=600, format="png", facecolor="white")
    finally:
        plt.close(fig)
    size = _verify_png(tmp_path)
    os.replace(tmp_path, out_path)
    return {
        "policy": policy,
        "task_id": task_id,
        "path": out_path,
        "pixels": list(size),
        "sha256": sha256(out_path),
    }


def _render_job(
    out_path: Path,
    points_subset: pd.DataFrame,
    meta_subset: pd.DataFrame,
    task_id: str,
    policy: str,
    unit_label: str,
) -> dict[str, Any]:
    return render_strategy_task_figure(
        out_path, points_subset, meta_subset, task_id=task_id, policy=policy, unit_label=unit_label
    )


def generate_iteration_residual_width(
    campaign: Path,
    output: Path,
    *,
    config_path: Path | None = None,
    policies: list[str] | None = None,
    tasks: list[str] | None = None,
    jobs: int = DEFAULT_JOBS,
    chunksize: int = 250_000,
    z_raw: float = Z_90,
) -> dict[str, Any]:
    """Extract per-iteration residuals & widths from a campaign bundle and render all PNGs."""
    jobs = validate_jobs(jobs)
    campaign = campaign.resolve(strict=True)
    output = output.resolve()
    selections_path = campaign / "data" / "selections.csv"
    if not selections_path.is_file():
        raise FileNotFoundError(f"Missing campaign selections table: {selections_path}")
    for parent in [output, *output.parents]:
        if parent == campaign:
            raise ValueError(f"Do not write new artifacts inside source campaign bundle: {campaign}")

    target_labels = resolve_target_labels(campaign, config_path)
    policy_filter = set(policies) if policies else None
    task_filter = set(tasks) if tasks else None

    run_rounds = _stream_run_rounds(
        selections_path, policies=policy_filter, tasks=task_filter, z_raw=z_raw, chunksize=chunksize
    )
    representatives = select_representative_replicates(run_rounds)
    rep_points = _stream_representative_points(
        selections_path, representatives, z_raw=z_raw, chunksize=chunksize
    )
    round_summary, cross_task = summarize_20seeds(run_rounds)

    output.mkdir(parents=True, exist_ok=True)
    data_dir = output / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    artifact_hashes: dict[str, str] = {}

    def _save_csv(path: Path, frame: pd.DataFrame) -> None:
        atomic_csv(path, frame)
        artifact_hashes[path.relative_to(output).as_posix()] = sha256(path)

    _save_csv(data_dir / "representative_replicates.csv", representatives)
    _save_csv(data_dir / "round_summary_20seeds.csv", round_summary)
    _save_csv(data_dir / "cross_task_normalized_summary.csv", cross_task)

    active_policies = _ordered_values(set(representatives["policy"].astype(str)), PREFERRED_POLICIES)
    active_tasks = _ordered_values(set(representatives["task_id"].astype(str)), tuple(target_labels))

    scheduled = []
    for policy in active_policies:
        strat_dir = output / "strategies" / policy
        strat_data = strat_dir / "data"
        strat_figs = strat_dir / "figures"
        strat_data.mkdir(parents=True, exist_ok=True)
        strat_figs.mkdir(parents=True, exist_ok=True)

        pol_points = rep_points.loc[rep_points["policy"].eq(policy)]
        pol_summary = round_summary.loc[round_summary["policy"].eq(policy)]
        pol_reps = representatives.loc[representatives["policy"].eq(policy)]
        _save_csv(strat_data / "representative_75points.csv", pol_points)
        _save_csv(strat_data / "round_summary_20seeds.csv", pol_summary)

        for task_id in active_tasks:
            task_points = pol_points.loc[pol_points["task_id"].eq(task_id)]
            task_meta = pol_reps.loc[pol_reps["task_id"].eq(task_id)]
            if task_points.empty or task_meta.empty:
                continue
            unit_label = target_labels.get(task_id, "target units")
            out_png = strat_figs / figure_filename(task_id)
            scheduled.append(
                delayed(_render_job)(
                    out_png,
                    task_points.copy(),
                    task_meta.copy(),
                    task_id,
                    policy,
                    unit_label,
                )
            )

    rendered = run_parallel(scheduled, jobs=jobs)
    for item in rendered:
        rel_png = Path(item["path"]).relative_to(output).as_posix()
        artifact_hashes[rel_png] = str(item["sha256"])

    forbidden = [
        p
        for p in output.rglob("*")
        if p.is_file() and p.suffix.lower() in {".pdf", ".svg", ".tif", ".tiff", ".eps"}
    ]
    if forbidden:
        raise ValueError(f"Non-PNG figure files detected in output directory: {forbidden}")

    source_hashes = {"data/selections.csv": sha256(selections_path)}
    source_manifest = campaign / "manifest.json"
    if source_manifest.is_file():
        source_hashes["manifest.json"] = sha256(source_manifest)

    try:
        source_label = campaign.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        source_label = campaign.as_posix()

    manifest = {
        "schema_version": 1,
        "status": "complete",
        "source_campaign": source_label,
        "source_hashes": source_hashes,
        "z_raw": z_raw,
        "nominal_level": DEFAULT_LEVEL,
        "policies": [
            {"policy": policy, "method_name": method_label(policy)} for policy in active_policies
        ],
        "tasks": [
            {"task_id": task_id, "target": target_labels.get(task_id, "")}
            for task_id in active_tasks
        ],
        "figures_count": len(rendered),
        "format": "PNG_only",
        "dpi": 600,
        "artifacts_sha256": artifact_hashes,
    }
    atomic_json(output / "manifest.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, default=DEFAULT_CAMPAIGN)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--config", type=Path, default=Path("configs/campaign/matrix.yaml"))
    parser.add_argument("--policies", nargs="+", default=None)
    parser.add_argument("--tasks", nargs="+", default=None)
    parser.add_argument("--chunksize", type=int, default=250_000)
    add_jobs_argument(parser, default=DEFAULT_JOBS)
    args = parser.parse_args()
    result = generate_iteration_residual_width(
        args.campaign,
        args.output,
        config_path=args.config,
        policies=args.policies,
        tasks=args.tasks,
        jobs=args.jobs,
        chunksize=args.chunksize,
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "policies": len(result["policies"]),
                "tasks": len(result["tasks"]),
                "figures_count": result["figures_count"],
                "output": str(args.output),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
