from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from wax.acquisition.schema import ModelComparisonConfig, atomic_json


MODEL_ORDER = ("sklearn_rf", "xgboost", "lightgbm", "catboost", "mlp")
POLICY_ORDER = ("wax_contribution", "uncertainty", "random")
MODEL_LABELS = {
    "sklearn_rf": "RF", "xgboost": "XGBoost", "lightgbm": "LightGBM",
    "catboost": "CatBoost", "mlp": "MLP",
}
POLICY_LABELS = {
    "wax_contribution": "WaX contribution", "uncertainty": "Uncertainty", "random": "Random",
}
POLICY_COLORS = {
    "wax_contribution": "#3775BA", "uncertainty": "#D27645", "random": "#777777",
}
MODEL_COLORS = {
    "sklearn_rf": "#484878", "xgboost": "#3775BA", "lightgbm": "#42949E",
    "catboost": "#9A4D8E", "mlp": "#B58B2A",
}
POLICY_MARKERS = {"wax_contribution": "o", "uncertainty": "s", "random": "^"}
TASK_ORDER = (
    "al_uts", "hea_el", "hea_uts", "matbench_steel_ys",
    "steel_el", "steel_uts", "ti_el", "ti_uts",
)
TASK_LABELS = {
    "al_uts": "Al UTS", "hea_el": "HEA El", "hea_uts": "HEA UTS",
    "matbench_steel_ys": "Matbench Steel YS", "steel_el": "Steel El",
    "steel_uts": "Steel UTS", "ti_el": "Ti El", "ti_uts": "Ti UTS",
}
BOOTSTRAP_SEED = 314159
BOOTSTRAP_REPLICATES = 10_000


def _style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7,
            "axes.linewidth": 0.8,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "legend.frameon": False,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
        }
    )


def _save(fig: plt.Figure, base: Path) -> None:
    base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(base.with_suffix(".png"), dpi=600, bbox_inches="tight")
    plt.close(fig)


def _trapezoid(y: np.ndarray, x: np.ndarray) -> float:
    finite = np.isfinite(y) & np.isfinite(x)
    if finite.sum() < 2:
        return float("nan")
    x, y = x[finite], y[finite]
    order = np.argsort(x)
    x, y = x[order], y[order]
    span = float(x[-1] - x[0])
    if span <= 0:
        return float("nan")
    function = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return float(function(y, x) / span)


def trajectory_aulc(runs: pd.DataFrame) -> pd.DataFrame:
    metrics = ("t0_nmae", "relative_mae", "wx_closure")
    identity = [
        "trajectory_id", "manifest_id", "task_id", "loco_cluster", "partition_seed",
        "model_name", "policy", "acquisition_seed",
    ]
    records = []
    for key, group in runs.groupby(identity, dropna=False):
        record = dict(zip(identity, key, strict=True))
        for metric in metrics:
            record[f"{metric}_aulc"] = _trapezoid(
                group[metric].to_numpy(dtype=float), group["budget_fraction"].to_numpy(dtype=float)
            )
        records.append(record)
    output = pd.DataFrame(records)
    if output[[f"{metric}_aulc" for metric in metrics]].isna().any().any():
        raise RuntimeError("one or more trajectories have insufficient finite points for AULC")
    return output


def task_policy_aulc(trajectory: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    metric_columns = ["t0_nmae_aulc", "relative_mae_aulc", "wx_closure_aulc"]
    block_keys = ["task_id", "loco_cluster", "partition_seed", "model_name", "policy"]
    block = trajectory.groupby(block_keys, as_index=False)[metric_columns].mean()
    block["random_repeat_count"] = trajectory.groupby(block_keys)["trajectory_id"].size().to_numpy()
    task_keys = ["task_id", "model_name", "policy"]
    task = block.groupby(task_keys, as_index=False)[metric_columns].mean()
    task["block_count"] = block.groupby(task_keys).size().to_numpy()
    return block, task


def _bootstrap_ci(values: np.ndarray, seed: int = BOOTSTRAP_SEED) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    if len(values) == 0 or not np.isfinite(values).all():
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(BOOTSTRAP_REPLICATES, len(values)))
    distribution = values[indices].mean(axis=1)
    return tuple(np.quantile(distribution, [0.025, 0.975]).tolist())


def _exact_sign_flip(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return float("nan")
    observed = abs(float(values.mean()))
    statistics = [
        abs(float(np.mean(values * np.asarray(signs, dtype=float))))
        for signs in itertools.product((-1, 1), repeat=len(values))
    ]
    return float(np.mean(np.asarray(statistics) >= observed - 1e-15))


def _holm_adjust(p_values: Iterable[float]) -> np.ndarray:
    values = np.asarray(list(p_values), dtype=float)
    order = np.argsort(values)
    adjusted_sorted = np.maximum.accumulate(
        np.asarray([(len(values) - rank) * values[index] for rank, index in enumerate(order)])
    )
    adjusted = np.empty_like(values)
    adjusted[order] = np.minimum(adjusted_sorted, 1.0)
    return adjusted


def predefined_effects(task: pd.DataFrame) -> pd.DataFrame:
    records = []
    for model_name in MODEL_ORDER:
        model = task[task["model_name"].eq(model_name)]
        wax = model[model["policy"].eq("wax_contribution")].set_index("task_id")
        for comparator in ("random", "uncertainty"):
            other = model[model["policy"].eq(comparator)].set_index("task_id")
            common = sorted(set(wax.index) & set(other.index))
            difference = (
                wax.loc[common, "relative_mae_aulc"].to_numpy(dtype=float)
                - other.loc[common, "relative_mae_aulc"].to_numpy(dtype=float)
            )
            if len(common) != 8:
                raise RuntimeError("predefined policy effects require all eight paired tasks")
            low, high = _bootstrap_ci(difference, seed=BOOTSTRAP_SEED + len(records))
            records.append(
                {
                    "model_name": model_name, "contrast": f"wax_vs_{comparator}",
                    "comparator": comparator, "metric": "relative_mae_aulc",
                    "direction": "negative_favors_wax", "task_count": len(common),
                    "mean_difference": float(difference.mean()),
                    "median_difference": float(np.median(difference)),
                    "ci_low": low, "ci_high": high,
                    "wax_wins": int(np.sum(difference < 0)),
                    "ties": int(np.sum(np.isclose(difference, 0))),
                    "wax_losses": int(np.sum(difference > 0)),
                    "sign_flip_p_raw": _exact_sign_flip(difference),
                    "task_differences": json.dumps(dict(zip(common, difference.tolist(), strict=True)), sort_keys=True),
                }
            )
    output = pd.DataFrame(records)
    output["sign_flip_p_holm"] = _holm_adjust(output["sign_flip_p_raw"])
    output["holm_reject_0_05"] = output["sign_flip_p_holm"] < 0.05
    return output


def combination_ranking(task: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    task = task.copy()
    task["combination"] = task["model_name"] + "__" + task["policy"]
    task["task_rank"] = task.groupby("task_id")["t0_nmae_aulc"].rank(method="min")
    summary = task.groupby(["model_name", "policy", "combination"], as_index=False).agg(
        mean_t0_nmae_aulc=("t0_nmae_aulc", "mean"),
        mean_relative_mae_aulc=("relative_mae_aulc", "mean"),
        mean_wx_closure_aulc=("wx_closure_aulc", "mean"),
        average_rank=("task_rank", "mean"),
        task_count=("task_id", "nunique"),
    )
    wins = (
        task[task["task_rank"].eq(1)].groupby("combination")["task_id"].nunique()
    )
    summary["task_wins"] = summary["combination"].map(wins).fillna(0).astype(int)
    task_ids = sorted(task["task_id"].unique())
    combinations = sorted(task["combination"].unique())
    pivot = task.pivot(index="task_id", columns="combination", values="t0_nmae_aulc").loc[task_ids, combinations]
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    rank_samples = np.empty((BOOTSTRAP_REPLICATES, len(combinations)), dtype=float)
    matrix = pivot.to_numpy(dtype=float)
    for iteration in range(BOOTSTRAP_REPLICATES):
        sampled = matrix[rng.integers(0, len(task_ids), size=len(task_ids))].mean(axis=0)
        rank_samples[iteration] = pd.Series(sampled).rank(method="min").to_numpy()
    rank_stats = pd.DataFrame(
        {
            "combination": combinations,
            "bootstrap_mean_rank": rank_samples.mean(axis=0),
            "bootstrap_rank_ci_low": np.quantile(rank_samples, 0.025, axis=0),
            "bootstrap_rank_ci_high": np.quantile(rank_samples, 0.975, axis=0),
            "bootstrap_rank1_probability": np.mean(rank_samples == 1, axis=0),
        }
    )
    summary = summary.merge(rank_stats, on="combination", how="left")
    summary = summary.sort_values(
        ["mean_t0_nmae_aulc", "average_rank", "combination"]
    ).reset_index(drop=True)
    summary.insert(0, "overall_rank", np.arange(1, len(summary) + 1))
    return summary, task


def leave_one_task_out(task: pd.DataFrame) -> pd.DataFrame:
    working = task.copy()
    working["combination"] = working["model_name"] + "__" + working["policy"]
    records = []
    for heldout in sorted(working["task_id"].unique()):
        training = working[working["task_id"].ne(heldout)]
        means = training.groupby("combination")["t0_nmae_aulc"].mean().sort_values()
        best_value = float(means.iloc[0])
        selected = sorted(means[np.isclose(means, best_value)].index)[0]
        heldout_frame = working[working["task_id"].eq(heldout)].copy()
        heldout_frame["heldout_rank"] = heldout_frame["t0_nmae_aulc"].rank(method="min")
        row = heldout_frame[heldout_frame["combination"].eq(selected)].iloc[0]
        model_name, policy = selected.split("__", 1)
        records.append(
            {
                "heldout_task": heldout, "selected_combination": selected,
                "selected_model": model_name, "selected_policy": policy,
                "training_seven_mean_t0_nmae_aulc": best_value,
                "heldout_t0_nmae_aulc": float(row["t0_nmae_aulc"]),
                "heldout_rank": float(row["heldout_rank"]),
                "heldout_best_t0_nmae_aulc": float(heldout_frame["t0_nmae_aulc"].min()),
                "heldout_regret": float(row["t0_nmae_aulc"] - heldout_frame["t0_nmae_aulc"].min()),
            }
        )
    return pd.DataFrame(records)


def build_statistics(root: str | Path) -> dict[str, pd.DataFrame]:
    root = Path(root)
    runs = pd.read_csv(root / "model_acquisition_runs.csv")
    trajectory = trajectory_aulc(runs)
    block, task = task_policy_aulc(trajectory)
    effects = predefined_effects(task)
    ranking, task_rank = combination_ranking(task)
    loto = leave_one_task_out(task)
    tables = {
        "trajectory_aulc": trajectory, "block_policy_aulc": block,
        "model_policy_aulc": task, "predefined_policy_effects": effects,
        "combination_ranking": ranking, "task_combination_ranks": task_rank,
        "leave_one_task_out_selection": loto,
    }
    for name, frame in tables.items():
        frame.to_csv(root / f"{name}.csv", index=False)
    return tables


def _heatmap_figure(ranking: pd.DataFrame, source: Path, figures: Path) -> None:
    matrix = ranking.pivot(index="model_name", columns="policy", values="mean_t0_nmae_aulc").loc[
        MODEL_ORDER, POLICY_ORDER
    ]
    matrix.to_csv(source / "figure_model_policy_aulc_heatmap.csv")
    _style()
    fig, ax = plt.subplots(figsize=(3.7, 2.5))
    image = ax.imshow(matrix, cmap="YlGnBu_r", aspect="auto")
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            ax.text(column, row, f"{matrix.iloc[row, column]:.3f}", ha="center", va="center", fontsize=6)
    ax.set_xticks(range(3), [POLICY_LABELS[value] for value in POLICY_ORDER], rotation=25, ha="right")
    ax.set_yticks(range(5), [MODEL_LABELS[value] for value in MODEL_ORDER])
    colorbar = fig.colorbar(image, ax=ax, fraction=0.045, pad=0.03)
    colorbar.set_label("Task-balanced T0-NMAE AULC (lower is better)")
    ax.set_title("Predictive model changes acquisition performance")
    fig.tight_layout()
    _save(fig, figures / "figure_model_policy_aulc_heatmap")


def _forest_figure(effects: pd.DataFrame, source: Path, figures: Path) -> None:
    effects.to_csv(source / "figure_predefined_policy_effects.csv", index=False)
    ordered = effects.assign(
        model_order=pd.Categorical(effects["model_name"], MODEL_ORDER, ordered=True),
        comparator_order=pd.Categorical(effects["comparator"], ["random", "uncertainty"], ordered=True),
    ).sort_values(["model_order", "comparator_order"])
    labels = [
        f"{MODEL_LABELS[row.model_name]} vs {POLICY_LABELS[row.comparator]}"
        for row in ordered.itertuples()
    ]
    y = np.arange(len(ordered))[::-1]
    _style()
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    for position, row in zip(y, ordered.itertuples(), strict=True):
        color = MODEL_COLORS[row.model_name]
        ax.plot([row.ci_low, row.ci_high], [position, position], color=color, lw=1.2)
        ax.plot(row.mean_difference, position, marker="o", ms=4, color=color)
    ax.axvline(0, color="#767676", ls="--", lw=0.8)
    ax.set_yticks(y, labels)
    ax.set_xlabel("WaX minus comparator relative-MAE AULC")
    ax.set_title("Predefined paired contrasts across eight tasks")
    ax.text(0.01, 0.01, "Negative favors WaX; intervals are task-bootstrap 95% CI", transform=ax.transAxes, fontsize=6)
    fig.tight_layout()
    _save(fig, figures / "figure_predefined_policy_forest")


def _task_rank_figure(task_rank: pd.DataFrame, source: Path, figures: Path) -> None:
    working = task_rank.copy()
    working["combination_label"] = working.apply(
        lambda row: f"{MODEL_LABELS[row.model_name]} | {POLICY_LABELS[row.policy]}", axis=1
    )
    pivot = working.pivot(index="task_id", columns="combination_label", values="task_rank")
    column_order = [
        f"{MODEL_LABELS[model]} | {POLICY_LABELS[policy]}"
        for model in MODEL_ORDER for policy in POLICY_ORDER
    ]
    pivot = pivot.loc[sorted(pivot.index), column_order]
    pivot.to_csv(source / "figure_task_rank_heatmap.csv")
    _style()
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    image = ax.imshow(pivot, cmap="viridis_r", vmin=1, vmax=15, aspect="auto")
    ax.set_xticks(range(len(column_order)), column_order, rotation=55, ha="right", fontsize=6)
    ax.set_yticks(range(len(pivot.index)), pivot.index)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.025, pad=0.02)
    colorbar.set_label("Within-task rank (1 = best)")
    ax.set_title("No configuration is assumed to dominate every alloy task")
    fig.tight_layout()
    _save(fig, figures / "figure_task_rank_heatmap")


def _fixed_model_policy_source(task: pd.DataFrame) -> pd.DataFrame:
    working = task.copy()
    paired = working.pivot(
        index=["task_id", "model_name"],
        columns="policy",
        values="relative_mae_aulc",
    ).reset_index()
    paired["wax_minus_random"] = paired["wax_contribution"] - paired["random"]
    paired["wax_minus_uncertainty"] = paired["wax_contribution"] - paired["uncertainty"]
    working = working.merge(
        paired[
            [
                "task_id", "model_name", "wax_minus_random",
                "wax_minus_uncertainty",
            ]
        ],
        on=["task_id", "model_name"],
        how="left",
    )
    working["task_label"] = working["task_id"].map(TASK_LABELS).fillna(working["task_id"])
    working["model_label"] = working["model_name"].map(MODEL_LABELS)
    working["policy_label"] = working["policy"].map(POLICY_LABELS)
    return working


def _draw_fixed_model_policy_axis(
    axis: plt.Axes,
    data: pd.DataFrame,
    model_name: str,
    *,
    task_order: tuple[str, ...],
    annotate: bool,
    x_limits: tuple[float, float],
) -> None:
    model = data[data["model_name"].eq(model_name)].copy()
    pivot = model.pivot(index="task_id", columns="policy", values="relative_mae_aulc")
    pivot = pivot.loc[list(task_order), list(POLICY_ORDER)]
    positions = np.arange(len(task_order), dtype=float)
    offsets = {"wax_contribution": -0.20, "uncertainty": 0.0, "random": 0.20}

    for position, task_id in zip(positions, task_order, strict=True):
        values = pivot.loc[task_id]
        axis.hlines(
            position,
            float(values.min()),
            float(values.max()),
            color="#D5D9DD",
            linewidth=0.8,
            zorder=1,
        )
        winner = str(values.idxmin())
        for policy in POLICY_ORDER:
            value = float(values[policy])
            y = position + offsets[policy]
            axis.scatter(
                value,
                y,
                s=25 if policy == winner else 20,
                marker=POLICY_MARKERS[policy],
                color=POLICY_COLORS[policy],
                edgecolor="black" if policy == winner else "white",
                linewidth=0.65 if policy == winner else 0.35,
                zorder=3,
            )
            if annotate:
                axis.text(value + 0.006, y, f"{value:.3f}", va="center", fontsize=5.4)

    axis.set_yticks(positions, [TASK_LABELS.get(task_id, task_id) for task_id in task_order])
    axis.invert_yaxis()
    axis.set_xlim(*x_limits)
    axis.grid(axis="x", alpha=0.18)
    axis.set_title(MODEL_LABELS[model_name])
    axis.set_xlabel("Relative-MAE AULC (lower is better)")


def _fixed_model_policy_figures(
    task: pd.DataFrame,
    source: Path,
    main_figures: Path,
) -> None:
    data = _fixed_model_policy_source(task)
    data.to_csv(source / "figure_fixed_model_policy_comparison.csv", index=False)
    observed_tasks = set(data["task_id"].astype(str))
    task_order = tuple(
        [task_id for task_id in TASK_ORDER if task_id in observed_tasks]
        + sorted(observed_tasks.difference(TASK_ORDER))
    )
    minimum = float(data["relative_mae_aulc"].min())
    maximum = float(data["relative_mae_aulc"].max())
    span = max(maximum - minimum, 0.1)
    x_limits = (minimum - 0.06 * span, maximum + 0.14 * span)
    handles = [
        Line2D(
            [0], [0], marker=POLICY_MARKERS[policy], linestyle="none",
            markersize=5, markerfacecolor=POLICY_COLORS[policy],
            markeredgecolor="black", markeredgewidth=0.4,
            label=POLICY_LABELS[policy],
        )
        for policy in POLICY_ORDER
    ]

    _style()
    figure, axes = plt.subplots(3, 2, figsize=(7.2, 8.0), sharex=True)
    for axis, model_name in zip(axes.flat[:5], MODEL_ORDER, strict=True):
        _draw_fixed_model_policy_axis(
            axis, data, model_name, task_order=task_order,
            annotate=False, x_limits=x_limits
        )
    axes.flat[5].axis("off")
    axes.flat[5].legend(handles=handles, loc="center", title="Acquisition policy")
    axes.flat[5].text(
        0.5,
        0.28,
        "Each panel fixes the predictor.\nBlack outline marks the lowest AULC\nwithin each task and model.",
        transform=axes.flat[5].transAxes,
        ha="center",
        va="center",
        fontsize=6.2,
        linespacing=1.35,
    )
    figure.suptitle("Three acquisition policies compared within each predictive model", y=0.995)
    figure.tight_layout(rect=(0, 0, 1, 0.985), h_pad=1.0, w_pad=1.3)
    _save(figure, main_figures / "figure_fixed_model_policy_comparison")


def _task_trajectory_source(
    runs: pd.DataFrame,
    budget_anchors: tuple[float, ...],
) -> pd.DataFrame:
    required = {
        "trajectory_id",
        "task_id",
        "loco_cluster",
        "partition_seed",
        "model_name",
        "policy",
        "budget_count",
        "budget_fraction",
        "pool_size_initial",
        "relative_mae",
    }
    missing = required.difference(runs.columns)
    if missing:
        raise ValueError(f"model acquisition runs are missing columns: {sorted(missing)}")

    trajectory_columns = [
        "trajectory_id",
        "task_id",
        "loco_cluster",
        "partition_seed",
        "model_name",
        "policy",
        "pool_size_initial",
    ]
    trajectories = runs[trajectory_columns].drop_duplicates()
    if len(trajectories) != runs["trajectory_id"].nunique():
        raise ValueError("trajectory metadata are not constant across acquisition budgets")
    anchors = pd.DataFrame(
        {
            "round": np.arange(len(budget_anchors), dtype=int),
            "budget_anchor": np.asarray(budget_anchors, dtype=float),
        }
    )
    expanded = trajectories.merge(anchors, how="cross")
    expanded["budget_count"] = np.ceil(
        expanded["budget_anchor"] * expanded["pool_size_initial"]
    ).astype(int)

    metrics = runs[
        ["trajectory_id", "budget_count", "budget_fraction", "relative_mae"]
    ].copy()
    if metrics.duplicated(["trajectory_id", "budget_count"]).any():
        raise ValueError("trajectory budget counts are not unique")
    expanded = expanded.merge(
        metrics,
        on=["trajectory_id", "budget_count"],
        how="left",
        validate="many_to_one",
    )
    if expanded[["budget_fraction", "relative_mae"]].isna().any().any():
        raise ValueError("configured budget anchor has no matching trained state")

    block_keys = [
        "task_id",
        "loco_cluster",
        "partition_seed",
        "model_name",
        "policy",
        "round",
        "budget_anchor",
    ]
    block = expanded.groupby(block_keys, as_index=False).agg(
        relative_mae=("relative_mae", "mean"),
        actual_budget_fraction=("budget_fraction", "mean"),
        acquisition_repeat_count=("trajectory_id", "nunique"),
    )

    records: list[dict[str, object]] = []
    task_keys = ["task_id", "model_name", "policy", "round", "budget_anchor"]
    for keys, group in block.groupby(task_keys, sort=True):
        values = group["relative_mae"].to_numpy(dtype=float)
        ci_low, ci_high = _bootstrap_ci(
            values,
            seed=BOOTSTRAP_SEED + int(keys[3]),
        )
        records.append(
            {
                "task_id": keys[0],
                "model_name": keys[1],
                "policy": keys[2],
                "round": int(keys[3]),
                "budget_anchor": float(keys[4]),
                "mean_actual_budget_fraction": float(group["actual_budget_fraction"].mean()),
                "mean_relative_mae": float(values.mean()),
                "sd_relative_mae": float(values.std(ddof=1)),
                "ci_low": ci_low,
                "ci_high": ci_high,
                "block_count": int(len(group)),
                "raw_trajectory_count": int(group["acquisition_repeat_count"].sum()),
                "repeat_count_per_block": int(group["acquisition_repeat_count"].max()),
            }
        )
    return pd.DataFrame.from_records(records)


def _task_trajectory_figures(
    runs: pd.DataFrame,
    source: Path,
    figures: Path,
    budget_anchors: tuple[float, ...],
) -> None:
    data = _task_trajectory_source(runs, budget_anchors)
    data.to_csv(source / "figure_task_policy_trajectories_by_model.csv", index=False)

    task_limits: dict[str, tuple[float, float]] = {}
    for task_id, group in data.groupby("task_id"):
        minimum = float(group["mean_relative_mae"].min())
        maximum = max(1.0, float(group["mean_relative_mae"].max()))
        span = max(maximum - minimum, 0.08)
        task_limits[str(task_id)] = (
            max(0.0, minimum - 0.08 * span),
            maximum + 0.08 * span,
        )

    observed_tasks = set(data["task_id"].astype(str))
    task_order = tuple(
        [task_id for task_id in TASK_ORDER if task_id in observed_tasks]
        + sorted(observed_tasks.difference(TASK_ORDER))
    )
    for model_name in MODEL_ORDER:
        model = data[data["model_name"].eq(model_name)].copy()
        if model.empty:
            continue
        _style()
        figure, axes = plt.subplots(2, 4, figsize=(7.2, 4.45), sharex=True)
        for axis, task_id in zip(axes.flat, task_order, strict=True):
            task = model[model["task_id"].eq(task_id)]
            for policy in POLICY_ORDER:
                curve = task[task["policy"].eq(policy)].sort_values("round")
                axis.plot(
                    curve["budget_anchor"],
                    curve["mean_relative_mae"],
                    marker="o",
                    markersize=2.7,
                    linewidth=1.05,
                    color=POLICY_COLORS[policy],
                    label=POLICY_LABELS[policy],
                )
            axis.axhline(
                1.0,
                color="#B8B8B8",
                linewidth=0.55,
                linestyle="--",
                zorder=0,
            )
            axis.set_title(TASK_LABELS.get(task_id, task_id), fontsize=7.2)
            axis.set_xlim(-0.015, max(budget_anchors) + 0.015)
            axis.set_ylim(*task_limits[task_id])
            axis.set_xticks(budget_anchors)
            axis.set_xticklabels(
                [f"{100 * value:.0f}" for value in budget_anchors],
                rotation=30,
                ha="right",
                fontsize=5.5,
            )
            axis.set_xlabel("Budget (% pool)")
            axis.set_ylabel("Relative evaluation MAE")
            axis.grid(alpha=0.18)
        axes.flat[0].legend(loc="best", fontsize=5.4)
        figure.suptitle(
            f"{MODEL_LABELS[model_name]}: task-level acquisition trajectories",
            y=0.995,
            fontsize=9,
        )
        figure.text(
            0.5,
            0.004,
            "Equal-weight mean over 5 LOCO folds x 3 pool partitions; "
            "random repeats are averaged within each block first. "
            "Predictions use the 10-member committee mean.",
            ha="center",
            fontsize=5.6,
        )
        figure.tight_layout(rect=(0, 0.035, 1, 0.97), w_pad=1.0, h_pad=1.1)
        _save(figure, figures / f"figure_task_policy_trajectories_{model_name}")


def _task_balanced_curves(runs: pd.DataFrame, ranking: pd.DataFrame) -> pd.DataFrame:
    top = ranking.head(4)[["model_name", "policy"]]
    selected = runs.merge(top, on=["model_name", "policy"], how="inner")
    block_keys = ["task_id", "loco_cluster", "partition_seed", "model_name", "policy", "round"]
    block = selected.groupby(block_keys, as_index=False).agg(
        budget_fraction=("budget_fraction", "mean"), t0_nmae=("t0_nmae", "mean")
    )
    task = block.groupby(["task_id", "model_name", "policy", "round"], as_index=False).agg(
        budget_fraction=("budget_fraction", "mean"), t0_nmae=("t0_nmae", "mean")
    )
    records = []
    for key, group in task.groupby(["model_name", "policy", "round"]):
        low, high = _bootstrap_ci(group["t0_nmae"].to_numpy(), BOOTSTRAP_SEED + int(key[2]))
        records.append(
            {
                "model_name": key[0], "policy": key[1], "round": int(key[2]),
                "mean_budget_fraction": float(group["budget_fraction"].mean()),
                "mean_t0_nmae": float(group["t0_nmae"].mean()),
                "ci_low": low, "ci_high": high, "task_count": group["task_id"].nunique(),
            }
        )
    return pd.DataFrame(records)


def _trajectory_figure(runs: pd.DataFrame, ranking: pd.DataFrame, source: Path, figures: Path) -> None:
    curves = _task_balanced_curves(runs, ranking)
    curves.to_csv(source / "figure_top_combination_trajectories.csv", index=False)
    _style()
    fig, ax = plt.subplots(figsize=(4.3, 2.8))
    for (model_name, policy), group in curves.groupby(["model_name", "policy"]):
        group = group.sort_values("round")
        color = MODEL_COLORS[model_name]
        label = f"{MODEL_LABELS[model_name]} | {POLICY_LABELS[policy]}"
        ax.plot(group["mean_budget_fraction"], group["mean_t0_nmae"], marker=POLICY_MARKERS[policy], ms=3, lw=1.2, color=color, label=label)
        ax.fill_between(group["mean_budget_fraction"], group["ci_low"], group["ci_high"], color=color, alpha=0.10, linewidth=0)
    ax.set(xlabel="Acquired fraction of pool", ylabel="Task-balanced T0-NMAE", title="Top tested combinations across acquisition budgets")
    ax.grid(alpha=0.18)
    ax.legend(fontsize=6)
    fig.tight_layout()
    _save(fig, figures / "figure_top_combination_trajectories")


def _closure_improvement_data(runs: pd.DataFrame) -> pd.DataFrame:
    final = runs.sort_values("budget_fraction").groupby("trajectory_id", as_index=False).tail(1).copy()
    final["mae_improvement"] = 1.0 - final["relative_mae"]
    block_keys = ["task_id", "loco_cluster", "partition_seed", "model_name", "policy"]
    block = final.groupby(block_keys, as_index=False)[["wx_closure", "mae_improvement"]].mean()
    return block.groupby(["task_id", "model_name", "policy"], as_index=False)[["wx_closure", "mae_improvement"]].mean()


def _closure_figure(runs: pd.DataFrame, source: Path, figures: Path) -> None:
    data = _closure_improvement_data(runs)
    data.to_csv(source / "figure_closure_vs_mae_improvement.csv", index=False)
    _style()
    fig, ax = plt.subplots(figsize=(4.0, 3.2))
    for (model_name, policy), group in data.groupby(["model_name", "policy"]):
        ax.scatter(group["wx_closure"], group["mae_improvement"], s=14, alpha=0.35,
                   color=MODEL_COLORS[model_name], marker=POLICY_MARKERS[policy])
        ax.scatter(group["wx_closure"].mean(), group["mae_improvement"].mean(), s=45,
                   color=MODEL_COLORS[model_name], marker=POLICY_MARKERS[policy], edgecolor="black", linewidth=0.5,
                   label=f"{MODEL_LABELS[model_name]} | {POLICY_LABELS[policy]}")
    ax.axhline(0, color="#A8A8A8", lw=0.7)
    ax.axvline(0, color="#A8A8A8", lw=0.7)
    ax.set(xlabel=r"Fixed-reference $W_x$ closure", ylabel="Final MAE improvement", title="Transport-gap closure does not guarantee error reduction")
    ax.grid(alpha=0.16)
    # Encode the two factors separately.  A 15-entry legend is difficult to
    # read at journal size and obscures the diagnostic relationship.
    model_handles = [
        Line2D([0], [0], marker="o", linestyle="none", markersize=5,
               markerfacecolor=MODEL_COLORS[model], markeredgecolor="black",
               markeredgewidth=0.35, label=MODEL_LABELS[model])
        for model in MODEL_ORDER
    ]
    policy_handles = [
        Line2D([0], [0], marker=POLICY_MARKERS[policy], linestyle="none",
               markersize=5, color="#4A4A4A", label=POLICY_LABELS[policy])
        for policy in POLICY_ORDER
    ]
    first_legend = ax.legend(handles=model_handles, title="Model", fontsize=5.2,
                             title_fontsize=5.4, loc="upper left", frameon=False)
    ax.add_artist(first_legend)
    ax.legend(handles=policy_handles, title="Policy", fontsize=5.2,
              title_fontsize=5.4, loc="lower right", frameon=False)
    fig.tight_layout()
    _save(fig, figures / "figure_closure_vs_mae_improvement")


def _loto_figure(loto: pd.DataFrame, source: Path, figures: Path) -> None:
    loto.to_csv(source / "figure_leave_one_task_out_stability.csv", index=False)
    counts = loto["selected_combination"].value_counts().sort_values(ascending=True)
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.8), gridspec_kw={"width_ratios": [1.1, 1.5]})
    axes[0].barh(range(len(counts)), counts.to_numpy(), color="#7884B4")
    axes[0].set_yticks(range(len(counts)), [value.replace("__", " | ") for value in counts.index])
    axes[0].set(xlabel="Selections among 8 omissions", title="Selection frequency")
    ordered = loto.sort_values("heldout_task")
    axes[1].scatter(ordered["heldout_rank"], np.arange(len(ordered)), color="#484878", s=25)
    axes[1].set_yticks(np.arange(len(ordered)), ordered["heldout_task"])
    axes[1].set(xlabel="Rank on held-out task (1 = best)", title="Out-of-task check")
    axes[1].set_xlim(0.5, 15.5)
    axes[1].grid(axis="x", alpha=0.2)
    fig.tight_layout(w_pad=1.6)
    _save(fig, figures / "figure_leave_one_task_out_stability")


def _write_contract(root: Path) -> None:
    (root / "model_comparison_figure_contract.md").write_text(
        """# Model-comparison figure contract

Core conclusion: Predictive-model choice can change the observed value of WaX-guided acquisition, and improved fixed-reference transport closure must be evaluated separately from MAE improvement.

- Figure archetype: quantitative grid.
- Backend: Python/matplotlib only.
- Target output: journal-width 600-dpi PNG only.
- Hero evidence: five fixed-model panels comparing WaX, uncertainty and random on the same eight tasks.
- Validation evidence: predefined WaX contrasts, cross-model ranking, top-combination trajectories and leave-one-task-out selection.
- Mechanistic boundary: closure-versus-MAE plot tests association only; it is not a causal transport-to-error claim.
- Statistics: eight tasks are the inference units; task bootstrap 95% intervals, exact sign-flip tests and Holm correction are reported for ten predefined contrasts.
- Source data: one CSV per figure is stored under `source_data`.
- Reviewer risks: only tested configurations can be ranked; n=8 tasks limits precision; random repeats are averaged before task-level inference; no failed run may be omitted.
""",
        encoding="utf-8",
    )


def _update_review(config: ModelComparisonConfig, tables: dict[str, pd.DataFrame]) -> None:
    report = config.project_root / "WAX_latest_results_review.md"
    existing = report.read_text(encoding="utf-8") if report.is_file() else "# WaX latest results review\n"
    ranking = tables["combination_ranking"]
    effects = tables["predefined_policy_effects"]
    best = ranking.iloc[0]
    lines = [
        "<!-- MODEL_COMPARISON_START -->",
        "## 多模型 acquisition 对比",
        "",
        f"完整设计比较了 8 个任务、5 个 LOCO folds、3 个固定 pool partitions 上的 15 个已测试 model-policy 组合。"
        f"在这些限定配置中，观察到的最佳组合是 **{MODEL_LABELS[best.model_name]} + {POLICY_LABELS[best.policy]}** "
        f"（task-balanced T0-NMAE AULC {best.mean_t0_nmae_aulc:.4f}；平均任务 rank {best.average_rank:.2f}）。"
        "这只是限定实验范围内的经验排序，不构成普遍最优模型的主张。",
        "",
        "10 个预定义 WaX contrasts 使用 relative-MAE AULC；差值为负表示 WaX 更优：",
        "",
    ]
    for row in effects.itertuples():
        lines.append(
            f"- {MODEL_LABELS[row.model_name]}：WaX vs {POLICY_LABELS[row.comparator]} = {row.mean_difference:+.4f} "
            f"（task-bootstrap 95% CI {row.ci_low:+.4f} 至 {row.ci_high:+.4f}；WaX wins {row.wax_wins}/8；"
            f"exact sign-flip Holm-adjusted p = {row.sign_flip_p_holm:.4f}）。"
        )
    lines.extend(
        [
            "",
            "固定模型比较必须在同一个 predictor 内对照 WaX、uncertainty 和 random。"
            "图中每个 panel 固定一个模型，每个任务中黑色描边标记该模型下 relative-MAE AULC 最低的策略。",
            "",
            "![固定模型下的三策略比较](output/acquisition/model_comparison/figures/main/figure_fixed_model_policy_comparison.png)",
        ]
    )
    lines.extend(
        [
            "",
            "closure-versus-MAE 图刻意作为诊断图：一种配置可以缩小 fixed-reference feature-space transport distance，"
            "但不一定降低 prediction error。WaX score 仍只是当前 round 内的 sample transport intensity，"
            "不是误差概率或 expected utility。",
            "",
            "![预定义 policy effects](output/acquisition/model_comparison/figures/supporting/figure_predefined_policy_forest.png)",
            "",
            "![Transport closure 与 MAE 改善](output/acquisition/model_comparison/figures/main/figure_closure_vs_mae_improvement.png)",
            "",
            "数据入口：`model_policy_aulc.csv`、`predefined_policy_effects.csv`、`combination_ranking.csv`、"
            "`leave_one_task_out_selection.csv`，以及 `source_data` 下逐图 CSV 文件。",
            "<!-- MODEL_COMPARISON_END -->",
        ]
    )
    section = "\n".join(lines)
    start = "<!-- MODEL_COMPARISON_START -->"
    end = "<!-- MODEL_COMPARISON_END -->"
    if start in existing and end in existing:
        prefix, remainder = existing.split(start, 1)
        _, suffix = remainder.split(end, 1)
        updated = prefix.rstrip() + "\n\n" + section + suffix
    else:
        updated = existing.rstrip() + "\n\n" + section + "\n"
    report.write_text(updated, encoding="utf-8")


def generate_model_comparison_report(
    config: ModelComparisonConfig,
    *,
    update_review: bool = True,
) -> Path:
    root = config.output_dir
    failures = pd.read_csv(root / "failure_log.csv")
    if not failures.empty:
        raise RuntimeError("report generation requires an empty failure log")
    runs = pd.read_csv(root / "model_acquisition_runs.csv")
    if runs["trajectory_id"].nunique() != config.expected_trajectory_count:
        raise RuntimeError("report generation requires all 3,000 trajectories")
    tables = build_statistics(root)
    figures = root / "figures"
    main_figures = figures / "main"
    supporting_figures = figures / "supporting"
    task_trajectory_figures = figures / "task_trajectories_by_model"
    source = root / "source_data"
    for directory in (
        figures,
        main_figures,
        supporting_figures,
        task_trajectory_figures,
    ):
        directory.mkdir(exist_ok=True)
    source.mkdir(exist_ok=True)
    _forest_figure(tables["predefined_policy_effects"], source, supporting_figures)
    _fixed_model_policy_figures(tables["model_policy_aulc"], source, main_figures)
    _closure_figure(runs, source, main_figures)
    _task_trajectory_figures(
        runs,
        source,
        task_trajectory_figures,
        config.budgets.fractions,
    )
    _write_contract(root)
    atomic_json(
        root / "model_comparison_statistics.json",
        {
            "trajectory_count": int(runs["trajectory_id"].nunique()),
            "task_count": int(runs["task_id"].nunique()),
            "model_count": int(runs["model_name"].nunique()),
            "policy_count": int(runs["policy"].nunique()),
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "inference_unit": "task",
            "predefined_contrast_count": 10,
            "fixed_model_policy_figure_count": 1,
            "retained_figure_count": 8,
            "multiplicity_correction": "Holm family-wise correction",
        },
    )
    if update_review:
        _update_review(config, tables)
    return root


def validate_reporting_outputs(config: ModelComparisonConfig) -> dict[str, Any]:
    root = config.output_dir
    expected_tables = [
        "model_policy_aulc.csv", "predefined_policy_effects.csv", "combination_ranking.csv",
        "leave_one_task_out_selection.csv",
    ]
    expected_figures = [
        "supporting/figure_predefined_policy_forest",
        "main/figure_closure_vs_mae_improvement",
        "main/figure_fixed_model_policy_comparison",
        "task_trajectories_by_model/figure_task_policy_trajectories_sklearn_rf",
        "task_trajectories_by_model/figure_task_policy_trajectories_xgboost",
        "task_trajectories_by_model/figure_task_policy_trajectories_lightgbm",
        "task_trajectories_by_model/figure_task_policy_trajectories_catboost",
        "task_trajectories_by_model/figure_task_policy_trajectories_mlp",
    ]
    missing = [name for name in expected_tables if not (root / name).is_file()]
    missing.extend(
        f"figures/{name}.{extension}"
        for name in expected_figures for extension in ("png",)
        if not (root / "figures" / f"{name}.{extension}").is_file()
    )
    if missing:
        raise RuntimeError(f"missing reporting outputs: {missing}")
    effects = pd.read_csv(root / "predefined_policy_effects.csv")
    ranking = pd.read_csv(root / "combination_ranking.csv")
    loto = pd.read_csv(root / "leave_one_task_out_selection.csv")
    if len(effects) != 10 or len(ranking) != 15 or len(loto) != 8:
        raise RuntimeError("reporting table cardinality is invalid")
    if not effects["sign_flip_p_holm"].between(0, 1).all():
        raise RuntimeError("Holm-adjusted p-values are outside [0, 1]")
    return {
        "table_count": len(expected_tables),
        "figure_family_count": len(expected_figures),
        "export_count": len(expected_figures),
    }
