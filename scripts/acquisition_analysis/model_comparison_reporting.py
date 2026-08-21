from __future__ import annotations

import itertools
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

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
POLICY_DODGE = {"wax_contribution": -0.004, "uncertainty": 0.0, "random": 0.004}
TASK_ORDER = (
    "al_uts", "hea_el", "hea_uts", "matbench_steel_ys",
    "steel_el", "steel_uts", "ti_el", "ti_uts",
)
TASK_LABELS = {
    "al_uts": "Al UTS", "hea_el": "HEA El", "hea_uts": "HEA UTS",
    "matbench_steel_ys": "Matbench Steel YS", "steel_el": "Steel El",
    "steel_uts": "Steel UTS", "ti_el": "Ti El", "ti_uts": "Ti UTS",
}
TASK_LINESTYLES = {
    "al_uts": (0, (1, 1)),
    "hea_el": (0, (5, 1)),
    "hea_uts": (0, (3, 1, 1, 1)),
    "matbench_steel_ys": (0, (5, 1, 1, 1)),
    "steel_el": (0, (2, 1)),
    "steel_uts": (0, (4, 1, 1, 1, 1, 1)),
    "ti_el": (0, (1, 1, 3, 1)),
    "ti_uts": (0, (6, 1, 2, 1)),
}
BOOTSTRAP_SEED = 314159
BOOTSTRAP_REPLICATES = 10_000
TEST_SET_FIELDS = {
    "ood_evaluation": ("mae", "relative_evaluation_mae"),
    "randcv_test": ("randcv_mae", "relative_randcv_mae"),
}
TEST_SET_LABELS = {
    "ood_evaluation": "OOD evaluation",
    "randcv_test": "RandCV test",
}
CLOSURE_FIELDS = {
    "ood_evaluation": "wx_evaluation_closure",
    "randcv_test": "wx_randcv_closure",
}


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
        selected = min(means[np.isclose(means, best_value)].index)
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


def build_statistics(
    root: str | Path,
    *,
    persist: bool = True,
) -> dict[str, pd.DataFrame]:
    root = Path(root)
    runs = pd.read_csv(root / "model_acquisition_runs.csv")
    trajectory = trajectory_aulc(runs)
    block, task = task_policy_aulc(trajectory)
    effects = predefined_effects(task)
    ranking, task_rank = combination_ranking(task)
    loto = leave_one_task_out(task)
    test_set_tables = build_test_set_statistics(runs)
    tables = {
        "trajectory_aulc": trajectory, "block_policy_aulc": block,
        "model_policy_aulc": task, "predefined_policy_effects": effects,
        "combination_ranking": ranking, "task_combination_ranks": task_rank,
        "leave_one_task_out_selection": loto,
        **test_set_tables,
    }
    if persist:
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


def _trajectory_partition_source(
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
        "mae",
        "randcv_mae",
        "relative_evaluation_mae",
        "relative_randcv_mae",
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
        [
            "trajectory_id",
            "budget_count",
            "budget_fraction",
            "mae",
            "randcv_mae",
            "relative_evaluation_mae",
            "relative_randcv_mae",
        ]
    ].copy()
    if metrics.duplicated(["trajectory_id", "budget_count"]).any():
        raise ValueError("trajectory budget counts are not unique")
    expanded = expanded.merge(
        metrics,
        on=["trajectory_id", "budget_count"],
        how="left",
        validate="many_to_one",
    )
    required_metrics = [
        "budget_fraction",
        "mae",
        "randcv_mae",
        "relative_evaluation_mae",
        "relative_randcv_mae",
    ]
    if expanded[required_metrics].isna().any().any():
        raise ValueError("configured budget anchor has no matching trained state")

    split_frames = []
    for evaluation_split, (raw_column, relative_column) in TEST_SET_FIELDS.items():
        selected = expanded.copy()
        selected["evaluation_split"] = evaluation_split
        selected["raw_mae"] = selected[raw_column]
        selected["relative_mae"] = selected[relative_column]
        split_frames.append(selected)
    expanded = pd.concat(split_frames, ignore_index=True)

    block_keys = [
        "task_id",
        "loco_cluster",
        "partition_seed",
        "model_name",
        "policy",
        "round",
        "budget_anchor",
        "evaluation_split",
    ]
    block = expanded.groupby(block_keys, as_index=False).agg(
        raw_mae=("raw_mae", "mean"),
        relative_mae=("relative_mae", "mean"),
        actual_budget_fraction=("budget_fraction", "mean"),
        acquisition_repeat_count=("trajectory_id", "nunique"),
    )
    return block.sort_values(block_keys).reset_index(drop=True)


def _fold_task_trajectory_source(
    runs: pd.DataFrame,
    budget_anchors: tuple[float, ...],
) -> pd.DataFrame:
    block = _trajectory_partition_source(runs, budget_anchors)
    output = block.rename(
        columns={
            "raw_mae": "mean_raw_mae",
            "relative_mae": "mean_relative_mae",
            "actual_budget_fraction": "mean_actual_budget_fraction",
        }
    )
    columns = [
        "task_id",
        "loco_cluster",
        "partition_seed",
        "model_name",
        "policy",
        "round",
        "budget_anchor",
        "evaluation_split",
        "mean_actual_budget_fraction",
        "mean_raw_mae",
        "mean_relative_mae",
        "acquisition_repeat_count",
    ]
    return output.loc[:, columns].reset_index(drop=True)


def _task_trajectory_source(
    runs: pd.DataFrame,
    budget_anchors: tuple[float, ...],
) -> pd.DataFrame:
    block = _trajectory_partition_source(runs, budget_anchors)

    fold_keys = [
        "task_id",
        "loco_cluster",
        "model_name",
        "policy",
        "round",
        "budget_anchor",
        "evaluation_split",
    ]
    fold = block.groupby(fold_keys, as_index=False).agg(
        raw_mae=("raw_mae", "mean"),
        relative_mae=("relative_mae", "mean"),
        actual_budget_fraction=("actual_budget_fraction", "mean"),
        partition_count=("partition_seed", "nunique"),
        raw_trajectory_count=("acquisition_repeat_count", "sum"),
        repeat_count_per_block=("acquisition_repeat_count", "max"),
    )

    records: list[dict[str, object]] = []
    task_keys = [
        "task_id",
        "model_name",
        "policy",
        "round",
        "budget_anchor",
        "evaluation_split",
    ]
    for keys, group in fold.groupby(task_keys, sort=True):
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
                "evaluation_split": str(keys[5]),
                "mean_actual_budget_fraction": float(group["actual_budget_fraction"].mean()),
                "mean_raw_mae": float(group["raw_mae"].mean()),
                "mean_relative_mae": float(values.mean()),
                "sd_relative_mae": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "fold_count": int(group["loco_cluster"].nunique()),
                "block_count": int(group["partition_count"].sum()),
                "raw_trajectory_count": int(group["raw_trajectory_count"].sum()),
                "repeat_count_per_block": int(group["repeat_count_per_block"].max()),
            }
        )
    return pd.DataFrame.from_records(records)


def _closure_fold_level(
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
        *CLOSURE_FIELDS.values(),
    }
    missing = sorted(required.difference(runs.columns))
    if missing:
        raise ValueError(f"model acquisition runs are missing closure columns: {missing}")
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
    metric_columns = [
        "trajectory_id",
        "budget_count",
        "budget_fraction",
        *CLOSURE_FIELDS.values(),
    ]
    metrics = runs[metric_columns].copy()
    if metrics.duplicated(["trajectory_id", "budget_count"]).any():
        raise ValueError("trajectory budget counts are not unique")
    expanded = expanded.merge(
        metrics,
        on=["trajectory_id", "budget_count"],
        how="left",
        validate="many_to_one",
    )
    if expanded[["budget_fraction", *CLOSURE_FIELDS.values()]].isna().any().any():
        raise ValueError("configured budget anchor has no matching closure state")
    split_frames = []
    for evaluation_split, closure_column in CLOSURE_FIELDS.items():
        selected = expanded.copy()
        selected["evaluation_split"] = evaluation_split
        selected["closure"] = selected[closure_column]
        split_frames.append(selected)
    expanded = pd.concat(split_frames, ignore_index=True)

    block_keys = [
        "task_id",
        "loco_cluster",
        "partition_seed",
        "model_name",
        "policy",
        "round",
        "budget_anchor",
        "evaluation_split",
    ]
    block = expanded.groupby(block_keys, as_index=False).agg(
        closure=("closure", "mean"),
        actual_budget_fraction=("budget_fraction", "mean"),
        acquisition_repeat_count=("trajectory_id", "nunique"),
    )
    partition_keys = [
        "task_id",
        "loco_cluster",
        "partition_seed",
        "policy",
        "round",
        "budget_anchor",
        "evaluation_split",
    ]
    partition = block.groupby(partition_keys, as_index=False).agg(
        closure=("closure", "mean"),
        actual_budget_fraction=("actual_budget_fraction", "mean"),
        model_count=("model_name", "nunique"),
        raw_trajectory_count=("acquisition_repeat_count", "sum"),
    )
    fold_keys = [
        "task_id",
        "loco_cluster",
        "policy",
        "round",
        "budget_anchor",
        "evaluation_split",
    ]
    fold = partition.groupby(fold_keys, as_index=False).agg(
        closure=("closure", "mean"),
        actual_budget_fraction=("actual_budget_fraction", "mean"),
        partition_count=("partition_seed", "nunique"),
        model_count=("model_count", "max"),
        raw_trajectory_count=("raw_trajectory_count", "sum"),
    )
    return fold.sort_values(fold_keys).reset_index(drop=True)


def _fold_closure_source(
    runs: pd.DataFrame,
    budget_anchors: tuple[float, ...],
) -> pd.DataFrame:
    fold = _closure_fold_level(runs, budget_anchors)
    task = fold.rename(
        columns={
            "closure": "mean_closure",
            "actual_budget_fraction": "mean_actual_budget_fraction",
        }
    ).copy()
    task.insert(0, "aggregation_level", "task_fold")
    task["sd_closure"] = np.nan
    task["ci_low"] = np.nan
    task["ci_high"] = np.nan
    task["task_count"] = 1
    task["fold_count"] = 1

    summary_records: list[dict[str, object]] = []
    summary_keys = [
        "loco_cluster",
        "policy",
        "round",
        "budget_anchor",
        "evaluation_split",
    ]
    for keys, group in task.groupby(summary_keys, sort=True):
        values = group["mean_closure"].to_numpy(dtype=float)
        split_index = tuple(TEST_SET_FIELDS).index(str(keys[4]))
        low, high = _bootstrap_ci(
            values,
            seed=(
                BOOTSTRAP_SEED
                + 1_000
                + 100 * split_index
                + 10 * int(keys[0])
                + int(keys[2])
            ),
        )
        summary_records.append(
            {
                "aggregation_level": "fold_task_balanced",
                "task_id": "__task_balanced__",
                "loco_cluster": int(keys[0]),
                "policy": str(keys[1]),
                "round": int(keys[2]),
                "budget_anchor": float(keys[3]),
                "evaluation_split": str(keys[4]),
                "mean_actual_budget_fraction": float(
                    group["mean_actual_budget_fraction"].mean()
                ),
                "mean_closure": float(values.mean()),
                "sd_closure": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                "ci_low": low,
                "ci_high": high,
                "task_count": int(group["task_id"].nunique()),
                "fold_count": 1,
                "partition_count": int(group["partition_count"].sum()),
                "model_count": int(group["model_count"].max()),
                "raw_trajectory_count": int(group["raw_trajectory_count"].sum()),
            }
        )
    columns = [
        "aggregation_level",
        "task_id",
        "loco_cluster",
        "policy",
        "round",
        "budget_anchor",
        "evaluation_split",
        "mean_actual_budget_fraction",
        "mean_closure",
        "sd_closure",
        "ci_low",
        "ci_high",
        "task_count",
        "fold_count",
        "partition_count",
        "model_count",
        "raw_trajectory_count",
    ]
    return pd.concat(
        [task.loc[:, columns], pd.DataFrame.from_records(summary_records, columns=columns)],
        ignore_index=True,
    )


def _split_closure_source(
    runs: pd.DataFrame,
    budget_anchors: tuple[float, ...],
) -> pd.DataFrame:
    fold = _closure_fold_level(runs, budget_anchors)
    task_records: list[dict[str, object]] = []
    task_keys = ["task_id", "policy", "round", "budget_anchor", "evaluation_split"]
    for keys, group in fold.groupby(task_keys, sort=True):
        values = group["closure"].to_numpy(dtype=float)
        low, high = _bootstrap_ci(values, seed=BOOTSTRAP_SEED + int(keys[2]))
        task_records.append(
            {
                "aggregation_level": "task",
                "task_id": str(keys[0]),
                "policy": str(keys[1]),
                "round": int(keys[2]),
                "budget_anchor": float(keys[3]),
                "evaluation_split": str(keys[4]),
                "mean_actual_budget_fraction": float(group["actual_budget_fraction"].mean()),
                "mean_closure": float(values.mean()),
                "sd_closure": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                "ci_low": low,
                "ci_high": high,
                "task_count": 1,
                "fold_count": int(group["loco_cluster"].nunique()),
                "partition_count": int(group["partition_count"].sum()),
                "model_count": int(group["model_count"].max()),
                "raw_trajectory_count": int(group["raw_trajectory_count"].sum()),
            }
        )
    task = pd.DataFrame.from_records(task_records)
    summary_records: list[dict[str, object]] = []
    summary_keys = ["policy", "round", "budget_anchor", "evaluation_split"]
    for keys, group in task.groupby(summary_keys, sort=True):
        values = group["mean_closure"].to_numpy(dtype=float)
        low, high = _bootstrap_ci(values, seed=BOOTSTRAP_SEED + 100 + int(keys[1]))
        summary_records.append(
            {
                "aggregation_level": "task_balanced",
                "task_id": "__task_balanced__",
                "policy": str(keys[0]),
                "round": int(keys[1]),
                "budget_anchor": float(keys[2]),
                "evaluation_split": str(keys[3]),
                "mean_actual_budget_fraction": float(
                    group["mean_actual_budget_fraction"].mean()
                ),
                "mean_closure": float(values.mean()),
                "sd_closure": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                "ci_low": low,
                "ci_high": high,
                "task_count": int(group["task_id"].nunique()),
                "fold_count": int(group["fold_count"].sum()),
                "partition_count": int(group["partition_count"].sum()),
                "model_count": int(group["model_count"].max()),
                "raw_trajectory_count": int(group["raw_trajectory_count"].sum()),
            }
        )
    return pd.concat([task, pd.DataFrame.from_records(summary_records)], ignore_index=True)


def combined_test_task_policy_aulc(metrics: pd.DataFrame) -> pd.DataFrame:
    required = {
        "trajectory_id",
        "task_id",
        "loco_cluster",
        "partition_seed",
        "model_name",
        "policy",
        "acquisition_seed",
        "budget_fraction",
        "relative_combined_mae",
    }
    missing = sorted(required.difference(metrics.columns))
    if missing:
        raise ValueError(f"combined-test metrics are missing columns: {missing}")
    identity = [
        "trajectory_id",
        "task_id",
        "loco_cluster",
        "partition_seed",
        "model_name",
        "policy",
        "acquisition_seed",
    ]
    records = []
    for keys, group in metrics.groupby(identity, dropna=False):
        records.append(
            {
                **dict(zip(identity, keys, strict=True)),
                "relative_combined_mae_aulc": _trapezoid(
                    group["relative_combined_mae"].to_numpy(dtype=float),
                    group["budget_fraction"].to_numpy(dtype=float),
                ),
            }
        )
    trajectory = pd.DataFrame.from_records(records)
    if trajectory["relative_combined_mae_aulc"].isna().any():
        raise RuntimeError("one or more combined-test trajectories have insufficient AULC points")
    block_keys = ["task_id", "loco_cluster", "partition_seed", "model_name", "policy"]
    block = trajectory.groupby(block_keys, as_index=False).agg(
        relative_combined_mae_aulc=("relative_combined_mae_aulc", "mean"),
        acquisition_repeat_count=("trajectory_id", "nunique"),
    )
    fold_keys = ["task_id", "loco_cluster", "model_name", "policy"]
    fold = block.groupby(fold_keys, as_index=False).agg(
        relative_combined_mae_aulc=("relative_combined_mae_aulc", "mean"),
        partition_count=("partition_seed", "nunique"),
        raw_trajectory_count=("acquisition_repeat_count", "sum"),
    )
    task = fold.groupby(["task_id", "model_name", "policy"], as_index=False).agg(
        relative_combined_mae_aulc=("relative_combined_mae_aulc", "mean"),
        fold_count=("loco_cluster", "nunique"),
        raw_trajectory_count=("raw_trajectory_count", "sum"),
    )
    return task.sort_values(["model_name", "task_id", "policy"]).reset_index(drop=True)


def combined_test_closure_source(
    metrics: pd.DataFrame,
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
        "wx_combined_closure",
    }
    missing = sorted(required.difference(metrics.columns))
    if missing:
        raise ValueError(f"combined-test metrics are missing columns: {missing}")
    trajectory_columns = [
        "trajectory_id",
        "task_id",
        "loco_cluster",
        "partition_seed",
        "model_name",
        "policy",
        "pool_size_initial",
    ]
    trajectories = metrics[trajectory_columns].drop_duplicates()
    if len(trajectories) != metrics["trajectory_id"].nunique():
        raise ValueError("combined-test trajectory metadata change across budgets")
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
    states = metrics[
        ["trajectory_id", "budget_count", "budget_fraction", "wx_combined_closure"]
    ].copy()
    if states.duplicated(["trajectory_id", "budget_count"]).any():
        raise ValueError("combined-test trajectory budget counts are not unique")
    expanded = expanded.merge(
        states,
        on=["trajectory_id", "budget_count"],
        how="left",
        validate="many_to_one",
    )
    if expanded[["budget_fraction", "wx_combined_closure"]].isna().any().any():
        raise ValueError("configured budget anchor has no combined closure state")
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
        closure=("wx_combined_closure", "mean"),
        actual_budget_fraction=("budget_fraction", "mean"),
        acquisition_repeat_count=("trajectory_id", "nunique"),
    )
    fold_keys = [
        "task_id",
        "loco_cluster",
        "model_name",
        "policy",
        "round",
        "budget_anchor",
    ]
    fold = block.groupby(fold_keys, as_index=False).agg(
        closure=("closure", "mean"),
        actual_budget_fraction=("actual_budget_fraction", "mean"),
        partition_count=("partition_seed", "nunique"),
        raw_trajectory_count=("acquisition_repeat_count", "sum"),
    )
    task_records: list[dict[str, object]] = []
    task_keys = ["task_id", "model_name", "policy", "round", "budget_anchor"]
    for keys, group in fold.groupby(task_keys, sort=True):
        values = group["closure"].to_numpy(dtype=float)
        low, high = _bootstrap_ci(values, seed=BOOTSTRAP_SEED + int(keys[3]))
        task_records.append(
            {
                "aggregation_level": "task",
                "task_id": str(keys[0]),
                "model_name": str(keys[1]),
                "policy": str(keys[2]),
                "round": int(keys[3]),
                "budget_anchor": float(keys[4]),
                "mean_actual_budget_fraction": float(group["actual_budget_fraction"].mean()),
                "mean_closure": float(values.mean()),
                "sd_closure": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                "ci_low": low,
                "ci_high": high,
                "task_count": 1,
                "fold_count": int(group["loco_cluster"].nunique()),
                "partition_count": int(group["partition_count"].sum()),
                "raw_trajectory_count": int(group["raw_trajectory_count"].sum()),
            }
        )
    task = pd.DataFrame.from_records(task_records)
    summary_records: list[dict[str, object]] = []
    summary_keys = ["model_name", "policy", "round", "budget_anchor"]
    for keys, group in task.groupby(summary_keys, sort=True):
        values = group["mean_closure"].to_numpy(dtype=float)
        model_index = MODEL_ORDER.index(str(keys[0]))
        low, high = _bootstrap_ci(
            values,
            seed=BOOTSTRAP_SEED + 100 + 10 * model_index + int(keys[2]),
        )
        summary_records.append(
            {
                "aggregation_level": "task_balanced",
                "task_id": "__task_balanced__",
                "model_name": str(keys[0]),
                "policy": str(keys[1]),
                "round": int(keys[2]),
                "budget_anchor": float(keys[3]),
                "mean_actual_budget_fraction": float(
                    group["mean_actual_budget_fraction"].mean()
                ),
                "mean_closure": float(values.mean()),
                "sd_closure": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                "ci_low": low,
                "ci_high": high,
                "task_count": int(group["task_id"].nunique()),
                "fold_count": int(group["fold_count"].sum()),
                "partition_count": int(group["partition_count"].sum()),
                "raw_trajectory_count": int(group["raw_trajectory_count"].sum()),
            }
        )
    return pd.concat([task, pd.DataFrame.from_records(summary_records)], ignore_index=True)


def test_set_trajectory_aulc(runs: pd.DataFrame) -> pd.DataFrame:
    required = {
        "trajectory_id",
        "manifest_id",
        "task_id",
        "loco_cluster",
        "partition_seed",
        "model_name",
        "policy",
        "acquisition_seed",
        "budget_fraction",
        "relative_evaluation_mae",
        "relative_randcv_mae",
    }
    missing = sorted(required.difference(runs.columns))
    if missing:
        raise ValueError(f"model acquisition runs are missing columns: {missing}")
    identity = [
        "trajectory_id",
        "manifest_id",
        "task_id",
        "loco_cluster",
        "partition_seed",
        "model_name",
        "policy",
        "acquisition_seed",
    ]
    records = []
    for keys, group in runs.groupby(identity, dropna=False):
        common = dict(zip(identity, keys, strict=True))
        x = group["budget_fraction"].to_numpy(dtype=float)
        for evaluation_split, (_, relative_column) in TEST_SET_FIELDS.items():
            records.append(
                {
                    **common,
                    "evaluation_split": evaluation_split,
                    "relative_mae_aulc": _trapezoid(
                        group[relative_column].to_numpy(dtype=float),
                        x,
                    ),
                }
            )
    output = pd.DataFrame.from_records(records)
    if output["relative_mae_aulc"].isna().any():
        raise RuntimeError("one or more test-set trajectories have insufficient AULC points")
    return output


def _test_set_aulc_levels(
    trajectory: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    block_keys = [
        "task_id",
        "loco_cluster",
        "partition_seed",
        "model_name",
        "policy",
        "evaluation_split",
    ]
    block = trajectory.groupby(block_keys, as_index=False).agg(
        relative_mae_aulc=("relative_mae_aulc", "mean"),
        acquisition_repeat_count=("trajectory_id", "nunique"),
    )
    fold_keys = [
        "task_id",
        "loco_cluster",
        "model_name",
        "policy",
        "evaluation_split",
    ]
    fold = block.groupby(fold_keys, as_index=False).agg(
        relative_mae_aulc=("relative_mae_aulc", "mean"),
        partition_count=("partition_seed", "nunique"),
        raw_trajectory_count=("acquisition_repeat_count", "sum"),
    )
    task_keys = ["task_id", "model_name", "policy", "evaluation_split"]
    task = fold.groupby(task_keys, as_index=False).agg(
        relative_mae_aulc=("relative_mae_aulc", "mean"),
        fold_count=("loco_cluster", "nunique"),
        raw_trajectory_count=("raw_trajectory_count", "sum"),
    )
    return block, fold, task


def _test_set_task_policy_effects(fold: pd.DataFrame) -> pd.DataFrame:
    records = []
    for (task_id, model_name, evaluation_split), group in fold.groupby(
        ["task_id", "model_name", "evaluation_split"], sort=True
    ):
        pivot = group.pivot(
            index="loco_cluster", columns="policy", values="relative_mae_aulc"
        )
        for comparator in ("random", "uncertainty"):
            difference = (
                pivot["wax_contribution"] - pivot[comparator]
            ).to_numpy(dtype=float)
            low, high = _bootstrap_ci(
                difference,
                seed=BOOTSTRAP_SEED + len(records),
            )
            records.append(
                {
                    "task_id": task_id,
                    "model_name": model_name,
                    "evaluation_split": evaluation_split,
                    "comparator": comparator,
                    "metric": "relative_mae_aulc",
                    "direction": "negative_favors_wax",
                    "fold_count": len(difference),
                    "mean_difference": float(difference.mean()),
                    "median_difference": float(np.median(difference)),
                    "ci_low": low,
                    "ci_high": high,
                    "wax_fold_wins": int(np.sum(difference < 0)),
                    "ties": int(np.sum(np.isclose(difference, 0))),
                    "wax_fold_losses": int(np.sum(difference > 0)),
                    "mean_advantage": bool(difference.mean() < 0),
                    "supported_advantage": bool(high < 0),
                }
            )
    return pd.DataFrame.from_records(records)


def _test_set_predefined_effects(task: pd.DataFrame) -> pd.DataFrame:
    records = []
    for model_name in MODEL_ORDER:
        for evaluation_split in TEST_SET_FIELDS:
            model = task[
                task["model_name"].eq(model_name)
                & task["evaluation_split"].eq(evaluation_split)
            ]
            wax = model[model["policy"].eq("wax_contribution")].set_index("task_id")
            for comparator in ("random", "uncertainty"):
                other = model[model["policy"].eq(comparator)].set_index("task_id")
                common = sorted(set(wax.index) & set(other.index))
                if len(common) != 8:
                    raise RuntimeError("test-set predefined effects require eight paired tasks")
                difference = (
                    wax.loc[common, "relative_mae_aulc"].to_numpy(dtype=float)
                    - other.loc[common, "relative_mae_aulc"].to_numpy(dtype=float)
                )
                low, high = _bootstrap_ci(
                    difference,
                    seed=BOOTSTRAP_SEED + len(records),
                )
                records.append(
                    {
                        "model_name": model_name,
                        "evaluation_split": evaluation_split,
                        "contrast": f"wax_vs_{comparator}",
                        "comparator": comparator,
                        "metric": "relative_mae_aulc",
                        "direction": "negative_favors_wax",
                        "task_count": len(common),
                        "mean_difference": float(difference.mean()),
                        "median_difference": float(np.median(difference)),
                        "ci_low": low,
                        "ci_high": high,
                        "wax_wins": int(np.sum(difference < 0)),
                        "ties": int(np.sum(np.isclose(difference, 0))),
                        "wax_losses": int(np.sum(difference > 0)),
                        "sign_flip_p_raw": _exact_sign_flip(difference),
                        "task_differences": json.dumps(
                            dict(zip(common, difference.tolist(), strict=True)),
                            sort_keys=True,
                        ),
                    }
                )
    output = pd.DataFrame.from_records(records)
    output["sign_flip_p_holm"] = _holm_adjust(output["sign_flip_p_raw"])
    output["holm_reject_0_05"] = output["sign_flip_p_holm"] < 0.05
    return output


def _test_set_final_improvement(source: pd.DataFrame) -> pd.DataFrame:
    final = (
        source.sort_values(["round", "budget_anchor"])
        .groupby(
            ["task_id", "model_name", "policy", "evaluation_split"],
            as_index=False,
        )
        .tail(1)
        .copy()
    )
    output = final[
        [
            "task_id",
            "model_name",
            "policy",
            "evaluation_split",
            "budget_anchor",
            "mean_actual_budget_fraction",
            "mean_raw_mae",
            "mean_relative_mae",
            "ci_low",
            "ci_high",
            "fold_count",
            "block_count",
            "raw_trajectory_count",
        ]
    ].copy()
    output["final_mae_improvement"] = 1.0 - output["mean_relative_mae"]
    output["mean_improved"] = output["mean_relative_mae"] < 1.0
    output["supported_improvement"] = output["ci_high"] < 1.0
    return output.sort_values(
        ["evaluation_split", "model_name", "task_id", "policy"]
    ).reset_index(drop=True)


def build_test_set_statistics(runs: pd.DataFrame) -> dict[str, pd.DataFrame]:
    trajectory = test_set_trajectory_aulc(runs)
    block, fold, task = _test_set_aulc_levels(trajectory)
    effects = _test_set_task_policy_effects(fold)
    predefined = _test_set_predefined_effects(task)
    source = _task_trajectory_source(runs, (0.0, 0.05, 0.1, 0.2, 0.4))
    final = _test_set_final_improvement(source)
    return {
        "test_set_trajectory_aulc": trajectory,
        "test_set_block_policy_aulc": block,
        "test_set_fold_policy_aulc": fold,
        "test_set_task_policy_aulc": task,
        "test_set_task_policy_effects": effects,
        "test_set_predefined_policy_effects": predefined,
        "test_set_task_final_improvement": final,
    }


def _task_trajectory_figures(
    runs: pd.DataFrame,
    source: Path,
    figures: Path,
    budget_anchors: tuple[float, ...],
) -> None:
    data = _task_trajectory_source(runs, budget_anchors)
    data.to_csv(source / "figure_task_policy_trajectories_by_model.csv", index=False)

    observed_tasks = set(data["task_id"].astype(str))
    task_order = tuple(
        [task_id for task_id in TASK_ORDER if task_id in observed_tasks]
        + sorted(observed_tasks.difference(TASK_ORDER))
    )
    for model_name in MODEL_ORDER:
        model = data[data["model_name"].eq(model_name)].copy()
        if model.empty:
            continue
        task_limits: dict[str, tuple[float, float]] = {}
        for task_id, group in model.groupby("task_id"):
            minimum = float(group["mean_relative_mae"].min())
            maximum = max(1.0, float(group["mean_relative_mae"].max()))
            span = max(maximum - minimum, 0.08)
            task_limits[str(task_id)] = (
                max(0.0, minimum - 0.10 * span),
                maximum + 0.10 * span,
            )
        _style()
        figure, axes = plt.subplots(4, 4, figsize=(10.67, 6.0), sharex=False)
        for split_index, evaluation_split in enumerate(TEST_SET_FIELDS):
            for task_index, task_id in enumerate(task_order):
                row = split_index * 2 + task_index // 4
                column = task_index % 4
                axis = axes[row, column]
                task = model[
                    model["task_id"].eq(task_id)
                    & model["evaluation_split"].eq(evaluation_split)
                ]
                for policy in POLICY_ORDER:
                    curve = task[task["policy"].eq(policy)].sort_values("round")
                    axis.plot(
                        curve["budget_anchor"],
                        curve["mean_relative_mae"],
                        marker=POLICY_MARKERS[policy],
                        markersize=2.8,
                        linewidth=1.05,
                        color=POLICY_COLORS[policy],
                        label=POLICY_LABELS[policy],
                    )
                    final = curve.iloc[-1]
                    axis.errorbar(
                        [final["budget_anchor"]],
                        [final["mean_relative_mae"]],
                        yerr=[
                            [final["mean_relative_mae"] - final["ci_low"]],
                            [final["ci_high"] - final["mean_relative_mae"]],
                        ],
                        color=POLICY_COLORS[policy],
                        capsize=1.8,
                        linewidth=0.7,
                    )
                axis.axhline(
                    1.0,
                    color="#AFAFAF",
                    linewidth=0.65,
                    linestyle="--",
                    zorder=0,
                )
                axis.set_title(TASK_LABELS.get(task_id, task_id), fontsize=7.5)
                axis.set_xlim(-0.015, max(budget_anchors) + 0.015)
                axis.set_ylim(*task_limits[task_id])
                axis.set_xticks(budget_anchors)
                axis.set_xticklabels(
                    [f"{100 * value:.0f}" for value in budget_anchors],
                    fontsize=5.8,
                )
                if row in {1, 3}:
                    axis.set_xlabel("Budget (% pool)", fontsize=6.3)
                if column == 0:
                    axis.set_ylabel(
                        f"{TEST_SET_LABELS[evaluation_split]}\nrelative MAE",
                        fontsize=6.5,
                    )
                axis.grid(alpha=0.18)
        handles = [
            Line2D(
                [0],
                [0],
                color=POLICY_COLORS[policy],
                marker=POLICY_MARKERS[policy],
                linewidth=1.05,
                markersize=3.5,
                label=POLICY_LABELS[policy],
            )
            for policy in POLICY_ORDER
        ]
        figure.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.958),
            ncol=3,
            fontsize=6.5,
        )
        figure.suptitle(
            f"{MODEL_LABELS[model_name]}: OOD and RandCV acquisition trajectories",
            y=0.995,
            fontsize=10,
        )
        figure.text(
            0.5,
            0.008,
            "Random repeats are averaged first, then 3 partitions within each of 5 LOCO folds. "
            "Final-point error bars are fold-bootstrap 95% CIs; dashed line marks budget-0 MAE.",
            ha="center",
            fontsize=5.8,
        )
        figure.tight_layout(rect=(0.025, 0.04, 1, 0.93), w_pad=0.8, h_pad=0.9)
        path = figures / f"figure_task_policy_trajectories_{model_name}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, dpi=600, facecolor="white")
        plt.close(figure)


def _fold_task_trajectory_figures(
    data: pd.DataFrame,
    figures: Path,
    budget_anchors: tuple[float, ...],
    folds: tuple[int, ...],
) -> None:
    required = {
        "task_id",
        "loco_cluster",
        "partition_seed",
        "model_name",
        "policy",
        "round",
        "budget_anchor",
        "evaluation_split",
        "mean_relative_mae",
        "acquisition_repeat_count",
    }
    missing = sorted(required.difference(data.columns))
    if missing:
        raise ValueError(f"fold trajectory source is missing columns: {missing}")
    keys = [
        "task_id",
        "loco_cluster",
        "partition_seed",
        "model_name",
        "policy",
        "round",
        "evaluation_split",
    ]
    if data.duplicated(keys).any():
        raise ValueError("fold trajectory source contains duplicate partition states")

    observed_tasks = set(data["task_id"].astype(str))
    task_order = tuple(
        [task_id for task_id in TASK_ORDER if task_id in observed_tasks]
        + sorted(observed_tasks.difference(TASK_ORDER))
    )
    limit_keys = ["model_name", "task_id", "evaluation_split"]
    limits: dict[tuple[str, str, str], tuple[float, float]] = {}
    for keys_value, group in data.groupby(limit_keys, sort=True):
        minimum = float(group["mean_relative_mae"].min())
        maximum = max(1.0, float(group["mean_relative_mae"].max()))
        span = max(maximum - minimum, 0.08)
        limits[tuple(str(value) for value in keys_value)] = (
            max(0.0, minimum - 0.10 * span),
            maximum + 0.10 * span,
        )

    figures.mkdir(parents=True, exist_ok=True)
    for model_name in MODEL_ORDER:
        model = data[data["model_name"].eq(model_name)]
        if model.empty:
            continue
        for fold_value in folds:
            selected = model[model["loco_cluster"].eq(fold_value)]
            if selected.empty:
                raise ValueError(
                    f"fold trajectory source has no rows for {model_name}, fold {fold_value}"
                )
            _style()
            figure, axes = plt.subplots(4, 4, figsize=(10.67, 6.0), sharex=False)
            for split_index, evaluation_split in enumerate(TEST_SET_FIELDS):
                for task_index, task_id in enumerate(task_order):
                    row = split_index * 2 + task_index // 4
                    column = task_index % 4
                    axis = axes[row, column]
                    task = selected[
                        selected["task_id"].eq(task_id)
                        & selected["evaluation_split"].eq(evaluation_split)
                    ]
                    for policy in POLICY_ORDER:
                        policy_data = task[task["policy"].eq(policy)]
                        for _, partition_curve in policy_data.groupby(
                            "partition_seed", sort=True
                        ):
                            partition_curve = partition_curve.sort_values("round")
                            axis.plot(
                                partition_curve["budget_anchor"],
                                partition_curve["mean_relative_mae"],
                                marker=POLICY_MARKERS[policy],
                                markersize=1.8,
                                linewidth=0.55,
                                color=POLICY_COLORS[policy],
                                alpha=0.24,
                                zorder=1,
                            )
                        mean_curve = (
                            policy_data.groupby(
                                ["round", "budget_anchor"], as_index=False
                            )["mean_relative_mae"]
                            .mean()
                            .sort_values("round")
                        )
                        axis.plot(
                            mean_curve["budget_anchor"],
                            mean_curve["mean_relative_mae"],
                            marker=POLICY_MARKERS[policy],
                            markersize=3.2,
                            linewidth=1.35,
                            color=POLICY_COLORS[policy],
                            label=POLICY_LABELS[policy],
                            zorder=3,
                        )
                    axis.axhline(
                        1.0,
                        color="#AFAFAF",
                        linewidth=0.65,
                        linestyle="--",
                        zorder=0,
                    )
                    axis.set_title(TASK_LABELS.get(task_id, task_id), fontsize=7.5)
                    axis.set_xlim(-0.015, max(budget_anchors) + 0.015)
                    axis.set_ylim(
                        *limits[(str(model_name), str(task_id), str(evaluation_split))]
                    )
                    axis.set_xticks(budget_anchors)
                    axis.set_xticklabels(
                        [f"{100 * value:.0f}" for value in budget_anchors],
                        fontsize=5.8,
                    )
                    if row in {1, 3}:
                        axis.set_xlabel("Budget (% pool)", fontsize=6.3)
                    axis.grid(alpha=0.18)
            figure.text(
                0.024,
                0.69,
                f"{TEST_SET_LABELS['ood_evaluation']} relative MAE",
                rotation=90,
                ha="center",
                va="center",
                fontsize=6.5,
            )
            figure.text(
                0.024,
                0.29,
                f"{TEST_SET_LABELS['randcv_test']} relative MAE",
                rotation=90,
                ha="center",
                va="center",
                fontsize=6.5,
            )
            handles = [
                Line2D(
                    [0],
                    [0],
                    color=POLICY_COLORS[policy],
                    marker=POLICY_MARKERS[policy],
                    linewidth=1.35,
                    markersize=3.5,
                    label=POLICY_LABELS[policy],
                )
                for policy in POLICY_ORDER
            ]
            figure.legend(
                handles=handles,
                loc="upper center",
                bbox_to_anchor=(0.5, 0.958),
                ncol=3,
                fontsize=6.5,
            )
            figure.suptitle(
                f"{MODEL_LABELS[model_name]}: held-out LOCO fold {fold_value}",
                y=0.995,
                fontsize=10,
            )
            figure.text(
                0.5,
                0.008,
                "Thin curves are the 3 partition means; bold curves are partition-balanced "
                "means. Random repeats are averaged within each partition first.",
                ha="center",
                fontsize=5.8,
            )
            figure.tight_layout(rect=(0.05, 0.04, 1, 0.93), w_pad=0.8, h_pad=0.9)
            path = figures / (
                f"figure_task_policy_trajectories_{model_name}_fold_{fold_value}.png"
            )
            figure.savefig(path, dpi=600, facecolor="white")
            plt.close(figure)


def _fold_closure_overview(
    closure: pd.DataFrame,
    output_path: Path,
    folds: tuple[int, ...],
) -> None:
    required = {
        "aggregation_level",
        "task_id",
        "loco_cluster",
        "policy",
        "round",
        "budget_anchor",
        "evaluation_split",
        "mean_closure",
        "ci_low",
        "ci_high",
        "task_count",
    }
    missing = sorted(required.difference(closure.columns))
    if missing:
        raise ValueError(f"fold closure source is missing columns: {missing}")
    task = closure[closure["aggregation_level"].eq("task_fold")]
    summary = closure[closure["aggregation_level"].eq("fold_task_balanced")]
    if set(task["loco_cluster"].astype(int)) != set(folds):
        raise ValueError("fold closure source does not contain all configured folds")
    if not summary["task_count"].eq(len(TASK_ORDER)).all():
        raise ValueError("fold closure summaries do not contain eight tasks")

    split_limits: dict[str, tuple[float, float]] = {}
    for evaluation_split in TEST_SET_FIELDS:
        split_task = task[task["evaluation_split"].eq(evaluation_split)]
        split_summary = summary[summary["evaluation_split"].eq(evaluation_split)]
        values = np.concatenate(
            [
                split_task["mean_closure"].to_numpy(dtype=float),
                split_summary["ci_low"].to_numpy(dtype=float),
                split_summary["ci_high"].to_numpy(dtype=float),
            ]
        )
        minimum = min(0.0, float(values.min()))
        maximum = max(0.0, float(values.max()))
        span = max(maximum - minimum, 0.08)
        split_limits[evaluation_split] = (
            minimum - 0.06 * span,
            maximum + 0.08 * span,
        )

    _style()
    figure, axes = plt.subplots(
        len(TEST_SET_FIELDS),
        len(folds),
        figsize=(14.4, 5.8),
        sharex=True,
        squeeze=False,
    )
    for split_index, evaluation_split in enumerate(TEST_SET_FIELDS):
        for fold_index, fold_value in enumerate(folds):
            axis = axes[split_index, fold_index]
            fold_task = task[
                task["evaluation_split"].eq(evaluation_split)
                & task["loco_cluster"].eq(fold_value)
            ]
            fold_summary = summary[
                summary["evaluation_split"].eq(evaluation_split)
                & summary["loco_cluster"].eq(fold_value)
            ]
            for task_id in TASK_ORDER:
                for policy in POLICY_ORDER:
                    curve = fold_task[
                        fold_task["task_id"].eq(task_id)
                        & fold_task["policy"].eq(policy)
                    ].sort_values("round")
                    x = curve["budget_anchor"].to_numpy(dtype=float)
                    y = curve["mean_closure"].to_numpy(dtype=float)
                    axis.plot(
                        x,
                        y,
                        color=POLICY_COLORS[policy],
                        linestyle=TASK_LINESTYLES[task_id],
                        linewidth=0.6,
                        alpha=0.22,
                        zorder=1,
                    )
                    axis.scatter(
                        x + POLICY_DODGE[policy],
                        y,
                        color=POLICY_COLORS[policy],
                        marker=POLICY_MARKERS[policy],
                        s=7,
                        alpha=0.22,
                        linewidths=0,
                        zorder=2,
                    )
            for policy in POLICY_ORDER:
                curve = fold_summary[fold_summary["policy"].eq(policy)].sort_values(
                    "round"
                )
                x = curve["budget_anchor"].to_numpy(dtype=float)
                y = curve["mean_closure"].to_numpy(dtype=float)
                axis.fill_between(
                    x,
                    curve["ci_low"].to_numpy(dtype=float),
                    curve["ci_high"].to_numpy(dtype=float),
                    color=POLICY_COLORS[policy],
                    alpha=0.09,
                    linewidth=0,
                )
                axis.plot(x, y, color=POLICY_COLORS[policy], linewidth=1.8, zorder=4)
                axis.scatter(
                    x + POLICY_DODGE[policy],
                    y,
                    color=POLICY_COLORS[policy],
                    marker=POLICY_MARKERS[policy],
                    s=27,
                    edgecolors="white",
                    linewidths=0.45,
                    zorder=5,
                )
            axis.axhline(0.0, color="#999999", linestyle="--", linewidth=0.7, zorder=0)
            axis.set_xlim(-0.015, 0.415)
            axis.set_ylim(*split_limits[evaluation_split])
            axis.set_xticks([0.0, 0.05, 0.1, 0.2, 0.4], ["0", "5", "10", "20", "40"])
            if split_index == 0:
                axis.set_title(f"Fold {fold_value}", fontsize=7.5)
            if split_index == len(TEST_SET_FIELDS) - 1:
                axis.set_xlabel("Budget (% pool)", fontsize=6.2)
            if fold_index != 0:
                axis.set_yticklabels([])
                axis.tick_params(axis="y", length=0)
            axis.grid(alpha=0.16)

    figure.text(
        0.024,
        0.66,
        f"{TEST_SET_LABELS['ood_evaluation']} $W_x$ closure",
        rotation=90,
        ha="center",
        va="center",
        fontsize=6.4,
    )
    figure.text(
        0.024,
        0.31,
        f"{TEST_SET_LABELS['randcv_test']} $W_x$ closure",
        rotation=90,
        ha="center",
        va="center",
        fontsize=6.4,
    )

    policy_handles = [
        Line2D(
            [0],
            [0],
            color=POLICY_COLORS[policy],
            marker=POLICY_MARKERS[policy],
            linewidth=1.8,
            markersize=4.2,
            label=POLICY_LABELS[policy],
        )
        for policy in POLICY_ORDER
    ]
    task_handles = [
        Line2D(
            [0],
            [0],
            color="#777777",
            linestyle=TASK_LINESTYLES[task_id],
            linewidth=1.0,
            label=TASK_LABELS[task_id],
        )
        for task_id in TASK_ORDER
    ]
    figure.legend(
        handles=policy_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        ncol=3,
        title="Acquisition policy",
        fontsize=6.5,
        title_fontsize=6.5,
    )
    figure.legend(
        handles=task_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        ncol=8,
        title="Thin curves: task-level means; bold curves and shading: eight-task mean and 95% CI",
        fontsize=5.8,
        title_fontsize=6.0,
        handlelength=2.2,
        columnspacing=1.0,
    )
    figure.suptitle("Fold-resolved fixed-reference closure", y=0.995, fontsize=10)
    figure.tight_layout(rect=(0.055, 0.09, 1, 0.90), w_pad=0.8, h_pad=1.0)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=600, facecolor="white")
    plt.close(figure)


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

Core conclusion: Acquisition policy must be judged separately on OOD evaluation and RandCV test data, using both prediction-error learning curves and fixed-reference geometric closure.

- Figure archetype: quantitative grid.
- Backend: Python/matplotlib only.
- Target output: 14.4 x 8.5 inch, 600-dpi PNG only.
- Panel a: OOD task/model/policy relative-MAE AULC; lower is better.
- Panel b: OOD fixed-reference W_x closure versus acquisition budget; higher is more closure.
- Panel c: RandCV task/model/policy relative-MAE AULC; lower is better.
- Panel d: RandCV fixed-reference W_x closure versus acquisition budget; higher is more closure.
- Supporting evidence: five model-specific figures retain all eight OOD and RandCV task trajectories.
- Combined-test evidence: OOD evaluation and RandCV test samples are concatenated before
  recomputing relative-MAE AULC and exact-OT closure; split-level results are never averaged.
- Combined-test display: panel a retains five model-specific AULC facets; panel b uses one
  closure axis, averaging models equally within each task before the eight-task policy mean.
- Fold audit: 25 model-by-fold trajectory figures retain the three partition means for every
  task and test role. Random acquisition repeats are averaged within each partition first.
- Fold closure audit: a 2 x 5 overview keeps OOD and RandCV separate; task curves average
  five models and three partitions within a fold, and bold curves average eight tasks.
- Closure definition: 1 - W_x(budget) / W_x(budget=0), with both immutable references transformed by the same T0-only frozen preprocessor.
- Statistics: random repeats are averaged before partitions, partitions before folds, and folds before task-level summaries. Eight tasks are the global inference units; exact sign-flip tests and Holm correction are reported for 20 split-specific predefined contrasts.
- Source data: AULC values are in `test_set_task_policy_aulc.csv`; plotted closure and supporting trajectories are stored under `source_data`.
- Reviewer risks: only tested configurations can be ranked; n=8 tasks limits precision; random repeats are averaged before task-level inference; no failed run may be omitted.
""",
        encoding="utf-8",
    )


def _write_test_set_summary(root: Path, tables: dict[str, pd.DataFrame]) -> None:
    final = tables["test_set_task_final_improvement"]
    effects = tables["test_set_task_policy_effects"]
    wax_final = final[final["policy"].eq("wax_contribution")].copy()
    effect_pivot = effects.pivot(
        index=["task_id", "model_name", "evaluation_split"],
        columns="comparator",
        values="mean_difference",
    ).reset_index()
    summary = wax_final.merge(
        effect_pivot,
        on=["task_id", "model_name", "evaluation_split"],
        how="left",
        validate="one_to_one",
    )
    summary = summary.sort_values(["model_name", "task_id", "evaluation_split"])
    table_lines = [
        (
            "| Model | Task | Test set | WaX final relative MAE | "
            "Budget-0 improvement | WaX - random AULC | WaX - uncertainty AULC |"
        ),
        "|---|---|---|---:|---|---:|---:|",
    ]
    for row in summary.itertuples(index=False):
        table_lines.append(
            f"| {MODEL_LABELS.get(row.model_name, row.model_name)} | "
            f"{TASK_LABELS.get(row.task_id, row.task_id)} | "
            f"{TEST_SET_LABELS[row.evaluation_split]} | "
            f"{row.mean_relative_mae:.4f} | "
            f"{'supported' if row.supported_improvement else ('mean only' if row.mean_improved else 'no')} | "
            f"{row.random:+.4f} | {row.uncertainty:+.4f} |"
        )
    lines = [
        "# Acquisition results by fixed test set",
        "",
        (
            "OOD evaluation and RandCV test metrics are normalized independently to their "
            "shared budget-0 MAE. Values below 1 indicate improvement relative to the initial "
            "model. Negative AULC differences favor WaX over the named comparator."
        ),
        "",
        *table_lines,
    ]
    lines.extend(
        [
            "",
            "## Data and figures",
            "",
            "- Raw trajectories: `model_acquisition_runs.csv` and `model_metric_summary.csv`.",
            "- Test-set AULC: `test_set_task_policy_aulc.csv`.",
            "- Task-level WaX contrasts: `test_set_task_policy_effects.csv`.",
            "- Final improvement: `test_set_task_final_improvement.csv`.",
            "- Integrated four-panel main figure: `figures/main/figure_acquisition_integrated.png`.",
            (
                "- Two-panel all-test-set AULC and closure comparison: "
                "`figures/supporting/figure_acquisition_test_set_comparison.png`."
            ),
            "- Five model figures: `figures/supporting/task_trajectories_by_model/`.",
            (
                "- Twenty-five model-by-fold trajectory figures: "
                "`figures/supporting/fold_diagnostics/trajectories_by_model/`."
            ),
            (
                "- Fold-resolved closure overview: "
                "`figures/supporting/fold_diagnostics/figure_fold_closure_overview.png`."
            ),
            (
                "- Fold source data: "
                "`source_data/figure_fold_task_policy_trajectories.csv`, "
                "`source_data/figure_fold_policy_aulc.csv`, and "
                "`source_data/figure_fold_closure.csv`."
            ),
        ]
    )
    (root / "test_set_analysis_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    figures_readme = """# Model comparison figures

The five figures under `supporting/task_trajectories_by_model/` separate the two immutable
test roles for every model and task:

- Top two rows: held-out LOCO OOD evaluation.
- Bottom two rows: in-domain RandCV test.
- Dashed line: each test set's own budget-0 MAE.
- Final error bars: fold-bootstrap 95% confidence intervals.

Only PNG figures are retained. The plotted values are stored in
`../source_data/figure_task_policy_trajectories_by_model.csv`.

The 25 figures under `supporting/fold_diagnostics/trajectories_by_model/` fix one
predictive model and one held-out LOCO fold. Each policy has three thin partition curves
and one bold partition-balanced mean. Random acquisition repeats are averaged within
each partition before those curves are drawn. The same model/task/test-role axis limits
are reused across all five fold figures.

`supporting/fold_diagnostics/figure_fold_closure_overview.png` uses a 2 x 5 layout:
OOD evaluation and RandCV test are separate rows, and folds 0-4 are separate columns.
Thin curves are task-level means after averaging repeats, models and partitions within
the fold; bold curves are eight-task means and shading is a task-bootstrap 95% CI.

The fold audit values are stored in
`../source_data/figure_fold_task_policy_trajectories.csv`,
`../source_data/figure_fold_policy_aulc.csv`, and
`../source_data/figure_fold_closure.csv`.

`supporting/figure_acquisition_test_set_comparison.png` uses a sample-level merged
test set. Panel a shows model-specific AULC recomputed from combined-test MAE. Panel b
shows one closure axis: task curves first average the five models equally, then the bold
policy curves average the eight tasks equally. Closure itself is recomputed by exact OT
against the concatenated test features.

## Per-model result index

Values below 1 indicate improvement from budget 0. Negative AULC differences
favor WaX over the named comparator.

""" + "\n".join(table_lines) + "\n"
    figures = root / "figures"
    figures.mkdir(exist_ok=True)
    (figures / "README.md").write_text(figures_readme, encoding="utf-8")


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
        (
            f"完整设计比较了 8 个任务、5 个 LOCO folds、3 个固定 pool partitions 上的 "
            f"15 个已测试 model-policy 组合。在这些限定配置中，观察到的最佳组合是 "
            f"**{MODEL_LABELS[best.model_name]} + {POLICY_LABELS[best.policy]}** "
            f"（task-balanced T0-NMAE AULC {best.mean_t0_nmae_aulc:.4f}；平均任务 "
            f"rank {best.average_rank:.2f}）。这只是限定实验范围内的经验排序，"
            "不构成普遍最优模型的主张。"
        ),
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
            (
                "固定模型比较必须在同一个 predictor 内对照 WaX、uncertainty 和 random。"
                "图中每个 panel 固定一个模型，每个任务中黑色描边标记该模型下 "
                "relative-MAE AULC 最低的策略。"
            ),
            "",
            "![固定模型下的三策略比较](output/acquisition/model_comparison/figures/main/figure_fixed_model_policy_comparison.png)",
        ]
    )
    lines.extend(
        [
            "",
            (
                "closure-versus-MAE 图刻意作为诊断图：一种配置可以缩小 "
                "fixed-reference feature-space transport distance，但不一定降低 prediction "
                "error。WaX score 仍只是当前 round 内的 sample transport intensity，不是"
                "误差概率或 expected utility。"
            ),
            "",
            "![预定义 policy effects](output/acquisition/model_comparison/figures/supporting/figure_predefined_policy_forest.png)",
            "",
            "![Transport closure 与 MAE 改善](output/acquisition/model_comparison/figures/main/figure_closure_vs_mae_improvement.png)",
            "",
            (
                "数据入口：`model_policy_aulc.csv`、`predefined_policy_effects.csv`、"
                "`combination_ranking.csv`、`leave_one_task_out_selection.csv`，以及 "
                "`source_data` 下逐图 CSV 文件。"
            ),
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
    tables = build_statistics(root, persist=False)
    figures = root / "figures"
    main_figures = figures / "main"
    supporting_figures = figures / "supporting"
    task_trajectory_figures = supporting_figures / "task_trajectories_by_model"
    fold_diagnostic_figures = supporting_figures / "fold_diagnostics"
    fold_trajectory_figures = fold_diagnostic_figures / "trajectories_by_model"
    source = root / "source_data"
    for directory in (
        figures,
        main_figures,
        supporting_figures,
        task_trajectory_figures,
        fold_diagnostic_figures,
        fold_trajectory_figures,
    ):
        directory.mkdir(parents=True, exist_ok=True)
    source.mkdir(exist_ok=True)
    tables["test_set_task_policy_aulc"].to_csv(
        source / "figure_acquisition_integrated_aulc.csv",
        index=False,
    )
    obsolete = (
        figures / "main" / "figure_closure_vs_mae_improvement.png",
        figures / "main" / "figure_fixed_model_policy_comparison.png",
        figures / "supporting" / "figure_predefined_policy_forest.png",
        *tuple((figures / "task_trajectories_by_model").glob("*.png")),
    )
    for path in obsolete:
        if path.is_file():
            path.unlink()
    for path in fold_trajectory_figures.glob("*.png"):
        path.unlink()
    closure = _split_closure_source(runs, config.budgets.fractions)
    closure.to_csv(source / "figure_acquisition_integrated_closure.csv", index=False)
    fold_trajectories = _fold_task_trajectory_source(runs, config.budgets.fractions)
    fold_trajectories.to_csv(
        source / "figure_fold_task_policy_trajectories.csv",
        index=False,
    )
    fold_aulc = tables["test_set_fold_policy_aulc"]
    fold_aulc.to_csv(source / "figure_fold_policy_aulc.csv", index=False)
    fold_closure = _fold_closure_source(runs, config.budgets.fractions)
    fold_closure.to_csv(source / "figure_fold_closure.csv", index=False)
    combined_metrics_path = source / "figure_acquisition_combined_test_metrics.csv"
    if not combined_metrics_path.is_file():
        raise FileNotFoundError(
            "combined-test source data are missing; run "
            "scripts.acquisition_analysis.recompute_combined_test_metrics first"
        )
    combined_metrics = pd.read_csv(combined_metrics_path)
    combined_aulc = combined_test_task_policy_aulc(combined_metrics)
    combined_closure = combined_test_closure_source(
        combined_metrics,
        config.budgets.fractions,
    )
    _task_trajectory_figures(
        runs,
        source,
        task_trajectory_figures,
        config.budgets.fractions,
    )
    _fold_task_trajectory_figures(
        fold_trajectories,
        fold_trajectory_figures,
        config.budgets.fractions,
        config.folds,
    )
    _fold_closure_overview(
        fold_closure,
        fold_diagnostic_figures / "figure_fold_closure_overview.png",
        config.folds,
    )
    from scripts.acquisition_analysis.integrate_acquisition_figure import (
        build_integrated_figure,
        build_test_set_comparison_figure,
        write_qa_report,
    )

    integrated = build_integrated_figure(
        tables["test_set_task_policy_aulc"],
        closure,
        main_figures / "figure_acquisition_integrated.png",
    )
    write_qa_report(
        tables["test_set_task_policy_aulc"],
        closure,
        integrated,
        root / "figure_acquisition_integrated_QA.md",
    )
    build_test_set_comparison_figure(
        combined_aulc,
        combined_closure,
        supporting_figures / "figure_acquisition_test_set_comparison.png",
    )
    _write_contract(root)
    _write_test_set_summary(root, tables)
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
            "test_set_predefined_contrast_count": 20,
            "integrated_main_figure_count": 1,
            "supporting_model_figure_count": 5,
            "supporting_test_set_figure_count": 1,
            "supporting_fold_trajectory_figure_count": 25,
            "supporting_fold_closure_figure_count": 1,
            "combined_test_definition": "sample-level OOD evaluation plus RandCV test",
            "retained_figure_count": 33,
            "multiplicity_correction": "Holm family-wise correction",
        },
    )
    if update_review:
        _update_review(config, tables)
    return root


def validate_reporting_outputs(config: ModelComparisonConfig) -> dict[str, Any]:
    root = config.output_dir
    expected_tables = [
        "source_data/figure_acquisition_integrated_aulc.csv",
        "source_data/figure_acquisition_integrated_closure.csv",
        "source_data/figure_task_policy_trajectories_by_model.csv",
        "source_data/figure_acquisition_combined_test_metrics.csv",
        "source_data/figure_fold_task_policy_trajectories.csv",
        "source_data/figure_fold_policy_aulc.csv",
        "source_data/figure_fold_closure.csv",
    ]
    expected_figures = [
        "main/figure_acquisition_integrated",
        "supporting/figure_acquisition_test_set_comparison",
        "supporting/task_trajectories_by_model/figure_task_policy_trajectories_sklearn_rf",
        "supporting/task_trajectories_by_model/figure_task_policy_trajectories_xgboost",
        "supporting/task_trajectories_by_model/figure_task_policy_trajectories_lightgbm",
        "supporting/task_trajectories_by_model/figure_task_policy_trajectories_catboost",
        "supporting/task_trajectories_by_model/figure_task_policy_trajectories_mlp",
        "supporting/fold_diagnostics/figure_fold_closure_overview",
        *[
            "supporting/fold_diagnostics/trajectories_by_model/"
            f"figure_task_policy_trajectories_{model_name}_fold_{fold_value}"
            for model_name in MODEL_ORDER
            for fold_value in config.folds
        ],
    ]
    missing = [name for name in expected_tables if not (root / name).is_file()]
    missing.extend(
        f"figures/{name}.{extension}"
        for name in expected_figures for extension in ("png",)
        if not (root / "figures" / f"{name}.{extension}").is_file()
    )
    if missing:
        raise RuntimeError(f"missing reporting outputs: {missing}")
    expected_pngs = {f"{name}.png" for name in expected_figures}
    observed_pngs = {
        path.relative_to(root / "figures").as_posix()
        for path in (root / "figures").rglob("*.png")
    }
    if observed_pngs != expected_pngs:
        raise RuntimeError(
            "figure directory must contain exactly the 33 retained PNGs: "
            f"unexpected={sorted(observed_pngs - expected_pngs)}, "
            f"missing={sorted(expected_pngs - observed_pngs)}"
        )
    forbidden = [
        path.relative_to(root).as_posix()
        for suffix in ("*.pdf", "*.svg", "*.tif", "*.tiff", "*.eps")
        for path in (root / "figures").rglob(suffix)
    ]
    if forbidden:
        raise RuntimeError(f"non-PNG figure exports are forbidden: {forbidden}")
    tables = build_statistics(root, persist=False)
    effects = tables["predefined_policy_effects"]
    ranking = tables["combination_ranking"]
    loto = tables["leave_one_task_out_selection"]
    split_trajectory = tables["test_set_trajectory_aulc"]
    split_task = tables["test_set_task_policy_aulc"]
    split_effects = tables["test_set_task_policy_effects"]
    split_final = tables["test_set_task_final_improvement"]
    split_predefined = tables["test_set_predefined_policy_effects"]
    if len(effects) != 10 or len(ranking) != 15 or len(loto) != 8:
        raise RuntimeError("reporting table cardinality is invalid")
    if not effects["sign_flip_p_holm"].between(0, 1).all():
        raise RuntimeError("Holm-adjusted p-values are outside [0, 1]")
    expected_split_rows = {
        "trajectory": 6_000,
        "task": 240,
        "effects": 160,
        "final": 240,
        "predefined": 20,
    }
    observed_split_rows = {
        "trajectory": len(split_trajectory),
        "task": len(split_task),
        "effects": len(split_effects),
        "final": len(split_final),
        "predefined": len(split_predefined),
    }
    if observed_split_rows != expected_split_rows:
        raise RuntimeError(
            f"test-set reporting table cardinality is invalid: {observed_split_rows}"
        )
    if set(split_task["evaluation_split"]) != set(TEST_SET_FIELDS):
        raise RuntimeError("test-set task table does not contain both fixed test roles")
    if not split_predefined["sign_flip_p_holm"].between(0, 1).all():
        raise RuntimeError("test-set Holm-adjusted p-values are outside [0, 1]")
    combined_metrics = pd.read_csv(
        root / "source_data" / "figure_acquisition_combined_test_metrics.csv"
    )
    combined_aulc = combined_test_task_policy_aulc(combined_metrics)
    combined_closure = combined_test_closure_source(
        combined_metrics,
        config.budgets.fractions,
    )
    raw_run_count = len(
        pd.read_csv(root / "model_acquisition_runs.csv", usecols=["trajectory_id"])
    )
    if (
        len(combined_metrics) != raw_run_count
        or combined_metrics["trajectory_id"].nunique() != config.expected_trajectory_count
        or len(combined_aulc) != 120
        or len(combined_closure) != 675
    ):
        raise RuntimeError("combined-test reporting cardinality is invalid")
    combined_zero = combined_metrics[combined_metrics["budget_count"].eq(0)]
    if not np.allclose(combined_zero["relative_combined_mae"], 1.0, atol=1e-12, rtol=0):
        raise RuntimeError("combined-test budget-0 relative MAE is not one")
    if not np.allclose(combined_zero["wx_combined_closure"], 0.0, atol=1e-12, rtol=0):
        raise RuntimeError("combined-test budget-0 closure is not zero")

    fold_trajectories = pd.read_csv(
        root / "source_data" / "figure_fold_task_policy_trajectories.csv"
    )
    fold_aulc = pd.read_csv(root / "source_data" / "figure_fold_policy_aulc.csv")
    fold_closure = pd.read_csv(root / "source_data" / "figure_fold_closure.csv")
    expected_fold_rows = {
        "trajectories": (
            len(config.task_ids)
            * len(config.folds)
            * len(config.partition.partition_seeds)
            * len(config.models)
            * len(config.policies)
            * len(config.budgets.fractions)
            * len(TEST_SET_FIELDS)
        ),
        "aulc": (
            len(config.task_ids)
            * len(config.folds)
            * len(config.models)
            * len(config.policies)
            * len(TEST_SET_FIELDS)
        ),
        "closure": (
            len(config.task_ids)
            * len(config.folds)
            * len(config.policies)
            * len(config.budgets.fractions)
            * len(TEST_SET_FIELDS)
            + len(config.folds)
            * len(config.policies)
            * len(config.budgets.fractions)
            * len(TEST_SET_FIELDS)
        ),
    }
    observed_fold_rows = {
        "trajectories": len(fold_trajectories),
        "aulc": len(fold_aulc),
        "closure": len(fold_closure),
    }
    if observed_fold_rows != expected_fold_rows:
        raise RuntimeError(f"fold reporting cardinality is invalid: {observed_fold_rows}")
    if set(fold_trajectories["loco_cluster"].astype(int)) != set(config.folds):
        raise RuntimeError("fold trajectory source does not contain folds 0-4")
    trajectory_keys = [
        "task_id",
        "loco_cluster",
        "partition_seed",
        "model_name",
        "policy",
        "round",
        "evaluation_split",
    ]
    if fold_trajectories.duplicated(trajectory_keys).any():
        raise RuntimeError("fold trajectory source contains duplicate partition states")
    expected_repeat_counts = {
        "wax_contribution": 1,
        "uncertainty": 1,
        "random": len(config.seeds.random_acquisition_seeds),
    }
    observed_repeat_counts = {
        policy: sorted(
            fold_trajectories.loc[
                fold_trajectories["policy"].eq(policy),
                "acquisition_repeat_count",
            ]
            .astype(int)
            .unique()
            .tolist()
        )
        for policy in config.policies
    }
    if observed_repeat_counts != {
        policy: [count] for policy, count in expected_repeat_counts.items()
    }:
        raise RuntimeError(
            f"fold trajectory repeat counts are invalid: {observed_repeat_counts}"
        )
    fold_zero = fold_trajectories[fold_trajectories["budget_anchor"].eq(0.0)]
    if not np.allclose(fold_zero["mean_relative_mae"], 1.0, atol=1e-12, rtol=0):
        raise RuntimeError("fold trajectory budget-0 relative MAE is not one")

    aulc_keys = [
        "task_id",
        "loco_cluster",
        "model_name",
        "policy",
        "evaluation_split",
    ]
    if fold_aulc.duplicated(aulc_keys).any():
        raise RuntimeError("fold AULC source contains duplicate keys")
    expected_aulc_counts = {
        "wax_contribution": len(config.partition.partition_seeds),
        "uncertainty": len(config.partition.partition_seeds),
        "random": (
            len(config.partition.partition_seeds)
            * len(config.seeds.random_acquisition_seeds)
        ),
    }
    observed_aulc_counts = {
        policy: sorted(
            fold_aulc.loc[
                fold_aulc["policy"].eq(policy),
                "raw_trajectory_count",
            ]
            .astype(int)
            .unique()
            .tolist()
        )
        for policy in config.policies
    }
    if observed_aulc_counts != {
        policy: [count] for policy, count in expected_aulc_counts.items()
    }:
        raise RuntimeError(f"fold AULC trajectory counts are invalid: {observed_aulc_counts}")

    task_fold = fold_closure[fold_closure["aggregation_level"].eq("task_fold")]
    fold_summary = fold_closure[
        fold_closure["aggregation_level"].eq("fold_task_balanced")
    ]
    expected_task_fold_rows = (
        len(config.task_ids)
        * len(config.folds)
        * len(config.policies)
        * len(config.budgets.fractions)
        * len(TEST_SET_FIELDS)
    )
    expected_fold_summary_rows = (
        len(config.folds)
        * len(config.policies)
        * len(config.budgets.fractions)
        * len(TEST_SET_FIELDS)
    )
    if len(task_fold) != expected_task_fold_rows:
        raise RuntimeError("fold closure task-level cardinality is invalid")
    if len(fold_summary) != expected_fold_summary_rows:
        raise RuntimeError("fold closure summary cardinality is invalid")
    if not fold_summary["task_count"].eq(len(config.task_ids)).all():
        raise RuntimeError("fold closure summaries do not contain eight tasks")
    if not task_fold["partition_count"].eq(len(config.partition.partition_seeds)).all():
        raise RuntimeError("fold closure task rows do not contain three partitions")
    if not task_fold["model_count"].eq(len(config.models)).all():
        raise RuntimeError("fold closure task rows do not contain five models")
    if not np.isfinite(
        fold_summary[["mean_closure", "ci_low", "ci_high"]].to_numpy(dtype=float)
    ).all():
        raise RuntimeError("fold closure summaries contain non-finite values")
    closure_zero = fold_closure[fold_closure["budget_anchor"].eq(0.0)]
    if not np.allclose(closure_zero["mean_closure"], 0.0, atol=1e-12, rtol=0):
        raise RuntimeError("fold closure budget-0 values are not zero")
    return {
        "table_count": len(expected_tables),
        "figure_family_count": len(expected_figures),
        "export_count": len(expected_figures),
    }
