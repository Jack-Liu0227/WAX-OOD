from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from scripts.acquisition_analysis.model_comparison_reporting import (
    MODEL_LABELS,
    MODEL_ORDER,
    POLICY_COLORS,
    POLICY_DODGE,
    POLICY_LABELS,
    POLICY_MARKERS,
    POLICY_ORDER,
    TASK_LABELS,
    TASK_LINESTYLES,
    TASK_ORDER,
    TEST_SET_LABELS,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = PROJECT_ROOT / "output" / "acquisition" / "model_comparison"
EXPECTED_AULC_ROWS = len(TASK_ORDER) * len(MODEL_ORDER) * len(POLICY_ORDER) * 2
EXPECTED_TASK_CLOSURE_ROWS = len(TASK_ORDER) * len(POLICY_ORDER) * 5 * 2
EXPECTED_SUMMARY_CLOSURE_ROWS = len(POLICY_ORDER) * 5 * 2
def _style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
            "font.size": 7,
            "axes.linewidth": 0.8,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "legend.frameon": False,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "axes.titleweight": "bold",
        }
    )


def load_and_validate(root: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    root_path = Path(root)
    aulc = pd.read_csv(root_path / "source_data" / "figure_acquisition_integrated_aulc.csv")
    closure = pd.read_csv(root_path / "source_data" / "figure_acquisition_integrated_closure.csv")
    _validate_aulc(aulc)
    _validate_closure(closure)
    return aulc, closure


def _validate_aulc(aulc: pd.DataFrame) -> None:
    required = {
        "task_id",
        "model_name",
        "policy",
        "evaluation_split",
        "relative_mae_aulc",
    }
    missing = sorted(required.difference(aulc.columns))
    if missing:
        raise ValueError(f"AULC source is missing columns: {missing}")
    keys = ["task_id", "model_name", "policy", "evaluation_split"]
    if aulc.duplicated(keys).any():
        raise ValueError("AULC source contains duplicate task/model/policy/test-set keys")
    if len(aulc) != EXPECTED_AULC_ROWS:
        raise ValueError(f"AULC source has {len(aulc)} rows, expected {EXPECTED_AULC_ROWS}")
    if set(aulc["task_id"].astype(str)) != set(TASK_ORDER):
        raise ValueError("AULC source does not contain the fixed eight tasks")
    if set(aulc["model_name"].astype(str)) != set(MODEL_ORDER):
        raise ValueError("AULC source does not contain the fixed five models")
    if set(aulc["policy"].astype(str)) != set(POLICY_ORDER):
        raise ValueError("AULC source does not contain the fixed three policies")
    if set(aulc["evaluation_split"].astype(str)) != {"ood_evaluation", "randcv_test"}:
        raise ValueError("AULC source does not contain both immutable test roles")
    values = aulc["relative_mae_aulc"].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("AULC source contains non-finite values")


def _validate_closure(closure: pd.DataFrame) -> None:
    required = {
        "aggregation_level",
        "task_id",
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
        raise ValueError(f"closure source is missing columns: {missing}")
    keys = [
        "aggregation_level",
        "task_id",
        "policy",
        "round",
        "budget_anchor",
        "evaluation_split",
    ]
    if closure.duplicated(keys).any():
        raise ValueError("closure source contains duplicate curve keys")
    task = closure[closure["aggregation_level"].eq("task")]
    summary = closure[closure["aggregation_level"].eq("task_balanced")]
    if len(task) != EXPECTED_TASK_CLOSURE_ROWS:
        raise ValueError(
            f"task closure source has {len(task)} rows, expected {EXPECTED_TASK_CLOSURE_ROWS}"
        )
    if len(summary) != EXPECTED_SUMMARY_CLOSURE_ROWS:
        raise ValueError(
            "task-balanced closure source has "
            f"{len(summary)} rows, expected {EXPECTED_SUMMARY_CLOSURE_ROWS}"
        )
    if set(task["task_id"].astype(str)) != set(TASK_ORDER):
        raise ValueError("closure source does not retain all eight tasks")
    if not summary["task_count"].eq(len(TASK_ORDER)).all():
        raise ValueError("task-balanced closure rows do not summarize exactly eight tasks")
    expected_budgets = {0.0, 0.05, 0.1, 0.2, 0.4}
    if set(closure["budget_anchor"].astype(float)) != expected_budgets:
        raise ValueError("closure source does not contain the five fixed budget anchors")
    values = closure[["mean_closure", "ci_low", "ci_high"]].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("closure source contains non-finite values")


def _aulc_limits(aulc: pd.DataFrame) -> tuple[float, float]:
    minimum = float(aulc["relative_mae_aulc"].min())
    maximum = float(aulc["relative_mae_aulc"].max())
    minimum = min(minimum, 1.0)
    maximum = max(maximum, 1.0)
    span = max(maximum - minimum, 0.12)
    return minimum - 0.06 * span, maximum + 0.08 * span


def _draw_aulc_group(
    figure: plt.Figure,
    subplot_spec: mpl.gridspec.SubplotSpec,
    aulc: pd.DataFrame,
    evaluation_split: str,
    panel_label: str,
    x_limits: tuple[float, float],
    *,
    title_y: float = 1.18,
) -> None:
    grid = subplot_spec.subgridspec(1, len(MODEL_ORDER), wspace=0.14)
    split = aulc[aulc["evaluation_split"].eq(evaluation_split)]
    positions = np.arange(len(TASK_ORDER), dtype=float)
    offsets = {"wax_contribution": -0.19, "uncertainty": 0.0, "random": 0.19}
    axes = []
    for model_index, model_name in enumerate(MODEL_ORDER):
        axis = figure.add_subplot(grid[0, model_index])
        axes.append(axis)
        model = split[split["model_name"].eq(model_name)]
        pivot = model.pivot(index="task_id", columns="policy", values="relative_mae_aulc")
        pivot = pivot.loc[list(TASK_ORDER), list(POLICY_ORDER)]
        for position, task_id in zip(positions, TASK_ORDER, strict=True):
            row = pivot.loc[task_id]
            axis.hlines(
                position,
                float(row.min()),
                float(row.max()),
                color="#D7DBDE",
                linewidth=0.75,
                zorder=1,
            )
            winner = str(row.idxmin())
            for policy in POLICY_ORDER:
                axis.scatter(
                    float(row[policy]),
                    position + offsets[policy],
                    s=20 if policy == winner else 15,
                    marker=POLICY_MARKERS[policy],
                    color=POLICY_COLORS[policy],
                    edgecolors="black" if policy == winner else "white",
                    linewidths=0.65 if policy == winner else 0.3,
                    zorder=3,
                )
        axis.axvline(1.0, color="#AFAFAF", linestyle="--", linewidth=0.65, zorder=0)
        axis.set_xlim(*x_limits)
        axis.set_ylim(len(TASK_ORDER) - 0.45, -0.55)
        axis.set_yticks(positions)
        if model_index == 0:
            axis.set_yticklabels([TASK_LABELS[task] for task in TASK_ORDER], fontsize=6.2)
        else:
            axis.set_yticklabels([])
            axis.tick_params(axis="y", length=0)
        axis.tick_params(axis="x", labelsize=5.8)
        axis.grid(axis="x", alpha=0.16)
        axis.set_title(MODEL_LABELS[model_name], fontsize=7.2, pad=3)
        axis.set_xlabel("Relative-MAE AULC", fontsize=6.2, labelpad=2)
    axes[0].text(
        -0.42,
        title_y,
        f"{panel_label}  {TEST_SET_LABELS[evaluation_split]}: policy AULC",
        transform=axes[0].transAxes,
        fontsize=9,
        fontweight="bold",
        ha="left",
        va="bottom",
    )
    axes[-1].text(
        1.0,
        title_y,
        "lower is better",
        transform=axes[-1].transAxes,
        fontsize=6.2,
        color="#555555",
        ha="right",
        va="bottom",
    )


def _draw_closure_panel(
    axis: plt.Axes,
    closure: pd.DataFrame,
    evaluation_split: str,
    panel_label: str,
) -> None:
    split = closure[closure["evaluation_split"].eq(evaluation_split)]
    task = split[split["aggregation_level"].eq("task")]
    summary = split[split["aggregation_level"].eq("task_balanced")]
    for task_id in TASK_ORDER:
        for policy in POLICY_ORDER:
            curve = task[
                task["task_id"].eq(task_id) & task["policy"].eq(policy)
            ].sort_values("round")
            x = curve["budget_anchor"].to_numpy(dtype=float)
            y = curve["mean_closure"].to_numpy(dtype=float)
            axis.plot(
                x,
                y,
                color=POLICY_COLORS[policy],
                linestyle=TASK_LINESTYLES[task_id],
                linewidth=0.65,
                alpha=0.24,
                zorder=1,
            )
            axis.scatter(
                x + POLICY_DODGE[policy],
                y,
                color=POLICY_COLORS[policy],
                marker=POLICY_MARKERS[policy],
                s=7,
                alpha=0.24,
                linewidths=0,
                zorder=2,
            )
    for policy in POLICY_ORDER:
        curve = summary[summary["policy"].eq(policy)].sort_values("round")
        x = curve["budget_anchor"].to_numpy(dtype=float)
        y = curve["mean_closure"].to_numpy(dtype=float)
        low = curve["ci_low"].to_numpy(dtype=float)
        high = curve["ci_high"].to_numpy(dtype=float)
        axis.fill_between(x, low, high, color=POLICY_COLORS[policy], alpha=0.09, linewidth=0)
        axis.plot(x, y, color=POLICY_COLORS[policy], linewidth=1.8, zorder=4)
        axis.scatter(
            x + POLICY_DODGE[policy],
            y,
            color=POLICY_COLORS[policy],
            marker=POLICY_MARKERS[policy],
            s=28,
            edgecolors="white",
            linewidths=0.45,
            zorder=5,
        )
    axis.axhline(0.0, color="#999999", linestyle="--", linewidth=0.7, zorder=0)
    axis.set_xlim(-0.015, 0.415)
    axis.set_xticks([0.0, 0.05, 0.1, 0.2, 0.4], ["0", "5", "10", "20", "40"])
    axis.set_xlabel("Acquisition budget (% pool)")
    axis.set_ylabel(r"Fixed-reference $W_x$ closure  $1-W_x(b)/W_x(0)$")
    axis.grid(alpha=0.16)
    axis.set_title(
        f"{panel_label}  {TEST_SET_LABELS[evaluation_split]}: closure versus budget",
        loc="left",
        fontsize=9,
        pad=7,
    )


def _policy_handles() -> list[Line2D]:
    return [
        Line2D(
            [0],
            [0],
            color=POLICY_COLORS[policy],
            marker=POLICY_MARKERS[policy],
            linewidth=1.8,
            markersize=4.5,
            label=POLICY_LABELS[policy],
        )
        for policy in POLICY_ORDER
    ]


def _task_handles() -> list[Line2D]:
    return [
        Line2D(
            [0],
            [0],
            color="#777777",
            linestyle=TASK_LINESTYLES[task],
            linewidth=1.0,
            label=TASK_LABELS[task],
        )
        for task in TASK_ORDER
    ]


def build_integrated_figure(
    aulc: pd.DataFrame,
    closure: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    _validate_aulc(aulc)
    _validate_closure(closure)
    _style()
    output = Path(output_path)
    if output.suffix.lower() != ".png":
        raise ValueError("integrated figure output must use a .png suffix")
    figure = plt.figure(figsize=(14.4, 8.5))
    outer = figure.add_gridspec(
        2,
        2,
        left=0.055,
        right=0.985,
        top=0.925,
        bottom=0.12,
        width_ratios=(1, 1),
        height_ratios=(1.05, 1.0),
        wspace=0.16,
        hspace=0.34,
    )
    limits = _aulc_limits(aulc)
    _draw_aulc_group(figure, outer[0, 0], aulc, "ood_evaluation", "a", limits)
    _draw_aulc_group(figure, outer[0, 1], aulc, "randcv_test", "c", limits)
    _draw_closure_panel(
        figure.add_subplot(outer[1, 0]), closure, "ood_evaluation", "b"
    )
    _draw_closure_panel(figure.add_subplot(outer[1, 1]), closure, "randcv_test", "d")
    figure.legend(
        handles=_policy_handles(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=3,
        title="Acquisition policy",
        fontsize=7,
        title_fontsize=7,
        handlelength=2.2,
        columnspacing=2.0,
    )
    figure.legend(
        handles=_task_handles(),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.012),
        ncol=8,
        title="Task line style in closure panels; bold solid curves are task-balanced means",
        fontsize=6.2,
        title_fontsize=6.4,
        handlelength=2.5,
        columnspacing=1.25,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=600, facecolor="white")
    plt.close(figure)
    return output


def _validate_combined_aulc(aulc: pd.DataFrame) -> None:
    required = {"task_id", "model_name", "policy", "relative_combined_mae_aulc"}
    missing = sorted(required.difference(aulc.columns))
    if missing:
        raise ValueError(f"combined AULC source is missing columns: {missing}")
    if aulc.duplicated(["task_id", "model_name", "policy"]).any():
        raise ValueError("combined AULC source contains duplicate keys")
    expected = len(TASK_ORDER) * len(MODEL_ORDER) * len(POLICY_ORDER)
    if len(aulc) != expected:
        raise ValueError(f"combined AULC source has {len(aulc)} rows, expected {expected}")
    if not np.isfinite(aulc["relative_combined_mae_aulc"].to_numpy(dtype=float)).all():
        raise ValueError("combined AULC source contains non-finite values")


def _validate_combined_closure(closure: pd.DataFrame) -> None:
    required = {
        "aggregation_level", "task_id", "model_name", "policy", "round",
        "budget_anchor", "mean_closure", "ci_low", "ci_high", "task_count",
    }
    missing = sorted(required.difference(closure.columns))
    if missing:
        raise ValueError(f"combined closure source is missing columns: {missing}")
    keys = ["aggregation_level", "task_id", "model_name", "policy", "round"]
    if closure.duplicated(keys).any():
        raise ValueError("combined closure source contains duplicate keys")
    task = closure[closure["aggregation_level"].eq("task")]
    summary = closure[closure["aggregation_level"].eq("task_balanced")]
    expected_task = len(TASK_ORDER) * len(MODEL_ORDER) * len(POLICY_ORDER) * 5
    expected_summary = len(MODEL_ORDER) * len(POLICY_ORDER) * 5
    if len(task) != expected_task or len(summary) != expected_summary:
        raise ValueError(
            "combined closure source cardinality is invalid: "
            f"task={len(task)}/{expected_task}, summary={len(summary)}/{expected_summary}"
        )
    if not summary["task_count"].eq(len(TASK_ORDER)).all():
        raise ValueError("combined closure summaries do not contain eight tasks")
    if not np.isfinite(closure[["mean_closure", "ci_low", "ci_high"]].to_numpy()).all():
        raise ValueError("combined closure source contains non-finite values")


def _draw_combined_aulc_group(
    figure: plt.Figure,
    subplot_spec: mpl.gridspec.SubplotSpec,
    aulc: pd.DataFrame,
) -> None:
    grid = subplot_spec.subgridspec(2, 3, wspace=0.34, hspace=0.42)
    minimum = min(float(aulc["relative_combined_mae_aulc"].min()), 1.0)
    maximum = max(float(aulc["relative_combined_mae_aulc"].max()), 1.0)
    span = max(maximum - minimum, 0.12)
    limits = (minimum - 0.06 * span, maximum + 0.08 * span)
    positions = np.arange(len(TASK_ORDER), dtype=float)
    offsets = {"wax_contribution": -0.19, "uncertainty": 0.0, "random": 0.19}
    axes = []
    for model_index, model_name in enumerate(MODEL_ORDER):
        row_index, column_index = divmod(model_index, 3)
        axis = figure.add_subplot(grid[row_index, column_index])
        axes.append(axis)
        model = aulc[aulc["model_name"].eq(model_name)]
        pivot = model.pivot(
            index="task_id", columns="policy", values="relative_combined_mae_aulc"
        ).loc[list(TASK_ORDER), list(POLICY_ORDER)]
        for position, task_id in zip(positions, TASK_ORDER, strict=True):
            row = pivot.loc[task_id]
            axis.hlines(
                position, float(row.min()), float(row.max()),
                color="#D7DBDE", linewidth=0.75, zorder=1,
            )
            winner = str(row.idxmin())
            for policy in POLICY_ORDER:
                axis.scatter(
                    float(row[policy]), position + offsets[policy],
                    s=24 if policy == winner else 18,
                    marker=POLICY_MARKERS[policy], color=POLICY_COLORS[policy],
                    edgecolors="black" if policy == winner else "white",
                    linewidths=0.65 if policy == winner else 0.3, zorder=3,
                )
        axis.axvline(1.0, color="#AFAFAF", linestyle="--", linewidth=0.65, zorder=0)
        axis.set_xlim(*limits)
        axis.set_ylim(len(TASK_ORDER) - 0.45, -0.55)
        axis.set_yticks(positions)
        if column_index == 0:
            axis.set_yticklabels([TASK_LABELS[task] for task in TASK_ORDER], fontsize=6.2)
        else:
            axis.set_yticklabels([])
            axis.tick_params(axis="y", length=0)
        axis.tick_params(axis="x", labelsize=5.8)
        axis.grid(axis="x", alpha=0.16)
        axis.set_title(MODEL_LABELS[model_name], fontsize=7.2, pad=3)
        if row_index == 1:
            axis.set_xlabel("Combined-test relative-MAE AULC", fontsize=6.2, labelpad=2)

    legend_axis = figure.add_subplot(grid[1, 2])
    legend_axis.axis("off")
    legend_axis.legend(
        handles=_policy_handles(), loc="upper left", title="Acquisition policy",
        fontsize=6.5, title_fontsize=6.8, handlelength=2.0,
    )
    legend_axis.text(
        0.0, 0.38,
        "Lower is better.\nBlack outline marks the\nlowest AULC within each\ntask and model.",
        transform=legend_axis.transAxes, fontsize=6.2, color="#444444",
        ha="left", va="top", linespacing=1.25,
    )
    bounds = subplot_spec.get_position(figure)
    figure.text(
        bounds.x0 - 0.035, bounds.y1 + 0.015, "a  Combined-test policy AULC",
        fontsize=9, fontweight="bold", ha="left", va="bottom",
    )


def _model_balanced_combined_closure(
    closure: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    task = closure[closure["aggregation_level"].eq("task")]
    task_keys = ["task_id", "policy", "round", "budget_anchor"]
    model_balanced = task.groupby(task_keys, as_index=False).agg(
        mean_closure=("mean_closure", "mean"),
        model_count=("model_name", "nunique"),
    )
    if not model_balanced["model_count"].eq(len(MODEL_ORDER)).all():
        raise ValueError("combined closure display requires all five models per task state")

    summary_keys = ["policy", "round", "budget_anchor"]
    task_balanced = model_balanced.groupby(summary_keys, as_index=False).agg(
        mean_closure=("mean_closure", "mean"),
        task_count=("task_id", "nunique"),
    )
    if not task_balanced["task_count"].eq(len(TASK_ORDER)).all():
        raise ValueError("combined closure display requires all eight tasks per policy state")
    return model_balanced, task_balanced


def _draw_combined_closure_group(
    figure: plt.Figure,
    subplot_spec: mpl.gridspec.SubplotSpec,
    closure: pd.DataFrame,
) -> None:
    grid = subplot_spec.subgridspec(1, 3, width_ratios=(1.0, 1.0, 0.72), wspace=0.24)
    axis = figure.add_subplot(grid[0, :2])
    legend_axis = figure.add_subplot(grid[0, 2])
    legend_axis.axis("off")
    task, summary = _model_balanced_combined_closure(closure)
    values = np.concatenate(
        [task["mean_closure"].to_numpy(dtype=float), summary["mean_closure"].to_numpy(dtype=float)]
    )
    minimum = min(0.0, float(values.min()))
    maximum = max(0.0, float(values.max()))
    span = max(maximum - minimum, 0.08)
    limits = (minimum - 0.06 * span, maximum + 0.08 * span)
    for task_id in TASK_ORDER:
        for policy in POLICY_ORDER:
            curve = task[
                task["task_id"].eq(task_id) & task["policy"].eq(policy)
            ].sort_values("round")
            x = curve["budget_anchor"].to_numpy(dtype=float)
            y = curve["mean_closure"].to_numpy(dtype=float)
            axis.plot(
                x, y, color=POLICY_COLORS[policy],
                linestyle=TASK_LINESTYLES[task_id], linewidth=0.7,
                alpha=0.28, zorder=1,
            )
            axis.scatter(
                x + POLICY_DODGE[policy], y, color=POLICY_COLORS[policy],
                marker=POLICY_MARKERS[policy], s=9, alpha=0.28,
                linewidths=0, zorder=2,
            )

    for policy in POLICY_ORDER:
        curve = summary[summary["policy"].eq(policy)].sort_values("round")
        x = curve["budget_anchor"].to_numpy(dtype=float)
        y = curve["mean_closure"].to_numpy(dtype=float)
        axis.plot(x, y, color=POLICY_COLORS[policy], linewidth=1.9, zorder=4)
        axis.scatter(
            x + POLICY_DODGE[policy], y, color=POLICY_COLORS[policy],
            marker=POLICY_MARKERS[policy], s=30, edgecolors="white",
            linewidths=0.5, zorder=5,
        )

    axis.axhline(0.0, color="#999999", linestyle="--", linewidth=0.7, zorder=0)
    axis.set_xlim(-0.015, 0.415)
    axis.set_ylim(*limits)
    axis.set_xticks([0.0, 0.05, 0.1, 0.2, 0.4], ["0", "5", "10", "20", "40"])
    axis.set_xlabel("Acquisition budget (% pool)", fontsize=6.5)
    axis.set_ylabel(r"Combined-test $W_x$ closure  $1-W_x(b)/W_x(0)$", fontsize=6.5)
    axis.grid(alpha=0.16)

    policy_legend = legend_axis.legend(
        handles=_policy_handles(), loc="upper left", title="Acquisition policy",
        fontsize=6.4, title_fontsize=6.7, handlelength=2.0,
    )
    legend_axis.add_artist(policy_legend)
    legend_axis.legend(
        handles=_task_handles(), loc="upper left", bbox_to_anchor=(0.0, 0.39),
        title="Task line style",
        fontsize=5.8, title_fontsize=6.2, handlelength=2.3, ncol=1,
    )
    legend_axis.text(
        0.0, 0.57,
        "Thin curves: each task, averaged\nacross five models.\nBold curves: mean across eight tasks.\nHigher means more closure.",
        transform=legend_axis.transAxes, fontsize=6.0, color="#444444",
        ha="left", va="top", linespacing=1.25,
    )
    bounds = subplot_spec.get_position(figure)
    figure.text(
        bounds.x0 - 0.035, bounds.y1 + 0.015, "b  Combined-test closure versus budget",
        fontsize=9, fontweight="bold", ha="left", va="bottom",
    )


def build_test_set_comparison_figure(
    aulc: pd.DataFrame,
    closure: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    _validate_combined_aulc(aulc)
    _validate_combined_closure(closure)
    _style()
    output = Path(output_path)
    if output.suffix.lower() != ".png":
        raise ValueError("combined-test comparison output must use a .png suffix")
    figure = plt.figure(figsize=(9.5, 9.0))
    outer = figure.add_gridspec(
        2, 1, left=0.11, right=0.97, top=0.94, bottom=0.08,
        height_ratios=(1.36, 1.0), hspace=0.30,
    )
    _draw_combined_aulc_group(figure, outer[0, 0], aulc)
    _draw_combined_closure_group(figure, outer[1, 0], closure)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=600, facecolor="white")
    plt.close(figure)
    return output


def write_qa_report(
    aulc: pd.DataFrame,
    closure: pd.DataFrame,
    output_path: Path,
    qa_path: str | Path,
) -> Path:
    from PIL import Image

    _validate_aulc(aulc)
    _validate_closure(closure)
    with Image.open(output_path) as image:
        dpi = image.info.get("dpi", (np.nan, np.nan))
        width, height, image_format, mode = image.width, image.height, image.format, image.mode
    qa = Path(qa_path)
    qa.write_text(
        "\n".join(
            [
                "# Acquisition integrated figure QA",
                "",
                "- Panels a/b use the OOD evaluation set; panels c/d use the RandCV test set.",
                "- AULC panels retain 8 tasks x 5 models x 3 policies for each test set.",
                "- Closure panels retain all eight task curves and overlay task-balanced policy means.",
                (
                    "- OOD and RandCV closure use the same T0-only frozen preprocessor and "
                    "independent budget-0 W_x denominators."
                ),
                (
                    "- WaX, uncertainty and random use blue circles, orange squares and gray "
                    "triangles in every panel. Marker dodge is display-only; lines and statistics "
                    "use true budgets."
                ),
                (
                    "- Relative-MAE baseline is 1 (lower is better); closure baseline is 0 "
                    "(higher is more closure)."
                ),
                "",
                f"- File: {output_path.as_posix()}",
                f"- Pixel dimensions: {width} x {height}",
                f"- Embedded resolution: {float(dpi[0]):.1f} x {float(dpi[1]):.1f} dpi",
                f"- Format/mode: {image_format} / {mode}",
                "- PNG-only policy: pass.",
                "- AULC source: source_data/figure_acquisition_integrated_aulc.csv.",
                "- Closure source: source_data/figure_acquisition_integrated_closure.csv.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return qa


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build the four-panel acquisition main figure.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_ROOT / "figures" / "main" / "figure_acquisition_integrated.png",
    )
    parser.add_argument(
        "--qa-report",
        type=Path,
        default=DEFAULT_ROOT / "figure_acquisition_integrated_QA.md",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    aulc, closure = load_and_validate(args.root)
    output = build_integrated_figure(aulc, closure, args.output)
    write_qa_report(aulc, closure, output, args.qa_report)
    print(output)
    print(args.qa_report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
