"""Render 600 dpi English PNG plots for the multi-model benchmark."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

FAMILY_COLORS = {
    "approach_b": "#1B7F6E",
    "numeric": "#3A6EA5",
    "tabpfn": "#B86B35",
    "llmprop": "#7D5BA6",
}

STYLE = {
    "font.size": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.7,
    "axes.labelcolor": "#1E293B",
    "xtick.color": "#1E293B",
    "ytick.color": "#1E293B",
}


def render_benchmark_figures(
    output_dir: Path,
    cross_task_summary: pd.DataFrame,
    approach_b_weights: pd.DataFrame,
) -> list[Path]:
    """Render PNG-only 600 dpi figures into ``output_dir / 'figures'``."""
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    if not cross_task_summary.empty:
        written.append(
            _plot_overall_comparison(
                figures_dir / "overall_ood_comparison.png", cross_task_summary
            )
        )
        curve_path = _plot_ood_gradient(
            figures_dir / "ood_gradient_curves.png", cross_task_summary
        )
        written.append(curve_path)
        # Also preserve alias for backward compatibility
        alias_path = figures_dir / "ood_gradient_comparison.png"
        alias_path.write_bytes(curve_path.read_bytes())
        written.append(alias_path)
    if not approach_b_weights.empty:
        written.append(
            _plot_approach_b_weights(
                figures_dir / "approach_b_weights.png", approach_b_weights
            )
        )
    return written


def _save_png(figure: Figure, path: Path) -> Path:
    temporary = path.with_suffix(".png.tmp")
    figure.savefig(temporary, format="png", dpi=600, facecolor="white")
    temporary.replace(path)
    return path


def _plot_overall_comparison(path: Path, summary: pd.DataFrame) -> Path:
    splits = list(summary["evaluation_split"].drop_duplicates())
    ncols = min(3, len(splits))
    nrows = int(np.ceil(len(splits) / ncols))
    with rc_context(STYLE):
        figure = Figure(figsize=(4.4 * ncols, 3.2 * nrows), layout="constrained")
        FigureCanvasAgg(figure)
        figure.suptitle(
            "Cross-task mean NRMSE across ID and OOD splits", fontweight="bold", fontsize=11
        )
        axes = np.atleast_1d(figure.subplots(nrows=nrows, ncols=ncols)).reshape(-1)
        for idx, split_name in enumerate(splits):
            ax = axes[idx]
            part = summary.loc[summary["evaluation_split"].eq(split_name)].sort_values("nrmse_mean")
            y_pos = np.arange(len(part))
            colors = [FAMILY_COLORS.get(fam, "#64748B") for fam in part["model_family"]]
            ax.barh(y_pos, part["nrmse_mean"], color=colors, height=0.68)
            ax.set_yticks(y_pos, part["model_id"])
            ax.invert_yaxis()
            ax.set_xlabel("Mean NRMSE (lower is better)")
            ax.set_title(split_name, fontweight="bold", fontsize=9.5)
            ax.grid(axis="x", color="#E2E8F0", linewidth=0.55)
            ax.set_axisbelow(True)
        for idx in range(len(splits), len(axes)):
            axes[idx].set_visible(False)
        return _save_png(figure, path)


def _plot_ood_gradient(path: Path, summary: pd.DataFrame) -> Path:
    gradient_splits = [
        name
        for name in (
            "ID_random_holdout",
            "OOD_low_to_high",
            "OOD_low_to_high_10pct",
            "OOD_high_to_low",
            "OOD_high_to_low_10pct",
        )
        if name in set(summary["evaluation_split"])
    ]
    if not gradient_splits:
        gradient_splits = list(summary["evaluation_split"].drop_duplicates())
    with rc_context(STYLE):
        figure = Figure(figsize=(7.6, 4.4), layout="constrained")
        FigureCanvasAgg(figure)
        ax = figure.subplots()
        for model_id, group in summary.groupby("model_id", sort=False):
            ordered = group.set_index("evaluation_split").reindex(gradient_splits)
            if ordered["nrmse_mean"].isna().all():
                continue
            family = str(group["model_family"].iloc[0])
            lw = 2.1 if family == "approach_b" else 1.25
            ls = "-" if family == "approach_b" else "--"
            ax.plot(
                np.arange(len(gradient_splits)),
                ordered["nrmse_mean"].to_numpy(dtype=float),
                marker="o",
                markersize=4,
                linewidth=lw,
                linestyle=ls,
                color=FAMILY_COLORS.get(family, "#64748B"),
                alpha=0.95 if family == "approach_b" else 0.72,
                label=model_id,
            )
        ax.set_xticks(np.arange(len(gradient_splits)), gradient_splits, rotation=18, ha="right")
        ax.set_ylabel("Cross-task mean NRMSE")
        ax.set_title("Model error trajectory from ID to extreme OOD", fontweight="bold", fontsize=10.5)
        ax.grid(color="#E2E8F0", linewidth=0.55)
        ax.set_axisbelow(True)
        ax.legend(ncol=2, fontsize=7, loc="upper left", frameon=True)
        return _save_png(figure, path)


def _plot_approach_b_weights(path: Path, weights: pd.DataFrame) -> Path:
    grouped = (
        weights.groupby(["model_id", "evaluation_split", "partition_name"], sort=False)
        .agg(weight=("normalized_weight", "mean"), ry=("estimated_set_ry", "mean"))
        .reset_index()
    )
    models = list(grouped["model_id"].drop_duplicates())
    with rc_context(STYLE):
        figure = Figure(figsize=(5.0 * len(models), 3.6), layout="constrained")
        FigureCanvasAgg(figure)
        axes = np.atleast_1d(figure.subplots(ncols=len(models), sharey=True))
        for ax, model_id in zip(axes, models, strict=True):
            sub = grouped.loc[grouped["model_id"].eq(model_id)]
            pivot = sub.pivot(index="evaluation_split", columns="partition_name", values="weight")
            x_idx = np.arange(len(pivot.index))
            bottom = np.zeros(len(pivot.index))
            for col in pivot.columns:
                vals = pivot[col].fillna(0.0).to_numpy(dtype=float)
                ax.bar(x_idx, vals, bottom=bottom, label=col, width=0.62)
                bottom += vals
            ax.set_xticks(x_idx, pivot.index, rotation=22, ha="right")
            ax.set_title(f"{model_id} partition weights", fontweight="bold", fontsize=9.5)
            ax.set_ylim(0, 1.05)
        axes[0].set_ylabel("Mean normalized weight")
        axes[-1].legend(fontsize=6.5, bbox_to_anchor=(1.02, 1.0), loc="upper left")
        figure.suptitle("Approach B set-level partition weights by split", fontweight="bold", fontsize=11)
        return _save_png(figure, path)
