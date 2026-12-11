"""Render paired RF and ablation comparisons from benchmark source tables."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

SPLIT_LABELS = {
    "ID_random_holdout": "ID random",
    "OOD_low_to_high": "OOD low to high",
    "OOD_high_to_low": "OOD high to low",
}
ABLATION_LABELS = {
    "ensemble_equal": "Equal weights",
    "ensemble_ry_uncorrected": "Ry weights (uncorrected)",
}


def render_comparisons(output_dir: Path, rf: pd.DataFrame, ablations: pd.DataFrame) -> None:
    """Render 600 dpi PNGs with paired means and 95% t intervals."""
    rf_labels = [SPLIT_LABELS[name] for name in rf["evaluation_split"]]
    ablation_labels = [
        f"{SPLIT_LABELS[row.evaluation_split]} | {ABLATION_LABELS[row.reference_model]}"
        for row in ablations.itertuples(index=False)
    ]
    _forest_plot(output_dir / "rf_comparison.png", rf, rf_labels, "Joint ensemble vs. standard RF")
    _forest_plot(
        output_dir / "ablation_comparison.png", ablations, ablation_labels,
        "Joint ensemble vs. weighting ablations",
    )


def _forest_plot(path: Path, data: pd.DataFrame, labels: list[str], title: str) -> None:
    style = {
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "axes.labelcolor": "#263849",
        "xtick.color": "#263849",
        "ytick.color": "#263849",
    }
    colors = data["evaluation_split"].map(dict(zip(SPLIT_LABELS, ("#28739A", "#81624C", "#516C50"))))
    with rc_context(style):
        figure = Figure(figsize=(8.1, 1.55 + 0.30 * len(labels)), layout="constrained")
        FigureCanvasAgg(figure)
        figure.suptitle(title, fontweight="bold", fontsize=12)
        axes = figure.subplots(ncols=2, sharey=True)
        for axis, metric, panel in zip(axes, ("mae", "rmse"), ("a", "b"), strict=True):
            axis.set_title(f"{panel}   {metric.upper()}", loc="left", fontweight="bold", fontsize=10)
            axis.axvline(0, color="#596674", linestyle="--", linewidth=0.9, zorder=1)
            axis.set_axisbelow(True)
            axis.grid(axis="x", color="#E4E8EA", linewidth=0.55)
            for index, (mean, low, high, color) in enumerate(zip(
                data[f"{metric}_delta_mean"], data[f"{metric}_delta_ci95_low"],
                data[f"{metric}_delta_ci95_high"], colors, strict=True,
            )):
                if np.isfinite(low) and np.isfinite(high):
                    axis.hlines(index, low, high, color=color, linewidth=1.3, zorder=2)
                axis.plot(mean, index, "o", color=color, markersize=4.2, zorder=3)
            axis.set_xlabel("Paired error difference\n(joint − reference; negative favors joint)")
            axis.tick_params(axis="y", length=0)
        axes[0].set_yticks(range(len(labels)), labels)
        axes[0].set_ylim(len(labels) - 0.4, -0.6)
        temporary = path.with_suffix(".png.tmp")
        figure.savefig(temporary, format="png", dpi=600, facecolor="white")
        temporary.replace(path)
