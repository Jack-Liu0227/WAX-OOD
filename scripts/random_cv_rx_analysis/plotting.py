"""Publication PNG plots for the Random-CV versus ``R_x`` analysis."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib as mpl
import pandas as pd


REPRESENTATION_STYLES = {
    "native": {"color": "#4F72A8", "marker": "o", "label": "native alloy features"},
    "ofm": {"color": "#D48A5C", "marker": "D", "label": "OFM"},
    "composition": {"color": "#4F8B77", "marker": "s", "label": "element fractions"},
}
INK = "#20272B"
GRAY = "#737B80"
LIGHT = "#D6DBDE"
LABEL_OFFSETS = {
    "Al-UTS": (6, 7),
    "HEA-El": (-48, 15),
    "HEA-UTS": (-60, 20),
    # The two composition-only VRH points sit close to Steel-YS in the
    # representation-aligned plot.  Keep their labels on separate vertical
    # levels so that the task names remain legible at publication scale.
    "Matbench Steel-YS": (-120, 12),
    "Steel-El": (6, 8),
    "Steel-UTS": (6, 10),
    "Ti-El": (10, 20),
    "Ti-UTS": (-55, 10),
    "Matbench log-GVRH": (-92, -15),
    "Matbench log-KVRH": (10, 16),
}


def _atomic_save_png(figure: plt.Figure, path: Path, dpi: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(prefix=f"{path.stem}_", suffix=".png", dir=path.parent)
    os.close(handle)
    temporary = Path(temporary_name)
    try:
        figure.savefig(temporary, format="png", dpi=dpi, facecolor="white", bbox_inches="tight")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 9,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "axes.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
        }
    )


def _render_one(
    task_metrics: pd.DataFrame,
    correlations: pd.DataFrame,
    *,
    metric: str,
    xlabel: str,
    path: Path,
    dpi: int,
) -> None:
    _configure_style()
    figure, axis = plt.subplots(figsize=(7.2, 5.0), facecolor="white")
    kinds = list(dict.fromkeys(task_metrics["representation_kind"].astype(str)))
    unknown = sorted(set(kinds) - set(REPRESENTATION_STYLES))
    if unknown:
        raise ValueError(f"unknown representation kinds for plotting: {unknown}")
    for kind in kinds:
        frame = task_metrics[task_metrics["representation_kind"].astype(str).eq(kind)]
        if frame.empty:
            continue
        style = REPRESENTATION_STYLES[kind]
        axis.scatter(
            frame[metric],
            frame["extrapolation_rx"],
            s=52,
            marker=style["marker"],
            color=style["color"],
            edgecolor="white",
            linewidth=0.7,
            alpha=0.92,
            label=style["label"],
            zorder=3,
        )
    for _, row in task_metrics.iterrows():
        offset = LABEL_OFFSETS.get(str(row["task_id"]), (5, 5))
        # Steel-YS is far to the left in the normalized-error panel; the
        # R2-oriented offset would push its label outside the axes there.
        if metric == "pooled_nrmse" and str(row["task_id"]) == "Matbench Steel-YS":
            offset = (-58, 10)
        axis.annotate(
            str(row["task_id"]),
            (float(row[metric]), float(row["extrapolation_rx"])),
            xytext=offset,
            textcoords="offset points",
            fontsize=6.3,
            color=INK,
            bbox={
                "boxstyle": "round,pad=0.12",
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.82,
            },
        )
    pair = task_metrics[task_metrics["task_id"].isin({"Matbench log-GVRH", "Matbench log-KVRH"})]
    if len(pair) == 2:
        axis.plot(
            pair[metric],
            pair["extrapolation_rx"],
            color="#78837F",
            linewidth=0.9,
            alpha=0.7,
            zorder=2,
        )
    full = correlations[(correlations["subset"].eq("all_10")) & correlations["metric"].eq(metric)]
    if len(full) == 1:
        row = full.iloc[0]
        task_count = int(row.get("n_tasks", len(task_metrics)))
        scope = (
            "all 10 tasks"
            if task_count == 10
            else f"all {task_count} selected tasks"
        )
        annotation = (
            f"{scope}: Pearson r = {row['pearson_r']:.2f}\n"
            f"Spearman rho = {row['spearman_rho']:.2f}"
        )
        axis.text(
            0.03,
            0.97,
            annotation,
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontsize=7,
            color=GRAY,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": LIGHT, "linewidth": 0.6},
        )
    axis.set_xlabel(xlabel)
    axis.set_ylabel("Extrapolation $R_x$")
    axis.grid(axis="y", color=LIGHT, linewidth=0.45, alpha=0.8)
    # Put the representation key outside the data region.  The right-most
    # alloy points otherwise sit underneath the legend in the R2 panel.
    axis.legend(
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        borderaxespad=0.0,
        fontsize=7,
        frameon=True,
        framealpha=0.92,
        facecolor="white",
        edgecolor=LIGHT,
    )
    axis.set_title("CatBoost nested Random-CV performance versus extrapolation severity")
    figure.tight_layout()
    try:
        _atomic_save_png(figure, path, dpi)
    finally:
        plt.close(figure)


def render_analysis_figures(
    task_metrics: pd.DataFrame,
    correlations: pd.DataFrame,
    output_dir: Path,
    dpi: int = 600,
) -> list[Path]:
    """Render the two required 600-dpi PNG figures."""

    if dpi < 300:
        raise ValueError("publication figures require dpi >= 300")
    outputs = [
        output_dir / "rx_vs_random_cv_r2.png",
        output_dir / "rx_vs_random_cv_nrmse.png",
    ]
    _render_one(
        task_metrics,
        correlations,
        metric="pooled_r2",
        xlabel="Pooled Random-CV $R^2$ (out-of-fold)",
        path=outputs[0],
        dpi=dpi,
    )
    _render_one(
        task_metrics,
        correlations,
        metric="pooled_nrmse",
        xlabel="Normalized Random-CV RMSE (RMSE / task target SD)",
        path=outputs[1],
        dpi=dpi,
    )
    return outputs
