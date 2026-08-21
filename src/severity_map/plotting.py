"""Nature-style scatter of Ry against Rx for pure-OOD protocols."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import AutoMinorLocator, MaxNLocator, NullFormatter

from .config import (
    HIGH_SEVERITY_REGION,
    METHOD_COLORS,
    REGION_EDGE,
    REGION_FACE,
    method_rank,
    ordered_methods,
    ordered_tasks,
    safe_filename,
    task_marker_map,
)
from .summary import plottable_summary, plottable_yz_summary

TICK_CANDIDATES: tuple[float, ...] = (
    0.25,
    0.5,
    1.0,
    2.0,
    3.0,
    5.0,
    10.0,
    20.0,
    50.0,
    100.0,
)
X_LABEL = r"$R_y = W_y/W_y^{\mathrm{RandCV}}$"
Y_LABEL = r"$R_x = W_x/W_x^{\mathrm{RandCV}}$"
Z_LABEL = r"$R_z = W_z/W_z^{\mathrm{RandCV}}$"

def apply_rc() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8,
            "axes.titlesize": 9,
            "axes.labelsize": 8,
            "axes.linewidth": 0.8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _positive(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    return numeric[np.isfinite(numeric) & numeric.gt(0)]


def axis_limits(values: pd.Series) -> tuple[float, float]:
    finite = _positive(values)
    if finite.empty:
        return 0.8, 5.0
    lower = min(0.8, float(finite.min()) * 0.85)
    upper = max(1.2, float(finite.max()) * 1.15)
    return max(lower, 1e-3), upper


def multiplier_ticks(values: pd.Series) -> list[float]:
    finite = _positive(values)
    if finite.empty:
        return [1.0, 2.0, 5.0]
    upper = max(5.0, float(finite.max()) * 1.15)
    lower = min(1.0, float(finite.min()) * 0.85)
    return [tick for tick in TICK_CANDIDATES if lower <= tick <= upper]


def _set_ticks(
    axes: plt.Axes,
    x_values: pd.Series,
    y_values: pd.Series,
    *,
    log_scale: bool = True,
) -> None:
    axes.set_xlim(*axis_limits(x_values))
    axes.set_ylim(*axis_limits(y_values))
    if not log_scale:
        locator = MaxNLocator(nbins=8, steps=(1, 2, 2.5, 5, 10))
        axes.xaxis.set_major_locator(locator)
        axes.yaxis.set_major_locator(MaxNLocator(nbins=8, steps=(1, 2, 2.5, 5, 10)))
        axes.xaxis.set_minor_locator(AutoMinorLocator())
        axes.yaxis.set_minor_locator(AutoMinorLocator())
        return
    x_ticks = multiplier_ticks(x_values)
    y_ticks = multiplier_ticks(y_values)
    axes.set_xticks(x_ticks)
    axes.set_yticks(y_ticks)
    axes.set_xticklabels([f"{tick:g}" for tick in x_ticks])
    axes.set_yticklabels([f"{tick:g}" for tick in y_ticks])
    # Log axes spanning less than a decade fall back to LogFormatterSciNotation on the
    # minor ticks, which prints 2x10^0 next to our plain "2". Keep minors unlabelled.
    axes.xaxis.set_minor_formatter(NullFormatter())
    axes.yaxis.set_minor_formatter(NullFormatter())


def _style_axis(
    axes: plt.Axes,
    *,
    title: str,
    x_label: str = X_LABEL,
    y_label: str = Y_LABEL,
) -> None:
    axes.set_xlabel(x_label, labelpad=4)
    axes.set_ylabel(y_label, labelpad=4)
    axes.set_title(title, loc="center", fontsize=11, fontweight="bold", pad=10)
    axes.grid(False)
    axes.spines["top"].set_visible(False)
    axes.spines["right"].set_visible(False)
    for side in ("left", "bottom"):
        axes.spines[side].set_color("#222222")
        axes.spines[side].set_linewidth(1.05)
    axes.tick_params(which="major", direction="out", length=4.0, width=0.9, colors="#222222", pad=3)
    axes.tick_params(which="minor", direction="out", length=2.2, width=0.6, colors="#555555")


def _reference_lines(axes: plt.Axes) -> None:
    style = (0, (3, 2))
    axes.axvline(1.0, color="#8A8A8A", linewidth=0.9, linestyle=style, zorder=1)
    axes.axhline(1.0, color="#8A8A8A", linewidth=0.9, linestyle=style, zorder=1)


def _high_severity_region(axes: plt.Axes, ry_min: float, rx_min: float) -> Rectangle | None:
    x_lower, x_upper = axes.get_xlim()
    y_lower, y_upper = axes.get_ylim()
    left = max(float(ry_min), float(x_lower))
    bottom = max(float(rx_min), float(y_lower))
    if left >= x_upper or bottom >= y_upper:
        return None
    region = Rectangle(
        (left, bottom),
        x_upper - left,
        y_upper - bottom,
        facecolor=to_rgba(REGION_FACE, 0.32),
        edgecolor=REGION_EDGE,
        linewidth=0.8,
        zorder=1.5,
        clip_on=True,
    )
    axes.add_patch(region)
    return region


def label_rows(
    summary: pd.DataFrame,
    *,
    per_method: int = 1,
    max_labels: int = 4,
    x_column: str = "Ry",
    y_column: str = "Rx",
) -> pd.DataFrame:
    """Pick the few most extreme non-baseline points worth annotating."""

    if summary.empty:
        return summary.copy()
    work = summary[~summary["method_short"].astype(str).eq("RandCV")].copy()
    if work.empty:
        return work
    rows: list[pd.Series] = []
    for method in ordered_methods(work["method_short"]):
        group = work[work["method_short"].astype(str).eq(method)]
        if group.empty:
            continue
        extremes = pd.concat(
            [
                group.sort_values([x_column, "task_id"], ascending=[False, True], kind="stable").head(1),
                group.sort_values([y_column, "task_id"], ascending=[False, True], kind="stable").head(1),
            ]
        ).drop_duplicates(subset=["task_id", "method_short"], keep="first")
        if len(extremes) > per_method:
            extremes = (
                extremes.assign(_score=extremes[[x_column, y_column]].max(axis=1))
                .sort_values("_score", ascending=False, kind="stable")
                .head(per_method)
                .drop(columns="_score")
            )
        rows.extend(row for _, row in extremes.iterrows())
    if not rows:
        return work.iloc[0:0].copy()
    result = pd.DataFrame(rows).drop_duplicates(subset=["task_id", "method_short"], keep="first")
    result = result.assign(_score=result[[x_column, y_column]].max(axis=1))
    result = result.sort_values("_score", ascending=False, kind="stable").head(max_labels)
    return result.drop(columns="_score").reset_index(drop=True)


def _legend_row_major(labels: Sequence[str], ncol: int) -> list[int]:
    if ncol <= 1 or len(labels) <= ncol:
        return list(range(len(labels)))
    return [index for column in range(ncol) for index in range(column, len(labels), ncol)]


def _save(figure: plt.Figure, base: Path, formats: Iterable[str], dpi: int) -> list[Path]:
    base.parent.mkdir(parents=True, exist_ok=True)
    requested_formats = tuple(str(fmt).lower() for fmt in formats)
    if requested_formats != ("png",):
        raise ValueError("generated figures must use PNG-only output")
    written: list[Path] = []
    for fmt in requested_formats:
        path = base.with_suffix(f".{fmt}")
        figure.savefig(path, dpi=dpi, bbox_inches="tight")
        written.append(path)
    plt.close(figure)
    return written


def plot_overview(
    summary: pd.DataFrame,
    output_dir: str | Path,
    *,
    title: str = "Pure OOD: Y-X severity across tasks",
    formats: Iterable[str] = ("png",),
    dpi: int = 300,
    highlight_region: tuple[float, float] | None = HIGH_SEVERITY_REGION,
    stem: str = "yx_severity_map_all_tasks",
    x_column: str = "Ry",
    y_column: str = "Rx",
    x_label: str = X_LABEL,
    y_label: str = Y_LABEL,
    log_scale: bool = True,
) -> list[Path]:
    """Draw every task and protocol on one severity map.

    ``log_scale=True`` preserves the published log-log view.  Set it to ``False``
    for a linear-coordinate rendering of the same severity ratios.
    """

    work = plottable_yz_summary(summary) if y_column == "Rz" else plottable_summary(summary)
    if work.empty:
        raise ValueError("severity summary has no plottable rows")
    apply_rc()
    markers = task_marker_map(work["task_id"])
    figure, axes = plt.subplots(figsize=(7.2, 4.6))
    method_handles: dict[str, object] = {}
    task_handles: dict[str, Line2D] = {}

    for _, row in work.iterrows():
        method = str(row["method_short"])
        task = str(row["task_id"])
        marker = markers.get(task, "o")
        baseline = method == "RandCV"
        point = axes.scatter(
            row[x_column],
            row[y_column],
            s=46 if baseline else 38,
            color=METHOD_COLORS.get(method, "#333333"),
            marker=marker,
            alpha=0.9,
            edgecolors="#222222" if baseline else "#ffffff",
            linewidths=0.75 if baseline else 0.45,
            zorder=3,
        )
        method_handles.setdefault(method, point)
        task_handles.setdefault(
            task,
            Line2D(
                [0],
                [0],
                marker=marker,
                linestyle="None",
                color="#333333",
                markerfacecolor="#333333",
                markersize=5,
                label=task,
            ),
        )

    scale = "log" if log_scale else "linear"
    axes.set_xscale(scale)
    axes.set_yscale(scale)
    _set_ticks(axes, work[x_column], work[y_column], log_scale=log_scale)
    if highlight_region is not None:
        _high_severity_region(axes, highlight_region[0], highlight_region[1])
    _reference_lines(axes)
    _style_axis(axes, title=title, x_label=x_label, y_label=y_label)

    method_labels = [label for label in ordered_methods(method_handles) if label in method_handles]
    method_legend = axes.legend(
        [method_handles[label] for label in method_labels],
        method_labels,
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        frameon=False,
        fontsize=6.4,
        title="Protocol",
        title_fontsize=7,
        ncol=2 if len(method_labels) > 4 else 1,
        markerscale=0.78,
        handletextpad=0.3,
        labelspacing=0.26,
        columnspacing=0.7,
        borderaxespad=0.0,
    )
    method_legend.get_title().set_fontweight("semibold")
    axes.add_artist(method_legend)

    task_labels = ordered_tasks(task_handles)
    task_ncol = 2 if len(task_labels) > 4 else 1
    order = _legend_row_major(task_labels, task_ncol)
    task_legend = axes.legend(
        [task_handles[task_labels[index]] for index in order],
        [task_labels[index] for index in order],
        loc="upper left",
        bbox_to_anchor=(1.01, 0.52),
        frameon=False,
        fontsize=6.2,
        title="Task",
        title_fontsize=7,
        ncol=task_ncol,
        markerscale=0.82,
        handletextpad=0.25,
        labelspacing=0.24,
        columnspacing=0.65,
        borderaxespad=0.0,
    )
    task_legend.get_title().set_fontweight("semibold")
    figure.subplots_adjust(left=0.11, right=0.79, bottom=0.14, top=0.88)
    return _save(figure, Path(output_dir) / "overview" / stem, formats, dpi)


def plot_by_task(
    summary: pd.DataFrame,
    output_dir: str | Path,
    *,
    scope_label: str = "Pure OOD",
    formats: Iterable[str] = ("png",),
    dpi: int = 300,
    stem: str = "yx_severity_map",
    x_column: str = "Ry",
    y_column: str = "Rx",
    x_label: str = X_LABEL,
    y_label: str = Y_LABEL,
    log_scale: bool = True,
) -> list[Path]:
    """Draw one small panel per task, annotating each protocol inline."""

    work = plottable_yz_summary(summary) if y_column == "Rz" else plottable_summary(summary)
    if work.empty:
        raise ValueError("severity summary has no plottable rows")
    apply_rc()
    written: list[Path] = []
    for task in ordered_tasks(work["task_id"]):
        group = work[work["task_id"].astype(str).eq(task)].copy()
        group["_method_rank"] = group["method_short"].map(method_rank)
        group = group.sort_values(["_method_rank", "method_short"], kind="stable")
        figure, axes = plt.subplots(figsize=(4.1, 3.2))
        for _, row in group.iterrows():
            method = str(row["method_short"])
            baseline = method == "RandCV"
            axes.scatter(
                row[x_column],
                row[y_column],
                s=46 if baseline else 38,
                color=METHOD_COLORS.get(method, "#333333"),
                edgecolors="#222222" if baseline else "#ffffff",
                linewidths=0.75 if baseline else 0.45,
                alpha=0.92,
                label=method,
                zorder=3,
            )
            axes.annotate(
                method,
                (row[x_column], row[y_column]),
                xytext=(6, 5),
                textcoords="offset points",
                fontsize=6.5,
                color="#222222",
            )
        scale = "log" if log_scale else "linear"
        axes.set_xscale(scale)
        axes.set_yscale(scale)
        _set_ticks(axes, group[x_column], group[y_column], log_scale=log_scale)
        _reference_lines(axes)
        _style_axis(
            axes,
            title=f"{scope_label}: {task}",
            x_label=x_label,
            y_label=y_label,
        )
        handles, labels = axes.get_legend_handles_labels()
        if handles:
            axes.legend(
                handles,
                labels,
                loc="upper right",
                frameon=False,
                fontsize=6.5,
                markerscale=0.82,
                handletextpad=0.3,
                labelspacing=0.25,
            )
        figure.tight_layout(pad=0.8)
        base = Path(output_dir) / "by_task" / safe_filename(task) / stem
        written.extend(_save(figure, base, formats, dpi))
    return written


def plot_yz_overview(
    summary: pd.DataFrame,
    output_dir: str | Path,
    *,
    title: str = "Pure OOD: Y-Z severity across tasks",
    formats: Iterable[str] = ("png",),
    dpi: int = 300,
    highlight_region: tuple[float, float] | None = HIGH_SEVERITY_REGION,
    log_scale: bool = True,
) -> list[Path]:
    """Draw the new Ry/Rz overview while leaving the Y-X plot unchanged."""

    return plot_overview(
        summary,
        output_dir,
        title=title,
        formats=formats,
        dpi=dpi,
        highlight_region=highlight_region,
        stem="yz_severity_map_all_tasks",
        x_column="Ry",
        y_column="Rz",
        x_label=X_LABEL,
        y_label=Z_LABEL,
        log_scale=log_scale,
    )


def plot_yz_by_task(
    summary: pd.DataFrame,
    output_dir: str | Path,
    *,
    scope_label: str = "Pure OOD",
    formats: Iterable[str] = ("png",),
    dpi: int = 300,
    log_scale: bool = True,
) -> list[Path]:
    """Draw one Ry/Rz panel per task."""

    return plot_by_task(
        summary,
        output_dir,
        scope_label=scope_label,
        formats=formats,
        dpi=dpi,
        stem="yz_severity_map",
        x_column="Ry",
        y_column="Rz",
        x_label=X_LABEL,
        y_label=Z_LABEL,
        log_scale=log_scale,
    )
