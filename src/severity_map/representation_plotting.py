"""Publication plotting for raw, fold-preserving representation profiles."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from PIL import Image

PROTOCOL_COLORS: Mapping[str, str] = {
    "RandCV": "#7F8582",
    "Extra.": "#E58A1F",
    "LOCO": "#7768D2",
    "SX-sgl": "#3F8F95",
    "SX-cls": "#1F5A99",
    "SY-sgl": "#D9534F",
    "SY-cls": "#98478F",
}
TASK_MARKERS: tuple[str, ...] = ("o", "s", "^", "D", "v", "P", "X", "*", "h", "<")
ALL_METHODS: tuple[str, ...] = (
    "RandCV",
    "Extra.",
    "LOCO",
    "SX-sgl",
    "SX-cls",
    "SY-sgl",
    "SY-cls",
)
CORE_METHODS: tuple[str, ...] = ("RandCV", "Extra.", "LOCO")
PERFORMANCE_REPRESENTATION_STYLES: Mapping[str, Mapping[str, str]] = {
    "native": {
        "color": "#4F72A8",
        "marker": "o",
        "label": "native alloy features",
    },
    "composition_fraction_v1": {
        "color": "#4F8B77",
        "marker": "s",
        "label": "element fractions",
    },
    "ofm": {
        "color": "#7768D2",
        "marker": "D",
        "label": "OFM",
    },
}
_PERFORMANCE_METRICS: Mapping[str, str] = {
    "pooled_r2": r"Pooled Random-CV $R^2$ (out-of-fold)",
    "pooled_nrmse": "Normalized Random-CV RMSE (RMSE / task target SD)",
}


def _save_png(figure: plt.Figure, output: Path, dpi: int) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f"{output.stem}_", suffix=".png", dir=output.parent)
    os.close(descriptor)
    temporary = Path(name)
    try:
        figure.savefig(temporary, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    with Image.open(output) as image:
        observed = image.info.get("dpi")
        if image.format != "PNG" or not observed or any(
            abs(float(value) - dpi) > 1 for value in observed
        ):
            raise ValueError(f"invalid {dpi}-dpi PNG: {output}")


def plot_fold_profile(
    folds: pd.DataFrame,
    path: str | Path,
    *,
    methods: Sequence[str] = ALL_METHODS,
    task_order: Sequence[str] | None = None,
    title: str | None = None,
    expected_count: int | None = None,
    dpi: int = 600,
) -> Path:
    """Plot individual environments with protocol color and task marker.

    The axes are always full-range linear coordinates with ``x=Rx`` and ``y=Ry``.
    RandCV folds remain visible as hollow gray markers but are never aggregated.
    """

    required = {"task_id", "method_short", "fold", "Rx", "Ry"}
    missing = sorted(required.difference(folds.columns))
    if missing:
        raise ValueError(f"fold profile is missing columns: {missing}")
    if dpi != 600:
        raise ValueError("formal profile figures require 600 dpi")
    output = Path(path)
    if output.suffix.lower() != ".png":
        raise ValueError("profile figures must use an explicit .png suffix")
    unknown = sorted(set(methods).difference(PROTOCOL_COLORS))
    if unknown:
        raise ValueError(f"unknown protocol colors: {unknown}")
    source = folds[folds["method_short"].isin(methods)].copy()
    source[["Rx", "Ry"]] = source[["Rx", "Ry"]].apply(pd.to_numeric, errors="coerce")
    if source.empty or not np.isfinite(source[["Rx", "Ry"]].to_numpy(dtype=float)).all():
        raise ValueError("profile plot has no finite selected fold environments")
    if (source[["Rx", "Ry"]] <= 0).any().any():
        raise ValueError("severity ratios must be positive")
    if expected_count is not None and len(source) != expected_count:
        raise ValueError(f"expected {expected_count} plotted environments, found {len(source)}")

    observed_tasks = list(dict.fromkeys(source["task_id"].astype(str)))
    tasks = list(task_order or observed_tasks)
    if set(tasks) != set(observed_tasks) or len(tasks) != len(set(tasks)):
        raise ValueError("task_order must contain every plotted task exactly once")
    if len(tasks) > len(TASK_MARKERS):
        raise ValueError("not enough distinct task markers")
    marker_by_task = dict(zip(tasks, TASK_MARKERS, strict=True))

    figure, axis = plt.subplots(figsize=(178 / 25.4, 145 / 25.4))
    try:
        for method in methods:
            method_rows = source[source["method_short"].astype(str).eq(method)]
            for task in tasks:
                rows = method_rows[method_rows["task_id"].astype(str).eq(task)]
                if rows.empty:
                    continue
                common = {
                    "x": rows["Rx"],
                    "y": rows["Ry"],
                    "s": 22 if method == "RandCV" else 18 if method == "LOCO" else 24,
                    "marker": marker_by_task[task],
                    "linewidths": 0.65 if method == "RandCV" else 0.35,
                    "alpha": 0.82 if method == "LOCO" else 0.92,
                    "zorder": 3 if method != "RandCV" else 2,
                }
                if method == "RandCV":
                    axis.scatter(
                        **common,
                        facecolors="none",
                        edgecolors=PROTOCOL_COLORS[method],
                    )
                else:
                    axis.scatter(
                        **common,
                        color=PROTOCOL_COLORS[method],
                        edgecolors="white",
                    )
        axis.axvline(1.0, color="#A8ACAF", linewidth=0.65, linestyle="--", zorder=1)
        axis.axhline(1.0, color="#A8ACAF", linewidth=0.65, linestyle="--", zorder=1)
        axis.set_xlabel(r"Covariate severity, $R_x$")
        axis.set_ylabel(r"Target severity, $R_y$")
        axis.set_xscale("linear")
        axis.set_yscale("linear")
        x_max = float(source["Rx"].max())
        y_max = float(source["Ry"].max())
        axis.set_xlim(0.0, x_max * 1.04 if x_max > 0 else 1.0)
        axis.set_ylim(0.0, y_max * 1.04 if y_max > 0 else 1.0)
        if title:
            axis.set_title(title, loc="left", fontweight="semibold", fontsize=9)
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(direction="out")

        task_handles = [
            Line2D(
                [0],
                [0],
                marker=marker_by_task[task],
                linestyle="None",
                color="#55595C",
                markerfacecolor="#55595C",
                markeredgecolor="#55595C",
                markersize=5.2,
                label=task,
            )
            for task in tasks
        ]
        figure.legend(
            handles=task_handles,
            title="Task (marker)",
            loc="lower center",
            bbox_to_anchor=(0.5, 0.075),
            frameon=False,
            fontsize=6.0,
            title_fontsize=6.6,
            ncol=5,
            handletextpad=0.25,
            columnspacing=0.65,
            labelspacing=0.28,
            borderaxespad=0,
        )
        method_handles: list[Line2D] = []
        for method in methods:
            if method == "RandCV":
                handle = Line2D(
                    [0], [0], marker="o", linestyle="None", markerfacecolor="none",
                    markeredgecolor=PROTOCOL_COLORS[method], markersize=5.2, label=method,
                )
            else:
                handle = Line2D(
                    [0], [0], marker="o", linestyle="None", color=PROTOCOL_COLORS[method],
                    markeredgecolor="white", markersize=5.2, label=method,
                )
            method_handles.append(handle)
        figure.legend(
            handles=method_handles,
            title="Protocol (color)",
            loc="lower center",
            bbox_to_anchor=(0.5, 0.005),
            frameon=False,
            fontsize=6.0,
            title_fontsize=6.6,
            ncol=len(method_handles),
            handletextpad=0.25,
            columnspacing=0.7,
            labelspacing=0.28,
            borderaxespad=0,
        )
        figure.subplots_adjust(left=0.11, right=0.98, bottom=0.27, top=0.92)
        _save_png(figure, output, dpi)
    finally:
        plt.close(figure)
    return output


def plot_performance_vs_extrapolation(
    task_metrics: pd.DataFrame,
    correlations: pd.DataFrame,
    path: str | Path,
    *,
    metric: str,
    connected_tasks: Sequence[str] = (),
    correlation_subset: str = "all_10",
    representation_styles: Mapping[str, Mapping[str, str]] | None = None,
    label_offsets: Mapping[str, Sequence[float]] | None = None,
    dpi: int = 600,
) -> Path:
    """Plot RandomCV task performance against canonical Extrapolation ``Rx``.

    Task identities and optional visual connections are supplied by the caller so
    this plotting API remains independent of any particular dataset or target.
    """

    required_metrics = {
        "task_id",
        "representation_id",
        "pooled_r2",
        "pooled_nrmse",
        "extrapolation_rx",
    }
    missing_metrics = sorted(required_metrics.difference(task_metrics.columns))
    required_correlations = {
        "subset",
        "metric",
        "n_tasks",
        "pearson_r",
        "spearman_rho",
    }
    missing_correlations = sorted(required_correlations.difference(correlations.columns))
    if missing_metrics or missing_correlations:
        raise ValueError(
            "performance plot inputs are missing columns: "
            f"task_metrics={missing_metrics}, correlations={missing_correlations}"
        )
    if metric not in _PERFORMANCE_METRICS:
        raise ValueError(f"unsupported performance metric: {metric}")
    output = Path(path)
    if output.suffix.lower() != ".png" or dpi != 600:
        raise ValueError("performance figure must be an explicit 600-dpi PNG")
    if task_metrics.empty or task_metrics["task_id"].astype(str).duplicated().any():
        raise ValueError("performance figure requires one row per task")

    work = task_metrics.copy()
    numeric_columns = ("pooled_r2", "pooled_nrmse", "extrapolation_rx")
    work[list(numeric_columns)] = work[list(numeric_columns)].apply(
        pd.to_numeric,
        errors="coerce",
    )
    if not np.isfinite(work[list(numeric_columns)].to_numpy(dtype=float)).all():
        raise ValueError("performance figure metrics must be finite")
    if (work["pooled_nrmse"] < 0).any() or (work["extrapolation_rx"] <= 0).any():
        raise ValueError("NRMSE must be non-negative and Extrapolation Rx must be positive")

    styles = PERFORMANCE_REPRESENTATION_STYLES if representation_styles is None else representation_styles
    if not styles:
        raise ValueError("performance-plot representation styles must not be empty")
    invalid_styles = sorted(
        representation
        for representation, style in styles.items()
        if not {"color", "marker", "label"}.issubset(style)
    )
    if invalid_styles:
        raise ValueError(f"performance-plot styles are incomplete: {invalid_styles}")
    representation_ids = list(dict.fromkeys(work["representation_id"].astype(str)))
    unknown = sorted(set(representation_ids).difference(styles))
    if unknown:
        raise ValueError(f"unknown performance-plot representation IDs: {unknown}")
    correlation_rows = correlations[
        correlations["subset"].astype(str).eq(correlation_subset)
        & correlations["metric"].astype(str).eq(metric)
    ]
    if len(correlation_rows) != 1:
        raise ValueError(
            f"expected one {correlation_subset!r} correlation row for {metric}"
        )
    correlation = correlation_rows.iloc[0]
    correlation_values = np.asarray(
        [correlation["pearson_r"], correlation["spearman_rho"]],
        dtype=float,
    )
    if not np.isfinite(correlation_values).all():
        raise ValueError("performance correlations must be finite")
    if int(correlation["n_tasks"]) != len(work):
        raise ValueError("performance correlation task count does not match plotted tasks")

    task_ids = set(work["task_id"].astype(str))
    validated_offsets: dict[str, tuple[float, float]] | None = None
    if label_offsets is not None:
        if set(label_offsets) != task_ids:
            raise ValueError("label_offsets must define every plotted task exactly once")
        validated_offsets = {}
        for task, offset in label_offsets.items():
            if len(offset) != 2 or not np.isfinite(np.asarray(offset, dtype=float)).all():
                raise ValueError(f"label offset for {task!r} must be a finite pair")
            validated_offsets[str(task)] = (float(offset[0]), float(offset[1]))

    connected = tuple(str(task) for task in connected_tasks)
    if len(connected) != len(set(connected)):
        raise ValueError("connected_tasks must not contain duplicates")
    missing_connected = sorted(set(connected).difference(work["task_id"].astype(str)))
    if missing_connected:
        raise ValueError(f"connected tasks are absent from performance data: {missing_connected}")

    figure, axis = plt.subplots(figsize=(178 / 25.4, 125 / 25.4))
    try:
        ordered_representations = [
            representation
            for representation in styles
            if representation in representation_ids
        ]
        for representation in ordered_representations:
            rows = work[work["representation_id"].astype(str).eq(representation)]
            style = styles[representation]
            axis.scatter(
                rows[metric],
                rows["extrapolation_rx"],
                s=34,
                marker=style["marker"],
                color=style["color"],
                edgecolor="white",
                linewidth=0.6,
                alpha=0.94,
                label=style["label"],
                zorder=3,
            )
        if len(connected) >= 2:
            connected_rows = work.set_index(work["task_id"].astype(str)).loc[list(connected)]
            axis.plot(
                connected_rows[metric],
                connected_rows["extrapolation_rx"],
                color="#78837F",
                linewidth=0.8,
                alpha=0.7,
                zorder=2,
            )

        x_values = work[metric].to_numpy(dtype=float)
        x_midpoint = float(np.min(x_values) + np.ptp(x_values) / 2)
        vertical_offsets = (8, -13, 16, -20, 5)
        for index, row in enumerate(
            work.sort_values([metric, "task_id"], kind="mergesort").itertuples(index=False)
        ):
            task_id = str(row.task_id)
            x_value = float(getattr(row, metric))
            if validated_offsets is None:
                place_right = x_value >= x_midpoint
                offset = (
                    6 if place_right else -6,
                    vertical_offsets[index % len(vertical_offsets)],
                )
                horizontal_alignment = "left" if place_right else "right"
            else:
                offset = validated_offsets[task_id]
                horizontal_alignment = "left"
            axis.annotate(
                task_id,
                (x_value, float(row.extrapolation_rx)),
                xytext=offset,
                textcoords="offset points",
                ha=horizontal_alignment,
                va="center",
                fontsize=5.8,
                color="#20272B",
                bbox={
                    "boxstyle": "round,pad=0.10",
                    "facecolor": "white",
                    "edgecolor": "none",
                    "alpha": 0.82,
                },
            )

        task_count = int(correlation["n_tasks"])
        annotation = (
            f"all {task_count} tasks: Pearson r = {float(correlation['pearson_r']):.2f}\n"
            f"Spearman rho = {float(correlation['spearman_rho']):.2f}"
        )
        axis.text(
            0.03,
            0.97,
            annotation,
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontsize=6.2,
            color="#737B80",
            bbox={
                "boxstyle": "round,pad=0.25",
                "facecolor": "white",
                "edgecolor": "#D6DBDE",
                "linewidth": 0.6,
            },
        )
        axis.set_xlabel(_PERFORMANCE_METRICS[metric])
        axis.set_ylabel(r"Extrapolation $R_x$")
        axis.set_xscale("linear")
        axis.set_yscale("linear")
        axis.margins(x=0.08, y=0.10)
        axis.grid(axis="y", color="#D6DBDE", linewidth=0.45, alpha=0.8)
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(
            loc="upper left",
            bbox_to_anchor=(1.01, 1.0),
            borderaxespad=0.0,
            fontsize=6.2,
            frameon=True,
            facecolor="white",
            edgecolor="#D6DBDE",
        )
        axis.set_title(
            "CatBoost nested Random-CV performance versus extrapolation severity",
            fontsize=8,
        )
        figure.tight_layout(pad=0.8)
        _save_png(figure, output, dpi)
    finally:
        plt.close(figure)
    return output


def plot_representation_extra_comparison(
    summary: pd.DataFrame,
    path: str | Path,
    *,
    task_order: Sequence[str],
    dpi: int = 600,
) -> Path:
    """Compare paired-task Extra. Rx across representation profiles."""

    required = {"profile_id", "task_id", "method_short", "Rx"}
    missing = sorted(required.difference(summary.columns))
    if missing:
        raise ValueError(f"representation comparison is missing columns: {missing}")
    output = Path(path)
    if output.suffix.lower() != ".png" or dpi != 600:
        raise ValueError("comparison figure must be an explicit 600-dpi PNG")
    work = summary[
        summary["method_short"].eq("Extra.") & summary["task_id"].isin(task_order)
    ].copy()
    profiles = list(dict.fromkeys(work["profile_id"].astype(str)))
    if len(profiles) != 2 or len(work) != 2 * len(task_order):
        raise ValueError("Extra. comparison requires two profiles and every paired task")
    x = np.arange(len(task_order), dtype=float)
    width = 0.34
    figure, axis = plt.subplots(figsize=(95 / 25.4, 75 / 25.4))
    try:
        colors = ("#3F8F95", "#7768D2")
        for index, profile in enumerate(profiles):
            rows = work[work["profile_id"].eq(profile)].set_index("task_id").loc[list(task_order)]
            axis.bar(
                x + (index - 0.5) * width,
                rows["Rx"].to_numpy(dtype=float),
                width=width,
                color=colors[index],
                label=profile.replace("_", " ").title(),
            )
        axis.axhline(1.0, color="#A8ACAF", linewidth=0.65, linestyle="--")
        axis.set_xticks(x, task_order, rotation=15, ha="right", fontsize=6.2)
        axis.set_ylabel(r"Extrapolation $R_x$", fontsize=7)
        axis.tick_params(axis="y", labelsize=6.2)
        axis.set_ylim(bottom=0)
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(frameon=False, fontsize=6.2)
        figure.tight_layout(pad=0.8)
        _save_png(figure, output, dpi)
    finally:
        plt.close(figure)
    return output


def plot_paired_metric_differences(
    statistics: pd.DataFrame,
    path: str | Path,
    *,
    dpi: int = 600,
) -> Path:
    """Plot paired representation differences and bootstrap intervals by metric."""

    required = {"task_id", "protocol", "metric", "difference_left_minus_right", "ci_low", "ci_high"}
    missing = sorted(required.difference(statistics.columns))
    if missing:
        raise ValueError(f"paired statistics are missing columns: {missing}")
    output = Path(path)
    if output.suffix.lower() != ".png" or dpi != 600:
        raise ValueError("paired metric figure must be an explicit 600-dpi PNG")
    metrics = [metric for metric in ("mae", "rmse", "nrmse", "r2") if metric in set(statistics["metric"])]
    figure, axes = plt.subplots(2, 2, figsize=(178 / 25.4, 105 / 25.4))
    try:
        for axis, metric in zip(axes.ravel(), metrics, strict=False):
            rows = statistics[statistics["metric"].eq(metric)].reset_index(drop=True)
            positions = np.arange(len(rows))
            values = rows["difference_left_minus_right"].to_numpy(dtype=float)
            errors = np.maximum(
                np.vstack(
                    [
                        values - rows["ci_low"].to_numpy(dtype=float),
                        rows["ci_high"].to_numpy(dtype=float) - values,
                    ]
                ),
                0.0,
            )
            colors = ["#E58A1F" if protocol == "Extrapolation" else "#7F8582" for protocol in rows["protocol"]]
            axis.errorbar(values, positions, xerr=errors, fmt="none", ecolor="#6B7073", capsize=2, linewidth=0.8)
            axis.scatter(values, positions, color=colors, s=20, zorder=3)
            axis.axvline(0, color="#A8ACAF", linestyle="--", linewidth=0.65)
            axis.set_yticks(
                positions,
                [f"{row.task_id} / {row.protocol}" for row in rows.itertuples(index=False)],
                fontsize=6,
            )
            axis.set_title(f"Δ{metric.upper()} (composition − OFM)", fontsize=7)
            axis.spines[["top", "right"]].set_visible(False)
        for axis in axes.ravel()[len(metrics) :]:
            axis.axis("off")
        figure.tight_layout(pad=0.8)
        _save_png(figure, output, dpi)
    finally:
        plt.close(figure)
    return output

def plot_matbench_loco_profile(
    folds: pd.DataFrame,
    path: str | Path,
    *,
    task_order: Sequence[str],
    expected_count: int = 100,
    annotate_folds: bool = False,
    dpi: int = 600,
) -> Path:
    """Plot every Matbench LOCO environment in raw Rx/Ry coordinates."""

    required = {"task_id", "method_short", "fold", "Rx", "Ry"}
    missing = sorted(required.difference(folds.columns))
    if missing:
        raise ValueError(f"Matbench LOCO table is missing columns: {missing}")
    work = folds[
        folds["method_short"].eq("LOCO") & folds["task_id"].isin(task_order)
    ].copy()
    if len(work) != expected_count or work["fold"].nunique() != 50:
        raise ValueError(f"expected {expected_count} Matbench LOCO rows over 50 folds")
    work[["Rx", "Ry"]] = work[["Rx", "Ry"]].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(work[["Rx", "Ry"]].to_numpy(dtype=float)).all():
        raise ValueError("Matbench LOCO coordinates must be finite")
    output = Path(path)
    if output.suffix.lower() != ".png" or dpi != 600:
        raise ValueError("Matbench LOCO figure must be an explicit 600-dpi PNG")
    figure, axis = plt.subplots(figsize=(115 / 25.4, 92 / 25.4))
    try:
        markers = ("h", "<")
        for task, marker in zip(task_order, markers, strict=True):
            rows = work[work["task_id"].eq(task)]
            axis.scatter(
                rows["Rx"],
                rows["Ry"],
                s=21,
                marker=marker,
                color=PROTOCOL_COLORS["LOCO"],
                edgecolor="white",
                linewidth=0.4,
                alpha=0.82,
                label=task,
            )
            if annotate_folds:
                for row in rows.itertuples(index=False):
                    axis.annotate(
                        str(row.fold).replace("fold_", ""),
                        (row.Rx, row.Ry),
                        xytext=(2, 1),
                        textcoords="offset points",
                        fontsize=3.3,
                        color="#4E4A75",
                    )
        axis.axvline(1.0, color="#A8ACAF", linewidth=0.65, linestyle="--")
        axis.axhline(1.0, color="#A8ACAF", linewidth=0.65, linestyle="--")
        axis.set_xlabel(r"Covariate severity, $R_x$")
        axis.set_ylabel(r"Target severity, $R_y$")
        axis.set_xlim(0, float(work["Rx"].max()) * 1.04)
        axis.set_ylim(0, float(work["Ry"].max()) * 1.04)
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(frameon=False, fontsize=6.2)
        figure.tight_layout(pad=0.8)
        _save_png(figure, output, dpi)
    finally:
        plt.close(figure)
    return output


def plot_loco_representation_distribution(
    folds: pd.DataFrame,
    path: str | Path,
    *,
    task_order: Sequence[str],
    expected_count: int = 200,
    dpi: int = 600,
) -> Path:
    """Compare unpaired representation-specific LOCO distributions without fold pairing."""

    required = {"profile_id", "task_id", "fold", "Rx", "Ry", "pairing_status"}
    missing = sorted(required.difference(folds.columns))
    if missing:
        raise ValueError(f"LOCO distribution table is missing columns: {missing}")
    if len(folds) != expected_count or set(folds["pairing_status"].astype(str)) != {
        "unpaired_representation_specific"
    }:
        raise ValueError("LOCO comparison must contain 200 explicitly unpaired rows")
    profiles = [profile for profile in ("composition", "ofm") if profile in set(folds["profile_id"])]
    if len(profiles) != 2:
        raise ValueError("LOCO distribution requires composition and OFM profiles")
    output = Path(path)
    if output.suffix.lower() != ".png" or dpi != 600:
        raise ValueError("LOCO distribution figure must be an explicit 600-dpi PNG")
    labels = [(task, profile) for task in task_order for profile in profiles]
    colors = {"composition": "#3F8F95", "ofm": "#7768D2"}
    figure, axes = plt.subplots(1, 2, figsize=(178 / 25.4, 78 / 25.4))
    try:
        for axis, metric in zip(axes, ("Rx", "Ry"), strict=True):
            for position, (task, profile) in enumerate(labels):
                rows = folds[
                    folds["task_id"].eq(task) & folds["profile_id"].eq(profile)
                ].copy()
                fold_numbers = rows["fold"].str.replace("fold_", "", regex=False).astype(int)
                jitter = ((fold_numbers.to_numpy() % 11) - 5) * 0.012
                axis.scatter(
                    np.full(len(rows), position, dtype=float) + jitter,
                    rows[metric],
                    s=12,
                    color=colors[profile],
                    alpha=0.7,
                    edgecolor="white",
                    linewidth=0.25,
                )
                axis.plot(
                    [position - 0.22, position + 0.22],
                    [rows[metric].median()] * 2,
                    color="#202427",
                    linewidth=1.0,
                )
            axis.set_xticks(
                np.arange(len(labels)),
                [f"{task.replace('Matbench log-', '')}\n{profile.upper() if profile == 'ofm' else 'Comp.'}" for task, profile in labels],
                fontsize=5.6,
            )
            axis.set_ylabel(rf"LOCO ${metric[0]}_{{{metric[1].lower()}}}$")
            axis.set_ylim(bottom=0)
            axis.spines[["top", "right"]].set_visible(False)
        handles = [
            Line2D([0], [0], marker="o", linestyle="None", color=color, label=label)
            for label, color in (("Composition", colors["composition"]), ("OFM", colors["ofm"]))
        ]
        figure.legend(handles=handles, loc="upper center", ncol=2, frameon=False, fontsize=6.2)
        figure.subplots_adjust(left=0.09, right=0.98, bottom=0.20, top=0.84, wspace=0.34)
        _save_png(figure, output, dpi)
    finally:
        plt.close(figure)
    return output


def plot_element_frequency_comparison(
    frequency: pd.DataFrame,
    path: str | Path,
    *,
    top_elements: int = 12,
    dpi: int = 600,
) -> Path:
    """Plot data-driven High-K/High-G element occurrence against the complete database."""

    required = {"group", "element", "occurrence_frequency"}
    missing = sorted(required.difference(frequency.columns))
    if missing or top_elements <= 0:
        raise ValueError(f"element frequency is missing {missing} or top_elements is invalid")
    groups = ("complete_database", "High-K", "High-G")
    work = frequency[frequency["group"].isin(groups)].copy()
    if set(work["group"]) != set(groups):
        raise ValueError("element frequency requires complete_database, High-K, and High-G")
    ranked = (
        work[work["group"].isin(["High-K", "High-G"])]
        .groupby("element", sort=False)["occurrence_frequency"]
        .max()
        .nlargest(top_elements)
        .index.tolist()
    )
    output = Path(path)
    if output.suffix.lower() != ".png" or dpi != 600:
        raise ValueError("element frequency figure must be an explicit 600-dpi PNG")
    colors = {"complete_database": "#9EA4A7", "High-K": "#4C72B0", "High-G": "#DD8452"}
    figure, axis = plt.subplots(figsize=(105 / 25.4, 85 / 25.4))
    try:
        y = np.arange(len(ranked), dtype=float)
        offsets = {"complete_database": -0.18, "High-K": 0.0, "High-G": 0.18}
        for group in groups:
            lookup = work[work["group"].eq(group)].set_index("element")["occurrence_frequency"]
            values = np.asarray([lookup.get(element, 0.0) for element in ranked], dtype=float)
            axis.scatter(values, y + offsets[group], s=20, color=colors[group], label=group.replace("_", " "))
        axis.set_yticks(y, ranked)
        axis.invert_yaxis()
        axis.set_xlabel("Material occurrence frequency")
        axis.set_xlim(left=0)
        axis.grid(axis="x", color="#E4E7E8", linewidth=0.5)
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(frameon=False, fontsize=5.8)
        figure.tight_layout(pad=0.8)
        _save_png(figure, output, dpi)
    finally:
        plt.close(figure)
    return output


def plot_chemical_system_comparison(
    systems: pd.DataFrame,
    path: str | Path,
    *,
    top_systems: int = 10,
    dpi: int = 600,
) -> Path:
    """Plot the most frequent observed chemical systems without manual family labels."""

    required = {"group", "chemical_system", "frequency"}
    missing = sorted(required.difference(systems.columns))
    if missing or top_systems <= 0:
        raise ValueError(f"chemical-system table is missing {missing} or top_systems is invalid")
    groups = ("High-K", "High-G")
    work = systems[systems["group"].isin(groups)].copy()
    ranked = (
        work.groupby("chemical_system", sort=False)["frequency"]
        .max()
        .nlargest(top_systems)
        .index.tolist()
    )
    output = Path(path)
    if output.suffix.lower() != ".png" or dpi != 600:
        raise ValueError("chemical-system figure must be an explicit 600-dpi PNG")
    figure, axis = plt.subplots(figsize=(120 / 25.4, 88 / 25.4))
    try:
        y = np.arange(len(ranked), dtype=float)
        for group, offset, color in (("High-K", -0.12, "#4C72B0"), ("High-G", 0.12, "#DD8452")):
            lookup = work[work["group"].eq(group)].set_index("chemical_system")["frequency"]
            values = np.asarray([lookup.get(system, 0.0) for system in ranked], dtype=float)
            axis.scatter(values, y + offset, s=20, color=color, label=group)
        axis.set_yticks(y, ranked, fontsize=5.5)
        axis.invert_yaxis()
        axis.set_xlabel("Within-tail system frequency")
        axis.set_xlim(left=0)
        axis.grid(axis="x", color="#E4E7E8", linewidth=0.5)
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(frameon=False, fontsize=6.0)
        figure.tight_layout(pad=0.8)
        _save_png(figure, output, dpi)
    finally:
        plt.close(figure)
    return output


def plot_diversity_vs_database(
    diversity: pd.DataFrame,
    path: str | Path,
    *,
    dpi: int = 600,
) -> Path:
    """Plot null-calibrated diversity effects relative to same-size database subsets."""

    required = {"group", "metric", "delta_vs_null", "null_mean"}
    missing = sorted(required.difference(diversity.columns))
    if missing:
        raise ValueError(f"diversity table is missing columns: {missing}")
    metrics = (
        "pooled_element_entropy",
        "chemical_system_entropy",
        "effective_chemical_systems",
        "bray_curtis_dispersion",
        "jaccard_dispersion",
    )
    groups = ("High-K", "High-G", "K-only", "G-only")
    work = diversity[
        diversity["metric"].isin(metrics) & diversity["group"].isin(groups)
    ].copy()
    if len(work) != len(metrics) * len(groups):
        raise ValueError("diversity figure requires every selected metric/group combination")
    work["relative_delta"] = work["delta_vs_null"] / work["null_mean"].abs()
    output = Path(path)
    if output.suffix.lower() != ".png" or dpi != 600:
        raise ValueError("diversity figure must be an explicit 600-dpi PNG")
    colors = {"High-K": "#4C72B0", "High-G": "#DD8452", "K-only": "#355B91", "G-only": "#B9683D"}
    figure, axis = plt.subplots(figsize=(125 / 25.4, 84 / 25.4))
    try:
        y = np.arange(len(metrics), dtype=float)
        offsets = np.linspace(-0.24, 0.24, len(groups))
        for group, offset in zip(groups, offsets, strict=True):
            rows = work[work["group"].eq(group)].set_index("metric").loc[list(metrics)]
            axis.scatter(
                100 * rows["relative_delta"].to_numpy(dtype=float),
                y + offset,
                s=20,
                color=colors[group],
                label=group,
            )
        axis.axvline(0, color="#6F7477", linewidth=0.7, linestyle="--")
        axis.set_yticks(y, [metric.replace("_", " ") for metric in metrics], fontsize=5.7)
        axis.invert_yaxis()
        axis.set_xlabel("Difference from same-size database null (%)")
        axis.grid(axis="x", color="#E4E7E8", linewidth=0.5)
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(frameon=False, fontsize=5.8, ncol=2)
        figure.tight_layout(pad=0.8)
        _save_png(figure, output, dpi)
    finally:
        plt.close(figure)
    return output
