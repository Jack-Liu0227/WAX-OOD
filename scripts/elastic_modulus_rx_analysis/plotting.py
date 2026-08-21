"""Publication plotting for elastic-modulus representation and mechanism audits."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageStat


INK = "#243038"
NEUTRAL = "#AEB7BE"
K_COLOR = "#5B78A6"
G_COLOR = "#D28C61"
ACCENT = "#6E9F7D"
FORBIDDEN_SUFFIXES = {".pdf", ".svg", ".tif", ".tiff", ".eps"}


def configure_style() -> None:
    """Apply a compact, journal-size Matplotlib style."""

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 7.0,
            "axes.labelsize": 7.0,
            "axes.titlesize": 7.5,
            "axes.linewidth": 0.7,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "xtick.labelsize": 6.2,
            "ytick.labelsize": 6.2,
            "legend.fontsize": 6.2,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def _require_columns(frame: pd.DataFrame, columns: Sequence[str], name: str) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise KeyError(f"{name} is missing required columns: {missing}")


def save_png_atomic(figure: plt.Figure, path: str | Path, *, dpi: int = 600) -> Path:
    """Atomically save and validate a non-blank PNG at the requested DPI."""

    output = Path(path)
    if output.suffix.lower() != ".png":
        forbidden = " (forbidden figure format)" if output.suffix.lower() in FORBIDDEN_SUFFIXES else ""
        raise ValueError(f"figure output must have an explicit .png suffix{forbidden}: {output}")
    if dpi != 600:
        raise ValueError("publication figures must be exported at 600 dpi")
    output.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(
        prefix=f"{output.stem}_", suffix=".png", dir=output.parent
    )
    os.close(handle)
    temporary = Path(temporary_name)
    try:
        figure.savefig(temporary, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    with Image.open(output) as image:
        observed_dpi = image.info.get("dpi")
        if image.format != "PNG" or image.width <= 0 or image.height <= 0:
            raise ValueError(f"invalid PNG output: {output}")
        if observed_dpi is None or any(abs(float(value) - dpi) > 1.0 for value in observed_dpi):
            raise ValueError(f"unexpected PNG DPI for {output}: {observed_dpi}")
        if ImageStat.Stat(image.convert("L")).var[0] <= 1e-6:
            raise ValueError(f"blank PNG output: {output}")
    return output


def _group_colors(groups: Sequence[str]) -> dict[str, str]:
    palette = (K_COLOR, G_COLOR, ACCENT, NEUTRAL)
    return {str(group): palette[index % len(palette)] for index, group in enumerate(groups)}


def plot_chemistry_mechanism(
    element_frequency: pd.DataFrame,
    diversity: pd.DataFrame,
    enrichment: pd.DataFrame,
    path: str | Path,
    *,
    group_column: str = "group",
    element_column: str = "element",
    frequency_column: str = "occurrence_frequency",
    metric_column: str = "metric",
    value_column: str = "value",
    enrichment_column: str = "occurrence_frequency_difference",
    enrichment_series_column: str | None = None,
    ci_low_column: str = "ci_low",
    ci_high_column: str = "ci_high",
    diversity_metrics: Sequence[str] | None = None,
    top_elements: int = 12,
    dpi: int = 600,
) -> Path:
    """Render frequency, diversity, and high-vs-complement enrichment evidence."""

    resolved_frequency = frequency_column
    if resolved_frequency not in element_frequency.columns and "frequency" in element_frequency:
        resolved_frequency = "frequency"
    resolved_enrichment = enrichment_column
    if resolved_enrichment not in enrichment.columns and "difference" in enrichment:
        resolved_enrichment = "difference"
    _require_columns(
        element_frequency,
        (group_column, element_column, resolved_frequency),
        "element frequency",
    )
    _require_columns(enrichment, (element_column, resolved_enrichment), "enrichment")
    if enrichment_series_column is not None:
        _require_columns(enrichment, (enrichment_series_column,), "enrichment")
    if top_elements <= 0:
        raise ValueError("top_elements must be positive")

    frequency = element_frequency.copy()
    frequency[resolved_frequency] = pd.to_numeric(
        frequency[resolved_frequency], errors="coerce"
    )
    if {metric_column, value_column}.issubset(diversity.columns):
        diversity_work = diversity.copy()
    else:
        _require_columns(diversity, (group_column,), "diversity")
        default_metrics = (
            "pooled_element_entropy",
            "effective_elements",
            "mean_material_entropy",
            "chemical_system_entropy",
            "chemical_system_hhi",
            "bray_curtis_dispersion",
        )
        selected_metrics = list(diversity_metrics or default_metrics)
        selected_metrics = [metric for metric in selected_metrics if metric in diversity.columns]
        if not selected_metrics:
            raise KeyError("wide diversity table contains no requested numeric metrics")
        diversity_work = diversity.loc[:, [group_column, *selected_metrics]].melt(
            id_vars=group_column,
            var_name=metric_column,
            value_name=value_column,
        )
    diversity_work[value_column] = pd.to_numeric(diversity_work[value_column], errors="coerce")
    enrichment_work = enrichment.copy()
    enrichment_work[resolved_enrichment] = pd.to_numeric(
        enrichment_work[resolved_enrichment], errors="coerce"
    )
    numeric = [
        frequency[resolved_frequency].to_numpy(dtype=float),
        diversity_work[value_column].to_numpy(dtype=float),
        enrichment_work[resolved_enrichment].to_numpy(dtype=float),
    ]
    if not all(np.isfinite(values).all() for values in numeric):
        raise ValueError("plot inputs contain non-finite values")
    if frequency[resolved_frequency].lt(0).any() or frequency[resolved_frequency].gt(1).any():
        raise ValueError("element frequencies must be within [0, 1]")

    groups = list(dict.fromkeys(frequency[group_column].astype(str)))
    if not groups:
        raise ValueError("element frequency contains no groups")
    colors = _group_colors(groups)
    ranked_elements = (
        frequency.groupby(element_column, sort=False)[resolved_frequency]
        .max()
        .nlargest(top_elements)
        .index.astype(str)
        .tolist()
    )
    frequency = frequency[frequency[element_column].astype(str).isin(ranked_elements)].copy()

    configure_style()
    figure, axes = plt.subplots(
        1,
        3,
        figsize=(183 / 25.4, 72 / 25.4),
        gridspec_kw={"width_ratios": (1.2, 1.0, 1.1), "wspace": 0.72},
    )
    try:
        # a: elemental occurrence frequencies
        y = np.arange(len(ranked_elements), dtype=float)
        height = 0.74 / max(1, len(groups))
        for index, group in enumerate(groups):
            group_rows = frequency[frequency[group_column].astype(str).eq(group)].copy()
            lookup = group_rows.set_index(group_rows[element_column].astype(str))[
                resolved_frequency
            ]
            values = np.array([lookup.get(element, 0.0) for element in ranked_elements])
            offset = (index - (len(groups) - 1) / 2) * height
            axes[0].barh(y + offset, values, height=height, color=colors[group], label=group)
        axes[0].set_yticks(y, ranked_elements)
        axes[0].invert_yaxis()
        axes[0].set_xlabel("Material occurrence frequency")
        axes[0].set_xlim(left=0)
        axes[0].legend(
            loc="lower left",
            bbox_to_anchor=(0.0, 1.01),
            ncol=min(len(groups), 3),
            borderaxespad=0.0,
            fontsize=5.6,
        )

        # b: within-metric relative diversity, with raw values printed at points
        metrics = list(dict.fromkeys(diversity_work[metric_column].astype(str)))
        metric_y = np.arange(len(metrics), dtype=float)
        for group_index, group in enumerate(groups):
            rows = diversity_work[diversity_work[group_column].astype(str).eq(group)].copy()
            lookup = rows.set_index(rows[metric_column].astype(str))[value_column]
            raw = np.array([lookup.get(metric, np.nan) for metric in metrics], dtype=float)
            maxima = np.array(
                [
                    diversity_work.loc[
                        diversity_work[metric_column].astype(str).eq(metric), value_column
                    ].abs().max()
                    for metric in metrics
                ],
                dtype=float,
            )
            relative = np.divide(raw, maxima, out=np.zeros_like(raw), where=maxima > 0)
            offset = (group_index - (len(groups) - 1) / 2) * 0.16
            axes[1].scatter(relative, metric_y + offset, s=20, color=colors[group], label=group)
            for x_value, y_value, raw_value in zip(relative, metric_y + offset, raw, strict=True):
                axes[1].annotate(
                    f"{raw_value:.3g}",
                    (x_value, y_value),
                    xytext=(3, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=5.1,
                    color=colors[group],
                )
        metric_labels = [
            {
                "pooled_element_entropy": "Element entropy",
                "effective_elements": "Effective elements",
                "mean_material_entropy": "Mean material entropy",
                "chemical_system_entropy": "System entropy",
                "chemical_system_hhi": "Chemical-system HHI",
                "bray_curtis_dispersion": "Bray–Curtis dispersion",
            }.get(metric, metric.replace("_", " "))
            for metric in metrics
        ]
        axes[1].set_yticks(metric_y, metric_labels)
        axes[1].tick_params(axis="y", labelsize=5.5)
        axes[1].invert_yaxis()
        axes[1].set_xlim(0, 1.28)
        axes[1].set_xlabel("Within-metric relative value")

        # c: marginal enrichment, optionally with confidence intervals
        ranking = (
            enrichment_work.assign(_abs=enrichment_work[resolved_enrichment].abs())
            .groupby(element_column, sort=False)["_abs"]
            .max()
            .nlargest(top_elements)
        )
        selected = enrichment_work[
            enrichment_work[element_column].astype(str).isin(ranking.index.astype(str))
        ].assign(
            _abs=enrichment_work[resolved_enrichment].abs(),
            _element=enrichment_work[element_column].astype(str),
        )
        element_order = ranking.index.astype(str).tolist()[::-1]
        ey = np.arange(len(element_order), dtype=float)
        if enrichment_series_column is None:
            series_values = ["enrichment"]
            selected["_series"] = "enrichment"
        else:
            selected["_series"] = selected[enrichment_series_column].astype(str)
            series_values = list(dict.fromkeys(selected["_series"]))
        enrichment_colors = _group_colors(series_values)
        for series_index, series in enumerate(series_values):
            rows = selected[selected["_series"].eq(series)].set_index("_element")
            effects = np.array(
                [rows.at[element, resolved_enrichment] if element in rows.index else np.nan for element in element_order],
                dtype=float,
            )
            offset = (series_index - (len(series_values) - 1) / 2) * 0.16
            valid = np.isfinite(effects)
            axes[2].scatter(
                effects[valid],
                ey[valid] + offset,
                s=19,
                color=enrichment_colors[series],
                label=None if enrichment_series_column is None else series,
                zorder=3,
            )
            if {ci_low_column, ci_high_column}.issubset(rows.columns):
                low = np.array(
                    [rows.at[element, ci_low_column] if element in rows.index else np.nan for element in element_order],
                    dtype=float,
                )
                high = np.array(
                    [rows.at[element, ci_high_column] if element in rows.index else np.nan for element in element_order],
                    dtype=float,
                )
                ci_valid = valid & np.isfinite(low) & np.isfinite(high)
                axes[2].errorbar(
                    effects[ci_valid],
                    ey[ci_valid] + offset,
                    xerr=np.vstack(
                        [effects[ci_valid] - low[ci_valid], high[ci_valid] - effects[ci_valid]]
                    ),
                    fmt="none",
                    ecolor=enrichment_colors[series],
                    elinewidth=0.65,
                    capsize=1.5,
                )
        axes[2].axvline(0, color=INK, linewidth=0.65)
        axes[2].set_yticks(ey, element_order)
        axes[2].set_xlabel("Occurrence enrichment\n(high tail − complement)")
        if enrichment_series_column is not None:
            axes[2].legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))

        for label, axis in zip(("a", "b", "c"), axes, strict=True):
            axis.text(-0.17, 1.03, label, transform=axis.transAxes, fontweight="bold", fontsize=8)
            axis.grid(axis="x", color="#E6E9EB", linewidth=0.45, zorder=0)
        return save_png_atomic(figure, path, dpi=dpi)
    finally:
        plt.close(figure)


def plot_representation_rx_comparison(
    comparison: pd.DataFrame,
    path: str | Path,
    *,
    task_column: str = "task_id",
    representation_column: str = "representation_id",
    rx_column: str = "Rx",
    representation_order: Sequence[str] | None = None,
    dpi: int = 600,
) -> Path:
    """Plot paired extrapolation Rx values across arbitrary representations."""

    _require_columns(comparison, (task_column, representation_column, rx_column), "Rx comparison")
    work = comparison.copy()
    work[rx_column] = pd.to_numeric(work[rx_column], errors="coerce")
    if not np.isfinite(work[rx_column].to_numpy(dtype=float)).all() or work[rx_column].le(0).any():
        raise ValueError("Rx values must be finite and positive")
    if work.duplicated([task_column, representation_column]).any():
        raise ValueError("Rx comparison contains duplicate task/representation rows")
    tasks = list(dict.fromkeys(work[task_column].astype(str)))
    representations = (
        list(representation_order)
        if representation_order is not None
        else list(dict.fromkeys(work[representation_column].astype(str)))
    )
    if len(representations) < 2:
        raise ValueError("Rx comparison requires at least two representations")
    wide = work.pivot(index=task_column, columns=representation_column, values=rx_column)
    if any(name not in wide or wide[name].isna().any() for name in representations):
        raise ValueError("every task must have every requested representation")

    configure_style()
    figure, axis = plt.subplots(figsize=(89 / 25.4, 72 / 25.4))
    try:
        x = np.arange(len(representations), dtype=float)
        colors = _group_colors(tasks)
        for task in tasks:
            values = wide.loc[task, representations].to_numpy(dtype=float)
            axis.plot(x, values, color=colors[task], linewidth=1.15, alpha=0.9)
            axis.scatter(x, values, s=25, color=colors[task], edgecolor="white", linewidth=0.45, label=task, zorder=3)
            axis.annotate(
                task,
                (x[-1], values[-1]),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                fontsize=5.8,
                color=colors[task],
            )
        axis.axhline(1.0, color=NEUTRAL, linestyle="--", linewidth=0.7)
        axis.set_xticks(x, representations)
        axis.set_xlim(-0.2, len(representations) - 0.65)
        axis.set_ylabel(r"Extrapolation $R_x$")
        if float(work[rx_column].max()) / float(work[rx_column].min()) >= 8:
            axis.set_yscale("log")
        axis.grid(axis="y", color="#E6E9EB", linewidth=0.45)
        return save_png_atomic(figure, path, dpi=dpi)
    finally:
        plt.close(figure)


def plot_structural_diagnostics(
    cost_concentration: pd.DataFrame,
    structural_summary: pd.DataFrame,
    path: str | Path,
    *,
    dpi: int = 600,
) -> Path:
    """Show whether OFM shift is sample-concentrated and which structure metrics differ."""

    _require_columns(
        cost_concentration,
        ("task_id", "top_1_percent_cost_share", "top_5_percent_cost_share"),
        "cost concentration",
    )
    _require_columns(
        structural_summary,
        (
            "group",
            "metric",
            "standardized_effect_hedges_g",
            "standardized_effect_ci_low",
            "standardized_effect_ci_high",
        ),
        "structural summary",
    )
    cost = cost_concentration.copy()
    structure = structural_summary[structural_summary["status"].eq("ok")].copy()
    numeric_columns = (
        "top_1_percent_cost_share",
        "top_5_percent_cost_share",
    )
    for column in numeric_columns:
        cost[column] = pd.to_numeric(cost[column], errors="coerce")
    for column in (
        "standardized_effect_hedges_g",
        "standardized_effect_ci_low",
        "standardized_effect_ci_high",
    ):
        structure[column] = pd.to_numeric(structure[column], errors="coerce")
    if not np.isfinite(cost.loc[:, numeric_columns].to_numpy(dtype=float)).all():
        raise ValueError("cost concentration contains non-finite values")
    if structure.empty or not np.isfinite(
        structure[
            [
                "standardized_effect_hedges_g",
                "standardized_effect_ci_low",
                "standardized_effect_ci_high",
            ]
        ].to_numpy(dtype=float)
    ).all():
        raise ValueError("structural summary contains no finite successful effects")

    configure_style()
    figure, axes = plt.subplots(
        1,
        2,
        figsize=(183 / 25.4, 72 / 25.4),
        gridspec_kw={"width_ratios": (0.8, 1.4), "wspace": 0.48},
    )
    try:
        tasks = cost["task_id"].astype(str).tolist()
        x = np.arange(len(tasks), dtype=float)
        width = 0.34
        axes[0].bar(
            x - width / 2,
            cost["top_1_percent_cost_share"],
            width,
            color=K_COLOR,
            label="Top 1%",
        )
        axes[0].bar(
            x + width / 2,
            cost["top_5_percent_cost_share"],
            width,
            color=G_COLOR,
            label="Top 5%",
        )
        axes[0].set_xticks(
            x,
            ["KVRH" if "KVRH" in task else "GVRH" for task in tasks],
        )
        axes[0].set_ylabel("Share of OFM transport cost")
        axes[0].set_ylim(0, min(1.0, max(0.15, float(cost["top_5_percent_cost_share"].max()) * 1.25)))
        axes[0].legend(loc="upper left")

        metrics = list(dict.fromkeys(structure["metric"].astype(str)))
        metric_y = np.arange(len(metrics), dtype=float)
        groups = list(dict.fromkeys(structure["group"].astype(str)))
        colors = _group_colors(groups)
        for index, group in enumerate(groups):
            rows = structure[structure["group"].astype(str).eq(group)].set_index("metric")
            effect = np.array([rows.at[metric, "standardized_effect_hedges_g"] for metric in metrics])
            low = np.array([rows.at[metric, "standardized_effect_ci_low"] for metric in metrics])
            high = np.array([rows.at[metric, "standardized_effect_ci_high"] for metric in metrics])
            offset = (index - (len(groups) - 1) / 2) * 0.16
            axes[1].errorbar(
                effect,
                metric_y + offset,
                xerr=np.vstack([effect - low, high - effect]),
                fmt="o",
                markersize=3.5,
                color=colors[group],
                capsize=1.7,
                elinewidth=0.75,
                label=group,
            )
        axes[1].axvline(0, color=INK, linewidth=0.65)
        metric_labels = {
            "density_g_cm3": "Density",
            "volume_per_atom_a3": "Volume per atom",
            "packing_fraction": "Packing fraction",
            "mean_coordination": "Mean coordination",
            "sd_coordination": "Coordination s.d.",
        }
        axes[1].set_yticks(
            metric_y,
            [metric_labels.get(metric, metric.replace("_", " ")) for metric in metrics],
        )
        axes[1].invert_yaxis()
        axes[1].set_xlabel("High-tail vs complement Hedges $g$")
        axes[1].legend(loc="lower right")
        for label, axis in zip(("a", "b"), axes, strict=True):
            axis.text(-0.16, 1.03, label, transform=axis.transAxes, fontweight="bold", fontsize=8)
            axis.grid(axis="y" if axis is axes[0] else "x", color="#E6E9EB", linewidth=0.45)
        return save_png_atomic(figure, path, dpi=dpi)
    finally:
        plt.close(figure)
