from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .statistics import quantile_trend


def _finish(figure: plt.Figure, path: Path) -> None:
    figure.tight_layout()
    figure.savefig(path.with_suffix(".png"), dpi=600, bbox_inches="tight")
    plt.close(figure)


def plot_wax_error(samples: pd.DataFrame, path: Path, title: str) -> None:
    figure, axes = plt.subplots(figsize=(7.2, 5.0))
    subsets = list(samples["test_subset"].dropna().astype(str).unique())
    colors = plt.get_cmap("tab10")
    for index, subset in enumerate(subsets):
        group = samples[samples["test_subset"] == subset]
        axes.scatter(
            group["sample_wax_intensity"],
            group["relative_error"],
            s=24,
            alpha=0.7,
            color=colors(index % 10),
            label=subset,
        )
    trend = quantile_trend(samples)
    if not trend.empty:
        axes.errorbar(
            trend["wax_median"],
            trend["error_median"],
            yerr=[
                trend["error_median"] - trend["error_q25"],
                trend["error_q75"] - trend["error_median"],
            ],
            color="black",
            linewidth=1.5,
            marker="o",
            markersize=4,
            capsize=3,
            label="quantile median and IQR",
        )
    axes.set_xlabel("Sample WaX intensity (uniform sample = 1)")
    axes.set_ylabel("Absolute relative error")
    axes.set_title(title)
    axes.grid(alpha=0.2)
    if len(subsets) > 1 or not trend.empty:
        axes.legend(frameon=False, fontsize=8)
    _finish(figure, path)


def plot_feature_effects(correlations: pd.DataFrame, path: Path, title: str) -> None:
    selected = correlations[
        (correlations["scope"] == "combined")
        & (correlations["relation"] == "feature_wax_to_error")
    ].dropna(subset=["spearman_r"])
    selected = selected.assign(magnitude=selected["spearman_r"].abs()).nlargest(15, "magnitude")
    figure, axes = plt.subplots(figsize=(7.2, max(3.5, 0.34 * max(1, len(selected)))))
    if selected.empty:
        axes.text(0.5, 0.5, "No estimable feature correlations", ha="center", va="center")
        axes.set_axis_off()
    else:
        selected = selected.sort_values("spearman_r")
        colors = ["#2A7F62" if value >= 0 else "#B04A5A" for value in selected["spearman_r"]]
        axes.barh(selected["feature"], selected["spearman_r"], color=colors)
        axes.axvline(0.0, color="black", linewidth=0.8)
        axes.set_xlabel("Spearman rho: feature WaX relevance vs error")
        axes.grid(axis="x", alpha=0.2)
    axes.set_title(title)
    _finish(figure, path)


def plot_feature_heatmap(
    samples: pd.DataFrame,
    feature_table: pd.DataFrame,
    path: Path,
    title: str,
) -> None:
    top_features = (
        feature_table[["feature", "global_feature_wax_relevance"]]
        .drop_duplicates()
        .nlargest(15, "global_feature_wax_relevance")["feature"]
        .tolist()
    )
    top_samples = samples.nlargest(min(50, len(samples)), "relative_error")["sample_id"].tolist()
    selected = feature_table[
        feature_table["feature"].isin(top_features)
        & feature_table["sample_id"].isin(top_samples)
    ].copy()
    sample_relevance = samples.set_index("sample_id")["sample_wax_relevance"]
    selected["sample_feature_share"] = selected["feature_wax_relevance"] / selected[
        "sample_id"
    ].map(sample_relevance).replace(0.0, np.nan)
    matrix = selected.pivot(index="feature", columns="sample_id", values="sample_feature_share")
    matrix = matrix.reindex(index=top_features, columns=top_samples).fillna(0.0)

    figure, axes = plt.subplots(
        figsize=(max(7.2, 0.16 * max(1, len(matrix.columns))), max(3.8, 0.32 * max(1, len(matrix.index))))
    )
    if matrix.empty:
        axes.text(0.5, 0.5, "No feature relevance values", ha="center", va="center")
        axes.set_axis_off()
    else:
        image = axes.imshow(matrix.to_numpy(), aspect="auto", cmap="viridis", vmin=0.0)
        axes.set_yticks(np.arange(len(matrix.index)), labels=matrix.index, fontsize=8)
        if len(matrix.columns) <= 25:
            axes.set_xticks(np.arange(len(matrix.columns)), labels=matrix.columns, rotation=90, fontsize=7)
        else:
            axes.set_xticks([])
        axes.set_xlabel("Samples ordered by relative error")
        figure.colorbar(image, ax=axes, label="Share of sample WaX relevance")
    axes.set_title(title)
    _finish(figure, path)


def plot_group_wax(samples: pd.DataFrame, path: Path, title: str) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(9.0, 4.2), sharey=True)
    for axis, role, color in zip(axes, ("composition", "process"), ("#2A7F62", "#C17C28")):
        column = f"{role}_wax_relevance"
        axis.scatter(samples[column], samples["relative_error"], s=24, alpha=0.7, color=color)
        axis.set_xlabel(f"{role.capitalize()} WaX relevance")
        axis.grid(alpha=0.2)
    axes[0].set_ylabel("Absolute relative error")
    figure.suptitle(title)
    _finish(figure, path)


def write_analysis_plots(
    samples: pd.DataFrame,
    feature_table: pd.DataFrame,
    correlations: pd.DataFrame,
    output_dir: str | Path,
    *,
    title: str,
) -> None:
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    plot_wax_error(samples, directory / "wax_vs_relative_error.png", title)
    plot_feature_effects(correlations, directory / "feature_effects.png", title)
    plot_feature_heatmap(samples, feature_table, directory / "sample_feature_wax_heatmap.png", title)
    plot_group_wax(samples, directory / "group_wax_vs_error.png", title)
