"""Publication PNG figures for the staged discovery evidence chain."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _save(fig: plt.Figure, path: Path, dpi: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white", format="png")
    plt.close(fig)


def plot_persistence(summary: pd.DataFrame, path: Path, task_id: str, dpi: int) -> None:
    data = summary.sort_values(["hps", "median_wax_contribution_pct"], ascending=True).tail(20)
    fig, ax = plt.subplots(figsize=(8.2, max(4.2, 0.32 * max(len(data), 1))))
    if data.empty:
        ax.text(0.5, 0.5, "No WaX features", ha="center", va="center")
        ax.axis("off")
    else:
        colors = np.where(data["stable_wax_candidate"], "#D55E00", "#9AA0A6")
        ax.barh(data["feature_name"], data["hps"], color=colors)
        ax.axvline(0.75, color="black", linestyle="--", linewidth=1)
        ax.set_xlim(0, 1.02)
        ax.set_xlabel("High-performance persistence score")
        ax.set_ylabel("")
    ax.set_title(f"{task_id}: multi-threshold WaX persistence")
    _save(fig, path, dpi)


def plot_fingerprint(summary: pd.DataFrame, path: Path, task_id: str, dpi: int) -> None:
    data = summary[summary["stable_wax_candidate"]].sort_values("hps", ascending=False)
    fig, ax = plt.subplots(figsize=(8.2, max(4.2, 0.55 * max(len(data), 1))))
    if data.empty:
        ax.text(0.5, 0.5, "No stable WaX candidate", ha="center", va="center")
        ax.axis("off")
    else:
        y = np.arange(len(data))
        for offset, row in enumerate(data.itertuples(index=False)):
            color = "#0072B2" if row.distribution_direction == "high" else "#CC79A7"
            ax.plot([0.05, 0.75], [offset, offset], lw=6, color=color)
            ax.scatter([0.40], [offset], color="black", s=18, zorder=3)
            ax.text(
                0.80,
                offset,
                f"{row.candidate_range_low:.4g}–{row.candidate_range_high:.4g}",
                va="center",
                fontsize=8,
            )
        ax.set_yticks(y, data["feature_name"])
        ax.set_xlim(0, 1.35)
        ax.set_xticks([])
        ax.set_xlabel("Direction-colored interval; numeric labels use feature-specific units")
        ax.set_ylabel("")
    ax.set_title(f"{task_id}: high-performance distribution fingerprint")
    _save(fig, path, dpi)


def plot_dose_responses(curves: pd.DataFrame, path: Path, task_id: str, dpi: int) -> None:
    data = curves[(curves["task_id"] == task_id) & ~curves["feature_name"].str.endswith("__presence")]
    features = data["feature_name"].drop_duplicates().tolist()[:6]
    columns = 2
    rows = max(1, int(np.ceil(len(features) / columns)))
    fig, axes = plt.subplots(rows, columns, figsize=(10.5, 3.6 * rows), squeeze=False)
    for ax, feature in zip(axes.ravel(), features, strict=False):
        current = data[data["feature_name"] == feature].sort_values("grid_value")
        ax.plot(current["grid_value"], current["effect_from_baseline"], color="#0072B2", lw=2)
        ax.fill_between(current["grid_value"], current["effect_ci_low"], current["effect_ci_high"], color="#56B4E9", alpha=0.25)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_title(feature)
        ax.set_xlabel("Treatment value")
        ax.set_ylabel("Effect from baseline")
    for ax in axes.ravel()[len(features):]:
        ax.axis("off")
    if not features:
        axes[0, 0].text(0.5, 0.5, "No estimable response", ha="center", va="center")
        axes[0, 0].axis("off")
    fig.suptitle(f"{task_id}: causal-compatible dose responses", y=1.01)
    fig.tight_layout()
    _save(fig, path, dpi)


def plot_regions(regions: pd.DataFrame, path: Path, task_id: str, dpi: int) -> None:
    data = regions[(regions["task_id"] == task_id) & regions["response_range_low"].notna()].copy()
    fig, ax = plt.subplots(figsize=(9, max(4.2, 0.48 * max(len(data), 1))))
    if data.empty:
        ax.text(0.5, 0.5, "No supported local design region", ha="center", va="center")
        ax.axis("off")
    else:
        colors = {
            "wax_causal_candidate": "#009E73",
            "source_validation_unavailable": "#E69F00",
            "weak_source_support": "#F0E442",
            "direction_conflict": "#D55E00",
            "causal_response_only": "#56B4E9",
        }
        labels = [f"{row.feature_name} ({row.response_direction})" for row in data.itertuples(index=False)]
        for offset, row in enumerate(data.itertuples(index=False)):
            ax.plot([row.response_range_low, row.response_range_high], [offset, offset], lw=7, color=colors.get(row.status, "#999999"))
        ax.set_yticks(np.arange(len(data)), labels)
        ax.set_xlabel("Local response interval (feature-specific units)")
        ax.set_ylabel("")
    ax.set_title(f"{task_id}: WaX–causal local design regions")
    _save(fig, path, dpi)


def plot_benchmark(summary: pd.DataFrame, path: Path, task_id: str, dpi: int) -> None:
    data = summary[summary["task_id"] == task_id]
    fig, ax = plt.subplots(figsize=(6.8, 4.5))
    if data.empty:
        ax.text(0.5, 0.5, "No candidate benchmark", ha="center", va="center")
        ax.axis("off")
    else:
        ax.bar(data["selection_source"], data["region_identification_rate"], color=["#0072B2", "#E69F00", "#999999"][: len(data)])
        ax.set_ylim(0, 1)
        ax.set_ylabel("Supported-region identification rate")
        ax.tick_params(axis="x", rotation=20)
    ax.set_title(f"{task_id}: WaX vs ML vs random")
    _save(fig, path, dpi)


def plot_pareto(pareto: pd.DataFrame, path: Path, dataset_id: str, dpi: int) -> None:
    fig, ax = plt.subplots(figsize=(7, 5.5))
    if pareto.empty:
        ax.text(0.5, 0.5, "No paired-outcome Pareto region", ha="center", va="center")
        ax.axis("off")
    else:
        colors = np.where(pareto["pareto_nondominated"], "#D55E00", "#B0B0B0")
        ax.scatter(pareto["first_effect"], pareto["second_effect"], c=colors, s=18, alpha=0.8)
        ax.axhline(0, color="black", linewidth=0.7)
        ax.axvline(0, color="black", linewidth=0.7)
        ax.set_xlabel(str(pareto["first_task"].iloc[0]))
        ax.set_ylabel(str(pareto["second_task"].iloc[0]))
    ax.set_title(f"{dataset_id}: unweighted paired-outcome Pareto map")
    _save(fig, path, dpi)


def plot_joint_surface(surface: pd.DataFrame, path: Path, task_id: str, dpi: int) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    data = surface[surface["task_id"] == task_id] if not surface.empty else surface
    if data.empty:
        ax.text(0.5, 0.5, "No estimable joint treatment surface", ha="center", va="center")
        ax.axis("off")
    else:
        first_pair = data[["feature_x", "feature_y"]].drop_duplicates().iloc[0]
        current = data[
            data["feature_x"].eq(first_pair.feature_x)
            & data["feature_y"].eq(first_pair.feature_y)
        ]
        scatter = ax.scatter(
            current["grid_x"],
            current["grid_y"],
            c=current["effect_from_baseline"],
            cmap="coolwarm",
            s=22,
        )
        fig.colorbar(scatter, ax=ax, label="Effect from baseline")
        ax.set_xlabel(str(first_pair.feature_x))
        ax.set_ylabel(str(first_pair.feature_y))
    ax.set_title(f"{task_id}: joint local response surface")
    _save(fig, path, dpi)


def plot_all_tasks(evidence: pd.DataFrame, path: Path, dpi: int) -> None:
    counts = evidence["evidence_grade"].value_counts().sort_index() if not evidence.empty else pd.Series(dtype=int)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    if counts.empty:
        ax.text(0.5, 0.5, "No evidence rows", ha="center", va="center")
        ax.axis("off")
    else:
        ax.barh(counts.index, counts.values, color="#0072B2")
        ax.set_xlabel("Task-feature count")
    ax.set_title("All tasks: WaX-guided causal-discovery evidence")
    _save(fig, path, dpi)
