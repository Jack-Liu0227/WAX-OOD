"""Publication PNG figures for the staged discovery evidence chain."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


_COMPOSITION_DISPLAY_ZERO_TOLERANCE = 1e-6


def _save(fig: plt.Figure, path: Path, dpi: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white", format="png")
    plt.close(fig)


def _display_region_value(value: object, treatment_type: str) -> float:
    numeric = float(value)
    if (
        treatment_type == "composition_substitution"
        and -_COMPOSITION_DISPLAY_ZERO_TOLERANCE <= numeric < 0
    ):
        return 0.0
    return numeric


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
    data = summary[summary["stable_wax_candidate"]].sort_values(
        ["median_wax_contribution_pct", "feature_name"], ascending=[True, True]
    )
    fig, ax = plt.subplots(figsize=(8.2, max(4.2, 0.55 * max(len(data), 1))))
    if data.empty:
        ax.text(0.5, 0.5, "No stable WaX candidate", ha="center", va="center")
        ax.axis("off")
    else:
        y = np.arange(len(data))
        colors = [
            "#0072B2" if direction == "high" else "#CC79A7"
            for direction in data["distribution_direction"]
        ]
        values = data["median_wax_contribution_pct"].to_numpy(dtype=float)
        ax.barh(y, values, color=colors, height=0.52)
        label_offset = max(float(np.nanmax(values)) * 0.025, 0.2)
        for offset, row in enumerate(data.itertuples(index=False)):
            low = float(row.candidate_range_low)
            high = float(row.candidate_range_high)
            interval = (
                f"{low:.4g} (point mass)" if np.isclose(low, high) else f"{low:.4g}–{high:.4g}"
            )
            ax.text(
                float(row.median_wax_contribution_pct) + label_offset,
                offset,
                f"{row.median_wax_contribution_pct:.2f}% | {interval} | HPS={row.hps:.2f}",
                va="center",
                fontsize=8,
            )
        ax.set_yticks(y, data["feature_name"])
        ax.set_xlim(0, max(float(np.nanmax(values)) * 1.72, 1.0))
        ax.set_xlabel("Median WaX contribution across appearing thresholds (%)")
        ax.set_ylabel("")
        ax.legend(
            handles=[
                Patch(color="#0072B2", label="high-performance distribution shifts high"),
                Patch(color="#CC79A7", label="high-performance distribution shifts low"),
            ],
            loc="lower right",
            frameon=False,
            fontsize=8,
        )
    ax.set_title(f"{task_id}: high-performance distribution fingerprint")
    _save(fig, path, dpi)


def plot_dose_responses(curves: pd.DataFrame, path: Path, task_id: str, dpi: int) -> None:
    data = curves[
        (curves["task_id"] == task_id) & ~curves["feature_name"].str.endswith("__presence")
    ]
    features = data["feature_name"].drop_duplicates().tolist()[:6]
    columns = 2
    rows = max(1, int(np.ceil(len(features) / columns)))
    fig, axes = plt.subplots(rows, columns, figsize=(10.5, 3.6 * rows), squeeze=False)
    for ax, feature in zip(axes.ravel(), features, strict=False):
        current = data[data["feature_name"] == feature].sort_values("grid_value")
        ax.plot(current["grid_value"], current["effect_from_baseline"], color="#0072B2", lw=2)
        ax.fill_between(
            current["grid_value"],
            current["effect_ci_low"],
            current["effect_ci_high"],
            color="#56B4E9",
            alpha=0.25,
        )
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_title(feature)
        ax.set_xlabel("Treatment value")
        ax.set_ylabel("Effect from baseline")
    for ax in axes.ravel()[len(features) :]:
        ax.axis("off")
    if not features:
        axes[0, 0].text(0.5, 0.5, "No estimable response", ha="center", va="center")
        axes[0, 0].axis("off")
    fig.suptitle(f"{task_id}: causal-compatible dose responses", y=1.01)
    fig.tight_layout()
    _save(fig, path, dpi)


def plot_regions(
    regions: pd.DataFrame,
    path: Path,
    task_id: str,
    dpi: int,
    feature_order: Sequence[str] | None = None,
    treatment_types: Mapping[str, str] | None = None,
) -> None:
    required_columns = {
        "task_id",
        "feature_name",
        "response_direction",
        "response_range_low",
        "response_range_high",
        "status",
        "wax_overlap_low",
        "wax_overlap_high",
    }
    if regions.empty:
        data = pd.DataFrame(columns=sorted(required_columns))
    else:
        missing = sorted(required_columns - set(regions.columns))
        if missing:
            raise ValueError(
                "local-region plot input is missing required columns: " + ", ".join(missing)
            )
        data = regions[
            (regions["task_id"] == task_id) & regions["response_range_low"].notna()
        ].copy()
    present = set(data["feature_name"].astype(str))
    ordered = (
        list(feature_order)
        if feature_order is not None
        else data["feature_name"].drop_duplicates().tolist()
    )
    features = [feature for feature in ordered if feature in present]
    features.extend(
        feature for feature in data["feature_name"].drop_duplicates() if feature not in features
    )
    columns = min(3, max(len(features), 1))
    rows = max(1, int(np.ceil(len(features) / columns)))
    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(5.0 * columns, 2.6 * rows),
        squeeze=False,
    )
    if data.empty:
        axes[0, 0].text(
            0.5,
            0.5,
            "No supported directional response segment",
            ha="center",
            va="center",
        )
        axes[0, 0].axis("off")
    else:
        colors = {
            "wax_causal_candidate": "#009E73",
            "source_validation_unavailable": "#E69F00",
            "weak_source_support": "#CC79A7",
            "direction_conflict": "#D55E00",
            "causal_response_only": "#56B4E9",
        }
        for ax, feature in zip(axes.ravel(), features, strict=False):
            treatment_type = (treatment_types or {}).get(str(feature), "unknown")
            current = (
                data[data["feature_name"] == feature]
                .sort_values(["response_range_low", "response_range_high", "status"], kind="stable")
                .reset_index(drop=True)
            )
            for offset, row in enumerate(current.itertuples(index=False)):
                response_low = _display_region_value(row.response_range_low, treatment_type)
                response_high = _display_region_value(row.response_range_high, treatment_type)
                if np.isclose(response_low, response_high):
                    ax.scatter(
                        response_low,
                        offset,
                        color=colors["causal_response_only"],
                        s=42,
                        zorder=2,
                    )
                else:
                    ax.plot(
                        [response_low, response_high],
                        [offset, offset],
                        lw=7,
                        color=colors["causal_response_only"],
                        zorder=2,
                    )
                if row.status != "causal_response_only":
                    overlap_low = _display_region_value(row.wax_overlap_low, treatment_type)
                    overlap_high = _display_region_value(row.wax_overlap_high, treatment_type)
                    if np.isfinite(overlap_low) and np.isfinite(overlap_high):
                        color = colors.get(row.status, "#999999")
                        if np.isclose(overlap_low, overlap_high):
                            ax.scatter(overlap_low, offset, color=color, s=42, zorder=3)
                        else:
                            ax.plot(
                                [overlap_low, overlap_high],
                                [offset, offset],
                                lw=7,
                                color=color,
                                zorder=3,
                            )
            labels = [
                f"S{index + 1} {row.response_direction}"
                for index, row in enumerate(current.itertuples(index=False))
            ]
            ax.set_yticks(np.arange(len(current)), labels)
            ax.set_title(feature, fontsize=10)
            ax.set_xlabel("Treatment value (feature unit)")
            ax.grid(axis="x", alpha=0.2)
        for ax in axes.ravel()[len(features) :]:
            ax.axis("off")
        legend_labels = {
            "wax_causal_candidate": "WaX-aligned local candidate",
            "causal_response_only": "supported modeled-response span",
            "direction_conflict": "direction conflict",
            "source_validation_unavailable": "source validation unavailable",
            "weak_source_support": "weak source support",
        }
        present_statuses = set(data["status"].astype(str))
        fig.legend(
            handles=[
                Patch(color=colors[status], label=label)
                for status, label in legend_labels.items()
                if status == "causal_response_only" or status in present_statuses
            ],
            loc="lower center",
            ncol=3,
            frameon=False,
        )
    fig.suptitle(f"{task_id}: local response segments by feature", y=1.01)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    _save(fig, path, dpi)


def _response_panorama_inputs(
    curves: pd.DataFrame,
    *,
    task_id: str,
    feature_order: Sequence[str] | None,
) -> tuple[pd.DataFrame, list[str]]:
    data = curves[
        (curves["task_id"] == task_id)
        & ~curves["feature_name"].astype(str).str.endswith("__presence")
    ].copy()
    present = set(data["feature_name"].astype(str))
    ordered = (
        list(feature_order)
        if feature_order is not None
        else data["feature_name"].drop_duplicates().astype(str).tolist()
    )
    features = [feature for feature in ordered if feature in present]
    features.extend(
        feature
        for feature in data["feature_name"].drop_duplicates().astype(str)
        if feature not in features
    )
    return data, features


def plot_response_panorama(
    curves: pd.DataFrame,
    regions: pd.DataFrame,
    path: Path,
    task_id: str,
    dpi: int,
    feature_order: Sequence[str] | None = None,
) -> None:
    """Show every response-grid point and the contiguous segments derived from it."""
    data, features = _response_panorama_inputs(
        curves,
        task_id=task_id,
        feature_order=feature_order,
    )
    required_region_columns = {
        "task_id",
        "feature_name",
        "response_range_low",
        "response_range_high",
    }
    if regions.empty:
        region_data = pd.DataFrame(columns=sorted(required_region_columns))
    else:
        missing = sorted(required_region_columns - set(regions.columns))
        if missing:
            raise ValueError(
                "response-panorama region input is missing required columns: " + ", ".join(missing)
            )
        region_data = regions
    columns = min(3, max(len(features), 1))
    rows = max(1, int(np.ceil(len(features) / columns)))
    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(5.2 * columns, 3.2 * rows),
        squeeze=False,
    )
    status_colors = {
        "increasing": "#0072B2",
        "decreasing": "#D55E00",
        "uncertain": "#999999",
        "unstable": "#E69F00",
        "out_of_support": "#D9D9D9",
    }
    if data.empty:
        axes[0, 0].text(0.5, 0.5, "No response grid", ha="center", va="center")
        axes[0, 0].axis("off")
    else:
        for ax, feature in zip(axes.ravel(), features, strict=False):
            current = data[data["feature_name"] == feature].sort_values("grid_value")
            ax.fill_between(
                current["grid_value"],
                current["effect_ci_low"],
                current["effect_ci_high"],
                color="#BDBDBD",
                alpha=0.2,
            )
            ax.plot(
                current["grid_value"],
                current["effect_from_baseline"],
                color="black",
                linewidth=1.2,
            )
            for status, points in current.groupby("response_status", sort=False):
                ax.scatter(
                    points["grid_value"],
                    points["effect_from_baseline"],
                    s=9,
                    color=status_colors.get(str(status), "#999999"),
                    zorder=3,
                )
            current_regions = region_data[
                (region_data["task_id"] == task_id)
                & (region_data["feature_name"] == feature)
                & region_data["response_range_low"].notna()
            ]
            for region in current_regions.itertuples(index=False):
                if np.isclose(region.response_range_low, region.response_range_high):
                    ax.axvline(region.response_range_low, color="#7F7F7F", alpha=0.6, lw=2)
                else:
                    ax.axvspan(
                        region.response_range_low,
                        region.response_range_high,
                        color="#7F7F7F",
                        alpha=0.1,
                    )
            ax.axhline(0, color="black", linewidth=0.6, linestyle="--")
            ax.set_title(feature, fontsize=10)
            ax.set_xlabel("Treatment value (feature unit)")
            ax.set_ylabel("Effect from baseline")
        for ax in axes.ravel()[len(features) :]:
            ax.axis("off")
        fig.legend(
            handles=[
                Line2D([0], [0], marker="o", color="none", markerfacecolor=color, label=status)
                for status, color in status_colors.items()
            ]
            + [Patch(color="#7F7F7F", alpha=0.18, label="supported contiguous segment")],
            loc="lower center",
            ncol=6,
            frameon=False,
        )
    fig.suptitle(f"{task_id}: full response-grid and segment panorama", y=1.01)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    _save(fig, path, dpi)


def plot_benchmark(summary: pd.DataFrame, path: Path, task_id: str, dpi: int) -> None:
    data = summary[summary["task_id"] == task_id] if "task_id" in summary else summary
    fig, ax = plt.subplots(figsize=(6.8, 4.5))
    if data.empty:
        ax.text(0.5, 0.5, "No candidate benchmark", ha="center", va="center")
        ax.axis("off")
    else:
        ax.bar(
            data["selection_source"],
            data["region_identification_rate"],
            color=["#0072B2", "#E69F00", "#999999"][: len(data)],
        )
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
            data["feature_x"].eq(first_pair.feature_x) & data["feature_y"].eq(first_pair.feature_y)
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
    counts = (
        evidence["evidence_grade"].value_counts().sort_index()
        if not evidence.empty
        else pd.Series(dtype=int)
    )
    fig, ax = plt.subplots(figsize=(8, 4.8))
    if counts.empty:
        ax.text(0.5, 0.5, "No evidence rows", ha="center", va="center")
        ax.axis("off")
    else:
        ax.barh(counts.index, counts.values, color="#0072B2")
        ax.set_xlabel("Task-feature count")
    ax.set_title("All tasks: WaX-guided causal-discovery evidence")
    _save(fig, path, dpi)
