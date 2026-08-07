from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from data_processing.ood_types import TraceArtifacts

from .artifact_utils import save_json


SPLIT_MANIFEST_NAME = "split_manifest.json"


def _write_table(path: Path, frame: pd.DataFrame) -> None:
    frame.to_csv(path, index=False, encoding="utf-8")


def _empty_frame(columns: Iterable[str]) -> pd.DataFrame:
    return pd.DataFrame(columns=list(columns))


def _plot_projection_categories(
    projection_df: pd.DataFrame,
    output_path: Path,
    category_col: str,
    title: str,
) -> None:
    figure, axes = plt.subplots(figsize=(8, 6))
    if projection_df.empty or category_col not in projection_df.columns:
        axes.set_title(title)
        axes.text(0.5, 0.5, "No data", ha="center", va="center")
    else:
        categories = list(pd.Series(projection_df[category_col]).fillna("unassigned").unique())
        colour_map = matplotlib.colormaps["tab20"].resampled(max(len(categories), 1))
        for index, category in enumerate(categories):
            mask = projection_df[category_col].fillna("unassigned") == category
            axes.scatter(
                projection_df.loc[mask, "projection_x"],
                projection_df.loc[mask, "projection_y"],
                s=20,
                alpha=0.8,
                label=str(category),
                color=colour_map(index),
            )
        if len(categories) <= 12:
            axes.legend(loc="best", fontsize=8)
    axes.set_xlabel("projection_x")
    axes.set_ylabel("projection_y")
    axes.set_title(title)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def _plot_projection_density(
    projection_df: pd.DataFrame,
    output_path: Path,
    title: str,
) -> None:
    figure, axes = plt.subplots(figsize=(8, 6))
    if projection_df.empty:
        axes.set_title(title)
        axes.text(0.5, 0.5, "No data", ha="center", va="center")
    else:
        scatter = axes.scatter(
            projection_df["projection_x"],
            projection_df["projection_y"],
            c=projection_df["selection_density"],
            cmap="viridis",
            s=24,
            alpha=0.9,
        )
        figure.colorbar(scatter, ax=axes, label="selection_density")
    axes.set_xlabel("projection_x")
    axes.set_ylabel("projection_y")
    axes.set_title(title)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def _plot_projection_highlight(
    projection_df: pd.DataFrame,
    highlighted_ids: Sequence[int],
    output_path: Path,
    title: str,
    highlight_label: str,
) -> None:
    highlighted_ids = [int(row_id) for row_id in highlighted_ids]
    figure, axes = plt.subplots(figsize=(8, 6))
    if projection_df.empty:
        axes.text(0.5, 0.5, "No data", ha="center", va="center")
    else:
        axes.scatter(
            projection_df["projection_x"],
            projection_df["projection_y"],
            s=16,
            alpha=0.25,
            color="lightgray",
            label="all_rows",
        )
        if highlighted_ids:
            highlighted = projection_df[projection_df["__row_id__"].isin(highlighted_ids)]
            axes.scatter(
                highlighted["projection_x"],
                highlighted["projection_y"],
                s=28,
                alpha=0.95,
                color="tab:red",
                label=highlight_label,
            )
            axes.legend(loc="best", fontsize=8)
    axes.set_xlabel("projection_x")
    axes.set_ylabel("projection_y")
    axes.set_title(title)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def _plot_y_density_curve(
    y_density_curve: pd.DataFrame,
    target_col: str,
    output_path: Path,
) -> None:
    figure, axes = plt.subplots(figsize=(8, 4))
    if y_density_curve.empty:
        axes.text(0.5, 0.5, "No data", ha="center", va="center")
    else:
        axes.plot(y_density_curve[target_col], y_density_curve["density"], color="tab:blue")
    axes.set_xlabel(target_col)
    axes.set_ylabel("density")
    axes.set_title("Target Density Curve")
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def _plot_cluster_sizes(cluster_size_table: pd.DataFrame, output_path: Path) -> None:
    figure, axes = plt.subplots(figsize=(8, 4))
    if cluster_size_table.empty:
        axes.text(0.5, 0.5, "No data", ha="center", va="center")
    else:
        axes.bar(
            cluster_size_table["cluster_id"].astype(str),
            cluster_size_table["cluster_size"],
            color="tab:green",
        )
    axes.set_xlabel("cluster_id")
    axes.set_ylabel("cluster_size")
    axes.set_title("LOCO Cluster Sizes")
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def write_trace_artifacts(
    trace: TraceArtifacts,
    output_dir: str | Path,
    target_col: str,
) -> dict[str, str]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    files: dict[str, str] = {}

    x_space_path = output_path / "x_space_features.parquet"
    trace.x_space_features.to_parquet(x_space_path, index=False)
    files["x_space_features"] = str(x_space_path)

    table_artifacts = {
        "projection_2d": ("projection_2d.csv", trace.projection_2d),
        "row_assignments": ("row_assignments.csv", trace.row_assignments),
        "candidate_pool": (
            "candidate_pool.csv",
            trace.candidate_pool
            if not trace.candidate_pool.empty
            else _empty_frame(["__row_id__"]),
        ),
        "selected_test_rows": ("selected_test_rows.csv", trace.selected_test_rows),
        "cluster_assignments": (
            "cluster_assignments.csv",
            trace.cluster_assignments
            if not trace.cluster_assignments.empty
            else _empty_frame(["__row_id__", "cluster_id"]),
        ),
        "density_scores": ("density_scores.csv", trace.density_scores),
    }
    for name, (filename, frame) in table_artifacts.items():
        path = output_path / filename
        _write_table(path, frame)
        files[name] = str(path)

    if trace.y_density_curve is not None:
        y_curve_path = output_path / "y_density_curve.csv"
        _write_table(y_curve_path, trace.y_density_curve)
        files["y_density_curve"] = str(y_curve_path)
        y_plot_path = output_path / "y_density_curve.png"
        _plot_y_density_curve(trace.y_density_curve, target_col, y_plot_path)
        files["y_density_curve_plot"] = str(y_plot_path)

    if trace.neighbor_map is not None:
        neighbor_map_path = output_path / "neighbor_map.json"
        save_json(neighbor_map_path, trace.neighbor_map)
        files["neighbor_map"] = str(neighbor_map_path)

    plot_jobs = [
        ("projection_overview", "projection_overview.png", "categories", "split_role"),
        ("projection_by_density", "projection_by_density.png", "density", None),
        ("projection_candidates", "projection_candidates.png", "candidate", None),
        ("projection_test_selection", "projection_test_selection.png", "test", None),
    ]
    for key, filename, kind, category_col in plot_jobs:
        path = output_path / filename
        if kind == "categories":
            _plot_projection_categories(
                trace.projection_2d,
                path,
                str(category_col),
                "Projection Overview",
            )
        elif kind == "density":
            _plot_projection_density(trace.projection_2d, path, "Projection by Density")
        elif kind == "candidate":
            ids = (
                trace.candidate_pool["__row_id__"].tolist()
                if "__row_id__" in trace.candidate_pool.columns
                else []
            )
            _plot_projection_highlight(
                trace.projection_2d,
                ids,
                path,
                "Projection Candidates",
                "candidate_pool",
            )
        else:
            _plot_projection_highlight(
                trace.projection_2d,
                trace.selected_test_rows["__row_id__"].tolist(),
                path,
                "Projection Test Selection",
                "selected_test",
            )
        files[key] = str(path)

    clusters_path = output_path / "projection_clusters.png"
    cluster_projection = trace.projection_2d.copy()
    if not trace.cluster_assignments.empty and "__row_id__" in trace.cluster_assignments.columns:
        cluster_projection = cluster_projection.merge(
            trace.cluster_assignments.drop_duplicates("__row_id__")[["__row_id__", "cluster_id"]],
            on="__row_id__",
            how="left",
        )
        cluster_col = "cluster_id"
    else:
        cluster_col = "split_role"
    _plot_projection_categories(
        cluster_projection,
        clusters_path,
        cluster_col,
        "Projection Clusters",
    )
    files["projection_clusters"] = str(clusters_path)

    if trace.cluster_size_table is not None:
        cluster_size_path = output_path / "cluster_size_bar.png"
        _plot_cluster_sizes(trace.cluster_size_table, cluster_size_path)
        files["cluster_size_bar"] = str(cluster_size_path)

    manifest_path = output_path / SPLIT_MANIFEST_NAME
    save_json(manifest_path, {"metadata": trace.metadata, "files": files})
    files["split_manifest"] = str(manifest_path)
    return files
