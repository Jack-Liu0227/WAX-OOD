from __future__ import annotations

from pathlib import Path
from string import ascii_lowercase

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import TASK_IDS, TASK_LABELS, UNIQUE_X_TASKS, X_SPACE_LABELS


COMP_COLOR = "#009E73"
PROCESS_COLOR = "#E69F00"
NEUTRAL = "#6F7782"
ACCENT = "#0072B2"

X_SPACE_POINT_STYLES = {
    "al_uts": ("Al", "#0072B2", "o"),
    "hea_uts": ("HEA", "#D55E00", "s"),
    "matbench_steel_ys": ("MB steel", "#6F7782", "D"),
    "steel_uts": ("Steel", "#CC79A7", "^"),
    "ti_uts": ("Ti", "#009E73", "v"),
}


def configure_publication_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 7,
            "axes.labelsize": 7,
            "axes.titlesize": 8,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
            "legend.fontsize": 6,
            "axes.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def export_figure(figure: plt.Figure, base_path: Path) -> None:
    base_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(base_path.with_suffix(".png"), dpi=600, bbox_inches="tight")
    plt.close(figure)


def _panel_label(axis: plt.Axes, label: str) -> None:
    axis.text(
        -0.08,
        1.05,
        label,
        transform=axis.transAxes,
        fontsize=8,
        fontweight="bold",
        ha="right",
        va="bottom",
    )


def _environment_label(key: str) -> str:
    mode, strategy = key.split(":", 1)
    prefix = "P" if mode == "pure_ood" else "H"
    names = {
        "loco": "LOCO",
        "random_cv_baseline": "RandCV",
        "sparse_x_cluster": "X-cluster",
        "sparse_x_single": "X-single",
        "sparse_y_cluster": "Y-cluster",
        "sparse_y_single": "Y-single",
        "target_extrapolation": "Y-extra",
        "hybrid_extrapolation_loco": "LOCO",
        "hybrid_extrapolation_random_cv": "RandCV",
        "hybrid_extrapolation_sparse_x_cluster": "X-cluster",
        "hybrid_extrapolation_sparse_x_single": "X-single",
        "hybrid_extrapolation_sparse_y_cluster": "Y-cluster",
        "hybrid_extrapolation_sparse_y_single": "Y-single",
    }
    return f"{prefix}:{names.get(strategy, strategy)}"


def plot_role_attribution_main(
    task_summary: pd.DataFrame,
    split_wide: pd.DataFrame,
    environment_summary: pd.DataFrame,
    output: Path,
) -> None:
    configure_publication_style()
    figure = plt.figure(figsize=(7.2, 6.0))
    grid = figure.add_gridspec(2, 1, height_ratios=(1.05, 1.0), hspace=0.5)
    bar_axis = figure.add_subplot(grid[0, 0])
    heat_axis = figure.add_subplot(grid[1, 0])

    comp = (
        task_summary[task_summary["role"] == "composition"]
        .set_index("task_id")
        .reindex(TASK_IDS)
    )
    proc = (
        task_summary[task_summary["role"] == "process"]
        .set_index("task_id")
        .reindex(TASK_IDS)
    )
    positions = np.arange(len(TASK_IDS))
    comp_share = comp["share_raw"].to_numpy(dtype=float)
    proc_share = proc["share_raw"].to_numpy(dtype=float)
    available = proc["role_available"].fillna(False).to_numpy(dtype=bool)
    bar_axis.barh(positions, comp_share, color=COMP_COLOR, height=0.62, label="Composition")
    bar_axis.barh(
        positions,
        np.where(available, proc_share, 0.0),
        left=comp_share,
        color=PROCESS_COLOR,
        height=0.62,
        label="Processing",
    )
    loco = split_wide[
        (split_wide["ood_mode"] == "pure_ood") & (split_wide["strategy"] == "loco")
    ]
    for position, task_id in enumerate(TASK_IDS):
        values = loco.loc[loco["task_id"] == task_id, "composition_share_raw"].to_numpy()
        jitter = np.linspace(-0.2, 0.2, len(values))
        bar_axis.scatter(values, position + jitter, s=11, color="white", edgecolor="black", linewidth=0.45, zorder=3)
        if not available[position]:
            bar_axis.text(0.985, position, "Processing N/A", ha="right", va="center", fontsize=5.8, color="#333333")
    bar_axis.set_yticks(positions, [TASK_LABELS[task] for task in TASK_IDS])
    bar_axis.invert_yaxis()
    bar_axis.set_xlim(0, 1.02)
    bar_axis.set_xlabel("Fraction of $W_x$ relevance")
    bar_axis.set_title("Pure LOCO role-pooled WaX attribution", pad=8)
    bar_axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    bar_axis.grid(axis="x", color="#D9DDE2", linewidth=0.45)
    _panel_label(bar_axis, "a")

    selected = environment_summary[
        (environment_summary["role"] == "composition")
        & (environment_summary["task_id"].isin(TASK_IDS))
    ].copy()
    environment_order = list(dict.fromkeys(selected["environment_key"].tolist()))
    environment_order = sorted(
        environment_order,
        key=lambda value: (0 if value.startswith("pure_ood") else 1, value),
    )
    matrix = selected.pivot(index="task_id", columns="environment_key", values="share_raw")
    matrix = matrix.reindex(index=TASK_IDS, columns=environment_order)
    image = heat_axis.imshow(matrix.to_numpy(dtype=float), aspect="auto", vmin=0, vmax=1, cmap="viridis")
    heat_axis.set_yticks(np.arange(len(TASK_IDS)), [TASK_LABELS[task] for task in TASK_IDS])
    heat_axis.set_xticks(
        np.arange(len(environment_order)),
        [_environment_label(value) for value in environment_order],
        rotation=45,
        ha="right",
    )
    heat_axis.set_title("Composition share across all OOD environments")
    heat_axis.set_xlabel("Environment (P, pure OOD; H, hybrid OOD)")
    colorbar = figure.colorbar(image, ax=heat_axis, fraction=0.025, pad=0.02)
    colorbar.set_label("Composition share of $W_x$")
    _panel_label(heat_axis, "b")
    export_figure(figure, output)


def plot_role_attribution_loco_by_cluster(
    cluster_roles: pd.DataFrame,
    output: Path,
) -> None:
    """Plot role shares for each held-out LOCO cluster without task-level aggregation."""
    configure_publication_style()
    figure, axis = plt.subplots(figsize=(7.2, 4.25))
    cell_width = 0.82
    bar_height = 0.30
    row_positions = np.arange(len(UNIQUE_X_TASKS))

    for row_index, task_id in enumerate(UNIQUE_X_TASKS):
        selected = (
            cluster_roles[cluster_roles["x_space_id"].eq(task_id)]
            .sort_values("heldout_cluster")
            .reset_index(drop=True)
        )
        if selected["heldout_cluster"].tolist() != list(range(5)):
            raise AssertionError(f"{task_id} cluster role rows are incomplete")
        for cluster, record in selected.iterrows():
            composition = float(record["composition_share"])
            process_available = bool(record["process_available"])
            left = cluster - cell_width / 2
            bottom = row_index - bar_height / 2
            axis.add_patch(
                mpl.patches.Rectangle(
                    (left, bottom),
                    cell_width * composition,
                    bar_height,
                    facecolor=COMP_COLOR,
                    edgecolor="none",
                )
            )
            if process_available:
                process = float(record["process_share"])
                axis.add_patch(
                    mpl.patches.Rectangle(
                        (left + cell_width * composition, bottom),
                        cell_width * process,
                        bar_height,
                        facecolor=PROCESS_COLOR,
                        edgecolor="none",
                    )
                )
                label = f"C {composition:.0%} | P {process:.0%}"
            else:
                label = f"C {composition:.0%} | P N/A"
            axis.add_patch(
                mpl.patches.Rectangle(
                    (left, bottom),
                    cell_width,
                    bar_height,
                    facecolor="none",
                    edgecolor="#3F454D",
                    linewidth=0.55,
                )
            )
            axis.text(
                cluster,
                row_index - 0.28,
                label,
                ha="center",
                va="top",
                fontsize=6.2,
                color="#25282C",
            )

    axis.set_xlim(-0.55, 4.55)
    axis.set_ylim(len(UNIQUE_X_TASKS) - 0.35, -0.65)
    axis.set_xticks(range(5), [f"C{index}" for index in range(5)])
    axis.xaxis.tick_top()
    axis.xaxis.set_label_position("top")
    axis.set_xlabel("Held-out LOCO test cluster", labelpad=8)
    axis.set_yticks(row_positions, [X_SPACE_LABELS[task] for task in UNIQUE_X_TASKS])
    axis.tick_params(axis="x", length=0, pad=3)
    axis.tick_params(axis="y", length=0, pad=8)
    axis.set_title(
        "Composition and processing shares across LOCO-held-out clusters",
        fontsize=9,
        fontweight="bold",
        pad=34,
    )
    for boundary in np.arange(-0.5, 5.0, 1.0):
        axis.axvline(boundary, color="#E1E4E8", linewidth=0.55, zorder=0)
    for boundary in np.arange(-0.5, len(UNIQUE_X_TASKS), 1.0):
        axis.axhline(boundary, color="#E1E4E8", linewidth=0.55, zorder=0)
    axis.spines[:].set_visible(False)
    legend_handles = [
        mpl.patches.Patch(facecolor=COMP_COLOR, label="Composition"),
        mpl.patches.Patch(facecolor=PROCESS_COLOR, label="Processing"),
    ]
    axis.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=2,
        fontsize=7,
        handlelength=1.8,
    )
    figure.subplots_adjust(left=0.21, right=0.99, bottom=0.17, top=0.79)
    export_figure(figure, output)


def plot_role_w2_sensitivity(
    comparison: pd.DataFrame,
    w2: pd.DataFrame,
    feature_audit: pd.DataFrame,
    output: Path,
) -> None:
    configure_publication_style()
    figure, axes = plt.subplots(1, 3, figsize=(7.2, 2.35), gridspec_kw={"width_ratios": [1.1, 1.0, 1.0]})
    system_colors = {
        "al_uts": ("Al", "#0072B2"),
        "hea_el": ("HEA", "#D55E00"),
        "hea_uts": ("HEA", "#D55E00"),
        "matbench_steel_ys": ("Matbench steel", "#6F7782"),
        "steel_el": ("Steel", "#CC79A7"),
        "steel_uts": ("Steel", "#CC79A7"),
        "ti_el": ("Ti", "#009E73"),
        "ti_uts": ("Ti", "#009E73"),
    }
    shown: set[str] = set()
    for task_id, group in comparison.groupby("task_id", sort=False):
        system, color = system_colors[task_id]
        axes[0].scatter(
            group["w1_composition_share"],
            group["w2_composition_share"],
            s=20,
            alpha=0.8,
            color=color,
            label=system if system not in shown else None,
        )
        shown.add(system)
    axes[0].plot([0, 1], [0, 1], color="black", linewidth=0.7, linestyle="--")
    axes[0].set(xlim=(0, 1), ylim=(0, 1), xlabel="W1 composition share", ylabel="W2 U-WaX composition share")
    axes[0].set_title("Separate-coupling sensitivity")
    axes[0].legend(loc="lower right", fontsize=5.3)
    _panel_label(axes[0], "a")

    residual = np.maximum(np.abs(w2["conservation_residual"].to_numpy(dtype=float)), 1e-18)
    axes[1].scatter(np.arange(len(residual)), residual, s=12, color=ACCENT)
    axes[1].set_yscale("log")
    axes[1].axhline(1e-8, color="#B04A5A", linestyle="--", linewidth=0.7)
    axes[1].set(xlabel="LOCO split", ylabel="Absolute residual", title="U-WaX conservation")
    axes[1].set_xticks([])
    _panel_label(axes[1], "b")

    coverage = (
        feature_audit[feature_audit["ood_mode"].eq("pure_ood") & feature_audit["strategy"].eq("loco")]
        .groupby(["task_id", "role"])["feature_name"]
        .nunique()
        .unstack(fill_value=0)
        .reindex(TASK_IDS)
    )
    y = np.arange(len(coverage))
    axes[2].barh(y, coverage.get("composition", 0), color=COMP_COLOR, label="Composition")
    axes[2].barh(y, coverage.get("process", 0), left=coverage.get("composition", 0), color=PROCESS_COLOR, label="Processing")
    axes[2].set_yticks(y, [TASK_LABELS[value] for value in coverage.index])
    axes[2].invert_yaxis()
    axes[2].set(xlabel="Number of input features", title="Feature-role coverage")
    _panel_label(axes[2], "c")
    figure.tight_layout(w_pad=1.2)
    export_figure(figure, output)


def _matrix(cluster: pd.DataFrame, task_id: str, value: str) -> np.ndarray:
    selected = cluster[cluster["task_id"] == task_id]
    return (
        selected.pivot(index="heldout_cluster", columns="source_cluster", values=value)
        .reindex(index=range(5), columns=range(5))
        .to_numpy(dtype=float)
    )


def _draw_cluster_matrix(
    axis: plt.Axes,
    values: np.ndarray,
    *,
    title: str,
    cmap: str,
    vmin: float,
    vmax: float,
    annotate: bool,
) -> mpl.image.AxesImage:
    cmap_object = mpl.colormaps[cmap].copy()
    cmap_object.set_bad("#E3E5E8")
    image = axis.imshow(np.ma.masked_invalid(values), vmin=vmin, vmax=vmax, cmap=cmap_object)
    axis.set_xticks(range(5), range(5))
    axis.set_yticks(range(5), range(5))
    axis.set_xlabel("Source cluster")
    axis.set_ylabel("Held-out cluster")
    axis.set_title(title)
    for row in range(5):
        for column in range(5):
            value = values[row, column]
            if np.isnan(value):
                axis.text(column, row, "N/A", ha="center", va="center", fontsize=5, color="#5A5E63")
            elif annotate:
                color = "white" if value > (vmin + vmax) / 2 else "black"
                axis.text(column, row, f"{value:.2f}", ha="center", va="center", fontsize=5, color=color)
    return image


def plot_subgroup_main(
    cluster: pd.DataFrame,
    max_burden: pd.DataFrame,
    output: Path,
) -> None:
    configure_publication_style()
    figure, axes = plt.subplots(2, 3, figsize=(7.2, 4.85))
    flat = list(axes.ravel())
    images = []
    for index, task_id in enumerate(UNIQUE_X_TASKS):
        values = _matrix(cluster, task_id, "source_relevance_share")
        images.append(
            _draw_cluster_matrix(
                flat[index],
                values,
                title=X_SPACE_LABELS[task_id],
                cmap="cividis",
                vmin=0,
                vmax=float(np.nanmax(cluster["source_relevance_share"])),
                annotate=True,
            )
        )
        _panel_label(flat[index], ascii_lowercase[index])
    burden_axis = flat[5]
    cluster_positions = np.arange(5, dtype=float)
    offsets = np.linspace(-0.24, 0.24, len(UNIQUE_X_TASKS))
    point_count = 0
    for offset, task_id in zip(offsets, UNIQUE_X_TASKS, strict=True):
        selected = (
            max_burden[max_burden["task_id"].eq(task_id)]
            .sort_values("source_cluster")
            .reset_index(drop=True)
        )
        if selected["source_cluster"].astype(int).tolist() != list(range(5)):
            raise AssertionError(f"{task_id} maximum-burden points are incomplete")
        label, color, marker = X_SPACE_POINT_STYLES[task_id]
        burden_axis.scatter(
            selected["max_transport_burden"],
            cluster_positions + offset,
            s=22,
            color=color,
            marker=marker,
            edgecolor="black",
            linewidth=0.35,
            label=label,
            zorder=3,
        )
        point_count += len(selected)
    if point_count != 25:
        raise AssertionError(f"expected 25 maximum-burden points, found {point_count}")
    minimum = float(max_burden["max_transport_burden"].min())
    maximum = float(max_burden["max_transport_burden"].max())
    burden_axis.axvline(1.0, color="black", linewidth=0.7, linestyle="--", zorder=1)
    burden_axis.set_xlim(max(0.0, min(0.92, minimum - 0.08)), maximum * 1.06)
    burden_axis.set_ylim(4.55, -0.55)
    burden_axis.set_yticks(cluster_positions, [f"C{index}" for index in range(5)])
    burden_axis.set_ylabel("Source cluster")
    burden_axis.set_xlabel("Maximum transport burden")
    burden_axis.set_title("Maximum burden")
    burden_axis.grid(axis="x", color="#D9DDE2", linewidth=0.45, zorder=0)
    burden_axis.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=2,
        fontsize=4.8,
        handletextpad=0.25,
        columnspacing=0.65,
    )
    _panel_label(burden_axis, "f")
    color_axis = figure.add_axes([0.12, 0.035, 0.52, 0.018])
    colorbar = figure.colorbar(images[0], cax=color_axis, orientation="horizontal")
    colorbar.set_label("Cluster-pooled WaX relevance share")
    figure.subplots_adjust(left=0.09, right=0.98, bottom=0.18, top=0.94, wspace=0.58, hspace=0.55)
    export_figure(figure, output)


def plot_subgroup_supplement(cluster: pd.DataFrame, output_prefix: Path) -> None:
    configure_publication_style()
    max_share = float(np.nanmax(cluster["source_relevance_share"]))
    max_burden = float(np.nanmax(cluster["transport_burden"]))
    for metric, cmap, maximum, suffix, colorbar_label in (
        ("source_relevance_share", "cividis", max_share, "relevance", "Source relevance share"),
        ("transport_burden", "magma", max_burden, "burden", "Transport burden"),
    ):
        figure, axes = plt.subplots(2, 3, figsize=(7.2, 4.0))
        images = []
        for index, task_id in enumerate(UNIQUE_X_TASKS):
            axis = axes.ravel()[index]
            images.append(
                _draw_cluster_matrix(
                    axis,
                    _matrix(cluster, task_id, metric),
                    title=X_SPACE_LABELS[task_id],
                    cmap=cmap,
                    vmin=0,
                    vmax=maximum,
                    annotate=False,
                )
            )
            _panel_label(axis, ascii_lowercase[index])
        axes.ravel()[-1].axis("off")
        figure.subplots_adjust(left=0.08, right=0.91, bottom=0.12, top=0.93, wspace=0.48, hspace=0.52)
        color_axis = figure.add_axes([0.82, 0.17, 0.018, 0.24])
        colorbar = figure.colorbar(images[0], cax=color_axis)
        colorbar.set_label(colorbar_label)
        export_figure(figure, output_prefix.with_name(f"{output_prefix.name}_{suffix}"))
