from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

from .config import ROLE_COMPARISON_X_TASKS, X_SPACE_LABELS
from .plots import configure_publication_style, export_figure


ROLE_ORDER = ("composition", "process")
DISPLAY_ROWS = (*ROLE_ORDER, "total")
ROLE_LABELS = {
    "composition": "Composition",
    "process": "Processing",
    "total": "Total",
}
UNAVAILABLE_COLOR = "#E4E6E8"


def _matrix(
    cluster: pd.DataFrame,
    x_space_id: str,
    role: str,
    metric: str,
) -> np.ndarray:
    matrix = np.full((5, 5), np.nan, dtype=float)
    selected = cluster[
        cluster["x_space_id"].eq(x_space_id) & cluster["role"].eq(role)
    ]
    for row in selected.itertuples(index=False):
        value = getattr(row, metric)
        matrix[int(row.heldout_cluster), int(row.source_cluster)] = (
            float(value) if pd.notna(value) else np.nan
        )
    return matrix


def _total_matrix(
    cluster: pd.DataFrame,
    x_space_id: str,
    metric: str,
) -> np.ndarray:
    if metric not in {"contribution", "burden"}:
        raise ValueError(f"unsupported total matrix metric: {metric}")

    cell_columns = ["heldout_cluster", "source_cluster"]
    value_columns = ["total_source_relevance_share", "source_mass_share"]
    selected = cluster.loc[
        cluster["x_space_id"].eq(x_space_id),
        [*cell_columns, *value_columns],
    ].drop_duplicates()
    if selected.duplicated(cell_columns, keep=False).any():
        raise ValueError(
            f"inconsistent duplicated total values for X space {x_space_id}"
        )

    matrix = np.full((5, 5), np.nan, dtype=float)
    for row in selected.itertuples(index=False):
        contribution = float(row.total_source_relevance_share)
        if metric == "contribution":
            value = contribution
        else:
            mass_share = float(row.source_mass_share)
            if mass_share <= 0:
                raise ValueError("source training mass share must be strictly positive")
            value = contribution / mass_share
        matrix[int(row.heldout_cluster), int(row.source_cluster)] = value
    return matrix


def _display_matrix(
    cluster: pd.DataFrame,
    x_space_id: str,
    display_row: str,
    metric: str,
) -> np.ndarray:
    if display_row == "total":
        return _total_matrix(cluster, x_space_id, metric)
    role_metric = {
        "contribution": "cluster_contribution_to_total_wx",
        "burden": "role_transport_burden",
    }[metric]
    return _matrix(cluster, x_space_id, display_row, role_metric)


def _annotate_matrix(
    axis: plt.Axes,
    values: np.ndarray,
    *,
    formatter: str,
    midpoint: float,
    color_values: np.ndarray | None = None,
    two_sided: bool = False,
) -> None:
    for row in range(5):
        for column in range(5):
            value = values[row, column]
            if np.isnan(value):
                axis.text(
                    column,
                    row,
                    "N/A",
                    ha="center",
                    va="center",
                    fontsize=4.5,
                    color="#5D6268",
                )
                continue
            color_value = (
                color_values[row, column] if color_values is not None else value
            )
            use_white = (
                abs(color_value) > midpoint if two_sided else color_value > midpoint
            )
            color = "white" if use_white else "black"
            axis.text(
                column,
                row,
                format(value, formatter),
                ha="center",
                va="center",
                fontsize=4.5,
                color=color,
            )


def _format_axes(axis: plt.Axes, row_index: int, column_index: int) -> None:
    axis.set_xticks(range(5), [f"C{value}" for value in range(5)])
    axis.set_yticks(range(5), [f"C{value}" for value in range(5)])
    axis.set_xlabel(
        "Source training cluster"
        if row_index == len(DISPLAY_ROWS) - 1
        and column_index == len(ROLE_COMPARISON_X_TASKS) // 2
        else ""
    )
    axis.set_ylabel("Held-out cluster" if column_index == 0 else "")


def plot_cluster_role_contribution(cluster: pd.DataFrame, output: Path) -> None:
    configure_publication_style()
    matrices = {
        (display_row, x_space_id): _display_matrix(
            cluster,
            x_space_id,
            display_row,
            "contribution",
        )
        for display_row in DISPLAY_ROWS
        for x_space_id in ROLE_COMPARISON_X_TASKS
    }
    finite = np.concatenate(
        [values[np.isfinite(values)] for values in matrices.values()]
    )
    maximum = float(finite.max())
    cmap = mpl.colormaps["YlGnBu"].copy()
    cmap.set_bad(UNAVAILABLE_COLOR)
    figure, axes = plt.subplots(3, 3, figsize=(5.2, 4.65), sharex=True, sharey=True)
    image = None
    for row_index, display_row in enumerate(DISPLAY_ROWS):
        for column_index, x_space_id in enumerate(ROLE_COMPARISON_X_TASKS):
            axis = axes[row_index, column_index]
            values = matrices[(display_row, x_space_id)]
            image = axis.imshow(
                np.ma.masked_invalid(values),
                vmin=0.0,
                vmax=maximum,
                cmap=cmap,
                aspect="equal",
            )
            _annotate_matrix(
                axis,
                values,
                formatter=".2f",
                midpoint=maximum * 0.58,
            )
            _format_axes(axis, row_index, column_index)
            if row_index == 0:
                axis.set_title(X_SPACE_LABELS[x_space_id], pad=5)
            if column_index == 0:
                axis.text(
                    -0.58,
                    0.5,
                    ROLE_LABELS[display_row],
                    transform=axis.transAxes,
                    rotation=90,
                    ha="center",
                    va="center",
                    fontsize=7,
                    fontweight="bold",
                )
    if image is None:
        raise ValueError("cluster role contribution table is empty")
    color_axis = figure.add_axes([0.26, 0.025, 0.48, 0.018])
    colorbar = figure.colorbar(image, cax=color_axis, orientation="horizontal")
    colorbar.set_label(r"Contribution to total $W_x$")
    figure.suptitle(
        "Composition, processing and total contributions by source cluster",
        y=0.985,
        fontsize=9,
    )
    figure.subplots_adjust(
        left=0.13,
        right=0.985,
        bottom=0.16,
        top=0.92,
        wspace=0.18,
        hspace=0.22,
    )
    export_figure(figure, output)


def plot_cluster_role_burden(cluster: pd.DataFrame, output: Path) -> None:
    configure_publication_style()
    matrices = {
        (display_row, x_space_id): _display_matrix(
            cluster,
            x_space_id,
            display_row,
            "burden",
        )
        for display_row in DISPLAY_ROWS
        for x_space_id in ROLE_COMPARISON_X_TASKS
    }
    finite_burden = np.concatenate(
        [values[np.isfinite(values)] for values in matrices.values()]
    )
    if np.any(finite_burden <= 0):
        raise ValueError("role-specific burden must be strictly positive for log coloring")
    log_values = np.log2(finite_burden)
    lower = float(log_values.min())
    upper = float(log_values.max())
    span = max(abs(lower), abs(upper))
    norm = TwoSlopeNorm(vmin=-span, vcenter=0.0, vmax=span)
    cmap = mpl.colormaps["RdBu_r"].copy()
    cmap.set_bad(UNAVAILABLE_COLOR)
    figure, axes = plt.subplots(3, 3, figsize=(5.2, 4.65), sharex=True, sharey=True)
    image = None
    for row_index, display_row in enumerate(DISPLAY_ROWS):
        for column_index, x_space_id in enumerate(ROLE_COMPARISON_X_TASKS):
            axis = axes[row_index, column_index]
            burden = matrices[(display_row, x_space_id)]
            log_burden = np.where(np.isfinite(burden), np.log2(burden), np.nan)
            image = axis.imshow(
                np.ma.masked_invalid(log_burden),
                norm=norm,
                cmap=cmap,
                aspect="equal",
            )
            _annotate_matrix(
                axis,
                burden,
                formatter=".2f",
                midpoint=span * 0.48,
                color_values=log_burden,
                two_sided=True,
            )
            _format_axes(axis, row_index, column_index)
            if row_index == 0:
                axis.set_title(X_SPACE_LABELS[x_space_id], pad=5)
            if column_index == 0:
                axis.text(
                    -0.58,
                    0.5,
                    ROLE_LABELS[display_row],
                    transform=axis.transAxes,
                    rotation=90,
                    ha="center",
                    va="center",
                    fontsize=7,
                    fontweight="bold",
                )
    if image is None:
        raise ValueError("cluster role burden table is empty")
    color_axis = figure.add_axes([0.26, 0.025, 0.48, 0.018])
    colorbar = figure.colorbar(image, cax=color_axis, orientation="horizontal")
    tick_values = np.asarray([0.25, 0.5, 1.0, 2.0, 4.0])
    visible_ticks = tick_values[
        (np.log2(tick_values) >= -span) & (np.log2(tick_values) <= span)
    ]
    colorbar.set_ticks(np.log2(visible_ticks))
    colorbar.set_ticklabels([f"{value:g}" for value in visible_ticks])
    colorbar.set_label("Transport burden (role-specific or total)")
    figure.suptitle(
        "Role-specific and total transport burden by source cluster",
        y=0.985,
        fontsize=9,
    )
    figure.subplots_adjust(
        left=0.13,
        right=0.985,
        bottom=0.16,
        top=0.92,
        wspace=0.18,
        hspace=0.22,
    )
    export_figure(figure, output)
