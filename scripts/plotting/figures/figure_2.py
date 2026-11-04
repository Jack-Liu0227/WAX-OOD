"""Standalone YAML-driven renderer for Figure 2."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from PIL import Image
from scipy.interpolate import PchipInterpolator

FIGURE_ID = "Figure_2"
FIGURE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = FIGURE_DIR / "Figure_2.yaml"


def load_config(config_path: Path = DEFAULT_CONFIG) -> dict:
    """Load and validate the Figure 2 YAML configuration."""
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("figure_id") != FIGURE_ID:
        raise ValueError(f"invalid {FIGURE_ID} YAML: {config_path}")
    config["_root"] = config_path.parent.resolve()
    return config


def _data_path(config: dict, key: str) -> Path:
    try:
        relative = config["data"][key]
    except KeyError as exc:
        raise ValueError(f"missing data.{key} in Figure_2.yaml") from exc
    path = (config["_root"] / relative).resolve()
    if config["_root"] not in path.parents or not path.is_file():
        raise FileNotFoundError(path)
    return path


def _configure_style(config: dict) -> None:
    font = config["font"]
    family = list(font.get("family", ["Times New Roman"]))
    mpl.rcParams.update(
        {
            "font.family": family,
            "font.sans-serif": family,
            "mathtext.fontset": font.get("mathtext_family", "stix"),
            "axes.unicode_minus": False,
            "font.weight": "bold",
            "axes.labelweight": "bold",
            "axes.titleweight": "bold",
            "figure.titleweight": "bold",
            "font.size": float(font["base_size"]),
            "axes.labelsize": float(font.get("axis_label_size", font["base_size"])),
            "xtick.labelsize": float(font.get("tick_size", font["base_size"])),
            "ytick.labelsize": float(font.get("tick_size", font["base_size"])),
            "legend.frameon": False,
            "legend.fontsize": float(font["legend_size"]),
            "legend.title_fontsize": float(font["legend_title_size"]),
            "axes.titlesize": float(font["title_size"]),
            "figure.facecolor": config["canvas"].get("facecolor", "white"),
            "savefig.facecolor": config["canvas"].get("facecolor", "white"),
            # Figure 2 modernization: inward ticks, thin dark spines, no top/right box
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.pad": 5.0,
            "ytick.major.pad": 5.0,
            "axes.linewidth": 0.6,
            "axes.edgecolor": "#333333",
            "axes.labelcolor": "#222222",
            "xtick.color": "#333333",
            "ytick.color": "#333333",
        }
    )


def _modernize_spines(axes: dict[str, plt.Axes]) -> None:
    """Hide top/right spines for Figure 2; keep left/bottom thin."""
    for ax in axes.values():
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_linewidth(0.6)
        ax.spines["bottom"].set_linewidth(0.6)


def _create_axes(config: dict) -> tuple[plt.Figure, dict[str, plt.Axes]]:
    canvas, layout = config["canvas"], config["layout"]
    figure = plt.figure(
        figsize=(canvas["width_mm"] / 25.4, canvas["height_mm"] / 25.4),
        facecolor=canvas.get("facecolor", "white"),
    )
    grid = figure.add_gridspec(
        layout["rows"],
        layout["columns"],
        **{key: layout[key] for key in ("left", "right", "bottom", "top", "wspace", "hspace")},
    )
    axes = {}
    panel_facecolor = config.get("plot", {}).get("panel_facecolor", "#F8F9FA")
    for name, panel in config["panels"].items():
        row, col = panel["grid_position"]
        ax = figure.add_subplot(grid[row, col])
        if panel_facecolor:
            ax.set_facecolor(panel_facecolor)
        if panel.get("left_inset", 0):
            bounds = ax.get_position()
            inset = float(panel["left_inset"])
            if not 0 <= inset < bounds.width:
                raise ValueError(f"invalid left_inset for panel {name}")
            ax.set_position([bounds.x0 + inset, bounds.y0, bounds.width - inset, bounds.height])
        axes[name] = ax
    return figure, axes


def _apply_panel_labels(axes: dict[str, plt.Axes], config: dict) -> None:
    default_size = config["font"]["panel_label_size"]
    for name, panel in config["panels"].items():
        label = panel.get("label")
        if not label:
            continue
        axes[name].text(
            label.get("x", -0.13),
            label.get("y", 1.04),
            label.get("text", name),
            transform=axes[name].transAxes,
            fontsize=label.get("fontsize", default_size),
            fontweight=label.get("fontweight", "bold"),
            ha=label.get("ha", "left"),
            va=label.get("va", "bottom"),
            clip_on=False,
        )


def _apply_axis_texts(axes: dict[str, plt.Axes], config: dict) -> None:
    """Apply only axis labels; Figure 2 intentionally has no titles."""
    for spec in config.get("texts", {}).values():
        axis = axes[spec["panel"]]
        target = spec.get("target")
        if target == "xlabel":
            axis.set_xlabel(spec["text"], fontsize=spec.get("fontsize"), fontweight="bold")
        elif target == "ylabel":
            axis.set_ylabel(spec["text"], fontsize=spec.get("fontsize"), fontweight="bold")
        elif target == "title":
            raise ValueError("Figure 2 does not support titles; remove target: title from YAML")


def _save_png(figure: plt.Figure, output: Path, dpi: int) -> Path:
    if dpi < 300 or output.suffix.lower() != ".png":
        raise ValueError("output must be PNG with dpi >= 300")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.stem}.tmp.png")
    figure.savefig(temporary, dpi=dpi, bbox_inches="tight", facecolor="white", format="png")
    plt.close(figure)
    with Image.open(temporary) as image:
        image.verify()
    temporary.replace(output)
    return output


def _severity_frame(config: dict) -> pd.DataFrame:
    frame = pd.read_csv(_data_path(config, "panel_a"), encoding="utf-8-sig")
    required = {"task_id", "base_strategy", "Rx", "Ry"}
    if not required.issubset(frame.columns) or frame.shape[0] != 80:
        raise ValueError("Figure 2a requires the corrected 80-row eight-task severity table")
    if frame["task_id"].nunique() != 8:
        raise ValueError("Figure 2a requires exactly eight tasks")
    return frame


def _plot_severity(axis: plt.Axes, config: dict, show_legend: bool) -> None:
    frame = _severity_frame(config)
    plot = config["plot"]
    task_order = plot["task_order"]
    task_items = plot["task_items"]
    protocols = plot["protocol_items"]
    x80 = float(frame["Rx"].quantile(float(plot["threshold_quantile"])))
    y80 = float(frame["Ry"].quantile(float(plot["threshold_quantile"])))
    joint = (frame["Rx"] > x80) & (frame["Ry"] > y80)
    if int(joint.sum()) != 1:
        raise ValueError(f"Expected one raw joint-high environment, found {int(joint.sum())}")
    for strategy in protocols:
        for task in task_order:
            rows = frame[frame["base_strategy"].eq(strategy) & frame["task_id"].eq(task)]
            if rows.empty:
                continue
            marker = task_items[task]["marker"]
            axis.scatter(
                rows["Rx"],
                rows["Ry"],
                marker=marker,
                color=protocols[strategy]["color"],
                s=float(task_items[task].get("size", 46 if marker == "*" else 34)),
                alpha=float(plot["point_alpha"]),
                edgecolors=plot["point_edgecolor"],
                linewidths=float(plot["point_linewidth"]),
                zorder=3,
            )
    axis.axvspan(
        x80,
        float(frame["Rx"].max()) * float(plot["axis_padding"]),
        ymin=y80 / (float(frame["Ry"].max()) * float(plot["axis_padding"])),
        ymax=1.0,
        color="#FDEBD0",
        alpha=0.45,
        zorder=0,
    )
    # 2D KDE contours to reveal data clustering landscape
    from scipy.stats import gaussian_kde
    xy = np.vstack([frame["Rx"], frame["Ry"]])
    kde = gaussian_kde(xy)
    xmax = float(frame["Rx"].max()) * float(plot["axis_padding"])
    ymax = float(frame["Ry"].max()) * float(plot["axis_padding"])
    xx, yy = np.mgrid[0:xmax:100j, 0:ymax:100j]
    zz = kde(np.vstack([xx.flatten(), yy.flatten()])).reshape(xx.shape)
    axis.contourf(xx, yy, zz, levels=6, cmap="Blues", alpha=0.18, zorder=1)
    axis.contour(xx, yy, zz, levels=6, colors="#2A6F97", linewidths=0.45, alpha=0.35, zorder=1)
    axis.axvline(
        x80, color=plot["threshold_color"], ls="--", lw=float(plot["threshold_linewidth"]), zorder=2
    )
    axis.axhline(
        y80, color=plot["threshold_color"], ls="--", lw=float(plot["threshold_linewidth"]), zorder=2
    )
    point = frame.loc[joint].iloc[0]
    annotation = config["annotations"]["joint_high"]
    axis.scatter(
        [point["Rx"]],
        [point["Ry"]],
        s=105,
        facecolors="none",
        edgecolors=annotation["edgecolor"],
        linewidths=1.5,
        zorder=5,
    )
    axis.annotate(
        annotation["text"],
        xy=(point["Rx"], point["Ry"]),
        xytext=tuple(annotation["offset_points"]),
        textcoords="offset points",
        fontsize=annotation["fontsize"],
        fontweight="bold",
        color=annotation["color"],
        ha=annotation["ha"],
        va=annotation["va"],
        arrowprops={"arrowstyle": "-", "color": annotation["edgecolor"], "lw": 0.7},
    )
    q_text = config["annotations"]["severity_quantile"]
    axis.text(
        q_text["x"],
        q_text["y"],
        q_text["template"].format(q=plot["threshold_quantile"], Rx=x80, Ry=y80),
        transform=axis.transAxes,
        ha=q_text["ha"],
        va=q_text["va"],
        fontsize=q_text["fontsize"],
        fontweight="bold",
        color=q_text["color"],
        bbox={
            "facecolor": "white",
            "edgecolor": "#CCCCCC",
            "boxstyle": "round,pad=0.3",
            "alpha": 0.85,
            "linewidth": 0.5,
        },
        zorder=6,
    )
    axis.set_xlim(-0.5, float(frame["Rx"].max()) * float(plot["axis_padding"]))
    axis.set_ylim(-0.8, float(frame["Ry"].max()) * float(plot["axis_padding"]))
    plt.setp(axis.get_xticklabels(), fontweight="bold")
    plt.setp(axis.get_yticklabels(), fontweight="bold")
    axis.grid(alpha=float(plot["grid_alpha"]), linewidth=float(plot["grid_linewidth"]))
    if show_legend:
        legends = config["legends"]
        task_spec = legends["task"]
        protocol_spec = legends["protocol"]
        task_legend = axis.legend(
            handles=_row_major_order(
                [
                    Line2D(
                        [0],
                        [0],
                        marker=task_items[t]["marker"],
                        color="none",
                        markerfacecolor=task_spec["markerfacecolor"],
                        markeredgecolor=task_spec["markeredgecolor"],
                        markersize=task_items[t].get("legend_size", 5.0),
                        label=task_items[t].get("legend_label", task_items[t]["label"]),
                    )
                    for t in task_order
                ],
                int(task_spec["columns"]),
            ),
            loc=task_spec["loc"],
            bbox_to_anchor=tuple(task_spec["anchor"]),
            ncol=int(task_spec["columns"]),
            fontsize=float(task_spec["fontsize"]),
            title=task_spec["title"],
            title_fontsize=float(task_spec["title_fontsize"]),
            frameon=bool(task_spec["frameon"]),
            **_legend_spacing(task_spec),
        )
        axis.legend(
            handles=_row_major_order(
                [
                    Line2D(
                        [0],
                        [0],
                        marker=protocols[key]["marker"],
                        color="none",
                        markerfacecolor=protocols[key]["color"],
                        markeredgecolor=protocol_spec["markeredgecolor"],
                        markersize=protocols[key].get("legend_size", 5.0),
                        label=protocols[key]["label"],
                    )
                    for key in protocols
                ],
                int(protocol_spec["columns"]),
            ),
            loc=protocol_spec["loc"],
            bbox_to_anchor=tuple(protocol_spec["anchor"]),
            ncol=int(protocol_spec["columns"]),
            fontsize=float(protocol_spec["fontsize"]),
            title=protocol_spec["title"],
            title_fontsize=float(protocol_spec["title_fontsize"]),
            frameon=bool(protocol_spec["frameon"]),
            **_legend_spacing(protocol_spec),
        )
        axis.add_artist(task_legend)


def _legend_spacing(spec: dict) -> dict[str, float]:
    """Pull optional matplotlib legend spacing keys from a YAML spec."""
    keys = (
        "labelspacing",
        "columnspacing",
        "handletextpad",
        "handlelength",
        "borderpad",
        "borderaxespad",
    )
    return {key: float(spec[key]) for key in keys if key in spec}


def _row_major_order(handles: list, columns: int) -> list:
    """Reorder handles so a multi-row legend reads left-to-right, top-to-bottom.

    Matplotlib fills legend entries column by column; this converts a
    row-major label list into the column-major order it expects.
    """
    total = len(handles)
    if columns <= 1 or total <= columns:
        return list(handles)
    rows = -(-total // columns)
    ordered = []
    for column in range(columns):
        for row in range(rows):
            index = row * columns + column
            if index < total:
                ordered.append(handles[index])
    return ordered


def _add_figure_bottom_legends(figure: plt.Figure, config: dict) -> None:
    """Add the task/protocol key below the complete four-panel composition."""
    legends = config["legends"]
    bottom = legends["figure_bottom"]
    task_spec = bottom["task"]
    protocol_spec = bottom["protocol"]
    plot = config["plot"]
    task_items = plot["task_items"]
    task_order = plot["task_order"]
    protocols = plot["protocol_items"]

    task_handles = [
        Line2D(
            [0],
            [0],
            marker=task_items[t]["marker"],
            color="none",
            markerfacecolor=task_spec["markerfacecolor"],
            markeredgecolor=task_spec["markeredgecolor"],
            markersize=task_items[t].get("legend_size", 5.0),
            label=task_items[t].get("legend_label", task_items[t]["label"]),
        )
        for t in task_order
    ]
    protocol_handles = [
        Line2D(
            [0],
            [0],
            marker=protocols[key]["marker"],
            color="none",
            markerfacecolor=protocols[key]["color"],
            markeredgecolor=protocol_spec["markeredgecolor"],
            markersize=protocols[key].get("legend_size", 5.0),
            label=protocols[key]["label"],
        )
        for key in protocols
    ]
    figure.legend(
        handles=_row_major_order(task_handles, int(task_spec["columns"])),
        title=task_spec["title"],
        loc=task_spec["loc"],
        bbox_to_anchor=tuple(task_spec["anchor"]),
        ncol=int(task_spec["columns"]),
        fontsize=float(task_spec["fontsize"]),
        title_fontsize=float(task_spec["title_fontsize"]),
        frameon=bool(task_spec["frameon"]),
        **_legend_spacing(task_spec),
    )
    figure.legend(
        handles=_row_major_order(protocol_handles, int(protocol_spec["columns"])),
        title=protocol_spec["title"],
        loc=protocol_spec["loc"],
        bbox_to_anchor=tuple(protocol_spec["anchor"]),
        ncol=int(protocol_spec["columns"]),
        fontsize=float(protocol_spec["fontsize"]),
        title_fontsize=float(protocol_spec["title_fontsize"]),
        frameon=bool(protocol_spec["frameon"]),
        **_legend_spacing(protocol_spec),
    )


def _occupancy_point_mask(q: np.ndarray, step: float) -> np.ndarray:
    """Select plotted markers while retaining the full source sweep for curves."""
    if not np.isfinite(step) or step <= 0:
        raise ValueError("plot.occupancy.point_step must be positive")
    origin = float(q.min())
    indices = np.rint((q - origin) / step)
    return np.isclose(q, origin + indices * step, rtol=0.0, atol=1e-8)


def _occupancy_frame(config: dict) -> pd.DataFrame:
    frame = pd.read_csv(_data_path(config, "panel_b"), encoding="utf-8-sig")
    required = {
        "q",
        "observed_count",
        "expected_count_independent",
        "independence_null_lower95",
        "independence_null_upper95",
    }
    if not required.issubset(frame.columns):
        raise ValueError("Figure 2b occupancy source table is invalid")
    values = frame[sorted(required)].to_numpy(float)
    if not np.isfinite(values).all():
        raise ValueError("Figure 2b occupancy inputs must be finite")
    style = config["plot"]["occupancy"]
    start, stop, step = (
        float(style[key]) for key in ("sweep_start", "sweep_stop", "sweep_step")
    )
    if not np.isfinite([start, stop, step]).all() or step <= 0 or stop <= start:
        raise ValueError("Figure 2b occupancy sweep requires finite start < stop and step > 0")
    intervals = (stop - start) / step
    if not np.isclose(intervals, round(intervals), rtol=0.0, atol=1e-8):
        raise ValueError("Figure 2b occupancy sweep bounds must be a whole number of steps")
    expected = start + np.arange(round(intervals) + 1) * step
    q = frame["q"].to_numpy(float)
    if q.shape != expected.shape or not np.allclose(q, expected, rtol=0.0, atol=1e-8):
        raise ValueError("Figure 2b source quantiles must match the configured occupancy sweep")
    if not np.isclose(q, float(config["plot"]["threshold_quantile"])).any():
        raise ValueError("Figure 2b occupancy sweep must contain the annotated quantile")
    return frame


def _plot_occupancy(axis: plt.Axes, config: dict) -> None:
    frame = _occupancy_frame(config)
    q, q_dense = frame["q"].to_numpy(float), np.linspace(frame["q"].min(), frame["q"].max(), 500)

    def smooth(column: str) -> np.ndarray:
        return PchipInterpolator(q, frame[column].to_numpy(float))(q_dense)

    style = config["plot"]["occupancy"]
    axis.fill_between(
        q_dense,
        smooth("independence_null_lower95"),
        smooth("independence_null_upper95"),
        color=style["band_color"],
        alpha=style["band_alpha"],
        linewidth=0,
    )
    axis.plot(
        q_dense,
        smooth("independence_null_lower95"),
        style["limit_style"],
        color=style["limit_color"],
        lw=style["limit_linewidth"],
    )
    axis.plot(
        q_dense,
        smooth("independence_null_upper95"),
        style["limit_style"],
        color=style["limit_color"],
        lw=style["limit_linewidth"],
    )
    axis.plot(
        q_dense,
        smooth("expected_count_independent"),
        style["expected_style"],
        color=style["expected_color"],
        lw=style["expected_linewidth"],
    )
    axis.plot(
        q_dense,
        smooth("observed_count"),
        color=style["observed_color"],
        lw=style["observed_linewidth"],
    )
    point_mask = _occupancy_point_mask(q, float(style.get("point_step", 0.05)))
    axis.scatter(
        q[point_mask],
        frame.loc[point_mask, "observed_count"],
        color=style["observed_color"],
        s=style["point_size"],
        alpha=style["point_alpha"],
        zorder=3,
    )
    q80 = frame.loc[np.isclose(frame["q"], float(config["plot"]["threshold_quantile"]))].iloc[0]
    axis.axvline(
        config["plot"]["threshold_quantile"],
        color=style["threshold_color"],
        ls="--",
        lw=style["threshold_linewidth"],
    )
    axis.scatter(
        [config["plot"]["threshold_quantile"]],
        [q80["observed_count"]],
        color=style["observed_color"],
        s=style["threshold_point_size"],
        zorder=4,
    )
    annotation = config["annotations"]["occupancy_quantile"]
    axis.text(
        annotation["x"],
        annotation["y"],
        annotation["template"].format(
            observed=q80["observed_count"], expected=q80["expected_count_independent"]
        ),
        transform=axis.transAxes,
        ha=annotation["ha"],
        va=annotation["va"],
        fontsize=annotation["fontsize"],
        fontweight="bold",
        bbox={
            "facecolor": annotation["bbox_facecolor"],
            "edgecolor": "none",
            "alpha": annotation["bbox_alpha"],
            "pad": annotation["bbox_pad"],
        },
    )
    axis.set_xlim(*style["xlim"])
    axis.set_ylim(bottom=style["ylim_bottom"])
    axis.set_xticks(np.arange(*style["xticks"]))
    axis.tick_params(axis="x", pad=float(style.get("xtick_pad", 5.0)))
    plt.setp(axis.get_xticklabels(), fontweight="bold")
    plt.setp(axis.get_yticklabels(), fontweight="bold")
    axis.grid(axis="y", alpha=style["grid_alpha"], linewidth=style["grid_linewidth"])
    legend = config["legends"]["occupancy"]
    leg = axis.legend(
        handles=[
            Line2D(
                [0],
                [0],
                color=style["observed_color"],
                lw=style["observed_linewidth"],
                label=legend["items"]["observed"],
            ),
            Line2D(
                [0],
                [0],
                color=style["expected_color"],
                ls=style["expected_style"],
                lw=style["expected_linewidth"],
                label=legend["items"]["expected"],
            ),
            Patch(facecolor=style["band_color"], edgecolor="none", label=legend["items"]["limits"]),
        ],
        frameon=legend["frameon"],
        fontsize=legend["fontsize"],
        loc=legend["loc"],
        **_legend_spacing(legend),
    )
    for t in leg.get_texts():
        t.set_fontweight("bold")


def _plot_effects(axis: plt.Axes, config: dict) -> None:
    frame = pd.read_csv(_data_path(config, "panel_c"), encoding="utf-8-sig")
    if (
        not {"predictor", "severity_ratio", "estimate", "ci_low", "ci_high"}.issubset(frame.columns)
        or len(frame) != 160
    ):
        raise ValueError("Figure 2c OLS source table is invalid")
    style = config["plot"]["effects"]
    slope_annotation = config["annotations"].get("effects_slope")
    coefficients = pd.read_csv(_data_path(config, "panel_c_coefficients"), encoding="utf-8-sig")
    required_coefficients = {"predictor", "estimate", "ci_low", "ci_high"}
    if not required_coefficients.issubset(coefficients.columns):
        raise ValueError("Figure 2c coefficient summary is missing required columns")
    if coefficients["predictor"].duplicated().any():
        raise ValueError("Figure 2c coefficient summary contains duplicate predictors")
    expected_coefficients = {"z_Rx", "z_Ry", "interaction_raw"}
    if set(coefficients["predictor"]) != expected_coefficients:
        raise ValueError(
            "Figure 2c coefficient summary must contain z_Rx, z_Ry, and interaction_raw"
        )
    if not np.isfinite(coefficients[["estimate", "ci_low", "ci_high"]].to_numpy(float)).all():
        raise ValueError("Figure 2c coefficient summary contains non-finite values")
    coefficient_by_predictor = coefficients.set_index("predictor")
    for predictor, item in config["plot"]["effect_items"].items():
        rows = frame[frame["predictor"].eq(predictor)].sort_values("severity_ratio")
        if rows.empty:
            raise ValueError(f"Figure 2c prediction table has no rows for {predictor}")
        x = rows["severity_ratio"].to_numpy(float)
        estimate = rows["estimate"].to_numpy(float)
        ci_low = rows["ci_low"].to_numpy(float)
        ci_high = rows["ci_high"].to_numpy(float)
        axis.fill_between(
            x,
            ci_low,
            ci_high,
            color=item["color"],
            alpha=item["band_alpha"],
            linewidth=0,
        )
        axis.plot(
            x, estimate, color=item["color"], lw=item["linewidth"], label=item["label"]
        )
        if slope_annotation:
            # Prediction bands describe uncertainty in the plotted curve. The
            # coefficient CI must instead come from the bootstrap model summary.
            coefficient = coefficient_by_predictor.loc[predictor]
            lower, upper = sorted((float(coefficient["ci_low"]), float(coefficient["ci_high"])))
            label = item.get("coefficient_label", item["label"])
            text = slope_annotation["template"].format(
                label=label,
                estimate=float(coefficient["estimate"]),
                # A true minus sign keeps the CI legible in a bold serif face.
                ci_low=f"{lower:.2f}".replace("-", "\u2212"),
                ci_high=f"{upper:.2f}".replace("-", "\u2212"),
            )
            bbox_alpha = float(slope_annotation.get("bbox_alpha", 0.0))
            bbox = None
            if bbox_alpha > 0:
                bbox = {
                    "facecolor": slope_annotation["bbox_facecolor"],
                    "edgecolor": "none",
                    "alpha": bbox_alpha,
                    "pad": slope_annotation["bbox_pad"],
                }
            axis.text(
                slope_annotation["x"],
                slope_annotation["y"][predictor],
                text,
                transform=axis.transAxes,
                ha=slope_annotation["ha"],
                va=slope_annotation["va"],
                fontsize=slope_annotation["fontsize"],
                fontweight="bold",
                color=item["color"],
                bbox=bbox,
                zorder=6,
            )
    if style.get("ylim_top") is not None:
        # Headroom keeps the coefficient block clear of the rising R_y band.
        axis.set_ylim(top=float(style["ylim_top"]))
    axis.grid(alpha=style["grid_alpha"], linewidth=style["grid_linewidth"])
    plt.setp(axis.get_xticklabels(), fontweight="bold")
    plt.setp(axis.get_yticklabels(), fontweight="bold")
    legend = config["legends"]["effects"]
    leg = axis.legend(
        frameon=legend["frameon"],
        fontsize=legend["fontsize"],
        loc=legend["loc"],
        **_legend_spacing(legend),
    )
    for t in leg.get_texts():
        t.set_fontweight("bold")


def _plot_variance(axis: plt.Axes, config: dict) -> None:
    frame = pd.read_csv(
        _data_path(config, "panel_d"),
        encoding="utf-8-sig",
    )
    required_columns = {"block", "percent_total_variance"}
    if not required_columns.issubset(frame.columns) or len(frame) != 6:
        raise ValueError("Figure 2d variance source table is invalid")

    style = config["plot"]["variance"]
    # Group ordered: smallest to largest for intuitive bottom-to-top display
    order = [
        "Covariate shift",
        "Interaction",
        "WaX pattern",
        "Task + model",
        "Target shift",
        "Residual",
    ]
    frame = frame.set_index("block").reindex(order).reset_index()

    labels_map = style.get("labels", {
        "Covariate shift": r"Covariate shift ($R_x$)",
        "Interaction": r"$R_x\times R_y$ interaction",
        "WaX pattern": "WaX pattern",
        "Task + model": "Task + model",
        "Target shift": r"Target shift ($R_y$)",
        "Residual": "Residual",
    })

    y_pos = np.arange(len(frame))
    for idx, row in frame.iterrows():
        block = row["block"]
        val = float(row["percent_total_variance"])
        item = style["items"].get(block, {})
        color = item.get("color", "#4A90E2")
        axis.barh(
            idx,
            val,
            height=0.60,
            color=color,
            edgecolor="none",
            zorder=3,
        )
        # Direct value badge next to each bar
        axis.text(
            val + 1.2,
            idx,
            f"{val:.1f}%",
            ha="left",
            va="center",
            fontsize=float(style.get("percent_fontsize", 11.5)),
            fontweight="bold",
            color="#222222",
            zorder=4,
        )

    axis.set_yticks(y_pos)
    axis.set_yticklabels(
        [labels_map[b] for b in frame["block"]],
        fontsize=float(style.get("category_fontsize", 12)),
        fontweight="bold",
        multialignment="right",
    )
    plt.setp(axis.get_xticklabels(), fontweight="bold")
    axis.set_xlim(0, 58)
    axis.set_ylim(-0.6, len(frame) - 0.4)
    axis.grid(axis="x", alpha=0.15, linewidth=0.5, zorder=0)


def build_figure(config: dict | None = None) -> plt.Figure:
    config = config or load_config()
    _configure_style(config)
    figure, axes = _create_axes(config)
    _plot_severity(axes["a"], config, show_legend=False)
    _plot_occupancy(axes["b"], config)
    _plot_effects(axes["c"], config)
    _plot_variance(axes["d"], config)
    _apply_axis_texts(axes, config)
    _apply_panel_labels(axes, config)
    _modernize_spines(axes)
    _add_figure_bottom_legends(figure, config)
    return figure


def _build_panel_a(config: dict) -> plt.Figure:
    _configure_style(config)
    width, height = (
        config["panel_outputs"]["a"]["width_mm"],
        config["panel_outputs"]["a"]["height_mm"],
    )
    figure, axis = plt.subplots(
        figsize=(width / 25.4, height / 25.4), facecolor=config["canvas"].get("facecolor", "white")
    )
    _plot_severity(axis, config, show_legend=True)
    _apply_panel_labels(
        {"a": axis}, {"font": config["font"], "panels": {"a": config["panels"]["a"]}}
    )
    return figure


def render(output: Path | None = None, *, dpi: int = 600, config_path: Path | None = None) -> Path:
    config = load_config(config_path or DEFAULT_CONFIG)
    path = (output or (FIGURE_DIR / "reproduced" / f"{FIGURE_ID}.png")).resolve()
    result = _save_png(build_figure(config), path, dpi)
    panel_output = path.parent / config["panel_outputs"]["a"]["filename"]
    _save_png(_build_panel_a(config), panel_output, dpi)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    print(render(args.output, dpi=args.dpi, config_path=args.config))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
