from __future__ import annotations

import re
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from PIL import Image

matplotlib.use("Agg")
BUNDLE = Path(__file__).resolve().parent
DEFAULT_CONFIG = BUNDLE / "Figure_S19.yaml"
DATA = BUNDLE / "source_data"
SHARES = DATA / "Figure_S19_shares.csv"
PROTOCOL_SPLIT = DATA / "Figure_S19_protocol_split.csv"
EFFECTS = DATA / "Figure_S19_effects.csv"
DESCRIPTORS = DATA / "Figure_S19_descriptors.csv"
PERMUTATION = DATA / "Figure_S19_permutation.csv"
NATURE_MAX_WIDTH_MM = 183.0
MM_PER_INCH = 25.4
REQUIRED_SECTIONS = (
    "canvas",
    "font",
    "derivation",
    "plot",
    "legend",
    "panel_labels",
    "layout",
    "assertions",
)


def load_config(config_path: Path | None = None) -> dict:
    path = Path(config_path) if config_path else DEFAULT_CONFIG
    if not path.is_file():
        raise FileNotFoundError(f"configuration not found: {path}")
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    config["_root"] = path.resolve().parent
    missing = [section for section in REQUIRED_SECTIONS if section not in config]
    if missing:
        raise KeyError(f"{path.name} is missing required sections: {', '.join(missing)}")
    width_mm = float(config["canvas"]["width_mm"])
    if width_mm > NATURE_MAX_WIDTH_MM:
        raise ValueError(
            f"canvas width {width_mm} mm exceeds the {NATURE_MAX_WIDTH_MM} mm double-column limit"
        )
    return config


def _configure_style(config: dict) -> None:
    font = config["font"]
    plt.rcParams.update(
        {
            "font.family": font["family"],
            "font.size": float(font["size"]),
            "mathtext.fontset": font["mathtext"],
            "axes.linewidth": 0.7,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "axes.unicode_minus": True,
            "savefig.facecolor": config["canvas"].get("facecolor", "white"),
            "figure.facecolor": config["canvas"].get("facecolor", "white"),
        }
    )


def _data_path(name: Path, root: Path) -> Path:
    path = Path(name)
    if not path.is_absolute():
        path = root / path
    path = path.resolve()
    if path != root and root not in path.parents:
        raise ValueError(f"refusing to read outside the bundle: {path}")
    if not path.is_file():
        raise FileNotFoundError(
            f"derived table missing: {path}\nRun derive_source_data.py to rebuild it."
        )
    return path


def _load_tables(
    config: dict,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    root = config["_root"]
    return (
        pd.read_csv(_data_path(SHARES, root)),
        pd.read_csv(_data_path(PROTOCOL_SPLIT, root)),
        pd.read_csv(_data_path(EFFECTS, root)),
        pd.read_csv(_data_path(DESCRIPTORS, root)),
        pd.read_csv(_data_path(PERMUTATION, root)),
    )


def _share_map(shares: pd.DataFrame, design: str) -> dict[tuple[str, str], float]:
    subset = shares[shares["design"] == design]
    mapping: dict[tuple[str, str], float] = {}
    for row in subset.itertuples():
        mapping[row.response, "Task"] = float(row.task_pct)
        mapping[row.response, "Protocol"] = float(row.protocol_pct)
        mapping[row.response, "Residual"] = float(row.residual_pct)
    return mapping


def _split_map(split: pd.DataFrame, design: str) -> dict[tuple[str, str], float]:
    subset = split[split["design"] == design]
    return {(row.response, row.protocol): float(row.share_pct) for row in subset.itertuples()}


def _plan(config: dict) -> list[dict]:
    style = config["plot"]["panel_a"]
    split_style = style["protocol_split"]
    children = []
    if split_style.get("enabled"):
        for name in split_style["order"]:
            children.append(
                {
                    "kind": "child",
                    "block": name,
                    "label": split_style["labels"][name],
                    "height": float(split_style["bar_height"]),
                    "label_style": "italic",
                    "label_fontsize": float(split_style["label_fontsize"]),
                    "value_fontsize": float(split_style["value_fontsize"]),
                    "label_color": split_style["label_color"],
                    "highlight": False,
                }
            )
    plan: list[dict] = []
    for block in style["order"]:
        plan.append(
            {
                "kind": "block",
                "block": block,
                "label": style["segments"][block]["label"],
                "color": style["segments"][block].get("color"),
                "height": float(style["bar_height"]),
                "label_style": "normal",
                "label_fontsize": float(style["tick_labels"]["fontsize"]),
                "value_fontsize": float(style["values"]["fontsize"]),
                "label_color": style["values"]["color"],
                "highlight": block == style["highlight"]["block"],
            }
        )
        if block == split_style.get("parent"):
            plan.extend(children)
    return plan


def _positions(config: dict, plan: list[dict]) -> list[float]:
    split = config["plot"]["panel_a"]["protocol_split"]
    gap = float(split.get("group_gap") or 0.0)
    child_step = float(split.get("child_step") or 1.0)
    positions: list[float] = []
    y = 0.0
    for index, row in enumerate(plan):
        positions.append(y)
        y -= child_step if row["kind"] == "child" else 1.0
        following = plan[index + 1] if index + 1 < len(plan) else None
        if gap and row["kind"] == "child" and (following is None or following["kind"] != "child"):
            y -= gap
    return positions


def _slug(name: str) -> str:
    return re.sub("[^a-z0-9]+", "_", name.lower()).strip("_")


def _assertion_values(
    shares: pd.DataFrame, split: pd.DataFrame, descriptors: pd.DataFrame, permutation: pd.DataFrame
) -> dict[str, float]:
    values: dict[str, float] = {}
    for row in shares.itertuples():
        values[f"task_{row.design}_{row.response}"] = float(row.task_pct)
        values[f"protocol_{row.design}_{row.response}"] = float(row.protocol_pct)
        values[f"residual_{row.design}_{row.response}"] = float(row.residual_pct)
        values[f"r2_full_{row.design}_{row.response}"] = float(row.r2_full)
    for row in split.itertuples():
        values[f"{row.protocol}_{row.design}_{row.response}"] = float(row.share_pct)
    for (design, response), group in split.groupby(["design", "response"]):
        values[f"split_sum_{design}_{response}"] = float(group["share_pct"].sum())
    for row in permutation.itertuples():
        values[f"permutation_p_{row.design}_{row.response}"] = float(row.p_value)
        values[f"permutation_null_{row.design}_{row.response}"] = float(row.null_mean_pct)
    for row in descriptors.itertuples():
        values[f"descriptor_{row.descriptor}_{row.design}"] = float(row.protocol_pct)
        values[f"descriptor_task_{row.descriptor}_{row.design}"] = float(row.task_pct)
    return values


def _check_assertions(config: dict, tables: tuple[pd.DataFrame, ...]) -> None:
    shares, split, _, descriptors, permutation = tables
    values = _assertion_values(shares, split, descriptors, permutation)
    for key, bounds in config["assertions"].items():
        if key not in values:
            known = ", ".join(sorted(values)[:8])
            raise KeyError(
                f"assertion '{key}' has no matching derived value (examples: {known}, ...)"
            )
        value = values[key]
        low, high = (float(bound) for bound in bounds)
        if not low <= value <= high:
            raise ValueError(
                f"assertion '{key}' failed: {value:.4f} outside [{low}, {high}]. Re-run derive_source_data.py, sanity-check the change, then widen the bound."
            )


def _bar_style(config: dict, row: dict, series: dict) -> tuple[str, float]:
    """Colour by response axis, opacity by row kind."""
    style = config["plot"]["panel_a"]
    alphas = style.get("alphas", {})
    colour = (
        series["color"]
        if style.get("color_by", "series") == "series"
        else row.get("color", series["color"])
    )
    if row["kind"] == "child":
        return (colour, float(alphas.get("child", 0.6)))
    if row["block"] == "Residual":
        return (colour, float(alphas.get("residual", 0.3)))
    return (colour, float(alphas.get("block", 1.0)))


def _plot_shares(axis, config: dict, shares: pd.DataFrame, split: pd.DataFrame) -> list[float]:
    style = config["plot"]["panel_a"]
    design = config["plot"]["design"]
    share_map = _share_map(shares, design)
    split_map = _split_map(split, design)
    plan = _plan(config)
    rows = _positions(config, plan)
    offset_step = float(style["bar_offset"])
    for index, series in enumerate(style["series"]):
        key = series["key"]
        offset = offset_step if index == 0 else -offset_step
        for row, y in zip(plan, rows):
            value = (split_map if row["kind"] == "child" else share_map).get((key, row["block"]))
            if value is None:
                raise KeyError(
                    f"'{row['block']}' missing for response '{key}' in design '{design}'"
                )
            colour, alpha = _bar_style(config, row, series)
            edge = style["edgecolor"]
            linewidth = float(style["edgewidth"])
            if row["highlight"]:
                edge = style["highlight"]["edgecolor"]
                linewidth = float(style["highlight"]["edgewidth"])
            axis.barh(
                y + offset,
                value,
                height=row["height"],
                color=colour,
                alpha=alpha,
                edgecolor=edge,
                linewidth=linewidth,
                zorder=3,
            )
    axis.set_yticks(rows)
    axis.set_yticklabels([row["label"] for row in plan])
    for label, row in zip(axis.get_yticklabels(), plan):
        label.set_fontsize(row["label_fontsize"])
        label.set_color(row["label_color"])
        label.set_style(row["label_style"])
        if row["highlight"]:
            label.set_fontweight("bold")
        label.set_verticalalignment("center")
    axis.tick_params(axis="y", length=0, pad=float(style["tick_labels"]["pad"]))
    axis.tick_params(axis="x", labelsize=float(style["tick_labels"]["fontsize"]) - 0.8)
    axis.set_ylim(min(rows) - 0.58, max(rows) + 0.48)
    axis.set_xlim(*[float(limit) for limit in style["xlim"]])
    axis.set_xticks([float(tick) for tick in style["xticks"]])
    axis.set_xlabel(
        style["xlabel"],
        labelpad=float(style["xlabel_pad"]),
        fontsize=float(style["tick_labels"]["fontsize"]),
    )
    grid = style["grid"]
    axis.grid(
        axis="x",
        color=grid["color"],
        linewidth=float(grid["linewidth"]),
        alpha=float(grid["alpha"]),
        zorder=0,
    )
    axis.set_axisbelow(True)
    for side in ("top", "right", "left"):
        axis.spines[side].set_visible(False)
    values = style["values"]
    pad = float(values["pad"])
    for index, series in enumerate(style["series"]):
        key = series["key"]
        offset = offset_step if index == 0 else -offset_step
        for row, y in zip(plan, rows):
            value = (split_map if row["kind"] == "child" else share_map).get((key, row["block"]))
            if value is None or value < 0.05:
                continue
            text = axis.text(
                value + pad,
                y + offset,
                values["format"].format(value),
                ha="left",
                va="center",
                fontsize=row["value_fontsize"],
                color=values["color"],
                zorder=4,
            )
            text.set_gid(f"value_{key}_{_slug(row['block'])}")
    return rows


def _add_series_key(axis, config: dict) -> None:
    style = config["plot"]["panel_a"]
    legend = config["legend"]
    handles = [
        plt.Rectangle(
            (0, 0),
            1,
            1,
            facecolor=series["color"],
            alpha=1.0,
            edgecolor=style["edgecolor"],
            linewidth=0.8,
        )
        for series in style["series"]
    ]
    axis.legend(
        handles,
        [series["label"] for series in style["series"]],
        loc=legend["loc"],
        bbox_to_anchor=tuple(float(value) for value in legend["anchor"]),
        fontsize=float(legend["fontsize"]),
        frameon=bool(legend["frameon"]),
        labelspacing=float(legend["labelspacing"]),
        handletextpad=float(legend["handletextpad"]),
        handlelength=float(legend["handlelength"]),
        borderaxespad=float(legend["borderaxespad"]),
    )


def _plot_direction(axis, config: dict, effects: pd.DataFrame) -> None:
    style = config["plot"]["panel_b"]
    labels = config["plot"]["panel_a"]["protocol_split"]["labels"]
    x_column = style["x"]
    y_column = style["y"]
    x = effects[x_column].to_numpy(dtype=float)
    y = effects[y_column].to_numpy(dtype=float)
    x_low = x - np.log(effects["ratio_rx_low"].to_numpy(dtype=float))
    x_high = np.log(effects["ratio_rx_high"].to_numpy(dtype=float)) - x
    y_low = y - np.log(effects["ratio_ry_low"].to_numpy(dtype=float))
    y_high = np.log(effects["ratio_ry_high"].to_numpy(dtype=float)) - y
    axis.plot(
        [float(style["xlim"][0]), float(style["xlim"][1])],
        [float(style["xlim"][0]), float(style["xlim"][1])],
        color=style["diagonal_color"],
        linewidth=float(style["diagonal_linewidth"]),
        linestyle=style["diagonal_style"],
        zorder=1,
    )
    axis.text(
        float(style["diagonal_label_xy"][0]),
        float(style["diagonal_label_xy"][1]),
        style["diagonal_label"],
        fontsize=float(style["zone_fontsize"]),
        color=style["zone_color"],
        rotation=45,
        rotation_mode="anchor",
        ha="center",
        va="bottom",
        bbox={
            "boxstyle": "square,pad=0.5",
            "facecolor": "white",
            "alpha": 0.88,
            "edgecolor": "none",
        },
        zorder=2,
    )
    axis.errorbar(
        x,
        y,
        xerr=np.vstack([x_low, x_high]),
        yerr=np.vstack([y_low, y_high]),
        fmt="o",
        markersize=float(np.sqrt(style["marker_size"])) * 1.15,
        markerfacecolor=style["marker_color"],
        markeredgecolor=style["marker_edge"],
        markeredgewidth=float(style["marker_edgewidth"]),
        ecolor=style["ci_color"],
        elinewidth=float(style["ci_linewidth"]),
        capsize=float(style["ci_capsize"]),
        zorder=3,
    )
    offsets = style["label_offsets"]
    label_box = style.get("label_bbox")
    bbox = (
        {
            "boxstyle": f"square,pad={float(label_box['pad'])}",
            "facecolor": label_box["facecolor"],
            "alpha": float(label_box["alpha"]),
            "edgecolor": "none",
        }
        if label_box
        else None
    )
    leader = style.get("label_leader")
    leader_protocols = set(leader["protocols"]) if leader else set()
    for row in effects.itertuples():
        dx, dy, ha = offsets[row.protocol]
        arrow = None
        if row.protocol in leader_protocols:
            arrow = {
                "arrowstyle": "-",
                "color": leader["color"],
                "linewidth": float(leader["linewidth"]),
                "shrinkA": 1.0,
                "shrinkB": 4.0,
            }
        axis.annotate(
            labels[row.protocol],
            (float(getattr(row, x_column)), float(getattr(row, y_column))),
            xytext=(float(dx), float(dy)),
            textcoords="offset points",
            fontsize=float(style["label_fontsize"]),
            color=style["label_color"],
            ha=ha,
            va="center",
            zorder=4,
            bbox=bbox,
            arrowprops=arrow,
        )
    for zone in style["zones"]:
        axis.text(
            float(zone["xy"][0]),
            float(zone["xy"][1]),
            zone["text"],
            fontsize=float(style["zone_fontsize"]),
            color=style["zone_color"],
            ha=zone["ha"],
            va="center",
        )
    axis.set_xlim(*[float(limit) for limit in style["xlim"]])
    axis.set_ylim(*[float(limit) for limit in style["ylim"]])
    axis.set_xticks([float(tick) for tick in style["xticks"]])
    axis.set_yticks([float(tick) for tick in style["yticks"]])
    axis.set_xlabel(style["xlabel"], fontsize=float(style["axis_labels"]["fontsize"]), labelpad=3.0)
    axis.set_ylabel(style["ylabel"], fontsize=float(style["axis_labels"]["fontsize"]), labelpad=4.0)
    axis.tick_params(axis="both", labelsize=float(style["tick_labels"]["fontsize"]))
    axis.grid(color=config["plot"]["panel_a"]["grid"]["color"], linewidth=0.5, alpha=0.9, zorder=0)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)


def _axes(figure, layout: dict, key: str):
    box = layout[key]
    return figure.add_axes(
        [
            float(box["left"]),
            float(box["bottom"]),
            float(box["right"]) - float(box["left"]),
            float(box["top"]) - float(box["bottom"]),
        ]
    )


def _panel_label(axis, config: dict, key: str) -> None:
    style = config["panel_labels"]
    settings = style[key]
    axis.text(
        float(settings["dx"]),
        float(style["a"]["dy"]),
        settings["text"],
        transform=axis.transAxes,
        fontsize=float(style["fontsize"]),
        fontweight=style["weight"],
        ha="left",
        va="bottom",
    )


def build_figure(config: dict) -> plt.Figure:
    tables = _load_tables(config)
    _check_assertions(config, tables)
    shares, split, effects = (tables[0], tables[1], tables[2])
    width = float(config["canvas"]["width_mm"]) / MM_PER_INCH
    height = float(config["canvas"]["height_mm"]) / MM_PER_INCH
    figure = plt.figure(figsize=(width, height))
    layout = config["layout"]
    axis_a = _axes(figure, layout, "panel_a")
    _plot_shares(axis_a, config, shares, split)
    _add_series_key(axis_a, config)
    _panel_label(axis_a, config, "a")
    axis_b = _axes(figure, layout, "panel_b")
    _plot_direction(axis_b, config, effects)
    _panel_label(axis_b, config, "b")
    return figure


def render(output: Path | None = None, *, dpi: int = 600, config_path: Path | None = None) -> Path:
    config = load_config(config_path)
    _configure_style(config)
    figure = build_figure(config)
    target = Path(output) if output else config["_root"] / "reproduced" / "Figure_S19.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(target, dpi=dpi, facecolor=config["canvas"].get("facecolor", "white"))
    plt.close(figure)
    _report_canvas(target)
    return target


def _report_canvas(path: Path) -> None:
    with Image.open(path) as image:
        width_px, height_px = image.size
        image_dpi = image.info.get("dpi", (600, 600))[0] or 600
    print(
        f"{path.name}: {width_px} x {height_px} px -> {width_px / image_dpi * MM_PER_INCH:.1f} x {height_px / image_dpi * MM_PER_INCH:.1f} mm"
    )
