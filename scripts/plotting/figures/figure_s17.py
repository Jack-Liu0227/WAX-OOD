from __future__ import annotations

import re
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import yaml
from PIL import Image

matplotlib.use("Agg")
BUNDLE = Path(__file__).resolve().parent
DEFAULT_CONFIG = BUNDLE / "Figure_S17.yaml"
DATA = BUNDLE / "source_data"
DECOMPOSITION = DATA / "Figure_S17_decomposition.csv"
DIRECT = DATA / "Figure_S17_direct.csv"
PROTOCOL_SPLIT = DATA / "Figure_S17_protocol_split.csv"
NATURE_MAX_WIDTH_MM = 183.0
MM_PER_INCH = 25.4
REQUIRED_SECTIONS = ("canvas", "font", "derivation", "plot", "layout", "legend", "assertions")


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


def _load_tables(config: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    root = config["_root"]
    decomposition = pd.read_csv(_data_path(DECOMPOSITION, root))
    direct = pd.read_csv(_data_path(DIRECT, root))
    split = pd.read_csv(_data_path(PROTOCOL_SPLIT, root))
    return (decomposition, direct, split)


def _shares(decomposition: pd.DataFrame) -> dict[tuple[str, str], float]:
    return {(row.scope, row.block): float(row.share_pct) for row in decomposition.itertuples()}


def _split_shares(split: pd.DataFrame) -> dict[tuple[str, str], float]:
    return {(row.scope, row.protocol): float(row.share_pct) for row in split.itertuples()}


def _plan(config: dict) -> list[dict]:
    """Top-to-bottom row plan: the eight blocks, with the protocol children
    inserted directly beneath the protocol bar so the parent-child relation is
    read off the geometry rather than off the colour."""
    style = config["plot"]
    split_style = style.get("protocol_split") or {}
    ticks = style["tick_labels"]
    values = style["values"]
    children = []
    if split_style.get("enabled"):
        for name in split_style["order"]:
            children.append(
                {
                    "kind": "child",
                    "block": name,
                    "label": f"{split_style['indent']}{split_style['labels'][name]}",
                    "color": split_style["color"],
                    "scopes": list(split_style.get("scopes") or []),
                    "height": float(split_style["bar_height"]),
                    "label_style": split_style.get("label_style", "normal"),
                    "label_fontsize": float(split_style["label_fontsize"]),
                    "value_fontsize": float(split_style["value_fontsize"]),
                    "highlight": False,
                }
            )
    plan = []
    for block in style["order"]:
        plan.append(
            {
                "kind": "block",
                "block": block,
                "label": style["segments"][block]["label"],
                "color": style["segments"][block]["color"],
                "height": float(style["bar_height"]),
                "label_style": "normal",
                "label_fontsize": float(ticks["fontsize"]),
                "value_fontsize": float(values["fontsize"]),
                "highlight": block == style["highlight"]["block"],
            }
        )
        if block == split_style.get("parent"):
            plan.extend(children)
    return plan


def _positions(config: dict, plan: list[dict]) -> list[float]:
    """Row centres, top to bottom, with a small extra gap after a child group so
    the protocol split reads as one group instead of as nine sibling rows."""
    gap = float((config["plot"].get("protocol_split") or {}).get("group_gap") or 0.0)
    positions: list[float] = []
    y = 0.0
    for index, row in enumerate(plan):
        positions.append(y)
        y -= 1.0
        following = plan[index + 1] if index + 1 < len(plan) else None
        if gap and row["kind"] == "child" and (following is None or following["kind"] != "child"):
            y -= gap
    return positions


def _slug(name: str) -> str:
    return re.sub("[^a-z0-9]+", "_", name.lower()).strip("_")


def _check_assertions(
    config: dict, decomposition: pd.DataFrame, direct: pd.DataFrame, split: pd.DataFrame
) -> None:
    shares = _shares(decomposition)
    split_shares = _split_shares(split)
    metrics = {(row.scope, row.metric): float(row.value) for row in direct.itertuples()}
    blocks = {_slug(block["name"]): block["name"] for block in config["derivation"]["blocks"]}
    blocks["residual"] = "Residual"
    protocols = {row.protocol for row in split.itertuples()}
    for key, bounds in config["assertions"].items():
        if key.startswith("direct_"):
            scope = key[len("direct_") :]
            value = metrics.get((scope, "protocol_direct"))
        elif key.startswith("protocol_split_sum_"):
            scope = key[len("protocol_split_sum_") :]
            value = split.loc[split["scope"] == scope, "share_pct"].sum()
        else:
            block_slug, _, scope = key.rpartition("_")
            if block_slug in protocols:
                value = split_shares.get((scope, block_slug))
            else:
                block = blocks.get(block_slug)
                if block is None:
                    raise KeyError(f"assertion '{key}' does not name a known block")
                value = shares.get((scope, block))
        if value is None:
            raise KeyError(f"assertion '{key}' has no matching derived value")
        low, high = (float(bound) for bound in bounds)
        if not low <= value <= high:
            raise ValueError(
                f"assertion '{key}' failed: {value:.4f} outside [{low}, {high}]. Re-run derive_source_data.py, sanity-check the change, then widen the bound."
            )


def _plot_blocks(axis, config: dict, decomposition: pd.DataFrame, split: pd.DataFrame) -> None:
    style = config["plot"]
    shares = _shares(decomposition)
    split_shares = _split_shares(split)
    plan = _plan(config)
    rows = _positions(config, plan)
    first_scope = style["series"][0]["key"]
    for series in style["series"]:
        scope = series["key"]
        offset = float(style["bar_offset"]) if scope == first_scope else -float(style["bar_offset"])
        for row, y in zip(plan, rows):
            if row["kind"] == "child":
                if scope not in row["scopes"]:
                    continue
                value = split_shares.get((scope, row["block"]))
                if value is None:
                    continue
            else:
                value = shares.get((scope, row["block"]))
                if value is None:
                    raise KeyError(f"block '{row['block']}' missing for scope '{scope}'")
            edge = style["edgecolor"]
            linewidth = float(style["edgewidth"])
            if row["highlight"] and scope == first_scope:
                edge = style["highlight"]["edgecolor"]
                linewidth = float(style["highlight"]["edgewidth"])
            axis.barh(
                y + offset,
                value,
                height=row["height"],
                color=row["color"],
                alpha=float(series["alpha"]),
                edgecolor=edge,
                linewidth=linewidth,
                zorder=3,
            )
    axis.set_yticks(rows)
    axis.set_yticklabels([row["label"] for row in plan])
    for label, row in zip(axis.get_yticklabels(), plan):
        label.set_fontsize(row["label_fontsize"])
        if row["highlight"]:
            label.set_fontweight("bold")
        if row["kind"] == "child":
            label.set_color(style["protocol_split"]["label_color"])
            label.set_style(row["label_style"])
        label.set_verticalalignment("center")
    axis.tick_params(axis="y", length=0, pad=float(style["tick_labels"]["pad"]))
    axis.tick_params(axis="x", labelsize=float(style["tick_labels"]["fontsize"]) - 0.5)
    axis.set_ylim(min(rows) - 0.55, max(rows) + 0.45)
    axis.set_xlim(*[float(limit) for limit in style["xlim"]])
    axis.set_xticks([float(tick) for tick in style["xticks"]])
    axis.set_xlabel(style["xlabel"], labelpad=float(style["xlabel_pad"]))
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


def _place_values(
    axis, config: dict, decomposition: pd.DataFrame, direct: pd.DataFrame, split: pd.DataFrame
) -> None:
    """Print every share at the end of its bar; also place the 'direct' callout."""
    style = config["plot"]
    values = style["values"]
    shares = _shares(decomposition)
    split_shares = _split_shares(split)
    plan = _plan(config)
    rows = _positions(config, plan)
    first_scope = style["series"][0]["key"]
    pad = float(values["pad"])
    ends: dict[tuple[str, str], tuple[float, float]] = {}
    for series in style["series"]:
        scope = series["key"]
        offset = float(style["bar_offset"]) if scope == first_scope else -float(style["bar_offset"])
        muted = scope != first_scope
        for row, y in zip(plan, rows):
            if row["kind"] == "child" and scope not in row["scopes"]:
                continue
            value = (split_shares if row["kind"] == "child" else shares).get((scope, row["block"]))
            if value is None or value < 0.05:
                continue
            text = axis.text(
                value + pad,
                y + offset,
                values["format"].format(value),
                ha="left",
                va="center",
                fontsize=row["value_fontsize"],
                color=values["muted_color"] if muted else values["color"],
                zorder=4,
            )
            ends[scope, row["block"]] = (value, y + offset)
            text.set_gid(f"value_{scope}_{_slug(row['block'])}")
    callout = config.get("annotations", {}).get("protocol_direct")
    if callout:
        scope = callout["scope"]
        block = callout["block"]
        key = (scope, block)
        if key not in ends:
            raise KeyError(f"callout target '{block}' in scope '{scope}' has no drawn bar")
        value, y = ends[key]
        label = axis.text(
            value + float(callout["dx"]),
            y,
            callout["template"].format(value=_metric(direct, scope, "protocol_direct_pct")),
            ha=callout.get("ha", "left"),
            va="center",
            fontsize=float(callout["fontsize"]),
            color=callout["color"],
            zorder=4,
        )
        label.set_gid("protocol_direct")


def _metric(direct: pd.DataFrame, scope: str, metric: str) -> float:
    row = direct[(direct["scope"] == scope) & (direct["metric"] == metric)]
    if row.empty:
        raise KeyError(f"metric '{metric}' missing for scope '{scope}'")
    return float(row["value"].iloc[0])


def _add_series_key(axis, config: dict) -> None:
    style = config["plot"]
    legend = config["legend"]
    handles = [
        plt.Rectangle(
            (0, 0),
            1,
            1,
            facecolor=legend["swatch_color"],
            alpha=float(series["alpha"]),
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


def build_figure(config: dict) -> plt.Figure:
    decomposition, direct, split = _load_tables(config)
    _check_assertions(config, decomposition, direct, split)
    width = float(config["canvas"]["width_mm"]) / MM_PER_INCH
    height = float(config["canvas"]["height_mm"]) / MM_PER_INCH
    figure = plt.figure(figsize=(width, height))
    layout = config["layout"]
    axis = figure.add_axes(
        [
            float(layout["left"]),
            float(layout["bottom"]),
            float(layout["right"]) - float(layout["left"]),
            float(layout["top"]) - float(layout["bottom"]),
        ]
    )
    _plot_blocks(axis, config, decomposition, split)
    figure.canvas.draw()
    _place_values(axis, config, decomposition, direct, split)
    _add_series_key(axis, config)
    return figure


def render(output: Path | None = None, *, dpi: int = 600, config_path: Path | None = None) -> Path:
    config = load_config(config_path)
    _configure_style(config)
    figure = build_figure(config)
    target = Path(output) if output else config["_root"] / "reproduced" / "Figure_S17.png"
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
