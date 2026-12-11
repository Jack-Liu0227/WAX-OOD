"""Reproduce finalized Figure 6 confidence-tier discrimination panels."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.colors import TwoSlopeNorm
from PIL import Image

FIGURE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = FIGURE_DIR / "Figure_6.yaml"


def load_config(path: Path = DEFAULT_CONFIG) -> dict:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("figure_id") != FIGURE_ID:
        raise ValueError(f"invalid {FIGURE_ID} config: {path}")
    return config


def configure(config: dict) -> None:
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
            "axes.labelsize": float(font["axis_label_size"]),
            "xtick.labelsize": float(font["tick_size"]),
            "ytick.labelsize": float(font["tick_size"]),
            "legend.fontsize": float(font["legend_size"]),
            "axes.titlesize": float(font["title_size"]),
            "legend.title_fontsize": float(font["legend_title_size"]),
        }
    )


def load_panel(
    figure_id: str,
    panel: str,
    *,
    required: tuple[str, ...],
    finite: tuple[str, ...] = (),
    expected_rows: int | None = None,
) -> np.ndarray:
    path = FIGURE_DIR / "source_data" / f"{figure_id}{panel}.csv"
    frame = __import__("pandas").read_csv(path, encoding="utf-8-sig")
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"{path} missing columns: {missing}")
    if expected_rows is not None and len(frame) != expected_rows:
        raise ValueError(f"{path} has {len(frame)} rows; expected {expected_rows}")
    for column in finite:
        if not np.isfinite(frame[column].to_numpy(dtype=float)).all():
            raise ValueError(f"{path} contains non-finite values in {column}")
    return frame


def create_axes(config: dict) -> tuple[plt.Figure, dict[str, plt.Axes]]:
    canvas, layout = config["canvas"], config["layout"]
    figure = plt.figure(
        figsize=(canvas["width_mm"] / 25.4, canvas["height_mm"] / 25.4), facecolor="white"
    )
    grid = figure.add_gridspec(
        layout["rows"],
        layout["columns"],
        left=layout["left"],
        right=layout["right"],
        bottom=layout["bottom"],
        top=layout["top"],
        wspace=layout.get("wspace", 0.2),
        hspace=layout.get("hspace", 0.2),
        width_ratios=layout.get("width_ratios"),
        height_ratios=layout.get("height_ratios"),
    )
    axes: dict[str, plt.Axes] = {}
    for name, panel in config["panels"].items():
        row, column = panel["grid_position"]
        row_span, column_span = panel.get("grid_span", (1, 1))
        axes[name] = figure.add_subplot(
            grid[row : row + row_span, column : column + column_span]
        )
    return figure, axes


def apply_labels(axes: dict[str, plt.Axes], config: dict) -> None:
    for name, panel in config["panels"].items():
        label = panel.get("label", {})
        axes[name].text(
            label.get("x", -0.13),
            label.get("y", 1.04),
            label.get("text", name),
            transform=axes[name].transAxes,
            fontsize=label.get("fontsize", config["font"]["panel_label_size"]),
            fontweight=label.get("fontweight", "bold"),
            clip_on=False,
        )


def save_png(figure: plt.Figure, output: Path, dpi: int) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.stem}.tmp.png")
    figure.savefig(temporary, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    with Image.open(temporary) as image:
        image.verify()
    temporary.replace(output)
    return output


FIGURE_ID = "Figure_6"
METHOD_ORDER = (
    "Traditional-best",
    "BERT-best",
    "LLM-Prop",
    "TabPFN Numeric",
    "TabPFN Text",
    "GPT-5.4",
)
METHOD_COLORS = {
    "Traditional-best": "#1F77B4",
    "BERT-best": "#D55E00",
    "LLM-Prop": "#009E73",
    "TabPFN Numeric": "#CC79A7",
    "TabPFN Text": "#56B4E9",
    "GPT-5.4": "#111111",
    "GPT-5.5": "#111111",
}
TIER_ORDER = ("High", "Medium", "Low")
PROTOCOL_ORDER = (
    "RandomCV",
    "LOCO",
    "Extrapolation",
    "SparseXsingle",
    "SparseXcluster",
    "SparseYsingle",
    "SparseYcluster",
)

def get_method_order(frame: pd.DataFrame) -> tuple[str, ...]:
    gpt_name = "GPT-5.5" if "GPT-5.5" in frame["display_method"].values else "GPT-5.4"
    return (
        "Traditional-best",
        "BERT-best",
        "LLM-Prop",
        "TabPFN Numeric",
        "TabPFN Text",
        gpt_name,
    )

def _plot_tier_curves(axis: plt.Axes, config: dict) -> None:
    frame = load_panel(
        FIGURE_ID,
        "a",
        required=(
            "display_method",
            "confidence_tier",
            "normalized_mae_mean",
            "bootstrap_ci95_low",
            "bootstrap_ci95_high",
        ),
        finite=("normalized_mae_mean", "bootstrap_ci95_low", "bootstrap_ci95_high"),
        expected_rows=18,
    )
    method_order = get_method_order(frame)
    if set(frame["display_method"]) != set(method_order):
        raise ValueError("Figure 6a methods do not match the plotting contract")
    style_cfg = config.get("style", {})
    color_map = style_cfg.get("method_colors", METHOD_COLORS)
    marker_map = style_cfg.get("method_markers", {})
    tier_style = style_cfg.get("tier_curve", {})
    lw = float(tier_style.get("linewidth", 1.35))
    ms = float(tier_style.get("markersize", 3.6))
    ci_alpha = float(tier_style.get("ci_alpha", 0.12))
    ref_color = tier_style.get("ref_line_color", "#888888")
    grid_color = tier_style.get("grid_color", "#F0F0F0")
    ylim = tier_style.get("ylim", [0.45, 1.82])
    leg_loc = tier_style.get("legend_loc", "upper left")
    leg_bbox = tier_style.get("legend_bbox", [0.02, 0.98])
    leg_ncol = int(tier_style.get("legend_ncol", 2))

    x = np.arange(len(TIER_ORDER))
    axis.set_facecolor(style_cfg.get("panel_facecolor", "#F8F9FA"))
    for method in method_order:
        rows = frame[frame["display_method"].eq(method)].copy()
        rows["confidence_tier"] = pd.Categorical(
            rows["confidence_tier"],
            categories=TIER_ORDER,
            ordered=True,
        )
        rows = rows.sort_values("confidence_tier")
        mean = rows["normalized_mae_mean"].to_numpy(dtype=float)
        low = rows["bootstrap_ci95_low"].to_numpy(dtype=float)
        high = rows["bootstrap_ci95_high"].to_numpy(dtype=float)
        color = color_map.get(method, "#333333")
        marker = marker_map.get(method, "o")
        is_gpt = method.startswith("GPT-")
        axis.fill_between(x, low, high, color=color, alpha=ci_alpha * (0.8 if is_gpt else 1.0), zorder=2)
        axis.plot(
            x,
            mean,
            marker=marker,
            markersize=ms * (1.2 if is_gpt else 1.0),
            lw=lw * (1.3 if is_gpt else 1.0),
            color=color,
            label=method,
            zorder=5 if is_gpt else 3,
        )
    axis.axhline(1.0, color=ref_color, ls="--", lw=0.7)
    axis.set_xticks(x, TIER_ORDER)
    axis.set_ylabel("Normalized MAE", fontweight="bold")
    axis.set_ylim(*ylim)
    axis.set_title("Confidence-tier error discrimination", pad=7, fontweight="bold")
    axis.grid(axis="y", color=grid_color, lw=0.5)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.spines["left"].set_linewidth(0.6)
    axis.spines["bottom"].set_linewidth(0.6)
    axis.spines["left"].set_color("#333333")
    axis.spines["bottom"].set_color("#333333")
    axis.tick_params(direction="out", length=2.5, width=0.6, color="#333333")
    plt.setp(axis.get_xticklabels(), fontweight="bold")
    plt.setp(axis.get_yticklabels(), fontweight="bold")
    leg = axis.legend(
        loc=leg_loc,
        bbox_to_anchor=leg_bbox,
        ncol=leg_ncol,
        columnspacing=0.7,
        handlelength=1.2,
        fontsize=float(mpl.rcParams["legend.fontsize"]),
        frameon=False,
    )
    for t in leg.get_texts():
        t.set_fontweight("bold")


def _heatmap(
    axis: plt.Axes,
    figure: plt.Figure,
    *,
    panel: str,
    value_column: str,
    valid_column: str,
    total_column: str,
    title: str,
    limit: float,
    annotation_fontsize: float,
    config: dict,
) -> None:
    frame = load_panel(
        FIGURE_ID,
        panel,
        required=("display_method", "protocol", value_column, valid_column, total_column),
        finite=(value_column, valid_column, total_column),
        expected_rows=42,
    )
    method_order = get_method_order(frame)
    if set(frame["display_method"]) != set(method_order):
        raise ValueError(f"Figure 6{panel} methods do not match the plotting contract")
    if set(frame["protocol"]) != set(PROTOCOL_ORDER):
        raise ValueError(f"Figure 6{panel} protocols do not match the plotting contract")
    hm_cfg = config.get("style", {}).get("heatmap", {})
    from matplotlib.colors import LinearSegmentedColormap
    if panel == "c":
        colors = hm_cfg.get(
            "colors_c",
            ["#E4AB76", "#F5F2EB", "#8BB8CB", "#437F97", "#1E3D59"],
        )
        colormap = LinearSegmentedColormap.from_list("spearman_palette", colors)
        norm = TwoSlopeNorm(vmin=-0.10, vcenter=0.0, vmax=0.55)
    else:
        colors = hm_cfg.get(
            "colors_b",
            ["#C25946", "#E4AB76", "#F5F2EB", "#8BB8CB", "#437F97", "#1E3D59"],
        )
        colormap = LinearSegmentedColormap.from_list("diff_palette", colors)
        norm = TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)

    values = (
        frame.pivot(index="display_method", columns="protocol", values=value_column)
        .reindex(index=method_order, columns=PROTOCOL_ORDER)
        .to_numpy(dtype=float)
    )
    valid = (
        frame.pivot(index="display_method", columns="protocol", values=valid_column)
        .reindex(index=method_order, columns=PROTOCOL_ORDER)
        .to_numpy(dtype=int)
    )
    total = (
        frame.pivot(index="display_method", columns="protocol", values=total_column)
        .reindex(index=method_order, columns=PROTOCOL_ORDER)
        .to_numpy(dtype=int)
    )
    # Append Overall Protocol Mean column
    col_mean = values.mean(axis=1, keepdims=True)
    valid_sum = valid.sum(axis=1, keepdims=True)
    total_sum = total.sum(axis=1, keepdims=True)
    ext_values = np.hstack([values, col_mean])
    ext_valid = np.hstack([valid, valid_sum])
    ext_total = np.hstack([total, total_sum])
    ext_labels = list(PROTOCOL_ORDER) + ["Mean"]

    image = axis.imshow(
        ext_values,
        cmap=colormap,
        norm=norm,
        aspect="auto",
        interpolation="nearest",
    )
    for row in range(ext_values.shape[0]):
        for column in range(ext_values.shape[1]):
            value = ext_values[row, column]
            if panel == "c":
                color = "white" if value >= 0.25 else "#111111"
            else:
                color = "white" if (value >= 0.65 or value <= -0.50) else "#111111"
            is_summary = (column == len(PROTOCOL_ORDER))
            axis.text(
                column,
                row - 0.12,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=annotation_fontsize * (1.05 if is_summary else 1.0),
                fontweight="bold",
                color=color,
            )
            axis.text(
                column,
                row + 0.19,
                f"{ext_valid[row, column]}/{ext_total[row, column]}",
                ha="center",
                va="center",
                fontsize=annotation_fontsize * 0.78,
                fontweight="bold",
                color=color,
                alpha=0.9,
            )
    axis.set_xticks(range(len(ext_labels)))
    axis.set_xticklabels(ext_labels, rotation=42, ha="right", fontweight="bold")
    axis.set_yticks(range(len(method_order)))
    axis.set_yticklabels(method_order, fontweight="bold")
    axis.set_title(title, pad=7, fontweight="bold")
    axis.set_xticks(np.arange(-0.5, len(ext_labels), 1), minor=True)
    axis.set_yticks(np.arange(-0.5, len(method_order), 1), minor=True)
    cell_border_color = hm_cfg.get("cell_border_color", "white")
    cell_border_width = float(hm_cfg.get("cell_border_width", 0.8))
    axis.grid(which="minor", color=cell_border_color, linewidth=cell_border_width)
    axis.tick_params(which="minor", bottom=False, left=False)
    # Distinct separator before Mean column
    axis.axvline(len(PROTOCOL_ORDER) - 0.5, color="white", linewidth=2.2, zorder=4)
    for spine in axis.spines.values():
        spine.set_visible(False)
    cb_frac = float(hm_cfg.get("colorbar_fraction", 0.040))
    cb_pad = float(hm_cfg.get("colorbar_pad", 0.020))
    colorbar = figure.colorbar(image, ax=axis, fraction=cb_frac, pad=cb_pad)
    colorbar.ax.tick_params(labelsize=float(mpl.rcParams["ytick.labelsize"]), length=2, width=0.5)
    plt.setp(colorbar.ax.get_yticklabels(), fontweight="bold")
    colorbar.outline.set_linewidth(0.5)
    colorbar.outline.set_edgecolor("#777777")


def build_figure(config: dict | None = None) -> plt.Figure:
    config = config or load_config()
    configure(config)
    figure, axes_map = create_axes(config)
    panel_a = axes_map["a"]
    panel_b = axes_map["b"]
    panel_c = axes_map["c"]
    _plot_tier_curves(panel_a, config)
    _heatmap(
        panel_b,
        figure,
        panel="b",
        value_column="discrimination_mean",
        valid_column="discrimination_valid_count",
        total_column="discrimination_total_count",
        title="Low-tier minus high-tier normalized MAE",
        limit=1.75,
        annotation_fontsize=float(config["font"]["annotation_size"]),
        config=config,
    )
    _heatmap(
        panel_c,
        figure,
        panel="c",
        value_column="tier_spearman_mean",
        valid_column="tier_spearman_valid_count",
        total_column="tier_spearman_total_count",
        title="Mean Spearman tier-risk-error correlation",
        limit=0.55,
        annotation_fontsize=float(config["font"]["annotation_size"]) * 1.15,
        config=config,
    )
    apply_labels(axes_map, config)
    return figure


def render(output: Path | None = None, *, dpi: int = 600, config_path: Path | None = None) -> Path:
    path = (output or FIGURE_DIR / "reproduced" / f"{FIGURE_ID}.png").resolve()
    config = load_config(config_path or DEFAULT_CONFIG)
    return save_png(build_figure(config), path, dpi=dpi)


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    print(render(args.output, dpi=args.dpi, config_path=args.config))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
