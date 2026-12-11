"""Reproduce finalized Figure 7 training-size OOD overview panels."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from PIL import Image

FIGURE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = FIGURE_DIR / "Figure_7.yaml"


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
        figsize=(canvas["width_mm"] / 25.4, canvas["height_mm"] / 25.4),
        facecolor=canvas.get("facecolor", "white"),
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
    return figure, {
        name: figure.add_subplot(grid[p["grid_position"][0], p["grid_position"][1]])
        for name, p in config["panels"].items()
    }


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
    figure.savefig(temporary, dpi=dpi, bbox_inches="tight", facecolor=figure.get_facecolor())
    plt.close(figure)
    with Image.open(temporary) as image:
        image.verify()
    temporary.replace(output)
    return output


FIGURE_ID = "Figure_7"
METHOD_ORDER = (
    "Traditional-best",
    "BERT-best",
    "LLM-Prop",
    "TabPFN Numeric",
    "TabPFN Text",
    "GPT-5.4",
)
METHOD_COLORS = {
    "Traditional-best": "#4C78A8",
    "BERT-best": "#F58518",
    "LLM-Prop": "#54A24B",
    "TabPFN Numeric": "#E45756",
    "TabPFN Text": "#756BB1",
    "GPT-5.4": "#111111",
    "GPT-5.5": "#111111",
}
METHOD_MARKERS = {
    "Traditional-best": "o",
    "BERT-best": "s",
    "LLM-Prop": "^",
    "TabPFN Numeric": "D",
    "TabPFN Text": "v",
    "GPT-5.4": "P",
    "GPT-5.5": "P",
}
PANEL_METRICS = {
    "a": "mean_degradation_ratio",
    "b": "mean_degradation_ratio",
    "c": "mean_task_normalized_nmae",
    "d": "mean_task_normalized_nmae",
}

def get_method_order(frame: pd.DataFrame) -> tuple[str, ...]:
    gpt_name = "GPT-5.5" if "GPT-5.5" in frame["source_method"].values else "GPT-5.4"
    return (
        "Traditional-best",
        "BERT-best",
        "LLM-Prop",
        "TabPFN Numeric",
        "TabPFN Text",
        gpt_name,
    )


def _plot_panel(axis: plt.Axes, panel: str, config: dict) -> list[plt.Line2D]:
    metric = PANEL_METRICS[panel]
    panel_config = config["panels"][panel]
    title_config = panel_config.get("title", {})
    axes_config = panel_config.get("axes", {})
    frame = load_panel(
        FIGURE_ID,
        panel,
        required=(
            "source_method",
            "display_method",
            "training_fraction",
            metric,
            "ci95_low",
            "ci95_high",
        ),
        finite=("training_fraction", metric, "ci95_low", "ci95_high"),
        expected_rows=30,
    )
    method_order = get_method_order(frame)
    if set(frame["source_method"]) != set(method_order):
        raise ValueError(f"Figure 7{panel} methods do not match the plotting contract")
    handles: list[plt.Line2D] = []
    series: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    curve_style = config.get("curve_style", {})
    color_map = config.get("method_colors", METHOD_COLORS)
    for method in method_order:
        rows = frame[frame["source_method"].eq(method)].sort_values("training_fraction")
        if len(rows) != 5:
            raise ValueError(f"Figure 7{panel} method {method!r} does not have five points")
        x = 100.0 * rows["training_fraction"].to_numpy(dtype=float)
        mean = rows[metric].to_numpy(dtype=float)
        low = rows["ci95_low"].to_numpy(dtype=float)
        high = rows["ci95_high"].to_numpy(dtype=float)
        if not ((low <= mean) & (mean <= high)).all():
            raise ValueError(f"Figure 7{panel} contains an invalid confidence interval")
        color = color_map.get(method, METHOD_COLORS.get(method, "#333333"))
        axis.errorbar(
            x,
            mean,
            yerr=np.vstack([mean - low, high - mean]),
            fmt="none",
            ecolor=color,
            elinewidth=float(curve_style.get("errorbar_linewidth", 0.55)),
            capsize=float(curve_style.get("capsize", 1.5)),
            capthick=float(curve_style.get("capthick", 0.55)),
            alpha=float(curve_style.get("errorbar_alpha", 0.35)),
        )
        (line,) = axis.plot(
            x,
            mean,
            color=color,
            marker=METHOD_MARKERS[method],
            markersize=float(curve_style.get("markersize", 4.2)),
            linewidth=float(curve_style.get("linewidth", 1.6)),
            alpha=0.98,
            label=str(rows["display_method"].iloc[0]),
            zorder=3,
        )
        handles.append(line)
        series.append((method, x, mean, low, high))
    axis.set_title(
        title_config.get("text", ""),
        fontsize=float(title_config.get("fontsize", config["font"]["title_size"])),
        fontweight=title_config.get("fontweight", "bold"),
        pad=float(title_config.get("pad", 5)),
    )
    xticks = axes_config.get("xticks", [0.2, 0.4, 0.6, 0.8, 1.0])
    xtick_labels = axes_config.get("xtick_labels")
    axis.set_xticks(
        [100.0 * float(value) for value in xticks],
        xtick_labels or [f"{100.0 * float(value):g}%" for value in xticks],
    )
    if axes_config.get("xlim"):
        axis.set_xlim(*(100.0 * float(value) for value in axes_config["xlim"]))
    if axes_config.get("ylim"):
        axis.set_ylim(*(float(value) for value in axes_config["ylim"]))
    xlabel = axes_config.get("xlabel", "")
    if xlabel:
        axis.set_xlabel(
            xlabel,
            fontsize=float(axes_config.get("xlabel_fontsize", config["font"]["axis_label_size"])),
            fontweight="bold",
        )
    ylabel = axes_config.get("ylabel", "")
    if ylabel:
        axis.set_ylabel(
            ylabel,
            fontsize=float(axes_config.get("ylabel_fontsize", config["font"]["axis_label_size"])),
            fontweight="bold",
        )
    axis.tick_params(
        axis="both",
        labelsize=float(axes_config.get("xtick_fontsize", config["font"]["tick_size"])),
        direction=axes_config.get("tick_direction", "out"),
        length=float(axes_config.get("tick_length", 2.5)),
        width=float(axes_config.get("tick_width", 0.6)),
        pad=float(axes_config.get("xtick_pad", 2)),
        color="#333333",
    )
    plt.setp(axis.get_xticklabels(), fontweight="bold")
    plt.setp(axis.get_yticklabels(), fontweight="bold")
    spine_width = float(axes_config.get("spine_width", 0.6))
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.spines["left"].set_linewidth(spine_width)
    axis.spines["bottom"].set_linewidth(spine_width)
    axis.spines["left"].set_color("#333333")
    axis.spines["bottom"].set_color("#333333")
    axis.grid(axis="y", color="#EDEDED", linewidth=0.5)

    inset_config = axes_config.get("inset", {})
    if inset_config.get("enabled", False):
        inset = axis.inset_axes(inset_config["bounds"], zorder=5)
        inset.set_facecolor(inset_config.get("facecolor", "#FFFFFF"))
        for method, x, mean, _, _ in series:
            inset.plot(
                x,
                mean,
                color=color_map.get(method, METHOD_COLORS.get(method, "#333333")),
                marker=METHOD_MARKERS[method],
                markersize=float(inset_config.get("markersize", 3.0)),
                linewidth=float(inset_config.get("linewidth", 1.3)),
                alpha=0.98,
            )
        inset.set_xlim(*(100.0 * float(value) for value in axes_config["xlim"]))
        inset.set_ylim(*(float(value) for value in inset_config["ylim"]))
        inset.set_xticks(
            [100.0 * float(value) for value in inset_config.get("xticks", [])],
            inset_config.get("xtick_labels"),
        )
        inset.set_yticks(inset_config.get("yticks", []))
        inset.tick_params(
            labelsize=float(inset_config.get("tick_fontsize", config["font"]["tick_size"])),
            length=2,
            width=0.5,
            pad=1,
            direction="out",
        )
        plt.setp(inset.get_xticklabels(), fontweight="bold")
        plt.setp(inset.get_yticklabels(), fontweight="bold")
        inset.grid(axis="y", color="#F2F2F2", linewidth=0.4)
        for spine in inset.spines.values():
            spine.set_color(inset_config.get("spine_color", "0.50"))
            spine.set_linewidth(float(inset_config.get("spine_width", 0.6)))
        axis.indicate_inset_zoom(inset, edgecolor="0.55", alpha=0.55, lw=0.6, ls=":")
    return handles


def build_figure(config: dict | None = None) -> plt.Figure:
    config = config or load_config()
    configure(config)
    figure, axes_map = create_axes(config)
    axes = np.array([[axes_map["a"], axes_map["b"]], [axes_map["c"], axes_map["d"]]], dtype=object)
    handles = _plot_panel(axes[0, 0], "a", config)
    _plot_panel(axes[0, 1], "b", config)
    _plot_panel(axes[1, 0], "c", config)
    _plot_panel(axes[1, 1], "d", config)

    axes[0, 0].axhline(1.0, color="#777777", ls="--", lw=0.65)
    axes[0, 1].axhline(1.0, color="#777777", ls="--", lw=0.65)

    text_config = config.get("texts", {})
    title_config = text_config.get("figure_title")
    if title_config and title_config.get("text"):
        figure.text(
            float(title_config.get("x", 0.5)),
            float(title_config.get("y", 0.97)),
            title_config["text"],
            transform=figure.transFigure,
            ha=title_config.get("ha", "center"),
            va=title_config.get("va", "center"),
            fontsize=float(title_config.get("fontsize", config["font"]["title_size"])),
            fontweight=title_config.get("fontweight", "bold"),
        )
    ylabel_config = text_config.get("shared_ylabel")
    if ylabel_config and ylabel_config.get("text"):
        figure.text(
            float(ylabel_config.get("x", 0.04)),
            float(ylabel_config.get("y", 0.5)),
            ylabel_config["text"],
            transform=figure.transFigure,
            rotation=float(ylabel_config.get("rotation", 90)),
            ha=ylabel_config.get("ha", "center"),
            va=ylabel_config.get("va", "center"),
            fontsize=float(ylabel_config.get("fontsize", config["font"]["axis_label_size"])),
            fontweight="bold",
        )
    legend_config = config.get("legend", {})
    configured_labels = legend_config.get("entries", [])
    if len(configured_labels) == len(handles):
        labels = [str(label) for label in configured_labels]
    else:
        labels = [
            str(
                load_panel(
                    FIGURE_ID,
                    "a",
                    required=("source_method", "display_method"),
                    expected_rows=30,
                )
                .query("source_method == @method")["display_method"]
                .iloc[0]
            )
            for method in METHOD_ORDER
        ]
    if legend_config.get("enabled", True):
        leg = figure.legend(
            handles,
            labels,
            loc=legend_config.get("location", "lower center"),
            bbox_to_anchor=tuple(legend_config.get("bbox_to_anchor", (0.5, 0.005))),
            ncol=int(legend_config.get("ncol", 6)),
            frameon=bool(legend_config.get("frameon", True)),
            fancybox=bool(legend_config.get("fancybox", False)),
            framealpha=float(legend_config.get("framealpha", 1.0)),
            edgecolor=legend_config.get("edgecolor", "0.75"),
            columnspacing=float(legend_config.get("columnspacing", 1.0)),
            handlelength=float(legend_config.get("handlelength", 1.5)),
            handletextpad=float(legend_config.get("handletextpad", 0.8)),
            borderpad=float(legend_config.get("borderpad", 0.4)),
            labelspacing=float(legend_config.get("labelspacing", 0.4)),
            fontsize=float(legend_config.get("fontsize", config["font"]["legend_size"])),
        )
        if leg:
            for text in leg.get_texts():
                text.set_fontweight("bold")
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
