"""Reproduce finalized Figure 3 rank heatmaps from panel source data."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.colors import LinearSegmentedColormap, Normalize
from PIL import Image

FIGURE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = FIGURE_DIR / "Figure_3.yaml"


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
    figure.savefig(temporary, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    with Image.open(temporary) as image:
        image.verify()
    temporary.replace(output)
    return output


FIGURE_ID = "Figure_3"
TASK_ORDER = (
    "Al-UTS",
    "HEA-El",
    "HEA-UTS",
    "Matbench Steel-YS",
    "Steel-El",
    "Steel-UTS",
    "Ti-El",
    "Ti-UTS",
)
METHOD_ORDER = (
    "Traditional-best",
    "BERT-best",
    "TabPFN Numeric",
    "TabPFN Text",
    "LLM-Prop",
    "GPT-5.4",
)
METHOD_LABELS = ("Traditional", "BERT", "TabPFN-N", "TabPFN-T", "LLM-Prop", "GPT-5.4")
PANEL_TITLES = {"a": "Pure OOD", "b": "Hybrid Set A", "c": "Hybrid Set B"}


def _matrix(panel: str) -> np.ndarray:
    frame = load_panel(
        FIGURE_ID,
        panel,
        required=("task", "method", "mean_rank", "comparison_count"),
        finite=("mean_rank", "comparison_count"),
        expected_rows=48,
    )
    if set(frame["task"]) != set(TASK_ORDER) or set(frame["method"]) != set(METHOD_ORDER):
        raise ValueError(f"Figure 3{panel} task/method identities do not match the contract")
    if set(frame["comparison_count"]) != {6}:
        raise ValueError(f"Figure 3{panel} must contain six comparisons per heatmap cell")
    matrix = frame.pivot(index="task", columns="method", values="mean_rank")
    matrix = matrix.reindex(index=TASK_ORDER, columns=METHOD_ORDER)
    values = matrix.to_numpy(dtype=float)
    if not np.isfinite(values).all() or not ((values >= 1) & (values <= 6)).all():
        raise ValueError(f"Figure 3{panel} contains invalid mean ranks")
    return values


def build_figure(config: dict | None = None) -> plt.Figure:
    config = config or load_config()
    configure(config)
    font = config["font"]
    heatmap_style = config.get("plot", {}).get("heatmap", {})
    annotation_fontsize = float(heatmap_style.get("annotation_fontsize", font["base_size"]))
    heatmap_style.get("annotation_fontweight", "normal")
    annotation_format = heatmap_style.get("annotation_format", "{value:.1f}")
    colors = heatmap_style.get(
        "colors", ["#1E3D59", "#437F97", "#8BB8CB", "#F5F2EB", "#E4AB76", "#C25946"]
    )
    contrast_threshold = float(heatmap_style.get("contrast_threshold", 2.8))
    cell_border_color = heatmap_style.get("cell_border_color", "white")
    cell_border_width = float(heatmap_style.get("cell_border_width", 0.9))
    colormap = LinearSegmentedColormap.from_list("rank", colors)
    normalization = Normalize(vmin=1, vmax=6)
    figure, axes_map = create_axes(config)
    axes = [axes_map[p] for p in "abc"]
    from mpl_toolkits.axes_grid1 import make_axes_locatable
    for axis, panel in zip(axes, "abc"):
        values = _matrix(panel)
        axis.imshow(values, cmap=colormap, norm=normalization, aspect="auto")

        divider = make_axes_locatable(axis)
        ax_top = divider.append_axes("top", size="20%", pad=0.08, sharex=axis)
        col_means = values.mean(axis=0)
        ax_top.set_ylim(5.8, 0.6)  # Extra headroom for rank 1
        for c_idx, m_val in enumerate(col_means):
            c_color = colormap(normalization(m_val))
            ax_top.plot([c_idx, c_idx], [5.6, m_val], color=c_color, lw=1.8, zorder=2)
            ax_top.plot(
                c_idx,
                m_val,
                marker="o",
                markersize=6.8,
                color=c_color,
                markeredgecolor="white",
                markeredgewidth=0.9,
                zorder=3,
            )
            ax_top.text(
                c_idx,
                m_val - 0.45,
                f"{m_val:.1f}",
                ha="center",
                va="center",
                fontsize=8.5,
                fontweight="bold",
                color="#111111",
            )
        ax_top.set_yticks([2, 4])
        ax_top.set_yticklabels(["2", "4"], fontsize=7.5, fontweight="bold")
        if panel == "a":
            ax_top.set_ylabel("Mean rank", fontsize=8.0, fontweight="bold", labelpad=5)
        else:
            ax_top.set_yticklabels([])
        ax_top.tick_params(direction="out", length=1.8, width=0.5, bottom=False, labelbottom=False)
        ax_top.spines["top"].set_visible(False)
        ax_top.spines["right"].set_visible(False)
        ax_top.spines["bottom"].set_visible(False)
        ax_top.spines["left"].set_linewidth(0.5)
        ax_top.spines["left"].set_color("#888888")
        ax_top.grid(axis="y", ls=":", lw=0.4, alpha=0.5)
        ax_top.set_title(
            PANEL_TITLES[panel], fontsize=float(font["title_size"]), fontweight="bold", pad=8
        )

        p_label = config["panels"][panel].get("label", {})
        ax_top.text(
            p_label.get("x", -0.18),
            1.18,
            panel,
            transform=ax_top.transAxes,
            fontsize=float(config["font"]["panel_label_size"]),
            fontweight="bold",
            clip_on=False,
        )

        for row in range(len(TASK_ORDER)):
            row_min = values[row, :].min()
            for column in range(len(METHOD_ORDER)):
                value = values[row, column]
                is_best = np.isclose(value, row_min)
                if is_best:
                    rect = plt.Rectangle(
                        (column - 0.48, row - 0.48),
                        0.96,
                        0.96,
                        fill=False,
                        edgecolor="#FFFFFF",
                        linewidth=1.4,
                        zorder=4,
                    )
                    axis.add_patch(rect)
                axis.text(
                    column,
                    row,
                    annotation_format.format(value=value),
                    ha="center",
                    va="center",
                    fontsize=annotation_fontsize,
                    fontweight="bold",
                    color="white" if value < contrast_threshold else "#222222",
                    zorder=5,
                )
        axis.set_xticks(np.arange(len(METHOD_ORDER)))
        axis.set_xticklabels(
            METHOD_LABELS, rotation=40, ha="right", fontsize=float(font["tick_size"]), fontweight="bold"
        )
        axis.set_yticks(np.arange(len(TASK_ORDER)))
        if panel == "a":
            axis.set_yticklabels(TASK_ORDER, fontsize=float(font["tick_size"]), fontweight="bold")
        else:
            axis.set_yticklabels([])
        axis.tick_params(length=0)
        plt.setp(axis.get_xticklabels(), fontweight="bold")
        plt.setp(axis.get_yticklabels(), fontweight="bold")
        axis.set_xticks(np.arange(-0.5, len(METHOD_ORDER), 1), minor=True)
        axis.set_yticks(np.arange(-0.5, len(TASK_ORDER), 1), minor=True)
        axis.grid(which="minor", color=cell_border_color, linewidth=cell_border_width)
        for spine in axis.spines.values():
            spine.set_visible(False)
    cb_cfg = config.get("plot", {}).get("colorbar", {})
    cb_pos = cb_cfg.get("position", [0.925, 0.16, 0.012, 0.56])
    colorbar_axis = figure.add_axes(cb_pos)
    colorbar = figure.colorbar(
        mpl.cm.ScalarMappable(norm=normalization, cmap=colormap),
        cax=colorbar_axis,
        ticks=[1, 2, 3, 4, 5, 6],
    )
    colorbar.set_label("Mean rank (1 = best)", fontsize=float(font["colorbar_label_size"]), fontweight="bold", labelpad=6)
    colorbar.ax.tick_params(labelsize=float(font["tick_size"]), length=2.5, width=0.6, direction="out")
    plt.setp(colorbar.ax.get_yticklabels(), fontweight="bold")
    colorbar.outline.set_linewidth(float(cb_cfg.get("outline_width", 0.5)))
    colorbar.outline.set_edgecolor(cb_cfg.get("outline_color", "#777777"))
    return figure


def render(output: Path | None = None, *, dpi: int = 600, config_path: Path | None = None) -> Path:
    path = (output or FIGURE_DIR / "reproduced" / f"{FIGURE_ID}.png").resolve()
    return save_png(build_figure(load_config(config_path or DEFAULT_CONFIG)), path, dpi=dpi)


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
