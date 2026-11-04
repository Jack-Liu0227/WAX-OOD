"""Render the frozen data-split and training-size workflow schematic."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import yaml
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

FIGURE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = FIGURE_DIR / "Figure_S13.yaml"


def load_config(config_path: Path | None = None) -> dict:
    path = (config_path or DEFAULT_CONFIG).resolve()
    config = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if config.get("figure_id") != "Figure_S13":
        raise ValueError("invalid Figure_S13 YAML")
    config["_root"] = path.parent
    return config


def load_source_data(config: dict) -> dict[str, str]:
    root = Path(config["_root"])
    out = {}
    for key, value in config.get("data", {}).items():
        path = (root / value).resolve()
        if root not in path.parents or not path.is_file():
            raise FileNotFoundError(path)
        out[key] = path.read_text(encoding="utf-8")
    return out


def build_figure(config: dict, data: dict[str, str]) -> plt.Figure:
    font, canvas, layout = config["font"], config["canvas"], config["layout"]
    mpl.rcParams.update({
        "font.family": ["Times New Roman"],
        "font.sans-serif": ["Times New Roman"],
        "mathtext.fontset": font.get("mathtext_family", "stix"),
        "font.size": font["base_size"],
        "axes.unicode_minus": False
    })
    
    fig, ax = plt.subplots(
        figsize=(canvas["width_mm"] / 25.4, canvas["height_mm"] / 25.4),
        facecolor=canvas.get("facecolor", "white")
    )
    fig.subplots_adjust(left=layout["left"], right=layout["right"], bottom=layout["bottom"], top=layout["top"])
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    
    spec = config["schematic"]
    ax.text(0.5, spec["title_y"], spec["title"], ha="center", va="center", fontsize=font["title_size"], fontweight="bold", color="#111827")
    
    # Draw nodes
    for node in spec["nodes"]:
        x, y, w, h = node["x"], node["y"], node["w"], node["h"]
        patch = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.012,rounding_size=0.022",
            facecolor=node.get("facecolor", "#EBF3FB"),
            edgecolor=node.get("edgecolor", "#2C5D88"),
            linewidth=1.3,
            zorder=2
        )
        ax.add_patch(patch)
        
        # Two-line card text (title and subtitle)
        title = node.get("title", node.get("text", ""))
        subtitle = node.get("subtitle", "")
        tc = node.get("textcolor", "#111827")
        
        if subtitle:
            ax.text(x + w / 2, y + h * 0.63, title, ha="center", va="center", fontsize=node.get("title_fontsize", font["base_size"] + 0.5), fontweight="bold", color=tc, zorder=3)
            ax.text(x + w / 2, y + h * 0.31, subtitle, ha="center", va="center", fontsize=node.get("subtitle_fontsize", font["annotation_size"] - 1.5), color="#4B5563", zorder=3)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=font["base_size"], fontweight="bold", color=tc, zorder=3)
            
    # Draw edges with labels
    for edge in spec["edges"]:
        arrow = FancyArrowPatch(
            edge["start"], edge["end"],
            arrowstyle="-|>",
            mutation_scale=13,
            linewidth=1.2,
            color=edge.get("color", "#4B5563"),
            zorder=1
        )
        ax.add_patch(arrow)
        if "label" in edge:
            offset = edge.get("label_offset", [0.0, 0.025])
            mx = (edge["start"][0] + edge["end"][0]) / 2 + offset[0]
            my = (edge["start"][1] + edge["end"][1]) / 2 + offset[1]
            ax.text(
                mx, my, edge["label"],
                ha="center", va="center",
                fontsize=font["annotation_size"] - 2,
                color=edge.get("color", "#4B5563"),
                fontweight="bold",
                bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "none", "alpha": 0.9},
                zorder=4
            )
            
    # Draw explanatory notes
    for note in spec.get("notes", []):
        ax.text(
            note["x"], note["y"], note["text"],
            ha=note.get("ha", "center"), va=note.get("va", "center"),
            fontsize=note.get("fontsize", font["annotation_size"] - 1),
            color=note.get("color", "#374151")
        )
        
    # Panel label
    label = spec.get("panel_label")
    if label and label.get("text"):
        ax.text(
            label.get("x", -0.02), label.get("y", 1.02), label["text"],
            transform=ax.transAxes, fontsize=font["panel_label_size"], fontweight="bold"
        )
    return fig


def render(output: Path | None = None, config_path: Path | None = None, dpi: int = 600) -> Path:
    config = load_config(config_path)
    target = (output or FIGURE_DIR / "reproduced" / "Figure_S13.png").resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    fig = build_figure(config, load_source_data(config))
    fig.savefig(target, dpi=dpi, format="png", facecolor=config["canvas"].get("facecolor", "white"), bbox_inches="tight")
    plt.close(fig)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dpi", type=int, default=600)
    args = parser.parse_args()
    print(render(args.output, args.config, args.dpi))
