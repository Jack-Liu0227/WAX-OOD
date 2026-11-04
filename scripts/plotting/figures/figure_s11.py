"""Standalone cluster-distance diagnostics for Figure S11."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml

FIGURE_DIR = Path(__file__).resolve().parent


def load_config(config_path: Path | None = None) -> dict:
    path = (config_path or FIGURE_DIR / "Figure_S11.yaml").resolve()
    with path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    if config.get("figure_id") != "Figure_S11":
        raise ValueError("invalid Figure_S11 YAML")
    config["_root"] = path.parent
    return config


def load_source_data(config: dict) -> dict[str, pd.DataFrame]:
    root = Path(config["_root"])
    data = config["data"]
    return {
        "a": pd.read_csv(root / data["panel_a"]),
        "b": pd.read_csv(root / data["panel_b"]),
    }


def build_figure(config: dict, data: dict[str, pd.DataFrame]) -> plt.Figure:
    font = config.get("font", {})
    mpl.rcParams.update(
        {
            "font.family": ["Times New Roman"],
            "font.sans-serif": ["Times New Roman"],
            "mathtext.fontset": "stix",
            "axes.unicode_minus": False,
            "font.size": font["base_size"],
            "axes.labelsize": font["axis_label_size"],
            "axes.titlesize": font["title_size"],
            "xtick.labelsize": font["tick_size"],
            "ytick.labelsize": font["tick_size"],
            "legend.fontsize": font["legend_size"],
            "legend.title_fontsize": font["legend_title_size"],
        }
    )
    canvas, layout = config["canvas"], config["layout"]
    fig, (ax_a, ax_b) = plt.subplots(
        1,
        2,
        figsize=(canvas.get("width_mm", 210) / 25.4, canvas.get("height_mm", 118) / 25.4),
        constrained_layout=False,
    )
    fig.subplots_adjust(
        left=layout["left"], right=layout["right"],
        bottom=layout["bottom"], top=layout["top"],
        wspace=layout["wspace"]
    )
    
    # Panel a: bar chart of distance to top tail
    summary = (
        data["a"]
        .groupby("cluster_id", as_index=False)["mean_distance_to_top_tail"]
        .mean()
        .sort_values("mean_distance_to_top_tail")
    )
    bars = ax_a.barh(
        summary["cluster_id"].astype(str),
        summary["mean_distance_to_top_tail"],
        color="#2C5D88",
        edgecolor="none",
        height=0.68
    )
    for bar in bars:
        w = bar.get_width()
        ax_a.text(w + 0.15, bar.get_y() + bar.get_height() / 2, f"{w:.2f}", va="center", ha="left", fontsize=font["tick_size"], color="#1F2937")
        
    ax_a.set_xlim(0, summary["mean_distance_to_top_tail"].max() * 1.15)
    ax_a.set_xlabel(config["panels"]["a"]["xlabel"], fontsize=font["axis_label_size"])
    ax_a.set_ylabel(config["panels"]["a"]["ylabel"], fontsize=font["axis_label_size"])
    ax_a.grid(axis="x", color="#E5E7EB", linewidth=0.5, linestyle="--")
    ax_a.set_axisbelow(True)
    ax_a.spines[["top", "right"]].set_visible(False)
    
    # Panel b: scatter points with distinct palette and legend placed neatly
    sample = data["b"]
    cluster_colors = {
        0: "#2B5C8F",
        1: "#D9534F",
        2: "#2A9D8F",
        3: "#E58A1F",
        4: "#7C3AED",
    }
    
    for cluster, group in sample.groupby("cluster_id", sort=True):
        c_val = int(cluster) if str(cluster).isdigit() else cluster
        color = cluster_colors.get(c_val, "#4C78A8")
        ax_b.scatter(
            group["distance_rank"],
            group["distance_to_centroid"],
            s=16,
            alpha=0.55,
            color=color,
            edgecolors="none",
            label=f"Cluster {cluster}",
        )
        
    ax_b.set_xlabel(config["panels"]["b"]["xlabel"], fontsize=font["axis_label_size"])
    ax_b.set_ylabel(config["panels"]["b"]["ylabel"], fontsize=font["axis_label_size"])
    ax_b.grid(axis="both", color="#E5E7EB", linewidth=0.5, linestyle="--")
    ax_b.set_axisbelow(True)
    ax_b.spines[["top", "right"]].set_visible(False)
    
    # Legend above the scatter plot in a clean horizontal row
    ax_b.legend(
        loc="upper left",
        bbox_to_anchor=(0.02, 0.98),
        frameon=True,
        facecolor="white",
        edgecolor="#E5E7EB",
        framealpha=0.92,
        fontsize=font["legend_size"] - 1,
        ncol=2,
        handletextpad=0.2,
        columnspacing=0.8
    )
    
    for label, axis in zip(("a", "b"), (ax_a, ax_b)):
        axis.text(
            -0.16,
            1.05,
            label,
            transform=axis.transAxes,
            fontsize=font["panel_label_size"],
            fontweight="bold",
        )
        axis.tick_params(labelsize=font["tick_size"])
    return fig


def render(output: Path | None = None, config_path: Path | None = None, dpi: int = 600) -> Path:
    config = load_config(config_path)
    fig = build_figure(config, load_source_data(config))
    target = output or (FIGURE_DIR / "reproduced" / "Figure_S11.png")
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        target, dpi=dpi, facecolor=config.get("canvas", {}).get("facecolor", "white"), format="png", bbox_inches="tight"
    )
    plt.close(fig)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dpi", type=int, default=600)
    args = parser.parse_args()
    render(args.output, args.config, args.dpi)
