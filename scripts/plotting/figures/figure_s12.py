"""Render the task-wise Wy/Wx tail-fraction sensitivity grid (Supplementary Figure S12)."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml

FIGURE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = FIGURE_DIR / "Figure_S12.yaml"


def load_config(config_path: Path | None = None) -> dict:
    path = (config_path or DEFAULT_CONFIG).resolve()
    config = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if config.get("figure_id") != "Figure_S12":
        raise ValueError("invalid Figure_S12 YAML")
    config["_root"] = path.parent
    return config


def load_source_data(config: dict) -> dict[str, pd.DataFrame]:
    root = Path(config["_root"])
    path = (root / config["data"]["panel_a"]).resolve()
    if root not in path.parents or not path.is_file():
        raise FileNotFoundError(path)
    return {"a": pd.read_csv(path)}


def _style(config: dict) -> None:
    f = config["font"]
    mpl.rcParams.update({
        "font.family": ["Times New Roman"],
        "font.sans-serif": ["Times New Roman"],
        "mathtext.fontset": f.get("mathtext_family", "stix"),
        "font.size": f["base_size"],
        "axes.labelsize": f["axis_label_size"],
        "xtick.labelsize": f["tick_size"],
        "ytick.labelsize": f["tick_size"],
        "axes.unicode_minus": False,
        "axes.linewidth": 0.6,
        "axes.edgecolor": "#333333",
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
    })


def build_figure(config: dict, data: dict[str, pd.DataFrame]) -> plt.Figure:
    _style(config)
    canvas, layout, font = config["canvas"], config["layout"], config["font"]
    tasks = config["tasks"]
    
    # 4 rows x 4 columns grid
    fig, axes = plt.subplots(
        4, 4,
        figsize=(canvas["width_mm"] / 25.4, canvas["height_mm"] / 25.4),
        squeeze=False
    )
    fig.subplots_adjust(
        left=layout["left"], right=layout["right"],
        bottom=layout["bottom"], top=layout["top"],
        wspace=layout["wspace"], hspace=layout["hspace"]
    )
    table = data["a"]
    
    for i, task in enumerate(tasks):
        row = i // 2
        col_base = (i % 2) * 2
        mask = (table["alloy_family"].eq(task["alloy_family"]) & table["property"].eq(task["property"]))
        rows = table.loc[mask].sort_values("threshold_pct")
        if rows.empty:
            raise ValueError(f"missing S12 task {task}")
            
        for j, (col_name, color, label_str) in enumerate((
            ("Wy", task.get("wy_color", "#C0392B"), r"$W_y$"),
            ("Wx", task.get("wx_color", "#2980B9"), r"$W_x$")
        )):
            ax = axes[row, col_base + j]
            ax.plot(
                rows["threshold_pct"], rows[col_name],
                color=color, marker="o", ms=3.2, lw=1.2,
                markerfacecolor="white", markeredgewidth=0.9
            )
            ax.set_ylim(bottom=0)
            ax.grid(axis="y", color="#EEEEEE", linewidth=0.4)
            ax.spines[["top", "right"]].set_visible(False)
            
            # Subplot titles
            if row == 0:
                ax.set_title(label_str, fontsize=font["title_size"], fontweight="bold", pad=4)
                
            # Task name badge and panel letter on first plot of task pair
            if j == 0:
                ax.text(
                    -0.20, 1.04, task["panel_label"],
                    transform=ax.transAxes, fontsize=font["panel_label_size"],
                    fontweight="bold", va="bottom"
                )
                ax.text(
                    0.05, 0.90, task["label"],
                    transform=ax.transAxes, fontsize=8.5,
                    fontweight="bold", color="#333333",
                    bbox={"boxstyle": "round,pad=0.2", "facecolor": "#F8F9FA", "edgecolor": "#CCCCCC", "lw": 0.4}
                )
                
            if row == 3:
                ax.set_xlabel(config["axes"]["xlabel"], fontsize=font["axis_label_size"])
                
    return fig


def render(output: Path | None = None, config_path: Path | None = None, dpi: int = 600) -> Path:
    config = load_config(config_path)
    target = (output or FIGURE_DIR / "reproduced" / "Figure_S12.png").resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    fig = build_figure(config, load_source_data(config))
    fig.savefig(target, dpi=dpi, format="png", facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dpi", type=int, default=600)
    args = parser.parse_args()
    print(render(args.output, args.config, args.dpi))
