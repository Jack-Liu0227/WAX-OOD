"""Render task-specific random-CV MAE curves for Supplementary Figure S14."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml

FIGURE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = FIGURE_DIR / "Figure_S14.yaml"


def load_config(config_path: Path | None = None) -> dict:
    path = (config_path or DEFAULT_CONFIG).resolve()
    config = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if config.get("figure_id") != "Figure_S14":
        raise ValueError("invalid Figure_S14 YAML")
    config["_root"] = path.parent
    return config


def load_source_data(config: dict) -> dict[str, pd.DataFrame]:
    root = Path(config["_root"])
    path = (root / config["data"]["summary"]).resolve()
    if root not in path.parents or not path.is_file():
        raise FileNotFoundError(path)
    return {"summary": pd.read_csv(path)}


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
        "legend.fontsize": f["legend_size"],
        "axes.unicode_minus": False
    })


def build_figure(config: dict, data: dict[str, pd.DataFrame]) -> plt.Figure:
    _style(config)
    canvas, font = config["canvas"], config["font"]
    tasks = config["tasks"]
    fig = plt.figure(
        figsize=(canvas["width_mm"] / 25.4, canvas["height_mm"] / 25.4),
        facecolor=canvas.get("facecolor", "white")
    )
    # Give ample bottom space for xlabel and legend
    gs = fig.add_gridspec(
        2, 4,
        left=0.08, right=0.98,
        bottom=0.22, top=0.93,
        wspace=0.28, hspace=0.36
    )
    axes = [[fig.add_subplot(gs[r, c]) for c in range(4)] for r in range(2)]
    
    table = data["summary"]
    handles, labels = [], []
    for i, task in enumerate(tasks):
        r, c = i // 4, i % 4
        ax = axes[r][c]
        rows = table[table["task_id"].eq(task["id"])]
        if rows.empty:
            raise ValueError(f"missing S14 task {task['id']}")
            
        for method in config["methods"]:
            group = rows[rows["display_method"].eq(method["source"])].sort_values("training_fraction")
            if group.empty:
                continue
            line = ax.plot(
                group["training_fraction"], group["mean_random_cv_mae"],
                marker="o", ms=4, lw=1.3,
                color=method["color"], label=method["label"]
            )[0]
            ax.fill_between(
                group["training_fraction"], group["ci95_low"], group["ci95_high"],
                color=method["color"], alpha=0.12, linewidth=0
            )
            if method["label"] not in labels:
                labels.append(method["label"])
                handles.append(line)
                
        ax.set_title(task["label"], fontsize=font["title_size"], pad=5, fontweight="bold")
        ax.text(
            -0.16, 1.05, task["panel_label"],
            transform=ax.transAxes, fontsize=font["panel_label_size"], fontweight="bold", va="bottom"
        )
        ax.set_ylim(bottom=0)
        ax.set_xlim(0.15, 1.05)
        ax.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_xticklabels(["20%", "40%", "60%", "80%", "100%"])
        ax.grid(axis="y", color="#E5E7EB", linewidth=0.5, linestyle="--")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=font["tick_size"])
        
        if r == 1:
            ax.set_xlabel(config["axes"]["xlabel"], fontsize=font["axis_label_size"], labelpad=4)
            
    # Add a single unified y-axis label to the left of column 0
    fig.text(
        0.02, 0.58, config["axes"]["ylabel"],
        va="center", ha="center", rotation="vertical",
        fontsize=font["axis_label_size"] + 1
    )
            
    fig.legend(
        handles, labels,
        loc="lower center",
        bbox_to_anchor=(0.53, 0.04),
        ncol=6,
        frameon=False,
        fontsize=font["legend_size"],
        columnspacing=1.8,
        handlelength=2.0
    )
    return fig


def render(output: Path | None = None, config_path: Path | None = None, dpi: int = 600) -> Path:
    config = load_config(config_path)
    target = (output or FIGURE_DIR / "reproduced" / "Figure_S14.png").resolve()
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
