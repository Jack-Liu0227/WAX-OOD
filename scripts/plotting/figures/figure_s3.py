"""Render Supplementary Figure S3 as the PDF-style variance decomposition."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

FIGURE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = FIGURE_DIR / "Figure_S3.yaml"


def load_config(config_path: Path | None = None) -> dict:
    path = (config_path or DEFAULT_CONFIG).resolve()
    config = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if config.get("figure_id") != "Figure_S3":
        raise ValueError("invalid Figure_S3 YAML")
    config["_root"] = path.parent
    return config


def _local(config: dict, key: str) -> Path:
    root = Path(config["_root"])
    path = (root / config["data"][key]).resolve()
    if root not in path.parents or not path.is_file():
        raise FileNotFoundError(path)
    return path


def load_source_data(config: dict) -> dict[str, pd.DataFrame]:
    return {"a": pd.read_csv(_local(config, "panel_a")), "b": pd.read_csv(_local(config, "panel_b"))}


def _style(config: dict) -> None:
    font = config["font"]
    mpl.rcParams.update({
        "font.family": ["Times New Roman"], "font.sans-serif": ["Times New Roman"],
        "mathtext.fontset": font.get("mathtext_family", "stix"), "font.size": font["base_size"],
        "axes.labelsize": font["axis_label_size"], "axes.titlesize": font["title_size"],
        "xtick.labelsize": font["tick_size"], "ytick.labelsize": font["tick_size"],
        "legend.fontsize": font["legend_size"], "legend.title_fontsize": font["legend_title_size"],
        "axes.unicode_minus": False,
    })


def _label(axis: plt.Axes, config: dict, name: str) -> None:
    spec = config.get("panels", {}).get(name, {}).get("label", {})
    axis.text(
        spec.get("x", -0.16), spec.get("y", 1.05), spec.get("text", name),
        transform=axis.transAxes, fontsize=spec.get("fontsize", 18),
        fontweight=spec.get("fontweight", "bold"), va="bottom", clip_on=False
    )


def _stacked(axis: plt.Axes, table: pd.DataFrame, tasks: list[str], blocks: list[str], colors: dict, labels: dict, value_col: str, threshold: float, task_labels: dict) -> None:
    y = np.arange(len(tasks))
    left = np.zeros(len(tasks))
    for block in blocks:
        vals = np.asarray([float(row.iloc[0][value_col]) if not (row := table[(table.task_id == task) & (table.block == block)]).empty else 0.0 for task in tasks])
        axis.barh(y, vals, left=left, color=colors.get(block, "#999999"), edgecolor="white", linewidth=0.5, height=0.70, label=labels.get(block, block))
        for yi, start, val in zip(y, left, vals, strict=True):
            if val >= max(threshold, 11):
                text_color = "white" if block in ("WaX pattern", "Covariate shift", "Target shift", "task_z_pattern_distance", "task_z_top1_share", "task_z_composition_share") and val > 14 else "#222222"
                axis.text(start + val / 2, yi, f"{val:.0f}%" if val >= 16 else f"{val:.0f}", ha="center", va="center", fontsize=11, fontweight="bold", color=text_color)
        left += vals
    axis.set_yticks(y, [task_labels.get(t, t) for t in tasks])
    axis.invert_yaxis()
    axis.set_xlim(0, max(100.0, float(left.max()) * 1.02))
    axis.grid(axis="x", color="#E5E7EB", linewidth=0.5, linestyle="--")
    axis.set_axisbelow(True)


def build_figure(config: dict, data: dict[str, pd.DataFrame]) -> plt.Figure:
    _style(config)
    canvas, layout, spec = config["canvas"], config["layout"], config["s3"]
    fig = plt.figure(figsize=(canvas["width_mm"] / 25.4, canvas["height_mm"] / 25.4), facecolor=canvas.get("facecolor", "white"))
    grid = fig.add_gridspec(1, 2, left=layout["left"], right=layout["right"], bottom=layout["bottom"], top=layout["top"], wspace=layout.get("wspace", 0.32))
    axes = {"a": fig.add_subplot(grid[0, 0]), "b": fig.add_subplot(grid[0, 1])}
    tasks, task_labels = spec["task_order"], spec["task_labels"]
    
    # Panel a
    summary = data["a"].loc[data["a"]["level"].eq("top_level")]
    _stacked(axes["a"], summary, tasks, spec["factor_order"], spec["factor_colors"], spec["factor_labels"], "estimate_task_r2_share_pct", spec.get("annotation_threshold", 8), task_labels)
    axes["a"].set_xlabel(spec["xlabels"]["a"], fontsize=config["font"]["axis_label_size"])
    axes["a"].set_title(spec["titles"]["a"], fontsize=config["font"]["title_size"], pad=6, fontweight="bold")
    axes["a"].legend(title=spec["legend_titles"]["a"], frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.22), columnspacing=0.8, handlelength=1.2)
    
    # Panel b
    detail = data["b"].loc[data["b"]["level"].eq("pattern_detail")].copy()
    detail["block"] = detail["descriptor"]
    detail["estimate_task_r2_share_pct"] = detail["task_r2_share_pct"]
    detail = detail.groupby(["task_id", "block"], as_index=False)["estimate_task_r2_share_pct"].mean()
    _stacked(axes["b"], detail, tasks, spec["descriptor_order"], spec["descriptor_colors"], spec["descriptor_labels"], "estimate_task_r2_share_pct", spec.get("annotation_threshold", 8), task_labels)
    axes["b"].set_xlabel(spec["xlabels"]["b"], fontsize=config["font"]["axis_label_size"])
    axes["b"].set_title(spec["titles"]["b"], fontsize=config["font"]["title_size"], pad=6, fontweight="bold")
    axes["b"].legend(title=spec["legend_titles"]["b"], frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.22), columnspacing=0.8, handlelength=1.2)
    
    for name in ("a", "b"):
        _label(axes[name], config, name)
        axes[name].spines[["top", "right"]].set_visible(False)
    return fig


def render(output: Path | None = None, config_path: Path | None = None, dpi: int = 600) -> Path:
    config = load_config(config_path)
    target = (output or FIGURE_DIR / "reproduced" / "Figure_S3.png").resolve()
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
