"""Render task-wise normalized OOD MAE panels (Supplementary Figure S16)."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml

FIGURE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = FIGURE_DIR / "Figure_S16.yaml"


def load_config(config_path: Path | None = None) -> dict:
    path = (config_path or DEFAULT_CONFIG).resolve()
    config = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if config.get("figure_id") != "Figure_S16":
        raise ValueError("invalid Figure_S16 YAML")
    config["_root"] = path.parent
    return config


def load_source_data(config: dict) -> dict[str, pd.DataFrame]:
    root = Path(config["_root"])
    out = {}
    for key in ("raw", "random_cv", "gpt", "task_iqr"):
        path = (root / config["data"][key]).resolve()
        if root not in path.parents or not path.is_file():
            raise FileNotFoundError(path)
        out[key] = pd.read_csv(path)
    return out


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


def _method(row: pd.Series) -> str:
    if "display_method" in row.index and pd.notna(row["display_method"]):
        return str(row["display_method"])
    family, model = str(row.get("model_family", "")), str(row.get("model", ""))
    if family == "BERT":
        return "BERT"
    if family == "LLMProp":
        return "LLM-Prop"
    if family == "TabPFN":
        return "TabPFN numeric" if "Numeric" in model else "TabPFN text"
    if family == "Traditional":
        return "Traditional"
    return model


def _summary(table: pd.DataFrame, tasks: list[str], iqr: dict[str, float]) -> pd.DataFrame:
    frame = table[table["task_id"].isin(tasks)].copy()
    frame["method"] = frame.apply(_method, axis=1)
    frame["value"] = frame.apply(lambda r: float(r["ood_mae"]) / iqr[str(r["task_id"])], axis=1)
    return frame.groupby(["task_id", "method", "failure_axis", "training_fraction"])["value"].agg(
        mean="mean", low=lambda x: x.quantile(0.025), high=lambda x: x.quantile(0.975), n="size"
    ).reset_index()


def build_figure(config: dict, data: dict[str, pd.DataFrame]) -> plt.Figure:
    _style(config)
    canvas, layout, font = config["canvas"], config["layout"], config["font"]
    tasks = [t["id"] for t in config["tasks"]]
    labels = {t["id"]: t["label"] for t in config["tasks"]}
    iqr = dict(zip(data["task_iqr"]["task_id"].astype(str), data["task_iqr"]["iqr"].astype(float), strict=True))
    raw = pd.concat([data["raw"], data["gpt"]], ignore_index=True)
    summary_data = _summary(raw, tasks, iqr)
    
    fig, axes = plt.subplots(
        len(tasks), 2,
        figsize=(canvas["width_mm"] / 25.4, canvas["height_mm"] / 25.4),
        sharex=True,
        squeeze=False
    )
    fig.subplots_adjust(
        left=layout["left"], right=layout["right"],
        bottom=0.10, top=layout["top"],
        wspace=layout["wspace"], hspace=layout["hspace"]
    )
    
    handles, legend_labels = [], []
    axis_names = config["failure_axes"]
    
    for i, task in enumerate(tasks):
        for j, axis_name in enumerate(axis_names):
            ax = axes[i, j]
            subset = summary_data[(summary_data["task_id"] == task) & (summary_data["failure_axis"] == axis_name)]
            for method in config["methods"]:
                group = subset[subset["method"] == method["source"]].sort_values("training_fraction")
                if group.empty:
                    continue
                x_vals = 100.0 * group["training_fraction"].to_numpy(dtype=float)
                line = ax.plot(
                    x_vals, group["mean"],
                    color=method["color"], marker="o", ms=2.5, lw=1.1, label=method["label"]
                )[0]
                ax.fill_between(
                    x_vals, group["low"], group["high"],
                    color=method["color"], alpha=0.12, linewidth=0
                )
                if method["label"] not in legend_labels:
                    legend_labels.append(method["label"])
                    handles.append(line)
            
            ax.set_ylim(bottom=0)
            ax.grid(axis="y", color="#EEEEEE", linewidth=0.4)
            ax.spines[["top", "right"]].set_visible(False)
            
            if j == 0:
                ax.set_ylabel(labels[task], fontsize=font["axis_label_size"], fontweight="bold")
                ax.text(
                    -0.22, 1.02, config["tasks"][i]["panel_label"],
                    transform=ax.transAxes, fontsize=font["panel_label_size"],
                    fontweight="bold", va="bottom"
                )
            if i == 0:
                ax.set_title(config["axis_labels"][axis_name], fontsize=font["title_size"], fontweight="bold", pad=4)
            if i == len(tasks) - 1:
                ax.set_xlabel(config["axes"]["xlabel"], fontsize=font["axis_label_size"])
                ax.set_xticks([20, 40, 60, 80, 100])
                ax.set_xticklabels(["20%", "40%", "60%", "80%", "100%"])
    
    fig.text(0.04, 0.52, config["axes"]["ylabel"], rotation=90, ha="center", va="center", fontsize=font["title_size"], fontweight="bold")
    fig.legend(
        handles, legend_labels,
        loc="lower center", bbox_to_anchor=(0.54, 0.015),
        ncol=6, frameon=False, fontsize=font["legend_size"]
    )
    return fig


def render(output: Path | None = None, config_path: Path | None = None, dpi: int = 600) -> Path:
    config = load_config(config_path)
    target = (output or FIGURE_DIR / "reproduced" / "Figure_S16.png").resolve()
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
