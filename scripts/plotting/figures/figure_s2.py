"""Render Supplementary Figure S2 from local source tables."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.interpolate import PchipInterpolator

FIGURE_ID = "Figure_S2"
FIGURE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = FIGURE_DIR / "Figure_S2.yaml"
TASK_ORDER = (
    "Al-UTS",
    "HEA-El",
    "HEA-UTS",
    "Matbench Steel-YS",
    "Steel-El",
    "Steel-UTS",
    "Ti-El",
    "Ti-UTS",
    "Matbench log-KVRH",
    "Matbench log-GVRH",
)
MARKERS = dict(zip(TASK_ORDER, ("o", "s", "^", "D", "v", "P", "X", "*", "h", "<"), strict=True))
PROTOCOLS = (
    ("Extra.", "#E58A1F"),
    ("LOCO", "#7768D2"),
    ("SX-sgl", "#3F8F95"),
    ("SX-cls", "#1F5A99"),
    ("SY-sgl", "#D9534F"),
    ("SY-cls", "#98478F"),
)


def load_config(path: Path = DEFAULT_CONFIG) -> dict:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("figure_id") != FIGURE_ID:
        raise ValueError(f"invalid {FIGURE_ID} config")
    value["_root"] = path.parent
    return value


def data_path(config: dict, key: str, fallback: str) -> Path:
    root = Path(config.get("_root", FIGURE_DIR))
    path = (root / config.get("data", {}).get(key, fallback)).resolve()
    if root not in path.parents or not path.is_file():
        raise FileNotFoundError(path)
    return path


def style(config: dict) -> None:
    font = config["font"]
    family = list(font.get("family", ["Times New Roman"]))
    mpl.rcParams.update(
        {
            "font.family": family,
            "font.sans-serif": family,
            "mathtext.fontset": font.get("mathtext_family", "stix"),
            "axes.unicode_minus": False,
            "font.size": float(font["base_size"]),
            "axes.labelsize": float(font.get("axis_label_size", font["base_size"])),
            "xtick.labelsize": float(font.get("tick_size", font["base_size"])),
            "ytick.labelsize": float(font.get("tick_size", font["base_size"])),
            "axes.titlesize": float(font["title_size"]),
            "legend.fontsize": float(font["legend_size"]),
            "legend.title_fontsize": float(font["legend_title_size"]),
        }
    )


def profile(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, encoding="utf-8-sig")
    required = {"task_id", "method_short", "Rx", "Ry"}
    if not required.issubset(frame.columns):
        raise ValueError(f"{path} missing columns")
    frame = frame[frame["method_short"].ne("RandCV")].copy()
    if len(frame) != 190 or frame["task_id"].nunique() != 10:
        raise ValueError(f"{path} has invalid profile rows")
    return frame


def draw_profile(axis: plt.Axes, frame: pd.DataFrame, title: str, config: dict) -> None:
    x80, y80 = float(frame["Rx"].quantile(0.8)), float(frame["Ry"].quantile(0.8))
    for method, color in PROTOCOLS:
        for task in TASK_ORDER:
            rows = frame[frame["method_short"].eq(method) & frame["task_id"].eq(task)]
            if not rows.empty:
                axis.scatter(
                    rows["Rx"],
                    rows["Ry"],
                    color=color,
                    marker=MARKERS[task],
                    s=18,
                    alpha=0.78,
                    edgecolors="white",
                    linewidths=0.35,
                )
    axis.axvline(x80, color="#55595C", ls="--", lw=0.9)
    axis.axhline(y80, color="#55595C", ls="--", lw=0.9)
    axis.set_xlim(0, float(frame["Rx"].max()) * 1.06)
    axis.set_ylim(0, float(frame["Ry"].max()) * 1.06)
    axis.set_xlabel(config.get("texts", {}).get("profile_xlabel", r"Covariate severity, $R_x$"))
    axis.set_ylabel(config.get("texts", {}).get("profile_ylabel", r"Target severity, $R_y$"))
    axis.set_title(title, loc="left", fontsize=float(mpl.rcParams["axes.titlesize"]))
    axis.grid(alpha=0.12, linewidth=0.45)


def _occupancy_point_mask(q: np.ndarray, step: float) -> np.ndarray:
    """Select plotted markers while retaining the full source sweep for curves."""
    if not np.isfinite(step) or step <= 0:
        raise ValueError("plot.occupancy.point_step must be positive")
    origin = float(q.min())
    indices = np.rint((q - origin) / step)
    return np.isclose(q, origin + indices * step, rtol=0.0, atol=1e-8)


def draw_occupancy(axis: plt.Axes, frame: pd.DataFrame, title: str, config: dict) -> None:
    required = {
        "q",
        "observed_count",
        "expected_count_independent",
        "independence_null_lower95",
        "independence_null_upper95",
    }
    if not required.issubset(frame.columns) or len(frame) != 46:
        raise ValueError(f"invalid occupancy source for {title}")
    q = frame["q"].to_numpy(float)
    dense = np.linspace(q.min(), q.max(), 500)

    def smooth(column: str) -> np.ndarray:
        return PchipInterpolator(q, frame[column].to_numpy(float))(dense)

    axis.fill_between(
        dense,
        smooth("independence_null_lower95"),
        smooth("independence_null_upper95"),
        color="#D9E2EA",
        alpha=0.7,
        linewidth=0,
    )
    axis.plot(
        dense,
        smooth("expected_count_independent"),
        "--",
        color="#20272B",
        lw=1.25,
        label="Independent",
    )
    axis.plot(dense, smooth("observed_count"), color="#B23A48", lw=1.55, label="Observed")
    occupancy_style = config.get("plot", {}).get("occupancy", {})
    point_mask = _occupancy_point_mask(q, float(occupancy_style.get("point_step", 0.05)))
    axis.scatter(
        q[point_mask],
        frame.loc[point_mask, "observed_count"],
        color="#B23A48",
        s=4,
        alpha=0.55,
    )
    axis.axvline(0.8, color="#55595C", ls="--", lw=0.75)
    axis.set_xlim(0.5, 0.95)
    axis.set_ylim(bottom=0)
    axis.set_xlabel(config.get("texts", {}).get("occupancy_xlabel", r"Quantile, $q$"))
    axis.set_ylabel(config.get("texts", {}).get("occupancy_ylabel", "Joint-high count"))
    axis.set_title(title, loc="left", fontsize=float(mpl.rcParams["axes.titlesize"]))
    axis.grid(axis="y", alpha=0.12, linewidth=0.45)
    axis.legend(
        handles=[
            Line2D([0], [0], color="#B23A48", lw=1.55, label="Observed"),
            Line2D([0], [0], color="#20272B", ls="--", lw=1.25, label="Independent"),
            Patch(facecolor="#D9E2EA", edgecolor="none", label="95% limits"),
        ],
        frameon=False,
        fontsize=float(mpl.rcParams["legend.fontsize"]),
        loc="upper right",
    )


def build_figure(config: dict) -> plt.Figure:
    style(config)
    canvas, layout = config["canvas"], config["layout"]
    figure = plt.figure(
        figsize=(canvas["width_mm"] / 25.4, canvas["height_mm"] / 25.4), facecolor="white"
    )
    grid = figure.add_gridspec(
        layout.get("rows", 2),
        layout.get("columns", 2),
        left=layout["left"],
        right=layout["right"],
        bottom=layout["bottom"],
        top=layout["top"],
        wspace=layout.get("wspace", 0.25),
        hspace=layout.get("hspace", 0.4),
    )
    axes = [figure.add_subplot(grid[row, column]) for row in range(2) for column in range(2)]
    draw_profile(
        axes[0],
        profile(data_path(config, "profile_composition", "source_data/Figure_S2a_composition.csv")),
        config.get("panels", {}).get("a", {}).get("title", "Composition profile"), config,
    )
    draw_occupancy(
        axes[1],
        pd.read_csv(data_path(config, "occupancy_composition", "source_data/Figure_S2b.csv")),
        config.get("panels", {}).get("b", {}).get("title", "Composition occupancy"), config,
    )
    draw_profile(
        axes[2],
        profile(data_path(config, "profile_mixed", "source_data/Figure_S2c_mixed_native_ofm.csv")),
        config.get("panels", {}).get("c", {}).get("title", "Mixed native/OFM profile"), config,
    )
    draw_occupancy(
        axes[3],
        pd.read_csv(data_path(config, "occupancy_mixed", "source_data/Figure_S2d.csv")),
        config.get("panels", {}).get("d", {}).get("title", "Mixed native/OFM occupancy"), config,
    )
    for axis, name in zip(axes, "abcd", strict=True):
        label = config.get("panels", {}).get(name, {}).get("label", {})
        axis.text(
            label.get("x", -0.12),
            label.get("y", 1.03),
            label.get("text", name),
            transform=axis.transAxes,
            fontsize=label.get("fontsize", config["font"]["panel_label_size"]),
            fontweight=label.get("fontweight", "bold"),
            clip_on=False,
        )
    return figure


def render(output: Path | None = None, config_path: Path | None = None, dpi: int = 600) -> Path:
    config = load_config(config_path or DEFAULT_CONFIG)
    path = (output or FIGURE_DIR / "reproduced" / f"{FIGURE_ID}.png").resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure = build_figure(config)
    temporary = path.with_name(f".{path.stem}.tmp.png")
    figure.savefig(temporary, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    temporary.replace(path)
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--dpi", type=int, default=600)
    args = parser.parse_args()
    print(render(args.output, args.config, args.dpi))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
