"""Render Supplementary Figure S18: temporal pretraining-leakage check (Ti cohort).

Panels a-b compare the per-model MAE of eleven conventional baselines with
GPT-5.5 on matched pre-/post-Dec-2025 cohorts of 51 alloys each. Panels c-f
state four definitions of the GPT-versus-field comparison, panels g-h place
GPT-5.5 inside the conventional models' own cohort-to-cohort noise, and panels
i-j repeat the comparison with each conventional model taken alone as anchor.

The renderer reads only ``Figure_S18.yaml`` and its local ``source_data/``
tables, so it can be launched from any working directory.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.patches import Patch
from scipy import stats

FIGURE_ID = "Figure_S18"
FIGURE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = FIGURE_DIR / "Figure_S18.yaml"


# --------------------------------------------------------------------------- #
# Configuration and input
# --------------------------------------------------------------------------- #
def load_config(config_path: Path | None = None) -> dict:
    path = (config_path or DEFAULT_CONFIG).resolve()
    config = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if config.get("figure_id") != FIGURE_ID:
        raise ValueError(f"invalid {FIGURE_ID} YAML")
    config["_root"] = path.parent
    return config


def load_source_data(config: dict) -> pd.DataFrame:
    root = Path(config["_root"])
    path = (root / config["data"]["metrics"]).resolve()
    if root not in path.parents or not path.is_file():
        raise FileNotFoundError(path)
    table = pd.read_csv(path)
    required = {
        "model",
        "target",
        "test_set",
        config["data"]["mae_column"],
        config["data"]["n_column"],
        *config["llm"]["columns"].values(),
    }
    missing = required.difference(table.columns)
    if missing:
        raise ValueError(f"{path.name} lacks columns: {sorted(missing)}")
    return table


def _style(config: dict) -> None:
    font = config["font"]
    colors = config["colors"]
    mpl.rcParams.update(
        {
            "font.family": font["family"],
            "font.sans-serif": font["family"],
            "mathtext.fontset": font["mathtext_family"],
            "font.size": font["base_size"],
            "axes.labelsize": font["axis_label_size"],
            "xtick.labelsize": font["tick_size"],
            "ytick.labelsize": font["tick_size"],
            "legend.fontsize": font["legend_size"],
            "axes.unicode_minus": False,
            "axes.edgecolor": colors["neutral"],
            "axes.labelcolor": colors["text"],
            "text.color": colors["text"],
            "xtick.color": colors["text"],
            "ytick.color": colors["text"],
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


# --------------------------------------------------------------------------- #
# Derived comparisons (single source of truth for every drawn number)
# --------------------------------------------------------------------------- #
class Metrics:
    """All model-level arithmetic behind panels c-j."""

    def __init__(self, table: pd.DataFrame, config: dict):
        self.config = config
        self.targets = list(config["targets"])
        self.models = [spec["id"] for spec in config["models"]]
        self.short = {spec["id"]: spec.get("short", spec["id"]) for spec in config["models"]}
        self.n = int(table[config["data"]["n_column"]].iloc[0])
        value = config["data"]["mae_column"]
        self.mae = table.set_index(["target", "test_set", "model"])[value].astype(float)

        llm_columns = config["llm"]["columns"]
        llm_rows = table.drop_duplicates("target").set_index("target")
        self.llm_new = llm_rows[llm_columns["new_mean"]].astype(float)
        self.llm_old = llm_rows[llm_columns["old_mean"]].astype(float)
        self.llm_new_sd = llm_rows[llm_columns["new_sd"]].astype(float)
        self.llm_old_sd = llm_rows[llm_columns["old_sd"]].astype(float)

        old_key = config["cohorts"]["old"]["column"]
        new_key = config["cohorts"]["new"]["column"]
        self.cohorts = (old_key, new_key)

        self.pct_change: dict[str, np.ndarray] = {}
        self.own_change: dict[str, float] = {}
        self.noise: dict[str, dict[str, float]] = {}
        self.anchor_diff: dict[str, np.ndarray] = {}
        for target in self.targets:
            old = np.array([self.value(target, old_key, m) for m in self.models])
            new = np.array([self.value(target, new_key, m) for m in self.models])
            pct = (new - old) / old * 100.0
            own = float((self.llm_new[target] - self.llm_old[target]) / self.llm_old[target] * 100.0)
            self.pct_change[target] = pct
            self.own_change[target] = own
            mean, sd = float(pct.mean()), float(pct.std(ddof=1))
            dof = len(pct) - 1
            z = (own - mean) / sd
            # Prediction-interval form of the t test: one new draw from the
            # conventional models' %-change distribution.
            p_value = 2 * stats.t.sf(abs(z / np.sqrt(1 + 1 / len(pct))), dof)
            self.noise[target] = {
                "mean": mean,
                "sd": sd,
                "z": float(z),
                "p": float(p_value),
                "dof": dof,
                "pct": pct,
            }
            self.anchor_diff[target] = own - pct

        self.gap = {
            "gap_field_mean": {t: self._gap_field_mean(t) for t in self.targets},
            "gap_fixed_best": {t: self._gap_fixed_best(t) for t in self.targets},
            "gap_best_of_cohort": {t: self._gap_best_of_cohort(t) for t in self.targets},
        }

    def value(self, target: str, cohort: str, model: str) -> float:
        return float(self.mae.loc[(target, cohort, model)])

    def cohort_mae(self, target: str, cohort: str) -> np.ndarray:
        return np.array([self.value(target, cohort, m) for m in self.models])

    def _gap_field_mean(self, target: str) -> tuple[float, float]:
        old_key, new_key = self.cohorts
        old_mean = self.cohort_mae(target, old_key).mean()
        new_mean = self.cohort_mae(target, new_key).mean()
        return (
            float((self.llm_old[target] - old_mean) / old_mean * 100.0),
            float((self.llm_new[target] - new_mean) / new_mean * 100.0),
        )

    def _gap_fixed_best(self, target: str) -> tuple[float, float]:
        old_key, new_key = self.cohorts
        anchor = self.config["targets"][target]["fixed_best"]
        return (
            float(
                (self.llm_old[target] - self.value(target, old_key, anchor))
                / self.value(target, old_key, anchor)
                * 100.0
            ),
            float(
                (self.llm_new[target] - self.value(target, new_key, anchor))
                / self.value(target, new_key, anchor)
                * 100.0
            ),
        )

    def _gap_best_of_cohort(self, target: str) -> tuple[float, float]:
        old_key, new_key = self.cohorts
        old = self.cohort_mae(target, old_key)
        new = self.cohort_mae(target, new_key)
        best_old, best_new = old.min(), new.min()
        return (
            float((self.llm_old[target] - best_old) / best_old * 100.0),
            float((self.llm_new[target] - best_new) / best_new * 100.0),
        )

    def summary(self, metric: str, target: str) -> tuple[float, float] | float:
        if metric == "own_change":
            return self.own_change[target]
        return self.gap[metric][target]


# --------------------------------------------------------------------------- #
# Assertions
# --------------------------------------------------------------------------- #
def _assertion_values(metrics: Metrics, config: dict) -> dict[str, float]:
    uts, el = metrics.targets[0], metrics.targets[1]
    el_anchor = config["targets"][el]["fixed_best"]
    lightgbm = "lightgbm"
    values: dict[str, float] = {
        "cohort_n": float(metrics.n),
        "own_change_uts": metrics.own_change[uts],
        "own_change_el": metrics.own_change[el],
        "noise_sd_uts": metrics.noise[uts]["sd"],
        "noise_sd_el": metrics.noise[el]["sd"],
        "noise_z_uts": metrics.noise[uts]["z"],
        "noise_z_el": metrics.noise[el]["z"],
        "noise_p_uts": metrics.noise[uts]["p"],
        "noise_p_el": metrics.noise[el]["p"],
        "anchor_el_lightgbm": float(metrics.anchor_diff[el][metrics.models.index(lightgbm)]),
        "anchor_el_tabpfn": float(metrics.anchor_diff[el][metrics.models.index(el_anchor)]),
    }
    for metric, per_target in metrics.gap.items():
        for target in (uts, el):
            old, new = per_target[target]
            tag = "uts" if target == uts else "el"
            values[f"{metric}_{tag}_old"] = old
            values[f"{metric}_{tag}_new"] = new
    return values


def _check_assertions(values: dict[str, float], config: dict) -> None:
    """Refuse to draw when a headline number has drifted out of its band."""
    failures = []
    for key, bounds in config["assertions"].items():
        if key not in values:
            failures.append(f"{key}: not computed")
            continue
        low, high = bounds
        if not low <= values[key] <= high:
            failures.append(f"{key} = {values[key]:+.3f} outside [{low}, {high}]")
    if failures:
        raise AssertionError(
            f"{FIGURE_ID} numbers drifted from the YAML assertions:\n  " + "\n  ".join(failures)
        )


# --------------------------------------------------------------------------- #
# Panels
# --------------------------------------------------------------------------- #
def _draw_mae_row(fig, grid, config: dict, metrics: Metrics, row: int, panel: dict) -> plt.Axes:
    spec = config["rows"]["mae"]
    colors = config["colors"]
    target = panel["target"]
    old_key, new_key = metrics.cohorts

    axis = fig.add_subplot(grid[row, :])
    tick_labels = [m["label"] for m in config["models"]] + [config["llm"]["bar_label"]]
    positions = np.arange(len(config["models"]) + 1)
    width = spec["bar_width"]
    new_values = [metrics.value(target, new_key, m) for m in metrics.models] + [
        float(metrics.llm_new[target])
    ]
    old_values = [metrics.value(target, old_key, m) for m in metrics.models] + [
        float(metrics.llm_old[target])
    ]
    axis.bar(
        positions - width / 2,
        new_values,
        width=width,
        color=colors["new"],
        label=config["cohorts"]["new"]["label"],
    )
    axis.bar(
        positions + width / 2,
        old_values,
        width=width,
        color=colors["old"],
        label=config["cohorts"]["old"]["label"],
    )
    axis.set_xticks(positions)
    axis.set_xticklabels(tick_labels, fontsize=spec["tick_size"])
    axis.set_ylabel(
        config["targets"][target]["mae_ylabel"],
        fontsize=spec.get("ylabel_size", config["font"]["axis_label_size"]),
    )
    axis.set_title(
        config["texts"]["panel_titles"][panel["letter"]],
        loc="left",
        fontsize=spec["title_size"],
        fontweight="bold",
    )
    separator = spec["separator"]
    axis.axvline(
        len(metrics.models) - 0.5,
        color=separator["color"],
        lw=separator["linewidth"],
        ls=(0, tuple(separator["linestyle"])),
    )
    for label in axis.get_xticklabels():
        if label.get_text() == config["llm"]["bar_label"]:
            label.set_fontweight("bold")
    axis.set_ylim(0, max(new_values + old_values) * spec["ylim_headroom"])
    if panel.get("show_legend", row == 0):
        axis.legend(
            frameon=False,
            loc=spec["legend_loc"],
            bbox_to_anchor=spec.get("legend_bbox", (1.0, 1.0)),
            fontsize=spec.get("legend_size", config["font"]["legend_size"]),
            handlelength=spec.get("legend_handlelength", 1.4),
            handleheight=spec.get("legend_handleheight", 0.8),
            handletextpad=spec.get("legend_handletextpad", 0.6),
            labelspacing=spec.get("legend_labelspacing", 0.5),
        )
    return axis


def _draw_summary_row(fig, grid, config: dict, metrics: Metrics, row: int) -> dict[str, plt.Axes]:
    spec = config["rows"]["summary"]
    colors = config["colors"]
    targets = metrics.targets
    tick_labels = [config["targets"][t]["tick_label"] for t in targets]
    axes: dict[str, plt.Axes] = {}

    for column, panel in enumerate(spec["panels"]):
        axis = fig.add_subplot(grid[row, column])
        axes[panel["letter"]] = axis
        metric = panel["metric"]
        axis.set_xticks(spec["xticks"])
        axis.set_xticklabels(
            tick_labels,
            fontsize=spec.get("tick_size", config["font"]["tick_size"]),
            fontweight="bold",
        )
        axis.set_title(
            panel["title"], loc="left", fontsize=spec["title_size"], fontweight="bold"
        )
        axis.set_ylabel(panel["ylabel"], fontsize=spec["label_size"])

        if metric == "own_change":
            values = [metrics.summary(metric, t) for t in targets]
            axis.bar(spec["xticks"], values, width=panel["bar_width"], color=colors["neutral"])
            axis.axhline(0, color=colors["neutral"], lw=0.9)
            headroom = max(abs(v) for v in values) * panel["ylim_headroom"]
            axis.set_ylim(headroom * panel["ylim_bottom"], headroom)
            for position, value in zip(spec["xticks"], values):
                offset = panel["value_offset"] if value >= 0 else -panel["value_offset"]
                axis.text(
                    position,
                    value + offset,
                    f"{value:+.1f}%",
                    ha="center",
                    va="bottom" if value >= 0 else "top",
                    fontsize=spec["value_size"],
                    fontweight="bold",
                )
            continue

        # Panels d-f: one old/new bar pair per property.
        width = panel["bar_width"]
        pairs = [metrics.summary(metric, t) for t in targets]
        alpha = panel.get("alpha", 1.0)
        hatch = panel.get("hatch")
        edgecolor = panel.get("hatch_color", "none") if hatch else "none"
        axis.bar(
            np.array(spec["xticks"]) - width / 2,
            [old for old, _ in pairs],
            width=width,
            color=colors["old"],
            alpha=alpha,
            hatch=hatch,
            edgecolor=edgecolor,
            label=config["cohorts"]["old"]["label"],
        )
        axis.bar(
            np.array(spec["xticks"]) + width / 2,
            [new for _, new in pairs],
            width=width,
            color=colors["new"],
            alpha=alpha,
            hatch=hatch,
            edgecolor=edgecolor,
            label=config["cohorts"]["new"]["label"],
        )
        axis.axhline(0, color=colors["neutral"], lw=0.9)
        limit = max(abs(v) for pair in pairs for v in pair) * panel["ylim_headroom"]
        axis.set_ylim(-limit, limit)
        # Each value label stays attached to its own bar end and is pushed
        # outward by a full bar width, so the two labels of a pair never touch.
        nudge = width * panel.get("value_scale", spec.get("value_scale", 1.25))
        for position, (old, new) in zip(spec["xticks"], pairs):
            for offset, value, color in (
                (-nudge, old, colors["old"]),
                (nudge, new, colors["new"]),
            ):
                pad = limit * 0.05
                axis.text(
                    position + offset,
                    value + (pad if value >= 0 else -pad),
                    f"{value:+.1f}%",
                    ha="center",
                    va="bottom" if value >= 0 else "top",
                    fontsize=spec["value_size"],
                    color=color,
                    fontweight="bold",
                )
        pad_x = spec.get("xlim_pad", 0.6)
        axis.set_xlim(spec["xticks"][0] - pad_x, spec["xticks"][-1] + pad_x)
        if panel.get("caveat"):
            axis.text(
                0.5,
                -0.50,
                panel["caveat"],
                transform=axis.transAxes,
                ha="center",
                fontsize=config["font"]["small_size"],
                style="italic",
                color="#7a7971",
            )
    return axes


def _draw_noise_row(fig, grid, config: dict, metrics: Metrics, row: int) -> dict[str, plt.Axes]:
    spec = config["rows"]["noise"]
    colors = config["colors"]
    rng = np.random.default_rng(spec["rng_seed"])
    axes: dict[str, plt.Axes] = {}

    for column, panel in enumerate(spec["panels"]):
        axis = fig.add_subplot(grid[row, 2 * column : 2 * column + 2])
        axes[panel["letter"]] = axis
        target = panel["target"]
        noise = metrics.noise[target]
        own = metrics.own_change[target]
        values = noise["pct"]

        jitter = rng.uniform(-spec["jitter"], spec["jitter"], size=len(values))
        axis.scatter(
            np.zeros(len(values)) + jitter,
            values,
            s=spec["dot_size"],
            color=colors["grey"],
            edgecolor=colors["grey_edge"],
            linewidth=spec["dot_edgewidth"],
            zorder=3,
        )
        axis.axhline(noise["mean"], color=colors["neutral"], lw=0.9, ls=(0, (4, 2)))
        axis.axhspan(
            noise["mean"] - noise["sd"],
            noise["mean"] + noise["sd"],
            color=colors["grey"],
            alpha=spec["band_alpha"],
            zorder=0,
        )
        axis.scatter(
            [spec["llm_x"]],
            [own],
            s=spec["llm_marker_size"],
            marker="D",
            color=colors["new"],
            edgecolor=colors["text"],
            linewidth=spec["llm_marker_edgewidth"],
            zorder=4,
        )
        y_pos = own + panel.get("llm_y_offset", 0.0)
        va = panel.get("llm_va", "center")
        axis.text(
            panel.get("llm_label_x", spec["llm_label_x"]),
            y_pos,
            spec["llm_note"].format(z=noise["z"]),
            ha="left",
            va=va,
            fontsize=spec["llm_label_size"],
            fontweight="bold",
            color=colors["new"],
        )
        axis.set_ylim(
            min(values.min(), own) - noise["sd"] * spec["band_headroom"],
            max(values.max(), own) + noise["sd"] * spec["band_headroom"],
        )
        axis.set_xlim(*spec["xlim"])
        axis.set_xticks([])
        axis.set_ylabel(
            "% change in MAE,\npost- vs. pre-Dec-2025", fontsize=spec["label_size"]
        )
        axis.set_title(
            config["texts"]["panel_titles"][panel["letter"]],
            loc="left",
            fontsize=spec["title_size"],
            fontweight="bold",
            pad=spec["title_pad"],
        )
        if spec.get("note"):
            axis.text(
                0.02,
                0.03,
                spec["note"].format(mean=noise["mean"], sd=noise["sd"]),
                transform=axis.transAxes,
                fontsize=spec["mean_note_size"],
                color=colors["grey_edge"],
                va="bottom",
            )
    return axes


def _draw_anchor_row(fig, grid, config: dict, metrics: Metrics, row: int) -> dict[str, plt.Axes]:
    spec = config["rows"]["anchors"]
    colors = config["colors"]
    axes: dict[str, plt.Axes] = {}
    specs = {item["id"]: item for item in config["models"]}
    accents = {"purple": colors["purple"], "teal": colors["teal"]}

    for column, panel in enumerate(spec["panels"]):
        axis = fig.add_subplot(grid[row, 2 * column : 2 * column + 2])
        axes[panel["letter"]] = axis
        target = panel["target"]
        diffs = metrics.anchor_diff[target]
        order = np.argsort(diffs)
        positions = np.arange(len(order))

        for position, index in zip(positions, order):
            model = metrics.models[index]
            model_spec = specs[model]
            accent = accents.get(model_spec.get("accent"))
            color = accent or colors["grey"]
            face = color if accent else colors["grey"]
            axis.scatter(
                diffs[index],
                position,
                s=spec["accent_dot_size"] if accent else spec["dot_size"],
                color=face,
                marker=model_spec.get("marker", "o"),
                edgecolor=colors["text"] if accent else colors["grey_edge"],
                linewidth=spec["dot_edgewidth"],
                zorder=3,
            )
            axis.text(
                spec["label_x"],
                position,
                model_spec["short"],
                transform=axis.get_yaxis_transform(),
                ha="right",
                va="center",
                fontsize=spec["label_size"],
                fontweight="bold" if accent else "normal",
                color=color if accent else "#3a3a36",
            )

        mean = float(diffs.mean())
        axis.axvline(0, color=colors["neutral"], lw=1.0, zorder=1)
        axis.axvline(mean, color=colors["neutral"], lw=0.9, ls=(0, (4, 2)), zorder=1)
        axis.set_yticks([])
        axis.set_ylim(-0.8, len(order) - 0.2)
        low, high = min(float(diffs.min()), 0.0), max(float(diffs.max()), 0.0)
        pad = (high - low) * spec["xlim_headroom"]
        axis.set_xlim(low - pad, high + pad)
        axis.set_xlabel(
            spec["xlabel"],
            fontsize=spec.get("xlabel_size", spec["label_size"]),
        )
        axis.set_title(
            config["texts"]["panel_titles"][panel["letter"]],
            loc="left",
            fontsize=spec["title_size"],
            fontweight="bold",
            pad=spec["title_pad"],
        )
        axis.spines["left"].set_visible(False)
        axis.text(
            mean,
            len(order) - 0.25,
            f"mean {mean:+.1f}",
            ha="center",
            va="bottom",
            fontsize=spec["mean_note_size"],
            color=colors["neutral"],
        )

    # The 11 model names are set as free-standing labels left of the spine, so
    # this row gets its own left edge instead of the narrower global one.
    if spec.get("left"):
        right = config["layout"]["right"]
        gap = spec.get("wspace", config["layout"]["wspace"])
        axis_w = (right - spec["left"]) / (2 + gap)
        for column, panel in enumerate(spec["panels"]):
            box = axes[panel["letter"]].get_position()
            axes[panel["letter"]].set_position(
                [spec["left"] + column * axis_w * (1 + gap), box.y0, axis_w, box.height]
            )
    return axes


def _add_footnote(fig, config: dict, metrics: Metrics) -> None:
    conf = config["texts"]
    if not conf.get("footnote"):
        return
    uts, el = metrics.targets[0], metrics.targets[1]
    el_anchor = config["targets"][el]["fixed_best"]
    knobs = {
        "n": metrics.n,
        "sd_uts": metrics.noise[uts]["sd"],
        "sd_el": metrics.noise[el]["sd"],
        "z_uts": metrics.noise[uts]["z"],
        "z_el": metrics.noise[el]["z"],
        "p_el": metrics.noise[el]["p"],
        "dof": metrics.noise[el]["dof"],
        "anchor_el_lgbm": metrics.anchor_diff[el][metrics.models.index("lightgbm")],
        "anchor_el_tabpfn": metrics.anchor_diff[el][metrics.models.index(el_anchor)],
        "el_lightgbm_change": metrics.pct_change[el][metrics.models.index("lightgbm")],
        "el_tabpfn_drop": abs(metrics.pct_change[el][metrics.models.index(el_anchor)]),
    }
    spot = config["layout"].get("footnote", {"x": 0.085, "y": 0.02})
    lines = [line.strip() for line in conf["footnote"].splitlines() if line.strip()]
    fig.text(
        spot["x"],
        spot["y"],
        "\n".join(lines).format(**knobs),
        ha="left",
        fontsize=config["font"]["note_size"],
        color="#3a3a36",
        style="italic",
    )


# --------------------------------------------------------------------------- #
# Figure assembly
# --------------------------------------------------------------------------- #
def build_figure(config: dict, table: pd.DataFrame) -> plt.Figure:
    _style(config)
    metrics = Metrics(table, config)
    _check_assertions(_assertion_values(metrics, config), config)

    canvas, layout, colors = config["canvas"], config["layout"], config["colors"]
    fig = plt.figure(
        figsize=(canvas["width_mm"] / 25.4, canvas["height_mm"] / 25.4),
        facecolor=canvas["facecolor"],
    )
    grid = fig.add_gridspec(
        5,
        4,
        height_ratios=layout["height_ratios"],
        left=layout["left"],
        right=layout["right"],
        top=layout["top"],
        bottom=layout["bottom"],
        hspace=layout["hspace"],
        wspace=layout["wspace"],
    )

    for row, panel in enumerate(config["rows"]["mae"]["panels"]):
        _draw_mae_row(fig, grid, config, metrics, row, panel)
    summary_axes = _draw_summary_row(fig, grid, config, metrics, row=2)
    _draw_noise_row(fig, grid, config, metrics, row=3)
    _draw_anchor_row(fig, grid, config, metrics, row=4)

    # Cohort key: only drawn if explicitly enabled in layout.legend
    if layout.get("legend", {}).get("enabled", False):
        anchor_y = summary_axes[config["rows"]["summary"]["panels"][-1]["letter"]].get_position().y0
        fig.legend(
            [
                Patch(facecolor=colors["old"]),
                Patch(facecolor=colors["new"]),
            ],
            [config["cohorts"]["old"]["label"], config["cohorts"]["new"]["label"]],
            loc="center",
            ncol=1,
            frameon=False,
            fontsize=config["font"]["legend_size"],
            bbox_to_anchor=(layout["legend"]["x"], anchor_y + layout["legend"]["dy"]),
        )

    if config["texts"].get("suptitle"):
        fig.suptitle(
            config["texts"]["suptitle"].format(n=metrics.n),
            fontsize=config["texts"]["suptitle_size"],
            fontweight="bold",
            y=layout.get("suptitle_y", 0.99),
        )
    _add_footnote(fig, config, metrics)
    return fig


def render(
    output: Path | None = None,
    config_path: Path | None = None,
    dpi: int = 600,
) -> Path:
    config = load_config(config_path)
    target = (output or FIGURE_DIR / "reproduced" / f"{FIGURE_ID}.png").resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    dpi = dpi or config["canvas"]["dpi"]
    fig = build_figure(config, load_source_data(config))
    fig.savefig(
        target,
        dpi=dpi,
        format="png",
        facecolor=config["canvas"]["facecolor"],
        bbox_inches="tight",
    )
    plt.close(fig)
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dpi", type=int, default=600)
    args = parser.parse_args()
    print(render(args.output, args.config, args.dpi))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
