"""Render upgraded Fig 1-5 strictly from Set-SA-BO campaign evidence, with panel source tables."""

from __future__ import annotations

import argparse
import json
import math
import os
import textwrap
from itertools import pairwise
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

from campaign.naming import method_label
from scripts._shared.io import atomic_csv, atomic_json, sha256
from scripts.campaign.figure_data import (
    paired_effects,
    paired_strategy_effects,
    resolve_policies,
    seed_summary,
)

DEFAULT_CONFIG = Path("configs/campaign/figures.yaml")
FALLBACK_COLORS = [
    "#332288", "#88CCEE", "#44AA99", "#117733", "#999933", "#DDCC77", "#CC6677", "#882255", "#AA4499",
]
FALLBACK_LINESTYLES = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1))]
FALLBACK_MARKERS = ["o", "s", "^", "v", "D", "P", "X", "*", "h", "p"]

COLORS = {
    "random": "#7F7F7F",
    "greedy": "#8C564B",
    "ei": "#0072B2",
    "ucb": "#17BECF",
    "ei_global": "#E69F00",
    "set_ry_grid": "#BC80BD",
    "set_ry": "#8E44AD",
    "set_ry_bidir": "#332288",
    "set_rx": "#009E73",
    "set_rx_fixed": "#E7298A",
    "set_sa_bo": "#D62728",
    "raw": "#4E667D",
    "global": "#B99561",
    "legacy_severity": "#C1A3A0",
    "weighted": "#7D9BB5",
    "asymmetric": "#267D72",
    "rf": "#4E667D",
    "gp": "#8E44AD",
    "catboost_ensemble": "#E69F00",
    "ry_weighted_ensemble": "#009E73",
    "ridge": "#17BECF",
}
LABELS = {
    "random": "Random",
    "greedy": "Greedy",
    "ei": "BO-EI",
    "ucb": "BO-UCB",
    "ei_global": "Global recalibration",
    "set_ry_grid": "Set-Ry (grid CV)",
    "set_ry": "Set-Ry calibration",
    "set_ry_bidir": "Set-Ry bidirectional",
    "set_rx": "Set-Rx coverage",
    "set_rx_fixed": "Fixed Set-Rx",
    "set_sa_bo": "Full Set-SA-BO",
    "raw": "Raw",
    "global": "Global",
    "legacy_severity": "Prior severity",
    "weighted": "Weighted",
    "asymmetric": "Asymmetric",
    "rf": "RF",
    "gp": "GP",
    "catboost_ensemble": "CatBoost",
    "ry_weighted_ensemble": "Ry ensemble (B)",
    "ridge": "Ridge",
}
CORE_CURVE_STYLES = {
    "set_sa_bo": {"color": "#D62728", "ls": "-", "marker": "o", "lw": 1.85},
    "set_rx_fixed": {"color": "#E7298A", "ls": ":", "marker": "X", "lw": 1.25},
    "set_rx": {"color": "#009E73", "ls": "-.", "marker": "P", "lw": 1.30},
    "set_ry_grid": {"color": "#BC80BD", "ls": ":", "marker": "<", "lw": 1.25},
    "set_ry": {"color": "#8E44AD", "ls": "--", "marker": "D", "lw": 1.35},
    "set_ry_bidir": {"color": "#332288", "ls": (0, (4, 1.5)), "marker": "h", "lw": 1.35},
    "ei_global": {"color": "#E69F00", "ls": (0, (3, 1, 1, 1)), "marker": "p", "lw": 1.25},
    "ucb": {"color": "#17BECF", "ls": "-.", "marker": "s", "lw": 1.25},
    "ei": {"color": "#0072B2", "ls": "-", "marker": "^", "lw": 1.45},
    "greedy": {"color": "#8C564B", "ls": "--", "marker": "v", "lw": 1.15},
    "random": {"color": "#7F7F7F", "ls": ":", "marker": "d", "lw": 1.05},
}
BAR_HIGHLIGHT = "#E69F00"
BAR_BASELINE = "#6BAED6"

FACTORIAL = ["ei", "set_ry", "set_rx", "set_sa_bo"]
STRATEGIES = [
    "random",
    "greedy",
    "ei",
    "ucb",
    "ei_global",
    "set_ry_grid",
    "set_ry",
    "set_ry_bidir",
    "set_rx",
    "set_rx_fixed",
    "set_sa_bo",
]
CORE_COMPARISON = list(STRATEGIES)
PRIMARY_TASKS = ["Ti-UTS", "Steel-UTS", "Al-UTS"]
AUXILIARY_TASKS = ["Ti-El", "Steel-El", "Matbench Steel-YS", "Matbench-mp-gap-OFM"]
NON_EI_STRATEGIES = [policy for policy in STRATEGIES if policy != "ei"]


def _short_task(task: str) -> str:
    return (
        task.replace("Matbench-mp-gap-OFM", "mp-gap (OFM)")
        .replace("Matbench Steel-YS", "Steel-YS")
        .replace("Matbench-", "MB-")
        .replace("-OFM", " (OFM)")
        .replace("-Comp", " (Comp)")
    )


def policy_label(policy: str) -> str:
    return LABELS.get(policy) or method_label(policy)


def policy_color(policy: str, index: int = 0) -> str:
    return COLORS.get(policy) or FALLBACK_COLORS[index % len(FALLBACK_COLORS)]


def policy_style(policy: str, index: int = 0) -> dict[str, Any]:
    if policy in CORE_CURVE_STYLES:
        return CORE_CURVE_STYLES[policy]
    return {
        "color": policy_color(policy, index),
        "ls": FALLBACK_LINESTYLES[index % len(FALLBACK_LINESTYLES)],
        "marker": FALLBACK_MARKERS[index % len(FALLBACK_MARKERS)],
        "lw": 1.20,
    }
METHODS = ["raw", "global", "legacy_severity", "weighted", "asymmetric"]
ALL_SCENARIOS = ["random", "S1", "S2", "S3"]
SCENARIO_TITLES = {
    "random": "Random (ID)",
    "S1": "S1 (Target shift)",
    "S2": "S2 (Cluster shift)",
    "S3": "S3 (Compound shift)",
}
SCENARIO_COLORS = {
    "random": "#7F8C8D",
    "S1": "#4E667D",
    "S2": "#B99561",
    "S3": "#267D72",
}


def _style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 7,
        "axes.labelsize": 7,
        "axes.titlesize": 8,
        "xtick.labelsize": 6,
        "ytick.labelsize": 6,
        "legend.fontsize": 6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "lines.linewidth": 1.2,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "legend.frameon": False,
    })


def _panel(ax: Any, letter: str, title: str, *, xlabel: str = "", ylabel: str = "") -> None:
    ax.set_title(title, loc="left", pad=8)
    ax.text(-0.14, 1.08, letter, transform=ax.transAxes, fontsize=9, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.tick_params(direction="out", length=3)


def _curve(
    ax: Any,
    summary: pd.DataFrame,
    x: str,
    *,
    key: str = "policy",
    order: list[str] | None = None,
    steps: bool = False,
    core_style: bool = False,
) -> None:
    order = order or list(summary[key].unique())
    for index, method in enumerate(order):
        part = summary.loc[summary[key].eq(method)].sort_values(x)
        if part.empty:
            continue
        if core_style:
            st = policy_style(method, index)
            every = max(1, len(part) // 7)
            line, = ax.plot(
                part[x],
                part["mean"],
                label=policy_label(method),
                color=st["color"],
                linestyle=st["ls"],
                linewidth=st["lw"],
                marker=st["marker"],
                markersize=2.8,
                markevery=every,
                drawstyle="steps-post" if steps else "default",
            )
        else:
            color = policy_color(method, index)
            line, = ax.plot(
                part[x],
                part["mean"],
                label=policy_label(method),
                color=color,
                drawstyle="steps-post" if steps else "default",
            )
        ax.fill_between(
            part[x],
            part.ci_low,
            part.ci_high,
            color=line.get_color(),
            alpha=0.12,
            linewidth=0,
            step="post" if steps else None,
        )


def _active_scenarios(frame: pd.DataFrame) -> list[str]:
    present = set(frame["scenario"].dropna().unique())
    return [s for s in ALL_SCENARIOS if s in present]


class FigureEvidence:
    def __init__(self, config_path: Path, output: Path | None = None):
        self.config_path = config_path
        self.config = yaml.safe_load(config_path.read_text(encoding="utf-8-sig"))
        if "simulation_output" in self.config or "simulation_bundles" in self.config:
            raise ValueError("Main figures.yaml must reference campaign data only, not simulation")
        self.diagnostic_bundle = Path(self.config["diagnostic_bundle"])
        self.output = output or Path(self.config["figure_root"])
        self.campaign_config_path = Path(self.config["campaign_config"])
        self.campaign_config = yaml.safe_load(
            self.campaign_config_path.read_text(encoding="utf-8-sig")
        )
        self.campaign_root = Path(self.config["campaign_output"])
        if self.campaign_root != Path(self.campaign_config["output"]):
            raise ValueError("Figure and campaign configurations point to different output roots")
        self.output.mkdir(parents=True, exist_ok=True)
        self.sources: dict[str, str] = {}
        self.panels: dict[int, dict[str, Any]] = {}
        self.captions: dict[int, str] = {}

    def read(self, path: Path, **kwargs: Any) -> pd.DataFrame:
        frame = pd.read_csv(path, **kwargs)
        self.sources[path.as_posix()] = sha256(path)
        return frame

    def bundle(self, directory: Path) -> dict[str, Any]:
        path = directory / "manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        self.sources[path.as_posix()] = sha256(path)
        if manifest["status"] != "complete":
            raise ValueError(f"Figure inputs are unfinished: {directory}")
        if "expected_runs" in manifest and manifest["expected_runs"] != manifest["finished_runs"]:
            raise ValueError(f"Figure inputs have missing runs: {directory}")
        return manifest

    def campaign(self) -> tuple[Path, pd.DataFrame, pd.DataFrame]:
        path = self.campaign_config_path
        directory = self.campaign_root
        manifest = self.bundle(directory)
        if manifest["seeds"] != self.config["seeds"]:
            raise ValueError("Campaign seed scope differs from the figure contract")
        self.sources[path.as_posix()] = sha256(path)
        metrics = self.read(directory / "diagnostics/metrics.csv")
        rounds = self.read(directory / "data/rounds.csv")
        return directory, metrics, rounds

    def task_order(self) -> list[str]:
        path = self.campaign_config_path
        matrix = self.campaign_config
        self.sources[path.as_posix()] = sha256(path)
        tasks = []
        for value in matrix["task_configs"]:
            task_path = Path(value)
            task = yaml.safe_load(task_path.read_text(encoding="utf-8-sig"))
            self.sources[task_path.as_posix()] = sha256(task_path)
            tasks.append(task["task_id"])
        return tasks

    def policy_order(self, frame: pd.DataFrame | None = None) -> list[str]:
        configured = list(self.campaign_config["policies"])
        if frame is None:
            return configured
        return resolve_policies(frame, configured)

    def table(self, number: int, panel: str, frame: pd.DataFrame, meaning: str) -> pd.DataFrame:
        path = self.output / "source_data" / f"fig{number}_{panel}.csv"
        atomic_csv(path, frame)
        self.panels.setdefault(number, {})[panel] = {
            "table": path.relative_to(self.output).as_posix(),
            "rows": len(frame),
            "sha256": sha256(path),
            "meaning": meaning,
        }
        return frame

    def save(self, number: int, fig: Any, caption: str) -> None:
        validation = self.config.get("validation_only", False)
        if validation:
            fig.suptitle("Workflow validation: reduced runs, not manuscript results", fontsize=8)
            caption = (
                "Workflow validation only. This layout uses reduced real-data runs; "
                "actual seeds and inputs remain in panel source tables and manifests."
            )
        path = self.output / f"fig{number}.png"
        temporary = self.output / f"fig{number}.tmp.png"
        fig.savefig(temporary, dpi=600)
        plt.close(fig)
        with Image.open(temporary) as image:
            if min(image.info.get("dpi", (0, 0))) < 599:
                raise ValueError(f"Unexpected figure resolution: {temporary}")
            size = image.size
        os.replace(temporary, path)
        self.captions[number] = caption
        atomic_json(
            self.output / f"fig{number}_manifest.json",
            {
                "schema_version": 1,
                "status": "complete",
                "figure": path.name,
                "scope": "workflow_validation" if validation else "manuscript",
                "sha256": sha256(path),
                "pixels": size,
                "dpi": 600,
                "width_mm": 183,
                "backend": "Python_matplotlib",
                "panels": self.panels[number],
                "input_hashes": self.sources,
                "config_sha256": sha256(self.config_path),
                "plot_script_sha256": sha256(Path(__file__)),
                "summary_script_sha256": sha256(Path("scripts/campaign/figure_data.py")),
                "caption": caption,
            },
        )
        complete = []
        captions = []
        for figure in range(1, 6):
            record = self.output / f"fig{figure}_manifest.json"
            if record.exists():
                manifest = json.loads(record.read_text(encoding="utf-8"))
                complete.append(figure)
                captions.append(f"## Fig. {figure}\n\n{manifest['caption']}\n")
        (self.output / "CAPTIONS.md").write_text("\n".join(captions), encoding="utf-8")
        atomic_json(
            self.output / "manifest.json",
            {
                "schema_version": 1,
                "status": "validation_only"
                if validation
                else "complete"
                if len(complete) == 5
                else "in_progress",
                "completed_figures": complete,
                "required_figures": list(range(1, 6)),
                "reproduce": "python -B -m scripts.campaign.plot_main",
                "format": "PNG_only",
                "dpi": 600,
            },
        )
        print(f"Rendered {path}", flush=True)


def figure_one(evidence: FigureEvidence) -> None:
    task_ids = evidence.task_order()
    matrix_path = evidence.campaign_root / "data/initial_design.csv"
    initial = evidence.read(matrix_path)
    expected_cases = sum(initial.loc[initial.task_id.eq(t), "case"].nunique() for t in task_ids)
    if initial.task_id.nunique() != len(task_ids) or len(initial) != expected_cases * len(evidence.config["seeds"]):
        raise ValueError("Figure 1 requires the configured initial-design matrix")

    strategy_text = {
        "random": ("Acquisition baselines", "Uniform sampling from the unmeasured pool"),
        "greedy": ("Acquisition baselines", "Rank candidates by predicted mean mu"),
        "ei": ("Acquisition baselines", "Expected improvement from mu and sigma"),
        "ucb": ("Acquisition baselines", "Upper confidence bound: mu + 1.0 sigma"),
        "ei_global": ("Uncertainty calibration", "Expected improvement with one global sigma scale"),
        "set_ry_grid": ("Uncertainty calibration", "EI after Ry calibration (7-point grid CV)"),
        "set_ry": ("Uncertainty calibration", "Expected improvement after Ry target-shift correction"),
        "set_ry_bidir": ("Uncertainty calibration", "EI after bidirectional signed Ry calibration"),
        "set_rx": ("Set-level spatial coverage", "EI and adaptive Rx batch coverage; weight up to 0.35"),
        "set_rx_fixed": ("Set-level spatial coverage", "EI and fixed Rx batch coverage; weight 0.25"),
        "set_sa_bo": ("Set-level spatial coverage", "Ry-adjusted EI with adaptive Rx batch coverage"),
    }
    custom_descriptions = evidence.campaign_config.get("policy_descriptions") or {}
    policies = evidence.policy_order()
    strategy_rows = []
    for policy in policies:
        if policy in strategy_text:
            group, rule = strategy_text[policy]
        else:
            group = "Added / custom strategies"
            rule = custom_descriptions.get(policy, f"Configured acquisition policy: {policy}")
        strategy_rows.append({
            "policy": policy,
            "method": policy_label(policy),
            "comparison_group": group,
            "selection_rule": rule,
        })

    tasks = []
    n_seeds = len(evidence.config["seeds"])
    n_models = len(evidence.campaign_config["models"])
    n_policies = len(policies)
    for task_path in evidence.campaign_config["task_configs"]:
        path = Path(task_path)
        task = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
        evidence.sources[path.as_posix()] = sha256(path)
        task_initial = initial.loc[initial.task_id.eq(task["task_id"])]
        roles = sorted(set(task["data"]["feature_roles"].values()))
        tasks.append({
            "task_id": task["task_id"],
            "target": task["data"]["target"],
            "feature_roles": "+".join(roles),
            "task_group": (
                "Primary UTS"
                if task["task_id"] in PRIMARY_TASKS
                else "Matbench (OFM)"
                if task["task_id"].startswith("Matbench") and "OFM" in task["task_id"]
                else "Matbench (Composition)"
                if task["task_id"].startswith("Matbench")
                else "Auxiliary Alloy"
            ),
            "cases": task_initial.case.nunique(),
            "scenarios": task_initial.scenario.nunique(),
            "paired_seeds": task_initial.seed.nunique(),
        })
    n_cases = sum(row["cases"] for row in tasks)
    n_runs = n_cases * n_seeds * n_models * n_policies
    if [row["task_id"] for row in tasks] != task_ids or initial.seed.nunique() != n_seeds:
        raise ValueError("Figure 1 task identities or seed counts differ from the matrix")

    campaign_design = pd.DataFrame([
        {"dimension": "Non-HEA benchmark tasks (Alloys + Band Gap OFM)", "count": len(tasks)},
        {"dimension": "Task/scenario cases (random, S1, S2, S3)", "count": n_cases},
        {"dimension": "Paired seeds per case", "count": n_seeds},
        {"dimension": "Surrogate models", "count": n_models},
        {"dimension": "Candidate-selection strategies", "count": n_policies},
        {"dimension": "Configured campaign runs", "count": n_runs},
    ])

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(183 / 25.4, 150 / 25.4),
        gridspec_kw={"height_ratios": [0.9, 2.0, 0.6]},
        layout="constrained",
    )
    ax = axes[0]
    _panel(ax, "a", "Shared closed-loop evaluation")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    nodes = [
        (0.015, 0.22, 0.155, 0.55, "Labelled set L_t\nCandidate pool U_t", "#E8EDF0"),
        (0.215, 0.22, 0.155, 0.55, "Fit the same\nRF or CatBoost model", "#EDE7F2"),
        (0.415, 0.22, 0.155, 0.55, "Predict mean mu\nand uncertainty sigma", "#EDE7F2"),
        (0.615, 0.22, 0.155, 0.55, f"Apply one of {n_policies}\nselection strategies", "#E5F0EB"),
        (0.815, 0.22, 0.17, 0.55, "Measure a batch\nand update both sets", "#E5F0EB"),
    ]
    for x, y, width, height, text, color in nodes:
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                width,
                height,
                boxstyle="round,pad=0.008,rounding_size=0.008",
                facecolor=color,
                edgecolor="#BCC8CF",
                linewidth=0.6,
            )
        )
        ax.text(x + width / 2, y + height / 2, text, ha="center", va="center", fontsize=6.6)
    for left, right in pairwise(nodes):
        start = (left[0] + left[2] + 0.006, 0.495)
        end = (right[0] - 0.006, 0.495)
        ax.add_patch(
            FancyArrowPatch(
                start, end, arrowstyle="-|>", mutation_scale=7, color="#647786", linewidth=0.8
            )
        )
    ax.text(
        0.5,
        0.04,
        "Matched starting sets, model fits, and budgets across Random (ID) and S1/S2/S3 (OOD) splits",
        ha="center",
        va="bottom",
        fontsize=6.1,
        color="#455663",
    )
    evidence.table(
        1,
        "a",
        pd.DataFrame([
            {
                "step": index + 1,
                "x": x,
                "y": y,
                "width": width,
                "height": height,
                "operation": text,
                "color": color,
            }
            for index, (x, y, width, height, text, color) in enumerate(nodes)
        ]),
        "Schematic steps of the shared sequential design loop",
    )

    ax = axes[1]
    _panel(ax, "b", f"{n_policies} configured strategies compared under matched pools")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    group_specs = [
        ("Acquisition baselines", "#E8EDF0"),
        ("Uncertainty calibration", "#EDE7F2"),
        ("Set-level spatial coverage", "#E5F0EB"),
        ("Added / custom strategies", "#F3EEE6"),
    ]
    grouped: list[tuple[str, list[str], str]] = []
    for title, color in group_specs:
        members = [row["policy"] for row in strategy_rows if row["comparison_group"] == title]
        if members:
            grouped.append((title, members, color))
    descriptions = {row["policy"]: row["selection_rule"] for row in strategy_rows}
    n_groups = max(1, len(grouped))
    col_width = (0.99 - 0.005 * (n_groups + 1)) / n_groups
    for g_idx, (title, methods, color) in enumerate(grouped):
        x = 0.005 + g_idx * (col_width + 0.005)
        ax.text(
            x + 0.008,
            0.93,
            title,
            ha="left",
            va="center",
            fontsize=6.8,
            fontweight="bold",
            color="#344854",
        )
        ax.plot([x + 0.008, x + col_width - 0.008], [0.865, 0.865], color="#AAB8BF", lw=0.55)
        n_m = len(methods)
        row_gap = min(0.25, 0.78 / max(n_m, 1))
        height = min(0.155, row_gap * 0.80)
        start_y = 0.79
        for index, policy in enumerate(methods):
            y = start_y - index * row_gap
            ax.add_patch(
                FancyBboxPatch(
                    (x + 0.008, y - height / 2),
                    col_width - 0.016,
                    height,
                    boxstyle="round,pad=0.006,rounding_size=0.006",
                    facecolor=color,
                    edgecolor="#C3CDD1",
                    linewidth=0.45,
                )
            )
            ax.text(
                x + 0.017,
                y + height * 0.16,
                policy_label(policy),
                ha="left",
                va="center",
                fontsize=6.1,
                fontweight="bold",
                color=policy_color(policy, index),
            )
            ax.text(
                x + 0.017,
                y - height * 0.21,
                descriptions[policy],
                ha="left",
                va="center",
                fontsize=5.0,
                color="#35434B",
            )
    evidence.table(
        1,
        "b",
        pd.DataFrame(strategy_rows),
        "Configured policy labels, comparison families and selection definitions",
    )

    ax = axes[2]
    _panel(ax, "c", f"Campaign design ({len(tasks)} Tasks: Alloys + Matbench)")
    ax.axis("off")
    ax.text(
        0.01,
        0.60,
        f"{len(tasks)} tasks   x   {n_cases} cases   x   {n_seeds} seeds   x   {n_models} models   "
        f"x   {n_policies} strategies   =   {n_runs:,} runs",
        transform=ax.transAxes,
        ha="left",
        va="center",
        fontsize=8,
        fontweight="bold",
        color="#304651",
    )
    wrapped_tasks = textwrap.fill("Tasks: " + " | ".join(task_ids), width=92)
    ax.text(
        0.01,
        0.22,
        wrapped_tasks,
        transform=ax.transAxes,
        ha="left",
        va="center",
        fontsize=5.4,
        color="#526671",
    )
    evidence.table(
        1,
        "c",
        pd.DataFrame(tasks),
        "Task identities, target columns, feature roles and case/seed counts",
    )
    evidence.table(
        1,
        "c_design",
        campaign_design,
        "Run-count factors for the configured campaign matrix",
    )
    evidence.save(
        1,
        fig,
        f"Figure 1 | Set-SA-BO campaign design. a, Shared sequential update loop across {len(tasks)} "
        f"non-HEA tasks. b, {n_policies} configured strategies spanning acquisition baselines, "
        "uncertainty calibration, set-level spatial coverage, and any added policies. "
        f"c, Full matrix comprises {n_cases} cases across active splits, {n_seeds} "
        f"paired seeds, {n_models} surrogate families and {n_policies} strategies ({n_runs:,} runs).",
    )


def figure_two(evidence: FigureEvidence) -> None:
    """Upgraded Fig. 2: 3-col normalized bar scorecard + 4-scenario trajectories across all active policies."""
    directory, metrics, rounds = evidence.campaign()
    coverage_df = evidence.read(directory / "diagnostics/frontier_coverage.csv")
    scenarios = _active_scenarios(rounds)
    all_tasks = evidence.task_order()
    active_policies = evidence.policy_order(metrics)
    scorecard_order = [
        *[p for p in reversed(active_policies) if p == "set_sa_bo"],
        *[p for p in reversed(active_policies) if p != "set_sa_bo"],
    ]

    # Panel a: Multi-metric normalized [0, 1] scorecard across OOD (S1/S2/S3) for all active strategies
    ood_scenarios = [s for s in ("S1", "S2", "S3") if s in set(metrics["scenario"])] or scenarios
    ood_metrics = metrics.loc[metrics.scenario.isin(ood_scenarios) & metrics.policy.isin(active_policies)].copy()
    ood_rounds = rounds.loc[rounds.scenario.isin(ood_scenarios) & rounds.policy.isin(active_policies)].copy()
    last_round = ood_rounds.sort_values("round").groupby(
        ["task_id", "model_id", "acquisition_rule", "case", "seed", "policy"], as_index=False
    ).last()

    auc_seed = (
        ood_metrics.groupby(["task_id", "seed", "policy"], observed=True)["normalized_discovery_auc"]
        .mean()
        .groupby(["seed", "policy"])
        .mean()
        .groupby("policy")
        .mean()
    )
    hit_seed = (
        last_round.groupby(["task_id", "seed", "policy"], observed=True)["top_fraction_found"]
        .mean()
        .groupby(["seed", "policy"])
        .mean()
        .groupby("policy")
        .mean()
    )
    cov_policy = (
        coverage_df.loc[coverage_df.policy.isin(active_policies)]
        .groupby(["task_id", "policy"], observed=True)["coverage_90"]
        .mean()
        .groupby("policy")
        .mean()
    )
    scorecard = pd.DataFrame({
        "policy": scorecard_order,
        "method": [policy_label(p) for p in scorecard_order],
        "discovery_auc": [float(auc_seed.get(p, np.nan)) for p in scorecard_order],
        "final_top5_recall": [float(hit_seed.get(p, np.nan)) for p in scorecard_order],
        "interval_coverage_90": [float(cov_policy.get(p, np.nan)) for p in scorecard_order],
    })
    evidence.table(
        2,
        "a",
        scorecard,
        f"Multi-metric scorecard comparing all {len(scorecard_order)} configured strategies across OOD scenarios",
    )

    fig_h_mm = max(160, 118 + 5.2 * len(scorecard_order))
    fig = plt.figure(figsize=(220 / 25.4, fig_h_mm / 25.4), layout="constrained")
    gs = fig.add_gridspec(2, 3, width_ratios=[1.95, 1.0, 1.0], height_ratios=[1.0, 1.0])

    # Subgrid inside gs[:, 0] for the 3-column horizontal bar scorecard
    bar_gs = gs[:, 0].subgridspec(1, 3, wspace=0.22)
    bar_cols = [
        ("discovery_auc", "Discovery\nAUC"),
        ("final_top5_recall", "Top-5%\nRecall"),
        ("interval_coverage_90", "90%\nCoverage"),
    ]
    y_pos = np.arange(len(scorecard_order))
    bar_colors = [BAR_HIGHLIGHT if p == "set_sa_bo" else BAR_BASELINE for p in scorecard_order]
    for idx, (col_key, col_title) in enumerate(bar_cols):
        bax = fig.add_subplot(bar_gs[0, idx])
        vals = scorecard[col_key].to_numpy(dtype=float)
        bax.barh(y_pos, vals, color=bar_colors, height=0.62, edgecolor="#3C4852", linewidth=0.4)
        for row_i, v in enumerate(vals):
            if np.isfinite(v):
                if v >= 0.48:
                    xpos, ha = v - 0.04, "right"
                else:
                    xpos, ha = v + 0.04, "left"
                bax.text(xpos, row_i, f"{v:.2f}", va="center", ha=ha, fontsize=5.5, color="#1A242B", fontweight="bold" if row_i == 0 else "normal")
        if col_key == "interval_coverage_90":
            bax.axvline(0.90, color="#444444", linestyle="--", linewidth=0.7)
        bax.set_xlim(0, 1.08)
        bax.set_xticks([0, 0.5, 1.0], ["0", "0.5", "1"])
        bax.set_yticks(y_pos)
        if idx == 0:
            bax.set_yticklabels([policy_label(p) for p in scorecard_order], fontsize=6.1)
            bax.text(-0.62, 1.04, "a", transform=bax.transAxes, fontsize=9, fontweight="bold")
        else:
            bax.set_yticklabels([])
            bax.tick_params(axis="y", length=0)
        bax.invert_yaxis()
        bax.set_title(col_title, fontsize=6.8, pad=6)
        if idx == 1:
            bax.set_xlabel("Normalized score [0, 1]", fontsize=6.5)

    # Panels b-e: Discovery trajectories for all configured strategies across active scenarios
    panel_slots = [gs[0, 1], gs[0, 2], gs[1, 1], gs[1, 2]]
    active_rounds = rounds.loc[rounds.task_id.isin(all_tasks) & rounds.policy.isin(active_policies)].copy()
    legend_handles = None
    legend_labels = None
    for idx, scenario in enumerate(scenarios[:4]):
        ax = fig.add_subplot(panel_slots[idx])
        part = active_rounds.loc[active_rounds.scenario.eq(scenario)]
        task_model = part.groupby(
            ["task_id", "seed", "model_id", "policy", "acquired"], observed=True, as_index=False
        ).top_fraction_found.mean()
        task_seed = task_model.groupby(
            ["task_id", "seed", "policy", "acquired"], observed=True, as_index=False
        ).top_fraction_found.mean()
        seed_values = task_seed.groupby(
            ["seed", "policy", "acquired"], observed=True, as_index=False
        ).top_fraction_found.mean()
        summary = seed_summary(seed_values, ["policy", "acquired"], "top_fraction_found")
        letter = chr(98 + idx)  # b, c, d, e
        evidence.table(2, f"{letter}_seed_means", seed_values, f"{scenario} equal task/model/case means per seed")
        evidence.table(2, letter, summary, f"{scenario} mean and 95% Student-t CI across paired seeds")
        _curve(ax, summary, "acquired", order=scorecard_order, core_style=True)
        ax.set_ylim(0, 1.03)
        _panel(
            ax,
            letter,
            SCENARIO_TITLES.get(scenario, scenario),
            xlabel="Measurements acquired",
            ylabel="Top-5% fraction found" if idx in (0, 2) else "",
        )
        if legend_handles is None:
            legend_handles, legend_labels = ax.get_legend_handles_labels()

    if legend_handles:
        fig.legend(
            legend_handles,
            legend_labels,
            loc="outside upper center",
            ncol=min(5, len(scorecard_order)),
            fontsize=5.8,
            frameon=False,
        )

    evidence.save(
        2,
        fig,
        f"Figure 2 | Cross-strategy comparison across all {len(scorecard_order)} configured strategies. "
        "a, Multi-metric scorecard averaging all tasks and OOD scenarios (S1-S3): Full Set-SA-BO (orange) "
        "pairs leading discovery AUC and Top-5% recall with calibrated 90% interval coverage (dashed line), "
        "whereas uncalibrated baselines severely undercover. b-e, Mean Top-5% discovery trajectories for all "
        f"{len(scorecard_order)} strategies across active splits (20 paired seeds, 95% Student-t intervals).",
    )


def figure_three(evidence: FigureEvidence) -> None:
    _, metrics, rounds = evidence.campaign()
    scenarios = _active_scenarios(metrics)
    effects = paired_effects(metrics)
    evidence.table(3, "factorial_runs", effects, "All task/model/case/seed factorial contrasts")
    all_tasks = evidence.task_order()
    fig_h_mm = max(165, 118 + 5.2 * len(all_tasks))
    fig, axes = plt.subplots(2, 2, figsize=(183 / 25.4, fig_h_mm / 25.4), layout="constrained")
    tasks = [t for t in PRIMARY_TASKS if t in set(metrics["task_id"])] or all_tasks[:3]

    ax = axes[0, 0]
    primary = metrics.loc[metrics.task_id.isin(tasks) & metrics.policy.isin(FACTORIAL)]
    summary = seed_summary(primary, ["task_id", "scenario", "policy"], "normalized_discovery_auc")
    evidence.table(3, "a", summary, "Primary UTS discovery AUC by factorial component and scenario")
    columns = [(scenario, policy) for scenario in scenarios for policy in FACTORIAL]
    matrix = np.array([
        [
            summary.loc[
                summary.task_id.eq(task) & summary.scenario.eq(scenario) & summary.policy.eq(policy),
                "mean",
            ].iloc[0]
            for scenario, policy in columns
        ]
        for task in tasks
    ])
    image = ax.imshow(matrix, cmap="YlGnBu", vmin=0, vmax=1, aspect="auto")
    ax.set_yticks(range(len(tasks)), tasks)
    factorial_labels = {"ei": "BO-EI", "set_ry": "Set-Ry", "set_rx": "Set-Rx", "set_sa_bo": "Full"}
    ax.set_xticks(
        range(len(columns)),
        [f"{scenario}\n{factorial_labels[policy]}" for scenario, policy in columns],
        rotation=90,
        fontsize=5.2,
    )
    for row in range(len(tasks)):
        for column in range(len(columns)):
            value = matrix[row, column]
            ax.text(
                column,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=5.0,
                color="white" if value > 0.6 else "#263640",
            )
    fig.colorbar(image, ax=ax, shrink=0.65, label="Discovery AUC")
    _panel(ax, "a", "Factorial discovery efficiency")

    ax = axes[0, 1]
    summary = seed_summary(effects, ["task_id", "scenario"], "full_gain")
    evidence.table(3, "b", summary, "Full minus BO-EI paired AUC across all configured tasks")
    all_tasks = evidence.task_order()
    offsets = np.linspace(-0.22, 0.22, len(scenarios)) if len(scenarios) > 1 else [0.0]
    for index, scenario in enumerate(scenarios):
        part = summary.loc[summary.scenario.eq(scenario)].set_index("task_id").reindex(all_tasks)
        y = np.arange(len(all_tasks)) + offsets[index]
        ax.errorbar(
            part["mean"],
            y,
            xerr=[part["mean"] - part.ci_low, part.ci_high - part["mean"]],
            fmt="o",
            ms=2.6,
            capsize=1.8,
            lw=0.8,
            label=scenario,
            color=SCENARIO_COLORS.get(scenario, "#555555"),
        )
    display_tasks = [_short_task(task) for task in all_tasks]
    ax.set_yticks(range(len(all_tasks)), display_tasks, fontsize=5.3 if len(all_tasks) > 9 else 6.0)
    ax.set_ylim(len(all_tasks) - 0.35, -1.05)
    ax.axvline(0, color="#777777", lw=0.6)
    ax.axhline(len(tasks) - 0.5, color="#BBBBBB", lw=0.5, ls=":")
    _panel(ax, "b", f"Paired gain across {len(all_tasks)} tasks", xlabel="Full Set-SA-BO minus BO-EI AUC")
    ax.legend(ncol=len(scenarios), loc="upper left", fontsize=5.4)

    ax = axes[1, 0]
    summary = seed_summary(effects, ["task_id", "scenario"], "interaction")
    evidence.table(3, "c", summary, "Interaction = Full - Ry-only - Rx-only + Standard BO")
    for index, scenario in enumerate(scenarios):
        part = summary.loc[summary.scenario.eq(scenario)].set_index("task_id").reindex(all_tasks)
        x = np.arange(len(all_tasks)) + offsets[index]
        ax.errorbar(
            x,
            part["mean"],
            yerr=[part["mean"] - part.ci_low, part.ci_high - part["mean"]],
            fmt="o",
            ms=2.6,
            capsize=1.8,
            lw=0.8,
            label=scenario,
            color=SCENARIO_COLORS.get(scenario, "#555555"),
        )
    ax.axhline(0, color="#777777", lw=0.6)
    ax.set_xticks(range(len(all_tasks)), display_tasks, rotation=45, ha="right")
    _panel(ax, "c", "Interaction between Ry and Rx", ylabel="Paired AUC interaction")
    ax.legend(ncol=len(scenarios), fontsize=5.4)

    ax = axes[1, 1]
    part = rounds.loc[rounds.task_id.isin(all_tasks) & rounds.scenario.eq("S3")]
    task_means = part.groupby(["task_id", "seed", "policy", "acquired"], as_index=False).hidden_top_fraction_found.mean()
    summary = seed_summary(task_means, ["policy", "acquired"], "hidden_top_fraction_found")
    evidence.table(3, "d_runs", part, "All-task S3 hidden-cluster Top-5% discovery trajectories")
    evidence.table(3, "d_task_seed_means", task_means, "Cases/models averaged within each task and seed")
    evidence.table(3, "d", summary, "Equal within-seed case/model/task averaging at each observed budget")
    _curve(ax, summary, "acquired", order=[*FACTORIAL, "set_rx_fixed"])
    ax.set_ylim(0, 1.03)
    _panel(
        ax,
        "d",
        "Hidden-cluster recovery (S3)",
        xlabel="Measurements acquired",
        ylabel="Fraction of hidden Top-5% found",
    )
    ax.legend(fontsize=5.5)
    evidence.save(
        3,
        fig,
        "Figure 3 | Component ablation and shift-regime contrast. a, Primary UTS discovery AUC for "
        "BO-EI, Set-Ry, Set-Rx, and Full Set-SA-BO across active scenarios. b, Paired Full-minus-BO-EI AUC "
        f"gain across all {len(all_tasks)} tasks. c, Additive interaction (Full - Ry - Rx + BO-EI). "
        "d, S3 hidden-cluster Top-5% recovery comparing adaptive Set-SA-BO against fixed diversity and ablations.",
    )


def figure_four(evidence: FigureEvidence) -> None:
    directory = evidence.diagnostic_bundle
    manifest = evidence.bundle(directory)
    if manifest["seeds"] != evidence.config["seeds"]:
        raise ValueError("Fixed-pool diagnostic seed scope differs from figure contract")
    effective_config_path = directory / "effective_config.json"
    effective_config = json.loads(effective_config_path.read_text(encoding="utf-8"))
    evidence.sources[effective_config_path.as_posix()] = sha256(effective_config_path)
    figure_model_parameters = evidence.config["models"]["ry_weighted_ensemble"]["parameters"]
    diagnostic_model_parameters = effective_config["config"]["models"]["ry_weighted_ensemble"]["parameters"]
    if figure_model_parameters != diagnostic_model_parameters:
        raise ValueError("Figure and fixed-pool Ry ensemble specifications differ")
    if (
        figure_model_parameters.get("partition_mode") != "quantile_gradient"
        or float(figure_model_parameters.get("subset_fraction", 0.10)) != 0.10
        or not figure_model_parameters.get("include_random_partition", True)
    ):
        raise ValueError("Figure 4 requires Scheme B with a random expert and ten target partitions")
    partition_count = max(2, round(1.0 / float(figure_model_parameters["subset_fraction"])))
    partition_order = ["random"]
    for index in range(partition_count):
        name = f"quantile_{index + 1:02d}"
        if index == 0:
            name += "_low"
        elif index == partition_count - 1:
            name += "_high"
        partition_order.append(name)
    partition_labels = {"random": "Random subset"}
    for index, name in enumerate(partition_order[1:]):
        position = index + 1
        suffix = " low" if position == 1 else " high" if position == partition_count else ""
        partition_labels[name] = f"Q{position:02d}{suffix}"

    observations = evidence.read(directory / "observations.csv")
    risk = evidence.read(directory / "ensemble_risk.csv")
    weights = evidence.read(directory / "ensemble_weights.csv", dtype={"sample_id": str})
    case_metrics = evidence.read(directory / "case_metrics.csv")
    fig, axes = plt.subplots(2, 3, figsize=(183 / 25.4, 151 / 25.4), layout="constrained")
    observations = observations.loc[observations.r_y_dir.notna()].copy()
    observations["severity_bin"] = pd.cut(
        observations.r_y_dir, [-1e-12, 0.25, 0.5, 1, 2, 4, np.inf], labels=False
    )
    observations["normalized_error"] = observations.absolute_error / observations.target_denominator
    by = ["seed", "case", "model_id", "severity_bin"]
    means = (
        observations.groupby(by)
        .agg(normalized_error=("normalized_error", "mean"), severity=("r_y_dir", "mean"))
        .reset_index()
    )
    summary = seed_summary(means, ["model_id", "severity_bin"], "normalized_error")
    centers = means.groupby(["model_id", "severity_bin"]).severity.mean().reset_index()
    summary = summary.merge(centers, on=["model_id", "severity_bin"], validate="one_to_one")
    evidence.table(4, "a_runs", means, "L0 internal OOF error, normalized by the internal training-label scale")
    evidence.table(4, "a", summary, "Fixed directional-severity bins; seed means and CIs for each model")
    ax = axes[0, 0]
    _curve(ax, summary, "severity", key="model_id", order=manifest["models"])
    _panel(
        ax,
        "a",
        "L0 model error and target severity",
        xlabel="Predicted directional severity",
        ylabel="Normalized absolute OOF error",
    )
    ax.legend()

    ax = axes[0, 1]
    risk["risk_bin"] = pd.cut(risk.Ry, [-np.inf, 1, 2, 4, 8, np.inf], labels=False)
    means = (
        risk.groupby(["seed", "case", "base_member_name", "partition_name", "risk_bin"], observed=True)
        .agg(mean_squared_error=("squared_error", "mean"), risk_severity=("Ry", "mean"))
        .reset_index()
    )
    means["rmse"] = np.sqrt(means.mean_squared_error)
    overall_risk = (
        risk.groupby(["seed", "case", "base_member_name", "partition_name"], observed=True)
        .squared_error.mean()
        .pow(0.5)
        .rename("rmse")
        .reset_index()
    )
    summary = seed_summary(overall_risk, ["base_member_name", "partition_name"], "rmse")
    risk_centers = (
        risk.groupby(["base_member_name", "partition_name"], observed=True)
        .Ry.mean()
        .rename("mean_validation_Ry")
        .reset_index()
    )
    summary = summary.merge(risk_centers, on=["base_member_name", "partition_name"], validate="one_to_one")
    summary["partition_label"] = summary.partition_name.map(partition_labels)
    evidence.table(4, "b_runs", means, "Per-seed expert RMSE by target partition and validation Ry bin")
    evidence.table(4, "b", summary, "Expert RMSE in MPa by base model and target partition")
    base_member_order = [spec["name"] for spec in figure_model_parameters["members"]]
    risk_matrix = summary.pivot(index="partition_name", columns="base_member_name", values="mean").reindex(
        index=partition_order, columns=base_member_order
    )
    risk_map = plt.get_cmap("magma").copy()
    risk_map.set_bad("#E6E6E6")
    risk_image = ax.imshow(
        np.ma.masked_invalid(risk_matrix.to_numpy(dtype=float)),
        aspect="auto",
        interpolation="nearest",
        cmap=risk_map,
    )
    ax.set_yticks(range(len(partition_order)), [partition_labels[name] for name in partition_order])
    ax.set_xticks(range(len(base_member_order)), [LABELS.get(name, name) for name in base_member_order])
    ax.set_ylabel("Training target partition")
    _panel(ax, "b", "Expert RMSE by target partition", xlabel="Base model")
    fig.colorbar(risk_image, ax=ax, shrink=0.72, pad=0.02, label="Validation RMSE (MPa)")

    ax = axes[0, 2]
    intervals_path = directory / "intervals.csv"
    intervals = evidence.read(
        intervals_path, usecols=["sample_id", "model_id", "method", "case", "seed", "r_y_dir"], dtype={"sample_id": str}
    )
    coordinates = intervals.loc[intervals.model_id.eq("ry_weighted_ensemble") & intervals.method.eq("raw")]
    joined = weights.merge(coordinates, on=["sample_id", "case", "seed", "model_id"], validate="many_to_one")
    joined["severity_bin"] = pd.cut(joined.r_y_dir, [-1e-12, 0.25, 0.5, 1, 2, 4, np.inf], labels=False)
    joined = joined.loc[joined.severity_bin.notna()].copy()
    partition_sample = joined.groupby(
        ["seed", "case", "sample_id", "partition_name", "severity_bin"], observed=True, as_index=False
    ).agg(weight=("weight", "sum"), severity=("r_y_dir", "first"))
    means = (
        partition_sample.groupby(["seed", "case", "partition_name", "severity_bin"], observed=True)
        .agg(weight=("weight", "mean"), severity=("severity", "mean"), n_candidates=("sample_id", "nunique"))
        .reset_index()
    )
    summary = seed_summary(means, ["partition_name", "severity_bin"], "weight")
    summary = summary.merge(
        means.groupby(["partition_name", "severity_bin"], observed=True).severity.mean().reset_index(),
        on=["partition_name", "severity_bin"],
        validate="one_to_one",
    )
    summary["partition_label"] = summary.partition_name.map(partition_labels)
    evidence.table(4, "c_runs", means, "Per-seed partition-level weight mass by predicted-severity bin")
    evidence.table(4, "c", summary, "Partition-level weights summed across base-model families; seed CIs")
    severity_labels = ["<=0.25", "0.25-0.5", "0.5-1", "1-2", "2-4", ">=4"]
    severity_columns = pd.Index(range(len(severity_labels)), name="severity_bin")
    weight_matrix = summary.pivot(index="partition_name", columns="severity_bin", values="mean").reindex(
        index=partition_order, columns=severity_columns
    )
    weight_map = plt.get_cmap("viridis").copy()
    weight_map.set_bad("#E6E6E6")
    weight_image = ax.imshow(
        np.ma.masked_invalid(weight_matrix.to_numpy(dtype=float)),
        aspect="auto",
        interpolation="nearest",
        cmap=weight_map,
        vmin=0,
        vmax=max(0.1, float(np.nanmax(weight_matrix.to_numpy(dtype=float)))),
    )
    ax.set_yticks(range(len(partition_order)), [partition_labels[name] for name in partition_order])
    ax.set_xticks(range(len(severity_labels)), severity_labels, rotation=35, ha="right")
    ax.set_ylabel("Training target partition")
    _panel(ax, "c", "Weight mass by target partition", xlabel="Predicted directional severity bin")
    fig.colorbar(weight_image, ax=ax, shrink=0.72, pad=0.02, label="Mean partition weight")

    models = manifest["models"]
    for ax, letter, value, title in [
        (axes[1, 0], "d", "coverage", "Fixed-pool interval coverage"),
        (axes[1, 1], "e", "finite_interval_score", "Fixed-pool finite interval score"),
    ]:
        summary = seed_summary(case_metrics, ["model_id", "method"], value)
        evidence.table(4, f"{letter}_runs", case_metrics, "400 fixed initial-set/model/case/seed diagnostics")
        evidence.table(4, letter, summary, f"Seed means and CIs for {value}; equal case weighting")
        for index, method in enumerate(METHODS):
            part = summary.loc[summary.method.eq(method)].set_index("model_id").reindex(models)
            x = np.arange(len(models)) + (index - 2) * 0.13
            ax.errorbar(
                x,
                part["mean"],
                yerr=[part["mean"] - part.ci_low, part.ci_high - part["mean"]],
                fmt="o",
                ms=2.5,
                lw=0.7,
                capsize=1.5,
                label=LABELS[method],
                color=COLORS[method],
            )
        ax.set_xticks(range(len(models)), [LABELS[model] for model in models], rotation=30, ha="right")
        if value == "coverage":
            ax.axhspan(0.85, 0.95, color="#E5ECE7", zorder=0)
            ax.axhline(0.9, color="#777777", lw=0.6, ls=":")
            ax.set_ylim(0, 1.03)
        _panel(
            ax,
            letter,
            title,
            ylabel="90% interval coverage" if value == "coverage" else "Normalized Winkler (finite only)",
        )
        ax.legend(ncol=2, fontsize=5.5)
    ax = axes[1, 2]
    weighted = case_metrics.loc[case_metrics.method.eq("weighted")]
    summary = seed_summary(weighted, ["model_id", "scenario"], "unbounded_fraction")
    evidence.table(4, "f_runs", weighted, "Weighted conformal infinite intervals remain explicit outcomes")
    evidence.table(4, "f", summary, "Seed means of unbounded candidate fraction")
    for index, scenario in enumerate(("S1", "S2", "S3")):
        part = summary.loc[summary.scenario.eq(scenario)].set_index("model_id").reindex(models)
        ax.errorbar(
            np.arange(len(models)) + (index - 1) * 0.17,
            part["mean"],
            yerr=[part["mean"] - part.ci_low, part.ci_high - part["mean"]],
            fmt="o",
            ms=3,
            capsize=2,
            lw=0.8,
            label=scenario,
            color=SCENARIO_COLORS[scenario],
        )
    ax.set_xticks(range(len(models)), [LABELS[model] for model in models], rotation=30, ha="right")
    ax.set_ylim(-0.02, 1.03)
    _panel(ax, "f", "Unbounded weighted intervals", ylabel="Fraction of unbounded intervals")
    ax.legend(ncol=3)
    evidence.save(
        4,
        fig,
        "Figure 4 | L0 error, Scheme B Ry ensemble weighting and fixed-pool calibration on Ti-UTS. "
        "a, Internal OOF errors versus predicted directional severity. b, Expert validation RMSE across "
        "target partitions. c, Partition weight mass by directional severity bin. d-f, Empirical 90% "
        "coverage, finite interval score, and unbounded weighted conformal interval fraction across 400 settings.",
    )


def figure_five(evidence: FigureEvidence) -> None:
    _, metrics, _ = evidence.campaign()
    scenarios = _active_scenarios(metrics)
    active_policies = evidence.policy_order(metrics)
    baseline = "ei" if "ei" in active_policies else active_policies[0]
    non_baseline = [p for p in active_policies if p != baseline]
    effects = paired_strategy_effects(metrics, policies=active_policies, baseline=baseline)
    all_tasks = evidence.task_order()
    aux_tasks = [t for t in all_tasks if t not in PRIMARY_TASKS and t in set(effects["task_id"])]
    if not aux_tasks:
        aux_tasks = [t for t in AUXILIARY_TASKS if t in set(effects["task_id"])] or all_tasks
    auxiliary = effects.loc[effects.task_id.isin(aux_tasks)].copy()
    task_seed = auxiliary.groupby(
        ["task_id", "scenario", "seed", "policy"], observed=True, as_index=False
    ).gain.mean()
    summaries = {
        task: seed_summary(task_seed.loc[task_seed.task_id.eq(task)], ["scenario", "policy"], "gain")
        for task in aux_tasks
    }
    limit = max(0.02, max(float(summary["mean"].abs().max()) for summary in summaries.values()))
    ncols = min(4, max(1, len(aux_tasks)))
    nrows = math.ceil(len(aux_tasks) / ncols)
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(183 / 25.4, (78 * nrows + 16) / 25.4),
        layout="constrained",
        sharey=True,
        squeeze=False,
    )
    image = None
    for index, task in enumerate(aux_tasks):
        row_idx, col_idx = divmod(index, ncols)
        summary = summaries[task]
        letter = chr(97 + index)
        evidence.table(
            5,
            f"{letter}_runs",
            auxiliary.loc[auxiliary.task_id.eq(task)],
            f"Literal per-run policy minus {baseline} AUC differences for this task",
        )
        evidence.table(
            5,
            letter,
            summary,
            "Mean paired AUC gain and 95% Student-t interval over 20 seeds",
        )
        matrix = summary.pivot(index="policy", columns="scenario", values="mean").reindex(
            index=non_baseline, columns=scenarios
        )
        ax = axes[row_idx, col_idx]
        image = ax.imshow(matrix, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
        if col_idx == 0:
            ax.set_yticks(range(len(non_baseline)), [policy_label(p) for p in non_baseline])
        ax.set_xticks(range(len(scenarios)), scenarios, rotation=30 if len(scenarios) > 3 else 0)
        for row in range(len(non_baseline)):
            for column in range(len(scenarios)):
                value = matrix.iloc[row, column]
                if np.isfinite(value):
                    ax.text(column, row, f"{value:+.2f}", ha="center", va="center", fontsize=5.0)
        is_bottom_active = index + ncols >= len(aux_tasks)
        _panel(
            ax,
            letter,
            _short_task(task),
            xlabel="Scenario" if is_bottom_active else "",
            ylabel="Strategy" if col_idx == 0 else "",
        )
    for empty_idx in range(len(aux_tasks), nrows * ncols):
        r_e, c_e = divmod(empty_idx, ncols)
        axes[r_e, c_e].set_visible(False)
    if image is not None:
        fig.colorbar(
            image,
            ax=[axes[divmod(i, ncols)] for i in range(len(aux_tasks))],
            shrink=0.82 if nrows == 1 else 0.55,
            label=f"Normalized discovery AUC gain vs {policy_label(baseline)}",
        )
    evidence.table(
        5,
        "all_tasks_runs",
        auxiliary,
        f"All {len(non_baseline)} non-baseline strategies paired to {policy_label(baseline)} across auxiliary and Matbench transfer tasks",
    )
    evidence.save(
        5,
        fig,
        f"Figure 5 | Cross-target and cross-representation transfer across all {len(active_policies)} strategies "
        f"(baseline: {policy_label(baseline)}). Each cell reports normalized discovery AUC gain over "
        f"{policy_label(baseline)} across {', '.join(scenarios)}.",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--figures", type=int, nargs="+", default=[1, 2, 3, 4, 5], choices=range(1, 6))
    args = parser.parse_args()
    _style()
    evidence = FigureEvidence(args.config, args.output)
    renderers = {1: figure_one, 2: figure_two, 3: figure_three, 4: figure_four, 5: figure_five}
    for number in args.figures:
        renderers[number](evidence)


if __name__ == "__main__":
    main()
