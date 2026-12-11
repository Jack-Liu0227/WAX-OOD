"""Generate 600-dpi English summary figures for the Set-SA-BO campaign report."""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts._shared.io import atomic_json, sha256

REPOSITORY = Path(__file__).resolve().parents[2]
CAMPAIGN_DIR = REPOSITORY / "output/campaign/strategy_comparison"
POLICY_ORDER = [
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

TASK_ORDER = [
    "Ti-UTS",
    "Steel-UTS",
    "Al-UTS",
    "Ti-El",
    "Steel-El",
    "Matbench Steel-YS",
    "Matbench-mp-gap-OFM",
    "Matbench-expt-gap-Comp",
    "Matbench-jdft2d-OFM",
    "Matbench-phonons-OFM",
    "Matbench-dielectric-OFM",
    "Matbench-log-gvrh-OFM",
    "Matbench-log-kvrh-OFM",
    "Matbench-perovskites-OFM",
    "Matbench-mp-e-form-OFM",
]


def _resolve_tasks(values: pd.Series | pd.Index) -> list[str]:
    present = {str(v) for v in pd.Series(values).dropna().unique()}
    ordered = [t for t in TASK_ORDER if t in present]
    extras = sorted(present - set(ordered))
    return [*ordered, *extras]


def _short_task(task: str) -> str:
    return (
        task.replace("Matbench-mp-gap-OFM", "mp-gap (OFM)")
        .replace("Matbench Steel-YS", "Steel-YS")
        .replace("Matbench-", "MB-")
        .replace("-OFM", " (OFM)")
        .replace("-Comp", " (Comp)")
    )

MODEL_LABELS = {
    "catboost_ensemble": "CatBoost Ensemble",
    "rf": "Random Forest",
}

STRATEGY_STYLES = {
    "random": {"color": "#7F7F7F", "marker": "d", "linestyle": ":", "linewidth": 1.6},
    "greedy": {"color": "#8C564B", "marker": "v", "linestyle": "--", "linewidth": 1.7},
    "ei": {"color": "#0072B2", "marker": "^", "linestyle": "-", "linewidth": 2.0},
    "ucb": {"color": "#17BECF", "marker": "s", "linestyle": "-.", "linewidth": 1.7},
    "ei_global": {"color": "#E69F00", "marker": "p", "linestyle": (0, (3, 1, 1, 1)), "linewidth": 1.7},
    "set_ry_grid": {"color": "#BC80BD", "marker": "<", "linestyle": ":", "linewidth": 1.65},
    "set_ry": {"color": "#8E44AD", "marker": "D", "linestyle": "--", "linewidth": 1.8},
    "set_ry_bidir": {"color": "#332288", "marker": "h", "linestyle": (0, (4, 1.5)), "linewidth": 1.8},
    "set_rx": {"color": "#009E73", "marker": "P", "linestyle": "-.", "linewidth": 1.8},
    "set_rx_fixed": {"color": "#E7298A", "marker": "X", "linestyle": ":", "linewidth": 1.7},
    "set_sa_bo": {"color": "#D62728", "marker": "o", "linestyle": "-", "linewidth": 2.2},
}


def setup_style() -> dict[str, dict]:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.dpi": 150,
            "savefig.dpi": 600,
        }
    )
    return STRATEGY_STYLES


def _active_policies(metrics: pd.DataFrame) -> list[str]:
    present = set(metrics["policy"].dropna().astype(str).unique())
    ordered = [p for p in POLICY_ORDER if p in present]
    extras = sorted(present - set(ordered))
    return [*ordered, *extras]


def _style_for(styles: dict, policy: str, idx: int = 0) -> dict:
    if policy in styles:
        return styles[policy]
    fallbacks = ["#332288", "#44AA99", "#CC6677", "#882255", "#AA4499", "#DDCC77"]
    markers = ["p", "h", "<", ">", "8", "d"]
    lss = ["-", "--", "-.", ":"]
    return {
        "color": fallbacks[idx % len(fallbacks)],
        "marker": markers[idx % len(markers)],
        "linestyle": lss[idx % len(lss)],
        "linewidth": 1.8,
    }


def load_data(campaign_dir: Path):
    metrics = pd.read_csv(campaign_dir / "diagnostics/metrics.csv")
    ht = pd.read_csv(campaign_dir / "diagnostics/hypothesis_tests.csv")
    fc = pd.read_csv(campaign_dir / "diagnostics/frontier_coverage.csv")
    rounds = pd.read_csv(campaign_dir / "data/rounds.csv")
    skill = pd.read_csv(campaign_dir / "diagnostics/skill_monitor.csv")
    sel_path = campaign_dir / "data/selections.csv"
    if sel_path.is_file():
        selections = pd.read_csv(
            sel_path,
            usecols=[
                "task_id",
                "model_id",
                "scenario",
                "policy",
                "covered_90",
                "normalized_interval_width",
            ],
        )
    else:
        selections = pd.DataFrame(
            columns=[
                "task_id",
                "model_id",
                "scenario",
                "policy",
                "covered_90",
                "normalized_interval_width",
            ]
        )
    names_df = pd.read_csv(campaign_dir / "reported/method_names.csv")
    names = dict(zip(names_df["policy"], names_df["method_name"]))
    return metrics, ht, fc, rounds, skill, selections, names


def make_fig1_discovery_overview(metrics: pd.DataFrame, styles: dict, names: dict, out_dir: Path) -> None:
    """Task-equal-weighted discovery AUC (ID + S1/S2/S3) and hidden-cluster AUC (S2/S3)."""
    case_avg = metrics.groupby(
        ["task_id", "model_id", "scenario", "seed", "policy"], as_index=False
    )[["normalized_discovery_auc", "hidden_discovery_auc"]].mean()
    task_avg = case_avg.groupby(["task_id", "model_id", "scenario", "policy"], as_index=False).mean(
        numeric_only=True
    )

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.8), constrained_layout=False)
    plt.subplots_adjust(left=0.14, right=0.97, top=0.89, bottom=0.11, wspace=0.28, hspace=0.34)

    policies = _active_policies(metrics)
    y_pos = np.arange(len(policies))
    labels = [names.get(p, p.replace("_", " ").title()) for p in policies]
    colors = [_style_for(styles, p, i)["color"] for i, p in enumerate(policies)]

    tasks = _resolve_tasks(task_avg["task_id"])
    scenarios = [s for s in ["random", "S1", "S2", "S3"] if s in set(task_avg["scenario"])]
    n_tasks = len(tasks)
    scen_markers = {
        "random": ("D", "#CCCCCC"),
        "S1": ("o", "#111111"),
        "S2": ("s", "#FFFFFF"),
        "S3": ("^", "#FFD166"),
    }

    # Top row: Overall discovery AUC across active scenarios with scenario markers
    for col_idx, model_id in enumerate(["catboost_ensemble", "rf"]):
        ax = axes[0, col_idx]
        sub = task_avg[task_avg["model_id"] == model_id]
        scen_means = (
            sub.groupby(["policy", "scenario"])["normalized_discovery_auc"]
            .mean()
            .unstack("scenario")
            .loc[policies]
        )
        overall = scen_means[scenarios].mean(axis=1)
        ax.barh(y_pos, overall.values, color=colors, alpha=0.82, height=0.62, edgecolor="#333333", linewidth=0.5)
        for scen in scenarios:
            mk, fc_col = scen_markers[scen]
            ax.scatter(
                scen_means[scen].values,
                y_pos,
                marker=mk,
                s=34,
                facecolor=fc_col,
                edgecolor="#111111",
                linewidth=0.8,
                zorder=5,
                label=("Random (ID)" if scen == "random" else scen) if col_idx == 0 else None,
            )
        for i, val in enumerate(overall.values):
            ax.text(max(scen_means[scenarios].iloc[i].max(), val) + 0.008, i, f"{val:.3f}", va="center", fontsize=8)
        if "random" in overall.index:
            ax.axvline(overall["random"], color=styles["random"]["color"], linestyle="--", linewidth=1.2, alpha=0.85)
        if "ei" in overall.index:
            ax.axvline(overall["ei"], color=styles["ei"]["color"], linestyle=":", linewidth=1.2, alpha=0.8)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels if col_idx == 0 else [])
        ax.set_xlim(0, max(0.54, float(scen_means[scenarios].max().max()) + 0.10))
        ax.set_xlabel(f"Normalized Discovery AUC ({n_tasks}-Task Mean)")
        ax.set_title(f"{MODEL_LABELS[model_id]}: Overall & Scenario Discovery AUC")
        ax.set_ylim(len(policies) - 0.35, -1.15)

    axes[0, 0].legend(loc="upper right", frameon=True, title="Scenario", ncol=4, fontsize=7.2)

    # Bottom row: Hidden-cluster discovery AUC (S2 & S3)
    for col_idx, model_id in enumerate(["catboost_ensemble", "rf"]):
        ax = axes[1, col_idx]
        sub = task_avg[(task_avg["model_id"] == model_id) & (task_avg["scenario"].isin(["S2", "S3"]))]
        scen_means = (
            sub.groupby(["policy", "scenario"])["hidden_discovery_auc"]
            .mean()
            .unstack("scenario")
            .loc[policies]
        )
        h_overall = scen_means[["S2", "S3"]].mean(axis=1)
        ax.barh(y_pos, h_overall.values, color=colors, alpha=0.82, height=0.62, edgecolor="#333333", linewidth=0.5)
        for scen, (mk, fc_col) in [("S2", ("s", "#FFFFFF")), ("S3", ("^", "#FFD166"))]:
            ax.scatter(
                scen_means[scen].values,
                y_pos,
                marker=mk,
                s=34,
                facecolor=fc_col,
                edgecolor="#111111",
                linewidth=0.8,
                zorder=5,
                label=scen if col_idx == 0 else None,
            )
        for i, val in enumerate(h_overall.values):
            ax.text(max(scen_means.iloc[i].max(), val) + 0.008, i, f"{val:.3f}", va="center", fontsize=8)
        if "random" in h_overall.index:
            ax.axvline(h_overall["random"], color=styles["random"]["color"], linestyle="--", linewidth=1.2, alpha=0.85)
        if "ei" in h_overall.index:
            ax.axvline(h_overall["ei"], color=styles["ei"]["color"], linestyle=":", linewidth=1.2, alpha=0.8)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels if col_idx == 0 else [])
        ax.set_xlim(0, max(0.44, float(scen_means.max().max()) + 0.08))
        ax.set_xlabel(f"Hidden-Cluster Discovery AUC ({n_tasks}-Task Mean)")
        ax.set_title(f"{MODEL_LABELS[model_id]}: Hidden-Cluster Discovery (S2 & S3)")
        ax.invert_yaxis()

    axes[1, 0].legend(loc="upper right", frameon=True, title="Shift Case", ncol=2, fontsize=8)

    n_runs = int(metrics[["task_id", "model_id", "case", "seed", "policy"]].drop_duplicates().shape[0])
    fig.suptitle(
        f"Cross-Task Discovery Performance Across {n_tasks} Non-HEA Tasks ({n_runs:,} Runs, Equal Task Weighting)",
        fontsize=12.5,
        fontweight="bold",
        y=0.96,
    )
    fig.text(
        0.5,
        0.02,
        "Bars show task-equal-weighted means across scenarios (dotted line = Standard BO baseline; dashed line = Random baseline).",
        ha="center",
        fontsize=8.5,
        color="#444444",
    )
    fig.savefig(out_dir / "fig1_cross_task_discovery_overview.png")
    plt.close(fig)


def make_fig2_trajectories_and_wt(rounds: pd.DataFrame, styles: dict, names: dict, out_dir: Path) -> None:
    """Discovery curves over rounds 0-15 (CatBoost) + adaptive weight w_t & r_x_pool dynamics across ID and OOD."""
    r_case = rounds.groupby(
        ["task_id", "model_id", "scenario", "seed", "round", "policy"], as_index=False
    )[["top_fraction_found", "w_t", "r_x_pool"]].mean()
    r_task = r_case.groupby(
        ["task_id", "model_id", "scenario", "round", "policy"], as_index=False
    ).mean(numeric_only=True)
    r_all = r_task.groupby(["model_id", "scenario", "round", "policy"], as_index=False).mean(
        numeric_only=True
    )
    r_med = r_task.groupby(["model_id", "scenario", "round", "policy"], as_index=False).median(
        numeric_only=True
    )

    scenarios = [s for s in ["random", "S1", "S2", "S3"] if s in set(r_all["scenario"])]
    n_cols = len(scenarios)
    fig, axes = plt.subplots(2, n_cols, figsize=(3.9 * n_cols, 9.0), constrained_layout=False, squeeze=False)
    plt.subplots_adjust(left=0.055, right=0.955, top=0.90, bottom=0.21, wspace=0.18, hspace=0.38)

    # Top row: CatBoost discovery trajectory across Random (ID) and S1-S3
    cb = r_all[r_all["model_id"] == "catboost_ensemble"]
    scen_titles = {
        "random": "Random (ID): Uniform Split (CatBoost)",
        "S1": "S1: Target Shift Only (CatBoost)",
        "S2": "S2: Covariate Cluster Shift (CatBoost)",
        "S3": "S3: Joint Target + Cluster Shift (CatBoost)",
    }
    policies = _active_policies(rounds)
    for idx, scen in enumerate(scenarios):
        ax = axes[0, idx]
        sub = cb[cb["scenario"] == scen]
        for p_i, pol in enumerate(policies):
            pdata = sub[sub["policy"] == pol].sort_values("round")
            xs = np.concatenate([[0], pdata["round"].to_numpy()])
            ys = np.concatenate([[0.0], pdata["top_fraction_found"].to_numpy()])
            st = _style_for(styles, pol, p_i)
            ax.plot(
                xs,
                ys,
                color=st["color"],
                linestyle=st["linestyle"],
                linewidth=st["linewidth"],
                marker=st["marker"],
                markevery=[3, 6, 9, 12, 15],
                markersize=4.6,
                label=names.get(pol, pol.replace("_", " ").title()) if idx == 0 else None,
            )
        ax.set_title(scen_titles.get(scen, scen), fontsize=9.8)
        ax.set_xlabel("Design Round")
        ax.set_ylabel("Mean Global Top-5% Found" if idx == 0 else "")
        ax.set_xlim(0, 15.3)
        ax.set_ylim(0, 0.84)
        ax.set_xticks([0, 3, 6, 9, 12, 15])

    # Bottom row: Adaptive diversity weight w_t & task-median r_x_pool across Random (ID) and S1-S3
    scen_subtitles = {
        "random": "Random (ID): Weight $w_t$ & Pool Shift $r_x^{\\mathrm{pool}}$",
        "S1": "S1: Weight $w_t$ & Pool Shift $r_x^{\\mathrm{pool}}$",
        "S2": "S2: Weight $w_t$ & Pool Shift $r_x^{\\mathrm{pool}}$",
        "S3": "S3: Weight $w_t$ & Pool Shift $r_x^{\\mathrm{pool}}$",
    }
    rx_med_sabo = r_med[
        (r_med["model_id"] == "catboost_ensemble")
        & (r_med["scenario"].isin(scenarios))
        & (r_med["policy"] == "set_sa_bo")
    ]
    max_rx_all = float(rx_med_sabo["r_x_pool"].max()) if not rx_med_sabo.empty else 4.0
    rx_ylim = (0.5, max(4.8, max_rx_all * 1.15))

    ax2_handles, ax2_labels = [], []
    for idx, scen in enumerate(scenarios):
        ax = axes[1, idx]
        cb_sabo = r_all[
            (r_all["model_id"] == "catboost_ensemble")
            & (r_all["scenario"] == scen)
            & (r_all["policy"] == "set_sa_bo")
        ].sort_values("round")
        rf_sabo = r_all[
            (r_all["model_id"] == "rf")
            & (r_all["scenario"] == scen)
            & (r_all["policy"] == "set_sa_bo")
        ].sort_values("round")
        cb_rx = r_all[
            (r_all["model_id"] == "catboost_ensemble")
            & (r_all["scenario"] == scen)
            & (r_all["policy"] == "set_rx")
        ].sort_values("round")

        ax.axhline(0.25, color=styles["set_rx_fixed"]["color"], linestyle="-.", linewidth=1.6, label="Set Rx fixed ($w_t=0.25$)" if idx == 0 else None)
        ax.plot(
            cb_sabo["round"], cb_sabo["w_t"], color=styles["set_sa_bo"]["color"],
            linestyle="-", linewidth=2.1, marker="*", markersize=6,
            label="Full Set-Level SA-BO (CatBoost)" if idx == 0 else None,
        )
        ax.plot(
            rf_sabo["round"], rf_sabo["w_t"], color="#FF7F0E",
            linestyle="--", linewidth=1.8, marker="o", markersize=4.2,
            label="Full Set-Level SA-BO (RF)" if idx == 0 else None,
        )
        ax.plot(
            cb_rx["round"], cb_rx["w_t"], color=styles["set_rx"]["color"],
            linestyle=":", linewidth=1.8, marker="P", markersize=4.5,
            label="Set Rx batch coverage (CatBoost)" if idx == 0 else None,
        )
        ax.set_ylim(-0.01, 0.30)
        ax.set_xlim(1, 15.2)
        ax.set_xticks([1, 3, 6, 9, 12, 15])
        ax.set_xlabel("Design Round")
        ax.set_ylabel("Batch Diversity Weight $w_t$" if idx == 0 else "")
        ax.set_title(scen_subtitles.get(scen, scen), fontsize=9.8)

        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        ax2.grid(False)
        cb_rx_pool = rx_med_sabo[rx_med_sabo["scenario"] == scen].sort_values("round")
        ax2.plot(
            cb_rx_pool["round"], cb_rx_pool["r_x_pool"], color="#333333",
            linestyle=(0, (3, 1.5, 1, 1.5)), linewidth=1.3, alpha=0.80,
            label="Median pool shift $r_x^{\\mathrm{pool}}$ (right axis)" if idx == 0 else None,
        )
        ax2.set_ylim(*rx_ylim)
        if idx == n_cols - 1:
            ax2.set_ylabel("Pool Covariate Shift $r_x^{\\mathrm{pool}}$", color="#333333")
        else:
            ax2.set_yticklabels([])
        if idx == 0:
            ax2_handles, ax2_labels = ax2.get_legend_handles_labels()

    handles_top, labels_top = axes[0, 0].get_legend_handles_labels()
    handles_bot, labels_bot = axes[1, 0].get_legend_handles_labels()
    handles_bot = handles_bot + ax2_handles
    labels_bot = labels_bot + ax2_labels
    fig.legend(
        handles_top, labels_top,
        loc="lower center", bbox_to_anchor=(0.31, 0.015),
        ncol=3, frameon=True, fontsize=7.9, title=f"Top Row: {len(policies)} Strategies",
    )
    fig.legend(
        handles_bot, labels_bot,
        loc="lower center", bbox_to_anchor=(0.77, 0.015),
        ncol=2, frameon=True, fontsize=7.8, title="Bottom Row: Adaptive Weighting & Shift",
    )

    fig.suptitle(
        "Round-by-Round Discovery Trajectories (ID vs OOD) & Set-Level Adaptive Diversity Weighting",
        fontsize=12.5,
        fontweight="bold",
        y=0.96,
    )
    fig.savefig(out_dir / "fig2_trajectories_and_adaptive_wt.png")
    plt.close(fig)


def make_fig3_calibration_diagnostics(
    fc: pd.DataFrame,
    selections: pd.DataFrame,
    styles: dict,
    names: dict,
    out_dir: Path,
) -> None:
    """Empirical 90% interval coverage and normalized width across r_y, r_x bins, and ID vs OOD splits."""
    has_regimes = (
        not selections.empty
        and "scenario" in selections.columns
        and "random" in set(selections["scenario"].dropna().astype(str))
    )
    n_rows = 3 if has_regimes else 2
    fig_h = 10.6 if has_regimes else 7.6
    fig, axes = plt.subplots(n_rows, 4, figsize=(14.5, fig_h), constrained_layout=False)
    plt.subplots_adjust(
        left=0.055,
        right=0.985,
        top=0.89 if has_regimes else 0.87,
        bottom=0.11 if has_regimes else 0.16,
        wspace=0.28,
        hspace=0.42 if has_regimes else 0.40,
    )

    bins_x = [1, 2, 3]
    panels = [
        (0, 0, "realized_r_y", "catboost_ensemble", "coverage_90", "CatBoost: Coverage vs $r_y$ Bin"),
        (0, 1, "realized_r_y", "catboost_ensemble", "normalized_mean_width", "CatBoost: Norm. Width vs $r_y$ Bin"),
        (0, 2, "realized_r_y", "rf", "coverage_90", "RF: Coverage vs $r_y$ Bin"),
        (0, 3, "realized_r_y", "rf", "normalized_mean_width", "RF: Norm. Width vs $r_y$ Bin"),
        (1, 0, "r_x", "catboost_ensemble", "coverage_90", "CatBoost: Coverage vs $r_x$ Bin"),
        (1, 1, "r_x", "catboost_ensemble", "normalized_mean_width", "CatBoost: Norm. Width vs $r_x$ Bin"),
        (1, 2, "r_x", "rf", "coverage_90", "RF: Coverage vs $r_x$ Bin"),
        (1, 3, "r_x", "rf", "normalized_mean_width", "RF: Norm. Width vs $r_x$ Bin"),
    ]

    policies = _active_policies(fc)
    for row, col, axis_name, model_id, metric, title in panels:
        ax = axes[row, col]
        sub = fc[(fc["axis"] == axis_name) & (fc["model_id"] == model_id)]
        agg = sub.groupby(["policy", "bin"])[metric].mean().unstack("bin").loc[policies]

        if metric == "coverage_90":
            ax.axhspan(0.85, 0.95, color="#CCCCCC", alpha=0.35, zorder=0)
            ax.axhline(0.90, color="#444444", linestyle="--", linewidth=1.0, zorder=1)
            ax.set_ylim(-0.02, 1.05)
            ax.set_ylabel("Empirical 90% Coverage" if col == 0 else "")
        else:
            ax.set_ylabel("Width / Labelled Target Scale" if col == 1 else "")

        for p_i, pol in enumerate(policies):
            st = _style_for(styles, pol, p_i)
            ax.plot(
                bins_x,
                agg.loc[pol, [0, 1, 2]].to_numpy(),
                color=st["color"],
                linestyle=st["linestyle"],
                linewidth=st["linewidth"],
                marker=st["marker"],
                markersize=5.2,
                label=names.get(pol, pol.replace("_", " ").title()) if (row == 0 and col == 0) else None,
            )
        ax.set_xticks(bins_x)
        ax.set_xticklabels(["Low (1)", "Mid (2)", "High (3)"])
        ax.set_xlabel("Target Severity Bin ($r_y$)" if row == 0 else "Covariate Shift Bin ($r_x$)")
        ax.set_title(title)

    if has_regimes:
        sel = selections.copy()
        sel["regime"] = np.where(sel["scenario"].eq("random"), "random", "ood")
        sel["finite_width"] = sel["normalized_interval_width"].where(
            np.isfinite(sel["normalized_interval_width"])
        )
        task_lvl = sel.groupby(["task_id", "model_id", "regime", "policy"], as_index=False)[
            ["covered_90", "finite_width"]
        ].mean(numeric_only=True)
        reg_agg = task_lvl.groupby(["model_id", "regime", "policy"], as_index=False)[
            ["covered_90", "finite_width"]
        ].mean(numeric_only=True)

        reg_panels = [
            (0, "catboost_ensemble", "covered_90", "CatBoost: Coverage (ID vs OOD)"),
            (1, "catboost_ensemble", "finite_width", "CatBoost: Norm. Width (ID vs OOD)"),
            (2, "rf", "covered_90", "RF: Coverage (ID vs OOD)"),
            (3, "rf", "finite_width", "RF: Norm. Width (ID vs OOD)"),
        ]
        reg_x = [0, 1]
        for col, model_id, metric, title in reg_panels:
            ax = axes[2, col]
            sub = reg_agg[reg_agg["model_id"] == model_id]
            piv_reg = sub.pivot(index="policy", columns="regime", values=metric).reindex(policies)
            if metric == "covered_90":
                ax.axhspan(0.85, 0.95, color="#CCCCCC", alpha=0.35, zorder=0)
                ax.axhline(0.90, color="#444444", linestyle="--", linewidth=1.0, zorder=1)
                ax.set_ylim(-0.02, 1.05)
                ax.set_ylabel("Empirical 90% Coverage" if col == 0 else "")
            else:
                ax.set_ylabel("Width / Labelled Target Scale" if col == 1 else "")

            for p_i, pol in enumerate(policies):
                st = _style_for(styles, pol, p_i)
                ys = [piv_reg.loc[pol, "random"], piv_reg.loc[pol, "ood"]]
                ax.plot(
                    reg_x,
                    ys,
                    color=st["color"],
                    linestyle=st["linestyle"],
                    linewidth=st["linewidth"],
                    marker=st["marker"],
                    markersize=5.4,
                )
            ax.set_xticks(reg_x)
            ax.set_xticklabels(["Random (ID)", "OOD (S1–S3)"])
            ax.set_xlim(-0.22, 1.22)
            ax.set_xlabel("Evaluation Regime")
            ax.set_title(title)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="lower center", bbox_to_anchor=(0.5, 0.012),
        ncol=5, frameon=True, fontsize=8.3,
    )
    fig.suptitle(
        f"Uncertainty Interval Calibration Under Target, Covariate & ID/OOD Regimes ({fc['task_id'].nunique()}-Task Equal-Weighted Mean)",
        fontsize=12.5,
        fontweight="bold",
        y=0.96,
    )
    fig.savefig(out_dir / "fig3_uncertainty_calibration_diagnostics.png")
    plt.close(fig)


def make_fig4_heatmap_and_ablation(metrics: pd.DataFrame, ht: pd.DataFrame, styles: dict, out_dir: Path) -> None:
    """Task-level paired AUC gains vs Standard BO & Random baseline + 2x2 ablation decomposition."""
    case_avg = metrics.groupby(
        ["task_id", "model_id", "scenario", "seed", "policy"], as_index=False
    )["normalized_discovery_auc"].mean()
    piv = case_avg.pivot(
        index=["task_id", "model_id", "scenario", "seed"],
        columns="policy",
        values="normalized_discovery_auc",
    )
    piv["ry_gain"] = piv["set_ry"] - piv["ei"]
    piv["rx_gain"] = piv["set_rx"] - piv["ei"]
    piv["interaction"] = piv["set_sa_bo"] - piv["set_ry"] - piv["set_rx"] + piv["ei"]
    piv["full_gain"] = piv["set_sa_bo"] - piv["ei"]
    has_random_policy = "random" in piv.columns
    if has_random_policy:
        piv["gain_vs_random"] = piv["set_sa_bo"] - piv["random"]

    ht_s1 = ht[
        (ht["hypothesis"] == "H2")
        & (ht["endpoint"] == "normalized_discovery_auc")
        & (ht["comparison"] == "Full Set-Level SA-BO vs Standard BO")
    ].set_index(["task_id", "model_id", "scenario"])

    tasks = _resolve_tasks(piv.index.get_level_values("task_id"))
    n_rows = 3 if has_random_policy else 2
    row_base = 11.4 if has_random_policy else 8.6
    fig_h = max(row_base, (4.8 if has_random_policy else 3.6) + 0.58 * len(tasks))
    fig, axes = plt.subplots(n_rows, 2, figsize=(13.8, fig_h), constrained_layout=False)
    plt.subplots_adjust(
        left=0.14,
        right=0.94,
        top=0.91 if has_random_policy else 0.89,
        bottom=0.07 if has_random_policy else 0.11,
        wspace=0.24,
        hspace=0.35,
    )

    scenarios = [s for s in ["random", "S1", "S2", "S3"] if s in set(piv.index.get_level_values("scenario"))]
    short_tasks = [_short_task(t) for t in tasks]

    # Row 0: Heatmaps of Full Set-Level SA-BO - Standard BO AUC across tasks x active scenarios
    for col_idx, model_id in enumerate(["catboost_ensemble", "rf"]):
        ax = axes[0, col_idx]
        mat = (
            piv.xs(model_id, level="model_id")["full_gain"]
            .groupby(level=["task_id", "scenario"])
            .mean()
            .unstack("scenario")
            .loc[tasks, scenarios]
        )
        im = ax.imshow(mat.to_numpy(), cmap="RdBu_r", vmin=-0.20, vmax=0.14, aspect="auto")
        ax.grid(False)
        ax.set_xticks(range(len(scenarios)))
        ax.set_xticklabels(["Random (ID)" if s == "random" else s for s in scenarios])
        ax.set_yticks(np.arange(len(tasks)))
        ax.set_yticklabels(short_tasks if col_idx == 0 else [])
        ax.set_title(f"{MODEL_LABELS[model_id]}: $\\Delta$AUC (Full SA-BO $-$ Standard BO)")
        for r_i, t_name in enumerate(tasks):
            for c_i, sc in enumerate(scenarios):
                val = mat.loc[t_name, sc]
                sig = ""
                if (sc == "S1" and (t_name, model_id, sc) in ht_s1.index
                        and ht_s1.loc[(t_name, model_id, sc), "bh_adjusted_p"] < 0.05):
                    sig = "*"
                txt_color = "white" if abs(val) > 0.095 else "#111111"
                ax.text(c_i, r_i, f"{val:+.3f}{sig}", ha="center", va="center", color=txt_color, fontsize=8.2)
        if col_idx == 1:
            cbar = fig.colorbar(im, ax=axes[0, :].ravel().tolist(), shrink=0.88, pad=0.02)
            cbar.set_label("Gain vs Standard BO", fontsize=8.5)

    # Row 1 (when Random policy exists): Heatmaps of Full Set-Level SA-BO - Random Baseline AUC
    if has_random_policy:
        rand_vmax = max(
            0.50,
            float(
                piv["gain_vs_random"]
                .groupby(level=["model_id", "task_id", "scenario"])
                .mean()
                .max()
            ),
        )
        for col_idx, model_id in enumerate(["catboost_ensemble", "rf"]):
            ax = axes[1, col_idx]
            mat_r = (
                piv.xs(model_id, level="model_id")["gain_vs_random"]
                .groupby(level=["task_id", "scenario"])
                .mean()
                .unstack("scenario")
                .loc[tasks, scenarios]
            )
            im_r = ax.imshow(mat_r.to_numpy(), cmap="YlOrRd", vmin=0.0, vmax=rand_vmax, aspect="auto")
            ax.grid(False)
            ax.set_xticks(range(len(scenarios)))
            ax.set_xticklabels(["Random (ID)" if s == "random" else s for s in scenarios])
            ax.set_yticks(np.arange(len(tasks)))
            ax.set_yticklabels(short_tasks if col_idx == 0 else [])
            ax.set_title(f"{MODEL_LABELS[model_id]}: $\\Delta$AUC (Full SA-BO $-$ Random Baseline)")
            for r_i, t_name in enumerate(tasks):
                for c_i, sc in enumerate(scenarios):
                    val = mat_r.loc[t_name, sc]
                    txt_color = "white" if val > 0.55 * rand_vmax else "#111111"
                    ax.text(c_i, r_i, f"{val:+.3f}", ha="center", va="center", color=txt_color, fontsize=8.2)
            if col_idx == 1:
                cbar_r = fig.colorbar(im_r, ax=axes[1, :].ravel().tolist(), shrink=0.88, pad=0.02)
                cbar_r.set_label("Gain vs Random Baseline", fontsize=8.5)

    # Bottom row: 2x2 Ablation decomposition (S1-S3 Avg bars + Random ID Net Gain diamond)
    ab_row = 2 if has_random_policy else 1
    ood_scens = [s for s in ["S1", "S2", "S3"] if s in scenarios] or scenarios
    piv_ood = piv.loc[piv.index.get_level_values("scenario").isin(ood_scens)]
    has_random_scen = "random" in scenarios
    piv_id = piv.loc[piv.index.get_level_values("scenario") == "random"] if has_random_scen else None
    comps = [
        ("ry_gain", "Set Ry effect", styles["set_ry"]["color"]),
        ("rx_gain", "Set Rx effect", styles["set_rx"]["color"]),
        ("interaction", "Synergy (Interaction)", "#F39C12"),
    ]
    for col_idx, model_id in enumerate(["catboost_ensemble", "rf"]):
        ax = axes[ab_row, col_idx]
        ab = (
            piv_ood.xs(model_id, level="model_id")[["ry_gain", "rx_gain", "interaction", "full_gain"]]
            .groupby(level="task_id")
            .mean()
            .loc[tasks]
        )
        y_pos = np.arange(len(tasks))
        bar_h = 0.24
        for idx, (col_key, lbl, col_hex) in enumerate(comps):
            offset = (idx - 1) * bar_h
            ax.barh(
                y_pos + offset,
                ab[col_key].to_numpy(),
                height=bar_h,
                color=col_hex,
                alpha=0.88,
                label=lbl if col_idx == 0 else None,
            )
        ax.scatter(
            ab["full_gain"].to_numpy(),
            y_pos,
            color=styles["set_sa_bo"]["color"],
            marker="*",
            s=80,
            zorder=5,
            edgecolor="#111111",
            linewidth=0.5,
            label="Net Gain (OOD S1–S3)" if col_idx == 0 else None,
        )
        if piv_id is not None:
            id_net = (
                piv_id.xs(model_id, level="model_id")["full_gain"]
                .groupby(level="task_id")
                .mean()
                .loc[tasks]
            )
            ax.scatter(
                id_net.to_numpy(),
                y_pos,
                facecolor="#FFFFFF",
                edgecolor="#111111",
                marker="D",
                s=34,
                zorder=6,
                linewidth=1.1,
                label="Net Gain (Random ID)" if col_idx == 0 else None,
            )
        ax.axvline(0.0, color="#222222", linewidth=1.0)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(short_tasks if col_idx == 0 else [])
        ax.set_xlim(-0.22, 0.19)
        ax.set_xlabel("Mean $\\Delta$ Discovery AUC vs Standard BO")
        ax.set_title(f"{MODEL_LABELS[model_id]}: 2$\\times$2 Component Ablation by Task")
        ax.invert_yaxis()

    axes[ab_row, 0].legend(loc="upper left", frameon=True, fontsize=7.6)

    fig.suptitle(
        "Task-Level Gains vs Standard BO & Random Baseline, Plus 2$\\times$2 Component Ablation",
        fontsize=12.5,
        fontweight="bold",
        y=0.96,
    )
    fig.savefig(out_dir / "fig4_task_gains_and_ablation.png")
    plt.close(fig)


def make_fig5_skill_and_diversity(
    metrics: pd.DataFrame, rounds: pd.DataFrame, skill: pd.DataFrame, styles: dict, names: dict,
    out_dir: Path,
) -> None:
    """Surrogate skill monitor (including Random & ID/OOD) and full 9-strategy diversity-discovery trade-off."""
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.2), constrained_layout=False)
    plt.subplots_adjust(left=0.07, right=0.97, top=0.89, bottom=0.08, wspace=0.22, hspace=0.36)

    # Top row: Surrogate skill advantage by model across tasks (Random vs Standard BO vs Full SA-BO ID/OOD)
    tasks = _resolve_tasks(skill["task_id"])
    short_tasks = [_short_task(t) for t in tasks]
    has_random_pol = "random" in set(skill["policy"])
    has_random_scen = "random" in set(skill["scenario"])
    x = np.arange(len(tasks))

    sk_groups: list[tuple[str, str, pd.DataFrame, float]] = []
    if has_random_pol:
        sk_groups.append((
            "Random (Pooled)",
            styles["random"]["color"],
            skill[skill["policy"] == "random"],
            -1.5,
        ))
    sk_groups.append((
        "Standard BO (Pooled)",
        styles["ei"]["color"],
        skill[skill["policy"] == "ei"],
        -0.5 if has_random_pol else -1.0,
    ))
    if has_random_scen:
        sk_groups.append((
            "Full SA-BO (Random ID)",
            "#F39C12",
            skill[(skill["policy"] == "set_sa_bo") & (skill["scenario"] == "random")],
            0.5 if has_random_pol else 0.0,
        ))
        sk_groups.append((
            "Full SA-BO (OOD S1–S3)",
            styles["set_sa_bo"]["color"],
            skill[(skill["policy"] == "set_sa_bo") & (skill["scenario"].isin(["S1", "S2", "S3"]))],
            1.5 if has_random_pol else 1.0,
        ))
    else:
        sk_groups.append((
            "Full SA-BO",
            styles["set_sa_bo"]["color"],
            skill[skill["policy"] == "set_sa_bo"],
            0.5 if has_random_pol else 1.0,
        ))

    bar_w = min(0.20, 0.78 / max(len(sk_groups), 1))
    ymax_skill = 1.5
    skill_series: dict[tuple[str, str], np.ndarray] = {}
    for model_id in ["catboost_ensemble", "rf"]:
        for lbl, _, sub_df, _ in sk_groups:
            med = (
                sub_df[sub_df["model_id"] == model_id]
                .groupby("task_id")["skill_advantage"]
                .median()
                .reindex(tasks)
                .to_numpy(dtype=float)
            )
            skill_series[(model_id, lbl)] = med
            if np.isfinite(med).any():
                ymax_skill = max(ymax_skill, float(np.nanmax(med)))

    for col_idx, model_id in enumerate(["catboost_ensemble", "rf"]):
        ax = axes[0, col_idx]
        for lbl, col_hex, _, slot in sk_groups:
            vals = skill_series[(model_id, lbl)]
            ax.bar(
                x + slot * bar_w,
                vals,
                width=bar_w,
                color=col_hex,
                edgecolor="#333333",
                linewidth=0.45,
                label=lbl if col_idx == 0 else None,
            )
        ax.axhline(1.0, color="#222222", linestyle="--", linewidth=1.0)
        ax.set_xticks(x)
        ax.set_xticklabels(short_tasks, rotation=32 if len(tasks) > 8 else 24, ha="right", fontsize=6.6 if len(tasks) > 8 else 8.0)
        ax.set_ylim(0, ymax_skill * 1.12)
        ax.set_ylabel("Median Skill ($\\mathrm{MAE}_{\\mathrm{mean}} / \\mathrm{MAE}_{\\mathrm{model}}$)" if col_idx == 0 else "")
        ax.set_title(f"{MODEL_LABELS[model_id]}: Surrogate Skill (Random vs BO & ID vs OOD)")
    axes[0, 0].legend(loc="upper right", fontsize=7.6, frameon=True, ncol=2)

    # Bottom row: Trade-off scatter (Mean Batch Diversity vs Discovery AUC) for ALL 9 strategies including Random
    case_m = metrics.groupby(["task_id", "model_id", "scenario", "seed", "policy"], as_index=False)[
        ["normalized_discovery_auc", "hidden_discovery_auc"]
    ].mean()
    m_avg = case_m.groupby(["task_id", "model_id", "scenario", "policy"], as_index=False).mean(numeric_only=True)
    m_pol = m_avg.groupby(["model_id", "policy"], as_index=False)[["normalized_discovery_auc", "hidden_discovery_auc"]].mean()

    r_case = rounds.groupby(["task_id", "model_id", "scenario", "seed", "policy"], as_index=False)[
        ["batch_diversity", "max_batch_cluster_share"]
    ].mean()
    r_avg = r_case.groupby(["task_id", "model_id", "scenario", "policy"], as_index=False).mean(numeric_only=True)
    r_pol = r_avg.groupby(["model_id", "policy"], as_index=False)[["batch_diversity", "max_batch_cluster_share"]].mean()

    merged = m_pol.merge(r_pol, on=["model_id", "policy"])
    policies = _active_policies(metrics)

    for p_idx, model_id in enumerate(["catboost_ensemble", "rf"]):
        ax = axes[1, p_idx]
        sub = merged[merged["model_id"] == model_id].set_index("policy").loc[policies]
        non_rand = sub.drop(index="random", errors="ignore")
        rand_auc = float(sub.loc["random", "normalized_discovery_auc"]) if "random" in sub.index else None

        if rand_auc is not None:
            ax.axhline(
                rand_auc,
                color=styles["random"]["color"],
                linestyle="--",
                linewidth=1.1,
                alpha=0.85,
                zorder=2,
            )

        for p_i, pol in enumerate(policies):
            row = sub.loc[pol]
            st = _style_for(styles, pol, p_i)
            ax.scatter(
                row["batch_diversity"],
                row["normalized_discovery_auc"],
                color=st["color"],
                marker=st["marker"],
                s=115 if pol == "set_sa_bo" else (90 if pol == "random" else 70),
                edgecolor="#111111" if st["marker"] not in ("x", "X", "P") else None,
                linewidth=0.75,
                zorder=5,
            )

        # Clean leader-line labels for BO/greedy cluster + direct label on Random point
        if not non_rand.empty:
            ordered_nr = non_rand.sort_values("normalized_discovery_auc", ascending=False)
            y_hi = max(0.38, float(ordered_nr["normalized_discovery_auc"].max()) + 0.02)
            y_lo = min(0.24, float(ordered_nr["normalized_discovery_auc"].min()) - 0.03)
            anchors = np.linspace(y_hi, y_lo, len(ordered_nr))
            label_x = float(ordered_nr["batch_diversity"].max()) + 0.14
            for lbl_i, (pol, row) in enumerate(ordered_nr.iterrows()):
                ax.annotate(
                    names.get(pol, pol.replace("_", " ").title()),
                    (row["batch_diversity"], row["normalized_discovery_auc"]),
                    xytext=(label_x, float(anchors[lbl_i])),
                    textcoords="data",
                    ha="left",
                    va="center",
                    fontsize=7.8,
                    color="#111111",
                    fontweight="bold" if pol == "set_sa_bo" else "normal",
                    arrowprops={"arrowstyle": "-", "color": "#777777", "lw": 0.7, "shrinkA": 2, "shrinkB": 3},
                    zorder=6,
                )

        if "random" in sub.index:
            r_row = sub.loc["random"]
            ax.annotate(
                f"Random Baseline\n(Div={r_row['batch_diversity']:.2f}, AUC={r_row['normalized_discovery_auc']:.3f})",
                (r_row["batch_diversity"], r_row["normalized_discovery_auc"]),
                xytext=(-14, 18),
                textcoords="offset points",
                ha="right",
                va="bottom",
                fontsize=7.7,
                fontweight="bold",
                color="#333333",
                arrowprops={"arrowstyle": "->", "color": "#666666", "lw": 0.9, "shrinkA": 2, "shrinkB": 4},
                bbox={"boxstyle": "round,pad=0.25", "facecolor": "#F5F5F5", "edgecolor": "#CCCCCC"},
                zorder=6,
            )

        max_div = max(2.85, float(sub["batch_diversity"].max()) + 0.16)
        min_auc = min(0.05, float(sub["normalized_discovery_auc"].min()) - 0.03)
        ax.set_xlabel("Mean Within-Batch Diversity")
        ax.set_ylabel("Mean Discovery AUC" if p_idx == 0 else "")
        ax.set_title(f"{MODEL_LABELS[model_id]}: Diversity vs Discovery (All {len(policies)} Strategies)")
        ax.set_xlim(1.34, max_div)
        ax.set_ylim(min_auc, 0.41)

    fig.suptitle(
        "Surrogate Skill Advantage & Exploration–Exploitation Trade-off (Including Random Baseline)",
        fontsize=12.5,
        fontweight="bold",
        y=0.96,
    )
    fig.savefig(out_dir / "fig5_skill_and_diversity_tradeoff.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, default=CAMPAIGN_DIR)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    campaign_dir = args.campaign.resolve()
    out_dir = (args.output.resolve() if args.output
               else campaign_dir / "reported/figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((campaign_dir / "manifest.json").read_text(encoding="utf-8"))
    inputs = [
        "diagnostics/metrics.csv", "diagnostics/hypothesis_tests.csv",
        "diagnostics/frontier_coverage.csv", "data/rounds.csv",
        "diagnostics/skill_monitor.csv", "reported/method_names.csv",
    ]
    if (campaign_dir / "data/selections.csv").is_file():
        inputs.append("data/selections.csv")
    if manifest.get("status") != "complete":
        raise ValueError("The campaign must be complete before rendering its summary")
    for member in inputs:
        if (member in manifest["artifacts_sha256"]
                and sha256(campaign_dir / member) != manifest["artifacts_sha256"][member]):
            raise ValueError(f"Campaign artifact hash mismatch: {member}")
    styles = setup_style()
    metrics, ht, fc, rounds, skill, selections, names = load_data(campaign_dir)

    make_fig1_discovery_overview(metrics, styles, names, out_dir)
    make_fig2_trajectories_and_wt(rounds, styles, names, out_dir)
    make_fig3_calibration_diagnostics(fc, selections, styles, names, out_dir)
    make_fig4_heatmap_and_ablation(metrics, ht, styles, out_dir)
    make_fig5_skill_and_diversity(metrics, rounds, skill, styles, names, out_dir)

    representative_names = ["Ti-UTS_catboost_ensemble_ei.png", "Al-UTS_catboost_ensemble_ei.png"]
    for fname in representative_names:
        source = campaign_dir / "diagnostics/task_curves" / fname
        member = f"diagnostics/task_curves/{fname}"
        if sha256(source) != manifest["artifacts_sha256"][member]:
            raise ValueError(f"Campaign artifact hash mismatch: {member}")
        shutil.copyfile(source, out_dir / fname)

    figure_names = [
        "fig1_cross_task_discovery_overview.png",
        "fig2_trajectories_and_adaptive_wt.png",
        "fig3_uncertainty_calibration_diagnostics.png",
        "fig4_task_gains_and_ablation.png",
        "fig5_skill_and_diversity_tradeoff.png",
        *representative_names,
    ]
    from PIL import Image

    for fname in figure_names:
        with Image.open(out_dir / fname) as image:
            if image.format != "PNG" or min(image.info.get("dpi", (0, 0))) < 599:
                raise ValueError(f"Expected a 600 dpi PNG: {out_dir / fname}")
            image.verify()
    atomic_json(out_dir.parent / "manifest.json", {
        "schema_version": 1,
        "status": "complete",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "campaign_fingerprint": manifest["fingerprint"],
        "campaign_manifest_sha256": sha256(campaign_dir / "manifest.json"),
        "inputs_sha256": {member: sha256(campaign_dir / member) for member in inputs},
        "plot_script_sha256": sha256(Path(__file__)),
        "artifacts_sha256": {name: sha256(out_dir / name) for name in figure_names},
        "format": "PNG_only",
        "dpi": 600,
        "reproduce": (
            "python -B -m scripts.campaign.plot_summary "
            f"--campaign {campaign_dir.relative_to(REPOSITORY).as_posix()}"
        ),
    })
    print("Generated figures in", out_dir)


if __name__ == "__main__":
    main()
