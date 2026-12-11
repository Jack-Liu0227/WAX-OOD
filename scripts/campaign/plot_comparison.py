"""Render discovery curves and uncertainty diagnostics as 600 dpi PNG."""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import delayed

from campaign.naming import ALL_METHOD_NAMES, METHOD_NAMES, method_label
from scripts._shared.parallel import DEFAULT_JOBS, run_parallel, validate_jobs

PREFERRED_ORDER = [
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
FALLBACK_PALETTE = [
    ("#332288", "-", "p"),
    ("#44AA99", "--", "h"),
    ("#DDCC77", "-.", "<"),
    ("#AA4499", ":", ">"),
    ("#882255", "--", "8"),
]

# High-contrast, colorblind-safe Okabe-Ito + Bright palette with distinct linestyles & markers
POLICY_STYLES: dict[str, dict[str, object]] = {
    "random": {"color": "#7F7F7F", "ls": ":", "marker": "d", "lw": 1.35},
    "greedy": {"color": "#8C564B", "ls": "--", "marker": "v", "lw": 1.50},
    "ei": {"color": "#0072B2", "ls": "-", "marker": "^", "lw": 1.75},
    "ucb": {"color": "#17BECF", "ls": "-.", "marker": "s", "lw": 1.55},
    "state_aware": {"color": "#2CA02C", "ls": "--", "marker": "o", "lw": 1.50},
    "state_aware_nn": {"color": "#BCBD22", "ls": ":", "marker": "P", "lw": 1.50},
    "ei_global": {"color": "#E69F00", "ls": (0, (3, 1, 1, 1)), "marker": "p", "lw": 1.65},
    "ei_severity": {"color": "#9467BD", "ls": "--", "marker": "D", "lw": 1.60},
    "ei_gate_raw": {"color": "#1F77B4", "ls": "-.", "marker": "X", "lw": 1.55},
    "ei_gate_severity": {"color": "#D62728", "ls": "-", "marker": "*", "lw": 2.10},
    "ei_shift_weighted": {"color": "#E377C2", "ls": ":", "marker": "h", "lw": 1.55},
    "set_ry_grid": {"color": "#BC80BD", "ls": ":", "marker": "<", "lw": 1.55},
    "set_ry": {"color": "#8E44AD", "ls": "--", "marker": "D", "lw": 1.70},
    "set_ry_bidir": {"color": "#332288", "ls": (0, (4, 1.5)), "marker": "h", "lw": 1.70},
    "set_rx": {"color": "#009E73", "ls": "-.", "marker": "P", "lw": 1.70},
    "set_rx_fixed": {"color": "#E7298A", "ls": ":", "marker": "X", "lw": 1.65},
    "set_sa_bo": {"color": "#D62728", "ls": "-", "marker": "o", "lw": 2.20},
}
COLORS = {
    **{k: str(v["color"]) for k, v in POLICY_STYLES.items()},
    **{k: str(POLICY_STYLES.get(k, {}).get("color", "#333333")) for k in METHOD_NAMES},
}


def _policy_style(policy: str, index: int = 0) -> dict[str, object]:
    if policy in POLICY_STYLES:
        return POLICY_STYLES[policy]
    color, ls, marker = FALLBACK_PALETTE[index % len(FALLBACK_PALETTE)]
    return {"color": color, "ls": ls, "marker": marker, "lw": 1.55}


def _ordered_policies(values: pd.Series) -> list[str]:
    present = set(values.dropna().astype(str).unique())
    ordered = [p for p in PREFERRED_ORDER if p in present]
    extras = sorted(present - set(ordered))
    return [*ordered, *extras]


def figure_name(task: str, model: str, acquisition: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", f"{task}_{model}_{acquisition}") + ".png"


def _render_one_curve(
    reported: Path,
    task: str,
    model: str,
    acquisition: str,
    group: pd.DataFrame,
    selected: pd.DataFrame,
    fit_group: pd.DataFrame,
) -> None:
    scenarios = [s for s in ("random", "S1", "S2", "S3") if s in set(group.scenario)] or ["S1", "S2", "S3"]
    policies = _ordered_policies(group.policy)
    figure, axes = plt.subplots(2, max(3, len(scenarios)), figsize=(3.7 * max(3, len(scenarios)), 6.8), constrained_layout=True)
    for column, scenario in enumerate(scenarios):
        axis = axes[0, column]
        scenario_group = group.loc[group.scenario.eq(scenario)]
        for idx, policy in enumerate(policies):
            policy_group = scenario_group.loc[scenario_group.policy.eq(policy)]
            if policy_group.empty:
                continue
            st = _policy_style(policy, idx)
            col_hex = str(st["color"])
            per_seed = policy_group.groupby(["seed", "round"]).top_fraction_found.mean()
            means = per_seed.groupby("round").mean()
            every = max(1, len(means) // 5)
            axis.plot(
                means.index,
                means,
                label=ALL_METHOD_NAMES.get(policy, method_label(policy)),
                color=col_hex,
                linestyle=st["ls"],
                linewidth=float(st["lw"]),
                marker=str(st["marker"]),
                markersize=4.2 if policy == "set_sa_bo" else 3.6,
                markevery=every,
                zorder=5 if policy == "set_sa_bo" else 3,
            )
            if policy_group.seed.nunique() > 1:
                errors = per_seed.groupby("round").sem().reindex(means.index).fillna(0)
                axis.fill_between(means.index, means - errors, means + errors,
                                  color=col_hex, alpha=0.09)
        axis.set(title=f"{scenario}: top-alloy discovery", xlabel="Round", ylim=(0, 1.02))
        if scenario_group.empty:
            axis.text(0.5, 0.5, "Not run", transform=axis.transAxes, ha="center")
    axes[0, 0].set_ylabel("Fraction of global top 5% found")
    for idx, policy in enumerate(policies):
        part = selected.loc[selected.policy.eq(policy)].sort_values("bin")
        if part.empty:
            continue
        st = _policy_style(policy, idx)
        col_hex = str(st["color"])
        axes[1, 0].plot(
            part.bin + 1,
            part.coverage_90,
            color=col_hex,
            linestyle=st["ls"],
            linewidth=float(st["lw"]),
            marker=str(st["marker"]),
            markersize=5.0,
            label=ALL_METHOD_NAMES.get(policy, method_label(policy)),
            zorder=5 if policy == "set_sa_bo" else 3,
        )
        width = part.normalized_mean_width.where(np.isfinite(part.normalized_mean_width))
        axes[1, 1].plot(
            part.bin + 1,
            width,
            color=col_hex,
            linestyle=st["ls"],
            linewidth=float(st["lw"]),
            marker=str(st["marker"]),
            markersize=5.0,
            zorder=5 if policy == "set_sa_bo" else 3,
        )
        for bin_id in part.bin.loc[np.isinf(part.normalized_mean_width)]:
            axes[1, 1].text(bin_id + 1, 0.96, "∞", color=col_hex, ha="center",
                            transform=axes[1, 1].get_xaxis_transform())
    axes[1, 0].axhspan(0.85, 0.95, color="grey", alpha=0.15)
    axes[1, 0].axhline(0.9, color="grey", linewidth=0.8, linestyle="--")
    axes[1, 0].set(title="Selected-candidate interval coverage", xlabel="Realized target-severity bin",
                   ylabel="Empirical coverage", ylim=(0, 1.02), xticks=[1, 2, 3])
    axes[1, 1].set(title="Interval width", xlabel="Realized target-severity bin",
                   ylabel="Width / labelled target scale", xticks=[1, 2, 3])
    for idx, policy in enumerate(policies):
        part = fit_group.loc[fit_group.policy.eq(policy)]
        if part.empty:
            continue
        st = _policy_style(policy, idx)
        means = part.groupby("round").supported_fraction.mean()
        axes[1, 2].plot(
            means.index,
            means,
            color=str(st["color"]),
            linestyle=st["ls"],
            linewidth=float(st["lw"]),
            marker=str(st["marker"]),
            markersize=3.4,
            markevery=max(1, len(means) // 5),
            zorder=5 if policy == "set_sa_bo" else 3,
        )
    axes[1, 2].set(title="Raw-uncertainty informativeness gate", xlabel="Round",
                   ylabel="Supported pool fraction", ylim=(0, 1.02))
    handles, labels = axes[1, 0].get_legend_handles_labels()
    if handles:
        figure.legend(handles, labels,
                      loc="outside lower center", ncol=min(5, len(handles)), frameon=False, fontsize=9)
    if axes.shape[1] > 3:
        for col in range(3, axes.shape[1]):
            axes[1, col].set_visible(False)
    for axis in axes.flat:
        if not axis.get_visible():
            continue
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.15)
    figure.suptitle(f"{task} | {model} | {acquisition} | "
                   f"{group.seed.nunique()} seed(s), {group['round'].max()} round(s)")
    figure.savefig(reported / figure_name(task, model, acquisition), dpi=600, format="png")
    plt.close(figure)


def render_campaign(
    output: Path,
    rounds: pd.DataFrame,
    coverage: pd.DataFrame,
    fits: pd.DataFrame,
    *,
    jobs: int = DEFAULT_JOBS,
) -> None:
    jobs = validate_jobs(jobs)
    reported = output / "diagnostics/task_curves"
    reported.mkdir(exist_ok=True)
    fits = fits.reindex(columns=fits.columns.union(
        ["task_id", "model_id", "acquisition_rule", "policy", "round", "supported_fraction"]
    ))
    cov_realized = coverage.loc[coverage.axis.eq("realized_r_y")]
    scheduled = []
    for (task, model, acquisition), group in rounds.groupby(
        ["task_id", "model_id", "acquisition_rule"]
    ):
        selected = cov_realized.loc[
            cov_realized.task_id.eq(task)
            & cov_realized.model_id.eq(model)
            & cov_realized.acquisition_rule.eq(acquisition)
        ]
        fit_group = fits.loc[
            fits.task_id.eq(task)
            & fits.model_id.eq(model)
            & fits.acquisition_rule.eq(acquisition)
        ]
        scheduled.append(
            delayed(_render_one_curve)(
                reported, task, model, acquisition, group, selected, fit_group
            )
        )
    run_parallel(scheduled, jobs=jobs)
