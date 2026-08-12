from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .output import ACQUISITION_OUTPUT_SCHEMA_VERSION


PRIMARY_POLICIES = ("wax_contribution", "uncertainty", "random")
POLICY_LABELS = {
    "wax_contribution": "WaX contribution",
    "uncertainty": "Uncertainty",
    "random": "Random",
    "kcenter": "k-center",
    "oracle_error": "Oracle diagnostic",
    "transport_marginal": "Transport marginal",
}
POLICY_COLORS = {
    "wax_contribution": "#0072B2",
    "uncertainty": "#D55E00",
    "random": "#6F7782",
    "kcenter": "#009E73",
    "oracle_error": "#999999",
    "transport_marginal": "#CC79A7",
}
ACCENT = "#0072B2"


def _style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 7,
            "axes.labelsize": 7,
            "axes.titlesize": 8,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
            "legend.fontsize": 6,
            "axes.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def _export(figure: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path.with_suffix(".png"), dpi=600, bbox_inches="tight")
    plt.close(figure)


def _bootstrap(values: np.ndarray, draws: int = 2_000, seed: int = 42) -> tuple[float, float]:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    samples = finite[rng.integers(0, finite.size, size=(draws, finite.size))].mean(axis=1)
    return tuple(float(value) for value in np.quantile(samples, [0.025, 0.975]))


def _metric_rows(root: Path) -> pd.DataFrame:
    frame = pd.read_csv(root / "metric_summary.csv")
    required = {"task_id", "policy", "acquisition_seed", "model_seed", "partition_seed", "budget_fraction"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"acquisition metric table is missing columns: {sorted(missing)}")
    config_payload = json.loads((root / "run_config.json").read_text(encoding="utf-8"))
    anchors = np.asarray(
        config_payload["config"]["budgets"]["fractions"],
        dtype=float,
    )
    actual = frame["budget_fraction"].to_numpy(dtype=float)
    frame["budget_fraction_actual"] = actual
    frame["budget_fraction"] = anchors[
        np.argmin(np.abs(actual[:, None] - anchors[None, :]), axis=1)
    ]
    return frame


def _block_curves(
    frame: pd.DataFrame,
    metric: str,
    evaluation_split: str = "paired",
) -> pd.DataFrame:
    selected = frame[
        (frame["evaluation_split"] == evaluation_split)
        & (frame["metric"] == metric)
    ].copy()
    if selected.empty:
        raise ValueError(f"no paired metric rows found for {metric}")
    keys = ["task_id", "alloy", "target", "loco_cluster", "partition_seed", "model_seed", "policy", "budget_fraction"]
    # Random has repeated acquisition seeds; average only within the matched block.
    return selected.groupby(keys, as_index=False, dropna=False)["value"].mean().rename(columns={"value": metric})


def _task_curves(block: pd.DataFrame, metric: str, tasks: Iterable[str]) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    for keys, group in block.groupby(["policy", "budget_fraction"], sort=True):
        policy, budget = keys
        task_values = group.groupby("task_id", as_index=False)[metric].mean()
        values = task_values[metric].to_numpy(dtype=float)
        low, high = _bootstrap(values)
        records.append(
            {
                "policy": policy,
                "policy_label": POLICY_LABELS.get(policy, policy),
                "budget_fraction": float(budget),
                "task_count": int(len(task_values)),
                "mean": float(np.nanmean(values)),
                "ci_low": low,
                "ci_high": high,
                "metric": metric,
            }
        )
    output = pd.DataFrame.from_records(records)
    expected = set(tasks)
    if not output.empty and output["task_count"].min() != len(expected):
        raise ValueError("task-balanced acquisition curve does not contain all expected tasks")
    return output


def _trapezoid(x: np.ndarray, y: np.ndarray) -> float:
    order = np.argsort(x)
    x = x[order]
    y = y[order]
    if x.max() <= x.min():
        return float("nan")
    area = np.trapezoid(y, x) if hasattr(np, "trapezoid") else np.trapz(y, x)
    return float(area / (x.max() - x.min()))


def _block_aulc(block: pd.DataFrame, metric: str) -> pd.DataFrame:
    records = []
    for keys, group in block.groupby(
        ["task_id", "alloy", "target", "loco_cluster", "partition_seed", "model_seed", "policy"],
        sort=False,
    ):
        values = group.sort_values("budget_fraction")
        records.append(
            {
                "task_id": keys[0],
                "alloy": keys[1],
                "target": keys[2],
                "loco_cluster": keys[3],
                "partition_seed": keys[4],
                "model_seed": keys[5],
                "policy": keys[6],
                "metric": metric,
                "aulc": _trapezoid(
                    values["budget_fraction"].to_numpy(dtype=float),
                    values[metric].to_numpy(dtype=float),
                ),
            }
        )
    return pd.DataFrame.from_records(records)


def _task_aulc(block_aulc: pd.DataFrame) -> pd.DataFrame:
    return (
        block_aulc.groupby(["task_id", "policy", "metric"], as_index=False)["aulc"]
        .mean()
        .assign(policy_label=lambda frame: frame["policy"].map(POLICY_LABELS).fillna(frame["policy"]))
    )


def _paired_effects(block_aulc: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for policy, comparator in (
        ("wax_contribution", "random"),
        ("wax_contribution", "uncertainty"),
        ("uncertainty", "random"),
    ):
        baseline = block_aulc[block_aulc["policy"] == comparator][
            ["task_id", "loco_cluster", "partition_seed", "model_seed", "metric", "aulc"]
        ].rename(columns={"aulc": "comparator_aulc"})
        current = block_aulc[block_aulc["policy"] == policy]
        merged = current.merge(
            baseline,
            on=["task_id", "loco_cluster", "partition_seed", "model_seed", "metric"],
            how="inner",
        )
        for (task_id, metric), group in merged.groupby(["task_id", "metric"], sort=False):
            differences = group["aulc"].to_numpy(dtype=float) - group["comparator_aulc"].to_numpy(dtype=float)
            low, high = _bootstrap(differences)
            rows.append(
                {
                    "task_id": task_id,
                    "policy": policy,
                    "policy_label": POLICY_LABELS[policy],
                    "comparator": comparator,
                    "comparator_label": POLICY_LABELS[comparator],
                    "metric": metric,
                    "mean_delta_aulc": float(np.mean(differences)),
                    "ci_low": low,
                    "ci_high": high,
                    "n_blocks": len(group),
                }
            )
    return pd.DataFrame.from_records(rows)


def _sign_flip_p(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not values.size:
        return float("nan")
    observed = abs(float(values.mean()))
    count = 0
    total = 2 ** len(values)
    for mask in range(total):
        signs = np.asarray([1.0 if mask & (1 << index) else -1.0 for index in range(len(values))])
        if abs(float(np.mean(values * signs))) >= observed - 1e-15:
            count += 1
    return count / total


def _paired_effect_summary(effects: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for keys, group in effects.groupby(["policy", "comparator", "metric"], sort=False):
        values = group["mean_delta_aulc"].to_numpy(dtype=float)
        low, high = _bootstrap(values)
        rows.append(
            {
                "policy": keys[0],
                "policy_label": POLICY_LABELS[keys[0]],
                "comparator": keys[1],
                "comparator_label": POLICY_LABELS[keys[1]],
                "metric": keys[2],
                "task_count": len(values),
                "mean_delta_aulc": float(np.mean(values)),
                "ci_low": low,
                "ci_high": high,
                "wins": int(np.sum(values < 0.0)),
                "ties": int(np.sum(np.isclose(values, 0.0))),
                "losses": int(np.sum(values > 0.0)),
                "sign_flip_p": _sign_flip_p(values),
            }
        )
    return pd.DataFrame.from_records(rows)


def _reach_budget(x: np.ndarray, y: np.ndarray, threshold: float) -> float:
    order = np.argsort(x)
    x = x[order]
    y = y[order]
    if y[0] <= threshold:
        return float(x[0])
    for index in range(1, len(x)):
        if y[index] <= threshold:
            if y[index] == y[index - 1]:
                return float(x[index])
            fraction = (threshold - y[index - 1]) / (y[index] - y[index - 1])
            return float(x[index - 1] + fraction * (x[index] - x[index - 1]))
    return float("nan")


def _sample_efficiency(block: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for keys, group in block.groupby(
        ["task_id", "alloy", "target", "loco_cluster", "partition_seed", "model_seed", "policy"],
        sort=False,
    ):
        values = group.sort_values("budget_fraction")
        x = values["budget_fraction"].to_numpy(dtype=float)
        y = values["relative_ood_mae"].to_numpy(dtype=float)
        for target in (0.9, 0.8):
            rows.append(
                {
                    "task_id": keys[0],
                    "alloy": keys[1],
                    "target": keys[2],
                    "loco_cluster": keys[3],
                    "partition_seed": keys[4],
                    "model_seed": keys[5],
                    "policy": keys[6],
                    "threshold_relative_mae": target,
                    "fraction_to_threshold": _reach_budget(x, y, target),
                }
            )
    return pd.DataFrame.from_records(rows)


def _task_efficiency(efficiency: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for keys, group in efficiency.groupby(["policy", "threshold_relative_mae"], sort=True):
        policy, threshold = keys
        task_values = (
            group.groupby("task_id", as_index=False)
            .agg(
                fraction_to_threshold=("fraction_to_threshold", "mean"),
                block_reached_fraction=("fraction_to_threshold", lambda values: values.notna().mean()),
            )
        )
        reached = task_values["fraction_to_threshold"].notna().to_numpy()
        finite = task_values.loc[reached, "fraction_to_threshold"].to_numpy(dtype=float)
        low, high = _bootstrap(finite) if len(finite) >= 2 else (np.nan, np.nan)
        rows.append(
            {
                "policy": policy,
                "policy_label": POLICY_LABELS.get(policy, policy),
                "threshold_relative_mae": threshold,
                "task_count": len(task_values),
                "reached_count": int(reached.sum()),
                "reached_fraction": float(reached.mean()),
                "mean_block_reached_fraction": float(task_values["block_reached_fraction"].mean()),
                "block_count": int(len(group)),
                "block_reached_count": int(group["fraction_to_threshold"].notna().sum()),
                "mean_fraction_to_threshold": float(np.nanmean(finite)) if finite.size else np.nan,
                "ci_low": low,
                "ci_high": high,
            }
        )
    return pd.DataFrame.from_records(rows)


def _plot_main(curves: pd.DataFrame, support: pd.DataFrame, effect_summary: pd.DataFrame, efficiency: pd.DataFrame, output: Path) -> None:
    _style()
    figure, axes = plt.subplots(2, 2, figsize=(7.2, 5.2))
    for axis, frame, ylabel, title, panel in (
        (axes[0, 0], curves, "Relative OOD MAE", "Prediction-error trajectory", "a"),
        (axes[0, 1], support, "Reference $W_x$ closure", "Feature-space support closure", "b"),
    ):
        for policy in PRIMARY_POLICIES:
            selected = frame[frame["policy"] == policy].sort_values("budget_fraction")
            if selected.empty:
                continue
            color = POLICY_COLORS[policy]
            axis.plot(selected["budget_fraction"], selected["mean"], marker="o", markersize=3.2, linewidth=1.3, color=color, label=POLICY_LABELS[policy])
            axis.fill_between(selected["budget_fraction"], selected["ci_low"], selected["ci_high"], color=color, alpha=0.12, linewidth=0)
        axis.set(xlabel="Acquired fraction of pool", ylabel=ylabel, title=title)
        axis.grid(alpha=0.2)
        axis.text(-0.12, 1.04, panel, transform=axis.transAxes, fontsize=8, fontweight="bold")
    axes[0, 0].legend(loc="upper right")

    effect = effect_summary[
        (effect_summary["metric"] == "relative_ood_mae")
        & (effect_summary["policy"] == "wax_contribution")
    ].copy()
    order = ["random", "uncertainty"]
    y = np.arange(len(order))
    values = []
    lows = []
    highs = []
    for comparator in order:
        row = effect[effect["comparator"] == comparator].iloc[0]
        values.append(float(row["mean_delta_aulc"]))
        lows.append(float(row["ci_low"]))
        highs.append(float(row["ci_high"]))
    axes[1, 0].errorbar(
        values,
        y,
        xerr=[np.asarray(values) - np.asarray(lows), np.asarray(highs) - np.asarray(values)],
        fmt="o",
        color=ACCENT,
        capsize=3,
    )
    axes[1, 0].axvline(0, color="black", linewidth=0.7)
    axes[1, 0].set_yticks(y, [f"WaX vs {POLICY_LABELS[value].lower()}" for value in order])
    axes[1, 0].set_xlabel("Δ normalized relative-MAE AULC")
    axes[1, 0].set_title("Paired task-level efficiency difference")
    axes[1, 0].grid(axis="x", alpha=0.2)
    axes[1, 0].text(-0.12, 1.04, "c", transform=axes[1, 0].transAxes, fontsize=8, fontweight="bold")

    for threshold, marker in ((0.9, "o"), (0.8, "s")):
        selected = efficiency[efficiency["threshold_relative_mae"] == threshold]
        for policy in PRIMARY_POLICIES:
            row = selected[selected["policy"] == policy]
            if row.empty:
                continue
            axes[1, 1].errorbar(
                row["mean_fraction_to_threshold"].iloc[0],
                POLICY_LABELS[policy],
                xerr=[
                    [row["mean_fraction_to_threshold"].iloc[0] - row["ci_low"].iloc[0]],
                    [row["ci_high"].iloc[0] - row["mean_fraction_to_threshold"].iloc[0]],
                ],
                marker=marker,
                color=POLICY_COLORS[policy],
                capsize=2,
                linestyle="none",
            )
    axes[1, 1].set_xlim(left=0)
    axes[1, 1].set_xlabel("Acquired fraction to reach threshold")
    axes[1, 1].set_title("Sample efficiency")
    axes[1, 1].text(0.02, 0.98, "○ 10% lower MAE\n□ 20% lower MAE", transform=axes[1, 1].transAxes, va="top", fontsize=6)
    axes[1, 1].text(-0.12, 1.04, "d", transform=axes[1, 1].transAxes, fontsize=8, fontweight="bold")
    figure.tight_layout(w_pad=1.5, h_pad=1.5)
    _export(figure, output)


def _plot_task_supplement(block: pd.DataFrame, output: Path) -> None:
    _style()
    tasks = list(dict.fromkeys(block["task_id"].tolist()))
    figure, axes = plt.subplots(2, 4, figsize=(7.2, 4.1), sharey=False)
    for axis, task_id in zip(axes.ravel(), tasks, strict=False):
        selected_task = block[block["task_id"] == task_id]
        for policy in PRIMARY_POLICIES:
            selected = selected_task[selected_task["policy"] == policy]
            if selected.empty:
                continue
            grouped = selected.groupby("budget_fraction", as_index=False)["relative_ood_mae"].mean()
            axis.plot(grouped["budget_fraction"], grouped["relative_ood_mae"], marker="o", markersize=2.3, linewidth=0.9, color=POLICY_COLORS[policy], label=POLICY_LABELS[policy])
        axis.set_title(str(task_id), fontsize=6.5)
        axis.set_xlabel("Pool fraction")
        axis.set_ylabel("Relative MAE")
        axis.grid(alpha=0.18)
    axes[0, 0].legend(loc="upper right", fontsize=5)
    figure.tight_layout(w_pad=1.0, h_pad=1.0)
    _export(figure, output)


def _plot_secondary(curves: pd.DataFrame, support: pd.DataFrame, output: Path) -> None:
    _style()
    figure, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for axis, frame, metric, ylabel, title in (
        (axes[0], curves, "relative_ood_mae", "Relative OOD MAE", "Secondary policy trajectories"),
        (axes[1], support, "support_closure_reference", "Reference $W_x$ closure", "Secondary support trajectory"),
    ):
        for policy in sorted(frame["policy"].unique()):
            selected = frame[frame["policy"] == policy].sort_values("budget_fraction")
            color = POLICY_COLORS.get(policy, "#6F7782")
            axis.plot(
                selected["budget_fraction"],
                selected["mean"],
                marker="o",
                markersize=3,
                linewidth=1.1,
                color=color,
                label=POLICY_LABELS.get(policy, policy),
            )
            axis.fill_between(selected["budget_fraction"], selected["ci_low"], selected["ci_high"], color=color, alpha=0.12, linewidth=0)
        axis.set(xlabel="Acquired fraction of pool", ylabel=ylabel, title=title)
        axis.grid(alpha=0.2)
        axis.legend(loc="best")
    figure.tight_layout(w_pad=1.5)
    _export(figure, output)


def write_acquisition_reports(root: str | Path, *, expected_tasks: Iterable[str] | None = None) -> Path:
    root = Path(root)
    figures = root / "figures"
    main_figures = figures / "main"
    source_data = root / "source_data"
    main_figures.mkdir(parents=True, exist_ok=True)
    source_data.mkdir(parents=True, exist_ok=True)
    frame = _metric_rows(root)
    tasks = tuple(expected_tasks or sorted(frame["task_id"].unique()))
    workflow = json.loads((root / "workflow_summary.json").read_text(encoding="utf-8"))
    if int(workflow.get("failure_count", 0)) != 0:
        raise RuntimeError("acquisition report requires an empty failure log")
    finished = int(workflow.get("complete_count", 0)) + int(workflow.get("skipped_count", 0))
    if finished != int(workflow.get("run_count", -1)):
        raise RuntimeError("acquisition workflow is not complete")
    if set(frame["task_id"].unique()) != set(tasks):
        raise RuntimeError("acquisition metric table does not match the expected task whitelist")
    manifests = pd.read_csv(root / "acquisition_manifest.csv")
    fold_counts = manifests.groupby("task_id")["loco_cluster"].nunique()
    if not fold_counts.reindex(tasks).eq(5).all() and len(tasks) == 8:
        raise RuntimeError("formal acquisition report requires five LOCO folds per task")
    block_relative = _block_curves(frame, "relative_ood_mae")
    block_support = _block_curves(frame, "support_closure_reference", "support")
    block_aulc = _block_aulc(block_relative, "relative_ood_mae")
    block_aulc_support = _block_aulc(block_support, "support_closure_reference")
    all_block_aulc = pd.concat([block_aulc, block_aulc_support], ignore_index=True)
    task_curves = _task_curves(block_relative, "relative_ood_mae", tasks)
    support_curves = _task_curves(block_support, "support_closure_reference", tasks)
    task_aulc = _task_aulc(all_block_aulc)
    effects = _paired_effects(all_block_aulc)
    effect_summary = _paired_effect_summary(effects)
    efficiency_blocks = _sample_efficiency(block_relative)
    efficiency = _task_efficiency(efficiency_blocks)

    tables = {
        "block_relative_ood_mae": block_relative,
        "block_support_closure": block_support,
        "block_aulc": all_block_aulc,
        "task_balanced_curves": task_curves,
        "task_balanced_support_curves": support_curves,
        "task_policy_aulc": task_aulc,
        "paired_policy_effects": effects,
        "paired_effect_summary": effect_summary,
        "sample_efficiency_blocks": efficiency_blocks,
        "sample_efficiency": efficiency,
    }
    for name, table in tables.items():
        table.to_csv(source_data / f"{name}.csv", index=False)

    _plot_main(
        task_curves,
        support_curves,
        effect_summary,
        efficiency,
        main_figures / "figure_acquisition_main",
    )
    stats = {
        "schema_version": ACQUISITION_OUTPUT_SCHEMA_VERSION,
        "expected_task_count": len(tasks),
        "tasks": list(tasks),
        "policies_present": sorted(frame["policy"].unique().tolist()),
        "run_count": int(frame[["run_id"]].drop_duplicates().shape[0]),
        "failure_count": int(pd.read_csv(root / "failure_log.csv").shape[0]),
        "workflow_run_count": int(workflow["run_count"]),
        "workflow_complete_count": int(workflow["complete_count"]),
        "workflow_skipped_count": int(workflow["skipped_count"]),
        "primary_policy_order": list(PRIMARY_POLICIES),
        "metric_definitions": {
            "relative_ood_mae": "evaluation MAE at budget divided by that run's budget-0 evaluation MAE",
            "support_closure_reference": "1 - fixed-T0-reference W_x at budget / fixed-T0-reference W_x at budget 0",
            "normalized_aulc": "trapezoid area over acquired fraction, divided by the observed budget span",
        },
    }
    (root / "acquisition_statistics.json").write_text(
        json.dumps(stats, indent=2, sort_keys=True), encoding="utf-8"
    )
    (root / "figure_table_claim_map.md").write_text(
        """# Acquisition figure-table-claim map

## Core conclusion

The acquisition figure tests whether current-pool WaX contribution reduces fixed-reference feature-space shift and OOD prediction error faster than paired uncertainty and random selection under identical manifests, models and budgets.

| Artifact | Evidence role | Source data | Boundary |
|---|---|---|---|
| `figures/main/figure_acquisition_main` panel a | Task-balanced relative OOD MAE trajectory | `task_balanced_curves.csv` | Error reduction, not calibrated confidence |
| panel b | Fixed-T0-reference W1 closure | `task_balanced_support_curves.csv` | Same coordinate system at all budgets |
| panel c | WaX AULC difference vs random and uncertainty | `paired_effect_summary.csv` | Task is the inference unit |
| panel d | Budget to 10% and 20% MAE reduction | `sample_efficiency.csv` | Unreached thresholds remain missing and are counted |
| Per-task audit table | Per-task heterogeneity | `block_relative_ood_mae.csv` | No task is silently removed; the redundant PNG is not retained |

The oracle policy is label-using and diagnostic only. K-center is a secondary geometry baseline. Neither is included in the primary three-policy inference.
""",
        encoding="utf-8",
    )
    (root / "figure_legend_draft.md").write_text(
        """# Draft acquisition figure legend

**Figure | Label-safe acquisition under held-out LOCO environments.** **a,** Relative OOD evaluation MAE as labeled alloys are added from a descriptor-known acquisition pool. **b,** Closure of W1 feature-space shift measured in a reference coordinate system fitted once on the initial training set. **c,** Task-level paired differences in normalized relative-MAE AULC; negative values favor WaX contribution. **d,** Acquired pool fraction required to reduce MAE by 10% or 20%, with thresholds not reached by 40% retained as missing outcomes. Curves first average random acquisition repeats within each fold-partition-model block, then weight the eight tasks equally; shading and error bars are task-bootstrap 95% confidence intervals. WaX uses p=1, q=2 exact OT and selects by mR_l/W_x without accessing candidate labels.
""",
        encoding="utf-8",
    )
    return root


def write_secondary_acquisition_report(root: str | Path) -> Path:
    root = Path(root)
    figures = root / "figures"
    source_data = root / "source_data"
    figures.mkdir(parents=True, exist_ok=True)
    source_data.mkdir(parents=True, exist_ok=True)
    frame = _metric_rows(root)
    tasks = tuple(sorted(frame["task_id"].unique()))
    block_relative = _block_curves(frame, "relative_ood_mae")
    block_support = _block_curves(frame, "support_closure_reference", "support")
    curves = _task_curves(block_relative, "relative_ood_mae", tasks)
    support = _task_curves(block_support, "support_closure_reference", tasks)
    curves.to_csv(source_data / "secondary_task_balanced_curves.csv", index=False)
    support.to_csv(source_data / "secondary_task_balanced_support_curves.csv", index=False)
    _plot_secondary(curves, support, figures / "figure_acquisition_secondary")
    stats = {
        "schema_version": ACQUISITION_OUTPUT_SCHEMA_VERSION,
        "tasks": list(tasks),
        "policies_present": sorted(frame["policy"].unique().tolist()),
        "label_access": {"oracle_error": "diagnostic only", "kcenter": "feature-only geometry baseline"},
    }
    (root / "secondary_acquisition_statistics.json").write_text(
        json.dumps(stats, indent=2, sort_keys=True), encoding="utf-8"
    )
    return root
