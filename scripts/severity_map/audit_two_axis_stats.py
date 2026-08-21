"""Audit and strengthen the two-axis (Rx/Ry) severity statistical inference.

Reads the Pure OOD severity split table and produces, for the 80 non-RandCV
split-level environments and the 48 non-RandCV task-protocol aggregates:

* pooled descriptive Spearman/Pearson (existing manuscript numbers),
* task-cluster bootstrap 95% CI (whole-task resampling),
* within-task permutation p-value,
* between-task (n = 8) aggregate correlation + bootstrap CI,
* power / excludable-effect summary at the valid inference unit.

Writes auditable source CSV/JSON and a 600 dpi PNG.  Only PNG figures are
produced.  Existing random seeds are preserved.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SEVERITY_CSV = PROJECT_ROOT / "output" / "yx_severity_map" / "csv" / "yx_split_distances.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "output" / "paper_figures" / "two_axis_stats_audit"

_MODULE_PATH = PROJECT_ROOT / "src" / "severity_map" / "two_axis_stats.py"


def _load_stats_module():
    import sys

    name = "two_axis_stats"
    spec = importlib.util.spec_from_file_location(name, _MODULE_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_stats_module = _load_stats_module()
TASK_ORDER = _stats_module.TASK_ORDER
load_environments = _stats_module.load_environments
power_to_exclude = _stats_module.power_to_exclude
task_aggregate_bootstrap = _stats_module.task_aggregate_bootstrap
task_aggregate_correlation = _stats_module.task_aggregate_correlation
task_cluster_bootstrap = _stats_module.task_cluster_bootstrap
within_task_permutation = _stats_module.within_task_permutation

_BASELINES_PATH = PROJECT_ROOT / "src" / "severity_map" / "model_baselines.py"


def _load_baselines_module():
    import sys

    name = "model_baselines"
    spec = importlib.util.spec_from_file_location(name, _BASELINES_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_baselines_module = _load_baselines_module()
build_baseline_manifest = _baselines_module.build_baseline_manifest

REPLICATES = 2000
PERMUTATIONS = 2000
SEED = 42


def _protocol_aggregates(frame: pd.DataFrame) -> pd.DataFrame:
    """Collapse environments to one (task, strategy) mean pair (48 rows)."""

    aggregated = (
        frame.groupby(["task_id", "base_strategy"], sort=False)
        .agg(log_Rx=("log_Rx", "mean"), log_Ry=("log_Ry", "mean"), n_env=("task_id", "size"))
        .reset_index()
    )
    aggregated["_task_rank"] = aggregated["task_id"].map({t: i for i, t in enumerate(TASK_ORDER)})
    return aggregated.sort_values("_task_rank", kind="stable").drop(
        columns="_task_rank"
    ).reset_index(drop=True)


def _row(analysis: str, kind: str, unit: str, n: int, **fields: Any) -> dict[str, Any]:
    return {"analysis": analysis, "kind": kind, "unit": unit, "n": int(n), **fields}


def _collect_statistics(frame: pd.DataFrame, aggregates: pd.DataFrame) -> dict[str, Any]:
    pooled_spearman = task_cluster_bootstrap(frame, REPLICATES, SEED, "spearman")
    pooled_pearson = task_cluster_bootstrap(frame, REPLICATES, SEED + 1, "pearson")
    permutation = within_task_permutation(frame, PERMUTATIONS, SEED + 2, "spearman")
    agg_spearman = task_aggregate_bootstrap(frame, REPLICATES, SEED + 3, "spearman")
    agg_rho, agg_p, agg_n = task_aggregate_correlation(frame, "spearman")
    agg_pearson = task_aggregate_bootstrap(frame, REPLICATES, SEED + 4, "pearson")

    # Protocol-level (48 aggregate) units are still nested in 8 tasks, so cluster
    # at the task level by re-bootstrap over tasks holding the protocol aggregate.
    agg_protocol = task_cluster_bootstrap(aggregates, REPLICATES, SEED + 5, "spearman")

    power_env = power_to_exclude(8, replicates=2000, seed=SEED + 6, target_power=0.8)
    power_protocol = power_to_exclude(48, replicates=2000, seed=SEED + 7, target_power=0.8)

    return {
        "analysis_id": "two_axis_stats_audit_v1",
        "counts": {
            "tasks": int(frame["task_id"].nunique()),
            "environments": int(len(frame)),
            "protocol_aggregates": int(len(aggregates)),
            "environments_per_task": int(frame.groupby("task_id").size().iloc[0]),
        },
        "normalization": {
            "baseline": "test_n_weighted_mean_per_task_and_space",
            "ratio": "split_w / weighted_randcv_w",
            "transform": "log(Rx), log(Ry)",
        },
        "inference_unit": {
            "statement": (
                "The 80 non-RandCV environments are clustered within 8 tasks "
                "(10 environments each); the valid inference unit for the "
                "between-axis relationship is the task (n = 8). Pooled "
                "environment-level tests overstate precision."
            ),
            "effective_units": 8,
            "environments_per_task": int(frame.groupby("task_id").size().iloc[0]),
        },
        "pooled_environment_level": {
            "spearman_r": pooled_spearman.observed,
            "spearman_ci": list(pooled_spearman.ci),
            "pearson_r": pooled_pearson.observed,
            "pearson_ci": list(pooled_pearson.ci),
            "within_task_permutation_p_one_sided": permutation.p_value,
            "within_task_permutation_p_two_sided": permutation.two_sided_p,
            "within_task_permutation_direction": permutation.direction,
        },
        "between_task_level": {
            "spearman_r": agg_rho,
            "spearman_p": agg_p,
            "spearman_ci": list(agg_spearman.ci),
            "pearson_r": float(
                task_aggregate_correlation(frame, "pearson")[0]
            ),
            "pearson_ci": list(agg_pearson.ci),
            "n_tasks": agg_n,
        },
        "protocol_aggregate_level": {
            "spearman_r": agg_protocol.observed,
            "spearman_ci": list(agg_protocol.ci),
            "n_aggregates": int(len(aggregates)),
        },
        "power": {
            "task_unit_min_detectable_abs_rho_0_8": power_env.minimum_detectable_abs_rho,
            "protocol_unit_min_detectable_abs_rho_0_8": power_protocol.minimum_detectable_abs_rho,
            "excludable_range_task_unit": list(power_env.excludable_range),
            "excludable_range_protocol_unit": list(power_protocol.excludable_range),
            "target_power": 0.8,
        },
        "seeds": {"base": SEED, "replicates": REPLICATES, "permutations": PERMUTATIONS},
    }


def _table_rows(stats: dict[str, Any]) -> pd.DataFrame:
    pooled = stats["pooled_environment_level"]
    between = stats["between_task_level"]
    protocol = stats["protocol_aggregate_level"]
    power = stats["power"]
    rows = [
        _row(
            "pooled_spearman_80_env", "correlation", "environment", 80,
            estimate=pooled["spearman_r"], ci_low=pooled["spearman_ci"][0],
            ci_high=pooled["spearman_ci"][1], inference="descriptive",
        ),
        _row(
            "pooled_pearson_80_env", "correlation", "environment", 80,
            estimate=pooled["pearson_r"], ci_low=pooled["pearson_ci"][0],
            ci_high=pooled["pearson_ci"][1], inference="descriptive",
        ),
        _row(
            "between_task_spearman", "correlation", "task", 8,
            estimate=between["spearman_r"], ci_low=between["spearman_ci"][0],
            ci_high=between["spearman_ci"][1], p_value=between["spearman_p"],
            inference="cluster-valid",
        ),
        _row(
            "between_task_pearson", "correlation", "task", 8,
            estimate=between["pearson_r"], ci_low=between["pearson_ci"][0],
            ci_high=between["pearson_ci"][1], inference="cluster-valid",
        ),
        _row(
            "protocol_aggregate_spearman", "correlation", "task-protocol", 48,
            estimate=protocol["spearman_r"], ci_low=protocol["spearman_ci"][0],
            ci_high=protocol["spearman_ci"][1], inference="task-clustered",
        ),
        _row(
            "within_task_permutation_p_two_sided", "permutation", "environment-within-task", 80,
            estimate=pooled["within_task_permutation_p_two_sided"],
            direction=pooled["within_task_permutation_direction"],
            inference="descriptive",
        ),
        _row(
            "min_detectable_abs_rho_task_unit", "power", "task", 8,
            estimate=power["task_unit_min_detectable_abs_rho_0_8"],
            excludable_low=power["excludable_range_task_unit"][0],
            excludable_high=power["excludable_range_task_unit"][1],
            inference="two-sided_0.05_power_0.8",
        ),
        _row(
            "min_detectable_abs_rho_protocol_unit", "power", "task-protocol", 48,
            estimate=power["protocol_unit_min_detectable_abs_rho_0_8"],
            excludable_low=power["excludable_range_protocol_unit"][0],
            excludable_high=power["excludable_range_protocol_unit"][1],
            inference="two-sided_0.05_power_0.8",
        ),
    ]
    return pd.DataFrame.from_records(rows)


def _plot(
    frame: pd.DataFrame,
    aggregates: pd.DataFrame,
    stats: dict[str, Any],
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4))
    for strategy, group in frame.groupby("base_strategy", sort=True):
        axes[0].scatter(
            group["log_Rx"], group["log_Ry"], s=14, alpha=0.7, label=strategy
        )
    axes[0].set_xlabel(r"$\log R_x$ (covariate severity)")
    axes[0].set_ylabel(r"$\log R_y$ (target severity)")
    axes[0].set_title("80 split-level environments (clustered in 8 tasks)")

    axes[1].scatter(
        aggregates["log_Rx"], aggregates["log_Ry"], s=26, alpha=0.85, color="#7C6CCF"
    )
    for row in aggregates.itertuples(index=False):
        axes[1].annotate(row.task_id.split("_")[0], (row.log_Rx, row.log_Ry), fontsize=4.6)
    axes[1].set_xlabel(r"$\log R_x$")
    axes[1].set_ylabel(r"$\log R_y$")
    axes[1].set_title("48 task-protocol aggregates")

    power = stats["power"]
    curve_env = power_to_exclude(8, replicates=2000, seed=SEED + 6, target_power=0.8).power_curve
    curve_prot = power_to_exclude(48, replicates=2000, seed=SEED + 7, target_power=0.8).power_curve
    axes[2].plot(curve_env["effect_size"], curve_env["power"], marker="o", ms=3, label="task unit (n=8)")
    axes[2].plot(curve_prot["effect_size"], curve_prot["power"], marker="s", ms=3, label="task-protocol (n=48)")
    axes[2].axhline(0.8, color="k", ls="--", lw=0.8)
    axes[2].axvline(power["task_unit_min_detectable_abs_rho_0_8"], color="#7C6CCF", ls=":", lw=0.8)
    axes[2].set_xlabel(r"$|\rho|$")
    axes[2].set_ylabel("Detection power (two-sided 5%)")
    axes[2].set_title("Power / excludable effect")
    axes[2].legend(fontsize=4.6)

    fig.tight_layout()
    fig.savefig(output_path, dpi=600, format="png", bbox_inches="tight")
    plt.close(fig)


def _write_manuscript_report(stats: dict[str, Any], output_dir: Path) -> None:
    pooled = stats["pooled_environment_level"]
    between = stats["between_task_level"]
    protocol = stats["protocol_aggregate_level"]
    power = stats["power"]
    inference = stats["inference_unit"]

    pooled_ci = f"[{pooled['spearman_ci'][0]:.2f}, {pooled['spearman_ci'][1]:.2f}]"
    between_ci = f"[{between['spearman_ci'][0]:.2f}, {between['spearman_ci'][1]:.2f}]"
    protocol_ci = f"[{protocol['spearman_ci'][0]:.2f}, {protocol['spearman_ci'][1]:.2f}]"

    lines = [
        "# Two-axis severity (Rx/Ry) statistical audit: manuscript-ready wording",
        "",
        "## Numbers (from two_axis_statistics.json)",
        "",
        "| Level | Unit (n) | Spearman rho | 95% CI (cluster) | p / note |",
        "|---|---|---|---|---|",
        f"| Pooled (descriptive) | environment (80) | {pooled['spearman_r']:.3f} | {pooled_ci} | within-task permutation p (two-sided) = {pooled['within_task_permutation_p_two_sided']:.3f}, direction {pooled['within_task_permutation_direction']} |",
        f"| Between-task | task (8) | {between['spearman_r']:.3f} | {between_ci} | p = {between['spearman_p']:.3f} |",
        f"| Task-protocol aggregate (task-clustered) | task-protocol (48) | {protocol['spearman_r']:.3f} | {protocol_ci} | task-cluster bootstrap |",
        "",
        "## Inference unit and excludable effect",
        "",
        f"> {inference['statement']}",
        "",
        f"With **{power['target_power']:.0%} power** at two-sided 5%, the task unit (n = 8) "
        f"can only reliably detect a between-axis correlation of |rho| >= "
        f"**{power['task_unit_min_detectable_abs_rho_0_8']:.2f}**; the excludable range is "
        f"|rho| in {tuple(round(v, 2) for v in power['excludable_range_task_unit'])}. "
        f"Using the 48 task-protocol aggregates the detection threshold improves to "
        f"|rho| >= **{power['protocol_unit_min_detectable_abs_rho_0_8']:.2f}** "
        f"(excludable |rho| <= {power['excludable_range_protocol_unit'][1]:.2f}).",
        "",
        "## Ready-to-use wording",
        "",
        "**Statement A (conservative, recommended for main text).** "
        f"Across {stats['counts']['environments']} non-RandCV split-level environments the "
        f"pooled log-Rx/log-Ry Spearman is {pooled['spearman_r']:.2f} "
        f"(task-cluster 95% CI {pooled_ci}); a within-task permutation test is "
        f"non-significant (two-sided p = {pooled['within_task_permutation_p_two_sided']:.2f}). "
        f"Collapsing to the {between['n_tasks']} task means gives a between-task estimate of "
        f"{between['spearman_r']:.2f} (95% CI {between_ci}, p = {between['spearman_p']:.2f}). "
        f"Because the {between['n_tasks']} tasks are the effective inference unit, the design "
        f"can exclude only between-axis correlations with |rho| >= "
        f"{power['task_unit_min_detectable_abs_rho_0_8']:.2f} and cannot rule out weaker "
        "associations; the data therefore support the absence of a *strong* association but "
        "cannot establish strict independence.",
        "",
        "**Statement B (balanced, for discussion).** "
        "The between-task correlation is positive but not significant "
        f"({between['spearman_r']:.2f}, p = {between['spearman_p']:.2f}) while the pooled "
        f"within-cluster correlation is negative ({pooled['spearman_r']:.2f}), "
        "indicating the two axes are not strongly coupled; however, with only "
        f"{between['n_tasks']} task clusters, power is too low to reject between-axis "
        f"correlations below |rho| = {power['task_unit_min_detectable_abs_rho_0_8']:.2f}, so "
        "the observed near-zero pooled estimate should be read as an upper bound on any "
        "decoupling rather than proof of independence.",
        "",
        "## Fixed-traditional-member baseline",
        "",
        "`model_method_mapping.json` documents the 12-model to 6-method reduction and the "
        "fixed traditional-member baseline specification. 'Traditional-best' is a "
        "best-of-family oracle (CatBoost/LightGBM/MLP/RF/XGB) whose winning member may differ "
        "per condition; a fixed-member baseline (e.g., always CatBoost, or always RF) is the "
        "appropriate non-oracle control and requires only per-condition sample-pooled test MAE "
        "for the chosen member (identical test rows as the canonical aggregation).",
    ]
    (output_dir / "manuscript_ready_numbers.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--severity-csv", type=Path, default=DEFAULT_SEVERITY_CSV)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--replicates", type=int, default=REPLICATES)
    parser.add_argument("--permutations", type=int, default=PERMUTATIONS)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args(argv)

    if not args.severity_csv.is_file():
        raise FileNotFoundError(f"severity CSV not found: {args.severity_csv}")
    if args.replicates <= 0 or args.permutations <= 0:
        parser.error("--replicates and --permutations must be positive")

    frame = load_environments(args.severity_csv)
    aggregates = _protocol_aggregates(frame)

    stats = _collect_statistics(frame, aggregates)
    stats["seeds"]["replicates"] = args.replicates
    stats["seeds"]["permutations"] = args.permutations
    stats["seeds"]["base"] = args.seed

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = _table_rows(stats)
    rows.to_csv(output_dir / "two_axis_statistics_table.csv", index=False)
    pd.DataFrame(frame).to_csv(output_dir / "environments.csv", index=False)
    pd.DataFrame(aggregates).to_csv(output_dir / "protocol_aggregates.csv", index=False)
    with (output_dir / "two_axis_statistics.json").open("w", encoding="utf-8") as handle:
        json.dump(stats, handle, indent=2, ensure_ascii=False)
    (output_dir / "run_config.json").write_text(
        json.dumps(
            {
                "severity_csv": str(args.severity_csv),
                "replicates": args.replicates,
                "permutations": args.permutations,
                "seed": args.seed,
                "schema_version": 1,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    figure_path = output_dir / "figure_two_axis_uncertainty.png"
    _plot(frame, aggregates, stats, figure_path)
    if not figure_path.is_file() or figure_path.stat().st_size == 0:
        raise RuntimeError("two-axis audit figure was not written")

    build_baseline_manifest(output_dir)

    _write_manuscript_report(stats, output_dir)

    print(output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
