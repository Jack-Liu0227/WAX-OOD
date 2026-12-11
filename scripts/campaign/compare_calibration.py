"""Compare grid, continuous directional, and bidirectional campaign calibration on paired seeds."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from campaign.naming import method_label
from scripts._shared.io import atomic_csv, atomic_json, sha256
from scripts.campaign.figure_data import seed_summary
from scripts.reproduce._campaign_merge import RUN_KEY

CALIBRATION_POLICIES = ["set_ry_grid", "set_ry", "set_ry_bidir"]
COMPARISONS = [("set_ry", "set_ry_grid"), ("set_ry_bidir", "set_ry")]
GROUPS = ["task_id", "model_id", "acquisition_rule", "scenario"]
BOOTSTRAP_SEED = 20261205
BOOTSTRAP_REPEATS = 10000


def _adjust_pvalues(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="stable")
    adjusted = np.minimum.accumulate(
        (values[order] * len(values) / np.arange(1, len(values) + 1))[::-1]
    )[::-1]
    result = np.empty(len(values))
    result[order] = np.minimum(adjusted, 1.0)
    return result


def paired_comparisons(
    metrics: pd.DataFrame, *, endpoint: str = "normalized_discovery_auc",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Average hidden cases within seed, then compare literal paired outcomes."""
    required = {*GROUPS, "case", "seed", "policy", endpoint}
    if required - set(metrics):
        raise ValueError(f"Missing paired comparison columns: {sorted(required - set(metrics))}")
    chosen = metrics.loc[metrics.policy.isin(CALIBRATION_POLICIES)].copy()
    if chosen.duplicated([*RUN_KEY]).any():
        raise ValueError("Duplicate run identities in calibration comparison")
    keys = [*GROUPS, "case", "seed"]
    pivot = chosen.pivot(index=keys, columns="policy", values=endpoint)
    if set(CALIBRATION_POLICIES) - set(pivot) or pivot[CALIBRATION_POLICIES].isna().any().any():
        raise ValueError("Calibration comparison requires all three strategies for each paired run")
    if not np.isfinite(pivot[CALIBRATION_POLICIES].to_numpy()).all():
        raise ValueError("Paired campaign endpoints must be finite")
    seed_values = chosen.groupby([*GROUPS, "seed", "policy"], observed=True)[endpoint].mean()
    seed_pivot = seed_values.unstack("policy").reset_index()
    effects, summary = [], []
    for target, baseline in COMPARISONS:
        pair = seed_pivot[[*GROUPS, "seed", target, baseline]].rename(
            columns={target: "strategy_value", baseline: "baseline_value"},
        )
        pair["gain"] = pair.strategy_value - pair.baseline_value
        pair["strategy"], pair["baseline"], pair["endpoint"] = target, baseline, endpoint
        effects.append(pair)
        for values, part in pair.groupby(GROUPS, sort=True, observed=True):
            differences = part.sort_values("seed").gain.to_numpy()
            identity = json.dumps([*values, target, baseline, endpoint], ensure_ascii=True)
            salt = int(hashlib.sha256(identity.encode()).hexdigest()[:8], 16)
            rng = np.random.default_rng(BOOTSTRAP_SEED + salt)
            bootstrap = rng.choice(differences, size=(BOOTSTRAP_REPEATS, len(differences))).mean(1)
            pvalue = (
                float(wilcoxon(differences, zero_method="wilcox", alternative="two-sided").pvalue)
                if len(differences) >= 5 and np.any(differences != 0)
                else 1.0 if len(differences) >= 5 else np.nan
            )
            summary.append({
                **dict(zip(GROUPS, values, strict=True)), "strategy": target,
                "baseline": baseline, "endpoint": endpoint,
                "n_paired_seeds": len(differences), "mean_gain": differences.mean(),
                "ci_low": np.quantile(bootstrap, 0.025), "ci_high": np.quantile(bootstrap, 0.975),
                "p_value": pvalue,
            })
    summaries = pd.DataFrame(summary)
    summaries["q_value"] = np.nan
    for _, family in summaries.groupby(["strategy", "baseline", "endpoint"], sort=True):
        valid = family.loc[family.p_value.notna()]
        if not valid.empty:
            summaries.loc[valid.index, "q_value"] = _adjust_pvalues(valid.p_value.to_numpy())
    summaries["bh_family"] = "one contrast and endpoint; all task/model/scenario cells"
    summaries["bootstrap_seed"] = BOOTSTRAP_SEED
    summaries["bootstrap_repeats"] = BOOTSTRAP_REPEATS
    return pd.concat(effects, ignore_index=True), summaries


def selection_summary(path: Path) -> pd.DataFrame:
    """Compute post-selection prediction and interval scores in bounded memory."""
    columns = [
        *RUN_KEY, "scenario", "mu", "mu_used", "actual_y", "absolute_error",
        "absolute_error_used", "bias_correction", "covered_90", "normalized_interval_width",
        "target_denominator", "winkler_score", "beyond_calibration",
    ]
    groups = [*GROUPS, "case", "seed", "policy"]
    parts = []
    for chunk in pd.read_csv(path, usecols=columns, dtype={"task_id": str, "case": str},
                             chunksize=50000):
        selected = chunk.loc[chunk.policy.isin(CALIBRATION_POLICIES)].copy()
        if selected.empty:
            continue
        numeric = selected[["mu", "mu_used", "actual_y", "target_denominator"]].to_numpy()
        if not np.isfinite(numeric).all() or selected.target_denominator.le(0).any():
            raise ValueError("Selected prediction inputs and target denominators must be finite")
        if not np.allclose(selected.absolute_error, np.abs(selected.actual_y - selected.mu)):
            raise ValueError("Stored raw prediction errors disagree with predictions")
        if not np.allclose(selected.absolute_error_used, np.abs(selected.actual_y - selected.mu_used)):
            raise ValueError("Stored corrected prediction errors disagree with predictions")
        selected["raw_squared_error"] = (selected.actual_y - selected.mu) ** 2
        selected["corrected_squared_error"] = (selected.actual_y - selected.mu_used) ** 2
        selected["normalized_raw_absolute_error"] = selected.absolute_error / selected.target_denominator
        selected["normalized_corrected_absolute_error"] = (
            selected.absolute_error_used / selected.target_denominator)
        selected["normalized_winkler"] = selected.winkler_score / selected.target_denominator
        selected["correction_down"] = selected.bias_correction.lt(0).astype(int)
        selected["correction_up"] = selected.bias_correction.gt(0).astype(int)
        selected["beyond_covered"] = selected.beyond_calibration & selected.covered_90
        sums = [
            "absolute_error", "absolute_error_used", "raw_squared_error", "corrected_squared_error",
            "normalized_raw_absolute_error", "normalized_corrected_absolute_error", "covered_90",
            "normalized_interval_width", "normalized_winkler", "correction_down", "correction_up",
            "beyond_calibration", "beyond_covered",
        ]
        aggregated = selected.groupby(groups, observed=True)[sums].sum()
        aggregated["n_selected"] = selected.groupby(groups, observed=True).size()
        parts.append(aggregated)
    if not parts:
        raise ValueError("No calibration selections found")
    totals = pd.concat(parts).groupby(level=list(range(len(groups))), observed=True).sum()
    rows = totals.reset_index()
    count = rows.n_selected
    rows["raw_mae"] = rows.absolute_error / count
    rows["corrected_mae"] = rows.absolute_error_used / count
    rows["raw_rmse"] = np.sqrt(rows.raw_squared_error / count)
    rows["corrected_rmse"] = np.sqrt(rows.corrected_squared_error / count)
    rows["mae_reduction_percent"] = np.where(
        rows.raw_mae.gt(0), 100 * (1 - rows.corrected_mae / rows.raw_mae), np.nan,
    )
    for numerator, name in (
        ("normalized_raw_absolute_error", "normalized_raw_mae"),
        ("normalized_corrected_absolute_error", "normalized_corrected_mae"),
        ("covered_90", "coverage_90"), ("normalized_interval_width", "mean_normalized_width"),
        ("normalized_winkler", "mean_normalized_winkler"),
        ("correction_down", "downward_correction_fraction"),
        ("correction_up", "upward_correction_fraction"),
        ("beyond_calibration", "beyond_calibration_fraction"),
    ):
        rows[name] = rows[numerator] / count
    rows["beyond_calibration_coverage"] = np.where(
        rows.beyond_calibration.gt(0), rows.beyond_covered / rows.beyond_calibration, np.nan,
    )
    output = [*groups, "n_selected", "raw_mae", "corrected_mae", "raw_rmse", "corrected_rmse",
              "mae_reduction_percent", "normalized_raw_mae", "normalized_corrected_mae",
              "coverage_90", "mean_normalized_width", "mean_normalized_winkler",
              "downward_correction_fraction", "upward_correction_fraction",
              "beyond_calibration_fraction", "beyond_calibration_coverage"]
    return rows[output]


def _render_comparison(curves: pd.DataFrame, scores: pd.DataFrame, output: Path) -> None:
    policies = CALIBRATION_POLICIES
    colors = {"set_ry_grid": "#BC80BD", "set_ry": "#8E44AD", "set_ry_bidir": "#332288"}
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 7, "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False,
    })
    models = list(dict.fromkeys(curves.model_id))
    fig, axes = plt.subplots(len(models), 3, figsize=(183 / 25.4, len(models) * 2.1),
                             squeeze=False, layout="constrained")
    for row, model in enumerate(models):
        for policy in policies:
            part = curves.loc[curves.model_id.eq(model) & curves.policy.eq(policy)]
            axes[row, 0].plot(part.acquired, part["mean"], color=colors[policy], label=method_label(policy))
            axes[row, 0].fill_between(part.acquired, part.ci_low, part.ci_high,
                                     color=colors[policy], alpha=0.1)
        for col, metric, title in (
            (1, "mae_reduction_percent", "Prediction MAE reduction (%)"),
            (2, "coverage_90", "Selected-sample interval coverage"),
        ):
            part = scores.loc[scores.model_id.eq(model) & scores.metric.eq(metric)].set_index("policy")
            for index, policy in enumerate(policies):
                value = part.loc[policy]
                axes[row, col].errorbar(index, value["mean"],
                    yerr=[[max(0.0, value["mean"] - value.ci_low)],
                          [max(0.0, value.ci_high - value["mean"])]],
                    marker="o", color=colors[policy], capsize=2)
            axes[row, col].set_xticks(range(len(policies)), ["Grid", "Continuous", "Bidirectional"])
            axes[row, col].set_title(title)
        axes[row, 0].set_title(f"{model}: OOD discovery")
        axes[row, 0].set_xlabel("Samples acquired")
        axes[row, 0].set_ylabel("Top fraction found")
        axes[row, 1].axhline(0, color="#999999", lw=0.6)
        axes[row, 2].axhline(0.9, color="#777777", ls="--", lw=0.7)
        axes[row, 2].set_ylim(0, 1.05)
    axes[0, 0].legend(fontsize=5.5, loc="upper left")
    fig.savefig(output, dpi=600, format="png")
    plt.close(fig)


def compare_campaign(campaign: Path, output: Path | None = None) -> dict[str, Any]:
    manifest_path = campaign / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (manifest.get("status") != "complete"
            or manifest["finished_runs"] != manifest["expected_runs"]):
        raise ValueError("Calibration comparisons require a complete campaign bundle")
    output = output or campaign / "reported/calibration_comparison"
    output.mkdir(parents=True, exist_ok=True)
    metrics_path = campaign / "diagnostics/metrics.csv"
    selection_path = campaign / "data/selections.csv"
    rounds_path = campaign / "data/rounds.csv"
    fit_path = campaign / "diagnostics/calibration_fit.csv"
    input_paths = [metrics_path, selection_path, rounds_path, fit_path]
    if manifest.get("merge_schema_version"):
        input_paths.append(campaign / "data/run_sources.csv")
    input_hashes = {}
    for path in input_paths:
        observed = sha256(path)
        expected = manifest.get("artifacts_sha256", {}).get(path.relative_to(campaign).as_posix())
        if observed != expected:
            raise ValueError(f"Calibration comparison input differs from its complete manifest: {path}")
        input_hashes[str(path)] = observed
    metrics = pd.read_csv(metrics_path)
    if len(metrics) != manifest["expected_runs"] or metrics.duplicated(RUN_KEY).any():
        raise ValueError("Campaign metrics do not match the completed run manifest")
    effects, comparisons = paired_comparisons(metrics)
    atomic_csv(output / "paired_discovery_by_seed.csv", effects)
    atomic_csv(output / "paired_discovery_summary.csv", comparisons)
    selections = selection_summary(selection_path)
    atomic_csv(output / "selected_prediction_scores_by_run.csv", selections)
    scores = []
    score_metrics = ["mae_reduction_percent", "normalized_raw_mae", "normalized_corrected_mae",
                     "coverage_90", "mean_normalized_width", "mean_normalized_winkler",
                     "downward_correction_fraction", "upward_correction_fraction"]
    for metric in score_metrics:
        by_seed = selections.groupby([*GROUPS, "seed", "policy"], observed=True)[metric].mean().reset_index()
        by_seed = by_seed.loc[by_seed.scenario.ne("random")]
        table = seed_summary(by_seed, ["model_id", "policy"], metric)
        table["metric"] = metric
        scores.append(table)
    score_summary = pd.concat(scores, ignore_index=True)
    atomic_csv(output / "selected_prediction_summary.csv", score_summary)
    discovery_seed = metrics.loc[metrics.policy.isin(CALIBRATION_POLICIES)]
    discovery_seed = discovery_seed.groupby([*GROUPS, "seed", "policy"], observed=True)[
        "normalized_discovery_auc"].mean().reset_index()
    discovery_summary = seed_summary(discovery_seed.loc[discovery_seed.scenario.ne("random")],
                                     ["model_id", "policy"], "normalized_discovery_auc")
    atomic_csv(output / "discovery_summary.csv", discovery_summary)
    rounds = pd.read_csv(rounds_path, usecols=[*RUN_KEY, "scenario", "acquired", "top_fraction_found"])
    rounds = rounds.loc[rounds.policy.isin(CALIBRATION_POLICIES) & rounds.scenario.ne("random")]
    case_mean = rounds.groupby([*GROUPS, "seed", "policy", "acquired"], observed=True)[
        "top_fraction_found"].mean().reset_index()
    curves = seed_summary(case_mean, ["model_id", "policy", "acquired"], "top_fraction_found")
    atomic_csv(output / "discovery_curves.csv", curves)
    fits = pd.read_csv(fit_path, usecols=lambda name: name in {
        *RUN_KEY, "scenario", "round", "lambda_y", "scale_fit_mode", "lambda_fit_alpha",
        "bias_mode", "q_lo", "q_hi", "finite_sample_quantile",
    }, low_memory=False)
    fits = fits.loc[fits.policy.isin(CALIBRATION_POLICIES)]
    if fits.duplicated([*RUN_KEY, "round"]).any():
        raise ValueError("Duplicate round calibrations in comparison inputs")
    expected_modes = {"set_ry_grid": "grid_cv", "set_ry": "oof_huber", "set_ry_bidir": "oof_huber"}
    for policy, mode in expected_modes.items():
        actual = fits.loc[fits.policy.eq(policy), "scale_fit_mode"].dropna()
        if not actual.empty and not actual.eq(mode).all():
            raise ValueError(f"Unexpected calibration mode for {policy}")
    slope_summary = fits.groupby(["task_id", "model_id", "policy"], observed=True).agg(
        rounds=("lambda_y", "count"), lambda_mean=("lambda_y", "mean"),
        lambda_median=("lambda_y", "median"), lambda_min=("lambda_y", "min"),
        lambda_max=("lambda_y", "max"),
    ).reset_index()
    atomic_csv(output / "slope_summary.csv", slope_summary)
    for path in input_paths:
        if sha256(path) != input_hashes[str(path)]:
            raise ValueError(f"Calibration source changed while reading: {path}")
    _render_comparison(curves, score_summary, output / "calibration_comparison.png")
    metadata = {
        "schema_version": 1, "status": "complete", "campaign_fingerprint": manifest["fingerprint"],
        "campaign_runs": manifest["finished_runs"], "policies": CALIBRATION_POLICIES,
        "statistical_unit": "seed; hidden cases averaged before pairing",
        "summary_weighting": "equal task/model/scenario cells within seed; random control separate",
        "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_repeats": BOOTSTRAP_REPEATS,
        "bh_family": "one contrast and endpoint; all task/model/scenario cells",
        "selection_score_scope": "each strategy's own selected samples; not a fixed-pool causal effect",
        "severity_axis": "realized_r_y is two-sided singleton W1 over labelled typical distance",
        "prediction_correction": "isotonic signed or one-sided bias; lambda fits scale, not the mean",
        "execution_recovery_sources": manifest.get("execution_recovery_sources", []),
        "source_sha256": {str(manifest_path): sha256(manifest_path), **input_hashes},
        "script_sha256": sha256(Path(__file__)), "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    lines = [
        "# Campaign calibration comparison", "",
        (f"The completed bundle contains {manifest['finished_runs']:,} runs. This comparison retains "
        "the original grid strategy and compares continuous directional calibration and signed "
        "bidirectional calibration using the same task, model, case, and seed identities."), "",
        ("The discovery comparisons average hidden cases within each seed. Bootstrap intervals use "
        "10,000 resamples of paired seeds. Benjamini-Hochberg adjustment covers all task, model, and "
        "scenario cells for each contrast and endpoint. Random control is separate from OOD summaries."), "",
        ("Prediction error reduction compares raw and corrected predictions on the same selected "
        "samples within a strategy. Different strategies choose different samples, so differences "
        "between their error reductions also reflect selection. Negative reduction means correction "
        "increased error. The slope parameter changes the uncertainty scale; the signed isotonic "
        "bias function changes the predicted mean."), "",
        ("The stored realized_r_y axis is the two-sided singleton Wasserstein coordinate. It is "
        "distinct from the one-sided realized severity used in some historical manuscript tables."), "",
        "![Calibration comparison](calibration_comparison.png)", "",
        "| Model | Strategy | OOD discovery AUC | MAE reduction (%) | Coverage | Normalized width |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    recoveries = manifest.get("execution_recovery_sources", [])
    if recoveries:
        recovered_fits = sum(item["recovered_fits"] for item in recoveries)
        recovered_runs = sum(len(item["recovered_runs"]) for item in recoveries)
        lines[2:2] = [
            (f"Solver evaluation recovery was required for {recovered_fits} fits in "
             f"{recovered_runs} runs. Each original solver call ran first. Only evaluation "
             "exhaustion triggered a retry from the original initial point with a larger "
             "evaluation budget. The objective, observations, bounds, loss, seeds and tolerances "
             "are unchanged. Original execution and recovery fingerprints, adapter snapshots "
             "and individual fit events are retained in sources/ and data/run_sources.csv."), "",
        ]
    for row in discovery_summary.itertuples(index=False):
        table = score_summary.loc[score_summary.model_id.eq(row.model_id)
                                  & score_summary.policy.eq(row.policy)].set_index("metric")
        lines.append(
            f"| {row.model_id} | {method_label(row.policy)} | {row.mean:.4f} | "
            f"{table.loc['mae_reduction_percent', 'mean']:.2f} | "
            f"{table.loc['coverage_90', 'mean']:.4f} | "
            f"{table.loc['mean_normalized_width', 'mean']:.3f} |")
    lines.extend(["", "All numeric tables and their input hashes are retained beside this report.", ""])
    report = output / "calibration_comparison.md"
    temporary = report.with_suffix(".md.tmp")
    temporary.write_text("\n".join(lines), encoding="utf-8")
    temporary.replace(report)
    metadata["artifacts_sha256"] = {
        path.name: sha256(path) for path in sorted(output.iterdir())
        if path.is_file() and path.suffix in {".csv", ".png", ".md"}
    }
    atomic_json(output / "manifest.json", metadata)
    print(f"Saved calibration comparison to {output}", flush=True)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    compare_campaign(args.campaign, args.output)


if __name__ == "__main__":
    main()
