"""Evaluation metrics, calibration error diagnostics, and paired hypothesis tests for campaigns."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from scipy.stats import spearmanr, wilcoxon

KEYS = ["case", "scenario", "hidden_cluster", "seed", "policy"]


def summarize_campaign(rounds_df: pd.DataFrame, selections_df: pd.DataFrame) -> pd.DataFrame:
    """Compute normalized discovery AUC and milestone hit rounds for each campaign run."""
    rows: list[dict] = []
    for keys, group in rounds_df.groupby(KEYS, dropna=False, sort=False):
        group = group.sort_values("round")
        case, _, _, seed, policy = keys
        picks = selections_df.loc[
            (selections_df["case"] == case)
            & (selections_df["seed"] == seed)
            & (selections_df["policy"] == policy)
        ]
        last = group.iloc[-1]
        budget = int(last["acquired"])

        # Normalized Discovery AUC: trapezoid area divided by total acquired budget
        if budget > 0:
            norm_auc = float(trapezoid(group["top_fraction_found"], group["acquired"]) / budget)
        else:
            norm_auc = 0.0

        row = {
            **dict(zip(KEYS, keys, strict=True)),
            "budget": budget,
            "normalized_discovery_auc": norm_auc,
            "top_found": int(last["top_found"]),
            "top_total": int(last["top_total"]),
            "best_measured": float(last["best_measured"]),
            "best_gap": float(last["best_gap"]),
        }

        # Milestone detection
        for name, mask in {
            "top": picks["is_top"],
            "cluster": picks["is_hidden_cluster"],
            "top_in_cluster": picks["is_top"] & picks["is_hidden_cluster"],
        }.items():
            hits = picks.loc[mask]
            row[f"first_{name}_round"] = None if hits.empty else int(hits["round"].min())
            row[f"first_{name}_budget"] = None if hits.empty else int(hits["acquired_at_batch_end"].min())
            row[f"{name}_hit_observed"] = not hits.empty

        rows.append(row)
    return pd.DataFrame(rows)


def error_diagnostics(selections_df: pd.DataFrame) -> pd.DataFrame:
    """Assess model uncertainty calibration stratified by covered vs uncovered candidate regions."""
    rows: list[dict] = []
    for keys, group in selections_df.groupby(["case", "policy", "covered"], sort=False):
        rho = None
        if len(group) > 2 and group["sigma"].nunique() > 1 and group["absolute_error"].nunique() > 1:
            stat = spearmanr(group["sigma"], group["absolute_error"]).statistic
            rho = float(stat) if np.isfinite(stat) else None

        rows.append({
            **dict(zip(["case", "policy", "covered"], keys, strict=True)),
            "n_selected": len(group),
            "mae": float(group["absolute_error"].mean()),
            "outside_2sigma_fraction": float(group["outside_2sigma"].mean()),
            "sigma_error_spearman": rho,
        })
    return pd.DataFrame(rows)


def paired_comparisons(
    metrics_df: pd.DataFrame,
    target_policy: str = "state_aware",
    comparators: tuple[str, ...] = ("greedy", "ucb", "ei", "random", "state_aware_nn"),
    random_seed: int = 20261109,
) -> pd.DataFrame:
    """Perform seed-paired comparisons of target_policy against baselines within each case."""
    rows: list[dict] = []
    rng = np.random.default_rng(random_seed)

    for case, group in metrics_df.groupby("case", sort=False):
        pivot = group.pivot(index="seed", columns="policy", values="normalized_discovery_auc")
        if target_policy not in pivot.columns:
            continue

        for comparator in comparators:
            if comparator not in pivot.columns or comparator == target_policy:
                continue

            difference = (pivot[target_policy] - pivot[comparator]).dropna().to_numpy(dtype=float)
            if len(difference) == 0:
                continue

            # 95% bootstrap confidence interval on median difference
            n_resamples = 5000
            bootstrap_medians = np.median(
                rng.choice(difference, size=(n_resamples, len(difference))),
                axis=1,
            )

            p_value = None
            if len(difference) >= 5:
                if np.all(difference == 0.0):
                    p_value = 1.0
                else:
                    try:
                        p_value = float(wilcoxon(difference).pvalue)
                    except ValueError:
                        p_value = 1.0

            rows.append({
                "case": case,
                "target_policy": target_policy,
                "comparator": comparator,
                "comparison": f"{target_policy}_minus_{comparator}",
                "n_paired_seeds": len(difference),
                "mean_auc_difference": float(np.mean(difference)),
                "median_auc_difference": float(np.median(difference)),
                "median_bootstrap_95_low": float(np.quantile(bootstrap_medians, 0.025)),
                "median_bootstrap_95_high": float(np.quantile(bootstrap_medians, 0.975)),
                "wilcoxon_two_sided_p": p_value,
            })

    result = pd.DataFrame(rows)
    if result.empty:
        return result

    # Adjust p-values across all tests using Holm and Benjamini-Hochberg (FDR)
    valid_mask = result["wilcoxon_two_sided_p"].notna()
    p_vals = result.loc[valid_mask, "wilcoxon_two_sided_p"].to_numpy()
    m = len(p_vals)

    if m > 0:
        # Holm-Bonferroni step-down
        order = np.argsort(p_vals)
        ranked_p = p_vals[order]
        holm_factors = m - np.arange(m)
        holm_adjusted = np.maximum.accumulate(ranked_p * holm_factors)
        holm_adjusted = np.minimum(holm_adjusted, 1.0)
        unorder_holm = np.empty_like(holm_adjusted)
        unorder_holm[order] = holm_adjusted
        result.loc[valid_mask, "holm_adjusted_p"] = unorder_holm

        # Benjamini-Hochberg FDR
        bh_factors = m / (np.arange(1, m + 1))
        bh_adjusted = np.minimum.accumulate((ranked_p * bh_factors)[::-1])[::-1]
        bh_adjusted = np.minimum(bh_adjusted, 1.0)
        unorder_bh = np.empty_like(bh_adjusted)
        unorder_bh[order] = bh_adjusted
        result.loc[valid_mask, "bh_fdr_p"] = unorder_bh
    else:
        result["holm_adjusted_p"] = np.nan
        result["bh_fdr_p"] = np.nan

    return result
