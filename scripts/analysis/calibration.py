from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd


def _bootstrap_mean_ci(values: Iterable[float], *, rng: np.random.Generator, iterations: int):
    numeric = np.asarray(list(values), dtype=float)
    numeric = numeric[np.isfinite(numeric)]
    if numeric.size == 0:
        return (np.nan, np.nan, np.nan)
    mean = float(numeric.mean())
    if numeric.size == 1 or iterations <= 1:
        return (mean, mean, mean)
    sampled = rng.choice(numeric, size=(int(iterations), numeric.size), replace=True)
    bootstrap_means = sampled.mean(axis=1)
    low, high = np.quantile(bootstrap_means, [0.025, 0.975])
    return (mean, float(low), float(high))


def _tier_spearman(group: pd.DataFrame, risk_scores: dict[str, float]) -> tuple[float, str]:
    paired = pd.DataFrame(
        {
            "risk": group["confidence_tier"].map(risk_scores),
            "error": pd.to_numeric(group["abs_error"], errors="coerce"),
        }
    ).dropna()
    if len(paired) < 2:
        return (np.nan, "fewer_than_two_samples")
    if paired["risk"].nunique() < 2:
        return (np.nan, "fewer_than_two_tiers")
    if paired["error"].nunique() < 2:
        return (np.nan, "constant_error")
    return (float(paired["risk"].corr(paired["error"], method="spearman")), "valid")


def prepare_integrated_tables(
    sample: pd.DataFrame,
    *,
    methods,
    protocols,
    tiers,
    risk_scores,
    bootstrap_iterations=10000,
    bootstrap_seed=20260715,
):
    working = sample.copy()
    working["abs_error"] = pd.to_numeric(working["abs_error"], errors="raise")
    keys = ["task_id", "protocol", "method"]
    working["overall_mae"] = working.groupby(keys, dropna=False)["abs_error"].transform("mean")
    tier_rows: list[dict[str, object]] = []
    for group_keys, group in working.groupby(keys + ["confidence_tier"], dropna=False):
        overall_mae = float(group["overall_mae"].iloc[0])
        mae = float(group["abs_error"].mean())
        tier_rows.append(
            {
                "task_id": group_keys[0],
                "protocol": group_keys[1],
                "method": group_keys[2],
                "selected_model": str(group["selected_model"].iloc[0]),
                "confidence_tier": group_keys[3],
                "n": len(group),
                "mae": mae,
                "overall_mae": overall_mae,
                "normalized_mae": mae / overall_mae if overall_mae > 0 else np.nan,
            }
        )
    tier_summary = pd.DataFrame(tier_rows)
    tier_summary["confidence_tier"] = pd.Categorical(
        tier_summary["confidence_tier"], categories=tiers, ordered=True
    )
    tier_summary = (
        tier_summary.sort_values(
            ["task_id", "protocol", "method", "confidence_tier"], kind="stable"
        )
        .astype({"confidence_tier": "object"})
        .reset_index(drop=True)
    )
    pivot = tier_summary.pivot_table(
        index=keys,
        columns="confidence_tier",
        values="normalized_mae",
        aggfunc="first",
        observed=False,
    ).reset_index()
    for tier in tiers:
        if tier not in pivot.columns:
            pivot[tier] = np.nan
    task_rows: list[dict[str, object]] = []
    coverage_rows: list[dict[str, object]] = []
    for group_keys, group in working.groupby(keys, sort=False, dropna=False):
        tv = pivot[
            pivot["task_id"].astype(str).eq(str(group_keys[0]))
            & pivot["protocol"].astype(str).eq(str(group_keys[1]))
            & pivot["method"].astype(str).eq(str(group_keys[2]))
        ].iloc[0]
        high = float(tv["High"]) if pd.notna(tv["High"]) else np.nan
        medium = float(tv["Medium"]) if pd.notna(tv["Medium"]) else np.nan
        low = float(tv["Low"]) if pd.notna(tv["Low"]) else np.nan
        medium_minus_high = medium - high if np.isfinite(high) and np.isfinite(medium) else np.nan
        low_minus_medium = low - medium if np.isfinite(medium) and np.isfinite(low) else np.nan
        discrimination = low - high if np.isfinite(high) and np.isfinite(low) else np.nan
        spearman, reason = _tier_spearman(group, risk_scores)
        present_tiers = set(group["confidence_tier"].dropna().astype(str))
        row = {
            "task_id": group_keys[0],
            "protocol": group_keys[1],
            "method": group_keys[2],
            "selected_model": str(group["selected_model"].iloc[0]),
            "High": high,
            "Medium": medium,
            "Low": low,
            "medium_minus_high": medium_minus_high,
            "low_minus_medium": low_minus_medium,
            "discrimination": discrimination,
            "tier_spearman_error": spearman,
            "sample_n": len(group),
            "confidence_source": str(group["confidence_source"].iloc[0]),
            "has_high_medium_pair": {"High", "Medium"}.issubset(present_tiers),
            "has_medium_low_pair": {"Medium", "Low"}.issubset(present_tiers),
            "has_high_low_pair": {"High", "Low"}.issubset(present_tiers),
            "complete_three_tiers": set(tiers).issubset(present_tiers),
        }
        task_rows.append(row)
        coverage_rows.append(
            {
                **row,
                "record_type": "case",
                "tier_count": len(present_tiers),
                "tier_spearman_valid": np.isfinite(spearman),
                "tier_spearman_validity_reason": reason,
                "coverage_status": "included",
            }
        )
    task_summary = pd.DataFrame(task_rows).sort_values(keys, kind="stable").reset_index(drop=True)
    coverage = pd.DataFrame(coverage_rows).sort_values(keys, kind="stable").reset_index(drop=True)
    protocol_rows: list[dict[str, object]] = []
    for (method, protocol), group in task_summary.groupby(
        ["method", "protocol"], sort=False, dropna=False
    ):
        discrimination = pd.to_numeric(group["discrimination"], errors="coerce")
        medium_minus_high = pd.to_numeric(group["medium_minus_high"], errors="coerce")
        low_minus_medium = pd.to_numeric(group["low_minus_medium"], errors="coerce")
        spearman = pd.to_numeric(group["tier_spearman_error"], errors="coerce")
        protocol_rows.append(
            {
                "method": method,
                "protocol": protocol,
                "discrimination_mean": float(discrimination.mean())
                if discrimination.notna().any()
                else np.nan,
                "discrimination_valid_count": int(discrimination.notna().sum()),
                "discrimination_total_count": len(discrimination),
                "medium_minus_high_mean": float(medium_minus_high.mean())
                if medium_minus_high.notna().any()
                else np.nan,
                "medium_minus_high_valid_count": int(medium_minus_high.notna().sum()),
                "medium_minus_high_total_count": len(medium_minus_high),
                "low_minus_medium_mean": float(low_minus_medium.mean())
                if low_minus_medium.notna().any()
                else np.nan,
                "low_minus_medium_valid_count": int(low_minus_medium.notna().sum()),
                "low_minus_medium_total_count": len(low_minus_medium),
                "tier_spearman_mean": float(spearman.mean()) if spearman.notna().any() else np.nan,
                "tier_spearman_valid_count": int(spearman.notna().sum()),
                "tier_spearman_total_count": len(spearman),
                "tier_spearman_valid_percent": 100.0 * float(spearman.notna().mean()),
            }
        )
    method_protocol = pd.DataFrame(protocol_rows)
    rng = np.random.default_rng(int(bootstrap_seed))
    method_tier_rows: list[dict[str, object]] = []
    groupings: list[tuple[str, pd.DataFrame]] = [("All", tier_summary)]
    groupings.extend(
        (protocol, tier_summary[tier_summary["protocol"].astype(str).eq(protocol)])
        for protocol in protocols
    )
    for protocol, frame in groupings:
        for method in methods:
            method_frame = frame[frame["method"].astype(str).eq(method)]
            for tier in tiers:
                values = pd.to_numeric(
                    method_frame.loc[
                        method_frame["confidence_tier"].astype(str).eq(tier), "normalized_mae"
                    ],
                    errors="coerce",
                )
                mean, low, high = _bootstrap_mean_ci(
                    values, rng=rng, iterations=int(bootstrap_iterations)
                )
                method_tier_rows.append(
                    {
                        "protocol": protocol,
                        "method": method,
                        "confidence_tier": tier,
                        "normalized_mae_mean": mean,
                        "bootstrap_ci95_low": low,
                        "bootstrap_ci95_high": high,
                        "observation_count": int(values.notna().sum()),
                    }
                )
    method_tier = pd.DataFrame(method_tier_rows)
    validity = coverage[
        [
            "task_id",
            "protocol",
            "method",
            "selected_model",
            "medium_minus_high",
            "low_minus_medium",
            "has_high_medium_pair",
            "has_medium_low_pair",
            "has_high_low_pair",
            "complete_three_tiers",
            "tier_spearman_error",
            "tier_spearman_valid",
            "tier_spearman_validity_reason",
            "sample_n",
            "confidence_source",
        ]
    ].copy()
    return {
        "method_tier_summary": method_tier,
        "method_protocol_summary": method_protocol,
        "task_protocol_method_summary": task_summary,
        "tier_spearman_validity": validity,
        "coverage_audit": coverage,
    }
