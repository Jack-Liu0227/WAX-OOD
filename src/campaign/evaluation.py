"""Discovery, uncertainty coverage and paired hypothesis summaries."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from scipy.stats import wilcoxon

from .metrics import summarize_campaign
from .naming import ALL_METHOD_NAMES

GROUP = ["task_id", "model_id", "acquisition_rule"]


def evaluate_campaign(rounds: pd.DataFrame, selections: pd.DataFrame) -> pd.DataFrame:
    tables = []
    for keys, group in rounds.groupby(GROUP, sort=True):
        mask = np.ones(len(selections), dtype=bool)
        selection_mask = mask.copy()
        for column, value in zip(GROUP, keys, strict=True):
            selection_mask &= selections[column].eq(value).to_numpy()
        summary = summarize_campaign(group, selections.loc[selection_mask])
        for column, value in zip(GROUP, keys, strict=True):
            summary[column] = value
        for index, record in summary.iterrows():
            history = group.loc[group.case.eq(record.case) & group.seed.eq(record.seed) &
                                group.policy.eq(record.policy)].sort_values("round")
            summary.loc[index, "hidden_discovery_auc"] = trapezoid(
                history.hidden_top_fraction_found, history.acquired
            ) / record.budget
        for endpoint in ("top", "top_in_cluster"):
            summary[f"restricted_first_{endpoint}_budget"] = summary[
                f"first_{endpoint}_budget"
            ].astype(float).fillna(summary.budget)
        tables.append(summary)
    return pd.concat(tables, ignore_index=True)


def coverage_table(selections: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    annotated, rows = [], []
    for keys, group in selections.groupby(GROUP, sort=True):
        group = group.copy()
        for axis in ("realized_r_y", "r_x"):
            boundaries = np.unique(np.quantile(group[axis], [1 / 3, 2 / 3]))
            group[f"{axis}_bin"] = np.searchsorted(boundaries, group[axis], side="right")
            for (policy, bin_id), part in group.groupby(["policy", f"{axis}_bin"]):
                count = len(part)
                fraction = float(part.covered_90.mean())
                center = (fraction + 1.96**2 / (2 * count)) / (1 + 1.96**2 / count)
                half = 1.96 * np.sqrt(fraction * (1 - fraction) / count +
                                      1.96**2 / (4 * count**2)) / (1 + 1.96**2 / count)
                rows.append({**dict(zip(GROUP, keys, strict=True)), "policy": policy,
                             "axis": axis, "bin": bin_id, "n": count,
                             "unique_samples": part.sample_id.nunique(),
                             "n_seeds": part.seed.nunique(), "coverage_90": fraction,
                             "descriptive_wilson_low": center - half,
                             "descriptive_wilson_high": center + half,
                             "in_85_95_band": 0.85 <= fraction <= 0.95,
                             "mean_width": part.interval_width.mean(),
                             "normalized_mean_width": part.normalized_interval_width.mean(),
                             "n_unbounded": int(np.isinf(part.interval_width).sum()),
                             "axis_low": part[axis].min(), "axis_high": part[axis].max(),
                             "cutpoints": ",".join(map(str, boundaries)),
                             "beyond_calibration_n": int(part.beyond_calibration.sum()),
                             "beyond_calibration_coverage": part.loc[
                                 part.beyond_calibration, "covered_90"
                             ].mean()})
        annotated.append(group)
    return pd.DataFrame(rows), pd.concat(annotated, ignore_index=True)


def hypothesis_tests(metrics: pd.DataFrame, selected: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for keys, task_metrics in metrics.groupby(GROUP, sort=True):
        metadata = dict(zip(GROUP, keys, strict=True))
        for scenario, group in task_metrics.groupby("scenario"):
            hypothesis = (
                "ID_control"
                if scenario == "random"
                else "H2"
                if scenario == "S1"
                else "H3"
            )
            endpoints = (
                ["normalized_discovery_auc", "restricted_first_top_budget"]
                if scenario in {"random", "S1"}
                else ["hidden_discovery_auc", "restricted_first_top_in_cluster_budget"]
            )
            targets = [policy for policy in ALL_METHOD_NAMES
                       if policy != "ei" and policy in set(group.policy)]
            for endpoint in endpoints:
                pivot = group.groupby(["seed", "policy"])[endpoint].mean().unstack()
                if "ei" not in pivot:
                    continue
                for target in targets:
                    if target not in pivot:
                        continue
                    difference = (pivot[target] - pivot["ei"]).dropna()
                    p_value = (float(wilcoxon(difference).pvalue) if len(difference) >= 5
                               and np.any(difference != 0) else
                               1.0 if len(difference) >= 5 else np.nan)
                    rows.append({**metadata, "hypothesis": hypothesis, "scenario": scenario,
                                 "endpoint": endpoint, "comparison": (f"{ALL_METHOD_NAMES[target]} vs "
                                                f"{ALL_METHOD_NAMES['ei']}"),
                                 "n_paired_seeds": len(difference),
                                 "mean_difference": difference.mean(), "p_value": p_value,
                                 "favors_target": difference.mean() > 0 if "auc" in endpoint
                                 else difference.mean() < 0})
    for keys, group in selected.loc[selected.policy.eq("ei")].groupby(GROUP):
        seed_bins = group.groupby(["seed", "realized_r_y_bin"]).covered_90.mean().unstack()
        if seed_bins.shape[1] < 2:
            continue
        difference = (seed_bins.iloc[:, -1] - seed_bins.iloc[:, 0]).dropna()
        p_value = (float(wilcoxon(difference).pvalue) if len(difference) >= 5 and
                   np.any(difference != 0) else 1.0 if len(difference) >= 5 else np.nan)
        rows.append({**dict(zip(GROUP, keys, strict=True)), "hypothesis": "H1a",
                     "scenario": "pooled", "endpoint": "high_minus_low_coverage",
                     "comparison": "Standard BO (high vs low severity)", "n_paired_seeds": len(difference),
                     "mean_difference": difference.mean(), "p_value": p_value,
                     "favors_target": difference.mean() < 0})
    result = pd.DataFrame(rows)
    if result.empty:
        return result
    families = ["model_id", "acquisition_rule", "hypothesis", "endpoint"]
    for _, family in result.groupby(families):
        valid = family.loc[family.p_value.notna()].sort_values("p_value")
        if valid.empty:
            continue
        adjusted = np.minimum.accumulate((valid.p_value.to_numpy() * len(valid) /
                                         np.arange(1, len(valid) + 1))[::-1])[::-1]
        result.loc[valid.index, "bh_adjusted_p"] = np.minimum(adjusted, 1)
    result["family"] = "model+acquisition+hypothesis+endpoint; all tasks/scenarios/contrasts"
    return result
