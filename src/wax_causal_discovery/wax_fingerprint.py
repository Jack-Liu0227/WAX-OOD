"""Build auditable multi-threshold WaX high-performance fingerprints."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import DiscoverySpec, TaskSpec
from .data import normalize_sample_id, threshold_paths
from .performance_levels import persistence_score, stable_top_count


@dataclass(frozen=True)
class FingerprintResult:
    threshold_details: pd.DataFrame
    summary: pd.DataFrame


def _truth(value: object) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def interval_iou(first: tuple[float, float], second: tuple[float, float]) -> float:
    low = max(first[0], second[0])
    high = min(first[1], second[1])
    intersection = max(0.0, high - low)
    union = max(first[1], second[1]) - min(first[0], second[0])
    return float(intersection / union) if union > 0 else float(first == second)


def _consensus_iou(intervals: list[tuple[float, float]]) -> float:
    if len(intervals) < 2:
        return 0.0
    values = [
        interval_iou(intervals[i], intervals[j])
        for i in range(len(intervals))
        for j in range(i + 1, len(intervals))
    ]
    return float(np.median(values)) if values else 0.0


def _finite_median(values: pd.Series) -> float:
    numeric = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    finite = numeric[np.isfinite(numeric)]
    return float(np.median(finite)) if finite.size else np.nan


def _range_bootstrap(
    values: np.ndarray, replicates: int, seed: int
) -> tuple[float, float, float, float]:
    if values.size < 2:
        return (np.nan, np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    lows = np.empty(replicates, dtype=float)
    highs = np.empty(replicates, dtype=float)
    for index in range(replicates):
        sample = rng.choice(values, size=values.size, replace=True)
        lows[index], highs[index] = np.quantile(sample, [0.10, 0.90])
    return tuple(float(item) for item in (*np.quantile(lows, [0.025, 0.975]), *np.quantile(highs, [0.025, 0.975])))


def build_fingerprints(
    task_frame: pd.DataFrame,
    task: TaskSpec,
    roles: dict[str, str],
    discovery: DiscoverySpec,
) -> FingerprintResult:
    """Combine Top 5/10/15/20 WaX tables into task-feature fingerprints."""
    detail_rows: list[dict[str, object]] = []
    all_ids = set(task_frame["__sample_id__"])
    source_by_id = task_frame.set_index("__sample_id__")["__source_id__"].to_dict()
    raw_by_feature = {
        feature: task_frame.set_index("__sample_id__")[feature]
        for feature in roles
        if feature in task_frame
    }
    for threshold_offset, threshold in enumerate(discovery.thresholds):
        contribution_path, sample_path = threshold_paths(discovery, task.task_id, threshold)
        contribution = pd.read_csv(contribution_path)
        samples = pd.read_csv(sample_path)
        required_contribution = {"feature_name", "contribution_pct"}
        required_samples = {"sample_id", "feature_name", "raw_value", "absolute_contribution_pct"}
        if not required_contribution.issubset(contribution.columns):
            raise KeyError(f"{contribution_path} lacks {sorted(required_contribution - set(contribution.columns))}")
        if not required_samples.issubset(samples.columns):
            raise KeyError(f"{sample_path} lacks {sorted(required_samples - set(samples.columns))}")
        if "active" not in contribution:
            contribution["active"] = True
        contribution["active_bool"] = contribution["active"].map(_truth)
        contribution["contribution_pct"] = pd.to_numeric(contribution["contribution_pct"], errors="coerce")
        active = contribution[contribution["active_bool"]].copy()
        active = active.sort_values(["contribution_pct", "feature_name"], ascending=[False, True], kind="stable")
        active["wax_rank"] = np.arange(1, len(active) + 1)
        rank_map = active.set_index("feature_name")["wax_rank"].to_dict()
        share_map = active.set_index("feature_name")["contribution_pct"].to_dict()
        samples = samples.copy()
        samples["sample_id"] = samples["sample_id"].map(normalize_sample_id)
        samples["raw_value"] = pd.to_numeric(samples["raw_value"], errors="coerce")
        samples["absolute_contribution_pct"] = pd.to_numeric(
            samples["absolute_contribution_pct"], errors="coerce"
        )
        top_ids = set(samples["sample_id"])
        expected_top_n = stable_top_count(len(task_frame), threshold)
        for feature in sorted(roles):
            feature_rows = samples[samples["feature_name"].astype(str).eq(feature)].dropna(
                subset=["raw_value", "absolute_contribution_pct"]
            )
            positive = feature_rows[feature_rows["absolute_contribution_pct"] > 0].copy()
            if positive.empty:
                highood = positive
                highood_cutoff = np.nan
            else:
                highood_cutoff = float(positive["absolute_contribution_pct"].quantile(discovery.highood_quantile))
                highood = positive[positive["absolute_contribution_pct"] >= highood_cutoff]
            values = highood["raw_value"].to_numpy(dtype=float)
            if values.size:
                range_low, range_high = np.quantile(values, [0.10, 0.90])
            else:
                range_low = range_high = np.nan
            ci = _range_bootstrap(
                values,
                discovery.bootstrap_replicates,
                seed=42 + threshold_offset * 1009 + sum(map(ord, feature)),
            )
            raw = raw_by_feature.get(feature, pd.Series(dtype=float))
            high_values = raw.reindex(sorted(top_ids & all_ids)).dropna().to_numpy(dtype=float)
            reference_values = raw.reindex(sorted(all_ids - top_ids)).dropna().to_numpy(dtype=float)
            median_shift = (
                float(np.median(high_values) - np.median(reference_values))
                if high_values.size and reference_values.size
                else np.nan
            )
            direction = "high" if median_shift > 0 else ("low" if median_shift < 0 else "uncertain")
            in_range_ids: set[str] = set()
            if np.isfinite(range_low) and np.isfinite(range_high):
                in_range_ids = set(raw[(raw >= range_low) & (raw <= range_high)].index.astype(str))
            top_in_range = len(in_range_ids & top_ids)
            enrichment = (
                (top_in_range / len(in_range_ids)) / (len(top_ids & all_ids) / len(all_ids))
                if in_range_ids and top_ids
                else np.nan
            )
            highood_sources = {
                source_by_id.get(sample_id, "") for sample_id in highood["sample_id"]
            } - {""}
            rank = int(rank_map.get(feature, 0))
            appeared = 0 < rank <= discovery.rank_limit and float(share_map.get(feature, 0.0)) > 0
            detail_rows.append(
                {
                    "task_id": task.task_id,
                    "target_column": task.target_column,
                    "threshold": threshold,
                    "threshold_top_n_expected": expected_top_n,
                    "threshold_top_n_observed": len(top_ids & all_ids),
                    "feature_name": feature,
                    "role": roles[feature],
                    "wax_rank": rank,
                    "wax_contribution_pct": float(share_map.get(feature, 0.0)),
                    "appeared": appeared,
                    "distribution_direction": direction,
                    "median_shift": median_shift,
                    "highood_cutoff": highood_cutoff,
                    "highood_n": len(highood),
                    "source_n": len(highood_sources),
                    "range_q10": float(range_low),
                    "range_q90": float(range_high),
                    "range_q10_ci_low": ci[0],
                    "range_q10_ci_high": ci[1],
                    "range_q90_ci_low": ci[2],
                    "range_q90_ci_high": ci[3],
                    "enrichment_ratio": float(enrichment),
                    "contribution_file": str(contribution_path),
                    "sample_file": str(sample_path),
                }
            )
    details = pd.DataFrame(detail_rows)
    summary_rows: list[dict[str, object]] = []
    for feature, group in details.groupby("feature_name", sort=True):
        appeared = group[group["appeared"]].copy()
        hps = persistence_score(group["appeared"].to_numpy())
        directions = appeared.loc[
            appeared["distribution_direction"].isin(["high", "low"]),
            "distribution_direction",
        ]
        if directions.empty:
            dominant_direction, direction_consistency = "uncertain", 0.0
        else:
            dominant_direction = str(directions.value_counts().index[0])
            direction_consistency = float((directions == dominant_direction).mean())
        valid = appeared[
            (appeared["distribution_direction"] == dominant_direction)
            & appeared["range_q10"].notna()
            & appeared["range_q90"].notna()
        ]
        intervals = list(zip(valid["range_q10"], valid["range_q90"], strict=True))
        consensus_iou = _consensus_iou(intervals)
        range_low = float(valid["range_q10"].median()) if not valid.empty else np.nan
        range_high = float(valid["range_q90"].median()) if not valid.empty else np.nan
        sufficient_support = bool(
            not valid.empty and int(valid["highood_n"].min()) >= discovery.minimum_range_support
        )
        stable = bool(
            hps >= discovery.minimum_hps
            and direction_consistency >= discovery.minimum_direction_consistency
            and consensus_iou >= discovery.minimum_interval_iou
            and sufficient_support
        )
        reasons: list[str] = []
        if hps < discovery.minimum_hps:
            reasons.append("low_hps")
        if direction_consistency < discovery.minimum_direction_consistency:
            reasons.append("direction_inconsistent")
        if consensus_iou < discovery.minimum_interval_iou:
            reasons.append("range_inconsistent")
        if not sufficient_support:
            reasons.append("insufficient_highood_support")
        summary_rows.append(
            {
                "task_id": task.task_id,
                "target_column": task.target_column,
                "feature_name": feature,
                "role": str(group["role"].iloc[0]),
                "threshold_appearances": int(group["appeared"].sum()),
                "threshold_count": len(group),
                "hps": hps,
                "distribution_direction": dominant_direction,
                "direction_consistency": direction_consistency,
                "consensus_iou": consensus_iou,
                "candidate_range_low": range_low,
                "candidate_range_high": range_high,
                "median_wax_contribution_pct": float(appeared["wax_contribution_pct"].median()) if not appeared.empty else 0.0,
                "minimum_highood_n": int(valid["highood_n"].min()) if not valid.empty else 0,
                "maximum_source_n": int(valid["source_n"].max()) if not valid.empty else 0,
                "median_enrichment_ratio": _finite_median(valid["enrichment_ratio"]),
                "stable_wax_candidate": stable,
                "status": "stable_wax_candidate" if stable else ";".join(reasons) or "not_selected",
            }
        )
    return FingerprintResult(details, pd.DataFrame(summary_rows))
