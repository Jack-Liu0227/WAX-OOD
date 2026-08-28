"""Convert response grids and WaX fingerprints into candidate design regions."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _segments(group: pd.DataFrame) -> list[pd.DataFrame]:
    ordered = group.sort_values("grid_value").reset_index(drop=True)
    usable = ordered["response_status"].isin(["increasing", "decreasing"])
    segment_ids = ((~usable) | ordered["response_status"].ne(ordered["response_status"].shift())).cumsum()
    return [part for _, part in ordered[usable].groupby(segment_ids[usable], sort=True)]


def build_local_regions(
    response_curve: pd.DataFrame,
    wax_summary: pd.DataFrame,
    candidate_trace: pd.DataFrame,
    *,
    minimum_source_stability: float,
    objective: str = "maximize",
) -> pd.DataFrame:
    if objective not in {"maximize", "minimize"}:
        raise ValueError("objective must be 'maximize' or 'minimize'")
    if response_curve.empty:
        return pd.DataFrame()
    wax_map = wax_summary.set_index("feature_name") if not wax_summary.empty else pd.DataFrame()
    source_map = (
        candidate_trace.groupby("feature_name")["selection_source"]
        .agg(lambda x: ",".join(sorted(set(map(str, x)))))
        .to_dict()
    )
    rows: list[dict[str, object]] = []
    for (task_id, feature), group in response_curve.groupby(["task_id", "feature_name"], sort=True):
        feature_wax = wax_map.loc[feature] if feature in wax_map.index else None
        for segment_index, segment in enumerate(_segments(group), start=1):
            low = float(segment["grid_value"].min())
            high = float(segment["grid_value"].max())
            direction = str(segment["response_status"].iloc[0])
            source_validation = str(segment["source_validation"].iloc[0])
            source_values = pd.to_numeric(
                segment["source_direction_stability"], errors="coerce"
            ).to_numpy(dtype=float)
            finite_source = source_values[np.isfinite(source_values)]
            source_stability = float(np.median(finite_source)) if finite_source.size else np.nan
            status = "causal_response_only"
            wax_overlap_low = wax_overlap_high = overlap_fraction = np.nan
            wax_direction = "unavailable"
            wax_stable = False
            aligned = False
            if feature_wax is not None:
                wax_stable = bool(feature_wax["stable_wax_candidate"])
                wax_direction = str(feature_wax["distribution_direction"])
                wax_low = float(feature_wax["candidate_range_low"])
                wax_high = float(feature_wax["candidate_range_high"])
                wax_overlap_low = max(low, wax_low)
                wax_overlap_high = min(high, wax_high)
                intersection = max(0.0, wax_overlap_high - wax_overlap_low)
                overlap_fraction = intersection / max(high - low, 1e-12)
                beneficial_direction = (
                    "increasing" if objective == "maximize" else "decreasing"
                )
                harmful_direction = (
                    "decreasing" if objective == "maximize" else "increasing"
                )
                aligned = (
                    wax_direction == "high" and direction == beneficial_direction
                ) or (wax_direction == "low" and direction == harmful_direction)
                if wax_stable and intersection > 0:
                    if not aligned:
                        status = "direction_conflict"
                    elif source_validation == "unavailable":
                        status = "source_validation_unavailable"
                    elif not np.isfinite(source_stability) or source_stability < minimum_source_stability:
                        status = "weak_source_support"
                    else:
                        status = "wax_causal_candidate"
            first = segment.iloc[0]
            last = segment.iloc[-1]
            rows.append(
                {
                    "task_id": task_id,
                    "feature_name": feature,
                    "region_id": f"{task_id}:{feature}:{segment_index}",
                    "selection_sources": source_map.get(feature, ""),
                    "response_direction": direction,
                    "response_range_low": low,
                    "response_range_high": high,
                    "effect_change": float(last["effect_from_baseline"] - first["effect_from_baseline"]),
                    "minimum_support_n": int(segment["support_n"].min()),
                    "minimum_source_n": float(segment["source_n"].min()),
                    "direction_stability": float(segment["direction_stability"].median()),
                    "source_direction_stability": source_stability,
                    "wax_stable": wax_stable,
                    "wax_direction": wax_direction,
                    "direction_aligned": aligned,
                    "wax_overlap_low": wax_overlap_low,
                    "wax_overlap_high": wax_overlap_high,
                    "wax_overlap_fraction": overlap_fraction,
                    "status": status,
                }
            )
    regions = pd.DataFrame(rows)
    represented = set(regions["feature_name"]) if not regions.empty else set()
    for row in wax_summary[wax_summary["stable_wax_candidate"]].itertuples(index=False):
        if row.feature_name in represented:
            continue
        rows.append(
            {
                "task_id": row.task_id,
                "feature_name": row.feature_name,
                "region_id": f"{row.task_id}:{row.feature_name}:wax_only",
                "selection_sources": "wax",
                "response_direction": "unavailable",
                "response_range_low": np.nan,
                "response_range_high": np.nan,
                "effect_change": np.nan,
                "minimum_support_n": 0,
                "minimum_source_n": np.nan,
                "direction_stability": np.nan,
                "source_direction_stability": np.nan,
                "wax_stable": True,
                "wax_direction": row.distribution_direction,
                "direction_aligned": False,
                "wax_overlap_low": np.nan,
                "wax_overlap_high": np.nan,
                "wax_overlap_fraction": 0.0,
                "status": "wax_only",
            }
        )
    return pd.DataFrame(rows)


def build_pareto_regions(
    curves: pd.DataFrame,
    first_task: str,
    second_task: str,
    first_objective: str,
    second_objective: str,
) -> pd.DataFrame:
    """Classify shared treatment grids without imposing cross-property weights."""
    first = curves[curves["task_id"] == first_task]
    second = curves[curves["task_id"] == second_task]
    rows: list[dict[str, object]] = []
    for feature in sorted(set(first["feature_name"]) & set(second["feature_name"])):
        left = first[first["feature_name"] == feature].sort_values("grid_value")
        right = second[second["feature_name"] == feature].sort_values("grid_value")
        if left.empty or right.empty:
            continue
        low = max(float(left["grid_value"].min()), float(right["grid_value"].min()))
        high = min(float(left["grid_value"].max()), float(right["grid_value"].max()))
        grid = left.loc[left["grid_value"].between(low, high), "grid_value"].to_numpy()
        if grid.size < 2:
            continue
        first_effect = np.interp(grid, left["grid_value"], left["effect_from_baseline"])
        second_effect = np.interp(grid, right["grid_value"], right["effect_from_baseline"])
        if first_objective == "minimize":
            first_effect = -first_effect
        if second_objective == "minimize":
            second_effect = -second_effect
        first_derivative = np.interp(grid, left["grid_value"], left["local_derivative"])
        second_derivative = np.interp(grid, right["grid_value"], right["local_derivative"])
        if first_objective == "minimize":
            first_derivative = -first_derivative
        if second_objective == "minimize":
            second_derivative = -second_derivative
        classes = np.select(
            [
                (first_derivative > 0) & (second_derivative > 0),
                (first_derivative > 0) & (second_derivative < 0),
                (first_derivative < 0) & (second_derivative > 0),
                (first_derivative < 0) & (second_derivative < 0),
            ],
            ["both_improving", "first_priority_tradeoff", "second_priority_tradeoff", "both_decreasing"],
            default="uncertain",
        )
        pareto = np.ones(len(grid), dtype=bool)
        for index in range(len(grid)):
            dominates = (
                (first_effect >= first_effect[index])
                & (second_effect >= second_effect[index])
                & ((first_effect > first_effect[index]) | (second_effect > second_effect[index]))
            )
            pareto[index] = not bool(dominates.any())
        rows.extend(
            {
                "dataset_task_pair": f"{first_task}|{second_task}",
                "first_task": first_task,
                "second_task": second_task,
                "feature_name": feature,
                "grid_value": float(value),
                "first_effect": float(effect_first),
                "second_effect": float(effect_second),
                "pareto_class": str(category),
                "pareto_nondominated": bool(is_pareto),
            }
            for value, effect_first, effect_second, category, is_pareto in zip(
                grid, first_effect, second_effect, classes, pareto, strict=True
            )
        )
    return pd.DataFrame(rows)


def build_joint_regions(surface: pd.DataFrame, wax_summary: pd.DataFrame) -> pd.DataFrame:
    """Summarize WaX-aligned supported cells of a two-treatment surface."""
    if surface.empty:
        return pd.DataFrame()
    wax_map = wax_summary.set_index("feature_name")
    rows: list[dict[str, object]] = []
    for (task_id, feature_x, feature_y), group in surface.groupby(
        ["task_id", "feature_x", "feature_y"], sort=True
    ):
        if feature_x not in wax_map.index or feature_y not in wax_map.index:
            continue
        wx, wy = wax_map.loc[feature_x], wax_map.loc[feature_y]
        in_wax = group["grid_x"].between(wx.candidate_range_low, wx.candidate_range_high)
        in_wax &= group["grid_y"].between(wy.candidate_range_low, wy.candidate_range_high)
        aligned_x = (wx.distribution_direction == "high") & group["direction_x"].eq("increasing")
        aligned_x |= (wx.distribution_direction == "low") & group["direction_x"].eq("decreasing")
        aligned_y = (wy.distribution_direction == "high") & group["direction_y"].eq("increasing")
        aligned_y |= (wy.distribution_direction == "low") & group["direction_y"].eq("decreasing")
        candidate = group[in_wax & aligned_x & aligned_y & group["support_status"].eq("supported")]
        status = "no_joint_candidate"
        if not candidate.empty:
            status = (
                "joint_source_validation_unavailable"
                if str(group["source_validation"].iloc[0]) == "unavailable"
                else "joint_wax_causal_candidate"
            )
        rows.append(
            {
                "task_id": task_id,
                "feature_x": feature_x,
                "feature_y": feature_y,
                "candidate_cells": len(candidate),
                "grid_x_low": float(candidate["grid_x"].min()) if not candidate.empty else np.nan,
                "grid_x_high": float(candidate["grid_x"].max()) if not candidate.empty else np.nan,
                "grid_y_low": float(candidate["grid_y"].min()) if not candidate.empty else np.nan,
                "grid_y_high": float(candidate["grid_y"].max()) if not candidate.empty else np.nan,
                "maximum_effect": float(candidate["effect_from_baseline"].max()) if not candidate.empty else np.nan,
                "status": status,
            }
        )
    return pd.DataFrame(rows)
