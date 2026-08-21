"""Dataset-agnostic diagnostics for representation and LOCO severity audits."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd


def _require_columns(frame: pd.DataFrame, columns: Sequence[str], name: str) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise KeyError(f"{name} is missing required columns: {missing}")


def _finite_numeric(frame: pd.DataFrame, columns: Sequence[str], name: str) -> pd.DataFrame:
    output = frame.copy()
    for column in columns:
        output[column] = pd.to_numeric(output[column], errors="coerce")
    if not np.isfinite(output.loc[:, columns].to_numpy(dtype=float)).all():
        raise ValueError(f"{name} contains non-finite numeric values in {list(columns)}")
    return output


def derive_loco_fold_rx(
    split_distances: pd.DataFrame,
    *,
    group_columns: Sequence[str] = ("task_id", "representation_id"),
    method_column: str = "method_short",
    fold_column: str = "fold",
    space_column: str = "space",
    distance_column: str = "split_w",
    weight_column: str = "test_n",
    loco_method: str = "LOCO",
    random_method: str = "RandCV",
    x_space: str = "X-space",
) -> pd.DataFrame:
    """Divide each LOCO X-distance by its task/representation RandCV baseline.

    The baseline matches the severity-map definition: the test-size-weighted mean
    of the Random-CV fold distances.  No averaging is applied to LOCO folds here.
    """

    required = [
        *group_columns,
        method_column,
        fold_column,
        space_column,
        distance_column,
        weight_column,
    ]
    _require_columns(split_distances, required, "split distances")
    work = split_distances.loc[split_distances[space_column].eq(x_space), required].copy()
    work = _finite_numeric(work, (distance_column, weight_column), "split distances")
    if work.empty:
        raise ValueError(f"split distances contain no {x_space!r} rows")
    if work[distance_column].lt(0).any() or work[weight_column].le(0).any():
        raise ValueError("distances must be non-negative and fold weights must be positive")

    random_rows = work[work[method_column].eq(random_method)]
    loco_rows = work[work[method_column].eq(loco_method)].copy()
    if random_rows.empty:
        raise ValueError(f"no {random_method!r} rows are available for the baseline")
    if loco_rows.empty:
        raise ValueError(f"no {loco_method!r} rows are available")

    baseline_records: list[dict[str, Any]] = []
    for keys, group in random_rows.groupby(list(group_columns), dropna=False, sort=False):
        key_values = keys if isinstance(keys, tuple) else (keys,)
        baseline = float(np.average(group[distance_column], weights=group[weight_column]))
        if not np.isfinite(baseline) or baseline <= 0:
            raise ValueError(f"non-positive RandCV baseline for group {key_values}")
        baseline_records.append(
            {
                **dict(zip(group_columns, key_values, strict=True)),
                "wx_random": baseline,
                "random_fold_count": int(group[fold_column].nunique()),
                "random_test_n": int(group[weight_column].sum()),
            }
        )
    baseline_table = pd.DataFrame.from_records(baseline_records)
    output = loco_rows.merge(baseline_table, on=list(group_columns), how="left", validate="many_to_one")
    if output["wx_random"].isna().any():
        missing = output.loc[output["wx_random"].isna(), list(group_columns)].drop_duplicates()
        raise ValueError(f"LOCO groups without RandCV baselines: {missing.to_dict('records')}")
    output = output.rename(
        columns={distance_column: "wx_loco", weight_column: "loco_test_n", fold_column: "fold"}
    )
    output["loco_rx"] = output["wx_loco"] / output["wx_random"]
    columns = [
        *group_columns,
        "fold",
        "wx_loco",
        "wx_random",
        "loco_rx",
        "loco_test_n",
        "random_fold_count",
        "random_test_n",
    ]
    return output.loc[:, columns].sort_values([*group_columns, "fold"], kind="stable").reset_index(drop=True)


def summarize_loco_rx(
    fold_rx: pd.DataFrame,
    extrapolation: pd.DataFrame,
    *,
    group_columns: Sequence[str] = ("task_id", "representation_id"),
    extrapolation_column: str = "extrapolation_rx",
) -> pd.DataFrame:
    """Summarize fold-level LOCO severity and compare it with extrapolation."""

    _require_columns(fold_rx, [*group_columns, "loco_rx", "loco_test_n"], "fold Rx")
    _require_columns(extrapolation, [*group_columns, extrapolation_column], "extrapolation")
    folds = _finite_numeric(fold_rx, ("loco_rx", "loco_test_n"), "fold Rx")
    extra = _finite_numeric(extrapolation, (extrapolation_column,), "extrapolation")
    if extra.duplicated(list(group_columns)).any():
        raise ValueError("extrapolation contains duplicate task/representation groups")

    records: list[dict[str, Any]] = []
    for keys, group in folds.groupby(list(group_columns), dropna=False, sort=False):
        key_values = keys if isinstance(keys, tuple) else (keys,)
        records.append(
            {
                **dict(zip(group_columns, key_values, strict=True)),
                "loco_rx_weighted_mean": float(
                    np.average(group["loco_rx"], weights=group["loco_test_n"])
                ),
                "loco_rx_unweighted_mean": float(group["loco_rx"].mean()),
                "loco_rx_max": float(group["loco_rx"].max()),
                "loco_fold_count": int(len(group)),
            }
        )
    summary = pd.DataFrame.from_records(records).merge(
        extra.loc[:, [*group_columns, extrapolation_column]],
        on=list(group_columns),
        how="left",
        validate="one_to_one",
    )
    if summary[extrapolation_column].isna().any():
        raise ValueError("one or more LOCO groups lack extrapolation Rx")

    comparisons: list[dict[str, int]] = []
    for row in summary.itertuples(index=False):
        mask = np.ones(len(folds), dtype=bool)
        for column in group_columns:
            mask &= folds[column].eq(getattr(row, column)).to_numpy()
        values = folds.loc[mask, "loco_rx"].to_numpy(dtype=float)
        extrap_rx = float(getattr(row, extrapolation_column))
        comparisons.append(
            {
                "loco_folds_exceeding_extrapolation": int(np.sum(values > extrap_rx)),
                "loco_folds_below_extrapolation": int(np.sum(values < extrap_rx)),
            }
        )
    summary = pd.concat([summary, pd.DataFrame(comparisons)], axis=1)
    summary["extrapolation_exceeds_every_loco_fold"] = (
        summary[extrapolation_column] > summary["loco_rx_max"]
    )
    return summary.sort_values(list(group_columns), kind="stable").reset_index(drop=True)


def compare_representations(
    severity: pd.DataFrame,
    *,
    task_column: str = "task_id",
    representation_column: str = "representation_id",
    value_column: str = "Rx",
    reference_representation: str = "ofm",
    alternative_representation: str = "composition",
) -> pd.DataFrame:
    """Return one audited paired representation comparison per task."""

    _require_columns(severity, (task_column, representation_column, value_column), "severity")
    work = _finite_numeric(severity, (value_column,), "severity")
    selected = work[work[representation_column].isin({reference_representation, alternative_representation})]
    if selected.duplicated([task_column, representation_column]).any():
        raise ValueError("severity contains duplicate task/representation rows")
    wide = selected.pivot(index=task_column, columns=representation_column, values=value_column)
    missing = [name for name in (reference_representation, alternative_representation) if name not in wide]
    if missing or wide[[reference_representation, alternative_representation]].isna().any().any():
        raise ValueError(f"representation comparison is incomplete; missing {missing or 'task values'}")
    result = wide.reset_index().rename(
        columns={
            reference_representation: "reference_rx",
            alternative_representation: "alternative_rx",
        }
    )
    result["rx_difference"] = result["alternative_rx"] - result["reference_rx"]
    result["rx_ratio"] = result["alternative_rx"] / result["reference_rx"]
    result["reference_representation"] = reference_representation
    result["alternative_representation"] = alternative_representation
    return result.sort_values(task_column, kind="stable").reset_index(drop=True)


def evaluate_mechanism_criteria(
    metrics: pd.DataFrame,
    *,
    group_column: str,
    metric_column: str = "metric",
    value_column: str = "value",
    concentrated_group: str,
    diverse_group: str,
    lower_in_concentrated: Sequence[str] = (),
    higher_in_concentrated: Sequence[str] = (),
) -> pd.DataFrame:
    """Evaluate explicit directional criteria for a proposed concentration mechanism."""

    _require_columns(metrics, (group_column, metric_column, value_column), "mechanism metrics")
    work = _finite_numeric(metrics, (value_column,), "mechanism metrics")
    selected_metrics = [*lower_in_concentrated, *higher_in_concentrated]
    if len(selected_metrics) != len(set(selected_metrics)):
        raise ValueError("a metric cannot have both lower and higher expected directions")
    subset = work[
        work[group_column].isin({concentrated_group, diverse_group})
        & work[metric_column].isin(selected_metrics)
    ]
    if subset.duplicated([group_column, metric_column]).any():
        raise ValueError("mechanism metrics contain duplicate group/metric rows")
    wide = subset.pivot(index=metric_column, columns=group_column, values=value_column)
    missing = [metric for metric in selected_metrics if metric not in wide.index]
    if missing or any(group not in wide for group in (concentrated_group, diverse_group)):
        raise ValueError(f"mechanism criteria are incomplete: {missing}")

    records: list[dict[str, Any]] = []
    for metric in selected_metrics:
        concentrated = float(wide.loc[metric, concentrated_group])
        diverse = float(wide.loc[metric, diverse_group])
        expected = "lower" if metric in lower_in_concentrated else "higher"
        passed = concentrated < diverse if expected == "lower" else concentrated > diverse
        records.append(
            {
                "metric": metric,
                "concentrated_group": concentrated_group,
                "diverse_group": diverse_group,
                "concentrated_value": concentrated,
                "diverse_value": diverse,
                "difference": concentrated - diverse,
                "expected_in_concentrated": expected,
                "criterion_passed": bool(passed),
            }
        )
    result = pd.DataFrame.from_records(records)
    result["all_criteria_passed"] = bool(result["criterion_passed"].all())
    return result


def aggregate_feature_costs(
    contributions: pd.DataFrame,
    *,
    feature_column: str = "feature",
    value_column: str = "cost",
    label_map: Mapping[str, str] | None = None,
    labeler: Callable[[str], str] | None = None,
    use_absolute: bool = True,
) -> pd.DataFrame:
    """Aggregate arbitrary feature-level costs into auditable labels and shares."""

    _require_columns(contributions, (feature_column, value_column), "feature contributions")
    work = _finite_numeric(contributions, (value_column,), "feature contributions")
    if label_map is not None and labeler is not None:
        raise ValueError("provide either label_map or labeler, not both")
    values = work[value_column].abs() if use_absolute else work[value_column]
    if (values < 0).any():
        raise ValueError("feature costs must be non-negative when use_absolute=False")
    features = work[feature_column].astype(str)
    if labeler is not None:
        labels = features.map(labeler)
    elif label_map is not None:
        labels = features.map(lambda value: label_map.get(value, value))
    else:
        labels = features
    if labels.isna().any() or labels.astype(str).str.strip().eq("").any():
        raise ValueError("feature label aggregation produced empty labels")
    grouped = (
        pd.DataFrame({"feature_label": labels.astype(str), "cost": values})
        .groupby("feature_label", as_index=False, sort=False)["cost"]
        .sum()
        .sort_values(["cost", "feature_label"], ascending=[False, True], kind="stable")
        .reset_index(drop=True)
    )
    total = float(grouped["cost"].sum())
    if total <= 0:
        raise ValueError("feature costs sum to zero")
    grouped["share"] = grouped["cost"] / total
    grouped["cumulative_share"] = grouped["share"].cumsum()
    grouped["rank"] = np.arange(1, len(grouped) + 1)
    return grouped


def summarize_cost_concentration(
    aggregated_costs: pd.DataFrame,
    *,
    share_column: str = "share",
    top_ks: Sequence[int] = (1, 5, 10),
) -> pd.DataFrame:
    """Summarize HHI, entropy, effective count, and requested top-k cost shares."""

    _require_columns(aggregated_costs, (share_column,), "aggregated costs")
    work = _finite_numeric(aggregated_costs, (share_column,), "aggregated costs")
    shares = work[share_column].to_numpy(dtype=float)
    if (shares < 0).any() or not np.isclose(shares.sum(), 1.0, atol=1e-8):
        raise ValueError("cost shares must be non-negative and sum to one")
    positive = shares[shares > 0]
    entropy = float(-np.sum(positive * np.log(positive)))
    record: dict[str, float | int] = {
        "feature_count": int(len(shares)),
        "hhi": float(np.sum(shares**2)),
        "shannon_entropy": entropy,
        "effective_feature_count": float(np.exp(entropy)),
    }
    ordered = np.sort(shares)[::-1]
    for top_k in top_ks:
        if int(top_k) <= 0:
            raise ValueError("top_ks must contain positive integers")
        record[f"top_{int(top_k)}_share"] = float(ordered[: int(top_k)].sum())
    return pd.DataFrame([record])
