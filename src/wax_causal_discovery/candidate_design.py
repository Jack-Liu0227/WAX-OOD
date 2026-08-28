"""Dataset-agnostic construction and ranking of novel experimental candidates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


Direction = Literal["maximize", "minimize"]


@dataclass(frozen=True)
class FeatureSpec:
    """Feasibility metadata for one member of the complete candidate vector."""

    name: str
    role: str
    unit: str
    lower: float
    upper: float
    reference_component: str | None = None
    replacement_strategy: str = "none"

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("feature name must not be empty")
        if not np.isfinite(self.lower) or not np.isfinite(self.upper):
            raise ValueError(f"feature {self.name!r} bounds must be finite")
        if self.lower > self.upper:
            raise ValueError(f"feature {self.name!r} lower bound exceeds upper bound")
        if self.role == "composition" and self.lower < 0:
            raise ValueError(f"composition feature {self.name!r} must have a nonnegative bound")
        if self.replacement_strategy not in {
            "none",
            "reference_component",
            "proportional_remainder",
        }:
            raise ValueError(
                f"feature {self.name!r} has unsupported replacement strategy "
                f"{self.replacement_strategy!r}"
            )
        if self.replacement_strategy == "reference_component" and not self.reference_component:
            raise ValueError(
                f"feature {self.name!r} requires a reference_component for replacement"
            )
        if self.replacement_strategy != "none" and self.role != "composition":
            raise ValueError(
                f"feature {self.name!r} uses composition replacement but has role {self.role!r}"
            )
        if self.replacement_strategy == "proportional_remainder" and self.reference_component:
            raise ValueError(
                f"feature {self.name!r} cannot combine proportional and reference replacement"
            )


@dataclass(frozen=True)
class ObjectiveSpec:
    """Columns and direction defining one proxy-model objective."""

    task_id: str
    direction: Direction
    prediction_column: str
    uncertainty_column: str

    def __post_init__(self) -> None:
        if not self.task_id:
            raise ValueError("objective task_id must not be empty")
        if self.direction not in {"maximize", "minimize"}:
            raise ValueError("objective direction must be 'maximize' or 'minimize'")
        if not self.prediction_column or not self.uncertainty_column:
            raise ValueError("objective prediction and uncertainty columns are required")


@dataclass(frozen=True)
class CandidateDesignConfig:
    """Scientific thresholds for deterministic candidate design."""

    closure_total: float = 100.0
    closure_tolerance: float = 1e-8
    exact_duplicate_tolerance: float = 1e-12
    near_duplicate_distance: float | None = None
    uncertainty_penalty: float = 1.0
    required_candidates: int = 3

    def __post_init__(self) -> None:
        if not np.isfinite(self.closure_total) or self.closure_total <= 0:
            raise ValueError("closure_total must be finite and positive")
        if self.closure_tolerance < 0 or self.exact_duplicate_tolerance < 0:
            raise ValueError("duplicate and closure tolerances must be nonnegative")
        if self.near_duplicate_distance is not None and self.near_duplicate_distance < 0:
            raise ValueError("near_duplicate_distance must be nonnegative")
        if not np.isfinite(self.uncertainty_penalty) or self.uncertainty_penalty < 0:
            raise ValueError("uncertainty_penalty must be finite and nonnegative")
        if self.required_candidates != 3:
            raise ValueError("candidate design contract requires exactly three candidates")


@dataclass(frozen=True)
class CandidateDesignResult:
    """Selected candidates plus the complete deterministic audit trail."""

    status: Literal["ok", "no_feasible"]
    selected: pd.DataFrame
    ranking: pd.DataFrame
    rejections: pd.DataFrame
    reason: str | None = None


def _numeric_matrix(frame: pd.DataFrame, columns: Sequence[str], *, label: str) -> np.ndarray:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"{label} is missing required columns: {', '.join(missing)}")
    numeric = frame.loc[:, list(columns)].apply(pd.to_numeric, errors="coerce")
    matrix = numeric.to_numpy(dtype=float)
    if not np.isfinite(matrix).all():
        raise ValueError(f"{label} feature vectors must be finite numeric values")
    return matrix


def _validate_specs(
    feature_order: tuple[str, ...], feature_specs: Sequence[FeatureSpec]
) -> dict[str, FeatureSpec]:
    if not feature_order or len(feature_order) != len(set(feature_order)):
        raise ValueError("feature_order must contain unique feature names")
    specs = {spec.name: spec for spec in feature_specs}
    if len(specs) != len(feature_specs) or set(specs) != set(feature_order):
        raise ValueError("feature_specs must define every feature_order entry exactly once")
    references = {
        spec.reference_component
        for spec in feature_specs
        if spec.role == "composition" and spec.replacement_strategy == "reference_component"
    }
    if len(references) > 1:
        raise ValueError("composition closure currently requires one reference component")
    for reference in references:
        if reference not in specs or specs[str(reference)].role != "composition":
            raise ValueError(f"unknown composition reference component: {reference!r}")
    active_strategies = {
        spec.replacement_strategy
        for spec in feature_specs
        if spec.role == "composition" and spec.replacement_strategy != "none"
    }
    if len(active_strategies) > 1:
        raise ValueError("composition features must use one closure replacement strategy")
    return specs


def _empty_rejections() -> pd.DataFrame:
    return pd.DataFrame(columns=["candidate_id", "reason"])


def _compose_and_filter_feasibility(
    proposals: pd.DataFrame,
    *,
    feature_order: tuple[str, ...],
    specs: dict[str, FeatureSpec],
    config: CandidateDesignConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    composed = proposals.copy()
    composition_names = [name for name in feature_order if specs[name].role == "composition"]
    references = {
        str(spec.reference_component)
        for spec in specs.values()
        if spec.role == "composition" and spec.replacement_strategy == "reference_component"
    }
    proportional = any(
        spec.role == "composition" and spec.replacement_strategy == "proportional_remainder"
        for spec in specs.values()
    )
    reference = next(iter(references), None)
    negative_names: dict[object, str] = {}
    tracked_compositions = [name for name in composition_names if name != reference]
    for index, row in composed.loc[:, tracked_compositions].iterrows():
        negative = next(
            (name for name in tracked_compositions if float(row[name]) < -config.closure_tolerance),
            None,
        )
        if negative is not None:
            negative_names[index] = negative
    if reference is not None:
        other = [name for name in composition_names if name != reference]
        composed[reference] = config.closure_total - composed.loc[:, other].sum(axis=1)
    nonpositive_totals: set[object] = set()
    if proportional and composition_names:
        totals = composed.loc[:, composition_names].sum(axis=1)
        nonpositive_totals = set(
            totals.index[
                totals.le(config.closure_tolerance) & ~totals.index.to_series().isin(negative_names)
            ]
        )
        normalizable = totals.gt(config.closure_tolerance)
        if negative_names:
            normalizable &= ~normalizable.index.to_series().isin(negative_names)
        composed.loc[normalizable, composition_names] = (
            composed.loc[normalizable, composition_names]
            .div(totals.loc[normalizable], axis=0)
            .mul(config.closure_total)
        )
    for name in composition_names:
        nearly_zero = composed[name].lt(0.0) & composed[name].ge(-config.closure_tolerance)
        composed.loc[nearly_zero, name] = 0.0

    rejected: list[dict[str, str]] = []
    keep = pd.Series(True, index=composed.index)
    for index, row in composed.iterrows():
        reason: str | None = None
        if index in negative_names:
            reason = f"negative_composition_component:{negative_names[index]}"
        if (
            reason is None
            and reference is not None
            and float(row[reference]) < -config.closure_tolerance
        ):
            reason = "negative_reference_component"
        if reason is None and index in nonpositive_totals:
            reason = "nonpositive_composition_total"
        if reason is None:
            for name in feature_order:
                value = float(row[name])
                spec = specs[name]
                if value < spec.lower - config.closure_tolerance or value > (
                    spec.upper + config.closure_tolerance
                ):
                    reason = f"feature_out_of_bounds:{name}"
                    break
        if reason is None and composition_names:
            total = float(row[composition_names].sum())
            if not np.isclose(
                total,
                config.closure_total,
                atol=config.closure_tolerance,
                rtol=0.0,
            ):
                reason = "composition_closure_violation"
        if reason is not None:
            keep.loc[index] = False
            rejected.append({"candidate_id": str(row["candidate_id"]), "reason": reason})
    rejection_frame = pd.DataFrame(rejected, columns=["candidate_id", "reason"])
    return composed.loc[keep].reset_index(drop=True), rejection_frame


def _scales(observed: np.ndarray) -> np.ndarray:
    q25, q75 = np.quantile(observed, [0.25, 0.75], axis=0)
    scale = q75 - q25
    span = np.ptp(observed, axis=0)
    scale = np.where(scale > 0, scale, span)
    return np.where(scale > 0, scale, 1.0)


def _distances(left: np.ndarray, right: np.ndarray, scale: np.ndarray) -> np.ndarray:
    delta = (left[:, None, :] - right[None, :, :]) / scale
    return np.sqrt(np.mean(np.square(delta), axis=2))


def _adaptive_near_duplicate_distance(
    observed: np.ndarray, scale: np.ndarray, exact_tolerance: float
) -> float:
    if len(observed) < 2:
        return exact_tolerance
    distances = _distances(observed, observed, scale)
    np.fill_diagonal(distances, np.inf)
    nearest = distances.min(axis=1)
    positive = nearest[np.isfinite(nearest) & (nearest > exact_tolerance)]
    if not len(positive):
        return exact_tolerance
    return max(exact_tolerance, float(np.quantile(positive, 0.10)) * 0.10)


def _append_rejections(current: pd.DataFrame, rows: list[dict[str, str]]) -> pd.DataFrame:
    if not rows:
        return current
    return pd.concat(
        [current, pd.DataFrame(rows, columns=["candidate_id", "reason"])],
        ignore_index=True,
    )


def _filter_observed_duplicates(
    candidates: pd.DataFrame,
    observed: np.ndarray,
    *,
    feature_order: tuple[str, ...],
    scale: np.ndarray,
    config: CandidateDesignConfig,
) -> tuple[pd.DataFrame, list[dict[str, str]], float]:
    matrix = candidates.loc[:, list(feature_order)].to_numpy(dtype=float)
    nearest = _distances(matrix, observed, scale).min(axis=1)
    threshold = (
        config.near_duplicate_distance
        if config.near_duplicate_distance is not None
        else _adaptive_near_duplicate_distance(observed, scale, config.exact_duplicate_tolerance)
    )
    exact = nearest <= config.exact_duplicate_tolerance
    near = (~exact) & (nearest <= threshold)
    candidates = candidates.assign(novelty_distance=nearest)
    rejected = [
        {
            "candidate_id": str(candidate_id),
            "reason": "exact_duplicate_observed" if is_exact else "near_duplicate_observed",
        }
        for candidate_id, is_exact, is_near in zip(
            candidates["candidate_id"], exact, near, strict=True
        )
        if is_exact or is_near
    ]
    return candidates.loc[~(exact | near)].reset_index(drop=True), rejected, threshold


def _filter_candidate_duplicates(
    candidates: pd.DataFrame,
    *,
    feature_order: tuple[str, ...],
    scale: np.ndarray,
    threshold: float,
    exact_tolerance: float,
) -> tuple[pd.DataFrame, list[dict[str, str]]]:
    ordered = candidates.sort_values(
        ["robust_score", "mechanism_score", "novelty_distance", "candidate_id"],
        ascending=[False, False, False, True],
        kind="stable",
    ).reset_index(drop=True)
    kept_indices: list[int] = []
    kept_mask = np.zeros(len(ordered), dtype=bool)
    rejected: list[dict[str, str]] = []
    matrix = ordered.loc[:, list(feature_order)].to_numpy(dtype=float)
    normalized = matrix / scale
    tree = cKDTree(normalized)
    euclidean_radius = float(threshold * np.sqrt(matrix.shape[1]))
    for index, row in ordered.iterrows():
        if not kept_indices:
            kept_indices.append(index)
            kept_mask[index] = True
            continue
        neighbors = tree.query_ball_point(
            normalized[index],
            r=np.nextafter(euclidean_radius, np.inf),
        )
        kept_neighbors = [neighbor for neighbor in neighbors if kept_mask[neighbor]]
        if not kept_neighbors:
            kept_indices.append(index)
            kept_mask[index] = True
            continue
        nearest = float(_distances(matrix[[index]], matrix[kept_neighbors], scale).min())
        if nearest <= threshold:
            rejected.append(
                {
                    "candidate_id": str(row["candidate_id"]),
                    "reason": (
                        "exact_duplicate_candidate"
                        if nearest <= exact_tolerance
                        else "near_duplicate_candidate"
                    ),
                }
            )
        else:
            kept_indices.append(index)
            kept_mask[index] = True
    return ordered.loc[kept_indices].reset_index(drop=True), rejected


def _single_property_selection(ranking: pd.DataFrame) -> pd.DataFrame:
    robust = ranking.iloc[0]
    remaining = ranking.loc[ranking["candidate_id"].ne(robust["candidate_id"])]
    mechanism = remaining.sort_values(
        ["mechanism_score", "robust_score", "novelty_distance", "candidate_id"],
        ascending=[False, False, False, True],
        kind="stable",
    ).iloc[0]
    remaining = remaining.loc[remaining["candidate_id"].ne(mechanism["candidate_id"])]
    frontier = remaining.sort_values(
        ["novelty_distance", "robust_score", "mechanism_score", "candidate_id"],
        ascending=[False, False, False, True],
        kind="stable",
    ).iloc[0]
    selected = pd.DataFrame([robust, mechanism, frontier]).reset_index(drop=True)
    selected["selection_role"] = ["robust", "mechanism", "frontier"]
    return selected


def _pareto_mask(utilities: np.ndarray) -> np.ndarray:
    if utilities.ndim != 2:
        raise ValueError("Pareto utilities must be a two-dimensional matrix")
    if utilities.shape[1] == 2:
        first = utilities[:, 0]
        second = utilities[:, 1]
        order = np.lexsort((-second, -first))
        mask = np.zeros(len(utilities), dtype=bool)
        best_second_at_larger_first = -np.inf
        start = 0
        while start < len(order):
            stop = start + 1
            first_value = first[order[start]]
            while stop < len(order) and first[order[stop]] == first_value:
                stop += 1
            group = order[start:stop]
            group_best_second = float(np.max(second[group]))
            dominated = (second[group] < group_best_second) | (
                best_second_at_larger_first >= second[group]
            )
            mask[group] = ~dominated
            best_second_at_larger_first = max(
                best_second_at_larger_first, group_best_second
            )
            start = stop
        return mask
    mask = np.ones(len(utilities), dtype=bool)
    for index, current in enumerate(utilities):
        dominates = np.all(utilities >= current, axis=1) & np.any(utilities > current, axis=1)
        dominates[index] = False
        mask[index] = not bool(dominates.any())
    return mask


def _normalized(values: np.ndarray) -> np.ndarray:
    low = float(np.min(values))
    span = float(np.max(values) - low)
    return np.zeros_like(values, dtype=float) if span == 0 else (values - low) / span


def _pareto_selection(
    ranking: pd.DataFrame, objective_columns: tuple[str, str]
) -> pd.DataFrame | None:
    pareto = ranking.loc[ranking["pareto"]].copy()
    if len(pareto) < 3:
        return None
    first, second = objective_columns
    strength = pareto.sort_values(
        [first, second, "candidate_id"],
        ascending=[False, False, True],
        kind="stable",
    ).iloc[0]
    remaining = pareto.loc[pareto["candidate_id"].ne(strength["candidate_id"])]
    ductility = remaining.sort_values(
        [second, first, "candidate_id"],
        ascending=[False, False, True],
        kind="stable",
    ).iloc[0]
    middle = remaining.loc[remaining["candidate_id"].ne(ductility["candidate_id"])].copy()
    normalized_first = _normalized(pareto[first].to_numpy(dtype=float))
    normalized_second = _normalized(pareto[second].to_numpy(dtype=float))
    normalized_by_id = {
        str(candidate_id): (float(left), float(right))
        for candidate_id, left, right in zip(
            pareto["candidate_id"],
            normalized_first,
            normalized_second,
            strict=True,
        )
    }
    middle["knee_balance"] = middle["candidate_id"].map(
        lambda candidate_id: min(normalized_by_id[str(candidate_id)])
    )
    middle["knee_total"] = middle["candidate_id"].map(
        lambda candidate_id: sum(normalized_by_id[str(candidate_id)])
    )
    knee = (
        middle.sort_values(
            ["knee_balance", "knee_total", "candidate_id"],
            ascending=[False, False, True],
            kind="stable",
        )
        .iloc[0]
        .drop(labels=["knee_balance", "knee_total"])
    )
    selected = pd.DataFrame([strength, knee, ductility]).reset_index(drop=True)
    selected["selection_role"] = ["strength-end", "knee", "ductility-end"]
    return selected


def design_novel_candidates(
    observed: pd.DataFrame,
    proposals: pd.DataFrame,
    *,
    feature_order: Sequence[str],
    feature_specs: Sequence[FeatureSpec],
    objective_specs: Sequence[ObjectiveSpec],
    config: CandidateDesignConfig | None = None,
) -> CandidateDesignResult:
    """Compose, validate, de-duplicate, and rank complete novel candidate vectors.

    Literature-related proposal columns are retained only as audit metadata. They are
    never inspected by feasibility, scoring, de-duplication, or selection.
    """

    design_config = config or CandidateDesignConfig()
    order = tuple(str(name) for name in feature_order)
    specs = _validate_specs(order, feature_specs)
    objectives = tuple(objective_specs)
    if len(objectives) not in {1, 2}:
        raise ValueError("candidate design requires one or two objectives")
    if len({objective.task_id for objective in objectives}) != len(objectives):
        raise ValueError("objective task_id values must be unique")
    score_column_names = [
        column
        for objective in objectives
        for column in (objective.prediction_column, objective.uncertainty_column)
    ]
    if len(set(score_column_names)) != len(score_column_names):
        raise ValueError("objective prediction and uncertainty columns must be unique")
    required = {
        "candidate_id",
        "mechanism_score",
        *order,
        *(objective.prediction_column for objective in objectives),
        *(objective.uncertainty_column for objective in objectives),
    }
    missing = sorted(required - set(proposals.columns))
    if missing:
        raise ValueError(f"proposals are missing required columns: {', '.join(missing)}")
    candidate_ids = proposals["candidate_id"].astype(str)
    if candidate_ids.str.strip().eq("").any() or candidate_ids.duplicated().any():
        raise ValueError("candidate_id values must be nonempty and unique")

    if observed.empty:
        raise ValueError("observed must contain at least one complete feature vector")
    observed_matrix = _numeric_matrix(observed, order, label="observed")
    proposal_matrix = _numeric_matrix(proposals, order, label="proposals")
    scored_columns = ["mechanism_score"]
    for objective in objectives:
        scored_columns.extend([objective.prediction_column, objective.uncertainty_column])
    scored = proposals.loc[:, scored_columns].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(scored.to_numpy(dtype=float)).all():
        raise ValueError("proposal predictions, uncertainties, and mechanism scores must be finite")
    if any(scored[objective.uncertainty_column].lt(0).any() for objective in objectives):
        raise ValueError("objective uncertainties must be nonnegative")

    normalized_proposals = proposals.copy()
    normalized_proposals["candidate_id"] = candidate_ids
    for index, name in enumerate(order):
        normalized_proposals[name] = proposal_matrix[:, index]
    for name in scored_columns:
        normalized_proposals[name] = scored[name].to_numpy(dtype=float)
    if normalized_proposals.empty:
        return CandidateDesignResult(
            "no_feasible",
            normalized_proposals.copy(),
            normalized_proposals.copy(),
            _empty_rejections(),
            "no_proposals",
        )

    candidates, rejections = _compose_and_filter_feasibility(
        normalized_proposals,
        feature_order=order,
        specs=specs,
        config=design_config,
    )
    if candidates.empty:
        return CandidateDesignResult(
            "no_feasible",
            candidates,
            candidates,
            rejections,
            "no_feasible_candidates_after_constraints",
        )

    scale = _scales(observed_matrix)
    candidates, duplicate_rows, near_threshold = _filter_observed_duplicates(
        candidates,
        observed_matrix,
        feature_order=order,
        scale=scale,
        config=design_config,
    )
    candidates["near_duplicate_threshold"] = near_threshold
    rejections = _append_rejections(rejections, duplicate_rows)
    if candidates.empty:
        return CandidateDesignResult(
            "no_feasible",
            candidates,
            candidates,
            rejections,
            "no_novel_candidates_after_observed_deduplication",
        )

    objective_columns: list[str] = []
    normalized_utilities: list[np.ndarray] = []
    for objective in objectives:
        prediction = candidates[objective.prediction_column].to_numpy(dtype=float)
        uncertainty = candidates[objective.uncertainty_column].to_numpy(dtype=float)
        sign = 1.0 if objective.direction == "maximize" else -1.0
        column = f"robust_{objective.task_id}"
        candidates[column] = sign * prediction - design_config.uncertainty_penalty * uncertainty
        objective_columns.append(column)
        normalized_utilities.append(_normalized(candidates[column].to_numpy(dtype=float)))
    candidates["robust_score"] = np.mean(np.column_stack(normalized_utilities), axis=1)
    candidates, duplicate_rows = _filter_candidate_duplicates(
        candidates,
        feature_order=order,
        scale=scale,
        threshold=near_threshold,
        exact_tolerance=design_config.exact_duplicate_tolerance,
    )
    rejections = _append_rejections(rejections, duplicate_rows)
    ranking = candidates.sort_values(
        ["robust_score", "mechanism_score", "novelty_distance", "candidate_id"],
        ascending=[False, False, False, True],
        kind="stable",
    ).reset_index(drop=True)
    ranking["rank"] = np.arange(1, len(ranking) + 1)
    if len(ranking) < design_config.required_candidates:
        return CandidateDesignResult(
            "no_feasible",
            ranking.iloc[0:0].copy(),
            ranking,
            rejections,
            "fewer_than_three_novel_feasible_candidates",
        )
    if len(objectives) == 1:
        selected = _single_property_selection(ranking)
    else:
        utility_matrix = ranking.loc[:, objective_columns].to_numpy(dtype=float)
        ranking["pareto"] = _pareto_mask(utility_matrix)
        selected = _pareto_selection(
            ranking,
            (objective_columns[0], objective_columns[1]),
        )
        if selected is None:
            return CandidateDesignResult(
                "no_feasible",
                ranking.iloc[0:0].copy(),
                ranking,
                rejections,
                "robust_pareto_has_fewer_than_three_candidates",
            )
    return CandidateDesignResult("ok", selected, ranking, rejections)
