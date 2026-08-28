"""Deterministic full-vector proposal generation from observed material records."""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import TreatmentRule
from .novel_config import CandidateGenerationSpec
from .novel_surrogate import SurrogateBundle


@dataclass(frozen=True, slots=True)
class ProposalEvidence:
    feature_name: str
    role: str
    direction: str
    range_low: float
    range_high: float
    weight: float
    evidence_status: str


def proposal_evidence(
    wax_summary: pd.DataFrame,
    response_summary: pd.DataFrame,
) -> tuple[ProposalEvidence, ...]:
    """Resolve stable WaX seeds, falling back to supported modeled-response features."""

    stable = wax_summary[
        wax_summary["stable_wax_candidate"].astype(bool)
        & wax_summary["intervention_eligible"].astype(bool)
    ].copy()
    records: list[ProposalEvidence] = []
    if not stable.empty:
        stable = stable.sort_values(
            ["median_wax_contribution_pct", "feature_name"],
            ascending=[False, True],
        )
        for row in stable.itertuples(index=False):
            low = float(row.candidate_range_low)
            high = float(row.candidate_range_high)
            if not np.isfinite(low) or not np.isfinite(high):
                continue
            records.append(
                ProposalEvidence(
                    feature_name=str(row.feature_name),
                    role=str(row.role),
                    direction=str(row.distribution_direction),
                    range_low=min(low, high),
                    range_high=max(low, high),
                    weight=max(float(row.median_wax_contribution_pct), 0.0),
                    evidence_status="stable_wax",
                )
            )
    if records:
        return tuple(records)
    supported = response_summary[response_summary["status"].astype(str) == "supported"].copy()
    supported = supported[~supported["feature_name"].astype(str).str.endswith("__presence")]
    supported = supported.sort_values(["identified_grid_points", "feature_name"], ascending=[False, True])
    for row in supported.itertuples(index=False):
        low = float(row.support_low)
        high = float(row.support_high)
        if not np.isfinite(low) or not np.isfinite(high):
            continue
        records.append(
            ProposalEvidence(
                feature_name=str(row.feature_name),
                role=str(row.role),
                direction="uncertain",
                range_low=min(low, high),
                range_high=max(low, high),
                weight=max(float(row.identified_grid_points), 1.0),
                evidence_status="response_only",
            )
        )
    return tuple(records)


def _set_composition_value(
    values: pd.Series,
    feature: str,
    desired: float,
    composition_features: tuple[str, ...],
    rule: TreatmentRule,
    total: float,
) -> pd.Series:
    result = values.copy()
    desired = float(np.clip(desired, 0.0, total))
    reference = rule.reference_component
    if reference and reference in result and reference != feature:
        delta = desired - float(result[feature])
        result[feature] = desired
        result[reference] = max(float(result[reference]) - delta, 0.0)
    else:
        others = [name for name in composition_features if name != feature]
        other_sum = float(result[others].clip(lower=0.0).sum()) if others else 0.0
        result[feature] = desired
        remainder = max(total - desired, 0.0)
        if others:
            if other_sum > 0:
                result.loc[others] = result.loc[others].clip(lower=0.0) * remainder / other_sum
            else:
                result.loc[others] = remainder / len(others)
    current = float(result[list(composition_features)].clip(lower=0.0).sum())
    if current > 0:
        result.loc[list(composition_features)] = (
            result.loc[list(composition_features)].clip(lower=0.0) * total / current
        )
    return result


def _evidence_value(
    evidence: ProposalEvidence,
    stratum: str,
    rng: np.random.Generator,
) -> float:
    low, high = evidence.range_low, evidence.range_high
    if np.isclose(low, high):
        return low
    if stratum == "robust":
        fraction = rng.uniform(0.40, 0.60)
    elif stratum == "mechanism":
        fraction = rng.uniform(0.20, 0.80)
    elif evidence.direction == "low":
        fraction = rng.uniform(0.00, 0.10)
    else:
        fraction = rng.uniform(0.90, 1.00)
    return float(low + fraction * (high - low))


def _close_bounded_composition(
    values: pd.Series,
    *,
    composition_features: tuple[str, ...],
    lower: pd.Series,
    upper: pd.Series,
    total: float,
    reference_component: str | None,
) -> pd.Series:
    """Project one composition onto its observed bounded simplex deterministically."""

    result = values.copy()
    names = list(composition_features)
    lower_values = lower.loc[names].to_numpy(dtype=float)
    upper_values = upper.loc[names].to_numpy(dtype=float)
    if total < float(lower_values.sum()) - 1e-10 or total > float(upper_values.sum()) + 1e-10:
        raise ValueError("composition closure total is infeasible under observed feature bounds")
    closed = np.clip(result.loc[names].to_numpy(dtype=float), lower_values, upper_values)
    delta = float(total - closed.sum())
    if reference_component in composition_features and not np.isclose(delta, 0.0, atol=1e-12):
        reference_index = names.index(str(reference_component))
        if delta > 0:
            adjustment = min(delta, upper_values[reference_index] - closed[reference_index])
        else:
            adjustment = max(delta, lower_values[reference_index] - closed[reference_index])
        closed[reference_index] += adjustment
        delta -= adjustment
    if not np.isclose(delta, 0.0, atol=1e-12):
        capacity = upper_values - closed if delta > 0 else closed - lower_values
        available = float(capacity.sum())
        if available <= 0 or abs(delta) > available + 1e-10:
            raise ValueError("composition cannot be closed without exceeding observed bounds")
        closed += np.sign(delta) * capacity * (abs(delta) / available)
    if not np.isclose(float(closed.sum()), total, atol=1e-10, rtol=0.0):
        raise RuntimeError("bounded composition closure did not reach the configured total")
    result.loc[names] = closed
    return result


def resolve_coupled_process_groups(
    feature_order: tuple[str, ...],
    rules: dict[str, TreatmentRule],
    explicit_groups: tuple[tuple[str, ...], ...],
) -> tuple[tuple[str, ...], ...]:
    """Merge configured joint treatments and shared-presence fields into components."""

    parent = {name: name for name in feature_order}

    def find(name: str) -> str:
        while parent[name] != name:
            parent[name] = parent[parent[name]]
            name = parent[name]
        return name

    def union(left: str, right: str) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    for group in explicit_groups:
        members = [name for name in group if name in parent]
        for member in members[1:]:
            union(members[0], member)
    by_presence: dict[str, list[str]] = {}
    for name in feature_order:
        group = rules[name].shared_presence_group
        if group:
            by_presence.setdefault(str(group), []).append(name)
    for members in by_presence.values():
        for member in members[1:]:
            union(members[0], member)
    components: dict[str, list[str]] = {}
    for name in feature_order:
        components.setdefault(find(name), []).append(name)
    return tuple(tuple(names) for names in components.values() if len(names) > 1)


def _nearest_activation_matched_donor(
    *,
    numeric: pd.DataFrame,
    sample_ids: pd.Series,
    eligible_indices: np.ndarray,
    group: tuple[str, ...],
    seed_feature: str,
    desired: float,
    rules: dict[str, TreatmentRule],
) -> int:
    """Choose one deterministic observed group tuple nearest the requested seed value."""

    seed_rule = rules[seed_feature]
    desired_active = desired > seed_rule.threshold
    zero_inflated = tuple(name for name in group if rules[name].type == "zero_inflated")
    if zero_inflated:
        activation_match = np.ones(len(numeric), dtype=bool)
        for name in zero_inflated:
            activation_match &= (
                numeric[name].to_numpy(dtype=float) > rules[name].threshold
            ) == desired_active
    else:
        activation_match = (
            numeric[seed_feature].to_numpy(dtype=float) > seed_rule.threshold
        ) == desired_active
    candidates = np.asarray(eligible_indices, dtype=int)
    candidates = candidates[activation_match[candidates]]
    if not len(candidates):
        state = "active" if desired_active else "inactive"
        raise ValueError(
            f"coupled process group {group!r} has no observed {state} donor tuple "
            f"for evidence seed {seed_feature!r}"
        )
    seed_values = numeric[seed_feature].to_numpy(dtype=float)
    return min(
        map(int, candidates),
        key=lambda index: (
            abs(float(seed_values[index]) - desired),
            str(sample_ids.iloc[index]),
            index,
        ),
    )


def generate_proposal_pool(
    *,
    task_id: str,
    observed: pd.DataFrame,
    target: pd.Series,
    sample_ids: pd.Series,
    feature_order: tuple[str, ...],
    roles: dict[str, str],
    rules: dict[str, TreatmentRule],
    evidence: tuple[ProposalEvidence, ...],
    surrogate: SurrogateBundle,
    spec: CandidateGenerationSpec,
    objective: str,
    coupled_process_groups: tuple[tuple[str, ...], ...] = (),
) -> pd.DataFrame:
    """Generate novel recombinations and attach full-vector surrogate predictions."""

    missing = sorted(set(feature_order).difference(observed.columns))
    if missing:
        raise KeyError(f"observed proposal frame is missing features: {missing}")
    if objective not in {"maximize", "minimize"}:
        raise ValueError("objective must be maximize or minimize")
    frame = observed.loc[:, list(feature_order)].apply(pd.to_numeric, errors="coerce")
    if len(frame) != len(target) or len(frame) != len(sample_ids):
        raise ValueError("proposal inputs must align one-to-one")
    y = np.asarray(target, dtype=float)
    order = np.argsort(y if objective == "maximize" else -y)[::-1]
    elite_n = max(3, int(np.ceil(len(frame) * spec.elite_fraction)))
    elite = order[:elite_n]
    rng = np.random.default_rng(spec.seed + sum(map(ord, task_id)))
    numeric = frame.fillna(frame.median(numeric_only=True)).fillna(0.0)
    lower = numeric.min(axis=0)
    upper = numeric.max(axis=0)
    composition_features = tuple(
        feature for feature in feature_order if roles.get(feature) == "composition"
    )
    composition_total = (
        float(numeric.loc[:, list(composition_features)].sum(axis=1).median())
        if composition_features
        else 0.0
    )
    coupled_groups = resolve_coupled_process_groups(
        feature_order,
        rules,
        coupled_process_groups,
    )
    invalid_groups = [
        group
        for group in coupled_groups
        if any(roles.get(name) != "process" for name in group)
    ]
    if invalid_groups:
        raise ValueError(f"coupled process groups contain non-process features: {invalid_groups!r}")
    coupled_features = {name for group in coupled_groups for name in group}
    complete_group_donors: dict[tuple[str, ...], np.ndarray] = {}
    observed_group_values: dict[tuple[str, ...], np.ndarray] = {}
    for group in coupled_groups:
        raw_values = frame.loc[:, list(group)].to_numpy(dtype=float)
        complete_donors = np.flatnonzero(np.all(np.isfinite(raw_values), axis=1))
        if not len(complete_donors):
            raise ValueError(f"coupled process group {group!r} has no complete observed donor tuple")
        complete_group_donors[group] = complete_donors
        observed_group_values[group] = raw_values[complete_donors]
    reference_components = {
        rules[feature].reference_component
        for feature in composition_features
        if rules[feature].reference_component in composition_features
    }
    if len(reference_components) > 1:
        raise ValueError("proposal generation requires one shared composition reference component")
    reference_component = next(iter(reference_components), None)
    proposals: list[pd.Series] = []
    proposal_metadata: list[dict[str, object]] = []
    strata = spec.strata
    for index in range(spec.pool_size):
        stratum = strata[index % len(strata)]
        left_index = int(rng.choice(elite))
        right_index = int(rng.integers(0, len(numeric)))
        if stratum == "frontier":
            alpha = rng.uniform(0.35, 0.65)
        else:
            alpha = rng.uniform(0.20, 0.80)
        values = numeric.iloc[left_index] * alpha + numeric.iloc[right_index] * (1.0 - alpha)
        coupled_group_donors: dict[str, str] = {}
        # Preserve joint-process and shared-presence semantics by copying each group
        # from one actually observed material record.
        for group in coupled_groups:
            donor = left_index if rng.random() < 0.5 else right_index
            eligible_donors = complete_group_donors[group]
            if not np.any(eligible_donors == donor):
                donor = int(rng.choice(eligible_donors))
            values.loc[list(group)] = numeric.iloc[donor].loc[list(group)]
            donor_id = str(sample_ids.iloc[donor])
            coupled_group_donors.update({name: donor_id for name in group})
        # Preserve on/off semantics for uncoupled zero-inflated variables.
        for feature in feature_order:
            rule = rules[feature]
            if rule.type == "zero_inflated" and feature not in coupled_features:
                donor = left_index if rng.random() < 0.5 else right_index
                values[feature] = numeric.iloc[donor][feature]
        seed_feature = ""
        seed_status = "none"
        if evidence:
            selected = evidence[index % len(evidence)]
            if selected.feature_name in values:
                seed_feature = selected.feature_name
                seed_status = selected.evidence_status
                desired = _evidence_value(selected, stratum, rng)
                rule = rules[selected.feature_name]
                matching_group = next(
                    (
                        group
                        for group in coupled_groups
                        if selected.feature_name in group
                    ),
                    (),
                )
                if matching_group:
                    donor = _nearest_activation_matched_donor(
                        numeric=numeric,
                        sample_ids=sample_ids,
                        eligible_indices=complete_group_donors[matching_group],
                        group=matching_group,
                        seed_feature=selected.feature_name,
                        desired=desired,
                        rules=rules,
                    )
                    values.loc[list(matching_group)] = numeric.iloc[donor].loc[
                        list(matching_group)
                    ]
                    donor_id = str(sample_ids.iloc[donor])
                    coupled_group_donors.update(
                        {name: donor_id for name in matching_group}
                    )
                elif selected.role == "composition" and composition_features:
                    values = _set_composition_value(
                        values,
                        selected.feature_name,
                        desired,
                        composition_features,
                        rule,
                        composition_total,
                    )
                else:
                    values[selected.feature_name] = desired
        values = values.clip(lower=lower, upper=upper)
        if composition_features:
            values = _close_bounded_composition(
                values,
                composition_features=composition_features,
                lower=lower,
                upper=upper,
                total=composition_total,
                reference_component=reference_component,
            )
        for group, observed_values in observed_group_values.items():
            generated = values.loc[list(group)].to_numpy(dtype=float)
            if not np.any(np.all(observed_values == generated, axis=1)):
                raise RuntimeError(
                    f"generated coupled process group {group!r} is not an observed donor tuple"
                )
        proposals.append(values)
        proposal_metadata.append(
            {
                "candidate_id": f"{task_id}-pool-{index + 1:05d}",
                "requested_stratum": stratum,
                "seed_feature": seed_feature,
                "seed_evidence_status": seed_status,
                "anchor_sample_id": str(sample_ids.iloc[left_index]),
                "donor_sample_id": str(sample_ids.iloc[right_index]),
                "coupled_group_donors_json": json.dumps(
                    coupled_group_donors,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                ),
            }
        )
    candidate_features = pd.DataFrame(proposals).reset_index(drop=True)
    prediction = surrogate.predict(candidate_features)
    output = pd.concat([pd.DataFrame(proposal_metadata), candidate_features], axis=1)
    output[f"predicted_{task_id}"] = prediction.mean
    output[f"prediction_low_{task_id}"] = prediction.low
    output[f"prediction_high_{task_id}"] = prediction.high
    output[f"uncertainty_{task_id}"] = prediction.committee_sd + surrogate.residual_radius
    if evidence:
        total_weight = sum(max(item.weight, 0.0) for item in evidence) or 1.0
        scores = np.zeros(len(output), dtype=float)
        for item in evidence:
            if item.feature_name not in output:
                continue
            inside = output[item.feature_name].between(item.range_low, item.range_high).to_numpy()
            scores += inside.astype(float) * max(item.weight, 0.0) / total_weight
        output["mechanism_score"] = scores
    else:
        output["mechanism_score"] = 0.0
    return output
