"""End-to-end, audit-first novel-material candidate design workflow."""

from __future__ import annotations

import json
import os
import platform
import hashlib
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from scipy.spatial import cKDTree

from .artifacts import atomic_csv, atomic_text
from .candidate_design import (
    CandidateDesignConfig,
    FeatureSpec,
    ObjectiveSpec,
    design_novel_candidates,
)
from .config import AnalysisConfig, DatasetSpec, TaskSpec, TreatmentRule, load_config
from .data import (
    load_dataset,
    load_feature_roles,
    resolve_treatment_rule,
    sha256_file,
    task_frame,
)
from .literature_evidence import LiteratureEvidenceCatalog, load_literature_evidence
from .novel_config import NovelDesignConfig
from .novel_proposals import (
    ProposalEvidence,
    generate_proposal_pool,
    proposal_evidence,
    resolve_coupled_process_groups,
)
from .novel_surrogate import (
    SurrogateBundle,
    _splits as _surrogate_splits,
    fit_surrogate_bundle,
    load_surrogate_bundle,
    save_surrogate_bundle,
)

NOVEL_DESIGN_SCHEMA_VERSION = 2
MODEL_FILENAME = "surrogate_bundle.joblib"


@dataclass(frozen=True)
class NovelDesignResult:
    """The two deliberately compact candidate tables and generated artifacts."""

    single_candidates: pd.DataFrame
    pareto_candidates: pd.DataFrame
    generated: tuple[Path, ...]
    models: tuple[Path, ...]


def _expanded_from_compact(frame: pd.DataFrame) -> pd.DataFrame:
    """Strictly restore one report frame from redundant compact audit representations."""

    rows: list[dict[str, Any]] = []
    for _, compact in frame.iterrows():
        candidate_id = str(compact.get("candidate_id", "")).strip()
        if not candidate_id:
            raise ValueError("compact candidate rows require a non-empty candidate_id")
        try:
            schema_version = int(compact["schema_version"])
            feature_order = json.loads(str(compact["feature_order_json"]))
            composition = json.loads(str(compact["composition_json"]))
            process = json.loads(str(compact["process_json"]))
            vector = json.loads(str(compact["complete_vector_json"]))
            predictions = json.loads(str(compact["predictions_json"]))
            task_ids = json.loads(str(compact["task_ids"]))
            model_paths = json.loads(str(compact["model_bundle_paths_json"]))
            coupled_donors = json.loads(str(compact["coupled_group_donors_json"]))
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
            raise ValueError(
                f"candidate {candidate_id} has invalid compact JSON or schema fields"
            ) from error
        if schema_version != NOVEL_DESIGN_SCHEMA_VERSION:
            raise ValueError(
                f"candidate {candidate_id} uses unsupported compact schema {schema_version}"
            )
        if (
            not isinstance(feature_order, list)
            or not feature_order
            or any(not isinstance(name, str) or not name.strip() for name in feature_order)
            or len(feature_order) != len(set(feature_order))
        ):
            raise ValueError(f"candidate {candidate_id} has invalid feature_order_json")
        if not all(isinstance(item, dict) for item in (composition, process, vector)):
            raise ValueError(f"candidate {candidate_id} vector JSON fields must be mappings")
        if set(composition).intersection(process):
            raise ValueError(f"candidate {candidate_id} composition/process fields overlap")
        if set(composition).union(process) != set(feature_order) or set(vector) != set(
            feature_order
        ):
            raise ValueError(f"candidate {candidate_id} vector JSON fields are inconsistent")
        normalized_vector: dict[str, float] = {}
        for name in feature_order:
            try:
                complete_value = float(vector[name])
                partition_value = float(
                    composition[name] if name in composition else process[name]
                )
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"candidate {candidate_id} feature {name!r} is not numeric"
                ) from error
            if not np.isfinite(complete_value) or not np.isclose(
                complete_value, partition_value, atol=1e-12, rtol=1e-12
            ):
                raise ValueError(
                    f"candidate {candidate_id} feature {name!r} disagrees across JSON fields"
                )
            if name in composition and complete_value < 0:
                raise ValueError(
                    f"candidate {candidate_id} has a negative composition feature {name!r}"
                )
            normalized_vector[name] = complete_value
        if (
            not isinstance(task_ids, list)
            or not task_ids
            or any(not isinstance(task_id, str) or not task_id.strip() for task_id in task_ids)
            or len(task_ids) != len(set(task_ids))
        ):
            raise ValueError(f"candidate {candidate_id} has invalid task_ids")
        if not isinstance(predictions, list) or len(predictions) != len(task_ids):
            raise ValueError(f"candidate {candidate_id} prediction coverage is inconsistent")
        normalized_predictions: list[dict[str, Any]] = []
        for prediction in predictions:
            if not isinstance(prediction, dict):
                raise ValueError(f"candidate {candidate_id} prediction entries must be mappings")
            try:
                task_id = str(prediction["task_id"])
                mean = float(prediction["prediction"])
                low = float(prediction["interval_low"])
                high = float(prediction["interval_high"])
                uncertainty = float(prediction["uncertainty"])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(
                    f"candidate {candidate_id} has an invalid prediction entry"
                ) from error
            if not all(np.isfinite(value) for value in (mean, low, high, uncertainty)):
                raise ValueError(f"candidate {candidate_id} predictions must be finite")
            if low > mean or mean > high or uncertainty < 0:
                raise ValueError(f"candidate {candidate_id} has an invalid prediction interval")
            normalized_predictions.append({**prediction, "task_id": task_id})
        if [item["task_id"] for item in normalized_predictions] != task_ids:
            raise ValueError(f"candidate {candidate_id} task and prediction order disagree")
        if (
            not isinstance(model_paths, list)
            or len(model_paths) != len(task_ids)
            or len(model_paths) != len(set(model_paths))
            or any(not isinstance(path, str) or not path.strip() for path in model_paths)
        ):
            raise ValueError(f"candidate {candidate_id} model path coverage is inconsistent")
        if not isinstance(coupled_donors, dict) or any(
            not isinstance(name, str)
            or not name.strip()
            or not isinstance(sample_id, str)
            or not sample_id.strip()
            for name, sample_id in coupled_donors.items()
        ):
            raise ValueError(f"candidate {candidate_id} coupled donor audit is invalid")
        try:
            novelty_distance = float(compact["novelty_distance"])
            near_threshold = float(compact["near_duplicate_threshold"])
            retained_q99 = float(compact["retained_novelty_q99"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"candidate {candidate_id} novelty audit is invalid") from error
        if (
            not all(np.isfinite(value) for value in (novelty_distance, near_threshold, retained_q99))
            or near_threshold < 0
            or novelty_distance <= near_threshold
        ):
            raise ValueError(f"candidate {candidate_id} fails the retained novelty gate")
        if not str(compact.get("nearest_observed_sample_id", "")).strip() or not str(
            compact.get("nearest_observed_task_id", "")
        ).strip():
            raise ValueError(f"candidate {candidate_id} lacks nearest-row provenance")
        row = dict(compact)
        row.update(normalized_vector)
        for prediction in normalized_predictions:
            task_id = str(prediction["task_id"])
            row[f"predicted_{task_id}"] = float(prediction["prediction"])
            row[f"prediction_low_{task_id}"] = float(prediction["interval_low"])
            row[f"prediction_high_{task_id}"] = float(prediction["interval_high"])
            row[f"uncertainty_{task_id}"] = float(prediction["uncertainty"])
        rows.append(row)
    return pd.DataFrame(rows)


@dataclass
class _TaskContext:
    dataset: DatasetSpec
    task: TaskSpec
    roles: dict[str, str]
    feature_order: tuple[str, ...]
    task_data: pd.DataFrame
    completed_features: pd.DataFrame
    rules: dict[str, TreatmentRule]
    coupled_process_groups: tuple[tuple[str, ...], ...]
    feature_specs: tuple[FeatureSpec, ...]
    closure_total: float
    wax_summary: pd.DataFrame
    response_summary: pd.DataFrame
    evidence: tuple[ProposalEvidence, ...]
    surrogate: SurrogateBundle


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _atomic_json(path: Path, value: object) -> None:
    def default(item: object) -> str:
        if isinstance(item, date):
            return item.isoformat()
        raise TypeError(f"object of type {type(item).__name__} is not JSON serializable")

    atomic_text(
        path,
        json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            default=default,
        )
        + "\n",
    )


def _portable_path(path: Path, root: Path) -> str:
    return Path(os.path.relpath(path.resolve(), root.resolve())).as_posix()


def _unit(name: str, role: str) -> str:
    if "(wt%)" in name:
        return "wt%"
    if "(at%)" in name:
        return "at%"
    if "(" in name and name.endswith(")"):
        return name.rsplit("(", 1)[1][:-1]
    return "fraction" if role == "composition" else "feature unit"


def _completed(frame: pd.DataFrame, feature_order: tuple[str, ...]) -> pd.DataFrame:
    numeric = frame.loc[:, list(feature_order)].apply(pd.to_numeric, errors="coerce")
    medians = numeric.median(axis=0, numeric_only=True)
    result = numeric.fillna(medians).fillna(0.0)
    if not np.isfinite(result.to_numpy(dtype=float)).all():
        raise ValueError("completed candidate-design features must be finite")
    return result


def _feature_specs(
    completed: pd.DataFrame,
    feature_order: tuple[str, ...],
    roles: dict[str, str],
    rules: dict[str, TreatmentRule],
) -> tuple[FeatureSpec, ...]:
    specs: list[FeatureSpec] = []
    for name in feature_order:
        rule = rules[name]
        role = roles[name]
        strategy = rule.replacement_strategy if role == "composition" else "none"
        specs.append(
            FeatureSpec(
                name=name,
                role=role,
                unit=_unit(name, role),
                lower=float(completed[name].min()),
                upper=float(completed[name].max()),
                reference_component=(
                    rule.reference_component if strategy == "reference_component" else None
                ),
                replacement_strategy=strategy,
            )
        )
    return tuple(specs)


def _closure_total(
    completed: pd.DataFrame, feature_order: tuple[str, ...], roles: dict[str, str]
) -> float:
    composition = [name for name in feature_order if roles[name] == "composition"]
    if not composition:
        return 100.0
    total = float(completed.loc[:, composition].sum(axis=1).median())
    if not np.isfinite(total) or total <= 0:
        raise ValueError("composition closure total must be finite and positive")
    return total


def _model_settings(config: NovelDesignConfig) -> str:
    settings = asdict(config.surrogate)
    settings["tuning_table"] = _portable_path(config.surrogate.tuning_table, config.project_root)
    return _json(settings)


def _load_or_fit_surrogate(
    *,
    novel_config: NovelDesignConfig,
    dataset: DatasetSpec,
    task: TaskSpec,
    task_data: pd.DataFrame,
    feature_order: tuple[str, ...],
    allow_fit: bool = True,
) -> tuple[SurrogateBundle, Path]:
    path = novel_config.model_root / task.task_id / MODEL_FILENAME
    expected_metadata = {
        "dataset_id": dataset.dataset_id,
        "dataset_sha256": sha256_file(dataset.path),
        "tuning_sha256": sha256_file(novel_config.surrogate.tuning_table),
        "surrogate_settings": _model_settings(novel_config),
    }
    if path.is_file():
        try:
            existing = load_surrogate_bundle(path)
        except (OSError, ValueError, TypeError):
            existing = None
        if (
            existing is not None
            and existing.task_id == task.task_id
            and existing.target_column == task.target_column
            and existing.objective == task.objective
            and existing.feature_order == feature_order
            and all(existing.metadata.get(key) == value for key, value in expected_metadata.items())
        ):
            return existing, path
    if not allow_fit:
        raise RuntimeError(
            f"retained report mode requires the exact existing surrogate bundle: {path}"
        )
    groups = task_data["__source_id__"] if task_data["__source_id__"].ne("").all() else None
    bundle = fit_surrogate_bundle(
        task_id=task.task_id,
        target_column=task.target_column,
        objective=task.objective,
        features=task_data.loc[:, list(feature_order)],
        target=task_data[task.target_column],
        groups=groups,
        spec=novel_config.surrogate,
        metadata=expected_metadata,
    )
    save_surrogate_bundle(bundle, path)
    return bundle, path


def _core_tables(
    analysis_config: AnalysisConfig, dataset: DatasetSpec, task: TaskSpec
) -> tuple[pd.DataFrame, pd.DataFrame]:
    root = analysis_config.output_root / dataset.dataset_id / "source_data" / task.task_id
    wax_path = root / "wax_persistence_summary.csv"
    response_path = root / "causal_effect_summary.csv"
    if not wax_path.is_file() or not response_path.is_file():
        raise FileNotFoundError(
            f"retained WaX core tables are required before candidate design: {root}"
        )
    return pd.read_csv(wax_path), pd.read_csv(response_path)


def _build_contexts(
    novel_config: NovelDesignConfig,
    analysis_config: AnalysisConfig,
    *,
    allow_model_fit: bool = True,
) -> tuple[dict[str, _TaskContext], tuple[Path, ...]]:
    contexts: dict[str, _TaskContext] = {}
    model_paths: list[Path] = []
    for dataset in analysis_config.datasets:
        raw = load_dataset(dataset)
        for task in dataset.tasks:
            roles = load_feature_roles(analysis_config.discovery, task.task_id)
            current = task_frame(raw, task, roles)
            feature_order = tuple(name for name in roles if name in current.columns)
            if dataset.dataset_id in novel_config.composition_only_datasets:
                feature_order = tuple(name for name in feature_order if roles[name] == "composition")
            if not feature_order:
                raise ValueError(f"task {task.task_id} has no configured candidate-design features")
            rules = {
                name: resolve_treatment_rule(dataset, name, roles[name]) for name in feature_order
            }
            complete = _completed(current, feature_order)
            wax_summary, response_summary = _core_tables(analysis_config, dataset, task)
            surrogate, model_path = _load_or_fit_surrogate(
                novel_config=novel_config,
                dataset=dataset,
                task=task,
                task_data=current,
                feature_order=feature_order,
                allow_fit=allow_model_fit,
            )
            contexts[task.task_id] = _TaskContext(
                dataset=dataset,
                task=task,
                roles={name: roles[name] for name in feature_order},
                feature_order=feature_order,
                task_data=current,
                completed_features=complete,
                rules=rules,
                coupled_process_groups=resolve_coupled_process_groups(
                    feature_order,
                    rules,
                    tuple(tuple(group) for group in dataset.joint_treatments),
                ),
                feature_specs=_feature_specs(complete, feature_order, roles, rules),
                closure_total=_closure_total(complete, feature_order, roles),
                wax_summary=wax_summary,
                response_summary=response_summary,
                evidence=proposal_evidence(wax_summary, response_summary),
                surrogate=surrogate,
            )
            model_paths.append(model_path)
    return contexts, tuple(model_paths)


def _proposal_pool(context: _TaskContext, novel_config: NovelDesignConfig) -> pd.DataFrame:
    return generate_proposal_pool(
        task_id=context.task.task_id,
        observed=context.completed_features,
        target=context.task_data[context.task.target_column],
        sample_ids=context.task_data["__sample_id__"],
        feature_order=context.feature_order,
        roles=context.roles,
        rules=context.rules,
        evidence=context.evidence,
        surrogate=context.surrogate,
        spec=novel_config.generation,
        objective=context.task.objective,
        coupled_process_groups=context.coupled_process_groups,
    )


def _objective(context: _TaskContext) -> ObjectiveSpec:
    task_id = context.task.task_id
    return ObjectiveSpec(
        task_id=task_id,
        direction=context.task.objective,
        prediction_column=f"predicted_{task_id}",
        uncertainty_column=f"uncertainty_{task_id}",
    )


def _combined_observed(contexts: tuple[_TaskContext, ...]) -> pd.DataFrame:
    first = contexts[0]
    if any(set(context.feature_order) != set(first.feature_order) for context in contexts[1:]):
        raise ValueError("paired candidate contexts require identical feature sets")
    if any(
        context.roles[name] != first.roles[name]
        for context in contexts[1:]
        for name in first.feature_order
    ):
        raise ValueError("paired candidate contexts disagree on feature roles")
    return pd.concat(
        [
            context.completed_features.loc[:, list(first.feature_order)]
            for context in contexts
        ],
        ignore_index=True,
    ).drop_duplicates(ignore_index=True)


def _design_config(
    context: _TaskContext,
    novel_config: NovelDesignConfig,
    *,
    observed: pd.DataFrame | None = None,
) -> CandidateDesignConfig:
    reference = context.completed_features if observed is None else observed
    return CandidateDesignConfig(
        closure_total=context.closure_total,
        closure_tolerance=max(novel_config.generation.exact_tolerance, 1e-8),
        exact_duplicate_tolerance=novel_config.generation.exact_tolerance,
        near_duplicate_distance=_near_duplicate_threshold(
            reference,
            context.feature_order,
            novel_config,
        ),
        uncertainty_penalty=1.0,
        required_candidates=novel_config.generation.candidate_count,
    )


def _robust_scales(values: np.ndarray) -> np.ndarray:
    q25, q75 = np.quantile(values, [0.25, 0.75], axis=0)
    scale = q75 - q25
    span = np.ptp(values, axis=0)
    scale = np.where(scale > 0, scale, span)
    return np.where(scale > 0, scale, 1.0)


def _near_duplicate_threshold(
    observed_frame: pd.DataFrame,
    feature_order: tuple[str, ...],
    novel_config: NovelDesignConfig,
) -> float:
    """Calibrate a conservative cutoff from local observed-sample spacing.

    The first configured novelty quantile is interpreted as the confidence level for
    excluding near matches.  For example, 0.95 uses the fifth percentile of positive
    nearest-neighbour distances, after robust feature scaling.
    """

    observed = observed_frame.loc[:, list(feature_order)].to_numpy(dtype=float)
    exact = novel_config.generation.exact_tolerance
    if len(observed) < 2:
        return exact
    normalized = observed / _robust_scales(observed)
    tree = cKDTree(normalized)
    distances, _ = tree.query(normalized, k=len(normalized))
    rms_distances = np.atleast_2d(distances) / np.sqrt(normalized.shape[1])
    positive: list[float] = []
    for row in rms_distances:
        eligible = row[np.isfinite(row) & (row > exact)]
        if len(eligible):
            positive.append(float(eligible[0]))
    if not positive:
        return exact
    confidence, _ = novel_config.generation.novelty_quantiles
    reference_quantile = 1.0 - confidence
    return max(exact, float(np.quantile(positive, reference_quantile)))


def _nearest_observed_sample(
    row: pd.Series, contexts: tuple[_TaskContext, ...]
) -> tuple[str, str, float, bool]:
    first = contexts[0]
    combined = _combined_observed(contexts)
    scale = _robust_scales(combined.to_numpy(dtype=float))
    candidate = row.loc[list(first.feature_order)].to_numpy(dtype=float)
    nearest: tuple[float, str, str, bool] | None = None
    for context in contexts:
        observed = context.completed_features.loc[:, list(first.feature_order)].to_numpy(
            dtype=float
        )
        distances = np.sqrt(np.mean(np.square((observed - candidate) / scale), axis=1))
        index = int(np.argmin(distances))
        current = (
            float(distances[index]),
            context.task.task_id,
            str(context.task_data.iloc[index]["__sample_id__"]),
            bool(
                context.task_data.iloc[index][list(first.feature_order)].isna().any()
            ),
        )
        if nearest is None or current[:3] < nearest[:3]:
            nearest = current
    if nearest is None:
        raise RuntimeError("candidate design has no historical row for novelty auditing")
    distance, task_id, sample_id, imputed = nearest
    return sample_id, task_id, distance, imputed


def _assign_design_ids(selected: pd.DataFrame, report_id: str) -> pd.DataFrame:
    result = selected.copy().reset_index(drop=True)
    result["proposal_id"] = result["candidate_id"].astype(str)
    result["candidate_id"] = [
        f"{report_id}-{str(role)}-{index + 1:02d}"
        for index, role in enumerate(result["selection_role"])
    ]
    return result


def _prediction_payload(row: pd.Series, contexts: tuple[_TaskContext, ...]) -> list[dict[str, Any]]:
    payload: list[dict[str, Any]] = []
    for context in contexts:
        task_id = context.task.task_id
        payload.append(
            {
                "task_id": task_id,
                "target_column": context.task.target_column,
                "objective": context.task.objective,
                "prediction": float(row[f"predicted_{task_id}"]),
                "interval_low": float(row[f"prediction_low_{task_id}"]),
                "interval_high": float(row[f"prediction_high_{task_id}"]),
                "uncertainty": float(row[f"uncertainty_{task_id}"]),
            }
        )
    return payload


def _compact_rows(
    selected: pd.DataFrame,
    *,
    scope: str,
    report_id: str,
    contexts: tuple[_TaskContext, ...],
    novel_config: NovelDesignConfig,
) -> pd.DataFrame:
    first = contexts[0]
    feature_order = first.feature_order
    composition = [name for name in feature_order if first.roles[name] == "composition"]
    process = [name for name in feature_order if first.roles[name] != "composition"]
    records: list[dict[str, Any]] = []
    for _, row in selected.iterrows():
        vector = {name: float(row[name]) for name in feature_order}
        nearest_sample_id, nearest_task_id, verified_distance, row_imputed = (
            _nearest_observed_sample(row, contexts)
        )
        if not np.isclose(
            verified_distance,
            float(row["novelty_distance"]),
            atol=max(novel_config.generation.exact_tolerance, 1e-12),
            rtol=1e-10,
        ):
            raise ValueError("candidate novelty distance does not match its retained vector")
        records.append(
            {
                "schema_version": NOVEL_DESIGN_SCHEMA_VERSION,
                "design_scope": scope,
                "dataset_id": first.dataset.dataset_id,
                "report_id": report_id,
                "task_ids": _json([context.task.task_id for context in contexts]),
                "candidate_id": str(row["candidate_id"]),
                "proposal_id": str(row["proposal_id"]),
                "selection_role": str(row["selection_role"]),
                "lifecycle_status": novel_config.reporting.lifecycle_label,
                "dataset_novelty_status": "exact_and_near_dataset_matches_rejected",
                "literature_novelty_status": "not_audited",
                "novelty_distance": float(row["novelty_distance"]),
                "near_duplicate_threshold": float(row["near_duplicate_threshold"]),
                "nearest_observed_sample_id": nearest_sample_id,
                "nearest_observed_task_id": nearest_task_id,
                "nearest_completed_row_imputed": row_imputed,
                "retained_novelty_q99": float(row["retained_novelty_q99"]),
                "robust_score": float(row["robust_score"]),
                "mechanism_score": float(row["mechanism_score"]),
                "predictions_json": _json(_prediction_payload(row, contexts)),
                "feature_order_json": _json(list(feature_order)),
                "composition_json": _json({name: vector[name] for name in composition}),
                "process_json": _json({name: vector[name] for name in process}),
                "complete_vector_json": _json(vector),
                "anchor_sample_id": str(row.get("anchor_sample_id", "")),
                "donor_sample_id": str(row.get("donor_sample_id", "")),
                "seed_feature": str(row.get("seed_feature", "")),
                "seed_evidence_status": str(row.get("seed_evidence_status", "")),
                "coupled_group_donors_json": str(
                    row.get("coupled_group_donors_json", "{}")
                ),
                "model_bundle_paths_json": _json(
                    [
                        _portable_path(
                            novel_config.model_root / context.task.task_id / MODEL_FILENAME,
                            novel_config.project_root,
                        )
                        for context in contexts
                    ]
                ),
            }
        )
    return pd.DataFrame(records)


def _single_designs(
    contexts: dict[str, _TaskContext], novel_config: NovelDesignConfig
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    compact: list[pd.DataFrame] = []
    expanded: dict[str, pd.DataFrame] = {}
    for task_id, context in contexts.items():
        pool = _proposal_pool(context, novel_config)
        observed = _combined_observed((context,))
        result = design_novel_candidates(
            observed,
            pool,
            feature_order=context.feature_order,
            feature_specs=context.feature_specs,
            objective_specs=(_objective(context),),
            config=_design_config(context, novel_config, observed=observed),
        )
        if result.status != "ok":
            raise RuntimeError(f"task {task_id} candidate design failed: {result.reason}")
        selected = _assign_design_ids(result.selected, task_id)
        selected["retained_novelty_q99"] = float(
            result.ranking["novelty_distance"].quantile(
                novel_config.generation.novelty_quantiles[1]
            )
        )
        expanded[task_id] = selected
        compact.append(
            _compact_rows(
                selected,
                scope="single_property",
                report_id=task_id,
                contexts=(context,),
                novel_config=novel_config,
            )
        )
    if not compact:
        return pd.DataFrame(), expanded
    return pd.concat(compact, ignore_index=True), expanded


def _combined_mechanism_score(
    proposals: pd.DataFrame, evidence_sets: tuple[tuple[ProposalEvidence, ...], ...]
) -> np.ndarray:
    evidence = tuple(item for group in evidence_sets for item in group)
    total = sum(max(item.weight, 0.0) for item in evidence) or 1.0
    score = np.zeros(len(proposals), dtype=float)
    for item in evidence:
        if item.feature_name in proposals:
            score += (
                proposals[item.feature_name]
                .between(item.range_low, item.range_high)
                .to_numpy(dtype=float)
                * max(item.weight, 0.0)
                / total
            )
    return score


def _pareto_designs(
    contexts: dict[str, _TaskContext], novel_config: NovelDesignConfig
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    compact: list[pd.DataFrame] = []
    expanded: dict[str, pd.DataFrame] = {}
    for pair in novel_config.paired_outcomes:
        first = contexts[pair.first_task]
        second = contexts[pair.second_task]
        if first.dataset.dataset_id != pair.dataset_id or second.dataset.dataset_id != pair.dataset_id:
            raise ValueError(f"paired outcome {pair.report_id} dataset identity mismatch")
        if set(first.feature_order) != set(second.feature_order):
            raise ValueError(
                f"paired outcome {pair.report_id} requires the same complete feature set"
            )
        paired_observed = _combined_observed((first, second))
        pools = [_proposal_pool(first, novel_config), _proposal_pool(second, novel_config)]
        pool = pd.concat(pools, ignore_index=True, sort=False)
        pool["candidate_id"] = [
            f"{pair.report_id}-pool-{index + 1:05d}" for index in range(len(pool))
        ]
        for context in (first, second):
            prediction = context.surrogate.predict(pool)
            task_id = context.task.task_id
            pool[f"predicted_{task_id}"] = prediction.mean
            pool[f"prediction_low_{task_id}"] = prediction.low
            pool[f"prediction_high_{task_id}"] = prediction.high
            pool[f"uncertainty_{task_id}"] = (
                prediction.committee_sd + context.surrogate.residual_radius
            )
        pool["mechanism_score"] = _combined_mechanism_score(
            pool, (first.evidence, second.evidence)
        )
        result = design_novel_candidates(
            paired_observed,
            pool,
            feature_order=first.feature_order,
            feature_specs=first.feature_specs,
            objective_specs=(_objective(first), _objective(second)),
            config=_design_config(first, novel_config, observed=paired_observed),
        )
        if result.status != "ok":
            raise RuntimeError(f"Pareto design {pair.report_id} failed: {result.reason}")
        selected = _assign_design_ids(result.selected, pair.report_id)
        selected["retained_novelty_q99"] = float(
            result.ranking["novelty_distance"].quantile(
                novel_config.generation.novelty_quantiles[1]
            )
        )
        expanded[pair.report_id] = selected
        compact.append(
            _compact_rows(
                selected,
                scope="pareto",
                report_id=pair.report_id,
                contexts=(first, second),
                novel_config=novel_config,
            )
        )
    if not compact:
        return pd.DataFrame(), expanded
    return pd.concat(compact, ignore_index=True), expanded


def _novelty_query(row: pd.Series) -> str:
    composition = json.loads(str(row["composition_json"]))
    ordered = sorted(
        ((name, value) for name, value in composition.items() if abs(float(value)) > 1e-6),
        key=lambda item: (-float(item[1]), item[0]),
    )
    formula = " ".join(f"{name.split('(')[0]} {float(value):.4g}" for name, value in ordered[:8])
    tasks = " ".join(json.loads(str(row["task_ids"])))
    return f'"{formula}" alloy composition tensile {tasks}'


def _process_novelty_query(row: pd.Series) -> str:
    composition_query = _novelty_query(row).split('" alloy composition', 1)[0] + '"'
    process = json.loads(str(row["process_json"]))
    active = sorted(
        ((name, value) for name, value in process.items() if abs(float(value)) > 1e-9),
        key=lambda item: item[0],
    )
    process_text = " ".join(
        f'"{name} {float(value):.4g}"' for name, value in active[:8]
    )
    return f"{composition_query} {process_text} alloy tensile process".strip()


def _novelty_audit(
    path: Path,
    candidates: pd.DataFrame,
    search_evidence: dict[str, Any] | None = None,
) -> dict[str, Any]:
    evidence = search_evidence or {}
    dataset_evidence = evidence.get("datasets", {})
    existing_by_id: dict[str, dict[str, Any]] = {}
    if path.is_file():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            existing = {}
        if isinstance(existing, dict) and isinstance(existing.get("candidates"), list):
            existing_by_id = {
                str(item.get("candidate_id")): item
                for item in existing["candidates"]
                if isinstance(item, dict) and item.get("candidate_id")
            }
    records: list[dict[str, Any]] = []
    for _, row in candidates.iterrows():
        candidate_id = str(row["candidate_id"])
        vector_sha256 = hashlib.sha256(
            str(row["complete_vector_json"]).encode("utf-8")
        ).hexdigest()
        stored = existing_by_id.get(candidate_id, {})
        prior = stored if stored.get("complete_vector_sha256") == vector_sha256 else {}
        family = (
            dataset_evidence.get(str(row["dataset_id"]), {})
            if isinstance(dataset_evidence, dict)
            else {}
        )
        reviewed_prior = prior if prior.get("status") not in {None, "not_audited"} else {}
        records.append(
            {
                "candidate_id": candidate_id,
                "dataset_id": str(row["dataset_id"]),
                "report_id": str(row["report_id"]),
                "complete_vector_sha256": vector_sha256,
                "query": _novelty_query(row),
                "process_query": _process_novelty_query(row),
                "status": str(
                    reviewed_prior.get(
                        "status", family.get("status", evidence.get("status", "not_audited"))
                    )
                ),
                "searched_on": reviewed_prior.get(
                    "searched_on", family.get("searched_on", evidence.get("searched_on"))
                ),
                "providers": list(
                    reviewed_prior.get(
                        "providers", family.get("providers", evidence.get("providers", []))
                    )
                ),
                "exact_matches": list(reviewed_prior.get("exact_matches", [])),
                "near_matches": list(
                    reviewed_prior.get("near_matches", family.get("related_matches", []))
                ),
                "note": str(
                    reviewed_prior.get(
                        "note",
                        family.get(
                            "note",
                            evidence.get(
                                "note",
                                "Dataset novelty was checked numerically; external literature novelty has not yet been audited.",
                            ),
                        ),
                    )
                ),
            }
        )
    payload = {
        "schema_version": NOVEL_DESIGN_SCHEMA_VERSION,
        "scope": (
            "Bounded exact/near-formula search; absence of a retrieved match is not proof that "
            "a material has never been reported."
        ),
        "generated_on": date.today().isoformat(),
        "family_analog_evidence": dataset_evidence,
        "candidates": records,
    }
    _atomic_json(path, payload)
    return payload


def _apply_audit(candidates: pd.DataFrame, audit: dict[str, Any]) -> pd.DataFrame:
    result = candidates.copy()
    if result.empty and "candidate_id" not in result.columns:
        result["literature_novelty_status"] = pd.Series(dtype="string")
        return result
    by_id = {
        str(item["candidate_id"]): item
        for item in audit.get("candidates", [])
        if isinstance(item, dict) and item.get("candidate_id")
    }
    def retained_status(row: pd.Series) -> str:
        entry = by_id.get(str(row["candidate_id"]), {})
        vector_hash = hashlib.sha256(
            str(row["complete_vector_json"]).encode("utf-8")
        ).hexdigest()
        if entry.get("complete_vector_sha256") != vector_hash:
            return "not_audited"
        return str(entry.get("status", "not_audited"))

    result["literature_novelty_status"] = result.apply(retained_status, axis=1)
    return result


def _validate_audit_coverage(candidates: pd.DataFrame, audit: dict[str, Any]) -> None:
    if audit.get("schema_version") != NOVEL_DESIGN_SCHEMA_VERSION:
        raise ValueError("retained novelty audit schema does not match candidate schema")
    records = audit.get("candidates")
    if not isinstance(records, list):
        raise ValueError("retained novelty audit candidates must be a list")
    by_id: dict[str, dict[str, Any]] = {}
    for record in records:
        if not isinstance(record, dict) or not str(record.get("candidate_id", "")).strip():
            raise ValueError("retained novelty audit contains an invalid candidate record")
        candidate_id = str(record["candidate_id"])
        if candidate_id in by_id:
            raise ValueError(f"retained novelty audit repeats candidate {candidate_id}")
        by_id[candidate_id] = record
    expected_ids = set(candidates["candidate_id"].astype(str))
    if set(by_id) != expected_ids:
        raise ValueError("retained novelty audit candidate coverage is incomplete")
    for _, row in candidates.iterrows():
        candidate_id = str(row["candidate_id"])
        expected_hash = hashlib.sha256(
            str(row["complete_vector_json"]).encode("utf-8")
        ).hexdigest()
        record = by_id[candidate_id]
        if record.get("complete_vector_sha256") != expected_hash:
            raise ValueError(f"candidate {candidate_id} has a stale novelty audit signature")
        if str(row.get("literature_novelty_status", "")) != str(record.get("status", "")):
            raise ValueError(f"candidate {candidate_id} literature status disagrees with its audit")


def _bool_value(value: object, *, label: str) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    normalized = str(value).strip().lower()
    if normalized in {"true", "1"}:
        return True
    if normalized in {"false", "0"}:
        return False
    raise ValueError(f"{label} must be a boolean")


def _validate_expanded_candidates(
    frame: pd.DataFrame,
    *,
    scope: str,
    report_id: str,
    contexts: tuple[_TaskContext, ...],
    novel_config: NovelDesignConfig,
) -> None:
    first = contexts[0]
    expected_tasks = [context.task.task_id for context in contexts]
    expected_roles = (
        {"robust", "mechanism", "frontier"}
        if scope == "single_property"
        else {"strength-end", "knee", "ductility-end"}
    )
    if len(frame) != 3 or set(frame["selection_role"].astype(str)) != expected_roles:
        raise ValueError(f"retained report {report_id} must contain its three required roles")
    expected_models = [
        _portable_path(
            novel_config.model_root / task_id / MODEL_FILENAME,
            novel_config.project_root,
        )
        for task_id in expected_tasks
    ]
    combined = _combined_observed(contexts)
    expected_threshold = _near_duplicate_threshold(
        combined,
        first.feature_order,
        novel_config,
    )
    composition_names = {
        name for name in first.feature_order if first.roles[name] == "composition"
    }
    process_names = set(first.feature_order).difference(composition_names)
    specs = {spec.name: spec for spec in first.feature_specs}
    for _, row in frame.iterrows():
        candidate_id = str(row["candidate_id"])
        if (
            str(row["design_scope"]) != scope
            or str(row["report_id"]) != report_id
            or str(row["dataset_id"]) != first.dataset.dataset_id
            or str(row["lifecycle_status"]) != novel_config.reporting.lifecycle_label
        ):
            raise ValueError(f"candidate {candidate_id} report identity is inconsistent")
        if json.loads(str(row["task_ids"])) != expected_tasks:
            raise ValueError(f"candidate {candidate_id} task coverage is inconsistent")
        if json.loads(str(row["feature_order_json"])) != list(first.feature_order):
            raise ValueError(f"candidate {candidate_id} feature order is inconsistent")
        composition = json.loads(str(row["composition_json"]))
        process = json.loads(str(row["process_json"]))
        if set(composition) != composition_names or set(process) != process_names:
            raise ValueError(f"candidate {candidate_id} feature roles are inconsistent")
        if json.loads(str(row["model_bundle_paths_json"])) != expected_models:
            raise ValueError(f"candidate {candidate_id} model lineage is inconsistent")
        for name in first.feature_order:
            value = float(row[name])
            spec = specs[name]
            if value < spec.lower - 1e-10 or value > spec.upper + 1e-10:
                raise ValueError(f"candidate {candidate_id} feature {name!r} is out of bounds")
        if composition_names and not np.isclose(
            sum(float(row[name]) for name in composition_names),
            first.closure_total,
            atol=max(novel_config.generation.exact_tolerance, 1e-8),
            rtol=0.0,
        ):
            raise ValueError(f"candidate {candidate_id} violates composition closure")
        for group in first.coupled_process_groups:
            candidate_tuple = row.loc[list(group)].to_numpy(dtype=float)
            observed_tuples = combined.loc[:, list(group)].to_numpy(dtype=float)
            matches = np.isclose(
                observed_tuples,
                candidate_tuple[None, :],
                atol=1e-8,
                rtol=0.0,
            ).all(axis=1)
            if not bool(matches.any()):
                raise ValueError(
                    f"candidate {candidate_id} uses an unobserved coupled process tuple {group}"
                )
        coupled_donors = json.loads(str(row["coupled_group_donors_json"]))
        expected_coupled_features = {
            name for group in first.coupled_process_groups for name in group
        }
        if set(coupled_donors) != expected_coupled_features:
            raise ValueError(f"candidate {candidate_id} coupled donor coverage is inconsistent")
        for group in first.coupled_process_groups:
            donor_ids = {str(coupled_donors[name]) for name in group}
            if len(donor_ids) != 1:
                raise ValueError(f"candidate {candidate_id} coupled group has mixed donors")
            donor_id = next(iter(donor_ids))
            donor_matches = False
            candidate_tuple = row.loc[list(group)].to_numpy(dtype=float)
            for context in contexts:
                rows = context.task_data[
                    context.task_data["__sample_id__"].astype(str) == donor_id
                ]
                if rows.empty:
                    continue
                raw_tuples = rows.loc[:, list(group)].apply(
                    pd.to_numeric, errors="coerce"
                ).to_numpy(dtype=float)
                donor_matches = donor_matches or bool(
                    np.isfinite(raw_tuples).all(axis=1).any()
                    and np.isclose(
                        raw_tuples,
                        candidate_tuple[None, :],
                        atol=1e-8,
                        rtol=0.0,
                    ).all(axis=1).any()
                )
            if not donor_matches:
                raise ValueError(
                    f"candidate {candidate_id} coupled donor {donor_id!r} is not traceable"
                )
        sample_id, task_id, distance, imputed = _nearest_observed_sample(row, contexts)
        if (
            str(row["nearest_observed_sample_id"]) != sample_id
            or str(row["nearest_observed_task_id"]) != task_id
            or not np.isclose(float(row["novelty_distance"]), distance, atol=1e-12, rtol=1e-10)
            or not np.isclose(
                float(row["near_duplicate_threshold"]),
                expected_threshold,
                atol=1e-12,
                rtol=1e-10,
            )
            or _bool_value(
                row["nearest_completed_row_imputed"],
                label=f"candidate {candidate_id} nearest_completed_row_imputed",
            )
            != imputed
        ):
            raise ValueError(f"candidate {candidate_id} nearest-row novelty audit is inconsistent")
        candidate_frame = pd.DataFrame(
            [{name: float(row[name]) for name in first.feature_order}]
        )
        for context in contexts:
            prediction = context.surrogate.predict(candidate_frame)
            task = context.task.task_id
            expected_values = (
                float(prediction.mean[0]),
                float(prediction.low[0]),
                float(prediction.high[0]),
                float(prediction.committee_sd[0] + context.surrogate.residual_radius),
            )
            retained_values = (
                float(row[f"predicted_{task}"]),
                float(row[f"prediction_low_{task}"]),
                float(row[f"prediction_high_{task}"]),
                float(row[f"uncertainty_{task}"]),
            )
            if not np.allclose(retained_values, expected_values, atol=1e-10, rtol=1e-10):
                raise ValueError(f"candidate {candidate_id} predictions do not match its model")


def _prepare_retained_candidates(
    single: pd.DataFrame,
    pareto: pd.DataFrame,
    *,
    audit: dict[str, Any],
    contexts: dict[str, _TaskContext],
    novel_config: NovelDesignConfig,
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    expected_single = set(contexts)
    expected_pareto = {pair.report_id for pair in novel_config.paired_outcomes}
    if set(single.get("report_id", pd.Series(dtype=str)).astype(str)) != expected_single:
        raise ValueError("retained single-property task coverage is incomplete")
    if set(pareto.get("report_id", pd.Series(dtype=str)).astype(str)) != expected_pareto:
        raise ValueError("retained Pareto report coverage is incomplete")
    combined = pd.concat([single, pareto], ignore_index=True)
    if combined["candidate_id"].astype(str).duplicated().any():
        raise ValueError("retained candidate IDs must be globally unique")
    _validate_audit_coverage(combined, audit)
    expanded_single: dict[str, pd.DataFrame] = {}
    for task_id in contexts:
        current = single[single["report_id"].astype(str) == task_id].reset_index(drop=True)
        expanded = _expanded_from_compact(current)
        _validate_expanded_candidates(
            expanded,
            scope="single_property",
            report_id=task_id,
            contexts=(contexts[task_id],),
            novel_config=novel_config,
        )
        expanded_single[task_id] = expanded
    expanded_pareto: dict[str, pd.DataFrame] = {}
    for pair in novel_config.paired_outcomes:
        current = pareto[pareto["report_id"].astype(str) == pair.report_id].reset_index(
            drop=True
        )
        expanded = _expanded_from_compact(current)
        report_contexts = (contexts[pair.first_task], contexts[pair.second_task])
        _validate_expanded_candidates(
            expanded,
            scope="pareto",
            report_id=pair.report_id,
            contexts=report_contexts,
            novel_config=novel_config,
        )
        expanded_pareto[pair.report_id] = expanded
    return expanded_single, expanded_pareto


def _load_novelty_search_evidence(config: NovelDesignConfig) -> dict[str, Any]:
    if not config.novelty_search_config.is_file():
        return {}
    raw = yaml.safe_load(config.novelty_search_config.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict) or int(raw.get("schema_version", -1)) != 1:
        raise ValueError("novelty search evidence must be a schema-version-1 mapping")
    if not isinstance(raw.get("datasets", {}), dict):
        raise ValueError("novelty search evidence datasets must be a mapping")
    return raw


def refresh_novelty_audit_from_retained(config: NovelDesignConfig) -> Path:
    """Refresh bounded searches, invalidate stale reports, and refresh the manifest."""

    analysis_config = load_config(config.analysis_config)
    model_paths = _verify_output_manifest(
        config,
        analysis_config,
        allowed_scientific_changes=frozenset({"novelty_search_config"}),
    )
    single_path = config.output_root / "single_property_candidates.csv"
    pareto_path = config.output_root / "pareto_candidates.csv"
    for path in (single_path, pareto_path):
        if not path.is_file():
            raise FileNotFoundError(f"retained candidate table is missing: {path}")
    single = pd.read_csv(single_path)
    pareto = pd.read_csv(pareto_path)
    combined = pd.concat([single, pareto], ignore_index=True)
    audit_path = config.output_root / "novelty_audit.json"
    audit = _novelty_audit(
        audit_path, combined, _load_novelty_search_evidence(config)
    )
    atomic_csv(_apply_audit(single, audit), single_path)
    atomic_csv(_apply_audit(pareto, audit), pareto_path)
    _prune_stale_report_files(
        _retained_manifest_report_files(config.output_root),
        (),
    )
    _write_output_manifest(config, analysis_config, model_paths)
    return audit_path


def _literature_payload(catalog: LiteratureEvidenceCatalog) -> dict[str, Any]:
    return asdict(catalog)


def _write_model_manifest(
    config: NovelDesignConfig, contexts: dict[str, _TaskContext], model_paths: tuple[Path, ...]
) -> Path:
    records = []
    for path in model_paths:
        bundle = load_surrogate_bundle(path)
        records.append(
            {
                "task_id": bundle.task_id,
                "path": _portable_path(path, config.project_root),
                "sha256": sha256_file(path),
                "size_bytes": path.stat().st_size,
                "feature_order": list(bundle.feature_order),
                "selected_models": list(bundle.selected_models),
                "seeds": list(bundle.seeds),
                "fit_size": bundle.fit_size,
                "oof_mae": bundle.oof_mae,
                "interval_quantile": bundle.interval_quantile,
            }
        )
    if len(records) != len(contexts):
        raise RuntimeError("model manifest requires exactly one bundle per task")
    path = config.model_root / "manifest.json"
    _atomic_json(
        path,
        {
            "schema_version": NOVEL_DESIGN_SCHEMA_VERSION,
            "models": sorted(records, key=lambda item: item["task_id"]),
        },
    )
    return path


def _resolved_config(config: NovelDesignConfig) -> dict[str, Any]:
    payload = asdict(config)
    for key in (
        "project_root",
        "analysis_config",
        "literature_config",
        "novelty_search_config",
        "output_root",
        "model_root",
    ):
        payload[key] = _portable_path(Path(payload[key]), config.project_root)
    payload["project_root"] = "."
    payload["surrogate"]["tuning_table"] = _portable_path(
        config.surrogate.tuning_table, config.project_root
    )
    return payload


def _readme() -> str:
    return """# Novel candidate design artifacts

This directory contains untested **candidate materials**, not validated optima. Exactly two CSV
tables are retained: the 24 single-property candidates and the 9 robust-Pareto candidates. Complete
composition/process vectors and prediction intervals are serialized in JSON columns. The eight
necessary fitted surrogate bundles are stored separately under the configured model root.

Literature evidence is used only to interpret trends, mechanisms, falsifiers, applicability limits,
and bounded novelty searches. It never enters candidate scoring. No CALPHAD or phase pre-screen was
applied. A candidate can be renamed **best validated material** / **最佳已验证材料** only after the
pre-registered independent experiments and advancement gate pass.
"""


def _overview_link(path: Path, output_root: Path) -> str:
    return Path(os.path.relpath(path.resolve(), output_root.resolve())).as_posix()


_MODEL_LABELS = {
    "sklearn_rf": ("Random Forest", "随机森林"),
    "xgboost": ("XGBoost", "XGBoost"),
    "lightgbm": ("LightGBM", "LightGBM"),
    "catboost": ("CatBoost", "CatBoost"),
    "mlp": ("MLP", "MLP"),
}


def _size_range(values: list[int]) -> str:
    low, high = min(values), max(values)
    return str(low) if low == high else f"{low}–{high}"


def _markdown_cell(value: object) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ").strip()


def _overview_task_rows(
    config: NovelDesignConfig,
    analysis_config: AnalysisConfig,
    model_paths: tuple[Path, ...],
) -> tuple[dict[str, object], ...]:
    bundles = {bundle.task_id: bundle for bundle in map(load_surrogate_bundle, model_paths)}
    expected_tasks = {
        task.task_id for dataset in analysis_config.datasets for task in dataset.tasks
    }
    if set(bundles) != expected_tasks:
        raise ValueError("overview model bundles do not cover the configured tasks exactly")

    rows: list[dict[str, object]] = []
    for dataset in analysis_config.datasets:
        raw = load_dataset(dataset)
        for task in dataset.tasks:
            bundle = bundles[task.task_id]
            feature_roles = {name: "composition" for name in bundle.feature_order}
            current = task_frame(raw, task, feature_roles)
            if len(current) != bundle.fit_size:
                raise ValueError(
                    f"overview fit size disagrees with retained model for {task.task_id}"
                )
            groups = (
                current["__source_id__"]
                if current["__source_id__"].ne("").all()
                else None
            )
            pairs, split_metadata = _surrogate_splits(
                current.loc[:, list(bundle.feature_order)],
                groups,
                config.surrogate.folds,
            )
            retained_split = bundle.metadata.get("validation_split")
            if retained_split != split_metadata:
                raise ValueError(
                    f"overview split metadata disagrees with retained model for {task.task_id}"
                )
            group_count = int(split_metadata["group_count"])
            if split_metadata["strategy"] == "group_kfold":
                split_en = (
                    f"GroupKFold by {dataset.source_column} ({group_count} source groups)"
                )
                split_zh = f"按 {group_count} 个 {dataset.source_column} 来源分组"
            else:
                split_en = "Row-wise shuffled KFold (seed 314159)"
                split_zh = "行级打乱 KFold（随机种子 314159）"
            model_labels = [
                _MODEL_LABELS.get(name, (name, name)) for name in bundle.selected_models
            ]
            rows.append(
                {
                    "task": task.label,
                    "raw_size": len(raw),
                    "fit_size": bundle.fit_size,
                    "feature_count": len(bundle.feature_order),
                    "train_range": _size_range([len(train) for train, _ in pairs]),
                    "validation_range": _size_range(
                        [len(validation) for _, validation in pairs]
                    ),
                    "split_en": split_en,
                    "split_zh": split_zh,
                    "models_en": ", ".join(label[0] for label in model_labels),
                    "models_zh": "、".join(label[1] for label in model_labels),
                }
            )
    return tuple(rows)


def _model_overview_documents(
    config: NovelDesignConfig,
    analysis_config: AnalysisConfig,
    model_paths: tuple[Path, ...],
) -> dict[str, str]:
    """Render bilingual model-training and prediction provenance notes."""

    task_rows = _overview_task_rows(config, analysis_config, model_paths)
    task_count = len(task_rows)
    single_count = task_count * config.generation.candidate_count
    pareto_count = len(config.paired_outcomes) * config.generation.candidate_count
    committee_size = config.surrogate.select_top * len(config.surrogate.seeds)
    elite_percent = 100.0 * config.generation.elite_fraction
    interval_percent = 100.0 * config.surrogate.interval_quantile
    near_percent = 100.0 * (1.0 - config.generation.novelty_quantiles[0])
    paired_pool_size = 2 * config.generation.pool_size
    configured_models_en = ", ".join(
        _MODEL_LABELS.get(name, (name, name))[0] for name in config.surrogate.model_names
    )
    configured_models_zh = "、".join(
        _MODEL_LABELS.get(name, (name, name))[1] for name in config.surrogate.model_names
    )
    final_seeds = ", ".join(str(seed) for seed in config.surrogate.seeds)
    analysis_link = _overview_link(config.analysis_config, config.output_root)
    tuning_link = _overview_link(config.surrogate.tuning_table, config.output_root)
    model_manifest_link = _overview_link(
        config.model_root / "manifest.json", config.output_root
    )
    surrogate_code_link = _overview_link(
        config.project_root / "src/wax_causal_discovery/novel_surrogate.py",
        config.output_root,
    )
    proposal_code_link = _overview_link(
        config.project_root / "src/wax_causal_discovery/novel_proposals.py",
        config.output_root,
    )
    selection_code_link = _overview_link(
        config.project_root / "src/wax_causal_discovery/candidate_design.py",
        config.output_root,
    )
    workflow_code_link = _overview_link(
        config.project_root / "src/wax_causal_discovery/novel_workflow.py",
        config.output_root,
    )
    english_rows = "\n".join(
        "| {task} | {fit_size} rows, {feature_count} features | "
        "{train_range} / {validation_range} | {split_en} | {models_en} |".format(
            **{key: _markdown_cell(value) for key, value in row.items()}
        )
        for row in task_rows
    )
    chinese_rows = "\n".join(
        "| {task} | {fit_size} 行，{feature_count} 特征 | "
        "{train_range} / {validation_range} | {split_zh} | {models_zh} |".format(
            **{key: _markdown_cell(value) for key, value in row.items()}
        )
        for row in task_rows
    )
    if all(row["raw_size"] == row["fit_size"] for row in task_rows):
        data_scope_english = (
            "Every configured target row is usable in the retained run, so each final fit size "
            "equals the corresponding source CSV row count."
        )
        data_scope_chinese = (
            f"当前保留运行中，{task_count} 个任务的目标行均可用，因此最终拟合行数等于相应"
            "源 CSV 的总行数。"
        )
    else:
        data_scope_english = (
            "Rows with missing or non-finite target values are excluded task by task before "
            "the reported final fit sizes are determined."
        )
        data_scope_chinese = (
            "各任务会先排除目标值缺失或非有限的行，再确定表中报告的最终拟合行数。"
        )
    if config.paired_outcomes:
        pareto_english = (
            f"For strength-ductility analysis, the two task-specific pools are combined into "
            f"{paired_pool_size} complete vectors. Both properties are predicted for every same "
            "vector, robust utilities are used to form the Pareto set, and the workflow retains "
            "the strength endpoint, a standardized balance knee, and the ductility endpoint."
        )
        pareto_chinese = (
            f"强度—延性分析将两个单任务的候选池合并为 {paired_pool_size} 个完整向量，对同一个"
            "向量同时预测两个性能，用不确定性惩罚后的效用构建 Pareto 集合，再选择强度端、"
            "标准化折中膝点和延性端。"
        )
    else:
        pareto_english = "No paired-outcome candidate design is configured for this run."
        pareto_chinese = "本次运行没有配置成对性能候选设计。"

    english = f"""# How the recommended material candidates were generated

> These outputs are untested candidate materials, not experimentally validated optima.

## Generation chain

```text
Raw material data
  → stable WaX intervals / modeled-response intervals
  → full-vector surrogate committee
  → {config.generation.pool_size} constrained proposals per task
  → composition closure, process-tuple, and duplicate screening
  → predicted value minus uncertainty ranking
  → robust / mechanism / frontier candidates
```

## How candidate materials are obtained

### 1. Extract design evidence

The workflow first uses features that satisfy both `stable_wax_candidate` and
`intervention_eligible`, together with their retained intervals. If a task has no such stable WaX
feature, it falls back to supported modeled-response intervals. A WaX interval describes a persistent
distribution shift toward the high-performance group; it is not a causal optimum.

### 2. Generate complete material vectors

Each single-property task generates {config.generation.pool_size} proposals with fixed seed
{config.generation.seed}. For every proposal, one anchor is drawn from the top
{elite_percent:.0f}% of historical target values and a second donor is drawn from the complete
historical data. Their full feature vectors are interpolated, then selected WaX or response features
are moved into the evidence interval. Compositions are nonnegative, closed to the observed total
(approximately 100% for percentage compositions), and restricted to observed single-feature bounds.
Coupled temperature-time or shared-presence process fields are copied as a complete tuple from one
traceable observed donor rather than assembled independently.

### 3. Exclude existing and near-existing materials

Candidate-to-history distances are RMS distances after IQR-based robust feature scaling. Exact
duplicates and candidates within the calibrated near-duplicate threshold are rejected; with the
current confidence setting, that threshold is the {near_percent:.0f}th percentile of positive
historical nearest-neighbor distances. Near-duplicate proposals are also removed from the candidate
pool itself.

### 4. Score and select candidates

For the current maximize objectives, conservative utility is the predicted property minus prediction
uncertainty. Each single-property task retains three candidates: `robust` has the highest conservative
utility; `mechanism` has the strongest WaX/response-interval alignment among the remaining candidates,
with conservative utility used as a tie-breaker; and `frontier` is farthest from the historical data
after the preceding gates. The latter two therefore need not have the highest predicted property.

{pareto_english} The current output contains {single_count} single-property candidates
({task_count} tasks × {config.generation.candidate_count}) and
{pareto_count} paired-Pareto candidates ({len(config.paired_outcomes)} material systems ×
{config.generation.candidate_count}). Literature and patent searches do not enter numerical scoring;
they are used only afterward for mechanism interpretation and bounded novelty checking. No CALPHAD
or phase-stability prescreen was applied.

## What are the training and test sets?

The final candidate surrogate has no fixed independent test set. Each task first uses
{config.surrogate.folds}-fold out-of-fold internal validation, so every eligible sample is validated
once and used for training in the other folds. After error calibration, the final committee is refit
on every usable row for that task.

| Task | Final full-data fit | Per-fold train / validation | Split rule | Final model families |
| --- | ---: | ---: | --- | --- |
{english_rows}

Dataset paths and target columns are defined in the task specification. {data_scope_english} Missing
feature values are imputed using the training-fold median. Source-grouped validation
forbids one publication or source from appearing in both portions of the same fold; tasks without a
source column use shuffled row-wise KFold with `random_state=314159`.

## How the models are trained

### 1. Model-family and hyperparameter selection

The search considers {configured_models_en}. Selection uses the mean `best_cv_mae` from the retained
LOCO-T0 three-fold tuning records. Each task keeps the best {config.surrogate.select_top} families and
uses the most frequently selected best parameter set across LOCO rows, breaking ties by MAE.

### 2. Five-fold out-of-fold calibration

Within each fold, the workflow fits only on the training portion:

- median imputation;
- removal of constant or near-constant features;
- standardization;
- one estimator from each selected model family.

The family predictions are averaged for the held-out fold. Across all folds, the workflow records the
OOF MAE and uses the {interval_percent:.0f}th percentile of absolute OOF error as the base residual
radius.

### 3. Final fit and candidate prediction

After calibration, preprocessing and all models are refit on the full usable data. Each task uses
{config.surrogate.select_top} model families × {len(config.surrogate.seeds)} seeds
({final_seeds}) = {committee_size} fitted models. Candidate prediction is the mean of these
{committee_size} outputs. The reported interval is centered on that mean, with a half-width equal to
the OOF residual radius plus the committee standard deviation.

These are internally calibrated model intervals, not independent experimental confidence intervals.
Where OOF errors or intervals are wide, candidate ranks should be interpreted as experimental
priorities rather than performance guarantees. Independent material batches and measurements are
required before a candidate can be called a validated material.

## Reproduction anchors

- [Dataset and task specification]({analysis_link})
- [Resolved design configuration](resolved_config.yaml)
- [Model tuning table]({tuning_link})
- [Fitted-model manifest]({model_manifest_link})
- [Single-property candidates](single_property_candidates.csv)
- [Paired-Pareto candidates](pareto_candidates.csv)
- [Surrogate training code]({surrogate_code_link})
- [Proposal generation code]({proposal_code_link})
- [Candidate selection code]({selection_code_link})
- [End-to-end workflow code]({workflow_code_link})
"""

    chinese = f"""# 推荐材料候选是如何生成的

> 本目录保存的是未经实验验证的候选材料，不是已验证最优材料。

## 生成链路

```text
原始材料数据
  → WaX 稳定区间 / 建模响应区间
  → 全向量代理模型委员会
  → 每个任务生成 {config.generation.pool_size} 个受约束候选
  → 成分闭合、工艺组合和重复性筛选
  → 预测值减去不确定性排名
  → robust / mechanism / frontier 三类候选
```

## 推荐材料怎么得到

### 1. 提取设计线索

优先使用同时满足 `stable_wax_candidate` 和 `intervention_eligible` 的特征及其保留区间；如果
一个任务没有这种稳定 WaX 特征，才退回到有支持的建模响应区间。WaX 区间表示高性能材料相对
其他材料的持续分布偏移，不等于因果最优值。

### 2. 生成完整材料向量

每个单性能任务以固定随机种子 {config.generation.seed} 生成
{config.generation.pool_size} 个候选。每个候选先从实测目标最高的 {elite_percent:.0f}% 历史
样本中选一个“优良锚点”，再随机选择另一个历史供体，在二者完整特征向量之间插值，并将部分
WaX／响应特征调整到证据区间。成分保持非负，闭合到历史观测总量（百分比成分约为 100%），
所有变量限制在历史观测的单变量范围内。温度—时间或共享存在性等耦合工艺字段必须从一个可
追溯的真实历史样本整组复制，不能独立拼接。

### 3. 排除已有或近似已有材料

候选与历史完整向量先按 IQR 尺度进行稳健归一化，再计算 RMS 距离。完全重复和达到校准近
重复阈值的候选会被排除；按当前置信度设置，该阈值取历史正最近邻距离的第
{near_percent:.0f} 百分位。候选池内部也会再次剔除近重复向量。

### 4. 由代理模型打分

当前任务均为最大化目标，因此保守效用等于预测性能减去预测不确定性。单性能任务最终保留三种
不同用途的候选：`robust` 的保守效用最高；`mechanism` 在剩余候选中最符合 WaX／响应区间，
并以保守效用作为次级判据；`frontier` 在通过前述约束后距离历史材料最远，属于更探索性的
设计。因此，后两种候选不一定拥有最高预测性能。

{pareto_chinese} 当前共有 {single_count} 个单性能候选（{task_count} 个任务 ×
{config.generation.candidate_count}）和 {pareto_count} 个成对 Pareto 候选
（{len(config.paired_outcomes)} 个材料体系 × {config.generation.candidate_count}）。文献和专利
检索不参与数值打分，只在候选生成后用于机制解释和有限范围的新颖性检查；当前没有进行
CALPHAD 或相稳定性预筛。

## 训练集和测试集是什么

最终候选代理模型不存在固定的独立测试集。每个任务先进行 {config.surrogate.folds} 折
out-of-fold 内部验证，每个合格样本恰好验证一次，并在其他折中用于训练；完成误差校准后，再用
该任务全部可用样本训练最终委员会。

| 任务 | 最终全量训练数据 | 每折训练 / 验证 | 划分方式 | 最终模型家族 |
| --- | ---: | ---: | --- | --- |
{chinese_rows}

数据路径和目标列由任务配置定义。{data_scope_chinese}特征缺失值在每个训练折内使用该折训练
数据的中位数填补。具有来源列
的任务采用来源分组交叉验证，同一论文或来源不会同时出现在同一折的训练和验证部分；没有来源
列的任务采用 `random_state=314159` 的五折行级随机划分。

## 模型如何训练

### 1. 模型家族和超参数选择

候选家族包括{configured_models_zh}。选择依据是保留调参表中各 LOCO-T0 三折调参记录的平均
`best_cv_mae`；每个任务取表现最好的 {config.surrogate.select_top} 个家族，并选择跨 LOCO 行
最常出现的最佳参数组合，数量相同时再按 MAE 决定。

### 2. 五折 out-of-fold 校准

每一折都只在训练部分拟合：

- 中位数缺失值填补；
- 删除常数或近常数特征；
- 标准化；
- 每个入选模型家族各训练一个估计器。

各家族预测的平均值作为该验证折预测。汇总全部验证折后，记录 OOF MAE，并将绝对 OOF 误差的
第 {interval_percent:.0f} 百分位作为基础残差半径。

### 3. 全量拟合与候选预测

五折校准结束后，在全部可用样本上重新拟合预处理器和模型。每个任务使用
{config.surrogate.select_top} 个模型家族 × {len(config.surrogate.seeds)} 个随机种子
（{final_seeds}）= {committee_size} 个模型。候选预测取这 {committee_size} 个输出的均值；
报告区间以该均值为中心，半宽等于 OOF 残差校准半径加模型委员会标准差。

这些区间是内部校准的模型区间，不是独立实验置信区间。对于 OOF 误差或预测区间较宽的任务，
候选排名更适合作为实验优先级，而不是性能保证。只有经过独立材料批次和性能测试后，候选才能
称为已验证材料。

## 复现入口

- [数据集与任务规范]({analysis_link})
- [解析后的设计配置](resolved_config.yaml)
- [模型调参表]({tuning_link})
- [拟合模型清单]({model_manifest_link})
- [单性能候选表](single_property_candidates.csv)
- [成对 Pareto 候选表](pareto_candidates.csv)
- [代理模型训练代码]({surrogate_code_link})
- [候选生成代码]({proposal_code_link})
- [候选筛选代码]({selection_code_link})
- [端到端工作流代码]({workflow_code_link})
"""
    return {"en": english, "zh": chinese}


def _write_model_overviews(
    config: NovelDesignConfig,
    analysis_config: AnalysisConfig,
    model_paths: tuple[Path, ...],
) -> tuple[Path, Path]:
    documents = _model_overview_documents(config, analysis_config, model_paths)
    english_path = config.output_root / "model_training_and_prediction_overview_en.md"
    chinese_path = config.output_root / "model_training_and_prediction_overview_zh.md"
    atomic_text(english_path, documents["en"])
    atomic_text(chinese_path, documents["zh"])
    return english_path, chinese_path


def _write_output_manifest(
    config: NovelDesignConfig,
    analysis_config: AnalysisConfig,
    model_paths: tuple[Path, ...],
) -> Path:
    files = []
    for path in sorted(config.output_root.rglob("*")):
        if path.is_file() and path.name != "manifest.json":
            files.append(
                {
                    "path": path.relative_to(config.output_root).as_posix(),
                    "size_bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
    payload = {
        "schema_version": NOVEL_DESIGN_SCHEMA_VERSION,
        "analysis": "wax_causal_discovery_novel_design",
        "lifecycle_status": config.reporting.lifecycle_label,
        "best_validated_material_gate": (
            "May be assigned only after independent experiments meet the preregistered advancement "
            "effect and characterization requirements."
        ),
        "scientific_inputs": _scientific_input_hashes(config, analysis_config),
        "runtime": {"python": platform.python_version(), "platform": platform.platform()},
        "models": [
            {
                "path": _portable_path(path, config.project_root),
                "sha256": sha256_file(path),
            }
            for path in model_paths
        ],
        "files": files,
    }
    path = config.output_root / "manifest.json"
    _atomic_json(path, payload)
    return path


def _scientific_input_hashes(
    config: NovelDesignConfig, analysis_config: AnalysisConfig
) -> dict[str, Any]:
    return {
        "analysis_config": sha256_file(config.analysis_config),
        "literature_config": sha256_file(config.literature_config),
        "novelty_search_config": (
            sha256_file(config.novelty_search_config)
            if config.novelty_search_config.is_file()
            else None
        ),
        "tuning_table": sha256_file(config.surrogate.tuning_table),
        "core_manifest": sha256_file(analysis_config.output_root / "manifest.json"),
        "model_manifest": sha256_file(config.model_root / "manifest.json"),
        "datasets": {
            dataset.dataset_id: sha256_file(dataset.path)
            for dataset in analysis_config.datasets
        },
    }


def _expected_model_paths(
    config: NovelDesignConfig, analysis_config: AnalysisConfig
) -> tuple[Path, ...]:
    return tuple(
        config.model_root / task.task_id / MODEL_FILENAME
        for dataset in analysis_config.datasets
        for task in dataset.tasks
    )


def _verify_output_manifest(
    config: NovelDesignConfig,
    analysis_config: AnalysisConfig,
    *,
    allowed_scientific_changes: frozenset[str] = frozenset(),
) -> tuple[Path, ...]:
    """Verify retained data, models, configs, and reports before any report-only write."""

    manifest_path = config.output_root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"retained output manifest is missing: {manifest_path}")
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ValueError(f"retained output manifest is invalid: {manifest_path}") from error
    if payload.get("schema_version") != NOVEL_DESIGN_SCHEMA_VERSION:
        raise ValueError("retained output manifest schema does not match the workflow")
    retained_inputs = payload.get("scientific_inputs")
    current_inputs = _scientific_input_hashes(config, analysis_config)
    if not isinstance(retained_inputs, dict) or {
        key: value
        for key, value in retained_inputs.items()
        if key not in allowed_scientific_changes
    } != {
        key: value
        for key, value in current_inputs.items()
        if key not in allowed_scientific_changes
    }:
        raise ValueError("retained scientific inputs no longer match the output manifest")
    resolved_path = config.output_root / "resolved_config.yaml"
    try:
        retained_config = yaml.safe_load(resolved_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as error:
        raise ValueError("retained resolved configuration is invalid") from error
    current_resolved = yaml.safe_load(
        yaml.safe_dump(_resolved_config(config), sort_keys=False, allow_unicode=True)
    )
    if retained_config != current_resolved:
        raise ValueError("current novel-design configuration differs from the retained run")
    output_root = config.output_root.resolve()
    seen: set[str] = set()
    for record in payload.get("files", []):
        if not isinstance(record, dict) or not isinstance(record.get("path"), str):
            raise ValueError("retained output manifest contains an invalid file record")
        relative = str(record["path"])
        if relative in seen:
            raise ValueError(f"retained output manifest repeats file {relative!r}")
        seen.add(relative)
        target = (config.output_root / relative).resolve()
        try:
            target.relative_to(output_root)
        except ValueError as error:
            raise ValueError(f"manifest file escapes output_root: {relative!r}") from error
        if (
            not target.is_file()
            or target.stat().st_size != int(record.get("size_bytes", -1))
            or sha256_file(target) != str(record.get("sha256", ""))
        ):
            raise ValueError(f"retained output file fails manifest verification: {relative}")
    required = {
        "single_property_candidates.csv",
        "pareto_candidates.csv",
        "novelty_audit.json",
        "literature_evidence.json",
        "resolved_config.yaml",
        "README.md",
    }
    if not required.issubset(seen):
        raise ValueError("retained output manifest lacks required report inputs")
    model_paths = _expected_model_paths(config, analysis_config)
    expected_models = [
        {
            "path": _portable_path(path, config.project_root),
            "sha256": sha256_file(path),
        }
        for path in model_paths
        if path.is_file()
    ]
    if len(expected_models) != len(model_paths) or payload.get("models") != expected_models:
        raise ValueError("retained surrogate bundles no longer match the output manifest")
    return model_paths


def _retained_manifest_report_files(output_root: Path) -> tuple[Path, ...]:
    """Return only report files explicitly owned by the previous output manifest."""

    manifest_path = output_root / "manifest.json"
    if not manifest_path.is_file():
        return ()
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError, OSError):
        return ()
    reports_root = (output_root / "reports").resolve()
    retained: list[Path] = []
    for record in payload.get("files", []):
        if not isinstance(record, dict) or not isinstance(record.get("path"), str):
            continue
        relative = Path(record["path"])
        target = (output_root / relative).resolve()
        try:
            target.relative_to(reports_root)
        except ValueError:
            continue
        if target.suffix.lower() in {".md", ".pdf", ".png"}:
            retained.append(target)
    return tuple(retained)


def _prune_stale_report_files(
    previous: tuple[Path, ...], generated: tuple[Path, ...]
) -> tuple[Path, ...]:
    """Delete only previously manifested report files replaced by this successful render."""

    current = {path.resolve() for path in generated}
    removed: list[Path] = []
    for path in previous:
        resolved = path.resolve()
        if resolved not in current and resolved.is_file():
            resolved.unlink()
            removed.append(resolved)
    return tuple(removed)


def run_novel_design(
    config: NovelDesignConfig,
    *,
    render_reports: bool = True,
) -> NovelDesignResult:
    """Fit compact task surrogates, select candidates, and publish minimal audit artifacts."""

    analysis_config = load_config(config.analysis_config)
    expected_tasks = {
        task.task_id for dataset in analysis_config.datasets for task in dataset.tasks
    }
    if render_reports and set(config.target_units) != expected_tasks:
        raise ValueError("target_units must cover every configured task exactly once")
    catalog = load_literature_evidence(config.literature_config)
    if set(catalog.task_ids) != expected_tasks:
        raise ValueError("literature evidence must cover every configured task exactly once")
    config.output_root.mkdir(parents=True, exist_ok=True)
    config.model_root.mkdir(parents=True, exist_ok=True)
    contexts, model_paths = _build_contexts(config, analysis_config)
    single, _ = _single_designs(contexts, config)
    pareto, _ = _pareto_designs(contexts, config)
    if len(single) != len(expected_tasks) * 3 or len(pareto) != len(config.paired_outcomes) * 3:
        raise RuntimeError("candidate output must contain exactly three rows per report")
    combined = pd.concat([single, pareto], ignore_index=True)
    audit_path = config.output_root / "novelty_audit.json"
    audit = _novelty_audit(
        audit_path, combined, _load_novelty_search_evidence(config)
    )
    single = _apply_audit(single, audit)
    pareto = _apply_audit(pareto, audit)
    expanded_single, expanded_pareto = _prepare_retained_candidates(
        single,
        pareto,
        audit=audit,
        contexts=contexts,
        novel_config=config,
    )
    single_path = config.output_root / "single_property_candidates.csv"
    pareto_path = config.output_root / "pareto_candidates.csv"
    atomic_csv(single, single_path)
    atomic_csv(pareto, pareto_path)
    evidence_path = config.output_root / "literature_evidence.json"
    _atomic_json(evidence_path, _literature_payload(catalog))
    resolved_path = config.output_root / "resolved_config.yaml"
    atomic_text(
        resolved_path,
        yaml.safe_dump(_resolved_config(config), sort_keys=False, allow_unicode=True),
    )
    readme_path = config.output_root / "README.md"
    atomic_text(readme_path, _readme())
    model_manifest = _write_model_manifest(config, contexts, model_paths)
    overview_paths = _write_model_overviews(config, analysis_config, model_paths)
    generated: list[Path] = [
        single_path,
        pareto_path,
        audit_path,
        evidence_path,
        resolved_path,
        readme_path,
        model_manifest,
        *overview_paths,
    ]
    if render_reports:
        generated.extend(
            _render_reports(
                config=config,
                analysis_config=analysis_config,
                catalog=catalog,
                contexts=contexts,
                expanded_single=expanded_single,
                expanded_pareto=expanded_pareto,
                audit=audit,
            )
        )
    else:
        _prune_stale_report_files(
            _retained_manifest_report_files(config.output_root),
            (),
        )
    manifest_path = _write_output_manifest(config, analysis_config, model_paths)
    generated.append(manifest_path)
    return NovelDesignResult(single, pareto, tuple(generated), model_paths)


def render_novel_reports_from_retained(config: NovelDesignConfig) -> tuple[Path, ...]:
    """Strictly verify and render retained candidates without fitting or rewriting lineage."""

    analysis_config = load_config(config.analysis_config)
    expected_tasks = {
        task.task_id for dataset in analysis_config.datasets for task in dataset.tasks
    }
    if set(config.target_units) != expected_tasks:
        raise ValueError("target_units must cover every configured task exactly once")
    catalog = load_literature_evidence(config.literature_config)
    if set(catalog.task_ids) != expected_tasks:
        raise ValueError("literature evidence must cover every configured task exactly once")
    model_paths = _verify_output_manifest(config, analysis_config)
    contexts, loaded_model_paths = _build_contexts(
        config,
        analysis_config,
        allow_model_fit=False,
    )
    if loaded_model_paths != model_paths:
        raise ValueError("loaded surrogate paths disagree with the retained manifest")
    single_path = config.output_root / "single_property_candidates.csv"
    pareto_path = config.output_root / "pareto_candidates.csv"
    audit_path = config.output_root / "novelty_audit.json"
    for path in (single_path, pareto_path, audit_path):
        if not path.is_file():
            raise FileNotFoundError(f"retained report input is missing: {path}")
    single = pd.read_csv(single_path)
    pareto = pd.read_csv(pareto_path)
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    expanded_single, expanded_pareto = _prepare_retained_candidates(
        single,
        pareto,
        audit=audit,
        contexts=contexts,
        novel_config=config,
    )
    generated = _render_reports(
        config=config,
        analysis_config=analysis_config,
        catalog=catalog,
        contexts=contexts,
        expanded_single=expanded_single,
        expanded_pareto=expanded_pareto,
        audit=audit,
    )
    overview_paths = _write_model_overviews(config, analysis_config, model_paths)
    manifest = _write_output_manifest(config, analysis_config, model_paths)
    return (*generated, *overview_paths, manifest)


def _render_reports(
    *,
    config: NovelDesignConfig,
    analysis_config: AnalysisConfig,
    catalog: LiteratureEvidenceCatalog,
    contexts: dict[str, _TaskContext],
    expanded_single: dict[str, pd.DataFrame],
    expanded_pareto: dict[str, pd.DataFrame],
    audit: dict[str, Any],
) -> tuple[Path, ...]:
    """Import the report layer lazily so candidate-only runs stay lightweight."""

    previous_report_files = _retained_manifest_report_files(config.output_root)

    from .novel_reporting import (
        CandidateFeature,
        CoupledProcessGroup,
        ExperimentMetadata,
        NovelReportMetadata,
        ReportObjective,
        ReproductionLink,
        SupportingFigure,
        build_novel_candidate_report,
    )

    audit_by_id = {
        str(item["candidate_id"]): item
        for item in audit.get("candidates", [])
        if isinstance(item, dict) and item.get("candidate_id")
    }

    def prepared_candidates(frame: pd.DataFrame) -> pd.DataFrame:
        prepared = frame.copy()
        prepared["dataset_novelty_status"] = "exact_and_near_dataset_matches_rejected"
        prepared["literature_novelty_status"] = prepared["candidate_id"].map(
            lambda value: str(audit_by_id.get(str(value), {}).get("status", "not_audited"))
        )
        prepared["novelty_search_note"] = prepared["candidate_id"].map(
            lambda value: str(
                audit_by_id.get(str(value), {}).get(
                    "note", "No bounded literature novelty audit was supplied."
                )
            )
        )
        prepared["novelty_search_note_zh"] = (
            "限定范围的配方检索未命中完全相同结果，但已找到同类合金近邻；定量近似配方"
            "与完整工艺组合尚未穷尽检索。"
        )
        risk_by_role = {
            "robust": "Lowest uncertainty-penalized risk among the retained pool; prospective transfer risk remains.",
            "mechanism": "Mechanism alignment depends on the listed mediators and must be falsified experimentally.",
            "frontier": "Largest novelty/extrapolation risk; processing feasibility and surrogate transfer require priority checks.",
            "strength-end": "Strength-oriented Pareto endpoint; paired ductility non-inferiority must be tested on the same units.",
            "knee": "Model-local standardized compromise; the knee can move after prospective measurements.",
            "ductility-end": "Ductility-oriented Pareto endpoint; paired strength non-inferiority must be tested on the same units.",
        }
        prepared["risk_note"] = prepared["selection_role"].map(risk_by_role)
        risk_by_role_zh = {
            "robust": "在保留池中不确定性惩罚后的风险最低，但前瞻迁移风险仍然存在。",
            "mechanism": "机制一致性依赖所列中介量，必须通过实验尝试证伪。",
            "frontier": "新颖性与外推风险最高，应优先检查工艺可行性和代理模型迁移。",
            "strength-end": "偏强度的 Pareto 端点；须在同一独立材料单元上检验延性非劣性。",
            "knee": "模型局部的标准化折中点；加入前瞻测量后膝点可能移动。",
            "ductility-end": "偏延性的 Pareto 端点；须在同一独立材料单元上检验强度非劣性。",
        }
        prepared["risk_note_zh"] = prepared["selection_role"].map(risk_by_role_zh)
        return prepared

    def features(context: _TaskContext) -> tuple[CandidateFeature, ...]:
        return tuple(
            CandidateFeature(spec.name, spec.role, spec.unit, spec.lower, spec.upper)
            for spec in context.feature_specs
        )

    def coupled_groups(
        report_contexts: tuple[_TaskContext, ...],
    ) -> tuple[CoupledProcessGroup, ...]:
        first = report_contexts[0]
        observed = _combined_observed(report_contexts)
        groups: list[CoupledProcessGroup] = []
        for index, feature_names in enumerate(first.coupled_process_groups, start=1):
            observed_tuples = tuple(
                sorted(
                    {
                        tuple(float(value) for value in row)
                        for row in observed.loc[:, list(feature_names)].to_numpy(dtype=float)
                    }
                )
            )
            groups.append(
                CoupledProcessGroup(
                    name=f"process_group_{index}",
                    feature_names=feature_names,
                    observed_coupled_tuples=observed_tuples,
                )
            )
        return tuple(groups)

    def coupling_limitations(
        report_contexts: tuple[_TaskContext, ...],
        *,
        language: str = "en",
    ) -> tuple[str, ...]:
        first = report_contexts[0]
        limitations = (
            [
                "联合工艺字段仅允许采用完整历史 tuple，不独立重组边际工艺值。"
                if language == "zh"
                else "Coupled process fields are restricted to complete historical tuples; "
                "marginal process values were not recombined independently."
            ]
            if first.coupled_process_groups
            else []
        )
        for group in first.coupled_process_groups:
            zero_inflated = [
                name for name in group if first.rules[name].type == "zero_inflated"
            ]
            if len(zero_inflated) < 2:
                continue
            current = first.task_data.loc[:, zero_inflated].apply(
                pd.to_numeric, errors="coerce"
            )
            presence = pd.DataFrame(
                {
                    name: current[name].gt(first.rules[name].threshold)
                    for name in zero_inflated
                }
            )
            mismatch_count = int(presence.nunique(axis=1).gt(1).sum())
            if mismatch_count:
                limitations.append(
                    (
                        f"源数据在联合组 {group} 中有 {mismatch_count} 行的阈值启停语义不一致；"
                        "候选仅复制真实 tuple，但实验前必须澄清其基线含义。"
                    )
                    if language == "zh"
                    else (
                        f"Source data contain {mismatch_count} rows with mixed threshold-presence "
                        f"semantics inside coupled group {group}; retained candidates copy "
                        "observed tuples, but the baseline meaning must be resolved before experiment."
                    )
                )
        return tuple(limitations)

    def objective(context: _TaskContext) -> ReportObjective:
        task_id = context.task.task_id
        return ReportObjective(
            task_id=task_id,
            label=context.task.label or task_id,
            target_column=context.task.target_column,
            unit=config.target_units[task_id],
            direction=context.task.objective,
            prediction_column=f"predicted_{task_id}",
            interval_low_column=f"prediction_low_{task_id}",
            interval_high_column=f"prediction_high_{task_id}",
        )

    def anchor_for(report_contexts: tuple[_TaskContext, ...]) -> str:
        if len(report_contexts) == 1:
            context = report_contexts[0]
            target = context.task_data[context.task.target_column].to_numpy(dtype=float)
            index = int(np.argmax(target) if context.task.objective == "maximize" else np.argmin(target))
            return str(context.task_data.iloc[index]["__sample_id__"])
        first, second = report_contexts
        paired = first.task_data.loc[:, ["__sample_id__", first.task.target_column]].merge(
            second.task_data.loc[:, ["__sample_id__", second.task.target_column]],
            on="__sample_id__",
            how="inner",
        )
        utilities = []
        for context in report_contexts:
            values = paired[context.task.target_column].to_numpy(dtype=float)
            if context.task.objective == "minimize":
                values = -values
            span = float(np.ptp(values))
            utilities.append(np.zeros_like(values) if span == 0 else (values - values.min()) / span)
        return str(paired.iloc[int(np.argmax(np.mean(utilities, axis=0)))]["__sample_id__"])

    def experiment(report_contexts: tuple[_TaskContext, ...]) -> ExperimentMetadata:
        paired = len(report_contexts) == 2
        effect = config.experiment.standardized_advancement_effect
        gate = (
            f"Advance the best independently reproduced candidate only if its mean target improves "
            f"the anchor by at least {effect:.2f} historical standard deviations, the independent-unit "
            "95% interval excludes no improvement, and the measured phase/microstructure path does not "
            "falsify the mechanism hypothesis. Only then may it be called best validated material."
        )
        if paired:
            gate = (
                f"Using both outcomes measured on the same independent material units, require at least "
                f"one outcome to improve the anchor by {effect:.2f} historical standard deviations, the "
                f"other to remain above the preregistered -{effect:.2f} non-inferiority margin, and joint "
                "intervals plus phase/microstructure evidence to pass. Only the best passing material may "
                "be called best validated material."
            )
        gate_zh = (
            f"两项性能必须在同一独立材料单元上测量：至少一项相对锚点提高 {effect:.2f} 个"
            f"历史标准差，另一项不低于预注册的 -{effect:.2f} 非劣界，且联合区间、物相和"
            "显微组织证据均通过。只有最佳通过者才可称为最佳已验证材料。"
            if paired
            else (
                f"只有当独立复现候选的目标均值相对锚点提高至少 {effect:.2f} 个历史标准差、"
                "独立材料单元的 95% 区间排除无改善，并且物相／显微组织路径未证伪机制假设时"
                "才可晋级；只有此后才可称为最佳已验证材料。"
            )
        )
        measurements = tuple(
            dict.fromkeys(
                [
                    *(context.task.target_column for context in report_contexts),
                    *config.experiment.characterization_all,
                    *config.experiment.characterization_selected,
                ]
            )
        )
        return ExperimentMetadata(
            anchor_id=anchor_for(report_contexts),
            independent_units=config.experiment.independent_units_per_condition,
            technical_replicates=config.experiment.technical_tensile_replicates,
            measurements=measurements,
            frozen_variables=(
                "raw-material lot and purity",
                "specimen geometry and tensile-test standard",
                "all complete-vector fields not deliberately contrasted",
                "measurement and microscopy analysis protocol",
            ),
            advancement_gate=gate,
            phase_prescreen=config.experiment.phase_prescreen,
            frozen_variables_zh=(
                "原料批次与纯度",
                "试样几何形状与拉伸标准",
                "除有意对比项外的全部完整向量字段",
                "测量与显微分析流程",
            ),
            advancement_gate_zh=gate_zh,
        )

    def model_scope(report_contexts: tuple[_TaskContext, ...]) -> str:
        pieces = []
        for context in report_contexts:
            pieces.append(
                f"{context.task.task_id}: top-{len(context.surrogate.selected_models)} tuned families "
                f"{', '.join(context.surrogate.selected_models)}, {len(context.surrogate.seeds)} seeds, "
                f"OOF MAE={context.surrogate.oof_mae:.4g}"
            )
        return "; ".join(pieces) + ". Literature evidence was excluded from scoring."

    def model_scope_zh(report_contexts: tuple[_TaskContext, ...]) -> str:
        pieces = []
        for context in report_contexts:
            pieces.append(
                f"{context.task.task_id}：排名前 {len(context.surrogate.selected_models)} 的调参"
                f"模型族 {', '.join(context.surrogate.selected_models)}，"
                f"{len(context.surrogate.seeds)} 个随机种子，OOF MAE="
                f"{context.surrogate.oof_mae:.4g}"
            )
        return "；".join(pieces) + "。文献证据未参与数值评分。"

    def verdict_zh(verdict: str) -> str:
        labels = {
            "consistent": "一致",
            "mixed": "混合",
            "conflicting": "冲突",
            "insufficient": "证据不足",
        }
        return labels.get(verdict, verdict)

    def support(report_contexts: tuple[_TaskContext, ...]) -> tuple[SupportingFigure, ...]:
        figures: list[SupportingFigure] = []
        for context in report_contexts:
            root = (
                analysis_config.output_root
                / context.dataset.dataset_id
                / "figures"
                / context.task.task_id
            )
            figures.extend(
                [
                    SupportingFigure(
                        f"{context.task.task_id} retained WaX fingerprint",
                        f"{context.task.task_id} 保留的 WaX 指纹图",
                        root / f"figure_{context.task.task_id}_wax_fingerprint.png",
                    ),
                    SupportingFigure(
                        f"{context.task.task_id} modeled response panorama",
                        f"{context.task.task_id} 建模响应全景图",
                        root / f"figure_{context.task.task_id}_response_segment_panorama.png",
                    ),
                ]
            )
        return tuple(figures)

    def links(report_contexts: tuple[_TaskContext, ...], *, pareto: bool) -> tuple[ReproductionLink, ...]:
        candidate_file = "pareto_candidates.csv" if pareto else "single_property_candidates.csv"
        result = [
            ReproductionLink("Compact candidate table", config.output_root / candidate_file),
            ReproductionLink("Resolved design configuration", config.output_root / "resolved_config.yaml"),
            ReproductionLink("Literature evidence audit", config.output_root / "literature_evidence.json"),
            ReproductionLink("Bounded novelty audit", config.output_root / "novelty_audit.json"),
        ]
        result.extend(
            ReproductionLink(
                f"{context.task.task_id} fitted surrogate bundle",
                config.model_root / context.task.task_id / MODEL_FILENAME,
            )
            for context in report_contexts
        )
        return tuple(result)

    generated: list[Path] = []
    for task_id, frame in expanded_single.items():
        context = contexts[task_id]
        literature = (catalog.for_task(task_id),)
        studies = catalog.studies_for_task(task_id)
        metadata = NovelReportMetadata(
            dataset_id=context.dataset.dataset_id,
            report_id=task_id,
            title_en=context.task.label or task_id,
            title_zh=context.task.label or task_id,
            kind="single_property",
            features=features(context),
            objectives=(objective(context),),
            model_scope=model_scope((context,)),
            model_scope_zh=model_scope_zh((context,)),
            sample_scope=(
                f"{len(context.task_data)} outcome-bearing historical rows; train-only preprocessing; "
                "source-grouped folds where identifiers permit."
            ),
            sample_scope_zh=(
                f"{len(context.task_data)} 条具有目标值的历史记录；预处理仅在训练范围拟合；"
                "有来源标识时采用来源分组折。"
            ),
            evidence_grade=f"model-guided candidate; literature trend verdict={literature[0].trend_verdict}",
            evidence_grade_zh=(
                "模型引导候选；文献趋势结论="
                f"{verdict_zh(literature[0].trend_verdict)}"
            ),
            limitations=(
                "Surrogate intervals are calibrated on historical observations, not prospective heats.",
                "Prediction intervals are unconstrained; bounds outside physical support indicate "
                "uncertainty, not physically admissible properties.",
                "WaX alignment and literature mechanisms are hypotheses rather than intervention proof.",
                "No CALPHAD or phase pre-screen was applied by design; XRD and microscopy are experimental gates.",
                "A bounded literature search cannot prove universal novelty.",
                *coupling_limitations((context,)),
            ),
            limitations_zh=(
                "代理模型区间基于历史观测校准，而非前瞻熔次。",
                "预测区间未施加目标物理边界；落在物理可行域外的界限表示模型不确定性，"
                "不是可实现性能。",
                "WaX 一致性和文献机制是待检验假设，不是干预因果证据。",
                "按设计未采用 CALPHAD 或物相预筛；XRD 与显微表征属于实验门槛。",
                "限定范围的文献检索不能证明普遍新颖性。",
                *coupling_limitations((context,), language="zh"),
            ),
            composition_total=context.closure_total,
            composition_tolerance=max(config.generation.exact_tolerance, 1e-6),
            coupled_process_groups=coupled_groups((context,)),
            report_suffix=config.reporting.single_report_suffix,
        )
        paths = build_novel_candidate_report(
            config.output_root / "reports" / context.dataset.dataset_id,
            metadata,
            prepared_candidates(frame),
            literature,
            studies,
            experiment((context,)),
            supporting_figures=support((context,)),
            reproduction_links=links((context,), pareto=False),
        )
        generated.extend(paths.generated)

    pair_by_id = {pair.report_id: pair for pair in config.paired_outcomes}
    for report_id, frame in expanded_pareto.items():
        pair = pair_by_id[report_id]
        report_contexts = (contexts[pair.first_task], contexts[pair.second_task])
        task_literature = tuple(catalog.for_task(item.task.task_id) for item in report_contexts)
        study_by_id = {
            study.study_id: study
            for context in report_contexts
            for study in catalog.studies_for_task(context.task.task_id)
        }
        first, second = report_contexts
        metadata = NovelReportMetadata(
            dataset_id=pair.dataset_id,
            report_id=report_id,
            title_en=(
                f"{first.task.label or first.task.task_id}–{second.task.label or second.task.task_id} "
                "robust Pareto"
            ),
            title_zh=(
                f"{first.task.label or first.task.task_id}–{second.task.label or second.task.task_id} "
                "稳健 Pareto"
            ),
            kind="pareto",
            features=features(first),
            objectives=(objective(first), objective(second)),
            model_scope=model_scope(report_contexts),
            model_scope_zh=model_scope_zh(report_contexts),
            sample_scope=(
                "Both outcomes are predicted for the identical complete vector and must be measured "
                "on the same independent material units."
            ),
            sample_scope_zh=(
                "两项性能均针对同一完整向量预测，并且必须在同一批独立材料单元上测量。"
            ),
            evidence_grade=(
                "robust paired-objective candidate; literature trend verdicts="
                + ", ".join(item.trend_verdict for item in task_literature)
            ),
            evidence_grade_zh=(
                "稳健双目标候选；文献趋势结论="
                + "、".join(verdict_zh(item.trend_verdict) for item in task_literature)
            ),
            limitations=(
                "Candidate-level robust non-dominance is local to the retained proposal pool and models.",
                "The standardized knee may move after prospective paired measurements.",
                "Prediction intervals are unconstrained; bounds outside physical support indicate "
                "uncertainty, not physically admissible properties.",
                "No CALPHAD or phase pre-screen was applied by design; XRD and microscopy are experimental gates.",
                "A bounded literature search cannot prove universal novelty.",
                *coupling_limitations(report_contexts),
            ),
            limitations_zh=(
                "候选层面的稳健非支配关系仅适用于当前保留的提案池和代理模型。",
                "加入前瞻成对测量后，标准化膝点可能移动。",
                "预测区间未施加目标物理边界；落在物理可行域外的界限表示模型不确定性，"
                "不是可实现性能。",
                "按设计未采用 CALPHAD 或物相预筛；XRD 与显微表征属于实验门槛。",
                "限定范围的文献检索不能证明普遍新颖性。",
                *coupling_limitations(report_contexts, language="zh"),
            ),
            composition_total=first.closure_total,
            composition_tolerance=max(config.generation.exact_tolerance, 1e-6),
            coupled_process_groups=coupled_groups(report_contexts),
            report_suffix=config.reporting.pareto_report_suffix,
        )
        paths = build_novel_candidate_report(
            config.output_root / "reports" / pair.dataset_id,
            metadata,
            prepared_candidates(frame),
            task_literature,
            tuple(study_by_id.values()),
            experiment(report_contexts),
            supporting_figures=support(report_contexts),
            reproduction_links=links(report_contexts, pareto=True),
        )
        generated.extend(paths.generated)
    rendered = tuple(generated)
    _prune_stale_report_files(previous_report_files, rendered)
    return rendered
