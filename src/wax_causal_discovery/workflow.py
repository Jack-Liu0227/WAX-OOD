"""End-to-end multi-stage WaX-guided causal-discovery workflow."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from .artifacts import (
    atomic_csv,
    atomic_text,
    write_manifest,
    write_resolved_config,
    write_root_readme,
)
from .benchmarks import select_benchmark_candidates_with_state, summarize_benchmark
from .causal_response import (
    JointResponseResult,
    RESPONSE_CURVE_COLUMNS,
    RESPONSE_SUMMARY_COLUMNS,
    ResponseResult,
    fit_dose_response,
    fit_joint_response,
)
from .config import ANALYSIS_NAME, AnalysisConfig, TreatmentRule
from .data import (
    load_dataset,
    load_feature_roles,
    resolve_treatment_rule,
    task_frame,
    threshold_paths,
)
from .evidence import build_evidence_summary
from .extensions import build_experiment_candidates, extension_status
from .local_regions import build_joint_regions, build_local_regions, build_pareto_regions
from .plotting import (
    plot_all_tasks,
    plot_benchmark,
    plot_fingerprint,
    plot_regions,
    plot_response_panorama,
)
from .reporting import publish_reports
from .replay import REPLAY_FILENAME, write_task_replay
from .treatments import EncodedTreatment, encode_treatment
from .wax_fingerprint import build_fingerprints


@dataclass(frozen=True)
class AnalysisBundle:
    performance_threshold_summary: pd.DataFrame
    wax_persistence_summary: pd.DataFrame
    wax_candidate_fingerprints: pd.DataFrame
    causal_effect_summary: pd.DataFrame
    dose_response_summary: pd.DataFrame
    local_design_regions: pd.DataFrame
    joint_response_surfaces: pd.DataFrame
    joint_design_regions: pd.DataFrame
    fold_assignments: pd.DataFrame
    candidate_benchmark: pd.DataFrame
    source_stability: pd.DataFrame
    pareto_regions: pd.DataFrame
    evidence_summary: pd.DataFrame
    extension_status: pd.DataFrame
    experiment_candidates: pd.DataFrame
    statistics: dict[str, Any]
    output_dir: Path


def _controls(
    frame: pd.DataFrame,
    roles: dict[str, str],
    feature: str,
    rule: object,
) -> tuple[str, ...]:
    explicit = tuple(getattr(rule, "adjustment_columns", ()))
    if explicit:
        missing = sorted(set(explicit).difference(frame.columns))
        if missing:
            raise KeyError(f"adjustment columns are missing for {feature}: {missing}")
        return explicit
    if getattr(rule, "adjustment_strategy", "") != "all_other_active":
        raise ValueError(f"unsupported adjustment strategy for {feature}")
    excluded = {feature}
    reference = getattr(rule, "reference_component", None)
    if reference:
        excluded.add(reference)
    return tuple(name for name in roles if name in frame.columns and name not in excluded)


def _presence_treatment(
    feature: str,
    group: str,
    encoded: EncodedTreatment,
) -> EncodedTreatment:
    if encoded.presence is None:
        raise ValueError("presence treatment requires zero-inflated encoding")
    name = f"{group}__presence"
    return EncodedTreatment(
        feature=name,
        role=encoded.role,
        type="binary",
        raw=encoded.presence,
        encoded=encoded.presence,
        analysis_mask=encoded.raw.notna(),
        presence=None,
        effect_unit="treated versus untreated",
    )


def _composition_feature_order(
    roles: dict[str, str],
    rules: dict[str, TreatmentRule],
) -> tuple[str, ...]:
    """Resolve closure members from configured treatment semantics, not role names."""
    closure_roles = {
        roles[feature]
        for feature, rule in rules.items()
        if rule.type == "composition_substitution" and feature in roles
    }
    references = {
        rule.reference_component
        for rule in rules.values()
        if rule.type == "composition_substitution" and rule.reference_component
    }
    return tuple(
        feature
        for feature, role in roles.items()
        if rules[feature].type == "composition_substitution"
        or role in closure_roles
        or feature in references
    )


def _concat(
    frames: list[pd.DataFrame],
    *,
    columns: tuple[str, ...] = (),
) -> pd.DataFrame:
    if not frames:
        return pd.DataFrame(columns=columns)
    result = pd.concat(frames, ignore_index=True)
    if columns:
        for column in columns:
            if column not in result:
                result[column] = pd.Series(dtype=object)
        result = result.loc[:, list(columns)]
    return result


def _skipped_joint_response(
    task_id: str,
    feature_x: str,
    feature_y: str,
) -> JointResponseResult:
    replay_state = {
        "task_id": task_id,
        "feature_x": feature_x,
        "feature_y": feature_y,
        "n": 0,
        "status": "not_selected_by_stable_wax",
        "selection_rule": "both_features_must_be_stable_wax_candidates",
        "control_order": (),
    }
    return JointResponseResult(
        pd.DataFrame(),
        pd.DataFrame([dict(replay_state)]).drop(columns=["selection_rule", "control_order"]),
        pd.DataFrame(),
        replay_state,
    )


def run_analysis(config: AnalysisConfig) -> AnalysisBundle:
    """Run all configured tasks without mutating upstream analyses."""
    root = config.output_root
    root.mkdir(parents=True, exist_ok=True)
    model_root = config.model_root or config.project_root / "models" / ANALYSIS_NAME
    replay_paths: list[Path] = []
    all_thresholds: list[pd.DataFrame] = []
    all_wax: list[pd.DataFrame] = []
    all_response_summary: list[pd.DataFrame] = []
    all_curves: list[pd.DataFrame] = []
    all_source: list[pd.DataFrame] = []
    all_regions: list[pd.DataFrame] = []
    all_joint_surfaces: list[pd.DataFrame] = []
    all_joint_regions: list[pd.DataFrame] = []
    all_folds: list[pd.DataFrame] = []
    all_benchmark: list[pd.DataFrame] = []
    all_pareto: list[pd.DataFrame] = []
    all_evidence: list[pd.DataFrame] = []
    all_extensions: list[pd.DataFrame] = []
    all_experiment_candidates: list[pd.DataFrame] = []
    task_statistics: dict[str, Any] = {}

    for dataset in config.datasets:
        frame = load_dataset(dataset)
        dataset_root = root / dataset.dataset_id
        dataset_thresholds: list[pd.DataFrame] = []
        dataset_wax: list[pd.DataFrame] = []
        dataset_response_summary: list[pd.DataFrame] = []
        dataset_curves: list[pd.DataFrame] = []
        dataset_source: list[pd.DataFrame] = []
        dataset_regions: list[pd.DataFrame] = []
        dataset_joint_surfaces: list[pd.DataFrame] = []
        dataset_joint_regions: list[pd.DataFrame] = []
        dataset_folds: list[pd.DataFrame] = []
        dataset_benchmark: list[pd.DataFrame] = []
        dataset_experiments: list[pd.DataFrame] = []
        presence_completed: dict[str, set[str]] = {}
        for task in dataset.tasks:
            roles = load_feature_roles(config.discovery, task.task_id)
            current = task_frame(frame, task, roles)
            treatment_rules = {
                feature: resolve_treatment_rule(dataset, feature, role)
                for feature, role in roles.items()
            }
            source_available = bool(dataset.source_column)
            fingerprint = build_fingerprints(current, task, roles, config.discovery)
            excluded_treatments = {
                rule.reference_component
                for rule in (*dataset.treatment_defaults, *dataset.treatment_overrides)
                if rule.reference_component
            }
            fingerprint.summary["intervention_eligible"] = ~fingerprint.summary[
                "feature_name"
            ].isin(excluded_treatments)
            ineligible = ~fingerprint.summary["intervention_eligible"]
            fingerprint.summary.loc[ineligible, "stable_wax_candidate"] = False
            fingerprint.summary.loc[ineligible, "status"] = "configured_reference_component"
            selection = select_benchmark_candidates_with_state(
                current,
                task,
                roles,
                fingerprint.summary,
                config,
                source_available,
                excluded_treatments,
            )
            trace = selection.trace
            candidate_features = trace["feature_name"].drop_duplicates().tolist()
            response_results: list[ResponseResult] = []
            joint_results: list[JointResponseResult] = []
            presence_completed[task.task_id] = set()
            composition_features = tuple(
                feature
                for feature in _composition_feature_order(roles, treatment_rules)
                if feature in current
            )
            for feature in candidate_features:
                role = roles[feature]
                rule = treatment_rules[feature]
                encoded = encode_treatment(current, feature, role, rule, composition_features)
                controls = _controls(current, roles, feature, rule)
                sources = ",".join(
                    sorted(
                        set(
                            trace.loc[trace["feature_name"] == feature, "selection_source"].astype(
                                str
                            )
                        )
                    )
                )
                response_results.append(
                    fit_dose_response(
                        current,
                        task_id=task.task_id,
                        target_column=task.target_column,
                        treatment=encoded,
                        control_columns=controls,
                        source_available=source_available,
                        estimator=config.estimator,
                        candidate_source=sources,
                    )
                )
                if encoded.presence is not None and rule.shared_presence_group:
                    group = rule.shared_presence_group
                    if group not in presence_completed[task.task_id]:
                        members = {
                            name
                            for name, member_role in roles.items()
                            if treatment_rules[name].shared_presence_group == group
                        }
                        presence_controls = tuple(
                            name for name in roles if name in current and name not in members
                        )
                        response_results.append(
                            fit_dose_response(
                                current,
                                task_id=task.task_id,
                                target_column=task.target_column,
                                treatment=_presence_treatment(feature, group, encoded),
                                control_columns=presence_controls,
                                source_available=source_available,
                                estimator=config.estimator,
                                candidate_source="derived_presence",
                            )
                        )
                        presence_completed[task.task_id].add(group)
            stable_features = set(
                fingerprint.summary.loc[
                    fingerprint.summary["stable_wax_candidate"], "feature_name"
                ].astype(str)
            )
            for feature_x, feature_y in dataset.joint_treatments:
                if feature_x not in stable_features or feature_y not in stable_features:
                    joint_results.append(
                        _skipped_joint_response(task.task_id, feature_x, feature_y)
                    )
                    continue
                rule_x = treatment_rules[feature_x]
                rule_y = treatment_rules[feature_y]
                encoded_x = encode_treatment(
                    current, feature_x, roles[feature_x], rule_x, composition_features
                )
                encoded_y = encode_treatment(
                    current, feature_y, roles[feature_y], rule_y, composition_features
                )
                joint_controls = tuple(
                    name for name in roles if name in current and name not in {feature_x, feature_y}
                )
                joint_results.append(
                    fit_joint_response(
                        current,
                        task_id=task.task_id,
                        target_column=task.target_column,
                        treatment_x=encoded_x,
                        treatment_y=encoded_y,
                        control_columns=joint_controls,
                        source_available=source_available,
                        estimator=config.estimator,
                    )
                )
            response_summary = _concat(
                [result.summary for result in response_results],
                columns=RESPONSE_SUMMARY_COLUMNS,
            )
            curves = _concat(
                [result.curve for result in response_results],
                columns=RESPONSE_CURVE_COLUMNS,
            )
            source = _concat([result.source_sensitivity for result in response_results])
            folds = _concat([result.fold_assignments for result in response_results])
            joint_surface = _concat([result.surface for result in joint_results])
            regions = build_local_regions(
                curves[~curves["feature_name"].str.endswith("__presence")]
                if not curves.empty
                else curves,
                fingerprint.summary,
                trace,
                minimum_source_stability=config.estimator.minimum_direction_stability,
                objective=task.objective,
            )
            benchmark = summarize_benchmark(trace, response_summary, regions)
            joint_regions = build_joint_regions(joint_surface, fingerprint.summary)
            evidence = build_evidence_summary(fingerprint.summary, response_summary, regions)
            experiment_candidates = build_experiment_candidates(regions, evidence)
            current_task_statistics = {
                "dataset_id": dataset.dataset_id,
                "n": len(current),
                "stable_wax_candidates": int(fingerprint.summary["stable_wax_candidate"].sum()),
                "estimated_candidates": len(candidate_features),
                "wax_causal_regions": int(
                    (regions.get("status", pd.Series(dtype=str)) == "wax_causal_candidate").sum()
                ),
                "source_validation": "available" if source_available else "unavailable",
            }
            task_dir = dataset_root / "source_data" / task.task_id
            core_tables = {
                "candidate_trace.csv": trace,
                "wax_persistence_summary.csv": fingerprint.summary,
                "causal_effect_summary.csv": response_summary,
                "dose_response_summary.csv": curves,
            }
            for name, table in core_tables.items():
                atomic_csv(table, task_dir / name)
            figure_dir = dataset_root / "figures" / task.task_id
            plot_fingerprint(
                fingerprint.summary,
                figure_dir / f"figure_{task.task_id}_wax_fingerprint.png",
                task.task_id,
                config.dpi,
            )
            feature_order = (
                curves.loc[
                    ~curves["feature_name"].astype(str).str.endswith("__presence"),
                    "feature_name",
                ]
                .drop_duplicates()
                .tolist()
            )
            treatment_types = (
                response_summary.drop_duplicates("feature_name")
                .set_index("feature_name")["treatment_type"]
                .astype(str)
                .to_dict()
            )
            plot_response_panorama(
                curves,
                regions,
                figure_dir / f"figure_{task.task_id}_response_segment_panorama.png",
                task.task_id,
                config.dpi,
                feature_order=feature_order,
            )
            plot_regions(
                regions,
                figure_dir / f"figure_{task.task_id}_local_design_regions.png",
                task.task_id,
                config.dpi,
                feature_order=feature_order,
                treatment_types=treatment_types,
            )
            plot_benchmark(
                benchmark,
                figure_dir / f"figure_{task.task_id}_candidate_benchmark.png",
                task.task_id,
                config.dpi,
            )
            control_order = tuple(
                dict.fromkeys(
                    control
                    for result in (*response_results, *joint_results)
                    for control in result.replay_state.get("control_order", ())
                )
            )
            treatment_order = tuple(
                result.summary["feature_name"].iloc[0]
                for result in response_results
                if not result.summary.empty and "feature_name" in result.summary
            )
            replay_path = model_root / task.task_id / REPLAY_FILENAME
            replay_inputs: list[Path] = [dataset.path]
            for threshold in config.discovery.thresholds:
                replay_inputs.extend(threshold_paths(config.discovery, task.task_id, threshold))
            write_task_replay(
                replay_path,
                config=config,
                dataset_id=dataset.dataset_id,
                task_id=task.task_id,
                sample_ids=tuple(current["__sample_id__"].astype(str)),
                feature_order=tuple(feature for feature in roles if feature in current),
                control_order=control_order,
                treatment_order=treatment_order,
                tables=core_tables,
                input_paths=tuple(replay_inputs),
                model_state={
                    "benchmark_selection": selection.replay_state,
                    "dose_response": tuple(
                        result.replay_state for result in response_results if result.replay_state
                    ),
                    "joint_response": tuple(
                        result.replay_state for result in joint_results if result.replay_state
                    ),
                },
                provenance={
                    "analysis_version": "2.0",
                    "task_statistics": current_task_statistics,
                },
            )
            replay_paths.append(replay_path)
            dataset_thresholds.append(fingerprint.threshold_details)
            dataset_wax.append(fingerprint.summary)
            dataset_response_summary.append(response_summary)
            dataset_curves.append(curves)
            dataset_source.append(source)
            dataset_folds.append(folds)
            dataset_regions.append(regions)
            dataset_joint_surfaces.append(joint_surface)
            dataset_joint_regions.append(joint_regions)
            dataset_benchmark.append(benchmark)
            dataset_experiments.append(experiment_candidates)
            all_evidence.append(evidence)
            task_statistics[task.task_id] = current_task_statistics
        thresholds = _concat(dataset_thresholds)
        wax = _concat(dataset_wax)
        response_summary = _concat(dataset_response_summary)
        curves = _concat(dataset_curves)
        source = _concat(dataset_source)
        folds = _concat(dataset_folds)
        regions = _concat(dataset_regions)
        joint_surfaces = _concat(dataset_joint_surfaces)
        joint_regions = _concat(dataset_joint_regions)
        benchmark = _concat(dataset_benchmark)
        experiment_candidates = _concat(dataset_experiments)
        pareto_frames: list[pd.DataFrame] = []
        if len(dataset.tasks) >= 2:
            for first_index, first in enumerate(dataset.tasks):
                for second in dataset.tasks[first_index + 1 :]:
                    pareto_frames.append(
                        build_pareto_regions(
                            curves, first.task_id, second.task_id, first.objective, second.objective
                        )
                    )
        pareto = _concat(pareto_frames)
        extensions = extension_status(dataset, frame)
        all_thresholds.append(thresholds)
        all_wax.append(wax)
        all_response_summary.append(response_summary)
        all_curves.append(curves)
        all_source.append(source)
        all_folds.append(folds)
        all_regions.append(regions)
        all_joint_surfaces.append(joint_surfaces)
        all_joint_regions.append(joint_regions)
        all_benchmark.append(benchmark)
        all_pareto.append(pareto)
        all_extensions.append(extensions)
        all_experiment_candidates.append(experiment_candidates)
    thresholds = _concat(all_thresholds)
    wax = _concat(all_wax)
    response_summary = _concat(all_response_summary)
    curves = _concat(all_curves)
    source = _concat(all_source)
    folds = _concat(all_folds)
    regions = _concat(all_regions)
    joint_surfaces = _concat(all_joint_surfaces)
    joint_regions = _concat(all_joint_regions)
    benchmark = _concat(all_benchmark)
    pareto = _concat(all_pareto)
    evidence = _concat(all_evidence)
    extensions = _concat(all_extensions)
    experiment_candidates = _concat(all_experiment_candidates)
    statistics = {
        "analysis_name": ANALYSIS_NAME,
        "tasks": task_statistics,
        "thresholds": list(config.discovery.thresholds),
        "evidence_grade_counts": evidence["evidence_grade"].value_counts().to_dict()
        if not evidence.empty
        else {},
        "stable_wax_task_feature_rows": int(wax["stable_wax_candidate"].sum())
        if not wax.empty
        else 0,
        "wax_causal_candidate_regions": int(
            (regions.get("status", pd.Series(dtype=str)) == "wax_causal_candidate").sum()
        ),
        "limitations": [
            "WaX is a high-performance distribution discovery method, not a causal estimator",
            "dose-response estimates are observational and require controlled experimental confirmation",
            "mechanism and active-learning stages remain unavailable without mediator or feedback data",
            "production configs use an exploratory all-other-active adjustment strategy unless explicit adjustment columns are supplied",
            "candidate discovery and causal estimation reuse the same observational database, so response evidence is post-selection and exploratory",
        ],
    }
    plot_all_tasks(
        evidence,
        root / "figures" / "all_tasks" / "figure_all_tasks_evidence_summary.png",
        config.dpi,
    )
    atomic_text(root / "statistics.json", json.dumps(statistics, ensure_ascii=False, indent=2))
    write_resolved_config(config, root / "resolved_config.yaml")
    write_root_readme(root)
    publish_reports(config)
    write_manifest(root, config, statistics, replay_paths=tuple(replay_paths))
    return AnalysisBundle(
        thresholds,
        wax,
        wax[wax.get("stable_wax_candidate", False)].copy() if not wax.empty else wax,
        response_summary,
        curves,
        regions,
        joint_surfaces,
        joint_regions,
        folds,
        benchmark,
        source,
        pareto,
        evidence,
        extensions,
        experiment_candidates,
        statistics,
        root,
    )
