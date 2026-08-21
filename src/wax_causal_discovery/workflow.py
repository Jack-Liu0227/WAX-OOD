"""End-to-end multi-stage WaX-guided causal-discovery workflow."""

from __future__ import annotations

import json
import os
import platform
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from .benchmarks import select_benchmark_candidates, summarize_benchmark
from .causal_response import JointResponseResult, ResponseResult, fit_dose_response, fit_joint_response
from .config import ANALYSIS_NAME, AnalysisConfig, DatasetSpec
from .data import (
    load_dataset,
    load_feature_roles,
    resolve_treatment_rule,
    sha256_file,
    task_frame,
)
from .evidence import build_evidence_summary
from .extensions import build_experiment_candidates, extension_status
from .local_regions import build_joint_regions, build_local_regions, build_pareto_regions
from .plotting import (
    plot_all_tasks,
    plot_benchmark,
    plot_dose_responses,
    plot_fingerprint,
    plot_joint_surface,
    plot_pareto,
    plot_persistence,
    plot_regions,
)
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


def _atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(prefix=f"{path.stem}_", suffix=".tmp", dir=path.parent)
    os.close(handle)
    temporary = Path(temporary_name)
    try:
        output = frame if len(frame.columns) else pd.DataFrame(columns=["status"])
        output.to_csv(temporary, index=False, encoding="utf-8-sig")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(prefix=f"{path.stem}_", suffix=".tmp", dir=path.parent)
    os.close(handle)
    temporary = Path(temporary_name)
    try:
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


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


def _concat(frames: list[pd.DataFrame]) -> pd.DataFrame:
    nonempty = [frame for frame in frames if not frame.empty]
    return pd.concat(nonempty, ignore_index=True) if nonempty else pd.DataFrame()


def _write_manifest(root: Path, config: AnalysisConfig, statistics: dict[str, Any]) -> None:
    files: list[dict[str, object]] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.name == "manifest.json":
            continue
        files.append(
            {
                "path": path.relative_to(root).as_posix(),
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    manifest = {
        "analysis_name": ANALYSIS_NAME,
        "analysis_version": "1.0",
        "statistics": statistics,
        "environment": {"python": platform.python_version(), "platform": platform.platform()},
        "input_datasets": [
            {"dataset_id": item.dataset_id, "path": str(item.path), "sha256": sha256_file(item.path)}
            for item in config.datasets
        ],
        "files": files,
    }
    _atomic_text(root / "manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))


def _write_docs(root: Path, statistics: dict[str, Any]) -> None:
    _atomic_text(
        root / "README.md",
        "# wax_causal_discovery\n\n"
        "Multi-threshold WaX high-performance discovery followed by observational, "
        "support-restricted causal-compatible dose-response analysis. WaX contributions "
        "are distribution evidence, not causal importance. Only controlled experiments "
        "can promote candidate intervention regions to confirmed materials-design rules.\n",
    )
    _atomic_text(
        root / "analysis_zh.md",
        "# WaX 引导的因果材料发现\n\n"
        "本分析依次执行多阈值高性能定义、WaX 分布指纹、因果兼容剂量响应和局部候选设计区域识别。"
        "WaX 的高值或低值方向仅表示高性能样本的分布迁移方向，不能解释为性能因果方向。"
        "观察数据结果必须经过支持域、来源稳定性和控制实验验证后，才能表述为材料设计规律。\n\n"
        f"统计摘要：\n\n```json\n{json.dumps(statistics, ensure_ascii=False, indent=2)}\n```\n",
    )


def _dataset_config_dict(dataset: DatasetSpec) -> dict[str, Any]:
    payload = asdict(dataset)
    payload["path"] = str(dataset.path)
    if dataset.experimental_feedback_path:
        payload["experimental_feedback_path"] = str(dataset.experimental_feedback_path)
    return payload


def run_analysis(config: AnalysisConfig) -> AnalysisBundle:
    """Run all configured tasks without mutating upstream analyses."""
    root = config.output_root
    root.mkdir(parents=True, exist_ok=True)
    all_thresholds: list[pd.DataFrame] = []
    all_wax: list[pd.DataFrame] = []
    all_trace: list[pd.DataFrame] = []
    all_response_summary: list[pd.DataFrame] = []
    all_curves: list[pd.DataFrame] = []
    all_bootstrap: list[pd.DataFrame] = []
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
        dataset_trace: list[pd.DataFrame] = []
        dataset_response_summary: list[pd.DataFrame] = []
        dataset_curves: list[pd.DataFrame] = []
        dataset_bootstrap: list[pd.DataFrame] = []
        dataset_source: list[pd.DataFrame] = []
        dataset_regions: list[pd.DataFrame] = []
        dataset_joint_surfaces: list[pd.DataFrame] = []
        dataset_joint_regions: list[pd.DataFrame] = []
        dataset_folds: list[pd.DataFrame] = []
        dataset_benchmark: list[pd.DataFrame] = []
        dataset_evidence: list[pd.DataFrame] = []
        dataset_experiments: list[pd.DataFrame] = []
        presence_completed: dict[str, set[str]] = {}
        for task in dataset.tasks:
            roles = load_feature_roles(config.discovery, task.task_id)
            current = task_frame(frame, task, roles)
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
            trace = select_benchmark_candidates(
                current,
                task,
                roles,
                fingerprint.summary,
                config,
                source_available,
                excluded_treatments,
            )
            candidate_features = trace["feature_name"].drop_duplicates().tolist()
            response_results: list[ResponseResult] = []
            joint_results: list[JointResponseResult] = []
            presence_completed[task.task_id] = set()
            composition_features = tuple(
                feature for feature, role in roles.items() if role == "composition" and feature in current
            )
            for feature in candidate_features:
                role = roles[feature]
                rule = resolve_treatment_rule(dataset, feature, role)
                encoded = encode_treatment(current, feature, role, rule, composition_features)
                controls = _controls(current, roles, feature, rule)
                sources = ",".join(
                    sorted(set(trace.loc[trace["feature_name"] == feature, "selection_source"].astype(str)))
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
                            if resolve_treatment_rule(dataset, name, member_role).shared_presence_group == group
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
                        JointResponseResult(
                            pd.DataFrame(),
                            pd.DataFrame(
                                [{
                                    "task_id": task.task_id,
                                    "feature_x": feature_x,
                                    "feature_y": feature_y,
                                    "n": 0,
                                    "status": "not_selected_by_stable_wax",
                                }]
                            ),
                            pd.DataFrame(),
                        )
                    )
                    continue
                rule_x = resolve_treatment_rule(dataset, feature_x, roles[feature_x])
                rule_y = resolve_treatment_rule(dataset, feature_y, roles[feature_y])
                encoded_x = encode_treatment(
                    current, feature_x, roles[feature_x], rule_x, composition_features
                )
                encoded_y = encode_treatment(
                    current, feature_y, roles[feature_y], rule_y, composition_features
                )
                joint_controls = tuple(
                    name
                    for name in roles
                    if name in current and name not in {feature_x, feature_y}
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
            response_summary = _concat([result.summary for result in response_results])
            curves = _concat([result.curve for result in response_results])
            bootstrap = _concat([result.bootstrap for result in response_results])
            source = _concat([result.source_sensitivity for result in response_results])
            folds = _concat([result.fold_assignments for result in response_results])
            joint_surface = _concat([result.surface for result in joint_results])
            joint_summary = _concat([result.summary for result in joint_results])
            joint_bootstrap = _concat([result.bootstrap for result in joint_results])
            regions = build_local_regions(
                curves[~curves["feature_name"].str.endswith("__presence")]
                if not curves.empty
                else curves,
                fingerprint.summary,
                trace,
                minimum_source_stability=config.estimator.minimum_direction_stability,
            )
            benchmark = summarize_benchmark(trace, response_summary, regions)
            joint_regions = build_joint_regions(joint_surface, fingerprint.summary)
            evidence = build_evidence_summary(fingerprint.summary, response_summary, regions)
            experiment_candidates = build_experiment_candidates(regions, evidence)
            task_dir = dataset_root / "source_data" / task.task_id
            for table, name in [
                (fingerprint.threshold_details, "performance_threshold_summary.csv"),
                (fingerprint.summary, "wax_persistence_summary.csv"),
                (trace, "candidate_trace.csv"),
                (response_summary, "causal_effect_summary.csv"),
                (curves, "dose_response_summary.csv"),
                (bootstrap, "bootstrap_effects.csv"),
                (source, "source_stability.csv"),
                (folds, "fold_assignments.csv"),
                (regions, "local_design_regions.csv"),
                (joint_surface, "joint_response_surfaces.csv"),
                (joint_summary, "joint_response_summary.csv"),
                (joint_bootstrap, "joint_bootstrap_summary.csv"),
                (joint_regions, "joint_design_regions.csv"),
                (benchmark, "candidate_benchmark.csv"),
                (evidence, "evidence_summary.csv"),
                (experiment_candidates, "experiment_candidates.csv"),
            ]:
                _atomic_csv(table, task_dir / name)
            figure_dir = dataset_root / "figures" / task.task_id
            plot_persistence(fingerprint.summary, figure_dir / f"figure_{task.task_id}_multithreshold_persistence.png", task.task_id, config.dpi)
            plot_fingerprint(fingerprint.summary, figure_dir / f"figure_{task.task_id}_wax_fingerprint.png", task.task_id, config.dpi)
            plot_dose_responses(curves, figure_dir / f"figure_{task.task_id}_causal_dose_response.png", task.task_id, config.dpi)
            plot_regions(regions, figure_dir / f"figure_{task.task_id}_local_design_regions.png", task.task_id, config.dpi)
            plot_benchmark(benchmark, figure_dir / f"figure_{task.task_id}_candidate_benchmark.png", task.task_id, config.dpi)
            plot_joint_surface(joint_surface, figure_dir / f"figure_{task.task_id}_joint_response_surface.png", task.task_id, config.dpi)
            dataset_thresholds.append(fingerprint.threshold_details)
            dataset_wax.append(fingerprint.summary)
            dataset_trace.append(trace)
            dataset_response_summary.append(response_summary)
            dataset_curves.append(curves)
            dataset_bootstrap.append(bootstrap)
            dataset_source.append(source)
            dataset_folds.append(folds)
            dataset_regions.append(regions)
            dataset_joint_surfaces.append(joint_surface)
            dataset_joint_regions.append(joint_regions)
            dataset_benchmark.append(benchmark)
            dataset_evidence.append(evidence)
            dataset_experiments.append(experiment_candidates)
            all_evidence.append(evidence)
            task_statistics[task.task_id] = {
                "dataset_id": dataset.dataset_id,
                "n": len(current),
                "stable_wax_candidates": int(fingerprint.summary["stable_wax_candidate"].sum()),
                "estimated_candidates": len(candidate_features),
                "wax_causal_regions": int((regions.get("status", pd.Series(dtype=str)) == "wax_causal_candidate").sum()),
                "source_validation": "available" if source_available else "unavailable",
            }
        thresholds = _concat(dataset_thresholds)
        wax = _concat(dataset_wax)
        trace = _concat(dataset_trace)
        response_summary = _concat(dataset_response_summary)
        curves = _concat(dataset_curves)
        bootstrap = _concat(dataset_bootstrap)
        source = _concat(dataset_source)
        folds = _concat(dataset_folds)
        regions = _concat(dataset_regions)
        joint_surfaces = _concat(dataset_joint_surfaces)
        joint_regions = _concat(dataset_joint_regions)
        benchmark = _concat(dataset_benchmark)
        dataset_evidence_summary = _concat(dataset_evidence)
        experiment_candidates = _concat(dataset_experiments)
        pareto_frames: list[pd.DataFrame] = []
        if len(dataset.tasks) >= 2:
            for first_index, first in enumerate(dataset.tasks):
                for second in dataset.tasks[first_index + 1 :]:
                    pareto_frames.append(
                        build_pareto_regions(curves, first.task_id, second.task_id, first.objective, second.objective)
                    )
        pareto = _concat(pareto_frames)
        extensions = extension_status(dataset, frame)
        plot_pareto(pareto, dataset_root / "figures" / "all_tasks" / f"figure_{dataset.dataset_id}_pareto_regions.png", dataset.dataset_id, config.dpi)
        dataset_tables = [
            (thresholds, "performance_threshold_summary.csv"),
            (wax, "wax_persistence_summary.csv"),
            (wax[wax.get("stable_wax_candidate", False)].copy() if not wax.empty else wax, "wax_candidate_fingerprints.csv"),
            (response_summary, "causal_effect_summary.csv"),
            (curves, "dose_response_summary.csv"),
            (regions, "local_design_regions.csv"),
            (joint_surfaces, "joint_response_surfaces.csv"),
            (joint_regions, "joint_design_regions.csv"),
            (benchmark, "candidate_benchmark.csv"),
            (source, "source_stability.csv"),
            (folds, "fold_assignments.csv"),
            (pareto, "pareto_regions.csv"),
            (extensions, "extension_status.csv"),
            (dataset_evidence_summary, "evidence_summary.csv"),
            (experiment_candidates, "experiment_candidates.csv"),
            (bootstrap, "bootstrap_effects.csv"),
        ]
        for table, name in dataset_tables:
            _atomic_csv(table, dataset_root / name)
        _atomic_text(dataset_root / "resolved_config.yaml", yaml.safe_dump(_dataset_config_dict(dataset), sort_keys=False, allow_unicode=True))
        dataset_statistics = {
            "analysis_name": ANALYSIS_NAME,
            "dataset_id": dataset.dataset_id,
            "tasks": {
                task.task_id: task_statistics[task.task_id] for task in dataset.tasks
            },
            "evidence_grade_counts": (
                dataset_evidence_summary["evidence_grade"].value_counts().to_dict()
                if not dataset_evidence_summary.empty
                else {}
            ),
        }
        _atomic_text(
            dataset_root / "statistics.json",
            json.dumps(dataset_statistics, ensure_ascii=False, indent=2),
        )
        _write_docs(dataset_root, dataset_statistics)
        _write_manifest(dataset_root, config, dataset_statistics)
        all_thresholds.append(thresholds)
        all_wax.append(wax)
        all_trace.append(trace)
        all_response_summary.append(response_summary)
        all_curves.append(curves)
        all_bootstrap.append(bootstrap)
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
    trace = _concat(all_trace)
    response_summary = _concat(all_response_summary)
    curves = _concat(all_curves)
    bootstrap = _concat(all_bootstrap)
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
        "evidence_grade_counts": evidence["evidence_grade"].value_counts().to_dict() if not evidence.empty else {},
        "stable_wax_task_feature_rows": int(wax["stable_wax_candidate"].sum()) if not wax.empty else 0,
        "wax_causal_candidate_regions": int((regions.get("status", pd.Series(dtype=str)) == "wax_causal_candidate").sum()),
        "limitations": [
            "WaX is a high-performance distribution discovery method, not a causal estimator",
            "dose-response estimates are observational and require controlled experimental confirmation",
            "mechanism and active-learning stages remain unavailable without mediator or feedback data",
            "production configs use an exploratory all-other-active adjustment strategy unless explicit adjustment columns are supplied",
            "candidate discovery and causal estimation reuse the same observational database, so response evidence is post-selection and exploratory",
        ],
    }
    root_tables = [
        (thresholds, "performance_threshold_summary.csv"),
        (wax, "wax_persistence_summary.csv"),
        (wax[wax.get("stable_wax_candidate", False)].copy() if not wax.empty else wax, "wax_candidate_fingerprints.csv"),
        (response_summary, "causal_effect_summary.csv"),
        (curves, "dose_response_summary.csv"),
        (regions, "local_design_regions.csv"),
        (joint_surfaces, "joint_response_surfaces.csv"),
        (joint_regions, "joint_design_regions.csv"),
        (benchmark, "candidate_benchmark.csv"),
        (source, "source_stability.csv"),
        (folds, "fold_assignments.csv"),
        (pareto, "pareto_regions.csv"),
        (evidence, "evidence_summary.csv"),
        (extensions, "extension_status.csv"),
        (experiment_candidates, "experiment_candidates.csv"),
        (trace, "candidate_trace.csv"),
        (bootstrap, "bootstrap_effects.csv"),
    ]
    for table, name in root_tables:
        _atomic_csv(table, root / name)
    plot_all_tasks(evidence, root / "figures" / "all_tasks" / "figure_all_tasks_evidence_summary.png", config.dpi)
    _atomic_text(root / "statistics.json", json.dumps(statistics, ensure_ascii=False, indent=2))
    _atomic_text(root / "resolved_config.yaml", yaml.safe_dump({"analysis_name": config.analysis_name, "datasets": [_dataset_config_dict(item) for item in config.datasets]}, sort_keys=False, allow_unicode=True))
    _write_docs(root, statistics)
    _write_manifest(root, config, statistics)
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
