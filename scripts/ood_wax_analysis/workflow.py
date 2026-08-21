from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from .plotting import write_analysis_plots
from .predictions import PredictionCatalog, load_aligned_predictions
from .reporting import write_csv, write_job_report, write_json, write_run_report
from .splits import SplitJob, discover_split_jobs, load_split_frames
from .statistics import correlation_analysis, mediation_analysis
from .local_support import build_local_support_metrics
from .wax_compute import WaxSettings, build_wax_tables, compute_or_load_wax


@dataclass(frozen=True, slots=True)
class WorkflowConfig:
    project_root: Path
    splits_root: Path
    ood_root: Path
    output_dir: Path
    settings: WaxSettings
    models: tuple[str, ...] | None = None
    modes: tuple[str, ...] | None = None
    alloys: tuple[str, ...] | None = None
    targets: tuple[str, ...] | None = None
    strategies: tuple[str, ...] | None = None
    folds: tuple[int, ...] | None = None
    bootstrap: int = 2_000
    min_inference_n: int = 20
    random_state: int = 42
    force: bool = False
    strict: bool = False
    dry_run: bool = False
    output_backend: str = "files"
    database: Path | None = None
    analysis_id: str | None = None
    task_scope: Path | None = None
    static_plots: bool = True
    replace_run: bool = False


def _effective_alpha(settings: WaxSettings) -> float:
    return float(settings.p if settings.alpha is None else settings.alpha)


def _effective_beta(settings: WaxSettings) -> float:
    return float(min(settings.p + 2.0, settings.q) if settings.beta is None else settings.beta)


def settings_slug(settings: WaxSettings) -> str:
    """Return a readable, hash-free identity for one complete WaX method."""

    alpha = "auto" if settings.alpha is None else f"{settings.alpha:g}"
    beta = "auto" if settings.beta is None else f"{settings.beta:g}"
    attribution = (
        "cc"
        if settings.attribution_mode == "coupling_conditioned"
        else f"gradient_a{alpha}_b{beta}"
    )
    reg = "" if settings.reg is None else f"_r{settings.reg:g}"
    return (
        f"p{settings.p:g}_q{settings.q:g}_{attribution}_{settings.fit_scope}_"
        f"{settings.scaler}_{settings.missing}_vfa{settings.variance_floor_abs:g}_"
        f"vfr{settings.variance_floor_rel:g}_{settings.solver}{reg}_i{settings.max_iter}"
    )


def _safe_part(value: object) -> str:
    text = str(value).strip()
    for character in '<>:"/\\|?*':
        text = text.replace(character, "_")
    return text.strip(". ") or "unnamed"


def _job_output_dir(root: Path, job: SplitJob, model: str) -> Path:
    fold = "single" if job.fold_index is None else f"fold_{job.fold_index}"
    parts = (
        job.mode,
        model,
        job.alloy,
        job.dataset,
        job.target,
        job.strategy,
        fold,
    )
    output = root
    for part in parts:
        output /= _safe_part(part)
    return output


def _metadata(
    job: SplitJob, model: str, prediction_path: str, settings: WaxSettings
) -> dict[str, Any]:
    return {
        "mode": job.mode,
        "model": model,
        "alloy": job.alloy,
        "dataset": job.dataset,
        "target": job.target,
        "strategy": job.strategy,
        "scenario": job.scenario,
        "fold": "single" if job.fold_index is None else job.fold_index,
        "p": settings.p,
        "q": settings.q,
        "alpha": _effective_alpha(settings),
        "beta": _effective_beta(settings),
        "solver": settings.solver,
        "reg": settings.reg,
        "scaler": settings.scaler,
        "missing": settings.missing,
        "fit_scope": settings.fit_scope,
        "variance_floor_abs": settings.variance_floor_abs,
        "variance_floor_rel": settings.variance_floor_rel,
        "attribution_mode": settings.attribution_mode,
        "max_iter": settings.max_iter,
        "prediction_path": prediction_path,
    }


def _attach_metadata(frame: pd.DataFrame, metadata: dict[str, Any]) -> pd.DataFrame:
    output = frame.copy()
    for key, value in reversed(list(metadata.items())):
        output.insert(0, key, value)
    return output


def _relative_error(y_true: pd.Series, y_pred: pd.Series) -> pd.Series:
    denominator = y_true.abs().replace(0.0, np.nan)
    return (y_pred - y_true).abs() / denominator


def _fold_summary_correlations(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame()
    keys = [
        "mode",
        "model",
        "alloy",
        "dataset",
        "target",
        "strategy",
        "scope",
        "relation",
        "feature",
        "role",
    ]
    records: list[dict[str, Any]] = []
    for values, group in frame.groupby(keys, dropna=False, sort=True):
        effects = pd.to_numeric(group["spearman_r"], errors="coerce").dropna()
        if effects.empty:
            continue
        positive = float((effects > 0).mean())
        records.append(
            {
                **dict(zip(keys, values)),
                "fold_results": len(effects),
                "spearman_median": effects.median(),
                "spearman_q25": effects.quantile(0.25),
                "spearman_q75": effects.quantile(0.75),
                "direction_consistency": max(positive, 1.0 - positive),
                "significant_results": int(
                    (pd.to_numeric(group["spearman_q"], errors="coerce") < 0.05).sum()
                ),
            }
        )
    return pd.DataFrame.from_records(records)


def _fold_summary_mediation(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty or "status" not in frame:
        return pd.DataFrame()
    valid = frame[frame["status"] == "ok"]
    if valid.empty:
        return pd.DataFrame()
    keys = ["mode", "model", "alloy", "dataset", "target", "strategy", "scope", "feature", "role"]
    records: list[dict[str, Any]] = []
    for values, group in valid.groupby(keys, dropna=False, sort=True):
        effects = pd.to_numeric(group["indirect_effect"], errors="coerce").dropna()
        if effects.empty:
            continue
        positive = float((effects > 0).mean())
        records.append(
            {
                **dict(zip(keys, values)),
                "fold_results": len(effects),
                "indirect_median": effects.median(),
                "indirect_q25": effects.quantile(0.25),
                "indirect_q75": effects.quantile(0.75),
                "direction_consistency": max(positive, 1.0 - positive),
                "significant_results": int(
                    (pd.to_numeric(group["indirect_q"], errors="coerce") < 0.05).sum()
                ),
            }
        )
    return pd.DataFrame.from_records(records)


def _write_aggregate_outputs(
    run_root: Path,
    coverage_records: list[dict[str, Any]],
    correlations: list[pd.DataFrame],
    mediation: list[pd.DataFrame],
    *,
    settings: WaxSettings,
    dry_run: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    coverage = pd.DataFrame.from_records(coverage_records)
    correlation_frame = (
        pd.concat(correlations, ignore_index=True) if correlations else pd.DataFrame()
    )
    mediation_frame = pd.concat(mediation, ignore_index=True) if mediation else pd.DataFrame()
    write_csv(coverage, run_root / "coverage.csv")
    failures = coverage[~coverage["status"].isin({"available", "analyzed", "skipped_existing"})]
    write_csv(failures, run_root / "failures.csv")
    if not dry_run:
        write_csv(correlation_frame, run_root / "correlations_all.csv")
        write_csv(mediation_frame, run_root / "mediation_all.csv")
        write_csv(
            _fold_summary_correlations(correlation_frame),
            run_root / "correlations_fold_summary.csv",
        )
        write_csv(_fold_summary_mediation(mediation_frame), run_root / "mediation_fold_summary.csv")
    write_run_report(
        run_root / "report.md",
        settings=settings.as_dict(),
        coverage=coverage,
        correlations=correlation_frame,
        mediation=mediation_frame,
        dry_run=dry_run,
    )
    return coverage, correlation_frame, mediation_frame


def run_workflow(config: WorkflowConfig) -> Path:
    if config.output_backend == "duckdb":
        from .database_workflow import run_database_workflow

        return run_database_workflow(config)
    if config.output_backend != "files":
        raise ValueError(f"unsupported output backend: {config.output_backend}")
    jobs = discover_split_jobs(
        config.splits_root,
        project_root=config.project_root,
        modes=config.modes,
        alloys=config.alloys,
        targets=config.targets,
        strategies=config.strategies,
        folds=config.folds,
    )
    index_path = config.ood_root / "summary" / "predictions_index.csv"
    catalog = PredictionCatalog.from_index(
        index_path,
        ood_root=config.ood_root,
        models=config.models,
    )
    models: Iterable[str] = config.models or catalog.models
    run_root = config.output_dir / settings_slug(config.settings)
    run_root.mkdir(parents=True, exist_ok=True)
    write_json(
        run_root / "run_config.json",
        {
            "settings": config.settings.as_dict(),
            "effective_alpha": _effective_alpha(config.settings),
            "effective_beta": _effective_beta(config.settings),
            "bootstrap": config.bootstrap,
            "min_inference_n": config.min_inference_n,
            "random_state": config.random_state,
            "dry_run": config.dry_run,
        },
    )

    coverage_records: list[dict[str, Any]] = []
    all_correlations: list[pd.DataFrame] = []
    all_mediation: list[pd.DataFrame] = []
    cache_dir = config.output_dir / "_wax_cache"

    for job in jobs:
        train, test = load_split_frames(job)
        aligned_by_model: dict[str, tuple[pd.DataFrame, Any]] = {}
        for model in models:
            base = {"job_key": job.key, "model": model, "mode": job.mode}
            try:
                aligned, candidate = load_aligned_predictions(job, model, catalog, test)
                aligned_by_model[model] = (aligned, candidate)
                if config.dry_run:
                    coverage_records.append(
                        {
                            **base,
                            "status": "available",
                            "prediction_path": candidate.relative_path,
                            "message": "",
                        }
                    )
            except (FileNotFoundError, ValueError, OSError) as exc:
                coverage_records.append(
                    {**base, "status": "unavailable", "prediction_path": "", "message": str(exc)}
                )
        if config.dry_run or not aligned_by_model:
            continue

        try:
            computation = compute_or_load_wax(
                job,
                train,
                test,
                config.settings,
                cache_dir=cache_dir,
                force=config.force,
            )
            wax_samples, wax_features = build_wax_tables(job, test, computation)
            support = build_local_support_metrics(
                train,
                test,
                target=job.target,
                computation=computation,
            )
            wax_samples = wax_samples.merge(support, on="sample_id", validate="one_to_one")
        except Exception as exc:
            for model in aligned_by_model:
                coverage_records.append(
                    {
                        "job_key": job.key,
                        "model": model,
                        "mode": job.mode,
                        "status": "failed",
                        "prediction_path": aligned_by_model[model][1].relative_path,
                        "message": f"WaX computation failed: {exc}",
                    }
                )
            continue

        for model, (predictions, candidate) in aligned_by_model.items():
            directory = _job_output_dir(run_root, job, model)
            metadata = _metadata(job, model, candidate.relative_path, config.settings)
            correlations_path = directory / "correlations.csv"
            mediation_path = directory / "mediation.csv"
            if correlations_path.is_file() and mediation_path.is_file() and not config.force:
                existing_correlations = pd.read_csv(correlations_path)
                existing_mediation = pd.read_csv(mediation_path)
                all_correlations.append(existing_correlations)
                all_mediation.append(existing_mediation)
                coverage_records.append(
                    {
                        "job_key": job.key,
                        "model": model,
                        "mode": job.mode,
                        "status": "skipped_existing",
                        "prediction_path": candidate.relative_path,
                        "message": "",
                    }
                )
                continue
            try:
                directory.mkdir(parents=True, exist_ok=True)
                samples = wax_samples.merge(predictions, on="sample_id", validate="one_to_one")
                samples["absolute_error"] = (samples["y_pred"] - samples["y_true"]).abs()
                samples["relative_error"] = _relative_error(samples["y_true"], samples["y_pred"])
                samples["zero_true_target"] = samples["y_true"].eq(0.0)
                features = wax_features.copy()
                correlations = correlation_analysis(samples, features)
                mediation = mediation_analysis(
                    samples,
                    features,
                    iterations=config.bootstrap,
                    min_n=config.min_inference_n,
                    random_state=config.random_state,
                )
                samples_output = _attach_metadata(samples, metadata)
                features_output = _attach_metadata(
                    features.merge(
                        samples[["sample_id", "relative_error"]],
                        on="sample_id",
                        validate="many_to_one",
                    ),
                    metadata,
                )
                correlations_output = _attach_metadata(correlations, metadata)
                mediation_output = _attach_metadata(mediation, metadata)
                write_csv(samples_output, directory / "samples.csv")
                write_csv(features_output, directory / "sample_feature_wax.csv")
                write_csv(correlations_output, correlations_path)
                write_csv(mediation_output, mediation_path)
                if config.static_plots:
                    write_analysis_plots(
                        samples,
                        features,
                        correlations,
                        directory / "plots",
                        title=f"{model} | {job.alloy} | {job.target} | {job.strategy}",
                    )
                write_job_report(
                    directory / "report.md",
                    metadata=metadata,
                    samples=samples,
                    correlations=correlations,
                    mediation=mediation,
                )
                all_correlations.append(correlations_output)
                all_mediation.append(mediation_output)
                coverage_records.append(
                    {
                        "job_key": job.key,
                        "model": model,
                        "mode": job.mode,
                        "status": "analyzed",
                        "prediction_path": candidate.relative_path,
                        "message": "cache_hit" if computation.cache_hit else "",
                    }
                )
            except Exception as exc:
                coverage_records.append(
                    {
                        "job_key": job.key,
                        "model": model,
                        "mode": job.mode,
                        "status": "failed",
                        "prediction_path": candidate.relative_path,
                        "message": str(exc),
                    }
                )

    coverage, _, _ = _write_aggregate_outputs(
        run_root,
        coverage_records,
        all_correlations,
        all_mediation,
        settings=config.settings,
        dry_run=config.dry_run,
    )
    failed = coverage[~coverage["status"].isin({"available", "analyzed", "skipped_existing"})]
    if config.strict and not failed.empty:
        raise RuntimeError(
            f"strict mode found {len(failed)} unavailable or failed job/model combinations"
        )
    return run_root
