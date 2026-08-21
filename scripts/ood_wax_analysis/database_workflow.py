from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Iterable

import numpy as np
import pandas as pd

from .duckdb_store import DuckDBStore
from .predictions import PredictionCatalog, load_aligned_predictions
from .splits import discover_split_jobs, load_split_frames
from .statistics import correlation_analysis, mediation_analysis
from .local_support import build_local_support_metrics
from .task_scope import apply_task_scope, load_task_scope, normalized_subset
from .wax_compute import build_preprocessing_table, build_wax_tables, compute_or_load_wax

if TYPE_CHECKING:
    from .workflow import WorkflowConfig


def _effective_alpha(config: WorkflowConfig) -> float:
    value = config.settings.alpha
    return float(config.settings.p if value is None else value)


def _effective_beta(config: WorkflowConfig) -> float:
    value = config.settings.beta
    return float(min(config.settings.p + 2.0, config.settings.q) if value is None else value)


def _relative_error(y_true: pd.Series, y_pred: pd.Series) -> pd.Series:
    denominator = y_true.abs().replace(0.0, np.nan)
    return (y_pred - y_true).abs() / denominator


def run_database_workflow(config: WorkflowConfig) -> Path:
    if config.database is None:
        raise ValueError("--database is required for the DuckDB output backend")
    if not config.analysis_id:
        raise ValueError("--analysis-id is required for the DuckDB output backend")
    jobs = discover_split_jobs(
        config.splits_root,
        project_root=config.project_root,
        modes=config.modes,
        alloys=config.alloys,
        targets=config.targets,
        strategies=config.strategies,
        folds=config.folds,
    )
    scope = load_task_scope(config.task_scope)
    jobs = apply_task_scope(jobs, scope)
    index_path = config.ood_root / "summary" / "predictions_index.csv"
    catalog = PredictionCatalog.from_index(
        index_path,
        ood_root=config.ood_root,
        models=config.models,
    )
    models: Iterable[str] = config.models or catalog.models
    model_list = tuple(models)
    cache_dir = config.output_dir / "_wax_cache"
    scope_payload = {
        "included_tasks": sorted(scope.included_tasks),
        "excluded_tasks": sorted(scope.excluded_tasks),
    }
    failed = False
    with DuckDBStore(config.database) as store:
        store.prepare_analysis(
            analysis_id=config.analysis_id,
            settings=config.settings.as_dict(),
            effective_alpha=_effective_alpha(config),
            effective_beta=_effective_beta(config),
            bootstrap=config.bootstrap,
            min_inference_n=config.min_inference_n,
            random_state=config.random_state,
            task_scope=scope_payload,
            replace=config.replace_run,
            dry_run=config.dry_run,
        )
        for model in model_list:
            store.upsert_model(model)

        for job_index, job in enumerate(jobs, start=1):
            print(f"[{job_index}/{len(jobs)}] {job.key}", flush=True)
            train, test = load_split_frames(job)
            store.upsert_split(job, train, test)
            aligned_by_model: dict[str, tuple[pd.DataFrame, object]] = {}
            for model in model_list:
                try:
                    aligned, candidate = load_aligned_predictions(job, model, catalog, test)
                    aligned_by_model[model] = (aligned, candidate)
                    if config.dry_run:
                        existing_status = store.coverage_status(config.analysis_id, job.key, model)
                        if existing_status != "analyzed":
                            store.write_coverage(
                                analysis_id=config.analysis_id,
                                job=job,
                                model=model,
                                status="available",
                                prediction_path=candidate.relative_path,
                            )
                except (FileNotFoundError, ValueError, OSError) as exc:
                    store.write_coverage(
                        analysis_id=config.analysis_id,
                        job=job,
                        model=model,
                        status="unavailable",
                        message=str(exc),
                    )
            if config.dry_run or not aligned_by_model:
                continue

            try:
                if store.has_wax(config.analysis_id, job.key) and not config.force:
                    wax_samples, wax_features = store.load_wax_tables(config.analysis_id, job.key)
                    cache_hit = True
                else:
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
                    wax_samples = wax_samples.merge(
                        support, on="sample_id", validate="one_to_one"
                    )
                    preprocessing = build_preprocessing_table(job, computation)
                    wax_samples["test_subset"] = wax_samples["test_subset"].map(normalized_subset)
                    store.write_wax(
                        config.analysis_id,
                        job.key,
                        wax_samples,
                        wax_features,
                        preprocessing,
                    )
                    cache_hit = computation.cache_hit
            except Exception as exc:
                failed = True
                for model, (_, candidate) in aligned_by_model.items():
                    store.write_coverage(
                        analysis_id=config.analysis_id,
                        job=job,
                        model=model,
                        status="failed",
                        prediction_path=candidate.relative_path,
                        message=f"WaX computation failed: {exc}",
                    )
                continue

            for model, (predictions, candidate) in aligned_by_model.items():
                if (
                    store.coverage_status(config.analysis_id, job.key, model) == "analyzed"
                    and not config.force
                ):
                    continue
                try:
                    samples = wax_samples.merge(predictions, on="sample_id", validate="one_to_one")
                    samples["absolute_error"] = (samples["y_pred"] - samples["y_true"]).abs()
                    samples["relative_error"] = _relative_error(
                        samples["y_true"], samples["y_pred"]
                    )
                    correlations = correlation_analysis(samples, wax_features)
                    mediation = mediation_analysis(
                        samples,
                        wax_features,
                        iterations=config.bootstrap,
                        min_n=config.min_inference_n,
                        random_state=config.random_state,
                    )
                    store.write_model_analysis(
                        analysis_id=config.analysis_id,
                        job=job,
                        model=model,
                        prediction_path=candidate.relative_path,
                        samples=samples,
                        correlations=correlations,
                        mediation=mediation,
                    )
                    if cache_hit:
                        store.connection.execute(
                            "UPDATE coverage SET message = 'cache_hit' "
                            "WHERE analysis_id = ? AND split_id = ? AND model_id = ?",
                            [config.analysis_id, job.key, model],
                        )
                except Exception as exc:
                    failed = True
                    store.write_coverage(
                        analysis_id=config.analysis_id,
                        job=job,
                        model=model,
                        status="failed",
                        prediction_path=candidate.relative_path,
                        message=str(exc),
                    )
        if config.dry_run:
            analyzed_count = store.connection.execute(
                "SELECT COUNT(*) FROM coverage WHERE analysis_id = ? AND status = 'analyzed'",
                [config.analysis_id],
            ).fetchone()[0]
            final_status = "partial" if analyzed_count else "dry_run"
        else:
            final_status = "partial" if failed else "complete"
        store.finalize_analysis(config.analysis_id, final_status)
        if config.strict:
            failures = store.connection.execute(
                """
                SELECT COUNT(*) FROM coverage
                WHERE analysis_id = ? AND status NOT IN ('available', 'analyzed')
                """,
                [config.analysis_id],
            ).fetchone()[0]
            if failures:
                raise RuntimeError(
                    f"strict mode found {failures} unavailable or failed combinations"
                )
    return Path(config.database)
