"""CLI runner for the multi-model OOD benchmark (Approach B vs numeric/TabPFN/LLM-Prop)."""

from __future__ import annotations

import argparse
import gzip
import json
import platform
import sqlite3
import time
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from joblib import delayed

from model import RyWeightedEnsembleRegressor, fit_model
from scripts._shared.io import atomic_csv, atomic_json
from scripts._shared.parallel import DEFAULT_JOBS, add_jobs_argument, run_parallel, validate_jobs
from scripts.benchmarks.model_comparison.evaluate import (
    compute_metrics,
    paired_comparisons,
    summarize_across_tasks,
    summarize_metrics,
)
from scripts.benchmarks.model_comparison.plot import render_benchmark_figures
from scripts.benchmarks.model_comparison.splits import TaskData, build_splits, load_task_data

_DEFAULT_FIT_MODEL = fit_model


def _is_gpu_model(spec: dict[str, Any]) -> bool:
    name = str(spec.get("name", ""))
    if name not in {"llmprop", "tabpfn_local"}:
        return False
    device = str(spec.get("parameters", {}).get("device", "auto")).lower()
    if device.startswith("cuda"):
        return True
    if device != "auto":
        return False
    try:
        import torch

        return bool(torch.cuda.is_available())
    except ImportError:
        return False


def _effective_cell_jobs(spec: dict[str, Any], requested_jobs: int) -> int:
    if fit_model is not _DEFAULT_FIT_MODEL:
        return 1
    if _is_gpu_model(spec):
        return 1
    name = str(spec.get("name", ""))
    if name == "few_shot":
        return 1
    if name in {"tabpfn_api_2_5", "tabpfn_numeric", "tabpfn_text"}:
        return min(requested_jobs, 4)
    return requested_jobs


def _run_benchmark_cell(
    *,
    task_id: str,
    model_id: str,
    model_family: str,
    spec: dict[str, Any],
    seed: int,
    split_name: str,
    train_x: pd.DataFrame,
    test_x: pd.DataFrame,
    train_y: np.ndarray,
    test_y: np.ndarray,
    train_ids: list[str],
    test_ids: list[str],
    skip_unavailable: bool,
) -> dict[str, Any]:
    try:
        t0 = time.perf_counter()
        fitted = fit_model(spec, train_x, train_y, sample_ids=train_ids, seed=seed)
        fit_sec = time.perf_counter() - t0
        t1 = time.perf_counter()
        dist = fitted.predict_distribution(test_x)
        pred_sec = time.perf_counter() - t1
    except (ImportError, ValueError, RuntimeError) as exc:
        if skip_unavailable and _is_optional_dependency_or_credential_error(exc):
            return {
                "status": "skipped_unavailable_backend",
                "detail": f"{type(exc).__name__}: {exc}",
                "task_id": task_id,
                "model_id": model_id,
                "seed": seed,
                "evaluation_split": split_name,
            }
        raise

    metrics = compute_metrics(test_y, dist.mean, float(np.std(train_y, ddof=1)))
    metric_row = {
        "task_id": task_id,
        "seed": seed,
        "evaluation_split": split_name,
        "model_id": model_id,
        "model_family": model_family,
        "n_test": len(test_y),
        "fit_seconds": fit_sec,
        "predict_seconds": pred_sec,
        **metrics,
    }
    std_vals = (
        np.full(len(test_y), np.nan)
        if dist.std is None
        else np.asarray(dist.std, dtype=float)
    )
    pred_records = [
        {
            "seed": seed,
            "evaluation_split": split_name,
            "sample_id": sid,
            "target": float(yt),
            "prediction": float(yp),
            "std": float(ys) if np.isfinite(ys) else np.nan,
            "fit_seconds": fit_sec,
            "predict_seconds": pred_sec,
        }
        for sid, yt, yp, ys in zip(test_ids, test_y, dist.mean, std_vals, strict=True)
    ]
    profile_records: list[dict[str, Any]] = []
    weight_rows: list[dict[str, Any]] = []
    if isinstance(fitted, RyWeightedEnsembleRegressor):
        profile = fitted.ry_error_profile().copy()
        profile.insert(0, "evaluation_split", split_name)
        profile.insert(0, "seed", seed)
        profile.insert(0, "model_id", model_id)
        profile.insert(0, "task_id", task_id)
        profile_records = profile.to_dict(orient="records")
        for idx, expert in enumerate(fitted.expert_specs):
            weight_rows.append(
                {
                    "task_id": task_id,
                    "model_id": model_id,
                    "seed": seed,
                    "evaluation_split": split_name,
                    "expert_index": idx,
                    "partition_name": expert["partition_name"],
                    "expert_label": expert["expert_label"],
                    "estimated_set_ry": float(fitted.last_estimated_ry),
                    "normalized_weight": float(fitted.last_batch_weights[idx, 0]),
                }
            )
    return {
        "status": "ok",
        "task_id": task_id,
        "model_id": model_id,
        "seed": seed,
        "evaluation_split": split_name,
        "metric_row": metric_row,
        "pred_records": pred_records,
        "profile_records": profile_records,
        "weight_rows": weight_rows,
    }


def _init_checkpoint_db(database: Path) -> None:
    with sqlite3.connect(database) as connection:
        connection.execute(
            "CREATE TABLE IF NOT EXISTS cells ("
            "task_id TEXT NOT NULL, "
            "model_id TEXT NOT NULL, "
            "seed INTEGER NOT NULL, "
            "evaluation_split TEXT NOT NULL, "
            "payload BLOB NOT NULL, "
            "PRIMARY KEY (task_id, model_id, seed, evaluation_split))"
        )


def _load_checkpoint_cells(
    database: Path, task_id: str, model_id: str
) -> dict[tuple[int, str], dict[str, Any]]:
    if not database.is_file():
        return {}
    loaded: dict[tuple[int, str], dict[str, Any]] = {}
    with sqlite3.connect(database) as connection:
        rows = connection.execute(
            "SELECT seed, evaluation_split, payload FROM cells "
            "WHERE task_id = ? AND model_id = ?",
            (task_id, model_id),
        ).fetchall()
    for seed, split_name, blob in rows:
        loaded[(int(seed), str(split_name))] = json.loads(gzip.decompress(blob).decode("utf-8"))
    return loaded


def _save_checkpoint_cell(database: Path, cell: dict[str, Any]) -> None:
    blob = gzip.compress(json.dumps(cell, allow_nan=True).encode("utf-8"), mtime=0)
    with sqlite3.connect(database) as connection:
        connection.execute(
            "INSERT OR REPLACE INTO cells (task_id, model_id, seed, evaluation_split, payload) "
            "VALUES (?, ?, ?, ?, ?)",
            (cell["task_id"], cell["model_id"], int(cell["seed"]), cell["evaluation_split"], blob),
        )


def run_benchmark(
    *,
    config_path: Path,
    output_dir: Path | None = None,
    task_filter: tuple[str, ...] | None = None,
    model_filter: tuple[str, ...] | None = None,
    seed_override: tuple[int, ...] | None = None,
    resume: bool = False,
    skip_unavailable: bool = True,
    jobs: int = DEFAULT_JOBS,
) -> dict[str, Any]:
    """Run all configured tasks, splits, seeds, and models and aggregate benchmark tables."""
    jobs = validate_jobs(jobs)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8-sig"))
    models_cfg_path = Path(config["models_config"])
    if not models_cfg_path.is_absolute():
        models_cfg_path = (Path.cwd() / models_cfg_path).resolve()
    models_cfg = yaml.safe_load(models_cfg_path.read_text(encoding="utf-8-sig"))

    resolved_output = (output_dir or Path(config["output"])).resolve()
    if resolved_output.exists() and any(resolved_output.iterdir()) and not resume:
        raise ValueError(
            f"Output directory is not empty: {resolved_output}. Pass --resume to continue."
        )
    resolved_output.mkdir(parents=True, exist_ok=True)

    seeds = tuple(int(s) for s in (seed_override or config["seeds"]))
    test_fraction = float(config.get("test_fraction", 0.20))
    extreme_tail_fraction = float(config.get("extreme_tail_fraction", 0.10))
    cluster_count = int(config.get("cluster_count", 5))
    split_names = tuple(config["split_names"])

    tasks = list(config["tasks"])
    if task_filter is not None:
        wanted_tasks = set(task_filter)
        tasks = [t for t in tasks if t["task_id"] in wanted_tasks]
    if not tasks:
        raise ValueError("No benchmark tasks selected")

    models = list(models_cfg["models"])
    if model_filter is not None:
        wanted_models = set(model_filter)
        models = [m for m in models if m["id"] in wanted_models]
    if not models:
        raise ValueError("No benchmark models selected")

    metric_rows: list[dict[str, Any]] = []
    status_rows: list[dict[str, Any]] = []
    weight_rows: list[dict[str, Any]] = []
    profile_frames: list[pd.DataFrame] = []
    task_manifests: list[dict[str, Any]] = []

    checkpoint_db = resolved_output / "checkpoint.sqlite"
    _init_checkpoint_db(checkpoint_db)

    raw_root = resolved_output / "raw"
    task_contexts: dict[str, dict[str, Any]] = {}
    model_states: dict[tuple[str, str], dict[str, Any]] = {}
    ordered_model_keys: list[tuple[str, str]] = []
    parallel_groups: dict[int, list[tuple[tuple[str, str], tuple[int, str], Any]]] = {}

    for task_cfg in tasks:
        task_data = load_task_data(task_cfg)
        task_manifests.append(
            {
                "task_id": task_data.task_id,
                "data_path": str(task_data.data_path),
                "data_sha256": task_data.data_sha256,
                "rows": len(task_data.y),
                "numeric_features": list(task_data.x_numeric.columns),
                "text_columns": [] if task_data.x_text is None else list(task_data.x_text.columns),
                "target_column": task_cfg["target_column"],
            }
        )
        task_dir = raw_root / task_data.task_id
        task_dir.mkdir(parents=True, exist_ok=True)

        membership_records: list[dict[str, Any]] = []
        split_cache: dict[int, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
        for seed in seeds:
            splits = build_splits(
                task_data.x_numeric,
                task_data.y,
                seed=seed,
                test_fraction=test_fraction,
                extreme_tail_fraction=extreme_tail_fraction,
                cluster_count=cluster_count,
                requested_splits=split_names,
            )
            split_cache[seed] = splits
            for split_name, (train_idx, test_idx) in splits.items():
                for role, idx in (("train", train_idx), ("test", test_idx)):
                    membership_records.extend(
                        {
                            "seed": seed,
                            "evaluation_split": split_name,
                            "role": role,
                            "sample_id": str(task_data.ids[i]),
                            "target": float(task_data.y[i]),
                        }
                        for i in idx
                    )
        atomic_csv(task_dir / "split_membership.csv", pd.DataFrame(membership_records))
        task_contexts[task_data.task_id] = {"data": task_data, "splits": split_cache, "dir": task_dir}

        expected_pairs = [(seed, split_name) for seed in seeds for split_name in split_names]
        expected_pair_set = set(expected_pairs)
        for model_entry in models:
            model_id = str(model_entry["id"])
            model_family = str(model_entry["family"])
            modality = str(model_entry["modality"])
            spec = dict(model_entry["specification"])
            pred_path = task_dir / f"predictions_{model_id}.csv"
            key = (task_data.task_id, model_id)
            ordered_model_keys.append(key)

            existing_df = pd.DataFrame()
            completed_csv_pairs: set[tuple[int, str]] = set()
            if resume and pred_path.exists():
                existing_df = pd.read_csv(pred_path)
                if not existing_df.empty:
                    completed_csv_pairs = {
                        (int(r.seed), str(r.evaluation_split))
                        for r in existing_df[["seed", "evaluation_split"]]
                        .drop_duplicates()
                        .itertuples(index=False)
                    }
            ckpt_cells = _load_checkpoint_cells(checkpoint_db, task_data.task_id, model_id) if resume else {}

            if completed_csv_pairs == expected_pair_set and not existing_df.empty:
                model_metric_rows: list[dict[str, Any]] = []
                model_profile_records: list[dict[str, Any]] = []
                model_weight_rows: list[dict[str, Any]] = []
                for (seed, split_name), part in existing_df.groupby(
                    ["seed", "evaluation_split"], sort=False
                ):
                    train_idx, _ = split_cache[int(seed)][str(split_name)]
                    y_train_std = float(np.std(task_data.y[train_idx], ddof=1))
                    m = compute_metrics(
                        part["target"].to_numpy(dtype=float),
                        part["prediction"].to_numpy(dtype=float),
                        y_train_std,
                    )
                    model_metric_rows.append(
                        {
                            "task_id": task_data.task_id,
                            "seed": int(seed),
                            "evaluation_split": str(split_name),
                            "model_id": model_id,
                            "model_family": model_family,
                            "n_test": len(part),
                            "fit_seconds": float(part["fit_seconds"].iloc[0]),
                            "predict_seconds": float(part["predict_seconds"].iloc[0]),
                            **m,
                        }
                    )
                    if (int(seed), str(split_name)) in ckpt_cells:
                        c = ckpt_cells[(int(seed), str(split_name))]
                        model_profile_records.extend(c.get("profile_records", []))
                        model_weight_rows.extend(c.get("weight_rows", []))
                model_states[key] = {
                    "status": "resumed_from_cache",
                    "detail": "",
                    "pred_path": pred_path,
                    "flushed": True,
                    "expected_pairs": expected_pairs,
                    "cells": {},
                    "metric_rows": model_metric_rows,
                    "profile_records": model_profile_records,
                    "weight_rows": model_weight_rows,
                }
                continue

            model_input = _select_modality_frame(task_data, modality)
            if model_input is None:
                model_states[key] = {
                    "status": "skipped_no_text_column",
                    "detail": f"modality={modality} requires text_columns",
                    "pred_path": pred_path,
                    "flushed": True,
                    "expected_pairs": expected_pairs,
                    "cells": {},
                    "metric_rows": [],
                    "profile_records": [],
                    "weight_rows": [],
                }
                continue

            cells: dict[tuple[int, str], dict[str, Any]] = {}
            missing_pairs: list[tuple[int, str]] = []
            for seed, split_name in expected_pairs:
                pair = (seed, split_name)
                if pair in ckpt_cells:
                    cells[pair] = ckpt_cells[pair]
                elif pair in completed_csv_pairs:
                    train_idx, _ = split_cache[seed][split_name]
                    train_y = task_data.y[train_idx]
                    part = existing_df.loc[
                        existing_df["seed"].eq(seed)
                        & existing_df["evaluation_split"].eq(split_name)
                    ]
                    m = compute_metrics(
                        part["target"].to_numpy(dtype=float),
                        part["prediction"].to_numpy(dtype=float),
                        float(np.std(train_y, ddof=1)),
                    )
                    cells[pair] = {
                        "status": "ok",
                        "task_id": task_data.task_id,
                        "model_id": model_id,
                        "seed": seed,
                        "evaluation_split": split_name,
                        "metric_row": {
                            "task_id": task_data.task_id,
                            "seed": seed,
                            "evaluation_split": split_name,
                            "model_id": model_id,
                            "model_family": model_family,
                            "n_test": len(part),
                            "fit_seconds": float(part["fit_seconds"].iloc[0]),
                            "predict_seconds": float(part["predict_seconds"].iloc[0]),
                            **m,
                        },
                        "pred_records": part.to_dict(orient="records"),
                        "profile_records": [],
                        "weight_rows": [],
                    }
                else:
                    missing_pairs.append(pair)

            model_states[key] = {
                "status": "pending",
                "detail": "",
                "pred_path": pred_path,
                "flushed": False,
                "expected_pairs": expected_pairs,
                "cells": cells,
                "metric_rows": [],
                "profile_records": [],
                "weight_rows": [],
            }
            if not missing_pairs:
                _flush_model_predictions(model_states[key])
                print(f"[{task_data.task_id}] {model_id}: {model_states[key]['status']}", flush=True)
                continue

            worker_budget = _effective_cell_jobs(spec, jobs)
            group_list = parallel_groups.setdefault(worker_budget, [])
            for seed, split_name in missing_pairs:
                train_idx, test_idx = split_cache[seed][split_name]
                call = delayed(_run_benchmark_cell)(
                    task_id=task_data.task_id,
                    model_id=model_id,
                    model_family=model_family,
                    spec=spec,
                    seed=seed,
                    split_name=split_name,
                    train_x=model_input.iloc[train_idx].reset_index(drop=True),
                    test_x=model_input.iloc[test_idx].reset_index(drop=True),
                    train_y=task_data.y[train_idx],
                    test_y=task_data.y[test_idx],
                    train_ids=[str(v) for v in task_data.ids[train_idx]],
                    test_ids=[str(v) for v in task_data.ids[test_idx]],
                    skip_unavailable=skip_unavailable,
                )
                group_list.append((key, (seed, split_name), call))

    for worker_budget in sorted(parallel_groups, reverse=True):
        entries = parallel_groups[worker_budget]
        if worker_budget == 1:
            aborted_keys: set[tuple[str, str]] = set()
            for key, pair, call in entries:
                if key in aborted_keys:
                    continue
                fn, args, kwargs = call
                cell = fn(*args, **kwargs)
                _record_completed_cell(checkpoint_db, model_states[key], pair, cell)
                if cell["status"] != "ok":
                    aborted_keys.add(key)
        else:
            results = run_parallel(
                [call for _, _, call in entries],
                jobs=worker_budget,
                return_as="generator_unordered",
                batch_size=1,
            )
            for cell in results:
                key = (cell["task_id"], cell["model_id"])
                pair = (int(cell["seed"]), str(cell["evaluation_split"]))
                _record_completed_cell(checkpoint_db, model_states[key], pair, cell)

    for key in ordered_model_keys:
        task_id, model_id = key
        state = model_states[key]
        if state["status"] == "pending":
            _flush_model_predictions(state)
            print(f"[{task_id}] {model_id}: {state['status']}", flush=True)
        status_rows.append(
            {
                "task_id": task_id,
                "model_id": model_id,
                "status": state["status"],
                "detail": state["detail"],
            }
        )
        metric_rows.extend(state["metric_rows"])
        weight_rows.extend(state["weight_rows"])
        if state["profile_records"]:
            profile_frames.append(pd.DataFrame(state["profile_records"]))

    raw_metrics = pd.DataFrame(metric_rows)
    summary = summarize_metrics(raw_metrics)
    cross_task = summarize_across_tasks(summary)
    approach_b_candidates = tuple(
        m["id"] for m in models if m["family"] == "approach_b"
    )
    paired = paired_comparisons(raw_metrics, candidates=approach_b_candidates)
    weights_df = pd.DataFrame(weight_rows)

    atomic_csv(resolved_output / "run_status.csv", pd.DataFrame(status_rows))
    atomic_csv(resolved_output / "raw_seed_metrics.csv", raw_metrics)
    atomic_csv(resolved_output / "summary_metrics.csv", summary)
    atomic_csv(resolved_output / "cross_task_summary.csv", cross_task)
    atomic_csv(resolved_output / "paired_comparisons.csv", paired)
    if profile_frames:
        atomic_csv(
            resolved_output / "approach_b_ry_profile.csv",
            pd.concat(profile_frames, ignore_index=True),
        )
    if not weights_df.empty:
        atomic_csv(resolved_output / "approach_b_weights.csv", weights_df)

    figures = render_benchmark_figures(resolved_output, cross_task, weights_df)
    manifest = {
        "schema_version": 1,
        "config_path": str(config_path.resolve()),
        "models_config_path": str(models_cfg_path),
        "output_dir": str(resolved_output),
        "seeds": list(seeds),
        "split_names": list(split_names),
        "tasks": task_manifests,
        "models": [m["id"] for m in models],
        "figures": [str(p) for p in figures],
        "environment": {
            "python": platform.python_version(),
            **{name: version(name) for name in ("numpy", "pandas", "scikit-learn", "scipy")},
        },
    }
    atomic_json(resolved_output / "manifest.json", manifest)
    return {
        "output_dir": str(resolved_output),
        "status": status_rows,
        "cross_task_summary": cross_task.to_dict(orient="records"),
    }


def _record_completed_cell(
    checkpoint_db: Path,
    state: dict[str, Any],
    pair: tuple[int, str],
    cell: dict[str, Any],
) -> None:
    if cell["status"] != "ok":
        if state["status"] != "skipped_unavailable_backend":
            state["status"] = cell["status"]
            state["detail"] = cell["detail"]
            print(
                f"[{cell['task_id']}] {cell['model_id']}: {state['status']}",
                flush=True,
            )
        return
    _save_checkpoint_cell(checkpoint_db, cell)
    state["cells"][pair] = cell
    if state["status"] == "pending" and len(state["cells"]) == len(state["expected_pairs"]):
        _flush_model_predictions(state)
        print(f"[{cell['task_id']}] {cell['model_id']}: {state['status']}", flush=True)


def _flush_model_predictions(state: dict[str, Any]) -> None:
    if state["flushed"] or state["status"] == "skipped_unavailable_backend":
        return
    pred_records: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    profile_records: list[dict[str, Any]] = []
    weight_rows: list[dict[str, Any]] = []
    for pair in state["expected_pairs"]:
        cell = state["cells"][pair]
        metric_rows.append(cell["metric_row"])
        pred_records.extend(cell["pred_records"])
        profile_records.extend(cell.get("profile_records", []))
        weight_rows.extend(cell.get("weight_rows", []))
    atomic_csv(state["pred_path"], pd.DataFrame(pred_records))
    state["metric_rows"] = metric_rows
    state["profile_records"] = profile_records
    state["weight_rows"] = weight_rows
    state["status"] = "completed"
    state["flushed"] = True


def _select_modality_frame(task_data: TaskData, modality: str) -> pd.DataFrame | None:
    if modality == "numeric":
        return task_data.x_numeric
    if modality == "text_only":
        return task_data.x_text
    if modality == "numeric_plus_text":
        if task_data.x_text is None:
            return None
        return pd.concat([task_data.x_numeric, task_data.x_text], axis=1)
    raise ValueError(f"Unsupported model modality: {modality}")


def _is_optional_dependency_or_credential_error(exc: Exception) -> bool:
    if isinstance(exc, ImportError):
        return True
    message = str(exc)
    return any(
        hint in message
        for hint in (
            "TABPFN_API_KEY",
            "PRIORLABS_API_KEY",
            "models-tabpfn",
            "models-boosting",
            "tabpfn",
            "401",
            "Invalid token",
            "InferenceClient",
        )
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/benchmarks/model_comparison/benchmark.yaml"),
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--tasks", nargs="+")
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--strict-backends", action="store_true")
    add_jobs_argument(parser, default=DEFAULT_JOBS)
    args = parser.parse_args(argv)
    run_benchmark(
        config_path=args.config,
        output_dir=args.output,
        task_filter=None if not args.tasks else tuple(args.tasks),
        model_filter=None if not args.models else tuple(args.models),
        seed_override=None if not args.seeds else tuple(args.seeds),
        resume=args.resume,
        skip_unavailable=not args.strict_backends,
        jobs=args.jobs,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
