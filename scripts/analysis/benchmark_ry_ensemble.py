"""Compare a Ry-calibrated ensemble with random forest on held-out ID/OOD rows."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import platform
import sqlite3
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from joblib import delayed
from scipy.stats import t as student_t
from sklearn.model_selection import train_test_split

from model import fit_model
from scripts._shared.io import atomic_csv, atomic_json, sha256
from scripts._shared.parallel import DEFAULT_JOBS, add_jobs_argument, run_parallel, validate_jobs
from scripts.analysis.report_ry_ensemble import write_report

_DEFAULT_FIT_MODEL = fit_model


def _run_ry_split(
    *,
    seed: int,
    split_name: str,
    train_x: pd.DataFrame,
    test_x: pd.DataFrame,
    train_y: np.ndarray,
    test_y: np.ndarray,
    train_ids: list[str],
    test_ids: list[str],
    ensemble_spec: dict[str, Any],
) -> dict[str, Any]:
    baseline_spec = next(
        (member for member in ensemble_spec["parameters"]["members"] if member["name"] == "rf"),
        ensemble_spec["parameters"]["members"][0],
    )
    baseline = fit_model(baseline_spec, train_x, train_y, sample_ids=train_ids, seed=seed)
    baseline_prediction = baseline.predict(test_x)
    records = [
        {
            "seed": int(seed),
            "evaluation_split": split_name,
            "model": "single_rf",
            "n_test": len(test_ids),
            **_metrics(test_y, baseline_prediction),
        }
    ]
    predictions = {"single_rf": baseline_prediction}
    ensemble = fit_model(
        ensemble_spec,
        train_x,
        train_y,
        sample_ids=train_ids,
        seed=seed,
    )
    calibration_records = [
        {"seed": int(seed), "evaluation_split": split_name, **row}
        for row in ensemble.calibration_rows
    ]
    profile = ensemble.ry_error_profile().copy()
    profile_records: list[dict[str, Any]] = []
    if not profile.empty:
        profile.insert(0, "evaluation_split", split_name)
        profile.insert(0, "seed", int(seed))
        profile_records = profile.to_dict(orient="records")
    bin_summary = ensemble.ry_bin_summary().copy()
    bin_records: list[dict[str, Any]] = []
    if not bin_summary.empty:
        bin_summary.insert(0, "evaluation_split", split_name)
        bin_summary.insert(0, "seed", int(seed))
        bin_records = bin_summary.to_dict(orient="records")

    member_means, _ = ensemble.predict_member_distributions(test_x)
    specs = getattr(ensemble, "expert_specs", ensemble.member_specs)
    for member_index, member_spec in enumerate(specs):
        label = member_spec.get("expert_label", member_spec["name"])
        member_name = f"member_{label}"
        predictions[member_name] = member_means[member_index]
        records.append(
            {
                "seed": int(seed),
                "evaluation_split": split_name,
                "model": member_name,
                "n_test": len(test_ids),
                **_metrics(test_y, member_means[member_index]),
            }
        )
    weight_records: list[dict[str, Any]] = []
    sample_weight_records: list[dict[str, Any]] = []
    for mode in ("equal", "ry_only"):
        result = ensemble.predict_weighted(test_x, mode=mode)
        prediction = result.mean
        weights = ensemble.last_batch_weights
        estimated_ry = float(ensemble.last_estimated_ry)
        predictions[f"ensemble_{mode}"] = prediction
        metrics = _metrics(test_y, prediction)
        records.append(
            {
                "seed": int(seed),
                "evaluation_split": split_name,
                "model": f"ensemble_{mode}",
                "n_test": len(test_ids),
                **metrics,
            }
        )
        if (
            mode == "ry_only"
            and getattr(ensemble, "bias_correction", "none") != "none"
            and getattr(ensemble, "bias_scope", "ensemble") == "ensemble"
            and len(getattr(ensemble, "last_bias_correction", ())) == len(prediction)
        ):
            uncorrected = prediction - ensemble.last_bias_correction
            predictions["ensemble_ry_uncorrected"] = uncorrected
            records.append(
                {
                    "seed": int(seed),
                    "evaluation_split": split_name,
                    "model": "ensemble_ry_uncorrected",
                    "n_test": len(test_ids),
                    **_metrics(test_y, uncorrected),
                }
            )
        for member_index, weight in enumerate(weights):
            label = specs[member_index].get("expert_label", specs[member_index]["name"])
            weight_records.append(
                {
                    "seed": int(seed),
                    "evaluation_split": split_name,
                    "weighting_mode": mode,
                    "member_id": f"member_{member_index}",
                    "member_name": label,
                    "estimated_set_ry": estimated_ry,
                    "normalized_weight": float(np.mean(weight)),
                }
            )
            sample_weight_records.extend(
                {
                    "seed": int(seed),
                    "evaluation_split": split_name,
                    "weighting_mode": mode,
                    "member_id": f"member_{member_index}",
                    "member_name": label,
                    "sample_id": test_ids[index],
                    "estimated_set_ry": estimated_ry,
                    "normalized_weight": float(weight[index]),
                }
                for index in range(len(test_ids))
            )
    prediction_records: list[dict[str, Any]] = []
    for model_name, prediction in predictions.items():
        prediction_records.extend(
            {
                "seed": int(seed),
                "evaluation_split": split_name,
                "model": model_name,
                "sample_id": sample_id,
                "target": float(target),
                "prediction": float(value),
            }
            for sample_id, target, value in zip(test_ids, test_y, prediction, strict=True)
        )
    return {
        "seed": int(seed),
        "evaluation_split": split_name,
        "records": records,
        "weight_records": weight_records,
        "sample_weight_records": sample_weight_records,
        "prediction_records": prediction_records,
        "calibration_records": calibration_records,
        "profile_records": profile_records,
        "bin_records": bin_records,
    }


def benchmark(
    *,
    data_path: Path,
    specification_path: Path,
    output_dir: Path,
    target_column: str,
    id_column: str,
    feature_columns: tuple[str, ...],
    seeds: tuple[int, ...],
    test_fraction: float = 0.2,
    jobs: int = DEFAULT_JOBS,
    resume: bool = False,
) -> dict[str, Any]:
    jobs = validate_jobs(jobs)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be non-empty and unique")
    if not 0 < test_fraction < 0.5:
        raise ValueError("test_fraction must be within (0, 0.5)")
    if not feature_columns or len(set(feature_columns)) != len(feature_columns):
        raise ValueError("feature_columns must be non-empty and unique")
    specification = yaml.safe_load(specification_path.read_text(encoding="utf-8-sig"))
    if not isinstance(specification, dict) or specification.get("name") != "ry_weighted_ensemble":
        raise ValueError("specification must configure ry_weighted_ensemble")
    data = pd.read_csv(data_path, dtype={id_column: str})
    required = {id_column, target_column, *feature_columns}
    missing = sorted(required.difference(data.columns))
    if missing:
        raise ValueError(f"Input CSV is missing columns: {missing}")
    if data.empty or data[id_column].isna().any() or data[id_column].astype(str).eq("").any():
        raise ValueError("Input must contain non-empty sample IDs")
    if data[id_column].duplicated().any():
        raise ValueError("Input sample IDs must be unique")
    if target_column in feature_columns or id_column in feature_columns:
        raise ValueError("Target and ID columns cannot be model features")
    x = data.loc[:, list(feature_columns)].apply(pd.to_numeric, errors="raise")
    y = pd.to_numeric(data[target_column], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(np.column_stack([x.to_numpy(dtype=float), y])).all():
        raise ValueError("Features and target must contain only finite values")

    output_dir = output_dir.resolve()
    resolved_data = data_path.resolve()
    if output_dir == resolved_data or resolved_data.is_relative_to(output_dir):
        raise ValueError("Output directory must not contain the source CSV")
    checkpoint_db = output_dir / "benchmark.sqlite"
    if output_dir.exists() and any(output_dir.iterdir()) and not (resume and checkpoint_db.is_file()):
        raise ValueError("Output directory must be empty to preserve previous benchmark artifacts")
    output_dir.mkdir(parents=True, exist_ok=True)

    ensemble_spec = _benchmark_specification(specification)
    fp_payload = {
        "data_sha256": sha256(resolved_data),
        "target_column": target_column,
        "id_column": id_column,
        "feature_columns": list(feature_columns),
        "test_fraction": test_fraction,
        "ensemble_specification": ensemble_spec,
    }
    fingerprint = hashlib.sha256(json.dumps(fp_payload, sort_keys=True).encode()).hexdigest()
    completed_splits: dict[tuple[int, str], dict[str, Any]] = {}
    with sqlite3.connect(checkpoint_db) as connection:
        connection.execute("CREATE TABLE IF NOT EXISTS metadata (fingerprint TEXT NOT NULL)")
        previous = connection.execute("SELECT fingerprint FROM metadata").fetchone()
        if previous and previous[0] != fingerprint:
            raise ValueError("Resume rejected: benchmark configuration or input changed")
        if not previous:
            connection.execute("INSERT INTO metadata VALUES (?)", (fingerprint,))
        connection.execute(
            "CREATE TABLE IF NOT EXISTS splits ("
            "seed INTEGER NOT NULL, "
            "evaluation_split TEXT NOT NULL, "
            "payload BLOB NOT NULL, "
            "PRIMARY KEY (seed, evaluation_split))"
        )
        if resume:
            for seed_val, split_val, blob in connection.execute(
                "SELECT seed, evaluation_split, payload FROM splits"
            ):
                completed_splits[(int(seed_val), str(split_val))] = json.loads(
                    gzip.decompress(blob).decode("utf-8")
                )

    membership_records: list[dict[str, Any]] = []
    ordered_keys: list[tuple[int, str]] = []
    scheduled = []
    for seed in seeds:
        random_train, random_test = train_test_split(
            np.arange(len(data)), test_size=test_fraction, random_state=seed, shuffle=True
        )
        test_size = len(random_test)
        tail_order = np.argsort(y, kind="stable")
        low_test = np.flatnonzero(y <= y[tail_order[test_size - 1]])
        high_test = np.flatnonzero(y >= y[tail_order[-test_size]])
        experiments = {
            "ID_random_holdout": (random_train, random_test),
            "OOD_low_to_high": (np.flatnonzero(y < y[high_test].min()), high_test),
            "OOD_high_to_low": (np.flatnonzero(y > y[low_test].max()), low_test),
        }
        for split_name, (train_indices, test_indices) in experiments.items():
            train_x, test_x = x.iloc[train_indices], x.iloc[test_indices]
            train_y, test_y = y[train_indices], y[test_indices]
            train_ids = data.iloc[train_indices][id_column].astype(str).tolist()
            test_ids = data.iloc[test_indices][id_column].astype(str).tolist()
            if set(train_ids).intersection(test_ids):
                raise ValueError(f"Training and test sample IDs overlap for {split_name}")
            if len(train_indices) < 10:
                raise ValueError(f"{split_name} must leave at least ten training samples")
            for role, indices in (("train", train_indices), ("test", test_indices)):
                membership_records.extend(
                    {"seed": int(seed), "evaluation_split": split_name, "role": role,
                     "sample_id": str(data.iloc[index][id_column]), "target": float(y[index])}
                    for index in indices
                )
            key = (int(seed), split_name)
            ordered_keys.append(key)
            if key not in completed_splits:
                scheduled.append(
                    delayed(_run_ry_split)(
                        seed=int(seed),
                        split_name=split_name,
                        train_x=train_x,
                        test_x=test_x,
                        train_y=train_y,
                        test_y=test_y,
                        train_ids=train_ids,
                        test_ids=test_ids,
                        ensemble_spec=ensemble_spec,
                    )
                )

    effective_jobs = 1 if fit_model is not _DEFAULT_FIT_MODEL else jobs
    if scheduled:
        results = run_parallel(
            scheduled,
            jobs=effective_jobs,
            return_as="generator_unordered",
            batch_size=1,
        )
        for split_result in results:
            key = (int(split_result["seed"]), str(split_result["evaluation_split"]))
            blob = gzip.compress(json.dumps(split_result, allow_nan=True).encode("utf-8"), mtime=0)
            with sqlite3.connect(checkpoint_db) as connection:
                connection.execute(
                    "INSERT OR REPLACE INTO splits (seed, evaluation_split, payload) VALUES (?, ?, ?)",
                    (key[0], key[1], blob),
                )
            completed_splits[key] = split_result
            print(f"Finished seed={key[0]}, split={key[1]}", flush=True)

    records: list[dict[str, Any]] = []
    weight_records: list[dict[str, Any]] = []
    sample_weight_records: list[dict[str, Any]] = []
    prediction_records: list[dict[str, Any]] = []
    calibration_records: list[dict[str, Any]] = []
    profile_frames: list[pd.DataFrame] = []
    bin_frames: list[pd.DataFrame] = []
    for key in ordered_keys:
        split_result = completed_splits[key]
        records.extend(split_result["records"])
        weight_records.extend(split_result["weight_records"])
        sample_weight_records.extend(split_result["sample_weight_records"])
        prediction_records.extend(split_result["prediction_records"])
        calibration_records.extend(split_result["calibration_records"])
        if split_result["profile_records"]:
            profile_frames.append(pd.DataFrame(split_result["profile_records"]))
        if split_result["bin_records"]:
            bin_frames.append(pd.DataFrame(split_result["bin_records"]))

    raw = pd.DataFrame.from_records(records)
    summary = (
        raw.groupby(["evaluation_split", "model"], sort=False)
        .agg(
            n_seeds=("seed", "nunique"),
            n_test_mean=("n_test", "mean"),
            mae_mean=("mae", "mean"),
            mae_std=("mae", "std"),
            rmse_mean=("rmse", "mean"),
            rmse_std=("rmse", "std"),
            r2_mean=("r2", "mean"),
            r2_std=("r2", "std"),
        )
        .reset_index()
    )
    paired_summary = _paired_summary(raw)
    ablation_refs = ["ensemble_equal"]
    if "ensemble_ry_uncorrected" in set(raw["model"]):
        ablation_refs.append("ensemble_ry_uncorrected")
    ablation_summary = _paired_comparisons(
        raw,
        candidate="ensemble_ry_only",
        references=tuple(ablation_refs),
    )
    raw_dir = output_dir / "raw"
    atomic_csv(raw_dir / "seed_metrics.csv", raw)
    atomic_csv(raw_dir / "ensemble_weights.csv", pd.DataFrame.from_records(weight_records))
    atomic_csv(raw_dir / "sample_weights.csv", pd.DataFrame.from_records(sample_weight_records))
    atomic_csv(raw_dir / "split_membership.csv", pd.DataFrame.from_records(membership_records))
    atomic_csv(raw_dir / "predictions.csv", pd.DataFrame.from_records(prediction_records))
    atomic_csv(raw_dir / "calibration_rows.csv", pd.DataFrame.from_records(calibration_records))
    if profile_frames:
        atomic_csv(output_dir / "ry_error_profile.csv", pd.concat(profile_frames, ignore_index=True))
    if bin_frames:
        atomic_csv(output_dir / "ry_bin_summary.csv", pd.concat(bin_frames, ignore_index=True))
    atomic_csv(output_dir / "summary.csv", summary)
    atomic_csv(output_dir / "paired_deltas.csv", paired_summary)
    atomic_csv(output_dir / "ablation_deltas.csv", ablation_summary)
    manifest = {
        "schema_version": 3,
        "data_path": str(resolved_data),
        "data_sha256": sha256(resolved_data),
        "rows": len(data),
        "features": list(feature_columns),
        "target": target_column,
        "id_column": id_column,
        "seeds": list(seeds),
        "test_fraction": test_fraction,
        "target_tail_fraction": test_fraction,
        "ensemble_specification": ensemble_spec,
        "environment": {
            "python": platform.python_version(),
            **{name: version(name) for name in ("numpy", "pandas", "scikit-learn", "scipy")},
        },
        "rf_baseline": "single full-training-set RF, configured parameters and experiment seed",
        "paired_interval_scope": (
            "95% Student t intervals over seed-paired deltas; conditional on this dataset; "
            "OOD target-tail membership is fixed across seeds, so intervals measure fit randomness"
        ),
        "ablation_modes": ["equal", "ry_only"],
        "split_method": (
            "row-wise random holdout plus disjoint low-to-high and high-to-low "
            "target extrapolation holdouts; all target ties at each tail boundary stay in test; "
            "target labels define OOD membership only and are unavailable during prediction"
        ),
    }
    atomic_json(output_dir / "manifest.json", manifest)
    write_report(output_dir)
    return {
        "summary": summary.to_dict(orient="records"),
        "paired_deltas": paired_summary.to_dict(orient="records"),
        "manifest": manifest,
    }


def _benchmark_specification(specification: dict[str, Any]) -> dict[str, Any]:
    parameters = dict(specification["parameters"])
    parameters.pop("confidence_replicates", None)
    parameters["train_fractions"] = [1.0]
    parameters["ood_tail_fractions"] = [0.2, 0.4, 0.6, 0.8, 1.0]
    parameters["repeats"] = 1
    return {"name": specification["name"], "parameters": parameters}


def _metrics(target: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    residual = np.asarray(target, dtype=float) - np.asarray(prediction, dtype=float)
    denominator = float(np.sum((target - np.mean(target)) ** 2))
    return {
        "mae": float(np.mean(np.abs(residual))),
        "rmse": float(np.sqrt(np.mean(residual**2))),
        "r2": float(1.0 - np.sum(residual**2) / denominator) if denominator > 0 else float("nan"),
    }


def _paired_summary(metrics: pd.DataFrame) -> pd.DataFrame:
    return _paired_comparisons(metrics, candidate=None, references=("single_rf",))


def _paired_comparisons(
    metrics: pd.DataFrame,
    *,
    candidate: str | None,
    references: tuple[str, ...],
) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    indexed = metrics.pivot(
        index=["seed", "evaluation_split"], columns="model", values=["mae", "rmse"]
    )
    for evaluation_split in metrics["evaluation_split"].drop_duplicates():
        split = indexed.xs(evaluation_split, level="evaluation_split")
        candidates = (
            [name for name in split["mae"].columns if name not in references]
            if candidate is None
            else [candidate]
        )
        for reference in references:
            if reference not in split["mae"].columns:
                raise ValueError(f"Benchmark is missing paired reference: {reference}")
            for candidate_name in candidates:
                if candidate_name not in split["mae"].columns:
                    raise ValueError(f"Benchmark is missing paired candidate: {candidate_name}")
                row: dict[str, Any] = {
                    "evaluation_split": evaluation_split,
                    "model": candidate_name,
                    "reference_model": reference,
                    "n_seeds": len(split),
                }
                for metric in ("mae", "rmse"):
                    delta = split[metric][candidate_name] - split[metric][reference]
                    half_width = (
                        float(
                            student_t.ppf(0.975, len(delta) - 1)
                            * delta.std(ddof=1) / np.sqrt(len(delta))
                        )
                        if len(delta) > 1
                        else float("nan")
                    )
                    row[f"{metric}_delta_mean"] = float(delta.mean())
                    row[f"{metric}_delta_ci95_low"] = float(delta.mean() - half_width)
                    row[f"{metric}_delta_ci95_high"] = float(delta.mean() + half_width)
                    row[f"{metric}_wins"] = int((delta < 0).sum())
                records.append(row)
    return pd.DataFrame.from_records(records)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--specification", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path,
        help="Empty output directory (default: output/ry_ensemble_benchmark/<dataset-stem>)",
    )
    parser.add_argument("--target", required=True)
    parser.add_argument("--id-column", default="ID")
    parser.add_argument("--features", nargs="+", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--resume", action="store_true")
    add_jobs_argument(parser, default=DEFAULT_JOBS)
    args = parser.parse_args(argv)
    result = benchmark(
        data_path=args.data,
        specification_path=args.specification,
        output_dir=args.output or Path("output/ry_ensemble_benchmark") / args.data.stem,
        target_column=args.target,
        id_column=args.id_column,
        feature_columns=tuple(args.features),
        seeds=tuple(args.seeds),
        test_fraction=args.test_fraction,
        jobs=args.jobs,
        resume=args.resume,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
