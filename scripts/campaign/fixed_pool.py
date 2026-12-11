"""Fresh fixed-pool interval and model-risk comparisons using initial labelled sets only."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.metadata
import io
import json
import os
import platform
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed, parallel_config
from scipy.stats import norm
from threadpoolctl import threadpool_limits

from campaign import (
    CampaignSettings,
    compute_labelled_hash,
    initial_indices,
    make_cases,
    prepare_data,
)
from campaign.calibration import collect_observations, fit_asymmetric_calibration, fit_calibration
from campaign.coverage import compute_coverage
from campaign.engine import UncertaintySettings
from campaign.severity import directional_target_severity, target_severity
from campaign.weighted_conformal import (
    estimate_pool_density_ratios,
    weighted_conformal_quantiles,
    weighted_split,
)
from model import RyWeightedEnsembleRegressor, fit_model
from scripts._shared.io import atomic_csv, atomic_json, sha256
from scripts._shared.parallel import DEFAULT_JOBS, add_jobs_argument, validate_jobs

INTERVAL_NAMES = {
    "raw": "Raw uncertainty",
    "global": "Global recalibration",
    "legacy_severity": "Legacy severity calibration",
    "asymmetric": "Asymmetric severity calibration",
    "weighted": "Weighted conformal",
}


def _ensemble_weight_table(model: RyWeightedEnsembleRegressor, sample_ids: np.ndarray) -> pd.DataFrame:
    """Export the fitted weight for every expert and candidate sample."""
    experts = model.expert_specs
    weights = np.asarray(model.last_batch_weights, dtype=float)
    if weights.shape != (len(experts), len(sample_ids)):
        raise ValueError(
            "Ry ensemble weight dimensions do not match its experts and candidate sample IDs"
        )
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "sample_id": sample_ids,
                    "member_id": f"member_{index}",
                    "member": expert["expert_label"],
                    "base_member": expert["name"],
                    "partition_name": expert["partition_name"],
                    "weight": weights[index],
                }
            )
            for index, expert in enumerate(experts)
        ],
        ignore_index=True,
    )


@contextmanager
def _output_lock(destination: Path):
    """Let the operating system release the single-writer lock even after a crash."""
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / ".run.lock").open("a+b") as stream:
        try:
            if os.fstat(stream.fileno()).st_size == 0:
                stream.write(b"0")
                stream.flush()
            stream.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f"Another diagnostic writer owns {destination}") from error
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def interval_score(y: np.ndarray, low: np.ndarray, high: np.ndarray, alpha: float) -> np.ndarray:
    return high - low + 2 / alpha * np.maximum(low - y, 0) + 2 / alpha * np.maximum(y - high, 0)


def _diagnostic_case(data, case, seed, model_id, model_spec, settings, uncertainty) -> dict[str, str]:
    with threadpool_limits(limits=1):
        return _diagnostic_case_limited(data, case, seed, model_id, model_spec, settings, uncertainty)


def _diagnostic_case_limited(data, case, seed, model_id, model_spec, settings, uncertainty):
    initial = initial_indices(data, case, seed, settings.initial_fraction, min_samples=settings.neighbors)
    pool = np.setdiff1d(np.arange(len(data.ids)), initial)
    reference = data.targets[initial]
    model = fit_model(model_spec, data.features.iloc[initial], reference,
                      sample_ids=data.ids[initial].tolist(), seed=seed + 1)
    prediction = model.predict_distribution(data.features.iloc[pool])
    mu, sigma = prediction.mean, prediction.require_std()
    severity = target_severity(mu, reference)
    dir_severity = directional_target_severity(mu, reference)
    internal = collect_observations(data.features.iloc[initial], reference, data.ids[initial],
                                    model_spec, uncertainty.calibration,
                                    seed=seed + 1, neighbors=settings.neighbors)
    legacy, _ = fit_calibration(internal, uncertainty.calibration,
                               target_scale=severity.denominator, seed=seed + 1)
    asymmetric, annotated = fit_asymmetric_calibration(internal, uncertainty.calibration,
                                                      target_scale=severity.denominator, seed=seed + 1)
    z = float(norm.ppf((1 + uncertainty.calibration.level) / 2))
    global_std = np.maximum(sigma, legacy.sigma_floor) * legacy.global_factor
    geometry = compute_coverage(data.features.iloc[initial], data.features.iloc[pool], settings.neighbors)
    legacy_std = legacy.calibrated_std(sigma, severity.ratios, geometry.ratios)
    corrected, upper_std, low, high = asymmetric.predict_interval(mu, sigma, dir_severity.ratios)
    distributions = {
        "raw": (mu, sigma, mu - z * sigma, mu + z * sigma),
        "global": (mu, global_std, mu - z * global_std, mu + z * global_std),
        "legacy_severity": (mu, legacy_std, mu - z * legacy_std, mu + z * legacy_std),
        "asymmetric": (corrected, upper_std, low, high),
    }
    risk_rows = []
    weights = []
    if isinstance(model, RyWeightedEnsembleRegressor):
        risk_rows = model.calibration_rows
        weights.append(_ensemble_weight_table(model, data.ids[pool]))
    proper, calibration_indices = weighted_split(initial, fraction=0.75, seed=seed + 1)
    weighted_model = fit_model(model_spec, data.features.iloc[proper], data.targets[proper],
                               sample_ids=data.ids[proper].tolist(), seed=seed + 1)
    weighted_pool = weighted_model.predict_distribution(data.features.iloc[pool])
    weighted_held = weighted_model.predict_distribution(data.features.iloc[calibration_indices])
    floor = target_severity(weighted_held.mean, data.targets[proper]).denominator * uncertainty.calibration.sigma_floor_fraction
    scores = np.abs(data.targets[calibration_indices] - weighted_held.mean) / np.maximum(weighted_held.require_std(), floor)
    cal_weights, pool_weights = estimate_pool_density_ratios(data.features.iloc[proper],
                                                            data.features.iloc[calibration_indices],
                                                            data.features.iloc[pool])
    quantiles = weighted_conformal_quantiles(scores, cal_weights, pool_weights, uncertainty.calibration.level)
    half_width = quantiles * np.maximum(weighted_pool.require_std(), floor)
    distributions["weighted"] = (weighted_pool.mean, half_width / z,
                                  weighted_pool.mean - half_width, weighted_pool.mean + half_width)
    # Candidate labels are first read for evaluation after every model and interval is frozen.
    actual = data.targets[pool].copy()
    prefix = {"case": case["case"], "scenario": case["scenario"], "seed": seed,
              "model_id": model_id, "train_ids_sha256": compute_labelled_hash(data.ids[initial]),
              "n_train": len(initial), "n_pool": len(pool)}
    intervals = []
    case_metrics = []
    for method, (center, used_std, low, high) in distributions.items():
        score = interval_score(actual, low, high, 1 - uncertainty.calibration.level) / severity.denominator
        bounded = np.isfinite(low) & np.isfinite(high)
        table = pd.DataFrame({**prefix, "sample_id": data.ids[pool], "method": method,
                               "method_name": INTERVAL_NAMES[method], "mu": center,
                               "sigma_raw": sigma, "sigma_used": used_std,
                               "interval_low": low, "interval_high": high,
                               "actual_y": actual, "r_y_dir": dir_severity.ratios,
                               "realized_r_y": target_severity(actual, reference).ratios,
                               "covered": (actual >= low) & (actual <= high),
                               "normalized_width": (high - low) / severity.denominator,
                               "normalized_interval_score": score, "bounded": bounded})
        intervals.append(table)
        random = internal.loc[internal.split_type.eq("random")]
        if "split_status" in random:
            random = random.loc[random.split_status.eq("used")]
        initial_score = interval_score(random.actual_y.to_numpy(),
                                       random.mu.to_numpy() - z * random.sigma_raw.to_numpy(),
                                       random.mu.to_numpy() + z * random.sigma_raw.to_numpy(),
                                       1 - uncertainty.calibration.level)
        case_metrics.append({**prefix, "method": method,
                             "coverage": float(table.covered.mean()),
                             "normalized_width": float(table.normalized_width.mean()),
                             "normalized_interval_score": float(np.mean(score)),
                             "finite_interval_score": float(np.mean(score[bounded])) if bounded.any() else np.nan,
                             "unbounded_fraction": float((~bounded).mean()),
                             "normalized_rmse": float(np.sqrt(np.mean((actual - center) ** 2)) / severity.denominator),
                             "initial_cv_winkler": float(np.mean(initial_score) / severity.denominator),
                             "initial_cv_rmse": float(np.sqrt(np.mean(random.absolute_error ** 2)) / severity.denominator)})
    tables = {
        "intervals": pd.concat(intervals, ignore_index=True),
        "case_metrics": pd.DataFrame(case_metrics),
        "observations": annotated.assign(**prefix),
        "calibration_fit": pd.DataFrame([{**prefix, **asymmetric.metadata}]),
        "ensemble_risk": pd.DataFrame(risk_rows).assign(**prefix),
        "ensemble_weights": (pd.concat(weights, ignore_index=True).assign(**prefix)
                             if weights else pd.DataFrame()),
    }
    return {name: table.to_csv(index=False) for name, table in tables.items() if not table.empty}


def run_diagnostics(config_path: Path, output: Path | None = None, *,
                    seeds: list[int] | None = None, jobs: int = DEFAULT_JOBS) -> Path:
    jobs = validate_jobs(jobs)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8-sig"))
    destination = output or Path(config["output_root"]) / "fixed_pool"
    with _output_lock(destination):
        return _run_diagnostics(config_path, destination, seeds=seeds, jobs=jobs)


def _run_diagnostics(config_path: Path, output: Path, *, seeds: list[int] | None, jobs: int) -> Path:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8-sig"))
    specification = config["diagnostics"]
    task_path = Path(specification["task_config"])
    task = yaml.safe_load(task_path.read_text(encoding="utf-8-sig"))
    destination = output
    active_seeds = seeds if seeds is not None else specification["seeds"]
    if not active_seeds or len(set(active_seeds)) != len(active_seeds) or jobs < 1:
        raise ValueError("Diagnostics require distinct seeds and positive worker count")
    sources = [config_path, task_path, Path(task["raw_data"]), Path(__file__)]
    sources += sorted(Path("src/campaign").glob("*.py")) + sorted(Path("src/model").glob("*.py"))
    identity = {"config": config, "seeds": active_seeds,
                "sources_sha256": {path.as_posix(): sha256(path) for path in sources},
                "python": platform.python_version()}
    identity["environment"] = {package: importlib.metadata.version(package)
                               for package in ("numpy", "pandas", "scipy", "scikit-learn", "catboost")}
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    destination.mkdir(parents=True, exist_ok=True)
    database = destination / "diagnostics.sqlite"
    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE IF NOT EXISTS identity (fingerprint TEXT)")
        previous = connection.execute("SELECT fingerprint FROM identity").fetchone()
        if previous and previous[0] != fingerprint:
            raise ValueError("Diagnostic resume rejected: configuration or source fingerprint changed")
        if not previous:
            connection.execute("INSERT INTO identity VALUES (?)", (fingerprint,))
        connection.execute("CREATE TABLE IF NOT EXISTS runs (run_key TEXT PRIMARY KEY, payload BLOB)")
        completed = {row[0] for row in connection.execute("SELECT run_key FROM runs")}
    raw = pd.read_csv(task["raw_data"], dtype={task["data"]["id_column"]: str})
    with threadpool_limits(limits=1):
        data = prepare_data(raw, task["data"])
    settings = CampaignSettings(**task["campaign"])
    uncertainty = UncertaintySettings.from_dict(config["uncertainty"])
    cases, skipped = make_cases(data, settings.batch_size)
    scheduled = []
    keys = []
    for model_id in specification["models"]:
        for case in cases:
            for seed in active_seeds:
                key = json.dumps([model_id, case["case"], seed])
                keys.append(key)
                if key not in completed:
                    scheduled.append((key, case, seed, model_id))

    def calculate(key, case, seed, model_id):
        result = _diagnostic_case(data, case, seed, model_id, config["models"][model_id], settings, uncertainty)
        return key, gzip.compress(json.dumps(result).encode(), mtime=0)

    with parallel_config(backend="loky", inner_max_num_threads=1):
        results = Parallel(n_jobs=jobs, return_as="generator_unordered", batch_size=1)(
            delayed(calculate)(key, case, seed, model_id) for key, case, seed, model_id in scheduled
        )
        for key, payload in results:
            with sqlite3.connect(database) as connection:
                connection.execute("INSERT INTO runs VALUES (?, ?)", (key, payload))
            completed.add(key)
            print(f"Fixed-pool diagnostics {len(completed)}/{len(keys)}: {key}", flush=True)
    collected: dict[str, list[pd.DataFrame]] = {}
    with sqlite3.connect(database) as connection:
        for (payload,) in connection.execute("SELECT payload FROM runs ORDER BY run_key"):
            for name, content in json.loads(gzip.decompress(payload)).items():
                collected.setdefault(name, []).append(pd.read_csv(io.StringIO(content), dtype={"sample_id": str}))
    for name, frames in collected.items():
        atomic_csv(destination / f"{name}.csv", pd.concat(frames, ignore_index=True).assign(task_id=task["task_id"]))
    atomic_json(destination / "effective_config.json", identity)
    manifest = {"schema_version": 2, "status": "complete", "task_id": task["task_id"],
                "expected_runs": len(keys), "finished_runs": len(completed),
                "seeds": active_seeds, "models": specification["models"], "cases": cases,
                "skipped_cases": skipped, "fingerprint": fingerprint,
                "fit_scope": "initial_labelled_set_only_candidate_labels_evaluation_only",
                "weighted_fit_scope": "proper_train_75_percent_of_same_initial_labelled_set",
                "interval_guarantee": "empirical_under_OOD_overlapping_OOF_and_estimated_density_ratios",
                "unbounded_policy": "retain_infinite_width_and_score_report_finite_subset_separately",
                "created_utc": datetime.now(timezone.utc).isoformat()}
    manifest["artifacts_sha256"] = {path.name: sha256(path) for path in sorted(destination.iterdir())
                                    if path.is_file() and path.name not in {"manifest.json", ".run.lock"}}
    atomic_json(destination / "manifest.json", manifest)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/campaign/set_sa_bo/regeneration.yaml"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+")
    add_jobs_argument(parser, default=DEFAULT_JOBS)
    args = parser.parse_args()
    run_diagnostics(args.config, args.output, seeds=args.seeds, jobs=args.jobs)


if __name__ == "__main__":
    main()
