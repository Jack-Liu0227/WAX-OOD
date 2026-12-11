"""Prepare explicit, reproducible synthetic and crystal inputs for the Set-SA-BO plan."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed

from scripts._shared.io import atomic_csv, atomic_json, sha256
from scripts._shared.parallel import DEFAULT_JOBS, add_jobs_argument, run_parallel, validate_jobs
from scripts.data_processing.representations import composition_matrix, parse_structure_text


def stratified_indices(target: np.ndarray, maximum: int, seed: int) -> np.ndarray:
    """Deterministic proportional decile sampling; preserve original row order and ties."""
    values = np.asarray(target, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Stratification targets must be a finite nonempty vector")
    if type(maximum) is not int or maximum < 4:
        raise ValueError("max_samples must be an integer >= 4")
    if len(values) <= maximum:
        return np.arange(len(values))
    strata = pd.qcut(pd.Series(values).rank(method="first"), 10, labels=False).to_numpy()
    counts = np.bincount(strata, minlength=10)
    ideal = maximum * counts / len(values)
    quota = np.floor(ideal).astype(int)
    remainder_order = np.lexsort((np.arange(10), -(ideal - quota)))
    quota[remainder_order[:maximum - int(quota.sum())]] += 1
    rng = np.random.default_rng(seed)
    selected = [rng.choice(np.flatnonzero(strata == group), size=int(quota[group]), replace=False)
                for group in range(10)]
    return np.sort(np.concatenate(selected))


def analytic_response(kind: str, x: np.ndarray) -> np.ndarray:
    """Maximization responses with explicitly specified analytic optima."""
    x = np.asarray(x, dtype=float)
    if kind == "branin":
        first, second = x.T
        value = ((second - 5.1 / (4 * np.pi ** 2) * first ** 2 + 5 / np.pi * first - 6) ** 2
                 + 10 * (1 - 1 / (8 * np.pi)) * np.cos(first) + 10)
        return -value
    if kind == "ackley":
        value = (-20 * np.exp(-0.2 * np.sqrt(np.mean(x ** 2, axis=1)))
                 - np.exp(np.mean(np.cos(2 * np.pi * x), axis=1)) + 20 + np.e)
        return -value
    if kind == "hartmann6":
        alpha = np.array([1.0, 1.2, 3.0, 3.2])
        a = np.array([[10, 3, 17, 3.5, 1.7, 8], [0.05, 10, 17, 0.1, 8, 14],
                      [3, 3.5, 1.7, 10, 17, 8], [17, 8, 0.05, 10, 0.1, 14]])
        p = 1e-4 * np.array([[1312, 1696, 5569, 124, 8283, 5886],
                            [2329, 4135, 8307, 3736, 1004, 9991],
                            [2348, 1451, 3522, 2883, 3047, 6650],
                            [4047, 8828, 8732, 5743, 1091, 381]])
        return np.sum(alpha * np.exp(-np.sum(a * (x[:, None, :] - p) ** 2, axis=2)), axis=1)
    if kind == "island_void":
        in_island = x[:, 0] > 3
        background = 10 + 0.3 * x[:, 0] + 0.3 * x[:, 1]
        island = 50 - 2 * np.sum((x - 5) ** 2, axis=1)
        return np.where(in_island, island, background)
    raise ValueError(f"Unknown analytic benchmark: {kind}")


def synthetic_frame(spec: dict[str, Any]) -> pd.DataFrame:
    rng = np.random.default_rng(spec["seed"])
    n, kind, dimensions = spec["n_samples"], spec["kind"], spec["dimensions"]
    if kind == "branin":
        x = rng.uniform([-5, 0], [10, 15], (n, dimensions))
        x[:3] = [[-np.pi, 12.275], [np.pi, 2.275], [3 * np.pi, 2.475]]
    elif kind == "ackley":
        x = rng.uniform(-5, 5, (n, dimensions))
        x[0] = 0
    elif kind == "hartmann6":
        x = rng.uniform(0, 1, (n, dimensions))
        x[0] = [0.20169, 0.150011, 0.476874, 0.275332, 0.311652, 0.6573]
    elif kind == "island_void":
        n_island = round(0.2 * n)
        x = np.vstack([rng.normal(0, 0.6, (n - n_island, dimensions)),
                       rng.normal(5, 0.4, (n_island, dimensions))])
        x[-1] = 5
    else:
        raise ValueError(f"Unknown synthetic kind: {kind}")
    frame = pd.DataFrame(x, columns=[f"coordinate_{i}" for i in range(dimensions)])
    frame.insert(0, "sample_id", [f"{spec['task_id']}-{i:06d}" for i in range(n)])
    frame["response"] = analytic_response(kind, x)
    return frame


def _write_yaml(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(yaml.safe_dump(record, sort_keys=False, allow_unicode=True), encoding="utf-8")
    temporary.replace(path)


def _task_config(
    config: dict[str, Any], task_id: str, raw_path: Path, target: str, features: list[str],
    identity_extra: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "task_id": task_id, "raw_data": raw_path.as_posix(),
        "data": {
            "id_column": "sample_id", "target": target, "property_columns": [target],
            "feature_roles": dict.fromkeys(features, "composition"),
            "identity_columns": [*features, *(identity_extra or [])],
            "top_fraction": 0.05, "high_quantile": 0.80,
            "clusters": {"count": 5, "seed": 42, "n_init": 10},
        },
        "model": config["models"]["rf"], "campaign": config["campaign"],
    }


def prepare(config_path: Path) -> dict[str, Path]:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8-sig"))
    if config.get("schema_version") != 1:
        raise ValueError("Use a version 1 regeneration specification")
    root, data_dir = Path(config["output_root"]), Path(config["prepared_data"])
    config_dir = Path(config["task_config_dir"])
    preparation = {"schema_version": 1, "specification_sha256": sha256(config_path),
                   "preparer_sha256": sha256(Path(__file__)), "tasks": []}
    task_paths: dict[str, list[str]] = {"metallurgy": config["tiers"]["metallurgy"]["task_configs"]}
    for tier in ("synthetic", "matbench"):
        task_paths[tier] = []
        for task in config["tiers"][tier]["tasks"]:
            path = data_dir / f"{task['task_id']}.csv"
            task_path = config_dir / f"{task['task_id']}.yaml"
            if tier == "synthetic":
                frame = synthetic_frame(task)
                features = [name for name in frame if name.startswith("coordinate_")]
                record = _task_config(config, task["task_id"], path, "response", features)
                provenance = {"analytic_generator": task, "source_rows": len(frame)}
            else:
                source = Path(task["source"])
                raw = pd.read_csv(source, usecols=[task["structure_column"], task["target"]])
                y = pd.to_numeric(raw[task["target"]], errors="raise").to_numpy(dtype=float)
                if raw[task["structure_column"]].isna().any():
                    raise ValueError(f"Missing structures in {source}")
                selected = stratified_indices(y, task["max_samples"], task["sampling_seed"])
                texts = raw.iloc[selected][task["structure_column"]].tolist()
                structures = [parse_structure_text(text) for text in texts]
                matrix, elements = composition_matrix(structures)
                features = [f"atomic_fraction_{element}" for element in elements]
                frame = pd.DataFrame(matrix.astype(float), columns=features)
                frame.insert(0, "sample_id", [f"{task['task_id']}-row-{i:06d}" for i in selected])
                frame["source_row"] = selected
                frame["structure_sha256"] = [hashlib.sha256(text.encode()).hexdigest() for text in texts]
                frame[task["target"]] = y[selected]
                record = _task_config(config, task["task_id"], path, task["target"], features,
                                      ["structure_sha256"])
                provenance = {
                    "source": source.as_posix(), "source_sha256": sha256(source),
                    "source_rows": len(raw), "selected_source_rows": selected.tolist(),
                    "sampling_seed": task["sampling_seed"],
                    "sampling_rule": "proportional_target_rank_deciles_without_replacement",
                    "descriptor": "atomic_fraction_composition_matrix_no_fitted_statistics",
                    "identity_rule": "full_structure_sha256_plus_numeric_features",
                    "objective": "maximize_recorded_response_for_method_benchmarking",
                }
            atomic_csv(path, frame)
            _write_yaml(task_path, record)
            task_paths[tier].append(task_path.as_posix())
            preparation["tasks"].append({"task_id": task["task_id"], "tier": tier,
                                         "prepared_rows": len(frame), "features": features,
                                         "output": path.as_posix(), "output_sha256": sha256(path),
                                         **provenance})
            print(f"Prepared {task['task_id']}: {len(frame)} rows, {len(features)} numeric features", flush=True)
    run_configs = {}
    for tier, paths in task_paths.items():
        output = Path(config["tiers"][tier].get("output", root / tier))
        run_config = {
            "schema_version": 4, "output": output.as_posix(), "protocol": "set_sa_bo",
            "task_configs": paths,
            "models": [{"id": name, "specification": config["models"][name]}
                       for name in config["tiers"][tier]["models"]],
            "seeds": config["seeds"], "scenarios": ["S1", "S2", "S3"],
            "policies": config["policies"], "acquisitions": ["ei"],
            "uncertainty": config["uncertainty"],
            "storage": {"candidate_scores_first_seed": True},
        }
        run_configs[tier] = config_path.parent / f"{tier}.yaml"
        _write_yaml(run_configs[tier], run_config)
    preparation["run_configs"] = {name: path.as_posix() for name, path in run_configs.items()}
    preparation["scope_notes"] = config["scope_notes"]
    atomic_json(root / "preparation.json", preparation)
    _write_yaml(root / "regeneration.yaml", config)
    return run_configs


MATBENCH_CAMPAIGN_TASKS: tuple[dict[str, str], ...] = (
    {
        "task_id": "Matbench-mp-gap-OFM",
        "source": "datasets/matbench/matbench_mp_gap.csv",
        "output_csv": "datasets/prepared/campaign/matbench_mp_gap_ofm.csv",
        "task_yaml": "configs/campaign/tasks/matbench_mp_gap_ofm.yaml",
        "input_column": "structure",
        "target": "gap pbe",
        "representation": "ofm",
    },
    {
        "task_id": "Matbench-jdft2d-OFM",
        "source": "datasets/matbench/matbench_jdft2d.csv",
        "output_csv": "datasets/prepared/campaign/matbench_jdft2d_ofm.csv",
        "task_yaml": "configs/campaign/tasks/matbench_jdft2d_ofm.yaml",
        "input_column": "structure",
        "target": "exfoliation_en",
        "representation": "ofm",
    },
    {
        "task_id": "Matbench-phonons-OFM",
        "source": "datasets/matbench/matbench_phonons.csv",
        "output_csv": "datasets/prepared/campaign/matbench_phonons_ofm.csv",
        "task_yaml": "configs/campaign/tasks/matbench_phonons_ofm.yaml",
        "input_column": "structure",
        "target": "last phdos peak",
        "representation": "ofm",
    },
    {
        "task_id": "Matbench-dielectric-OFM",
        "source": "datasets/matbench/matbench_dielectric.csv",
        "output_csv": "datasets/prepared/campaign/matbench_dielectric_ofm.csv",
        "task_yaml": "configs/campaign/tasks/matbench_dielectric_ofm.yaml",
        "input_column": "structure",
        "target": "n",
        "representation": "ofm",
    },
    {
        "task_id": "Matbench-log-gvrh-OFM",
        "source": "datasets/matbench/matbench_log_gvrh.csv",
        "output_csv": "datasets/prepared/campaign/matbench_log_gvrh_ofm.csv",
        "task_yaml": "configs/campaign/tasks/matbench_log_gvrh_ofm.yaml",
        "input_column": "structure",
        "target": "log10(G_VRH)",
        "representation": "ofm",
    },
    {
        "task_id": "Matbench-log-kvrh-OFM",
        "source": "datasets/matbench/matbench_log_kvrh.csv",
        "output_csv": "datasets/prepared/campaign/matbench_log_kvrh_ofm.csv",
        "task_yaml": "configs/campaign/tasks/matbench_log_kvrh_ofm.yaml",
        "input_column": "structure",
        "target": "log10(K_VRH)",
        "representation": "ofm",
    },
    {
        "task_id": "Matbench-perovskites-OFM",
        "source": "datasets/matbench/matbench_perovskites.csv",
        "output_csv": "datasets/prepared/campaign/matbench_perovskites_ofm.csv",
        "task_yaml": "configs/campaign/tasks/matbench_perovskites_ofm.yaml",
        "input_column": "structure",
        "target": "e_form",
        "representation": "ofm",
    },
    {
        "task_id": "Matbench-mp-e-form-OFM",
        "source": "datasets/matbench/matbench_mp_e_form.csv",
        "output_csv": "datasets/prepared/campaign/matbench_mp_e_form_ofm.csv",
        "task_yaml": "configs/campaign/tasks/matbench_mp_e_form_ofm.yaml",
        "input_column": "structure",
        "target": "e_form",
        "representation": "ofm",
    },
    {
        "task_id": "Matbench-expt-gap-Comp",
        "source": "datasets/matbench/matbench_expt_gap.csv",
        "output_csv": "datasets/prepared/campaign/matbench_expt_gap_comp.csv",
        "task_yaml": "configs/campaign/tasks/matbench_expt_gap_comp.yaml",
        "input_column": "composition",
        "target": "gap expt",
        "representation": "composition",
    },
)


def _featurize_ofm_chunk(texts: list[str]) -> np.ndarray:
    from matminer.featurizers.structure.matrix import OrbitalFieldMatrix

    featurizer = OrbitalFieldMatrix(period_tag=False, flatten=True)
    rows = []
    for text in texts:
        structure = parse_structure_text(text)
        rows.append(np.asarray(featurizer.featurize(structure), dtype=np.float32))
    return np.vstack(rows)


def _featurize_composition_texts(texts: list[str]) -> tuple[np.ndarray, list[str]]:
    from pymatgen.core import Composition

    compositions = [Composition(text).fractional_composition for text in texts]
    elements = sorted(
        {str(element) for comp in compositions for element in comp.get_el_amt_dict()}
    )
    matrix = np.zeros((len(compositions), len(elements)), dtype=np.float32)
    positions = {element: index for index, element in enumerate(elements)}
    for row, comp in enumerate(compositions):
        for element, amount in comp.get_el_amt_dict().items():
            matrix[row, positions[str(element)]] = float(amount)
    return matrix, [f"atomic_fraction_{element}" for element in elements]


def _default_rf_campaign_block() -> dict[str, Any]:
    return {
        "model": {
            "name": "rf",
            "parameters": {
                "n_estimators": 100,
                "max_depth": 3,
                "max_features": "sqrt",
                "min_samples_split": 3,
                "min_samples_leaf": 4,
            },
        },
        "campaign": {
            "batch_size": 5,
            "rounds": 15,
            "initial_fraction": 0.30,
            "pool_budget_fraction": 0.50,
            "neighbors": 5,
            "coverage_quantile": 0.95,
            "exploration_fraction": 0.25,
            "kappa": 1.0,
            "max_per_cluster": 1,
        },
    }


def prepare_matbench_task(
    *,
    source: Path,
    output_csv: Path,
    task_yaml: Path,
    task_id: str,
    input_column: str,
    target: str,
    representation: str = "ofm",
    max_samples: int = 1500,
    sampling_seed: int = 2026,
    jobs: int = DEFAULT_JOBS,
) -> Path:
    """Prepare a stratified Matbench regression task with OFM or composition features."""
    jobs = validate_jobs(jobs)
    raw = pd.read_csv(source, usecols=[input_column, target])
    y = pd.to_numeric(raw[target], errors="raise").to_numpy(dtype=float)
    if raw[input_column].isna().any():
        raise ValueError(f"Missing {input_column} values in {source}")
    selected = stratified_indices(y, max_samples, sampling_seed)
    texts = raw.iloc[selected][input_column].astype(str).tolist()

    if representation == "ofm":
        chunk_size = max(1, (len(texts) + jobs - 1) // max(1, jobs))
        chunks = [texts[i:i + chunk_size] for i in range(0, len(texts), chunk_size)]
        if jobs > 1 and len(chunks) > 1:
            parts = Parallel(n_jobs=min(jobs, len(chunks)))(
                delayed(_featurize_ofm_chunk)(chunk) for chunk in chunks
            )
            matrix = np.vstack(parts)
        else:
            matrix = _featurize_ofm_chunk(texts)
        all_names = [f"ofm_{index:04d}" for index in range(matrix.shape[1])]
        feature_role = "structure"
        hash_column = "structure_sha256"
        descriptor = "OrbitalFieldMatrix(period_tag=False, flatten=True)"
        dim_meta = {"ofm_raw_dimension": int(matrix.shape[1])}
    elif representation == "composition":
        matrix, all_names = _featurize_composition_texts(texts)
        feature_role = "composition"
        hash_column = "composition_sha256"
        descriptor = "atomic_fraction_composition_matrix"
        dim_meta = {"composition_raw_dimension": int(matrix.shape[1])}
    else:
        raise ValueError(f"Unsupported Matbench representation: {representation}")

    if not np.isfinite(matrix).all():
        raise ValueError(f"{representation} featurization produced non-finite values for {task_id}")

    varying = np.ptp(matrix, axis=0) > 0
    features = [name for name, keep in zip(all_names, varying, strict=True) if keep]
    if not features:
        raise ValueError(f"{representation} featurization produced no varying features for {task_id}")

    frame = pd.DataFrame(matrix[:, varying].astype(float), columns=features)
    frame.insert(0, "sample_id", [f"{task_id}-row-{i:06d}" for i in selected])
    frame["source_row"] = selected
    frame[hash_column] = [hashlib.sha256(text.encode()).hexdigest() for text in texts]
    frame[target] = y[selected]

    record = {
        "task_id": task_id,
        "raw_data": output_csv.as_posix(),
        "data": {
            "id_column": "sample_id",
            "target": target,
            "property_columns": [target],
            "feature_roles": dict.fromkeys(features, feature_role),
            "identity_columns": [*features, hash_column],
            "top_fraction": 0.05,
            "high_quantile": 0.80,
            "clusters": {"count": 5, "seed": 42, "n_init": 10},
        },
        **_default_rf_campaign_block(),
    }
    atomic_csv(output_csv, frame)
    _write_yaml(task_yaml, record)
    provenance = {
        "schema_version": 1,
        "task_id": task_id,
        "source": source.as_posix(),
        "source_sha256": sha256(source),
        "source_rows": len(raw),
        "prepared_rows": len(frame),
        **dim_meta,
        "varying_dimension": len(features),
        "sampling_seed": sampling_seed,
        "sampling_rule": "proportional_target_rank_deciles_without_replacement",
        "descriptor": descriptor,
        "output_csv": output_csv.as_posix(),
        "output_sha256": sha256(output_csv),
        "task_yaml": task_yaml.as_posix(),
    }
    atomic_json(output_csv.with_suffix(".provenance.json"), provenance)
    print(
        f"Prepared {task_id}: {len(frame)} rows, {len(features)}/{matrix.shape[1]} varying {representation} features",
        flush=True,
    )
    return task_yaml


def prepare_matbench_ofm_task(
    *,
    source: Path = Path("datasets/matbench/matbench_mp_gap.csv"),
    output_csv: Path = Path("datasets/prepared/campaign/matbench_mp_gap_ofm.csv"),
    task_yaml: Path = Path("configs/campaign/tasks/matbench_mp_gap_ofm.yaml"),
    task_id: str = "Matbench-mp-gap-OFM",
    structure_column: str = "structure",
    target: str = "gap pbe",
    max_samples: int = 1500,
    sampling_seed: int = 2026,
    jobs: int = DEFAULT_JOBS,
) -> Path:
    """Prepare stratified Matbench crystal band-gap data with Orbital Field Matrix (OFM) features."""
    return prepare_matbench_task(
        source=source,
        output_csv=output_csv,
        task_yaml=task_yaml,
        task_id=task_id,
        input_column=structure_column,
        target=target,
        representation="ofm",
        max_samples=max_samples,
        sampling_seed=sampling_seed,
        jobs=jobs,
    )


def prepare_all_matbench_tasks(
    *,
    max_samples: int = 1500,
    sampling_seed: int = 2026,
    jobs: int = DEFAULT_JOBS,
    overwrite: bool = False,
) -> list[Path]:
    """Prepare all Matbench regression campaign tasks (skipping existing unless overwrite=True)."""
    jobs = validate_jobs(jobs)
    results: dict[int, Path] = {}
    pending: list[tuple[int, dict[str, Any]]] = []
    for idx, spec in enumerate(MATBENCH_CAMPAIGN_TASKS):
        output_csv = Path(spec["output_csv"])
        task_yaml = Path(spec["task_yaml"])
        if not overwrite and output_csv.is_file() and task_yaml.is_file():
            print(f"Skipping existing {spec['task_id']} ({task_yaml.as_posix()})", flush=True)
            results[idx] = task_yaml
            continue
        pending.append((idx, spec))
    if pending:
        inner_jobs = max(1, jobs // len(pending)) if len(pending) > 1 and jobs > 1 else jobs
        outer_jobs = min(jobs, len(pending)) if inner_jobs == 1 and len(pending) > 1 else 1
        scheduled = [
            delayed(prepare_matbench_task)(
                source=Path(spec["source"]),
                output_csv=Path(spec["output_csv"]),
                task_yaml=Path(spec["task_yaml"]),
                task_id=spec["task_id"],
                input_column=spec["input_column"],
                target=spec["target"],
                representation=spec["representation"],
                max_samples=max_samples,
                sampling_seed=sampling_seed,
                jobs=inner_jobs,
            )
            for _, spec in pending
        ]
        if outer_jobs > 1:
            prepared = run_parallel(scheduled, jobs=outer_jobs)
        else:
            prepared = [fn(*args, **kwargs) for fn, args, kwargs in scheduled]
        for (idx, _), task_yaml in zip(pending, prepared, strict=True):
            results[idx] = task_yaml
    return [results[idx] for idx in range(len(MATBENCH_CAMPAIGN_TASKS))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/campaign/matrix.yaml"))
    parser.add_argument("--matbench-gap-ofm", action="store_true")
    parser.add_argument("--matbench-all", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--max-samples", type=int, default=1500)
    parser.add_argument("--sampling-seed", type=int, default=2026)
    add_jobs_argument(parser, default=DEFAULT_JOBS)
    args = parser.parse_args()
    if args.matbench_all:
        task_paths = prepare_all_matbench_tasks(
            max_samples=args.max_samples,
            sampling_seed=args.sampling_seed,
            jobs=args.jobs,
            overwrite=args.overwrite,
        )
        print(json.dumps({"task_yamls": [p.as_posix() for p in task_paths]}, indent=2))
    elif args.matbench_gap_ofm:
        task_path = prepare_matbench_ofm_task(
            max_samples=args.max_samples,
            sampling_seed=args.sampling_seed,
            jobs=args.jobs,
        )
        print(json.dumps({"task_yaml": task_path.as_posix()}, indent=2))
    else:
        configs = prepare(args.config)
        print(json.dumps({name: path.as_posix() for name, path in configs.items()}, indent=2))


if __name__ == "__main__":
    main()
