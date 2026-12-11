"""Run the unified acquisition comparison with resumable per-run checkpoints."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.metadata
import io
import json
import math
import os
import platform
import shutil
import sqlite3
import time
import zipfile
from collections.abc import Mapping
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml
from joblib import Parallel, delayed, parallel_config
from threadpoolctl import threadpool_limits

from campaign import (
    CampaignSettings,
    compute_labelled_hash,
    initial_indices,
    make_cases,
    prepare_data,
    simulate,
)
from campaign.design import design_model_features, freeze_rf
from campaign.engine import UncertaintySettings
from campaign.evaluation import coverage_table, evaluate_campaign, hypothesis_tests
from campaign.naming import ALL_METHOD_NAMES, DESIGN_METHOD_NAMES, method_registry
from campaign.policies import SCORE_POLICIES
from scripts._shared.io import atomic_csv, atomic_json, sha256
from scripts._shared.parallel import DEFAULT_JOBS, add_jobs_argument, validate_jobs

TABLES = ("selections", "rounds", "candidate_scores", "calibration_observations",
          "calibration_fit", "gate_trajectory", "skill_monitor")


def _run_and_encode(run_key, data, initial, **arguments):
    task, model, *_ = json.loads(run_key)
    started = time.monotonic()
    try:
        result = simulate(data, initial, **arguments)
    except Exception as error:
        raise RuntimeError(f"Campaign run {run_key} failed: {error}") from error
    blobs = []
    for table in TABLES:
        frame = getattr(result, table)
        blobs.append(None if frame.empty else gzip.compress(
            frame.assign(task_id=task, model_id=model).to_csv(index=False).encode(),
            compresslevel=5, mtime=0,
        ))
    return run_key, blobs, time.monotonic() - started


def read_run_tables(database: Path, table: str, *, archive: bool = False) -> pd.DataFrame:
    if table not in TABLES:
        raise ValueError(f"Unknown campaign table: {table}")
    frames = []
    with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as connection:
        for (blob,) in connection.execute(f'SELECT "{table}" FROM runs ORDER BY run_key'):
            if blob is not None:
                frames.append(pd.read_csv(io.BytesIO(gzip.decompress(blob)),
                                          dtype={"sample_id": str}))
    frame = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if archive:
        try:
            from scripts.campaign.archive import read_archived_policy_column
        except ModuleNotFoundError as error:
            raise RuntimeError(
                "Archived campaign schema decoding requires scripts.campaign.archive"
            ) from error
        return read_archived_policy_column(frame, 2)
    return frame


def _sources(config_path: Path, task_paths: list[Path]) -> list[Path]:
    files = [
        config_path,
        *task_paths,
        Path(__file__),
        Path("scripts/campaign/report.py"),
        Path("scripts/campaign/plot_comparison.py"),
        Path("scripts/campaign/validate_bundle.py"),
        Path("scripts/analysis/severity.py"),
        Path("scripts/_shared/io.py"),
        Path("scripts/_shared/parallel.py"),
        Path("src/campaign/README.md"),
        Path("src/campaign/SA_BO_METHODS.md"),
    ]
    for optional in (
        "scripts/simulation/results.py",
        "scripts/simulation/plot.py",
        "scripts/campaign/archive.py",
        "scripts/campaign/audit.py",
        "docs/development/design_campaign.md",
    ):
        candidate = Path(optional)
        if candidate.is_file():
            files.append(candidate)
    files.extend(Path("src/wax").rglob("*.py"))
    for directory in ("src/campaign", "src/model", "tests/campaign", "tests/model"):
        files.extend(Path(directory).rglob("*.py"))
    return sorted({path.resolve() for path in files})


def _archive_name(path: Path) -> str:
    """Use portable archive members, including for configs outside the repository."""
    try:
        return path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        identity = hashlib.sha256(str(path.resolve()).encode()).hexdigest()[:12]
        return f"external/{identity}/{path.name}"


def run(
    config_path: Path, *, output: Path | None = None, seeds: list[int] | None = None,
    rounds_override: int | None = None, policies_override: list[str] | None = None,
    scenarios_override: list[str] | None = None, models: list[str] | None = None,
    tasks: list[str] | None = None, acquisitions: list[str] | None = None, resume: bool = False,
    jobs: int = DEFAULT_JOBS,
    settings_override: dict | None = None,
) -> Path:
    jobs = validate_jobs(jobs)
    configuration = yaml.safe_load(config_path.read_text(encoding="utf-8-sig"))
    allowed = {"schema_version", "output", "task_configs", "models", "seeds", "scenarios",
               "policies", "uncertainty", "acquisitions", "campaign_overrides", "storage", "protocol",
               "severity_reference", "rf_cv_grid"}
    if configuration.get("schema_version") not in {3, 4} or set(configuration) - allowed:
        raise ValueError("Use the unified run configuration, configs/campaign/matrix.yaml")
    protocol = configuration.get("protocol", "legacy_comparison")
    if protocol not in {"legacy_comparison", "sa_bo", "sa_bo_a0_a5", "design_campaign", "simulation", "set_sa_bo"} or jobs < 1:
        raise ValueError("Unknown campaign protocol or nonpositive job count")
    word_protocol = protocol in {"sa_bo", "sa_bo_a0_a5"}
    design_protocol = protocol in {"design_campaign", "simulation"}
    set_protocol = protocol == "set_sa_bo"
    if set_protocol and configuration["schema_version"] != 4:
        raise ValueError("Set-SA-BO requires configuration schema_version 4")
    subset = any(value is not None for value in (
        seeds, rounds_override, policies_override, scenarios_override, models, tasks, acquisitions,
        settings_override,
    ))
    default_output = Path(configuration["output"]).resolve()
    target = output.resolve() if output is not None else default_output
    if subset and target == default_output:
        raise ValueError("Use a separate --output for a subset or modified experiment")
    for parent in target.parents:
        if (parent / "manifest.json").is_file():
            raise ValueError(f"Cannot save a campaign inside an existing result bundle: {parent}")
    configuration["seeds"] = seeds if seeds is not None else configuration["seeds"]
    configuration["scenarios"] = (scenarios_override if scenarios_override is not None else
                                   configuration["scenarios"])
    configuration["policies"] = (policies_override if policies_override is not None else
                                  configuration["policies"])
    configuration["acquisitions"] = (acquisitions if acquisitions is not None else
                                      configuration.get("acquisitions", ["ei"]))
    if rounds_override is not None:
        configuration.setdefault("campaign_overrides", {})["rounds"] = rounds_override
    if settings_override is not None:
        configuration.setdefault("campaign_overrides", {}).update(settings_override)
    policy_names = DESIGN_METHOD_NAMES if design_protocol else ALL_METHOD_NAMES
    for key, allowed_values in (("scenarios", {"random", "S1", "S2", "S3"}),
                                ("policies", set(policy_names)),
                                ("acquisitions", {"ei", "pi", "pessimistic_20"})):
        values = configuration[key]
        if not values or len(set(values)) != len(values) or set(values) - allowed_values:
            raise ValueError(f"Invalid or repeated {key}")
    if "ei" not in configuration["acquisitions"] and not SCORE_POLICIES.intersection(
        configuration["policies"]
    ):
        raise ValueError("PI and pessimistic quantiles require at least one score policy")
    if design_protocol and configuration["acquisitions"] != ["ei"]:
        raise ValueError("Design campaign uses standard EI only")
    active_seeds = configuration["seeds"]
    if (not active_seeds or len(set(active_seeds)) != len(active_seeds) or
            any(not isinstance(value, int) or isinstance(value, bool) or value < 0
                for value in active_seeds)):
        raise ValueError("Seeds must be unique nonnegative integers")
    selected_models = configuration["models"]
    if len({model["id"] for model in selected_models}) != len(selected_models):
        raise ValueError("Duplicate model IDs")
    if models is not None:
        if set(models) - {model["id"] for model in selected_models}:
            raise ValueError("Requested model is absent from the configuration")
        selected_models = [model for model in selected_models if model["id"] in models]
    if not selected_models:
        raise ValueError("At least one model is required")
    remote_models = {"tabpfn_numeric", "tabpfn_text"}
    remote = [model for model in selected_models
              if (model.get("specification") or {}).get("name") in remote_models]
    if remote and (not design_protocol or models is None):
        raise ValueError("Select a TabPFN mode explicitly with --models in the design campaign")
    if remote and (not (os.getenv("TABPFN_API_KEY") or os.getenv("PRIORLABS_API_KEY"))):
        raise ValueError("TabPFN needs TABPFN_API_KEY or PRIORLABS_API_KEY")
    if remote and any(model["specification"]["parameters"].get("allow_remote") is not True
                      for model in remote):
        raise ValueError("TabPFN requires allow_remote: true")
    configuration["models"] = selected_models
    task_specs = []
    for value in configuration["task_configs"]:
        path = Path(value)
        task = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
        if not isinstance(task, Mapping):
            raise TypeError(f"Invalid task configuration: {path}")
        task_id = task.get("task_id")
        if "curation" in task:
            if task["data"].get("duplicate_policy") != "forbid":
                raise ValueError(f"Curated task must forbid duplicate aggregation: {task_id}")
            curation = task["curation"]
            manifest_path = Path(curation["manifest"])
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if (manifest.get("output_sha256") != sha256(Path(task["raw_data"]))
                    or manifest.get("id_column") != task["data"]["id_column"]
                    or manifest.get("clean_id_column") != "clean_id"
                    or set(manifest.get("target_columns", [])) != set(
                        task["data"].get("property_columns", [task["data"]["target"]])
                    )):
                raise ValueError(f"Curated input does not match its manifest: {task_id}")
            curation_paths = [manifest_path, *(manifest_path.parent / name for name in curation["artifacts"])]
            for artifact in curation_paths:
                if (artifact.name != "manifest.json"
                        and manifest["artifact_sha256"][artifact.name] != sha256(artifact)):
                    raise ValueError(f"Curation evidence has changed: {artifact}")
            task["curation"]["_hashes"] = {
                str(artifact): sha256(artifact) for artifact in curation_paths
            }
        if (not isinstance(task_id, str) or not task_id.strip() or task_id in {".", ".."}
                or any(character in task_id for character in '/\\:<>"|?*')):
            raise ValueError("task_id must be a nonempty, portable directory name")
        if tasks is None or task["task_id"] in tasks:
            task_specs.append((path, task))
    if not task_specs or (tasks is not None and set(tasks) - {
        task["task_id"] for _, task in task_specs
    }):
        raise ValueError("Requested tasks must occur in task_configs")
    configuration["task_configs"] = [str(path) for path, _ in task_specs]
    configuration["output"] = str(target)
    uncertainty = UncertaintySettings.from_dict(configuration.get("uncertainty", {}))
    source_paths = _sources(config_path, [path for path, _ in task_specs])
    source_hashes = {path.as_posix(): sha256(path) for path in source_paths}
    input_hashes = {task["raw_data"]: sha256(Path(task["raw_data"])) for _, task in task_specs}
    for _, task in task_specs:
        if "curation" in task:
            input_hashes.update(task["curation"]["_hashes"])
    reference_path = configuration.get("severity_reference") if design_protocol else None
    if reference_path:
        input_hashes[reference_path] = sha256(Path(reference_path))
    if design_protocol:
        for _, task in task_specs:
            if path := task.get("feature_reference"):
                reference = json.loads(Path(path).read_text(encoding="utf-8"))
                if (reference["task_id"] != task["task_id"]
                        or reference["feature_columns"] != list(task["data"]["feature_roles"])):
                    raise ValueError(f"Feature order does not match the reference: {task['task_id']}")
                input_hashes[path] = sha256(Path(path))
    environment = {"python": platform.python_version(), **{
        package: importlib.metadata.version(package)
        for package in ("numpy", "pandas", "scipy", "scikit-learn", "matplotlib")
    }}
    if any((model.get("specification") or {}).get("name") == "catboost_ensemble"
           for model in selected_models):
        environment["catboost"] = importlib.metadata.version("catboost")
    if remote:
        try:
            environment["tabpfn-client"] = importlib.metadata.version("tabpfn-client")
        except importlib.metadata.PackageNotFoundError as error:
            raise ValueError("Install the models-tabpfn extra before running TabPFN") from error
    identity = {"configuration": configuration, "sources": source_hashes,
                "inputs": input_hashes, "environment": environment}
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    database = target / "data" / "campaign.sqlite"
    if target.exists() and any(target.iterdir()) and not (resume and database.exists()):
        raise FileExistsError(f"Use an empty output or --resume with its matching database: {target}")
    target.mkdir(parents=True, exist_ok=True)
    database.parent.mkdir(exist_ok=True)
    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE IF NOT EXISTS metadata (fingerprint TEXT NOT NULL)")
        previous = connection.execute("SELECT fingerprint FROM metadata").fetchone()
        if previous and previous[0] != fingerprint:
            raise ValueError("Resume rejected: source/configuration/input/environment fingerprint changed")
        if not previous:
            connection.execute("INSERT INTO metadata VALUES (?)", (fingerprint,))
        columns = ", ".join(f'"{table}" BLOB' for table in TABLES)
        connection.execute(f"CREATE TABLE IF NOT EXISTS runs (run_key TEXT PRIMARY KEY, {columns})")
    atomic_json(target / "effective_config.json", configuration)
    atomic_json(target / "provenance.json", {**identity, "fingerprint": fingerprint})
    evidence_directory = target / "curation_evidence"
    for _, task in task_specs:
        if "curation" not in task:
            continue
        for filename, expected_hash in task["curation"]["_hashes"].items():
            source = Path(filename)
            snapshot = evidence_directory / task["task_id"] / source.name
            snapshot.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, snapshot)
            if sha256(snapshot) != expected_hash:
                raise ValueError(f"Curation evidence changed during snapshot: {source}")
    if not (target / "source.zip").exists():
        temporary = target / "source.zip.tmp"
        with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in source_paths:
                archive.write(path, _archive_name(path))
        os.replace(temporary, target / "source.zip")
    expected, finished = 0, 0
    case_records = []
    initial_records = []
    frozen_models = []
    with sqlite3.connect(database) as connection:
        completed_keys = {row[0] for row in connection.execute("SELECT run_key FROM runs")}
    scheduled = []
    for _, task in task_specs:
        raw = pd.read_csv(task["raw_data"], dtype={task["data"]["id_column"]: str})
        if design_protocol:
            directory = target / "raw"
            directory.mkdir(exist_ok=True)
            snapshot = directory / f"{task['task_id']}.csv"
            temporary = snapshot.with_suffix(".csv.tmp")
            shutil.copyfile(task["raw_data"], temporary)
            if sha256(temporary) != input_hashes[task["raw_data"]]:
                raise ValueError("Source data changed while the campaign was being prepared")
            os.replace(temporary, snapshot)
        data = prepare_data(raw, task["data"], composition_clusters=word_protocol)
        settings_values = {**task["campaign"], **configuration.get("campaign_overrides", {})}
        if design_protocol:
            settings_values["batch_size"] = max(5, round(0.02 * len(data.ids)))
            oracle = pd.concat([data.provenance, data.features, data.text_features], axis=1).assign(
                cluster=data.clusters, true_y=data.targets, is_top_alloy=data.top,
            )
            atomic_csv(target / "data" / "definitions" / f"{task['task_id']}.csv", oracle)
        settings = CampaignSettings(**settings_values)
        cal = uncertainty.calibration
        needs_calibration = not design_protocol and bool(
            {
                "ei_global", "ei_severity", "ei_gate_severity",
                "set_ry_grid", "set_ry", "set_ry_bidir", "set_sa_bo",
            }.intersection(
                configuration["policies"]
            )
        )
        min_cal_initial = (
            int(math.ceil(cal.min_fit_samples / cal.fit_fraction))
            if needs_calibration and cal.fit_fraction > 0
            else None
        )
        cases, skipped = make_cases(
            data,
            settings.batch_size,
            configuration["scenarios"],
            initial_fraction=settings.initial_fraction,
            min_samples=settings.neighbors,
            min_initial_samples=min_cal_initial,
            word_protocol=word_protocol,
            design_protocol=design_protocol,
        )
        if not cases:
            raise ValueError(f"No eligible campaign cases for {task['task_id']}")
        case_records.append({"task_id": task["task_id"], "cases": cases, "skipped": skipped,
                             "unique_rows": len(data.ids), "campaign": asdict(settings),
                             **({"p80": data.high_threshold, "top_count": int(data.top.sum()),
                                 "top_threshold": data.top_threshold,
                                 "clusters": task["data"]["clusters"]} if design_protocol else {})})
        if design_protocol and (reference_file := task.get("feature_reference")):
            release = json.loads(Path(reference_file).read_text(encoding="utf-8"))
            case_records[-1]["input_reference"] = {
                "raw_rows": len(raw), "released_raw_rows": release["n_samples"],
                "matches_released_source_hash": input_hashes[task["raw_data"]]
                == release["master_data"]["sha256"],
            }
        initial_sets = {}
        reference_diagnostics = None
        if reference_path:
            from scripts.simulation.results import round_severity, severity_reference

            reference = severity_reference(Path(reference_path), task["task_id"], len(data.features.columns))
            reference_diagnostics = round_severity(data, reference)
            case_records[-1]["severity_reference"] = dict(zip(("Wx", "Wy"), reference, strict=True))
        for case in cases:
            for seed in active_seeds:
                initial = initial_indices(
                    data, case, seed, settings.initial_fraction, min_samples=settings.neighbors,
                    word_protocol=word_protocol, design_protocol=design_protocol,
                )
                initial_sets[case["case"], seed] = initial
                initial_records.append({
                    "task_id": task["task_id"], **case, "seed": seed, "n_initial": len(initial),
                    "initial_ids_sha256": compute_labelled_hash(data.ids[initial]),
                    "initial_ids": json.dumps(data.ids[initial].tolist(), ensure_ascii=False),
                    "initial_top_n": int(data.top[initial].sum()),
                    "initial_above_p80_n": int((data.targets[initial] > data.high_threshold).sum()),
                    "initial_hidden_cluster_n": int((data.clusters[initial] == case["hidden_cluster"]).sum()),
                    "p80": data.high_threshold,
                })
        for model in selected_models:
            model_spec = model.get("specification") or task["model"]
            model_features = None
            if design_protocol:
                if model_spec["name"] not in {"rf", *remote_models}:
                    raise ValueError("Design campaign supports RF, TabPFN Numeric and TabPFN Text")
                if model_spec["name"] == "rf":
                    model_spec = {"name": "rf", "parameters": {
                        **model_spec["parameters"], "tree_std_ddof": 1,
                    }}
                    if "rf_cv_grid" in configuration:
                        model_spec, tuning = freeze_rf(data, model_spec,
                                                       fraction=settings.initial_fraction,
                                                       grid=configuration["rf_cv_grid"],
                                                       jobs=jobs)
                        tuning_ids = set(tuning["initial_ids"])
                        tuning["n_outside_L0"] = [
                            {"case": case, "seed": seed,
                             "count": len(tuning_ids - set(data.ids[initial]))}
                            for (case, seed), initial in initial_sets.items()
                        ]
                    else:
                        tuning = None
                else:
                    tuning = None
                    model_features = design_model_features(data, task["data"], model_spec)
                frozen_models.append({"task_id": task["task_id"], "model_id": model["id"],
                                      "specification": model_spec, "tuning": tuning})
            elif model_spec["name"] not in {
                "rf", "extra_trees", "catboost_ensemble",
                *({"gp", "ry_weighted_ensemble"} if set_protocol else set()),
            }:
                raise ValueError("Campaign comparison requires a standardized numeric ensemble")
            for acquisition in configuration["acquisitions"]:
                active = replace(uncertainty, acquisition=acquisition)
                for case in cases:
                    for seed in active_seeds:
                        initial = initial_sets[case["case"], seed]
                        for policy in configuration["policies"]:
                            if acquisition != "ei" and policy not in SCORE_POLICIES:
                                continue
                            expected += 1
                            run_key = json.dumps([task["task_id"], model["id"], acquisition,
                                                  case["case"], seed, policy])
                            if run_key in completed_keys:
                                finished += 1
                                continue
                            scheduled.append(delayed(_run_and_encode)(
                                run_key, data, initial, case=case, seed=seed, policy_name=policy,
                                model_spec=model_spec, settings=settings,
                                uncertainty=active,
                                design_protocol=design_protocol, model_features=model_features,
                                set_protocol=set_protocol,
                                round_diagnostics=reference_diagnostics,
                                record_scores=(seed == active_seeds[0] and configuration.get(
                                    "storage", {}).get("candidate_scores_first_seed", True)),
                            ))
    atomic_csv(target / "data/initial_design.csv", pd.DataFrame(initial_records))
    if design_protocol:
        temporary = target / "config.yaml.tmp"
        temporary.write_text(yaml.safe_dump({**configuration, "resolved_cases": case_records,
                                            "resolved_tasks": [task for _, task in task_specs],
                                            "frozen_models": frozen_models}, sort_keys=False),
                             encoding="utf-8")
        os.replace(temporary, target / "config.yaml")
    placeholders = ",".join("?" for _ in range(len(TABLES) + 1))
    print(f"{protocol}: {finished}/{expected} complete; {jobs} worker(s)", flush=True)
    with parallel_config(backend="loky", inner_max_num_threads=1):
        results = Parallel(n_jobs=jobs, return_as="generator_unordered", batch_size=1)(scheduled)
        for run_key, blobs, elapsed in results:
            with sqlite3.connect(database) as connection:
                connection.execute(f"INSERT INTO runs VALUES ({placeholders})", (run_key, *blobs))
            finished += 1
            task, model, acquisition, case, seed, policy = json.loads(run_key)
            print(f"[{finished}/{expected}] {task} {model} {acquisition} {case} "
                  f"seed={seed} {policy_names[policy]} {elapsed:.1f}s", flush=True)
    selections = read_run_tables(database, "selections")
    rounds = read_run_tables(database, "rounds")
    registry = method_registry(configuration["policies"], design=design_protocol)
    has_tuning = any(record["tuning"] is not None for record in frozen_models)
    manifest = {"schema_version": 4 if set_protocol else 3, "status": "complete",
                "protocol": protocol,
                "result_scope": "subset" if subset else "configured_matrix",
                "expected_runs": expected, "finished_runs": finished,
                "cases": case_records, "coverage_level": uncertainty.calibration.level,
                "seeds": active_seeds, "models": [model["id"] for model in selected_models],
                "result_schema_version": 8 if set_protocol else 6 if design_protocol else 5,
                **({"set_coordinate_definition": "prototype_W1_over_labelled_random_CV_W1",
                    "coverage_gain_definition": "facility_location_relaxation_not_mass_balanced_W1",
                    "uncertainty_guarantee": "empirical_under_adaptive_OOD_and_overlapping_OOF",
                    "internal_split_audit_version": 1,
                    "internal_split_exclusion_rule": (
                        "skip_constant_target_or_insufficient_size_preserve_original_split_seeds;"
                        "require_random_and_frontier_or_cluster_evidence_and_minimum_unique_fit_ids"
                    ),
                    } if set_protocol else {}),
                **({"oracle_scope": "fixed_definitions_and_post_selection_evaluation",
                    "hyperparameter_scope": ("seed_1_S1_L0_shared_across_runs" if has_tuning
                                             else "preset_parameters_without_label_driven_search"),
                    "model_seed_schedule": "seed*1000+round",
                    "cross_run_label_independence": not has_tuning,
                    } if design_protocol else {}),
                "method_names": dict(zip(registry.policy, registry.method_name, strict=True)),
                "protocol_name": "simulated_design_campaign" if design_protocol else protocol,
                "fingerprint": fingerprint,
                "created_utc": datetime.now(timezone.utc).isoformat()}
    if design_protocol:
        manifest["method_naming"] = {"registry": "reported/method_names.csv"}
        from scripts.simulation.results import export_results

        export_results(target, rounds, selections, manifest)
    else:
        from scripts.campaign.plot_comparison import render_campaign
        from scripts.campaign.report import generate_campaign_report

        metrics = evaluate_campaign(rounds, selections)
        coverage, annotated = coverage_table(selections)
        comparisons = hypothesis_tests(metrics, annotated)
        atomic_csv(target / "data" / "selections.csv", annotated)
        atomic_csv(target / "data" / "rounds.csv", rounds)
        atomic_csv(target / "diagnostics" / "metrics.csv", metrics)
        atomic_csv(target / "diagnostics" / "frontier_coverage.csv", coverage)
        atomic_csv(target / "diagnostics" / "hypothesis_tests.csv", comparisons)
        fits = read_run_tables(database, "calibration_fit")
        atomic_csv(target / "diagnostics" / "calibration_fit.csv", fits)
        if set_protocol:
            skipped_count = (int(fits.n_internal_splits_skipped.sum())
                             if "n_internal_splits_skipped" in fits else 0)
            manifest["internal_split_exclusions_total"] = skipped_count
            audit_columns = [name for name in (
                "task_id", "model_id", "acquisition", "case", "seed", "policy", "round",
                "n_internal_splits_used", "n_internal_splits_skipped", "internal_split_exclusions",
            ) if name in fits]
            atomic_csv(target / "diagnostics" / "internal_split_audit.csv", fits[audit_columns])
        atomic_csv(target / "diagnostics" / "skill_monitor.csv", read_run_tables(database, "skill_monitor"))
        render_campaign(target, rounds, coverage, fits, jobs=jobs)
        generate_campaign_report(target, manifest, metrics, coverage, comparisons, fits)
        diagnostic_report = target / "diagnostics/campaign_report_zh.md"
        if not set_protocol and diagnostic_report.exists():
            (target / "reported").mkdir(exist_ok=True)
            diagnostic_report.replace(target / "reported/campaign_report_zh.md")
        manifest["method_naming"] = {"registry": "reported/method_names.csv"}
    atomic_csv(target / "reported/method_names.csv", registry)
    if set_protocol:
        manifest["artifact_layout"] = {
            "strategy_report": "reported/strategy_comparison_report.md",
            "strategy_figures": "reported/figures/",
            "task_curves": "diagnostics/task_curves/",
            "diagnostic_report": "diagnostics/campaign_report_zh.md",
            "paper_bundle": "output/paper/set_sa_bo/",
        }
        manifest["related_bundles"] = [
            {"role": "independent_ti_uts_mechanism_diagnostic",
             "path": "output/campaign/fixed_pool"},
            {"role": "independent_paper_mechanism_figures_and_report",
             "path": "output/paper/set_sa_bo"},
        ]
    manifest["artifacts_sha256"] = {
        path.relative_to(target).as_posix(): sha256(path)
        for path in sorted(target.rglob("*"))
        if path.is_file() and path.name != "manifest.json"
        and (not set_protocol or path.relative_to(target).parts[0] != "reported")
    }
    atomic_json(target / "manifest.json", manifest)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--rounds", type=int)
    parser.add_argument("--policies", type=str, nargs="+")
    parser.add_argument("--scenarios", type=str, nargs="+")
    parser.add_argument("--resume", action="store_true")
    add_jobs_argument(parser, default=DEFAULT_JOBS)
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--tasks", nargs="+")
    parser.add_argument("--acquisitions", nargs="+", choices=["ei", "pi", "pessimistic_20"])
    parser.add_argument("--kappa", type=float)
    parser.add_argument("--rho", type=float)
    parser.add_argument("--coverage-quantile", type=float)
    parser.add_argument("--batch-cluster-limit", type=int)
    args = parser.parse_args()

    with threadpool_limits(limits=1):
        run(
            args.config,
            output=args.output,
            seeds=args.seeds,
            rounds_override=args.rounds,
            policies_override=args.policies,
            scenarios_override=args.scenarios,
            resume=args.resume,
            jobs=args.jobs,
            models=args.models,
            tasks=args.tasks,
            acquisitions=args.acquisitions,
            settings_override={key: value for key, value in {
                "kappa": args.kappa, "exploration_fraction": args.rho,
                "coverage_quantile": args.coverage_quantile,
                "batch_cluster_limit": args.batch_cluster_limit,
            }.items() if value is not None} or None,
        )


if __name__ == "__main__":
    main()
