"""One-click updater for Set-SA-BO campaign runs, diagnostics, figures (1-5 & S1-S5), and report."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from campaign import (
    CampaignSettings,
    compute_labelled_hash,
    initial_indices,
    make_cases,
    prepare_data,
)
from campaign.engine import UncertaintySettings
from campaign.evaluation import coverage_table, evaluate_campaign, hypothesis_tests
from campaign.naming import method_registry
from scripts._shared.io import atomic_csv, atomic_json, sha256
from scripts._shared.parallel import DEFAULT_JOBS, add_jobs_argument, validate_jobs
from scripts.campaign.plot_comparison import render_campaign
from scripts.campaign.report import generate_campaign_report
from scripts.reproduce._campaign_merge import (
    annotate_selections,
    expected_run_keys,
    stream_merge,
    validate_complete_runs,
)

REPOSITORY = Path(__file__).resolve().parents[2]
DEFAULT_MATRIX = Path("configs/campaign/matrix.yaml")
DEFAULT_FIGURES = Path("configs/campaign/figures.yaml")
DEFAULT_SUPPLEMENTARY = Path("configs/campaign/figures_supplementary.yaml")
RUN_KEY = ["task_id", "model_id", "acquisition_rule", "case", "seed", "policy"]


def _load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8-sig"))


def _task_ids(matrix: dict[str, Any]) -> list[str]:
    return [
        _load_yaml(REPOSITORY / item)["task_id"]
        for item in matrix["task_configs"]
    ]


def _missing_combinations(
    rounds: pd.DataFrame | None,
    task_ids: list[str],
    scenarios: list[str],
    policies: list[str],
    models: list[str],
    seeds: list[int],
    *,
    initial: pd.DataFrame | None = None,
    acquisitions: list[str] | None = None,
) -> list[tuple[str, str, str]]:
    """Return missing (task_id, scenario, policy) cells relative to existing rounds."""
    if rounds is None or rounds.empty:
        return [(t, s, p) for t in task_ids for s in scenarios for p in policies]
    existing_cells: set[tuple[str, str, str]] = set()
    needed_pairs = len(models) * len(seeds)
    grouped = rounds.groupby(["task_id", "scenario", "policy"], observed=True)
    for key, part in grouped:
        if initial is not None:
            task, scenario, _ = key
            cases = initial.loc[
                initial.task_id.eq(task) & initial.scenario.eq(scenario), ["case", "seed"]
            ].drop_duplicates()
            factors = pd.DataFrame(
                [(model, acquisition) for model in models
                 for acquisition in (acquisitions or ["ei"])],
                columns=["model_id", "acquisition_rule"],
            )
            expected = cases.merge(factors, how="cross")
            columns = ["case", "seed", "model_id", "acquisition_rule"]
            check = expected.merge(part[columns].drop_duplicates(), on=columns,
                                   how="left", indicator=True)
            complete = not expected.empty and check._merge.eq("both").all()
        else:
            pairs = part.loc[part.model_id.isin(models) & part.seed.isin(seeds),
                             ["model_id", "seed"]].drop_duplicates()
            complete = len(pairs) == needed_pairs
        if complete:
            existing_cells.add((str(key[0]), str(key[1]), str(key[2])))
    return [
        (t, s, p)
        for t in task_ids
        for s in scenarios
        for p in policies
        if (t, s, p) not in existing_cells
    ]


def _resolved_initial_design(matrix: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, dict]]:
    uncertainty = UncertaintySettings.from_dict(matrix.get("uncertainty", {}))
    cal = uncertainty.calibration
    min_initial = (math.ceil(cal.min_fit_samples / cal.fit_fraction)
                   if set(matrix["policies"]).intersection({
                       "ei_global", "ei_severity", "ei_gate_severity",
                       "set_ry_grid", "set_ry", "set_ry_bidir", "set_sa_bo",
                   }) else None)
    records, task_settings = [], {}
    for value in matrix["task_configs"]:
        task = _load_yaml(REPOSITORY / value)
        raw = pd.read_csv(REPOSITORY / task["raw_data"],
                          dtype={task["data"]["id_column"]: str})
        data = prepare_data(raw, task["data"])
        settings = CampaignSettings(**{
            **task["campaign"], **matrix.get("campaign_overrides", {}),
        })
        task_settings[task["task_id"]] = {
            "batch_size": settings.batch_size, "rounds": settings.rounds,
            "pool_budget_fraction": settings.pool_budget_fraction,
            "unique_rows": len(data.ids), "feature_count": len(data.features.columns),
            "top_count": int(data.top.sum()), "raw_data": task["raw_data"],
        }
        cases, _ = make_cases(
            data, settings.batch_size, matrix["scenarios"],
            initial_fraction=settings.initial_fraction, min_samples=settings.neighbors,
            min_initial_samples=min_initial,
        )
        for case in cases:
            for seed in matrix["seeds"]:
                indices = initial_indices(data, case, seed, settings.initial_fraction,
                                          min_samples=settings.neighbors)
                records.append({
                    "task_id": task["task_id"], "case": case["case"],
                    "scenario": case["scenario"], "seed": seed,
                    "initial_ids_sha256": compute_labelled_hash(data.ids[indices]),
                })
    return pd.DataFrame(records), task_settings


def _find_docx_python(explicit: str | None) -> str:
    if explicit:
        return explicit
    for candidate in (sys.executable, shutil.which("python") or "python"):
        try:
            proc = subprocess.run(
                [candidate, "-c", "import docx, pandas, yaml, PIL, scipy, matplotlib"],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode == 0:
                return candidate
        except OSError:
            continue
    return sys.executable


def _run_module(python_exe: str, module: str, args: list[str], jobs: int | None = None) -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{REPOSITORY / 'src'}{os.pathsep}{REPOSITORY}"
    if jobs is not None:
        env["LOKY_MAX_CPU_COUNT"] = str(jobs)
    cmd = [python_exe, "-B", "-m", module, *args]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=REPOSITORY, env=env, check=True)


def _sync_bundle_to_matrix(
    output_dir: Path,
    matrix_path: Path,
    matrix: dict[str, Any],
    delta_dirs: list[Path],
    *,
    jobs: int = DEFAULT_JOBS,
) -> bool:
    """Validate complete run identities and stage replacements without deleting source bundles."""
    task_ids = _task_ids(matrix)
    expected_initial, task_settings = _resolved_initial_design(matrix)
    expected = expected_run_keys(expected_initial, matrix)
    roots = ([output_dir] if (output_dir / "data/rounds.csv").is_file() else []) + delta_dirs
    if not roots:
        raise RuntimeError("No campaign result tables available to build target bundle")
    if not delta_dirs and (output_dir / "manifest.json").is_file():
        manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
        if (manifest.get("status") == "complete"
                and manifest.get("expected_runs") == len(expected)
                and manifest.get("finished_runs") == len(expected)
                and manifest.get("merge_schema_version") == 1
                and json.loads((output_dir / "effective_config.json").read_text(encoding="utf-8"))
                == matrix):
            rounds = pd.read_csv(output_dir / "data/rounds.csv", low_memory=False)
            initial = pd.read_csv(output_dir / "data/initial_design.csv")
            validate_complete_runs(rounds, expected, initial, task_settings)
            return False
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix="_update_staging_", dir=output_dir.parent))
    for sub in ("data", "diagnostics", "reported"):
        (staging / sub).mkdir(parents=True, exist_ok=True)
    initial, rounds, selections, fits, sources = stream_merge(
        roots, staging, matrix, task_ids, task_settings, expected_initial,
    )
    output_root = (REPOSITORY / "output/campaign").resolve()
    archive_root = (REPOSITORY / "archive/results/campaign_legacy").resolve()
    for target in (output_dir.resolve(), staging.resolve()):
        if not target.is_relative_to(output_root) or target == output_root:
            raise ValueError(f"Refusing to move a bundle outside the campaign output root: {target}")
    backup = None
    if output_dir.exists():
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        backup = archive_root / f"strategy_comparison_pre_update_{stamp}"
        if not backup.resolve().is_relative_to(archive_root) or backup.exists():
            raise ValueError(f"Unsafe or existing campaign backup destination: {backup}")
        sources[0]["original_path"] = sources[0]["path"]
        sources[0]["path"] = str(backup)
        run_sources = pd.read_csv(staging / "data/run_sources.csv", low_memory=False)
        run_sources.loc[run_sources.source_path.eq(str(output_dir.resolve())), "source_path"] = str(backup)
        atomic_csv(staging / "data/run_sources.csv", run_sources)
        atomic_json(staging / "merge_sources.json", {"schema_version": 1, "sources": sources})
    print(f"Validated {len(expected):,} complete campaign runs; evaluating summaries", flush=True)
    metrics = evaluate_campaign(rounds, selections)
    coverage, annotated = coverage_table(selections)
    comparisons = hypothesis_tests(metrics, annotated)
    annotate_selections(staging / "data/selections.csv", coverage)
    atomic_csv(staging / "diagnostics/metrics.csv", metrics)
    atomic_csv(staging / "diagnostics/frontier_coverage.csv", coverage)
    atomic_csv(staging / "diagnostics/hypothesis_tests.csv", comparisons)
    audit_columns = [name for name in (
        "task_id", "model_id", "acquisition_rule", "case", "seed", "policy", "round",
        "n_internal_splits_used", "n_internal_splits_skipped", "internal_split_exclusions",
    ) if name in fits]
    atomic_csv(staging / "diagnostics/internal_split_audit.csv", fits[audit_columns])
    render_campaign(staging, rounds, coverage, fits, jobs=jobs)
    registry = method_registry(matrix["policies"], design=False)
    atomic_csv(staging / "reported/method_names.csv", registry)
    case_records = []
    for task_id in task_ids:
        cases = initial.loc[initial.task_id.eq(task_id),
                            ["case", "scenario", "hidden_cluster"]].drop_duplicates()
        case_records.append({
            "task_id": task_id,
            "cases": [{"case": str(row.case), "scenario": str(row.scenario),
                       "hidden_cluster": None if pd.isna(row.hidden_cluster)
                       else int(row.hidden_cluster)} for row in cases.itertuples(index=False)],
            "campaign": task_settings[task_id],
        })
    identity = {"configuration": matrix, "sources": sources,
                "updater_sha256": sha256(Path(__file__)),
                "merge_script_sha256": sha256(REPOSITORY / "scripts/reproduce/_campaign_merge.py")}
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    manifest = {
        "schema_version": 4, "merge_schema_version": 1, "status": "complete",
        "fingerprint": fingerprint, "protocol": matrix.get("protocol", "set_sa_bo"),
        "result_scope": "configured_matrix", "expected_runs": len(expected),
        "finished_runs": len(expected), "cases": case_records,
        "coverage_level": UncertaintySettings.from_dict(
            matrix.get("uncertainty", {})
        ).calibration.level,
        "seeds": matrix["seeds"], "models": [model["id"] for model in matrix["models"]],
        "result_schema_version": 8,
        "method_names": dict(zip(registry.policy, registry.method_name, strict=True)),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "set_coordinate_definition": "prototype_W1_over_labelled_random_CV_W1",
        "coverage_gain_definition": "facility_location_relaxation_not_mass_balanced_W1",
        "uncertainty_guarantee": "empirical_under_adaptive_OOD_and_overlapping_OOF",
        "artifact_layout": {
            "strategy_report": "reported/strategy_comparison_report.md",
            "strategy_figures": "reported/figures/", "task_curves": "diagnostics/task_curves/",
            "diagnostic_report": "diagnostics/campaign_report_zh.md",
            "paper_bundle": "output/paper/set_sa_bo/",
        },
        "raw_run_sources": "data/run_sources.csv",
        "related_bundles": [{"role": "preserved_raw_run_source", "path": item["path"]}
                            for item in sources],
        "execution_recovery_sources": [
            {"source_path": item["path"], **item["execution_recovery"]}
            for item in sources if item.get("execution_recovery")
        ],
    }
    generate_campaign_report(staging, manifest, metrics, coverage, comparisons, fits)
    report = staging / "diagnostics/campaign_report_zh.md"
    text = report.read_text(encoding="utf-8")
    text = text.replace(
        "source.zip 保存运行时源码；SQLite 保存逐运行检查点，支持指纹一致的 --resume。",
        "本合并包的 data/run_sources.csv 记录逐运行来源、结果包指纹和原始执行指纹；"
        "sources/ 保存各来源的配置、manifest、provenance 和可用的源码快照。"
        "逐运行 SQLite 检查点保留在原始来源包中，断点续跑只针对来源包。",
    )
    report.write_text(text, encoding="utf-8")
    atomic_json(staging / "effective_config.json", matrix)
    atomic_json(staging / "provenance.json", {**identity, "fingerprint": fingerprint})
    source_dir = staging / "sources"
    for index, root in enumerate(roots):
        snapshot = source_dir / str(index)
        snapshot.mkdir(parents=True, exist_ok=True)
        for filename in ("manifest.json", "provenance.json", "effective_config.json", "source.zip"):
            source = root / filename
            if source.is_file():
                shutil.copy2(source, snapshot / filename)
        if (root / "execution_recovery").is_dir():
            shutil.copytree(root / "execution_recovery", snapshot / "execution_recovery")
    manifest["artifacts_sha256"] = {
        path.relative_to(staging).as_posix(): sha256(path)
        for path in sorted(staging.rglob("*"))
        if path.is_file() and path != staging / "manifest.json"
        and path.relative_to(staging).parts[0] != "reported"
    }
    atomic_json(staging / "manifest.json", manifest)
    if backup is not None:
        backup.parent.mkdir(parents=True, exist_ok=True)
        output_dir.rename(backup)
    try:
        staging.rename(output_dir)
    except OSError:
        if backup is not None and not output_dir.exists():
            backup.rename(output_dir)
        raise
    return True


def _refresh_task_curves(output_dir: Path, *, jobs: int = DEFAULT_JOBS) -> None:
    """Re-render per-task diagnostic curves from saved campaign CSVs and refresh manifest hashes."""
    rounds = pd.read_csv(output_dir / "data/rounds.csv", dtype={"task_id": str, "case": str, "scenario": str}, low_memory=False)
    coverage = pd.read_csv(output_dir / "diagnostics/frontier_coverage.csv")
    fits = pd.read_csv(output_dir / "diagnostics/calibration_fit.csv", dtype={"task_id": str, "case": str, "scenario": str}, low_memory=False)
    render_campaign(output_dir, rounds, coverage, fits, jobs=jobs)
    manifest_path = output_dir / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["artifacts_sha256"] = {
            path.relative_to(output_dir).as_posix(): sha256(path)
            for path in sorted(output_dir.rglob("*"))
            if path.is_file() and path != manifest_path and path.relative_to(output_dir).parts[0] != "reported"
        }
        atomic_json(manifest_path, manifest)


def update_all(
    matrix_path: Path,
    figures_path: Path,
    supp_path: Path,
    *,
    jobs: int = DEFAULT_JOBS,
    figures_only: bool = False,
    resume: bool = False,
    extra_deltas: list[Path] | None = None,
    report_python: str | None = None,
) -> None:
    """Sync campaign matrix -> run missing delta cells (if any) -> rebuild Fig. 1-5, Fig. S1-S5, and reports."""
    jobs = validate_jobs(jobs)
    matrix_abs = REPOSITORY / matrix_path
    matrix = _load_yaml(matrix_abs)
    output_dir = REPOSITORY / matrix["output"]
    task_ids = _task_ids(matrix)
    scenarios = list(matrix["scenarios"])
    policies = list(matrix["policies"])
    models = [m["id"] for m in matrix["models"]]
    seeds = [int(s) for s in matrix["seeds"]]
    resolved_extra_deltas = [(REPOSITORY / p).resolve() if not p.is_absolute() else p for p in (extra_deltas or [])]

    rounds_sources = []
    rounds_path = output_dir / "data/rounds.csv"
    if rounds_path.is_file():
        rounds_sources.append(rounds_path)
    for extra in resolved_extra_deltas:
        extra_rounds = extra / "data/rounds.csv"
        if extra_rounds.is_file():
            rounds_sources.append(extra_rounds)
    existing_rounds = None
    resolved_initial, _ = _resolved_initial_design(matrix)
    if rounds_sources:
        existing_rounds = pd.concat([
            pd.read_csv(path, usecols=[*RUN_KEY, "scenario"],
                        dtype={"task_id": str, "case": str, "scenario": str, "policy": str})
            for path in rounds_sources
        ], ignore_index=True)
    missing = _missing_combinations(
        existing_rounds, task_ids, scenarios, policies, models, seeds,
        initial=resolved_initial, acquisitions=list(matrix.get("acquisitions", ["ei"])),
    )
    delta_dirs: list[Path] = []
    if missing and not figures_only:
        missing_set = set(missing)
        missing_policies = sorted({p for _, _, p in missing})
        missing_tasks = sorted({t for t, _, _ in missing})
        # Check if missing combinations cover all tasks/scenarios for specific new policies (common case: adding strategies)
        full_policy_gap = all(
            (t, s, p) in missing_set
            for p in missing_policies
            for t in task_ids
            for s in scenarios
        )
        # Check if missing combinations cover all scenarios/policies for specific new tasks (common case: adding datasets)
        full_task_gap = all(
            (t, s, p) in missing_set
            for t in missing_tasks
            for s in scenarios
            for p in policies
        )
        delta_dir = output_dir.parent / "_delta_update"
        if delta_dir.exists() and not resume:
            raise FileExistsError(f"Preserved delta output already exists; use --resume: {delta_dir}")
        if full_policy_gap or full_task_gap:
            manifest_file = delta_dir / "manifest.json"
            if not (resume and manifest_file.is_file() and json.loads(manifest_file.read_text(encoding="utf-8")).get("status") == "complete"):
                run_args = [
                    "--config", matrix_path.as_posix(),
                    *(["--policies", *missing_policies] if full_policy_gap else ["--tasks", *missing_tasks]),
                    "--jobs", str(jobs),
                    "--output", delta_dir.relative_to(REPOSITORY).as_posix(),
                ]
                if resume and (delta_dir / "data/campaign.sqlite").is_file():
                    run_args.append("--resume")
                _run_module(sys.executable, "scripts.campaign.run", run_args, jobs=jobs)
            delta_dirs.append(delta_dir)
        else:
            by_task: dict[str, set[tuple[str, str]]] = {}
            for t, s, p in missing:
                by_task.setdefault(t, set()).add((s, p))
            groups: dict[frozenset[tuple[str, str]], list[str]] = {}
            for t, sp_set in by_task.items():
                groups.setdefault(frozenset(sp_set), []).append(t)
            for batch_idx, (sp_set, g_tasks) in enumerate(sorted(groups.items(), key=lambda item: sorted(item[1]))):
                g_scens = sorted({s for s, _ in sp_set})
                g_pols = sorted({p for _, p in sp_set})
                if len(sp_set) == len(g_scens) * len(g_pols):
                    sub_dir = delta_dir / f"batch_{batch_idx}"
                    manifest_file = sub_dir / "manifest.json"
                    if not (resume and manifest_file.is_file() and json.loads(manifest_file.read_text(encoding="utf-8")).get("status") == "complete"):
                        run_args = [
                            "--config", matrix_path.as_posix(),
                            "--tasks", *sorted(g_tasks),
                            "--scenarios", *g_scens,
                            "--policies", *g_pols,
                            "--jobs", str(jobs),
                            "--output", sub_dir.relative_to(REPOSITORY).as_posix(),
                        ]
                        if resume and (sub_dir / "data/campaign.sqlite").is_file():
                            run_args.append("--resume")
                        _run_module(sys.executable, "scripts.campaign.run", run_args, jobs=jobs)
                    delta_dirs.append(sub_dir)
                else:
                    for pol in g_pols:
                        p_tasks = sorted(g_tasks)
                        p_scens = sorted({s for s, p in sp_set if p == pol})
                        sub_dir = delta_dir / f"batch_{batch_idx}_{pol}"
                        manifest_file = sub_dir / "manifest.json"
                        if not (resume and manifest_file.is_file() and json.loads(manifest_file.read_text(encoding="utf-8")).get("status") == "complete"):
                            run_args = [
                                "--config", matrix_path.as_posix(),
                                "--tasks", *p_tasks,
                                "--scenarios", *p_scens,
                                "--policies", pol,
                                "--jobs", str(jobs),
                                "--output", sub_dir.relative_to(REPOSITORY).as_posix(),
                            ]
                            if resume and (sub_dir / "data/campaign.sqlite").is_file():
                                run_args.append("--resume")
                            _run_module(sys.executable, "scripts.campaign.run", run_args, jobs=jobs)
                        delta_dirs.append(sub_dir)
    elif missing and figures_only:
        print(f"Warning: --figures-only skipped {len(missing)} missing cells.", flush=True)

    changed = _sync_bundle_to_matrix(
        output_dir, matrix_abs, matrix, [*resolved_extra_deltas, *delta_dirs], jobs=jobs
    )
    print(f"Campaign data sync: {'rebuilt' if changed else 'already up to date'} ({output_dir})", flush=True)
    _run_module(sys.executable, "scripts.campaign.validate_bundle", [
        "--campaign", matrix["output"], "--config", matrix_path.as_posix(),
    ])
    if not changed and figures_only:
        _refresh_task_curves(output_dir, jobs=jobs)
        print(f"Refreshed single-task diagnostic curves ({output_dir / 'diagnostics/task_curves'})", flush=True)

    _run_module(sys.executable, "scripts.campaign.plot_main", ["--config", figures_path.as_posix()])
    _run_module(sys.executable, "scripts.campaign.plot_supplementary", ["--config", supp_path.as_posix()])
    _run_module(sys.executable, "scripts.campaign.plot_summary", ["--campaign", matrix["output"]])
    docx_py = _find_docx_python(report_python)
    _run_module(
        docx_py,
        "scripts.campaign.report_set_sa_bo",
        [
            "--campaign", matrix["output"],
            "--figures", str(_load_yaml(REPOSITORY / figures_path)["figure_root"]),
        ],
    )
    print("One-click Set-SA-BO update complete.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_MATRIX)
    parser.add_argument("--figures-config", type=Path, default=DEFAULT_FIGURES)
    parser.add_argument("--supplementary-config", type=Path, default=DEFAULT_SUPPLEMENTARY)
    add_jobs_argument(parser, default=DEFAULT_JOBS)
    parser.add_argument("--figures-only", action="store_true", help="Skip running new simulations; sync & re-render all figures/report")
    parser.add_argument("--resume", action="store_true", help="Resume an interrupted _delta_update SQLite checkpoint instead of clearing it")
    parser.add_argument("--extra-delta", type=Path, nargs="*", default=[], help="Optional pre-completed delta bundle directories to include")
    parser.add_argument("--report-python", type=str, default=None)
    args = parser.parse_args()
    update_all(
        args.config,
        args.figures_config,
        args.supplementary_config,
        jobs=args.jobs,
        figures_only=args.figures_only,
        resume=args.resume,
        extra_deltas=args.extra_delta,
        report_python=args.report_python,
    )


if __name__ == "__main__":
    main()
