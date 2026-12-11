"""Validate and stream complete campaign runs into a replacement result bundle."""

from __future__ import annotations

import json
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from campaign import compute_labelled_hash
from scripts._shared.io import atomic_csv, atomic_json, sha256
from scripts.reproduce._campaign_solver_recovery import read_recovery

RUN_KEY = ["task_id", "model_id", "acquisition_rule", "case", "seed", "policy"]
INITIAL_KEY = ["task_id", "case", "seed"]
TABLE_PATHS = {
    "initial": "data/initial_design.csv",
    "rounds": "data/rounds.csv",
    "selections": "data/selections.csv",
    "fits": "diagnostics/calibration_fit.csv",
    "skills": "diagnostics/skill_monitor.csv",
}
SELECTION_COLUMNS = [
    *RUN_KEY, "scenario", "hidden_cluster", "round", "sample_id", "acquired_at_batch_end",
    "is_top", "is_hidden_cluster", "realized_r_y", "r_x", "covered_90", "interval_width",
    "normalized_interval_width", "beyond_calibration", "n_train_before",
]


def read_table(path: Path, **kwargs: Any) -> Any:
    return pd.read_csv(path, dtype={
        "task_id": str, "case": str, "scenario": str, "sample_id": str,
        "initial_ids_sha256": str,
    }, low_memory=False, **kwargs)


def expected_run_keys(initial: pd.DataFrame, matrix: dict[str, Any]) -> pd.DataFrame:
    if initial.duplicated(INITIAL_KEY).any():
        raise ValueError("Duplicate initial design identities")
    seeds = set(matrix["seeds"])
    for values, part in initial.groupby(["task_id", "case", "scenario"], sort=True):
        if set(part.seed) != seeds:
            raise ValueError(f"Initial design has missing or unexpected seeds: {values}")
    factors = pd.DataFrame(product(
        [model["id"] for model in matrix["models"]],
        matrix.get("acquisitions", ["ei"]), matrix["policies"],
    ), columns=["model_id", "acquisition_rule", "policy"])
    return initial[[*INITIAL_KEY, "scenario"]].merge(factors, how="cross")


def validate_complete_runs(
    rounds: pd.DataFrame,
    expected: pd.DataFrame,
    initial: pd.DataFrame,
    settings: dict[str, dict[str, Any]],
) -> None:
    values = rounds[["round", "acquired", "n_labelled", "n_pool"]].to_numpy(dtype=float)
    if not np.isfinite(values).all() or np.any(values < 0) or np.any(values != np.floor(values)):
        raise ValueError("Campaign round labels and sample counts must be nonnegative integers")
    if rounds.duplicated([*RUN_KEY, "round"]).any():
        raise ValueError("Duplicate campaign round identities")
    actual = rounds[[*RUN_KEY, "scenario"]].drop_duplicates()
    check = expected.merge(actual, on=[*RUN_KEY, "scenario"], how="outer", indicator=True)
    missing = check.loc[check._merge.ne("both")]
    if not missing.empty:
        raise ValueError(f"Incomplete configured campaign matrix: {missing.head(5).to_dict('records')}")
    summaries = rounds.groupby(RUN_KEY, sort=False).agg(
        first_round=("round", "min"), last_round=("round", "max"), count=("round", "count"),
        acquired=("acquired", "max"),
    ).reset_index()
    start = rounds.loc[rounds["round"].eq(0), [*RUN_KEY, "n_pool", "n_labelled", "acquired"]]
    if len(start) != len(summaries) or summaries.first_round.ne(0).any():
        raise ValueError("Campaign runs are missing their initial round")
    if start.acquired.ne(0).any():
        raise ValueError("Campaign initial rounds must have zero acquired samples")
    summaries = summaries.merge(start.drop(columns="acquired"), on=RUN_KEY, validate="one_to_one")
    summaries = summaries.merge(initial[[*INITIAL_KEY, "n_initial"]], on=INITIAL_KEY,
                                validate="many_to_one")
    if summaries.n_labelled.ne(summaries.n_initial).any():
        raise ValueError("Initial round labelled size differs from initial design")
    batch = summaries.task_id.map({key: value["batch_size"] for key, value in settings.items()})
    limit = summaries.task_id.map({key: value["rounds"] for key, value in settings.items()})
    fraction = summaries.task_id.map({key: value["pool_budget_fraction"]
                                     for key, value in settings.items()})
    budget = np.minimum(batch * limit, np.floor(fraction * summaries.n_pool)).astype(int)
    last_round = np.ceil(budget / batch).astype(int)
    invalid = (
        summaries.first_round.ne(0) | summaries.last_round.ne(last_round)
        | summaries["count"].ne(last_round + 1) | summaries.acquired.ne(budget)
    )
    if invalid.any():
        raise ValueError("Campaign runs have unfinished rounds or acquisition budgets")
    schedules = summaries[[*RUN_KEY, "n_pool", "n_initial"]].copy()
    schedules["expected_budget"] = budget.to_numpy()
    schedules["batch_size"] = batch.to_numpy()
    history = rounds.merge(schedules, on=RUN_KEY, suffixes=("", "_initial"),
                           validate="many_to_one")
    expected_acquired = np.minimum(history["round"] * history.batch_size, history.expected_budget)
    if (history.acquired.ne(expected_acquired).any()
            or history.n_labelled.ne(history.n_initial + expected_acquired).any()
            or history.n_pool.ne(history.n_pool_initial - expected_acquired).any()):
        raise ValueError("Campaign per-round acquired, labelled, or pool counts are inconsistent")


def stream_merge(
    roots: list[Path], staging: Path, matrix: dict[str, Any], task_ids: list[str],
    settings: dict[str, dict[str, Any]], expected_initial: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    """Replace complete runs as units, keeping original tables and each source's identity."""
    rounds_parts, initial_parts, records = [], [], []
    for index, root in enumerate(roots):
        manifest_path = root / "manifest.json"
        if not manifest_path.is_file():
            raise ValueError(f"Source bundle needs a verified complete manifest: {root}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (manifest.get("status") != "complete"
                or manifest.get("expected_runs") != manifest.get("finished_runs")):
            raise ValueError(f"Unfinished source bundle: {root}")
        if (root / "execution_recovery").is_dir() and not manifest.get("execution_recovery"):
            raise ValueError(f"Source solver recovery has not been finalized: {root}")
        hashes = {name: sha256(root / name) for name in TABLE_PATHS.values()}
        for name, observed in hashes.items():
            expected_hash = manifest.get("artifacts_sha256", {}).get(name)
            if observed != expected_hash:
                raise ValueError(f"Source table differs from its complete manifest: {root / name}")
        provenance_path = root / "provenance.json"
        provenance = (json.loads(provenance_path.read_text(encoding="utf-8"))
                      if provenance_path.is_file() else {})
        initial = read_table(root / TABLE_PATHS["initial"])
        initial = initial.loc[
            initial.task_id.isin(task_ids) & initial.scenario.isin(matrix["scenarios"])
            & initial.seed.isin(matrix["seeds"])
        ].copy()
        initial_parts.append(initial)
        rounds = read_table(root / TABLE_PATHS["rounds"])
        rounds = rounds.loc[
            rounds.task_id.isin(task_ids) & rounds.scenario.isin(matrix["scenarios"])
            & rounds.seed.isin(matrix["seeds"]) & rounds.policy.isin(matrix["policies"])
            & rounds.model_id.isin([item["id"] for item in matrix["models"]])
            & rounds.acquisition_rule.isin(matrix.get("acquisitions", ["ei"]))
        ].copy()
        rounds["_source"] = index
        rounds_parts.append(rounds)
        records.append({
            "path": str(root.resolve()), "fingerprint": manifest.get("fingerprint"),
            "execution_fingerprint": provenance.get("fingerprint",
                                                     manifest.get("execution_fingerprint")),
            "reference_bundle": manifest.get("reference_bundle"),
            "provenance_sha256": sha256(provenance_path) if provenance_path.is_file() else None,
            "manifest_sha256": sha256(manifest_path),
            "artifact_sha256": hashes,
            "policy_rename": manifest.get("policy_rename"),
            "execution_recovery": read_recovery(root, manifest),
        })
    initials = pd.concat(initial_parts, ignore_index=True)
    for _, part in initials.groupby(INITIAL_KEY, sort=False):
        if part.initial_ids_sha256.nunique() != 1 or part.n_initial.nunique() != 1:
            raise ValueError("Source bundles disagree on initial sample identities")
    initials = initials.drop_duplicates(INITIAL_KEY, keep="first")
    identity_check = expected_initial.merge(
        initials[[*INITIAL_KEY, "scenario", "initial_ids_sha256"]],
        on=[*INITIAL_KEY, "scenario", "initial_ids_sha256"], how="outer", indicator=True,
    )
    if identity_check._merge.ne("both").any():
        raise ValueError("Initial sample identities differ from the configured input data")
    for row in initials.itertuples(index=False):
        ids = json.loads(row.initial_ids)
        if len(ids) != row.n_initial or compute_labelled_hash(np.asarray(ids)) != row.initial_ids_sha256:
            raise ValueError(f"Initial design sample hash is invalid: {row.task_id}/{row.case}/{row.seed}")
    if set(initials.task_id) != set(task_ids):
        raise ValueError("Initial designs do not cover the configured tasks")
    expected = expected_run_keys(initials, matrix)
    for root, part in zip(roots, rounds_parts, strict=True):
        source_expected = part[[*RUN_KEY, "scenario"]].drop_duplicates()
        validate_complete_runs(part.drop(columns="_source"), source_expected, initials, settings)
        if not source_expected.empty and set(part.task_id) - set(task_ids):
            raise ValueError(f"Unexpected task identities in source: {root}")
    owners = pd.concat([part[[*RUN_KEY, "_source"]].drop_duplicates()
                        for part in rounds_parts], ignore_index=True).drop_duplicates(
                            RUN_KEY, keep="last")
    merged_rounds = pd.concat([
        part.merge(owners.loc[owners._source.eq(index)], on=[*RUN_KEY, "_source"], how="inner")
        for index, part in enumerate(rounds_parts)
    ], ignore_index=True).drop(columns="_source")
    validate_complete_runs(merged_rounds, expected, initials, settings)
    atomic_csv(staging / TABLE_PATHS["initial"], initials)
    atomic_csv(staging / TABLE_PATHS["rounds"], merged_rounds)
    recovery_counts = {
        (index, tuple(item["run_key"])): item["fits"]
        for index, record in enumerate(records) if record["execution_recovery"]
        for item in record["execution_recovery"]["recovered_runs"]
    }
    recovery_fits = [recovery_counts.get((row[-1], tuple(row[:-1])), 0)
                     for row in owners.itertuples(index=False, name=None)]
    recovery_fingerprints = [
        records[row[-1]]["execution_recovery"]["fingerprint"] if count else None
        for row, count in zip(owners.itertuples(index=False, name=None), recovery_fits, strict=True)
    ]
    atomic_csv(staging / "data/run_sources.csv", owners.assign(
        source_path=owners._source.map({i: record["path"] for i, record in enumerate(records)}),
        source_fingerprint=owners._source.map({i: record["fingerprint"]
                                            for i, record in enumerate(records)}),
        execution_fingerprint=owners._source.map({i: record["execution_fingerprint"]
                                                 for i, record in enumerate(records)}),
        execution_recovery_fingerprint=recovery_fingerprints,
        solver_recovery_fits=recovery_fits,
    ).drop(columns="_source"))
    selection_parts: list[pd.DataFrame] = []
    fits_parts: list[pd.DataFrame] = []
    for table in ("selections", "fits", "skills"):
        schemas = [list(read_table(root / TABLE_PATHS[table], nrows=0)) for root in roots]
        columns = list(dict.fromkeys(name for schema in schemas for name in schema))
        output = staging / TABLE_PATHS[table]
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", encoding="utf-8", newline="") as stream:
            pd.DataFrame(columns=columns).to_csv(stream, index=False, lineterminator="\n")
            for index, root in enumerate(roots):
                source_keys = owners.loc[owners._source.eq(index), RUN_KEY]
                for chunk in read_table(root / TABLE_PATHS[table], chunksize=50000):
                    selected = chunk.merge(source_keys, on=RUN_KEY, how="inner",
                                           validate="many_to_one").reindex(columns=columns)
                    if selected.empty:
                        continue
                    selected.to_csv(stream, index=False, header=False, lineterminator="\n")
                    if table == "selections":
                        selection_parts.append(selected[SELECTION_COLUMNS].copy())
                    elif table == "fits":
                        fits_parts.append(selected.copy())
    selections = pd.concat(selection_parts, ignore_index=True)
    if selections.duplicated([*RUN_KEY, "round", "sample_id"]).any():
        raise ValueError("Duplicate selection identities in merged runs")
    if selections.duplicated([*RUN_KEY, "sample_id"]).any():
        raise ValueError("A campaign measured the same sample more than once")
    counts = selections.groupby(RUN_KEY, sort=False).size().rename("selected_count")
    totals = merged_rounds.groupby(RUN_KEY, sort=False).acquired.max()
    if not counts.reindex(totals.index).eq(totals).all():
        raise ValueError("Merged selections do not match campaign acquisition budgets")
    fits = pd.concat(fits_parts, ignore_index=True)
    if fits.duplicated([*RUN_KEY, "round"]).any():
        raise ValueError("Duplicate calibration fit identities")
    for root, record in zip(roots, records, strict=True):
        for filename, expected_hash in record["artifact_sha256"].items():
            if sha256(root / filename) != expected_hash:
                raise ValueError(f"Source table changed while merging: {root / filename}")
    atomic_json(staging / "merge_sources.json", {"schema_version": 1, "sources": records})
    return initials, merged_rounds, selections, fits, records


def annotate_selections(path: Path, coverage: pd.DataFrame) -> None:
    """Write common severity bins using the original pooled cutpoints, without a full-table copy."""
    groups = ["task_id", "model_id", "acquisition_rule"]
    cutpoints = {
        (*values[:3], values[3]): np.asarray([float(value) for value in values[4].split(",")])
        for values in coverage[[*groups, "axis", "cutpoints"]].drop_duplicates().itertuples(
            index=False, name=None)
    }
    temporary = path.with_name(path.name + ".annotated.tmp")
    first = True
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        for chunk in read_table(path, chunksize=50000):
            for values, indices in chunk.groupby(groups, sort=False).groups.items():
                for axis in ("realized_r_y", "r_x"):
                    chunk.loc[indices, f"{axis}_bin"] = np.searchsorted(
                        cutpoints[(*values, axis)], chunk.loc[indices, axis], side="right")
            for axis in ("realized_r_y", "r_x"):
                chunk[f"{axis}_bin"] = chunk[f"{axis}_bin"].astype(int)
            chunk.to_csv(stream, index=False, header=first, lineterminator="\n")
            first = False
    temporary.replace(path)
