"""Verify complete run replacement and calibration comparisons on unrelated synthetic identities."""

from __future__ import annotations

import json
import sqlite3
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

from campaign import compute_labelled_hash
from scripts._shared.io import sha256
from scripts.campaign.compare_calibration import paired_comparisons, selection_summary
from scripts.reproduce._campaign_merge import (
    INITIAL_KEY,
    SELECTION_COLUMNS,
    TABLE_PATHS,
    annotate_selections,
    expected_run_keys,
    stream_merge,
    validate_complete_runs,
)
from scripts.reproduce._campaign_solver_recovery import (
    finalize_recovery,
    prepare_recovery,
    read_recovery,
    severity_solver_recovery,
)
from scripts.reproduce.continue_campaign import checkpoint_count, memory_failure
from scripts.reproduce.update_campaign import _missing_combinations
from scripts.reproduce.update_campaign_manuscript import field_snapshot, replace_paragraph


def _synthetic_bundle(root: Path, policies: list[str], *, shift: float = 0.0) -> tuple:
    initial = pd.DataFrame([
        {"task_id": "ceramic-strength", "case": case, "scenario": "S2", "seed": seed,
         "n_initial": 4, "initial_ids": json.dumps(["pore-a", "pore-b", "pore-c", "pore-d"]),
         "initial_ids_sha256": compute_labelled_hash(np.array(["pore-a", "pore-b", "pore-c", "pore-d"]))}
        for case, seed in product(["family-a", "family-b"], [3, 7])
    ])
    rounds, selections, fits, skills = [], [], [], []
    for start, policy in product(initial.to_dict("records"), policies):
        key = {**{name: start[name] for name in INITIAL_KEY}, "model_id": "surface-model",
               "acquisition_rule": "ei", "policy": policy, "scenario": "S2", "hidden_cluster": 1}
        for index in range(3):
            rounds.append({**key, "round": index, "acquired": index * 2,
                           "n_pool": 20 - index * 2, "n_labelled": 4 + index * 2,
                           "top_fraction_found": index / 2 + shift})
            if index == 0:
                continue
            for rank in range(2):
                selected = {name: 0.0 for name in SELECTION_COLUMNS}
                selected.update({**key, "round": index, "sample_id": f"query-{index}-{rank}",
                    "n_train_before": 4 + (index - 1) * 2, "acquired_at_batch_end": index * 2,
                    "is_top": rank == 0, "is_hidden_cluster": True,
                    "realized_r_y": float(index), "r_x": float(index + rank), "covered_90": True,
                    "interval_width": 2.0, "normalized_interval_width": 1.0,
                    "beyond_calibration": False, "mu": 4.0, "mu_used": 5.0 + shift,
                    "actual_y": 6.0, "absolute_error": 2.0, "absolute_error_used": abs(1.0 - shift),
                    "bias_correction": 1.0 + shift, "target_denominator": 2.0,
                    "winkler_score": 2.0})
                selections.append(selected)
            fits.append({**key, "round": index, "lambda_y": 0.5, "supported_fraction": 1.0})
            skills.append({**key, "round": index, "supported": True, "skill_advantage": 1.5})
    tables = {"initial": initial, "rounds": pd.DataFrame(rounds),
              "selections": pd.DataFrame(selections), "fits": pd.DataFrame(fits),
              "skills": pd.DataFrame(skills)}
    for name, frame in tables.items():
        path = root / TABLE_PATHS[name]
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False)
    (root / "manifest.json").write_text(json.dumps({
        "status": "complete", "expected_runs": len(initial) * len(policies),
        "finished_runs": len(initial) * len(policies), "fingerprint": root.name,
        "artifacts_sha256": {name: sha256(root / name) for name in TABLE_PATHS.values()},
    }), encoding="utf-8")
    matrix = {"seeds": [3, 7], "models": [{"id": "surface-model"}],
              "policies": policies, "acquisitions": ["ei"], "scenarios": ["S2"]}
    settings = {"ceramic-strength": {"batch_size": 2, "rounds": 2, "pool_budget_fraction": 0.5}}
    return tables, matrix, settings


def test_hidden_cases_are_required_even_when_model_seed_counts_match(tmp_path: Path) -> None:
    tables, matrix, _ = _synthetic_bundle(tmp_path, ["set_ry"])
    missing_case = tables["rounds"].loc[tables["rounds"].case.eq("family-a")]
    missing = _missing_combinations(
        missing_case, ["ceramic-strength"], ["S2"], ["set_ry"], ["surface-model"], [3, 7],
        initial=tables["initial"], acquisitions=["ei"],
    )
    assert missing == [("ceramic-strength", "S2", "set_ry")]
    unexpected = missing_case.copy()
    unexpected["model_id"] = "unconfigured-model"
    assert _missing_combinations(unexpected, ["ceramic-strength"], ["S2"], ["set_ry"],
                                 ["surface-model"], matrix["seeds"]) == missing


def test_complete_run_validation_rejects_missing_rounds(tmp_path: Path) -> None:
    tables, matrix, settings = _synthetic_bundle(tmp_path, ["set_ry"])
    expected = expected_run_keys(tables["initial"], matrix)
    validate_complete_runs(tables["rounds"], expected, tables["initial"], settings)
    with pytest.raises(ValueError, match="unfinished rounds"):
        validate_complete_runs(tables["rounds"].iloc[:-1], expected, tables["initial"], settings)
    with pytest.raises(ValueError, match="initial round"):
        validate_complete_runs(tables["rounds"].iloc[1:], expected, tables["initial"], settings)
    fractional = tables["rounds"].copy()
    fractional["round"] = fractional["round"].astype(float).replace({1.0: 0.5})
    with pytest.raises(ValueError, match="integers"):
        validate_complete_runs(fractional, expected, tables["initial"], settings)
    invalid_counts = tables["rounds"].copy()
    invalid_counts.loc[invalid_counts["round"].eq(1), "n_labelled"] += 1
    with pytest.raises(ValueError, match="per-round"):
        validate_complete_runs(invalid_counts, expected, tables["initial"], settings)


def test_merge_replaces_whole_runs_and_preserves_source_tables(tmp_path: Path) -> None:
    base = tmp_path / "base"
    delta = tmp_path / "delta"
    staging = tmp_path / "staging"
    tables, matrix, settings = _synthetic_bundle(base, ["set_ry_grid", "set_ry"])
    _synthetic_bundle(delta, ["set_ry"], shift=0.25)
    initial, rounds, selected, _, sources = stream_merge(
        [base, delta], staging, matrix, ["ceramic-strength"], settings,
        tables["initial"][[*INITIAL_KEY, "scenario", "initial_ids_sha256"]],
    )
    assert len(initial) == 4
    assert len(rounds) == 24
    assert len(selected) == 32
    replaced = pd.read_csv(staging / "data/selections.csv")
    assert replaced.loc[replaced.policy.eq("set_ry"), "mu_used"].eq(5.25).all()
    assert replaced.loc[replaced.policy.eq("set_ry_grid"), "mu_used"].eq(5.0).all()
    assert pd.read_csv(base / "data/selections.csv").mu_used.eq(5.0).all()
    ownership = pd.read_csv(staging / "data/run_sources.csv")
    assert ownership.loc[ownership.policy.eq("set_ry"), "source_path"].eq(str(delta.resolve())).all()
    assert [source["fingerprint"] for source in sources] == ["base", "delta"]
    coverage = pd.DataFrame([
        {"task_id": "ceramic-strength", "model_id": "surface-model", "acquisition_rule": "ei",
         "axis": axis, "cutpoints": "1,2"} for axis in ("realized_r_y", "r_x")
    ])
    annotate_selections(staging / "data/selections.csv", coverage)
    annotated = pd.read_csv(staging / "data/selections.csv")
    assert annotated.loc[annotated["round"].eq(1), "realized_r_y_bin"].eq(1).all()
    assert annotated.loc[annotated["round"].eq(2), "realized_r_y_bin"].eq(2).all()


def test_partial_delta_is_rejected_instead_of_combined_with_old_rounds(tmp_path: Path) -> None:
    base, delta = tmp_path / "base", tmp_path / "delta"
    tables, matrix, settings = _synthetic_bundle(base, ["set_ry"])
    changed, _, _ = _synthetic_bundle(delta, ["set_ry"], shift=0.25)
    changed["rounds"].iloc[:-1].to_csv(delta / "data/rounds.csv", index=False)
    manifest_path = delta / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["artifacts_sha256"]["data/rounds.csv"] = sha256(delta / "data/rounds.csv")
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="unfinished rounds"):
        stream_merge([base, delta], tmp_path / "staging", matrix, ["ceramic-strength"], settings,
                     tables["initial"][[*INITIAL_KEY, "scenario", "initial_ids_sha256"]])


def test_changed_source_table_is_rejected_against_its_manifest(tmp_path: Path) -> None:
    tables, matrix, settings = _synthetic_bundle(tmp_path / "base", ["set_ry"])
    source = tmp_path / "base/data/selections.csv"
    source.write_text(source.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="complete manifest"):
        stream_merge([tmp_path / "base"], tmp_path / "staging", matrix, ["ceramic-strength"],
                     settings, tables["initial"][[*INITIAL_KEY, "scenario", "initial_ids_sha256"]])


def test_solver_recovery_identity_is_retained_per_run_and_changed_events_are_rejected(
    tmp_path: Path,
) -> None:
    from campaign.calibration import CalibrationSettings, _fit_scale_slope
    from scripts._shared.io import atomic_json
    from scripts.reproduce._campaign_merge import RUN_KEY

    root = tmp_path / "base"
    tables, matrix, settings = _synthetic_bundle(root, ["set_ry_bidir"])
    keys = expected_run_keys(tables["initial"], matrix)[RUN_KEY].values.tolist()
    atomic_json(root / "provenance.json", {"fingerprint": "base"})
    with sqlite3.connect(root / "data/campaign.sqlite") as connection:
        connection.execute("CREATE TABLE metadata (fingerprint TEXT)")
        connection.execute("INSERT INTO metadata VALUES ('base')")
        connection.execute("CREATE TABLE runs (run_key TEXT PRIMARY KEY)")
        connection.executemany("INSERT INTO runs VALUES (?)", [(json.dumps(key),) for key in keys])
    plan = prepare_recovery(root, 2000)
    fixture = json.loads((Path(__file__).parent / "fixtures/campaign_solver_exhaustion.json")
                         .read_text(encoding="utf-8"))
    arrays = [np.asarray(fixture[name]) for name in ("r_fit", "y_fit", "mu_fit", "sigma_fit")]
    with severity_solver_recovery(2000) as events:
        _fit_scale_slope(*arrays, sigma_floor=fixture["sigma_floor"], seed=fixture["seed"],
                         directional=fixture["directional"],
                         settings=CalibrationSettings(**fixture["settings"]))
    event_path = root / "execution_recovery/events/captured.json"
    atomic_json(event_path, {**events[0], "run_key": keys[0],
                            "base_execution_fingerprint": "base",
                            "recovery_fingerprint": plan["fingerprint"]})
    finalized = finalize_recovery(root)
    assert finalized["preserved_committed_runs"] == 4
    assert finalized["recovered_fits"] == 1
    assert finalized["recovered_runs"] == [{"run_key": keys[0], "fits": 1}]
    stream_merge([root], tmp_path / "staging", matrix, ["ceramic-strength"], settings,
                 tables["initial"][[*INITIAL_KEY, "scenario", "initial_ids_sha256"]])
    ownership = pd.read_csv(tmp_path / "staging/data/run_sources.csv")
    assert ownership.solver_recovery_fits.sum() == 1
    assert ownership.execution_recovery_fingerprint.notna().sum() == 1
    assert ownership.loc[ownership.solver_recovery_fits.eq(1),
                         "execution_recovery_fingerprint"].iloc[0] == plan["fingerprint"]
    assert ownership.execution_fingerprint.eq("base").all()
    event_path.write_text(event_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    with pytest.raises(ValueError, match="recovery artifact changed"):
        read_recovery(root, manifest)


def test_comparison_pairs_seeds_after_case_averaging_and_records_negative_effects() -> None:
    rows = []
    for seed, case, policy in product(range(5), ["cluster-a", "cluster-b"],
                                     ["set_ry_grid", "set_ry", "set_ry_bidir"]):
        value = {"set_ry_grid": 0.4, "set_ry": 0.5, "set_ry_bidir": 0.3}[policy]
        rows.append({"task_id": "ceramic-strength", "model_id": "surface-model",
                     "acquisition_rule": "ei", "case": case, "scenario": "S2", "seed": seed,
                     "policy": policy, "normalized_discovery_auc": value})
    metrics = pd.DataFrame(rows)
    effects, summary = paired_comparisons(metrics)
    assert len(effects) == 10
    assert summary.n_paired_seeds.eq(5).all()
    assert summary.loc[summary.strategy.eq("set_ry"), "mean_gain"].iloc[0] == pytest.approx(0.1)
    assert summary.loc[summary.strategy.eq("set_ry_bidir"), "mean_gain"].iloc[0] == pytest.approx(-0.2)
    assert summary.loc[summary.strategy.eq("set_ry"), "ci_low"].iloc[0] == pytest.approx(0.1)
    assert summary.q_value.notna().all()
    with pytest.raises(ValueError, match="all three"):
        paired_comparisons(metrics.iloc[:-1])


def test_prediction_correction_scores_use_the_same_selected_samples(tmp_path: Path) -> None:
    _synthetic_bundle(tmp_path, ["set_ry"])
    scores = selection_summary(tmp_path / "data/selections.csv")
    assert scores.raw_mae.eq(2.0).all()
    assert scores.corrected_mae.eq(1.0).all()
    assert scores.mae_reduction_percent.eq(50.0).all()
    assert scores.normalized_corrected_mae.eq(0.5).all()
    assert scores.coverage_90.eq(1.0).all()
    assert scores.upward_correction_fraction.eq(1.0).all()


def test_only_allocation_errors_trigger_supervisor_retry(tmp_path: Path) -> None:
    log = tmp_path / "run.log"
    log.write_text("CatBoostError: bad allocation", encoding="utf-8")
    assert memory_failure(log)
    log.write_text("Resume rejected: source/configuration/input/environment fingerprint changed",
                   encoding="utf-8")
    assert not memory_failure(log)
    assert checkpoint_count(tmp_path) == 0


def test_scoped_manuscript_replacement_preserves_emphasis_and_rejects_citation_fields(
    tmp_path: Path,
) -> None:
    document = Document()
    paragraph = document.add_paragraph()
    prefix = paragraph.add_run("Box 3. ")
    prefix.bold = True
    ordinary = paragraph.add_run("Old grid calibration text.")
    ordinary.italic = True
    replace_paragraph(paragraph, "Continuous calibration text.", retain_bold_prefix=True)
    assert paragraph.text == "Box 3. Continuous calibration text."
    assert paragraph.runs[0].bold is True
    assert paragraph.runs[1].italic is True
    cited = document.add_paragraph("Text around a Zotero citation")
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "ADDIN ZOTERO_ITEM CSL_CITATION")
    cited._p.append(field)
    with pytest.raises(ValueError, match="fields"):
        replace_paragraph(cited, "Replacement would destroy the citation")
    artifact = tmp_path / "fields.docx"
    document.save(artifact)
    snapshot = field_snapshot(artifact)
    assert snapshot["field_count"] == 1
    assert snapshot["field_instructions"] == ["ADDIN ZOTERO_ITEM CSL_CITATION"]
