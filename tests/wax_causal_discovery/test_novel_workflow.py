from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from scripts.wax_causal_discovery.design_novel_materials import build_parser
from wax_causal_discovery.config import TreatmentRule
from wax_causal_discovery.novel_config import (
    CandidateGenerationSpec,
    SurrogateSpec,
    load_novel_design_config,
)
from wax_causal_discovery.novel_proposals import ProposalEvidence, generate_proposal_pool
from wax_causal_discovery.novel_surrogate import (
    SurrogatePrediction,
    fit_surrogate_bundle,
    load_surrogate_bundle,
    save_surrogate_bundle,
)
from wax_causal_discovery.novel_workflow import (
    _expanded_from_compact,
    _prune_stale_report_files,
    _retained_manifest_report_files,
    _validate_audit_coverage,
    refresh_novelty_audit_from_retained,
    render_novel_reports_from_retained,
    run_novel_design,
)


def _write_yaml(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(payload, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )


def _write_tuning_table(path: Path, task_id: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "task_id": [task_id],
            "model_name": ["sklearn_rf"],
            "best_params": [
                json.dumps(
                    {
                        "n_estimators": 12,
                        "max_features": 1.0,
                        "min_samples_leaf": 1,
                    }
                )
            ],
            "best_cv_mae": [0.2],
        }
    ).to_csv(path, index=False)


def _surrogate_spec(tuning_table: Path, *, folds: int = 5) -> SurrogateSpec:
    return SurrogateSpec(
        model_names=("sklearn_rf",),
        select_top=1,
        tuning_table=tuning_table,
        seeds=(7, 11),
        folds=folds,
        n_estimators=12,
        min_samples_leaf=1,
        max_features=1.0,
        interval_quantile=0.9,
    )


def _synthetic_formulations(size: int = 30) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    index = np.arange(size, dtype=float)
    solids = 18.0 + 0.8 * index
    modifier = 4.0 + (index % 7.0)
    vehicle = 100.0 - solids - modifier
    temperature = 315.0 + 4.0 * index + 6.0 * np.sin(index)
    features = pd.DataFrame(
        {
            "active_solids_pct": solids,
            "modifier_pct": modifier,
            "vehicle_pct": vehicle,
            "oven_temperature_k": temperature,
        }
    )
    target = pd.Series(
        0.9 * solids + 0.25 * modifier + 0.015 * temperature + np.cos(index),
        name="film_toughness",
    )
    groups = pd.Series([f"reactor-{int(value) % 3}" for value in index], name="reactor")
    return features, target, groups


def test_config_resolves_scoped_paths_and_treats_scalar_names_as_singletons(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "configs" / "wax_causal_discovery" / "novel.yaml"
    _write_yaml(
        config_path,
        {
            "schema_version": 1,
            "analysis_config": "analysis.yaml",
            "literature_config": "literature.yaml",
            "output_root": "artifacts/novel",
            "model_root": "models/novel",
            "dpi": 600,
            "candidate_generation": {
                "pool_size": 100,
                "candidate_count": 3,
                "strata": ["robust", "mechanism", "frontier"],
            },
            "surrogate": {
                "model_names": "sklearn_rf",
                "select_top": 1,
                "tuning_table": "data/tuning.csv",
                "seeds": [13],
                "folds": 3,
            },
            "reporting": {"languages": "en"},
        },
    )

    config = load_novel_design_config(config_path)

    assert config.project_root == tmp_path.resolve()
    assert config.analysis_config == (config_path.parent / "analysis.yaml").resolve()
    assert config.literature_config == (config_path.parent / "literature.yaml").resolve()
    assert config.output_root == (tmp_path / "artifacts/novel").resolve()
    assert config.model_root == (tmp_path / "models/novel").resolve()
    assert config.surrogate.tuning_table == (tmp_path / "data/tuning.csv").resolve()
    assert config.surrogate.model_names == ("sklearn_rf",)
    assert config.reporting.languages == ("en",)


def test_config_rejects_overlapping_output_and_model_roots(tmp_path: Path) -> None:
    config_path = tmp_path / "configs" / "wax_causal_discovery" / "novel.yaml"
    _write_yaml(
        config_path,
        {
            "schema_version": 1,
            "output_root": "artifacts",
            "model_root": "artifacts/models",
            "dpi": 600,
            "candidate_generation": {
                "pool_size": 100,
                "candidate_count": 3,
                "strata": ["robust", "mechanism", "frontier"],
            },
        },
    )

    with pytest.raises(ValueError, match="must not overlap"):
        load_novel_design_config(config_path)


def test_grouped_surrogate_round_trip_preserves_predictions_and_audit_metadata(
    tmp_path: Path,
) -> None:
    tuning_path = tmp_path / "tuning.csv"
    _write_tuning_table(tuning_path, "film_toughness_task")
    features, target, groups = _synthetic_formulations()

    bundle = fit_surrogate_bundle(
        task_id="film_toughness_task",
        target_column="film_toughness",
        objective="maximize",
        features=features,
        target=target,
        groups=groups,
        spec=_surrogate_spec(tuning_path),
        metadata={"source_digest": "synthetic-fixture-v1"},
    )
    before = bundle.predict(features.iloc[[1, 8, 19]])
    model_path = save_surrogate_bundle(bundle, tmp_path / "models" / "bundle.joblib")
    restored = load_surrogate_bundle(model_path)
    after = restored.predict(features.iloc[[1, 8, 19]])

    np.testing.assert_allclose(after.mean, before.mean, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(after.low, before.low, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(after.high, before.high, rtol=0.0, atol=0.0)
    assert restored.feature_order == tuple(features.columns)
    assert restored.selected_models == ("sklearn_rf",)
    assert restored.metadata["source_digest"] == "synthetic-fixture-v1"
    assert restored.metadata["validation_split"] == {
        "strategy": "group_kfold",
        "n_splits": 3,
        "group_count": 3,
    }


def test_proposal_pool_is_deterministic_complete_closed_and_auditable(tmp_path: Path) -> None:
    tuning_path = tmp_path / "tuning.csv"
    task_id = "film_toughness_task"
    _write_tuning_table(tuning_path, task_id)
    features, target, groups = _synthetic_formulations()
    bundle = fit_surrogate_bundle(
        task_id=task_id,
        target_column="film_toughness",
        objective="maximize",
        features=features,
        target=target,
        groups=groups,
        spec=_surrogate_spec(tuning_path),
    )
    feature_order = tuple(features.columns)
    roles = {
        "active_solids_pct": "composition",
        "modifier_pct": "composition",
        "vehicle_pct": "composition",
        "oven_temperature_k": "process",
    }
    rules = {
        name: TreatmentRule(
            feature=name,
            role=role,
            reference_component="vehicle_pct" if role == "composition" else None,
            replacement_strategy="reference_component" if role == "composition" else "none",
        )
        for name, role in roles.items()
    }
    evidence = (
        ProposalEvidence(
            feature_name="active_solids_pct",
            role="composition",
            direction="high",
            range_low=32.0,
            range_high=40.0,
            weight=1.0,
            evidence_status="stable_wax",
        ),
    )
    generation = CandidateGenerationSpec(
        pool_size=100,
        candidate_count=3,
        seed=1729,
        elite_fraction=0.3,
        novelty_quantiles=(0.95, 0.99),
        exact_tolerance=1e-10,
        strata=("robust", "mechanism", "frontier"),
    )
    arguments = {
        "task_id": task_id,
        "observed": features,
        "target": target,
        "sample_ids": pd.Series([f"formulation-{index:03d}" for index in range(len(features))]),
        "feature_order": feature_order,
        "roles": roles,
        "rules": rules,
        "evidence": evidence,
        "surrogate": bundle,
        "spec": generation,
        "objective": "maximize",
    }

    first = generate_proposal_pool(**arguments)
    second = generate_proposal_pool(**arguments)

    pd.testing.assert_frame_equal(first, second)
    assert len(first) == 100
    assert first["candidate_id"].is_unique
    assert set(feature_order).issubset(first.columns)
    np.testing.assert_allclose(
        first[["active_solids_pct", "modifier_pct", "vehicle_pct"]].sum(axis=1),
        100.0,
        rtol=0.0,
        atol=1e-10,
    )
    for name in feature_order:
        assert first[name].between(features[name].min() - 1e-10, features[name].max() + 1e-10).all()
    assert first["anchor_sample_id"].str.startswith("formulation-").all()
    assert first["donor_sample_id"].str.startswith("formulation-").all()
    assert first["seed_feature"].eq("active_solids_pct").all()
    assert first["seed_evidence_status"].eq("stable_wax").all()
    assert first[f"prediction_low_{task_id}"].le(first[f"predicted_{task_id}"]).all()
    assert first[f"prediction_high_{task_id}"].ge(first[f"predicted_{task_id}"]).all()


def test_proposal_pool_preserves_coupled_process_activation() -> None:
    class _DeterministicSurrogate:
        residual_radius = 0.25

        def predict(self, frame: pd.DataFrame) -> SurrogatePrediction:
            mean = frame["active_pct"].to_numpy(dtype=float)
            return SurrogatePrediction(mean, mean - 0.5, mean + 0.5, np.zeros(len(frame)))

    size = 24
    observed = pd.DataFrame(
        {
            "active_pct": np.linspace(20.0, 40.0, size),
            "carrier_pct": np.linspace(80.0, 60.0, size),
            "cure_temperature_k": np.tile([0.0, 400.0, 500.0], 8),
            "cure_time_h": np.tile([0.0, 2.0, 4.0], 8),
        }
    )
    roles = {
        "active_pct": "composition",
        "carrier_pct": "composition",
        "cure_temperature_k": "process",
        "cure_time_h": "process",
    }
    rules = {
        "active_pct": TreatmentRule(
            feature="active_pct",
            role="composition",
            replacement_strategy="proportional_remainder",
        ),
        "carrier_pct": TreatmentRule(
            feature="carrier_pct",
            role="composition",
            replacement_strategy="proportional_remainder",
        ),
        "cure_temperature_k": TreatmentRule(
            feature="cure_temperature_k",
            role="process",
            type="zero_inflated",
            shared_presence_group="cure",
        ),
        "cure_time_h": TreatmentRule(
            feature="cure_time_h",
            role="process",
            type="zero_inflated",
            shared_presence_group="cure",
        ),
    }
    pool = generate_proposal_pool(
        task_id="coating_strength",
        observed=observed,
        target=pd.Series(np.linspace(1.0, 2.0, size)),
        sample_ids=pd.Series([f"coat-{index}" for index in range(size)]),
        feature_order=tuple(observed.columns),
        roles=roles,
        rules=rules,
        evidence=(),
        surrogate=_DeterministicSurrogate(),  # type: ignore[arg-type]
        spec=CandidateGenerationSpec(
            pool_size=100,
            candidate_count=3,
            seed=19,
            elite_fraction=0.3,
            novelty_quantiles=(0.95, 0.99),
            exact_tolerance=1e-10,
            strata=("robust", "mechanism", "frontier"),
        ),
        objective="maximize",
        coupled_process_groups=(("cure_temperature_k", "cure_time_h"),),
    )

    assert pool["cure_temperature_k"].gt(0).equals(pool["cure_time_h"].gt(0))
    assert set(map(tuple, pool[["cure_temperature_k", "cure_time_h"]].drop_duplicates().to_numpy())) <= {
        (0.0, 0.0),
        (400.0, 2.0),
        (500.0, 4.0),
    }


@pytest.mark.parametrize(
    ("seed_value", "expected_tuple"),
    ((460.0, (500.0, 4.0)), (0.0, (0.0, 0.0))),
)
def test_evidence_seed_uses_nearest_activation_matched_complete_coupled_donor(
    seed_value: float,
    expected_tuple: tuple[float, float],
) -> None:
    class _DeterministicSurrogate:
        residual_radius = 0.25

        def predict(self, frame: pd.DataFrame) -> SurrogatePrediction:
            mean = frame["active_pct"].to_numpy(dtype=float)
            return SurrogatePrediction(mean, mean - 0.5, mean + 0.5, np.zeros(len(frame)))

    size = 24
    sample_ids = pd.Series([f"coat-{index:02d}" for index in range(size)])
    observed = pd.DataFrame(
        {
            "active_pct": np.linspace(20.0, 40.0, size),
            "carrier_pct": np.linspace(80.0, 60.0, size),
            "cure_temperature_k": np.tile([0.0, 400.0, 500.0], 8),
            "cure_time_h": np.tile([0.0, 2.0, 4.0], 8),
        }
    )
    # This row is closest to the active evidence seed after generic imputation, but
    # it is not a real complete process tuple and therefore cannot be a donor.
    observed.loc[0, ["cure_temperature_k", "cure_time_h"]] = (460.0, np.nan)
    roles = {
        "active_pct": "composition",
        "carrier_pct": "composition",
        "cure_temperature_k": "process",
        "cure_time_h": "process",
    }
    rules = {
        "active_pct": TreatmentRule(
            feature="active_pct",
            role="composition",
            replacement_strategy="proportional_remainder",
        ),
        "carrier_pct": TreatmentRule(
            feature="carrier_pct",
            role="composition",
            replacement_strategy="proportional_remainder",
        ),
        "cure_temperature_k": TreatmentRule(
            feature="cure_temperature_k",
            role="process",
            type="zero_inflated",
            threshold=0.0,
            shared_presence_group="cure",
        ),
        "cure_time_h": TreatmentRule(
            feature="cure_time_h",
            role="process",
            type="zero_inflated",
            threshold=0.0,
            shared_presence_group="cure",
        ),
    }
    pool = generate_proposal_pool(
        task_id="coating_strength",
        observed=observed,
        target=pd.Series(np.linspace(1.0, 2.0, size)),
        sample_ids=sample_ids,
        feature_order=tuple(observed.columns),
        roles=roles,
        rules=rules,
        evidence=(
            ProposalEvidence(
                feature_name="cure_temperature_k",
                role="process",
                direction="high",
                range_low=seed_value,
                range_high=seed_value,
                weight=1.0,
                evidence_status="stable_wax",
            ),
        ),
        surrogate=_DeterministicSurrogate(),  # type: ignore[arg-type]
        spec=CandidateGenerationSpec(
            pool_size=100,
            candidate_count=3,
            seed=29,
            elite_fraction=0.3,
            novelty_quantiles=(0.95, 0.99),
            exact_tolerance=1e-10,
            strata=("robust", "mechanism", "frontier"),
        ),
        objective="maximize",
        coupled_process_groups=(("cure_temperature_k", "cure_time_h"),),
    )

    generated_tuples = set(
        map(tuple, pool[["cure_temperature_k", "cure_time_h"]].to_numpy())
    )
    observed_tuples = set(
        map(tuple, observed[["cure_temperature_k", "cure_time_h"]].to_numpy())
    )
    assert generated_tuples == {expected_tuple}
    assert generated_tuples <= observed_tuples

    observed_by_id = observed.set_axis(sample_ids).loc[
        :, ["cure_temperature_k", "cure_time_h"]
    ]
    for row in pool.itertuples(index=False):
        donors = json.loads(row.coupled_group_donors_json)
        assert donors.keys() == {"cure_temperature_k", "cure_time_h"}
        assert donors["cure_temperature_k"] == donors["cure_time_h"]
        assert row.coupled_group_donors_json == json.dumps(
            donors, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
        donor_tuple = tuple(observed_by_id.loc[donors["cure_temperature_k"]])
        assert donor_tuple == expected_tuple


def _create_synthetic_project(root: Path) -> Path:
    task_id = "film_toughness_task"
    feature_order = (
        "active_solids_pct",
        "modifier_pct",
        "vehicle_pct",
        "oven_temperature_k",
    )
    features, target, groups = _synthetic_formulations(size=24)
    data = features.copy()
    data.insert(0, "sample_key", [f"sample-{index:03d}" for index in range(len(data))])
    data.insert(1, "reactor_batch", groups.map(str))
    data["film_toughness"] = target
    dataset_path = root / "data" / "synthetic_formulations.csv"
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(dataset_path, index=False)

    tuning_path = root / "data" / "tuning.csv"
    _write_tuning_table(tuning_path, task_id)
    discovery_root = root / "discovery_input"
    roles = {
        "active_solids_pct": "composition",
        "modifier_pct": "composition",
        "vehicle_pct": "composition",
        "oven_temperature_k": "process",
    }
    for threshold in (5, 10, 15, 20):
        table_path = (
            discovery_root
            / "source_data"
            / task_id
            / f"top_{threshold:02d}_feature_contributions.csv"
        )
        table_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {"feature_name": feature_order, "role": [roles[name] for name in feature_order]}
        ).to_csv(table_path, index=False)

    core_root = root / "core_output"
    source_root = core_root / "synthetic_formulations" / "source_data" / task_id
    source_root.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "feature_name": ["active_solids_pct"],
            "role": ["composition"],
            "stable_wax_candidate": [True],
            "intervention_eligible": [True],
            "median_wax_contribution_pct": [35.0],
            "candidate_range_low": [32.0],
            "candidate_range_high": [40.0],
            "distribution_direction": ["high"],
        }
    ).to_csv(source_root / "wax_persistence_summary.csv", index=False)
    pd.DataFrame(
        {
            "feature_name": ["active_solids_pct"],
            "role": ["composition"],
            "status": ["supported"],
            "identified_grid_points": [12],
            "support_low": [20.0],
            "support_high": [42.0],
        }
    ).to_csv(source_root / "causal_effect_summary.csv", index=False)
    (core_root / "manifest.json").write_text("{}\n", encoding="utf-8")

    config_dir = root / "configs" / "wax_causal_discovery"
    analysis_path = config_dir / "analysis.yaml"
    _write_yaml(
        analysis_path,
        {
            "analysis_name": "wax_causal_discovery",
            "discovery": {"wax_output_root": "discovery_input"},
            "datasets": [
                {
                    "dataset_id": "synthetic_formulations",
                    "path": "data/synthetic_formulations.csv",
                    "sample_id_column": "sample_key",
                    "source_column": "reactor_batch",
                    "tasks": [
                        {
                            "task_id": task_id,
                            "target_column": "film_toughness",
                            "objective": "maximize",
                        }
                    ],
                    "treatment_defaults": [
                        {
                            "role": "composition",
                            "type": "continuous",
                            "reference_component": "vehicle_pct",
                            "replacement_strategy": "reference_component",
                        },
                        {"role": "process", "type": "continuous"},
                    ],
                }
            ],
            "output_root": "core_output",
            "model_root": "core_models",
            "dpi": 600,
        },
    )
    _write_yaml(
        config_dir / "literature.yaml",
        {
            "schema_version": 1,
            "novelty_wording": "no_exact_or_near_match_found",
            "studies": [
                {
                    "study_id": "synthetic-study",
                    "title": "Controlled formulation experiment",
                    "authors": ["A. Researcher"],
                    "year": 2024,
                    "journal": "Journal of Synthetic Fixtures",
                    "doi": "10.1234/synthetic.1",
                    "url": "https://doi.org/10.1234/synthetic.1",
                    "study_type": "primary_experimental",
                    "material_system": "synthetic coating formulation",
                    "experimental_evidence": "Solids loading changed the measured film response.",
                    "applicability_boundary": "Synthetic test fixture only.",
                    "verified_on": "2026-08-23",
                    "verification_basis": ["fixture metadata"],
                }
            ],
            "tasks": [
                {
                    "task_id": task_id,
                    "trend_verdict": "consistent",
                    "fingerprint_trends": [
                        {
                            "feature_name": "active_solids_pct",
                            "direction": "high",
                            "range_low": 32.0,
                            "range_high": 40.0,
                            "unit": "pct",
                        }
                    ],
                    "mechanism_hypotheses": [
                        {
                            "hypothesis": "Higher solids may change load transfer.",
                            "mediators": ["network connectivity"],
                            "falsifiers": ["No microstructural change across controlled levels."],
                        }
                    ],
                    "applicability_boundary": "Synthetic test fixture only.",
                    "study_ids": ["synthetic-study"],
                    "search_provenance": {
                        "searched_on": "2026-08-23",
                        "providers": ["fixture catalog"],
                        "queries": ["synthetic coating solids film toughness"],
                        "inclusion_rule": "Controlled synthetic experiments.",
                    },
                }
            ],
        },
    )
    novel_path = config_dir / "novel.yaml"
    _write_yaml(
        novel_path,
        {
            "schema_version": 1,
            "analysis_config": "analysis.yaml",
            "literature_config": "literature.yaml",
            "output_root": "artifacts/novel",
            "model_root": "models/novel",
            "dpi": 600,
            "candidate_generation": {
                "pool_size": 120,
                "candidate_count": 3,
                "seed": 31415,
                "elite_fraction": 0.3,
                "novelty_quantiles": [0.95, 0.99],
                "exact_tolerance": 1e-10,
                "strata": ["robust", "mechanism", "frontier"],
            },
            "surrogate": {
                "model_names": ["sklearn_rf"],
                "select_top": 1,
                "tuning_table": "data/tuning.csv",
                "seeds": [19],
                "folds": 3,
                "n_estimators": 12,
                "min_samples_leaf": 1,
                "max_features": 1.0,
                "interval_quantile": 0.9,
            },
            "composition_only_datasets": [],
            "target_units": {task_id: "arb. unit"},
            "paired_outcomes": [],
            "reporting": {
                "languages": ["en", "zh"],
                "english_pdf": True,
                "lifecycle_label": "candidate_material",
                "validated_label": "best_validated_material",
            },
        },
    )
    return novel_path


def test_candidate_only_workflow_retains_two_csvs_and_preserves_matching_manual_audit(
    tmp_path: Path,
) -> None:
    config_path = _create_synthetic_project(tmp_path)
    config = load_novel_design_config(config_path)

    first = run_novel_design(config, render_reports=False)

    assert len(first.single_candidates) == 3
    assert first.pareto_candidates.empty
    assert len(first.models) == 1
    assert first.models[0].is_file()
    assert first.single_candidates["lifecycle_status"].eq("candidate_material").all()
    assert first.single_candidates["near_duplicate_threshold"].gt(0).all()
    assert first.single_candidates["novelty_distance"].gt(
        first.single_candidates["near_duplicate_threshold"]
    ).all()
    assert first.single_candidates["nearest_observed_sample_id"].str.startswith(
        "sample-"
    ).all()
    assert first.single_candidates["nearest_observed_task_id"].eq(
        "film_toughness_task"
    ).all()
    assert not first.single_candidates["nearest_completed_row_imputed"].astype(bool).any()
    assert first.single_candidates["retained_novelty_q99"].gt(0).all()
    assert set(config.output_root.rglob("*.csv")) == {
        config.output_root / "single_property_candidates.csv",
        config.output_root / "pareto_candidates.csv",
    }
    english_overview = config.output_root / "model_training_and_prediction_overview_en.md"
    chinese_overview = config.output_root / "model_training_and_prediction_overview_zh.md"
    assert english_overview.is_file()
    assert chinese_overview.is_file()
    english_text = english_overview.read_text(encoding="utf-8")
    chinese_text = chinese_overview.read_text(encoding="utf-8")
    assert "has no fixed independent test set" in english_text
    assert "不存在固定的独立测试集" in chinese_text
    assert "generates 120 proposals" in english_text
    assert "120 个受约束候选" in chinese_text
    assert "Final full-data fit" in english_text
    assert "最终全量训练数据" in chinese_text
    manifest = json.loads((config.output_root / "manifest.json").read_text(encoding="utf-8"))
    manifested = {record["path"] for record in manifest["files"]}
    assert english_overview.name in manifested
    assert chinese_overview.name in manifested
    audit_path = config.output_root / "novelty_audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    audited = audit["candidates"][0]
    assert audited["complete_vector_sha256"]
    audited.update(
        {
            "status": "no_exact_or_near_match_found",
            "searched_on": "2026-08-23",
            "providers": ["manual academic search"],
            "exact_matches": [],
            "near_matches": [{"doi": "10.1234/nearby.1"}],
            "note": "Bounded manual audit retained across deterministic reruns.",
        }
    )
    audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    second = run_novel_design(config, render_reports=False)
    preserved = json.loads(audit_path.read_text(encoding="utf-8"))["candidates"][0]

    assert len(second.single_candidates) == 3
    assert preserved["status"] == "no_exact_or_near_match_found"
    assert preserved["providers"] == ["manual academic search"]
    assert preserved["near_matches"] == [{"doi": "10.1234/nearby.1"}]
    assert second.single_candidates.iloc[0]["literature_novelty_status"] == (
        "no_exact_or_near_match_found"
    )

    preserved["complete_vector_sha256"] = "stale-vector-signature"
    audit["candidates"][0] = preserved
    audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    run_novel_design(config, render_reports=False)
    invalidated = json.loads(audit_path.read_text(encoding="utf-8"))["candidates"][0]
    assert invalidated["status"] == "not_audited"
    assert invalidated["providers"] == []


def test_report_cleanup_removes_only_previously_manifested_stale_outputs(
    tmp_path: Path,
) -> None:
    output_root = tmp_path / "output"
    report_root = output_root / "reports" / "coating"
    report_root.mkdir(parents=True)
    stale = report_root / "old_report_en.md"
    retained = report_root / "current_report_en.md"
    unowned = report_root / "user_notes.md"
    outside = tmp_path / "outside.png"
    for path in (stale, retained, unowned, outside):
        path.write_text("retained test data\n", encoding="utf-8")
    (output_root / "manifest.json").write_text(
        json.dumps(
            {
                "files": [
                    {"path": "reports/coating/old_report_en.md"},
                    {"path": "reports/coating/current_report_en.md"},
                    {"path": "../outside.png"},
                ]
            }
        ),
        encoding="utf-8",
    )

    previous = _retained_manifest_report_files(output_root)
    removed = _prune_stale_report_files(previous, (retained,))

    assert removed == (stale.resolve(),)
    assert not stale.exists()
    assert retained.is_file()
    assert unowned.is_file()
    assert outside.is_file()


def test_compact_loader_and_audit_reject_cross_representation_tampering(
    tmp_path: Path,
) -> None:
    config = load_novel_design_config(_create_synthetic_project(tmp_path))
    result = run_novel_design(config, render_reports=False)
    retained = result.single_candidates.copy()

    assert len(_expanded_from_compact(retained)) == 3
    bad_vector = retained.copy()
    composition = json.loads(str(bad_vector.loc[0, "composition_json"]))
    composition["active_solids_pct"] += 1.0
    bad_vector.loc[0, "composition_json"] = json.dumps(composition)
    with pytest.raises(ValueError, match="disagrees across JSON fields"):
        _expanded_from_compact(bad_vector)

    audit = json.loads(
        (config.output_root / "novelty_audit.json").read_text(encoding="utf-8")
    )
    audit["candidates"][0]["complete_vector_sha256"] = "stale-signature"
    with pytest.raises(ValueError, match="stale novelty audit signature"):
        _validate_audit_coverage(retained, audit)


def test_report_only_never_refits_missing_models_and_refresh_updates_manifest(
    tmp_path: Path,
) -> None:
    config = load_novel_design_config(_create_synthetic_project(tmp_path))
    result = run_novel_design(config, render_reports=False)

    refresh_novelty_audit_from_retained(config)
    refreshed_manifest = json.loads(
        (config.output_root / "manifest.json").read_text(encoding="utf-8")
    )
    by_path = {record["path"]: record for record in refreshed_manifest["files"]}
    assert by_path["novelty_audit.json"]["sha256"]
    assert by_path["single_property_candidates.csv"]["sha256"]

    model_path = result.models[0]
    model_path.unlink()
    with pytest.raises(ValueError, match="surrogate bundles"):
        render_novel_reports_from_retained(config)
    assert not model_path.exists()


def test_cli_parser_exposes_candidate_only_mode(tmp_path: Path) -> None:
    config_path = tmp_path / "novel.yaml"
    arguments = build_parser().parse_args(["--config", str(config_path), "--no-reports"])

    assert arguments.config == config_path
    assert arguments.no_reports is True
