from __future__ import annotations

from pathlib import Path

import pytest

from src.wax_causal_discovery.literature_evidence import (
    NOVELTY_WORDING,
    LiteratureEvidenceAdapter,
    load_literature_evidence,
    load_literature_evidence_from_adapter,
    parse_literature_evidence,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SEED_PATH = PROJECT_ROOT / "configs/wax_causal_discovery/novel_candidate_literature.yaml"
EXPECTED_TASKS = {
    "al_uts",
    "hea_uts",
    "hea_el",
    "matbench_steel_ys",
    "steel_uts",
    "steel_el",
    "ti_uts",
    "ti_el",
}


def _minimal_catalog() -> dict[str, object]:
    return {
        "schema_version": 1,
        "novelty_wording": NOVELTY_WORDING,
        "studies": [
            {
                "study_id": "study-a",
                "title": "Controlled experimental study",
                "authors": ["A. Researcher"],
                "year": 2024,
                "journal": "Journal of Tests",
                "doi": "10.1234/example.1",
                "url": "https://doi.org/10.1234/example.1",
                "study_type": "primary_experimental",
                "material_system": "synthetic alloy A",
                "experimental_evidence": "A controlled treatment changed the measured response.",
                "applicability_boundary": "Only synthetic alloy A under the reported treatment.",
                "verified_on": "2026-08-23",
                "verification_basis": ["publisher metadata", "experimental methods"],
            }
        ],
        "tasks": [
            {
                "task_id": "synthetic_strength",
                "trend_verdict": "consistent",
                "fingerprint_trends": [
                    {
                        "feature_name": "additive_q",
                        "direction": "high",
                        "range_low": 1.0,
                        "range_high": 2.0,
                        "unit": "mass fraction",
                    }
                ],
                "mechanism_hypotheses": [
                    {
                        "hypothesis": "A testable strengthening hypothesis.",
                        "mediators": ["precipitate number density"],
                        "falsifiers": ["No precipitate change across the controlled levels."],
                    }
                ],
                "applicability_boundary": "Synthetic task only.",
                "study_ids": ["study-a"],
                "search_provenance": {
                    "searched_on": "2026-08-23",
                    "providers": ["publisher landing page"],
                    "queries": ["synthetic alloy additive q strength"],
                    "inclusion_rule": "Primary experiments with treatment and response measurements.",
                },
            }
        ],
    }


def test_curated_seed_covers_all_tasks_with_traceable_primary_evidence() -> None:
    catalog = load_literature_evidence(SEED_PATH)

    assert set(catalog.task_ids) == EXPECTED_TASKS
    assert catalog.novelty_wording == "no_exact_or_near_match_found"
    for task_id in catalog.task_ids:
        task = catalog.for_task(task_id)
        assert task.trend_verdict in {"consistent", "mixed", "conflicting", "insufficient"}
        assert task.fingerprint_trends
        assert task.mechanism_hypotheses
        assert task.search_provenance.queries
        studies = catalog.studies_for_task(task_id)
        assert studies
        for study in studies:
            assert study.study_type == "primary_experimental"
            assert study.url == f"https://doi.org/{study.doi}"
            assert study.verification_basis


def test_mapping_parser_rejects_absolute_novelty_wording() -> None:
    raw = _minimal_catalog()
    raw["novelty_wording"] = "unreported"

    with pytest.raises(ValueError, match="no_exact_or_near_match_found"):
        parse_literature_evidence(raw)


def test_mapping_parser_rejects_dangling_study_reference() -> None:
    raw = _minimal_catalog()
    task = raw["tasks"][0]  # type: ignore[index]
    task["study_ids"] = ["missing-study"]  # type: ignore[index]

    with pytest.raises(ValueError, match="unknown study_id"):
        parse_literature_evidence(raw)


def test_adapter_import_uses_the_same_validated_catalog_contract() -> None:
    class StaticAdapter(LiteratureEvidenceAdapter):
        def load(self) -> dict[str, object]:
            return _minimal_catalog()

    catalog = load_literature_evidence_from_adapter(StaticAdapter())

    assert catalog.for_task("synthetic_strength").fingerprint_trends[0].feature_name == "additive_q"
    with pytest.raises(KeyError, match="unknown task_id"):
        catalog.for_task("missing")
