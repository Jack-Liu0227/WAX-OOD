"""Traceable literature evidence kept separate from candidate optimization.

The module deliberately has no dependency on the WaX estimation, reporting, or candidate-design
layers.  It validates a small, versioned import format so curated records and future search adapters
enter through the same public seam.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Protocol

import yaml

SCHEMA_VERSION = 1
NOVELTY_WORDING = "no_exact_or_near_match_found"
TREND_VERDICTS = frozenset({"consistent", "mixed", "conflicting", "insufficient"})
_DIRECTIONS = frozenset({"high", "low"})
_DOI_PATTERN = re.compile(r"^10\.\d{4,9}/\S+$", re.IGNORECASE)


@dataclass(frozen=True)
class FingerprintTrend:
    """One stable WaX fingerprint trend being compared with experiments."""

    feature_name: str
    direction: str
    range_low: float
    range_high: float
    unit: str


@dataclass(frozen=True)
class MechanismHypothesis:
    """A falsifiable mechanism hypothesis, not a causal conclusion."""

    hypothesis: str
    mediators: tuple[str, ...]
    falsifiers: tuple[str, ...]


@dataclass(frozen=True)
class SearchProvenance:
    """The bounded search that produced one task's curated evidence."""

    searched_on: str
    providers: tuple[str, ...]
    queries: tuple[str, ...]
    inclusion_rule: str


@dataclass(frozen=True)
class PrimaryExperimentalStudy:
    """A DOI-addressable primary experiment used by one or more tasks."""

    study_id: str
    title: str
    authors: tuple[str, ...]
    year: int
    journal: str
    doi: str
    url: str
    study_type: str
    material_system: str
    experimental_evidence: str
    applicability_boundary: str
    verified_on: str
    verification_basis: tuple[str, ...]


@dataclass(frozen=True)
class TaskLiteratureEvidence:
    """Task-level interpretation of fingerprints against bounded literature evidence."""

    task_id: str
    trend_verdict: str
    fingerprint_trends: tuple[FingerprintTrend, ...]
    mechanism_hypotheses: tuple[MechanismHypothesis, ...]
    applicability_boundary: str
    study_ids: tuple[str, ...]
    search_provenance: SearchProvenance
    novelty_wording: str = NOVELTY_WORDING


@dataclass(frozen=True)
class LiteratureEvidenceCatalog:
    """Validated, immutable literature catalog."""

    schema_version: int
    novelty_wording: str
    studies: tuple[PrimaryExperimentalStudy, ...]
    tasks: tuple[TaskLiteratureEvidence, ...]

    @property
    def task_ids(self) -> tuple[str, ...]:
        return tuple(task.task_id for task in self.tasks)

    def for_task(self, task_id: str) -> TaskLiteratureEvidence:
        for task in self.tasks:
            if task.task_id == task_id:
                return task
        raise KeyError(f"unknown task_id: {task_id!r}")

    def studies_for_task(self, task_id: str) -> tuple[PrimaryExperimentalStudy, ...]:
        task = self.for_task(task_id)
        by_id = {study.study_id: study for study in self.studies}
        return tuple(by_id[study_id] for study_id in task.study_ids)


class LiteratureEvidenceAdapter(Protocol):
    """Adapter interface for future academic-search or reference-manager imports."""

    def load(self) -> Mapping[str, Any]:
        """Return data conforming to the versioned catalog mapping."""


def _mapping(value: object, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a mapping")
    return value


def _items(value: object, label: str) -> Sequence[object]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"{label} must be a sequence")
    return value


def _text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value.strip()


def _text_tuple(value: object, label: str) -> tuple[str, ...]:
    result = tuple(_text(item, f"{label} item") for item in _items(value, label))
    if not result:
        raise ValueError(f"{label} must not be empty")
    return result


def _finite_float(value: object, label: str) -> float:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} must be numeric") from error
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite")
    return number


def _iso_date(value: object, label: str) -> str:
    text = value.isoformat() if isinstance(value, date) else _text(value, label)
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text) is None:
        raise ValueError(f"{label} must use YYYY-MM-DD")
    return text


def _parse_study(raw: object, index: int) -> PrimaryExperimentalStudy:
    item = _mapping(raw, f"studies[{index}]")
    study_id = _text(item.get("study_id"), f"studies[{index}].study_id")
    doi = _text(item.get("doi"), f"study {study_id}.doi").lower()
    if _DOI_PATTERN.fullmatch(doi) is None:
        raise ValueError(f"study {study_id}.doi is not a DOI: {doi!r}")
    url = _text(item.get("url"), f"study {study_id}.url")
    if url.lower() != f"https://doi.org/{doi}":
        raise ValueError(f"study {study_id}.url must be the canonical HTTPS DOI URL")
    study_type = _text(item.get("study_type"), f"study {study_id}.study_type")
    if study_type != "primary_experimental":
        raise ValueError(f"study {study_id} must be primary_experimental")
    try:
        year = int(item.get("year"))
    except (TypeError, ValueError) as error:
        raise ValueError(f"study {study_id}.year must be an integer") from error
    if not 1800 <= year <= 2200:
        raise ValueError(f"study {study_id}.year is outside the accepted range")
    return PrimaryExperimentalStudy(
        study_id=study_id,
        title=_text(item.get("title"), f"study {study_id}.title"),
        authors=_text_tuple(item.get("authors"), f"study {study_id}.authors"),
        year=year,
        journal=_text(item.get("journal"), f"study {study_id}.journal"),
        doi=doi,
        url=url,
        study_type=study_type,
        material_system=_text(item.get("material_system"), f"study {study_id}.material_system"),
        experimental_evidence=_text(
            item.get("experimental_evidence"), f"study {study_id}.experimental_evidence"
        ),
        applicability_boundary=_text(
            item.get("applicability_boundary"), f"study {study_id}.applicability_boundary"
        ),
        verified_on=_iso_date(item.get("verified_on"), f"study {study_id}.verified_on"),
        verification_basis=_text_tuple(
            item.get("verification_basis"), f"study {study_id}.verification_basis"
        ),
    )


def _parse_fingerprint(raw: object, task_id: str, index: int) -> FingerprintTrend:
    item = _mapping(raw, f"task {task_id}.fingerprint_trends[{index}]")
    direction = _text(item.get("direction"), f"task {task_id} fingerprint direction")
    if direction not in _DIRECTIONS:
        raise ValueError(f"task {task_id} fingerprint direction must be high or low")
    low = _finite_float(item.get("range_low"), f"task {task_id} fingerprint range_low")
    high = _finite_float(item.get("range_high"), f"task {task_id} fingerprint range_high")
    if low > high:
        raise ValueError(f"task {task_id} fingerprint range_low must not exceed range_high")
    return FingerprintTrend(
        feature_name=_text(item.get("feature_name"), f"task {task_id} fingerprint feature_name"),
        direction=direction,
        range_low=low,
        range_high=high,
        unit=_text(item.get("unit"), f"task {task_id} fingerprint unit"),
    )


def _parse_hypothesis(raw: object, task_id: str, index: int) -> MechanismHypothesis:
    item = _mapping(raw, f"task {task_id}.mechanism_hypotheses[{index}]")
    return MechanismHypothesis(
        hypothesis=_text(item.get("hypothesis"), f"task {task_id} hypothesis"),
        mediators=_text_tuple(item.get("mediators"), f"task {task_id} mediators"),
        falsifiers=_text_tuple(item.get("falsifiers"), f"task {task_id} falsifiers"),
    )


def _parse_provenance(raw: object, task_id: str) -> SearchProvenance:
    item = _mapping(raw, f"task {task_id}.search_provenance")
    return SearchProvenance(
        searched_on=_iso_date(item.get("searched_on"), f"task {task_id} searched_on"),
        providers=_text_tuple(item.get("providers"), f"task {task_id} providers"),
        queries=_text_tuple(item.get("queries"), f"task {task_id} queries"),
        inclusion_rule=_text(item.get("inclusion_rule"), f"task {task_id} inclusion_rule"),
    )


def _parse_task(raw: object, index: int) -> TaskLiteratureEvidence:
    item = _mapping(raw, f"tasks[{index}]")
    task_id = _text(item.get("task_id"), f"tasks[{index}].task_id")
    verdict = _text(item.get("trend_verdict"), f"task {task_id}.trend_verdict")
    if verdict not in TREND_VERDICTS:
        raise ValueError(f"task {task_id}.trend_verdict must be one of {sorted(TREND_VERDICTS)}")
    fingerprints = tuple(
        _parse_fingerprint(value, task_id, item_index)
        for item_index, value in enumerate(
            _items(item.get("fingerprint_trends"), f"task {task_id}.fingerprint_trends")
        )
    )
    hypotheses = tuple(
        _parse_hypothesis(value, task_id, item_index)
        for item_index, value in enumerate(
            _items(item.get("mechanism_hypotheses"), f"task {task_id}.mechanism_hypotheses")
        )
    )
    if not fingerprints or not hypotheses:
        raise ValueError(f"task {task_id} requires fingerprints and mechanism hypotheses")
    return TaskLiteratureEvidence(
        task_id=task_id,
        trend_verdict=verdict,
        fingerprint_trends=fingerprints,
        mechanism_hypotheses=hypotheses,
        applicability_boundary=_text(
            item.get("applicability_boundary"), f"task {task_id}.applicability_boundary"
        ),
        study_ids=_text_tuple(item.get("study_ids"), f"task {task_id}.study_ids"),
        search_provenance=_parse_provenance(item.get("search_provenance"), task_id),
    )


def parse_literature_evidence(
    raw: Mapping[str, Any], *, source: str = "<mapping>"
) -> LiteratureEvidenceCatalog:
    """Validate an imported literature-evidence mapping."""
    data = _mapping(raw, source)
    try:
        schema_version = int(data.get("schema_version"))
    except (TypeError, ValueError) as error:
        raise ValueError(f"{source}: schema_version must be an integer") from error
    if schema_version != SCHEMA_VERSION:
        raise ValueError(f"{source}: schema_version must be {SCHEMA_VERSION}")
    novelty_wording = _text(data.get("novelty_wording"), f"{source}.novelty_wording")
    if novelty_wording != NOVELTY_WORDING:
        raise ValueError(
            f"{source}: novelty wording must be {NOVELTY_WORDING!r}; absolute claims are unsafe"
        )
    studies = tuple(
        _parse_study(value, index)
        for index, value in enumerate(_items(data.get("studies"), f"{source}.studies"))
    )
    tasks = tuple(
        _parse_task(value, index)
        for index, value in enumerate(_items(data.get("tasks"), f"{source}.tasks"))
    )
    if not studies or not tasks:
        raise ValueError(f"{source}: studies and tasks must not be empty")
    study_ids = [study.study_id for study in studies]
    task_ids = [task.task_id for task in tasks]
    if len(study_ids) != len(set(study_ids)):
        raise ValueError(f"{source}: study_id values must be unique")
    if len(task_ids) != len(set(task_ids)):
        raise ValueError(f"{source}: task_id values must be unique")
    known_studies = set(study_ids)
    for task in tasks:
        unknown = sorted(set(task.study_ids) - known_studies)
        if unknown:
            raise ValueError(f"task {task.task_id} references unknown study_id values: {unknown}")
    return LiteratureEvidenceCatalog(
        schema_version=schema_version,
        novelty_wording=novelty_wording,
        studies=studies,
        tasks=tasks,
    )


def load_literature_evidence(path: str | Path) -> LiteratureEvidenceCatalog:
    """Load and validate a YAML literature-evidence catalog."""
    source_path = Path(path)
    if not source_path.is_file():
        raise FileNotFoundError(f"literature evidence file is missing: {source_path}")
    raw = yaml.safe_load(source_path.read_text(encoding="utf-8"))
    return parse_literature_evidence(_mapping(raw, str(source_path)), source=str(source_path))


def load_literature_evidence_from_adapter(
    adapter: LiteratureEvidenceAdapter,
) -> LiteratureEvidenceCatalog:
    """Validate records returned by an external search/reference adapter."""
    return parse_literature_evidence(adapter.load(), source=type(adapter).__name__)
