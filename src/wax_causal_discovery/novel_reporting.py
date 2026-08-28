"""Concise, dataset-agnostic reports for untested novel-material candidates.

The reporting layer does not rank candidates, fit models, or reinterpret literature.  It renders
three already-selected complete vectors, preserves bounded literature verdicts, and keeps the
candidate-to-experiment lifecycle boundary explicit.
"""

from __future__ import annotations

import math
import os
import tempfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Sequence
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd

from .literature_evidence import PrimaryExperimentalStudy, TaskLiteratureEvidence

ReportKind = Literal["single_property", "pareto"]
FeatureRole = Literal["composition", "process"]
Direction = Literal["maximize", "minimize"]

REPORT_DPI = 600
PDF_PAGE_LIMIT = 5
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_SINGLE_ROLES = ("robust", "mechanism", "frontier")
_PARETO_ROLES = ("strength-end", "knee", "ductility-end")
_VERDICTS = {"consistent", "mixed", "conflicting", "insufficient"}


@dataclass(frozen=True)
class CandidateFeature:
    """One field in the complete candidate vector."""

    name: str
    role: FeatureRole
    unit: str
    lower: float
    upper: float

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("candidate feature name must not be empty")
        if self.role not in {"composition", "process"}:
            raise ValueError("candidate feature role must be composition or process")
        if not self.unit.strip():
            raise ValueError(f"candidate feature {self.name!r} requires an explicit unit")
        if not math.isfinite(self.lower) or not math.isfinite(self.upper):
            raise ValueError(f"candidate feature {self.name!r} bounds must be finite")
        if self.lower > self.upper:
            raise ValueError(f"candidate feature {self.name!r} lower bound exceeds upper bound")
        if self.role == "composition" and self.lower < 0:
            raise ValueError(
                f"composition feature {self.name!r} must have a nonnegative lower bound"
            )


@dataclass(frozen=True)
class CoupledProcessGroup:
    """Observed joint settings allowed for one inseparable group of process fields.

    ``feature_names`` defines tuple order.  Every candidate must match one complete tuple in
    ``observed_coupled_tuples`` within ``absolute_tolerance``; matching marginal values or merely
    switching all fields on together is insufficient.
    """

    name: str
    feature_names: tuple[str, ...]
    observed_coupled_tuples: tuple[tuple[float, ...], ...]
    absolute_tolerance: float = 1e-8

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("coupled process group name must not be empty")
        if len(self.feature_names) < 2 or len(self.feature_names) != len(set(self.feature_names)):
            raise ValueError(
                f"coupled process group {self.name!r} requires at least two unique features"
            )
        if any(not feature_name.strip() for feature_name in self.feature_names):
            raise ValueError(f"coupled process group {self.name!r} has an empty feature name")
        if not math.isfinite(self.absolute_tolerance) or self.absolute_tolerance < 0:
            raise ValueError(
                f"coupled process group {self.name!r} tolerance must be finite and nonnegative"
            )
        if not self.observed_coupled_tuples:
            raise ValueError(
                f"coupled process group {self.name!r} requires observed coupled tuples"
            )
        expected_width = len(self.feature_names)
        normalized: list[tuple[float, ...]] = []
        for index, observed_tuple in enumerate(self.observed_coupled_tuples):
            if len(observed_tuple) != expected_width:
                raise ValueError(
                    f"coupled process group {self.name!r} tuple {index} must have "
                    f"{expected_width} values"
                )
            try:
                values = tuple(float(value) for value in observed_tuple)
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"coupled process group {self.name!r} tuple {index} must be numeric"
                ) from error
            if not all(math.isfinite(value) for value in values):
                raise ValueError(
                    f"coupled process group {self.name!r} tuple {index} must be finite"
                )
            normalized.append(values)
        if len(normalized) != len(set(normalized)):
            raise ValueError(
                f"coupled process group {self.name!r} contains duplicate observed tuples"
            )


@dataclass(frozen=True)
class ReportObjective:
    """Columns and labels for one surrogate prediction and its interval."""

    task_id: str
    label: str
    target_column: str
    unit: str
    direction: Direction
    prediction_column: str
    interval_low_column: str
    interval_high_column: str

    def __post_init__(self) -> None:
        text_fields = (
            self.task_id,
            self.label,
            self.target_column,
            self.unit,
            self.prediction_column,
            self.interval_low_column,
            self.interval_high_column,
        )
        if any(not value.strip() for value in text_fields):
            raise ValueError("report objective fields must not be empty")
        if self.direction not in {"maximize", "minimize"}:
            raise ValueError("objective direction must be maximize or minimize")


@dataclass(frozen=True)
class NovelReportMetadata:
    """Language-neutral report identity, scientific scope, and candidate schema."""

    dataset_id: str
    report_id: str
    title_en: str
    title_zh: str
    kind: ReportKind
    features: tuple[CandidateFeature, ...]
    objectives: tuple[ReportObjective, ...]
    model_scope: str
    sample_scope: str
    evidence_grade: str
    limitations: tuple[str, ...]
    composition_total: float | None = None
    composition_tolerance: float = 1e-6
    coupled_process_groups: tuple[CoupledProcessGroup, ...] = ()
    model_scope_zh: str | None = None
    sample_scope_zh: str | None = None
    evidence_grade_zh: str | None = None
    limitations_zh: tuple[str, ...] = ()
    report_suffix: str | None = None

    def __post_init__(self) -> None:
        required_text = (
            self.dataset_id,
            self.report_id,
            self.title_en,
            self.title_zh,
            self.model_scope,
            self.sample_scope,
            self.evidence_grade,
        )
        if any(not value.strip() for value in required_text):
            raise ValueError("report identity and scope fields must not be empty")
        if self.kind not in {"single_property", "pareto"}:
            raise ValueError("report kind must be single_property or pareto")
        expected_objectives = 1 if self.kind == "single_property" else 2
        if len(self.objectives) != expected_objectives:
            raise ValueError(
                f"{self.kind} reports require exactly {expected_objectives} objective(s)"
            )
        names = tuple(feature.name for feature in self.features)
        if not names or len(names) != len(set(names)):
            raise ValueError("report features must contain unique names")
        task_ids = tuple(objective.task_id for objective in self.objectives)
        if len(task_ids) != len(set(task_ids)):
            raise ValueError("report objective task IDs must be unique")
        if not self.limitations or any(not value.strip() for value in self.limitations):
            raise ValueError("report limitations must contain non-empty statements")
        for value, label in (
            (self.model_scope_zh, "model_scope_zh"),
            (self.sample_scope_zh, "sample_scope_zh"),
            (self.evidence_grade_zh, "evidence_grade_zh"),
        ):
            if value is not None and not value.strip():
                raise ValueError(f"{label} must be non-empty when supplied")
        if self.limitations_zh and (
            len(self.limitations_zh) != len(self.limitations)
            or any(not value.strip() for value in self.limitations_zh)
        ):
            raise ValueError("limitations_zh must align one-to-one with limitations")
        if self.report_suffix is not None and (
            not self.report_suffix.strip()
            or any(not (character.isalnum() or character in "_-") for character in self.report_suffix)
        ):
            raise ValueError("report_suffix may contain only letters, numbers, underscores, and hyphens")
        if self.composition_total is not None and (
            not math.isfinite(self.composition_total) or self.composition_total <= 0
        ):
            raise ValueError("composition_total must be finite and positive when supplied")
        if self.composition_tolerance < 0:
            raise ValueError("composition_tolerance must be nonnegative")
        groups = self.coupled_process_groups
        group_names = tuple(group.name for group in groups)
        if len(group_names) != len(set(group_names)):
            raise ValueError("coupled process group names must be unique")
        by_name = {feature.name: feature for feature in self.features}
        assigned_features: set[str] = set()
        for group in groups:
            unknown = sorted(set(group.feature_names) - set(by_name))
            if unknown:
                raise ValueError(
                    f"coupled process group {group.name!r} references unknown features: {unknown!r}"
                )
            non_process = sorted(
                feature_name
                for feature_name in group.feature_names
                if by_name[feature_name].role != "process"
            )
            if non_process:
                raise ValueError(
                    f"coupled process group {group.name!r} contains non-process features: "
                    f"{non_process!r}"
                )
            overlap = sorted(assigned_features & set(group.feature_names))
            if overlap:
                raise ValueError(
                    f"coupled process groups must not overlap; repeated features: {overlap!r}"
                )
            assigned_features.update(group.feature_names)


@dataclass(frozen=True)
class LifecycleMetadata:
    """Vocabulary guard for the pre- and post-experiment material states."""

    current_state_en: str = "candidate material"
    current_state_zh: str = "候选材料"
    qualified_state_en: str = "best validated material"
    qualified_state_zh: str = "最佳已验证材料"

    def __post_init__(self) -> None:
        if self.current_state_en != "candidate material" or self.current_state_zh != "候选材料":
            raise ValueError("untested outputs must use the candidate-material lifecycle label")
        if (
            self.qualified_state_en != "best validated material"
            or self.qualified_state_zh != "最佳已验证材料"
        ):
            raise ValueError("the experiment-qualified lifecycle label must be best validated material")


@dataclass(frozen=True)
class ExperimentMetadata:
    """Pre-registered validation design shared by all three candidates and an anchor."""

    anchor_id: str
    independent_units: int
    technical_replicates: int
    measurements: tuple[str, ...]
    frozen_variables: tuple[str, ...]
    advancement_gate: str
    phase_prescreen: bool
    frozen_variables_zh: tuple[str, ...] = ()
    advancement_gate_zh: str | None = None
    lifecycle: LifecycleMetadata = LifecycleMetadata()
    randomize_feasible_order: bool = True
    record_actual_vectors_and_failures: bool = True

    def __post_init__(self) -> None:
        if not self.anchor_id.strip():
            raise ValueError("experiment anchor_id must not be empty")
        if self.independent_units < 2:
            raise ValueError("experiments require at least two independent material units")
        if self.technical_replicates < 1:
            raise ValueError("technical_replicates must be positive")
        if not self.measurements or any(not value.strip() for value in self.measurements):
            raise ValueError("experiment measurements must not be empty")
        if not self.frozen_variables or any(not value.strip() for value in self.frozen_variables):
            raise ValueError("experiment frozen_variables must not be empty")
        if not self.advancement_gate.strip():
            raise ValueError("experiment advancement_gate must not be empty")
        if self.frozen_variables_zh and (
            len(self.frozen_variables_zh) != len(self.frozen_variables)
            or any(not value.strip() for value in self.frozen_variables_zh)
        ):
            raise ValueError("frozen_variables_zh must align one-to-one with frozen_variables")
        if self.advancement_gate_zh is not None and not self.advancement_gate_zh.strip():
            raise ValueError("advancement_gate_zh must be non-empty when supplied")


@dataclass(frozen=True)
class SupportingFigure:
    """Optional retained PNG linked as supporting evidence, never regenerated here."""

    label_en: str
    label_zh: str
    path: Path


@dataclass(frozen=True)
class ReproductionLink:
    label: str
    path: Path


@dataclass(frozen=True)
class NovelReportPaths:
    """Files atomically published for one single-property or Pareto report."""

    english_markdown: Path
    english_pdf: Path
    chinese_markdown: Path
    figure_png: Path

    @property
    def generated(self) -> tuple[Path, ...]:
        return (
            self.english_markdown,
            self.english_pdf,
            self.chinese_markdown,
            self.figure_png,
        )


def _report_paths(output_dir: Path, metadata: NovelReportMetadata) -> NovelReportPaths:
    if metadata.kind == "single_property":
        suffix = metadata.report_suffix or "novel_candidate_report"
        stem = f"{metadata.report_id}_{suffix}"
        figure_stem = f"figure_{metadata.report_id}_novel_candidates"
    else:
        suffix = metadata.report_suffix or "report"
        stem = f"{metadata.report_id}_{suffix}"
        figure_stem = f"figure_{metadata.report_id}_candidates"
    return NovelReportPaths(
        english_markdown=output_dir / f"{stem}_en.md",
        english_pdf=output_dir / f"{stem}_en.pdf",
        chinese_markdown=output_dir / f"{stem}_zh.md",
        figure_png=output_dir / f"{figure_stem}.png",
    )


def _temporary_target(target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, raw_path = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=target.parent
    )
    os.close(descriptor)
    return Path(raw_path)


def _is_finite_number(value: object) -> bool:
    try:
        return math.isfinite(float(value))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False


def _required_candidate_columns(metadata: NovelReportMetadata) -> set[str]:
    columns = {
        "candidate_id",
        "selection_role",
        "novelty_distance",
        "near_duplicate_threshold",
        "nearest_observed_sample_id",
        "nearest_observed_task_id",
        "nearest_completed_row_imputed",
        "dataset_novelty_status",
        *(feature.name for feature in metadata.features),
    }
    for objective in metadata.objectives:
        columns.update(
            {
                objective.prediction_column,
                objective.interval_low_column,
                objective.interval_high_column,
            }
        )
    return columns


def _validated_candidates(
    candidates: pd.DataFrame, metadata: NovelReportMetadata
) -> pd.DataFrame:
    missing = sorted(_required_candidate_columns(metadata) - set(candidates.columns))
    if missing:
        raise ValueError("candidate rows are missing required columns: " + ", ".join(missing))
    if len(candidates) != 3:
        raise ValueError("novel reports require exactly three selected candidate rows")
    result = candidates.copy().reset_index(drop=True)
    result["candidate_id"] = result["candidate_id"].astype(str).str.strip()
    result["selection_role"] = result["selection_role"].astype(str).str.strip()
    if result["candidate_id"].eq("").any() or result["candidate_id"].duplicated().any():
        raise ValueError("candidate_id values must be non-empty and unique")
    expected_roles = _SINGLE_ROLES if metadata.kind == "single_property" else _PARETO_ROLES
    if set(result["selection_role"]) != set(expected_roles):
        raise ValueError(f"{metadata.kind} selection roles must be {expected_roles!r}")
    order = {role: index for index, role in enumerate(expected_roles)}
    result["_report_order"] = result["selection_role"].map(order)
    result = result.sort_values("_report_order", kind="stable").drop(columns="_report_order")

    numeric_columns = [feature.name for feature in metadata.features]
    numeric_columns.extend(["novelty_distance", "near_duplicate_threshold"])
    if "retained_novelty_q99" in result:
        numeric_columns.append("retained_novelty_q99")
    for objective in metadata.objectives:
        numeric_columns.extend(
            [
                objective.prediction_column,
                objective.interval_low_column,
                objective.interval_high_column,
            ]
        )
    numeric = result.loc[:, numeric_columns].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("candidate vectors, predictions, intervals, and novelty distances must be finite")
    result.loc[:, numeric_columns] = numeric
    for feature in metadata.features:
        values = result[feature.name].to_numpy(dtype=float)
        outside = (values < feature.lower) | (values > feature.upper)
        if bool(outside.any()):
            candidate_ids = result.loc[outside, "candidate_id"].astype(str).tolist()
            raise ValueError(
                f"candidate feature {feature.name!r} lies outside "
                f"[{feature.lower}, {feature.upper}] for candidate IDs {candidate_ids!r}"
            )
    for group in metadata.coupled_process_groups:
        observed = np.asarray(group.observed_coupled_tuples, dtype=float)
        proposed = result.loc[:, list(group.feature_names)].to_numpy(dtype=float)
        matches = np.isclose(
            proposed[:, None, :],
            observed[None, :, :],
            atol=group.absolute_tolerance,
            rtol=0.0,
        ).all(axis=2)
        invalid = ~matches.any(axis=1)
        if bool(invalid.any()):
            invalid_rows = [
                {
                    "candidate_id": str(candidate_id),
                    "tuple": tuple(float(value) for value in values),
                }
                for candidate_id, values in zip(
                    result.loc[invalid, "candidate_id"],
                    proposed[invalid],
                    strict=True,
                )
            ]
            raise ValueError(
                f"candidate coupled process tuple is not observed for group {group.name!r}: "
                f"{invalid_rows!r}"
            )
    for objective in metadata.objectives:
        low = result[objective.interval_low_column].to_numpy(dtype=float)
        prediction = result[objective.prediction_column].to_numpy(dtype=float)
        high = result[objective.interval_high_column].to_numpy(dtype=float)
        if bool(((low > prediction) | (prediction > high)).any()):
            raise ValueError(f"prediction interval does not contain {objective.prediction_column!r}")

    status = result["dataset_novelty_status"].astype(str).str.strip()
    if status.eq("").any():
        raise ValueError("dataset_novelty_status must be explicit for every candidate")
    result["dataset_novelty_status"] = status
    nearest_ids = result["nearest_observed_sample_id"].astype(str).str.strip()
    if nearest_ids.eq("").any():
        raise ValueError("nearest_observed_sample_id must be explicit for every candidate")
    result["nearest_observed_sample_id"] = nearest_ids
    nearest_tasks = result["nearest_observed_task_id"].astype(str).str.strip()
    if nearest_tasks.eq("").any():
        raise ValueError("nearest_observed_task_id must be explicit for every candidate")
    result["nearest_observed_task_id"] = nearest_tasks
    imputed = result["nearest_completed_row_imputed"].map(
        lambda value: (
            value
            if isinstance(value, (bool, np.bool_))
            else {"true": True, "1": True, "false": False, "0": False}.get(
                str(value).strip().lower()
            )
        )
    )
    if imputed.isna().any():
        raise ValueError("nearest_completed_row_imputed must be boolean for every candidate")
    result["nearest_completed_row_imputed"] = imputed.astype(bool)
    if result["near_duplicate_threshold"].lt(0).any() or (
        result["novelty_distance"] <= result["near_duplicate_threshold"]
    ).any():
        raise ValueError("reported candidates must exceed the calibrated near-duplicate threshold")
    if "retained_novelty_q99" in result and result["retained_novelty_q99"].le(0).any():
        raise ValueError("retained_novelty_q99 must be positive when supplied")
    if "literature_novelty_status" not in result:
        result["literature_novelty_status"] = "not_audited"
    if "novelty_search_note" not in result:
        result["novelty_search_note"] = "No bounded literature/patent novelty search was supplied."
    if "risk_note" not in result:
        result["risk_note"] = (
            "Surrogate interval, transfer, processing, and unmeasured-mediator risk remain."
        )
    if "novelty_search_note_zh" not in result:
        result["novelty_search_note_zh"] = result["novelty_search_note"]
    if "risk_note_zh" not in result:
        result["risk_note_zh"] = result["risk_note"]
    for column in (
        "literature_novelty_status",
        "novelty_search_note",
        "risk_note",
        "novelty_search_note_zh",
        "risk_note_zh",
    ):
        result[column] = result[column].fillna("not_available").astype(str).str.strip()
        result.loc[result[column].eq(""), column] = "not_available"

    composition = [feature.name for feature in metadata.features if feature.role == "composition"]
    if metadata.composition_total is not None and composition:
        totals = result.loc[:, composition].sum(axis=1).to_numpy(dtype=float)
        if not bool(
            np.isclose(
                totals,
                metadata.composition_total,
                atol=metadata.composition_tolerance,
                rtol=0.0,
            ).all()
        ):
            raise ValueError("candidate composition vectors violate the configured closure total")
    return result.reset_index(drop=True)


def _validate_literature(
    metadata: NovelReportMetadata,
    literature: Sequence[TaskLiteratureEvidence],
    studies: Sequence[PrimaryExperimentalStudy],
) -> tuple[tuple[TaskLiteratureEvidence, ...], tuple[PrimaryExperimentalStudy, ...]]:
    task_records = tuple(literature)
    study_records = tuple(studies)
    expected = {objective.task_id for objective in metadata.objectives}
    observed = {record.task_id for record in task_records}
    if observed != expected or len(task_records) != len(observed):
        raise ValueError(
            f"literature task IDs must match report objectives; expected {sorted(expected)!r}"
        )
    if any(record.trend_verdict not in _VERDICTS for record in task_records):
        raise ValueError("literature contains an unsupported trend verdict")
    by_id = {study.study_id: study for study in study_records}
    if len(by_id) != len(study_records):
        raise ValueError("literature study IDs must be unique")
    referenced = {study_id for record in task_records for study_id in record.study_ids}
    missing = sorted(referenced - set(by_id))
    if missing:
        raise ValueError(f"report literature is missing referenced studies: {missing!r}")
    return task_records, tuple(by_id[study_id] for study_id in sorted(referenced))


def _validate_supporting_figures(figures: Sequence[SupportingFigure]) -> tuple[SupportingFigure, ...]:
    validated = tuple(figures)
    for figure in validated:
        if not figure.label_en.strip() or not figure.label_zh.strip():
            raise ValueError("supporting figure labels must not be empty")
        if figure.path.suffix.lower() != ".png":
            raise ValueError(f"supporting figure must be PNG: {figure.path}")
        if not figure.path.is_file():
            raise FileNotFoundError(f"supporting figure is missing: {figure.path}")
        with figure.path.open("rb") as handle:
            if handle.read(len(_PNG_SIGNATURE)) != _PNG_SIGNATURE:
                raise ValueError(f"supporting figure is not a valid PNG: {figure.path}")
    return validated


def _fmt(value: object) -> str:
    if not _is_finite_number(value):
        return str(value)
    number = float(value)
    if number == 0:
        return "0"
    magnitude = abs(number)
    return f"{number:.6g}" if 1e-3 <= magnitude < 1e5 else f"{number:.4e}"


def _prediction_text(row: pd.Series, objective: ReportObjective) -> str:
    prediction = _fmt(row[objective.prediction_column])
    low = _fmt(row[objective.interval_low_column])
    high = _fmt(row[objective.interval_high_column])
    return f"{prediction} {objective.unit} [{low}, {high}]"


def _dataset_novelty_text(
    row: pd.Series, language: Literal["en", "zh"] = "en"
) -> str:
    q99 = row.get("retained_novelty_q99")
    q99_value = float(q99) if _is_finite_number(q99) and float(q99) > 0 else None
    distance = float(row["novelty_distance"])
    if q99_value is None:
        q99_en = ""
        q99_zh = ""
    elif distance > q99_value:
        ratio = distance / q99_value
        q99_en = (
            f"; retained-pool q99={_fmt(q99_value)}; ABOVE q99 by {ratio:.2f}x "
            "(exploratory only)"
        )
        q99_zh = (
            f"；保留池 q99={_fmt(q99_value)}；高于 q99 的 {ratio:.2f} 倍"
            "（仅供探索）"
        )
    else:
        q99_en = f"; retained-pool q99={_fmt(q99_value)}"
        q99_zh = f"；保留池 q99={_fmt(q99_value)}"
    if language == "zh":
        return (
            f"归一化距离={_fmt(row['novelty_distance'])}；校准阈值="
            f"{_fmt(row['near_duplicate_threshold'])}{q99_zh}；最近补全历史行="
            f"{row['nearest_observed_sample_id']}（任务={row['nearest_observed_task_id']}，"
            f"含中位数补全={bool(row['nearest_completed_row_imputed'])}）"
        )
    return (
        f"distance={_fmt(row['novelty_distance'])}; calibrated threshold="
        f"{_fmt(row['near_duplicate_threshold'])}{q99_en}; nearest completed historical row="
        f"{row['nearest_observed_sample_id']} (task={row['nearest_observed_task_id']}, "
        f"median-imputed={bool(row['nearest_completed_row_imputed'])})"
    )


def _markdown_link(source: Path, target: Path) -> str:
    try:
        relative = Path(os.path.relpath(target.resolve(), start=source.parent.resolve()))
        return relative.as_posix()
    except ValueError:
        return target.as_posix()


def _role_label(role: str, language: Literal["en", "zh"]) -> str:
    labels = {
        "robust": ("robust", "稳健候选"),
        "mechanism": ("mechanism", "机制候选"),
        "frontier": ("frontier", "前沿候选"),
        "strength-end": ("strength end", "强度端"),
        "knee": ("standardized knee", "标准化膝点"),
        "ductility-end": ("ductility end", "延性端"),
    }
    return labels.get(role, (role, role))[0 if language == "en" else 1]


def _verdict_label(verdict: str, language: Literal["en", "zh"]) -> str:
    labels = {
        "consistent": ("consistent", "一致"),
        "mixed": ("mixed / boundary-dependent", "混合／边界依赖"),
        "conflicting": ("conflicting", "冲突"),
        "insufficient": ("insufficient", "证据不足"),
    }
    return labels[verdict][0 if language == "en" else 1]


def _plot_candidates(
    path: Path, metadata: NovelReportMetadata, candidates: pd.DataFrame
) -> None:
    import matplotlib.pyplot as plt

    roles = [_role_label(str(role), "en") for role in candidates["selection_role"]]
    candidate_labels = [
        f"C{index + 1} — {role}"
        for index, role in enumerate(roles)
    ]
    colors = ("#0072B2", "#009E73", "#D55E00")
    if metadata.kind == "single_property":
        objective = metadata.objectives[0]
        prediction = candidates[objective.prediction_column].to_numpy(dtype=float)
        low = candidates[objective.interval_low_column].to_numpy(dtype=float)
        high = candidates[objective.interval_high_column].to_numpy(dtype=float)
        y = np.arange(len(candidates))
        figure, axis = plt.subplots(figsize=(7.4, 4.6))
        for index in range(len(candidates)):
            axis.errorbar(
                prediction[index],
                y[index],
                xerr=[[prediction[index] - low[index]], [high[index] - prediction[index]]],
                fmt="o",
                color=colors[index],
                capsize=5,
                markersize=7,
            )
        axis.set_yticks(y, candidate_labels)
        axis.invert_yaxis()
        axis.set_xlabel(f"Predicted {objective.label} ({objective.unit})")
        axis.set_title(f"{metadata.report_id}: three candidate materials")
        axis.grid(axis="x", alpha=0.22)
    else:
        first, second = metadata.objectives
        x = candidates[first.prediction_column].to_numpy(dtype=float)
        x_low = candidates[first.interval_low_column].to_numpy(dtype=float)
        x_high = candidates[first.interval_high_column].to_numpy(dtype=float)
        y = candidates[second.prediction_column].to_numpy(dtype=float)
        y_low = candidates[second.interval_low_column].to_numpy(dtype=float)
        y_high = candidates[second.interval_high_column].to_numpy(dtype=float)
        figure, axis = plt.subplots(figsize=(7.0, 5.4))
        for index, label in enumerate(candidate_labels):
            axis.errorbar(
                x[index],
                y[index],
                xerr=[[x[index] - x_low[index]], [x_high[index] - x[index]]],
                yerr=[[y[index] - y_low[index]], [y_high[index] - y[index]]],
                fmt="o",
                color=colors[index],
                capsize=4,
                markersize=7,
            )
            axis.annotate(label, (x[index], y[index]), xytext=(6, 6), textcoords="offset points")
        axis.set_xlabel(f"Predicted {first.label} ({first.unit})")
        axis.set_ylabel(f"Predicted {second.label} ({second.unit})")
        axis.set_title(f"{metadata.report_id}: robust paired-objective candidates")
        axis.grid(alpha=0.22)
    figure.tight_layout()
    figure.savefig(path, format="png", dpi=REPORT_DPI, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    with path.open("rb") as handle:
        if handle.read(len(_PNG_SIGNATURE)) != _PNG_SIGNATURE:
            raise RuntimeError(f"candidate figure was not written as PNG: {path}")


def _decision_table_lines(
    metadata: NovelReportMetadata,
    candidates: pd.DataFrame,
    *,
    language: Literal["en", "zh"],
) -> list[str]:
    if language == "en":
        lines = [
            "| Role | Candidate | Surrogate prediction (interval) | Novelty audit | Risk |",
            "| --- | --- | --- | --- | --- |",
        ]
    else:
        lines = [
            "| 角色 | 候选 | 代理模型预测（区间） | 新颖性审计 | 风险 |",
            "| --- | --- | --- | --- | --- |",
        ]
    for _, row in candidates.iterrows():
        predictions = "; ".join(
            f"{objective.label}: {_prediction_text(row, objective)}"
            for objective in metadata.objectives
        )
        novelty = (
            f"dataset={row['dataset_novelty_status']}; "
            f"literature={row['literature_novelty_status']}; "
            f"{_dataset_novelty_text(row, language)}"
        )
        lines.append(
            "| "
            + " | ".join(
                (
                    _role_label(str(row["selection_role"]), language),
                    f"`{row['candidate_id']}`",
                    predictions,
                    novelty,
                    str(row["risk_note"] if language == "en" else row["risk_note_zh"]),
                )
            )
            + " |"
        )
    return lines


def _candidate_section_lines(
    metadata: NovelReportMetadata,
    candidates: pd.DataFrame,
    *,
    language: Literal["en", "zh"],
) -> list[str]:
    lines: list[str] = []
    composition = [feature for feature in metadata.features if feature.role == "composition"]
    process = [feature for feature in metadata.features if feature.role == "process"]
    for index, row in candidates.iterrows():
        role = _role_label(str(row["selection_role"]), language)
        heading = "Candidate" if language == "en" else "候选"
        lines.extend([f"### {index + 1}. {heading} `{row['candidate_id']}` — {role}", ""])
        if language == "en":
            lines.extend(
                [
                    "**Predictions.** "
                    + "; ".join(
                        f"{objective.label}: {_prediction_text(row, objective)}"
                        for objective in metadata.objectives
                    )
                    + ". These are surrogate predictions, not measured properties.",
                    "",
                    "**Complete composition vector**",
                    "",
                ]
            )
        else:
            lines.extend(
                [
                    "**预测。** "
                    + "；".join(
                        f"{objective.label}: {_prediction_text(row, objective)}"
                        for objective in metadata.objectives
                    )
                    + "。这些是代理模型预测，不是实测性能。",
                    "",
                    "**完整成分向量**",
                    "",
                ]
            )
        lines.extend(["| Feature | Value | Unit |", "| --- | ---: | --- |"])
        if composition:
            lines.extend(
                f"| {feature.name} | {_fmt(row[feature.name])} | {feature.unit} |"
                for feature in composition
            )
        else:
            lines.append("| — | — | composition-only vector not applicable |")
        lines.extend(
            [
                "",
                "**Complete process vector**" if language == "en" else "**完整工艺向量**",
                "",
                "| Feature | Value | Unit |",
                "| --- | ---: | --- |",
            ]
        )
        if process:
            lines.extend(
                f"| {feature.name} | {_fmt(row[feature.name])} | {feature.unit} |"
                for feature in process
            )
        else:
            lines.append("| — | — | no process fields in this dataset |")
        if language == "en":
            lines.extend(
                [
                    "",
                    f"**Novelty and risk.** Dataset status: `{row['dataset_novelty_status']}`; "
                    f"literature/patent status: `{row['literature_novelty_status']}`. "
                    f"Dataset separation: {_dataset_novelty_text(row)}. "
                    f"Search note: {row['novelty_search_note']} Risk: {row['risk_note']}",
                    "",
                ]
            )
        else:
            lines.extend(
                [
                    "",
                    f"**新颖性与风险。** 数据集状态：`{row['dataset_novelty_status']}`；"
                    f"文献／专利状态：`{row['literature_novelty_status']}`。"
                    f"数据集分离：{_dataset_novelty_text(row, 'zh')}。"
                    f"检索说明：{row['novelty_search_note_zh']} 风险：{row['risk_note_zh']}",
                    "",
                ]
            )
    return lines


def _literature_lines(
    literature: tuple[TaskLiteratureEvidence, ...],
    studies: tuple[PrimaryExperimentalStudy, ...],
    *,
    language: Literal["en", "zh"],
) -> list[str]:
    by_id = {study.study_id: study for study in studies}
    lines: list[str] = []
    for record in literature:
        if language == "en":
            lines.extend(
                [
                    f"### `{record.task_id}` — {_verdict_label(record.trend_verdict, language)}",
                    "",
                    "Fingerprint trends: "
                    + "; ".join(
                        f"{trend.feature_name} {trend.direction} over "
                        f"{_fmt(trend.range_low)}–{_fmt(trend.range_high)} {trend.unit}"
                        for trend in record.fingerprint_trends
                    )
                    + ".",
                    "",
                    f"Applicability boundary: {record.applicability_boundary}",
                    "",
                ]
            )
        else:
            lines.extend(
                [
                    f"### `{record.task_id}` — {_verdict_label(record.trend_verdict, language)}",
                    "",
                    "指纹趋势："
                    + "；".join(
                        f"{trend.feature_name} 向{('高' if trend.direction == 'high' else '低')}偏移，"
                        f"范围 {_fmt(trend.range_low)}–{_fmt(trend.range_high)} {trend.unit}"
                        for trend in record.fingerprint_trends
                    )
                    + "。",
                    "",
                    f"适用边界（证据库原文）：{record.applicability_boundary}",
                    "",
                ]
            )
        for hypothesis in record.mechanism_hypotheses:
            if language == "en":
                lines.extend(
                    [
                        f"- **Mechanism hypothesis:** {hypothesis.hypothesis}",
                        f"  **Mediators:** {', '.join(hypothesis.mediators)}.",
                        f"  **Falsifiers:** {'; '.join(hypothesis.falsifiers)}",
                    ]
                )
            else:
                lines.extend(
                    [
                        f"- **机制假设（证据库原文）：** {hypothesis.hypothesis}",
                        f"  **中介量：** {', '.join(hypothesis.mediators)}。",
                        f"  **证伪条件：** {'; '.join(hypothesis.falsifiers)}",
                    ]
                )
        references = [by_id[study_id] for study_id in record.study_ids]
        reference_label = "Primary experiments" if language == "en" else "原始实验文献"
        lines.extend(["", f"{reference_label}:"])
        lines.extend(
            f"- [{study.title}]({study.url}) ({study.year}); boundary: "
            f"{study.applicability_boundary}"
            for study in references
        )
        provenance = record.search_provenance
        if language == "en":
            lines.extend(
                [
                    "",
                    f"Search provenance: {provenance.searched_on}; "
                    f"providers={', '.join(provenance.providers)}; "
                    f"queries={'; '.join(provenance.queries)}; "
                    f"rule={provenance.inclusion_rule}",
                    "",
                ]
            )
        else:
            lines.extend(
                [
                    "",
                    f"检索溯源：{provenance.searched_on}；来源={', '.join(provenance.providers)}；"
                    f"查询={'; '.join(provenance.queries)}；纳入规则={provenance.inclusion_rule}",
                    "",
                ]
            )
    return lines


def _experiment_lines(
    candidates: pd.DataFrame,
    metadata: NovelReportMetadata,
    experiment: ExperimentMetadata,
    *,
    language: Literal["en", "zh"],
) -> list[str]:
    candidate_ids = [*candidates["candidate_id"].astype(str), experiment.anchor_id]
    if language == "en":
        lines = [
            "| Material arm | Independent material units | Technical tensile replicates / unit | "
            "Measurements |",
            "| --- | ---: | ---: | --- |",
        ]
    else:
        lines = [
            "| 材料组 | 独立材料单元 | 每单元技术拉伸重复 | 测量项目 |",
            "| --- | ---: | ---: | --- |",
        ]
    measurements = ", ".join(experiment.measurements)
    lines.extend(
        f"| `{candidate_id}` | {experiment.independent_units} | "
        f"{experiment.technical_replicates} | {measurements} |"
        for candidate_id in candidate_ids
    )
    if language == "en":
        lines.extend(
            [
                "",
                f"Freeze: {', '.join(experiment.frozen_variables)}. "
                f"Randomized feasible order: {experiment.randomize_feasible_order}. "
                "Record actual vectors and failed specimens: "
                f"{experiment.record_actual_vectors_and_failures}. Phase prescreen: "
                f"{experiment.phase_prescreen}.",
                "",
                "For paired objectives, measure both properties on the same independent units; "
                "technical replicates do not replace independent heats or batches."
                if metadata.kind == "pareto"
                else "Technical replicates do not replace independent heats or material batches.",
                "",
                f"Advancement gate: {experiment.advancement_gate}",
                "",
                f"All outputs remain **{experiment.lifecycle.current_state_en}s**. Only a winner "
                "that passes the pre-registered gate on independent experiments may enter the "
                f"lifecycle state **{experiment.lifecycle.qualified_state_en}**.",
            ]
        )
    else:
        lines.extend(
            [
                "",
                f"固定变量：{', '.join(experiment.frozen_variables_zh or experiment.frozen_variables)}。"
                f"在可行条件下随机化顺序：{experiment.randomize_feasible_order}。"
                f"记录实测向量与失败试样：{experiment.record_actual_vectors_and_failures}。"
                f"物相预筛：{experiment.phase_prescreen}。",
                "",
                "对于双目标设计，两项性能必须在同一批独立材料单元上测量；技术重复不能替代独立炉次或批次。"
                if metadata.kind == "pareto"
                else "技术重复不能替代独立炉次或独立材料批次。",
                "",
                f"晋级门槛：{experiment.advancement_gate_zh or experiment.advancement_gate}",
                "",
                f"当前所有输出均为**{experiment.lifecycle.current_state_zh}**。只有在独立实验中"
                f"通过预注册门槛的优胜者，才可进入**{experiment.lifecycle.qualified_state_zh}**生命周期状态。",
            ]
        )
    return lines


def render_novel_report_markdown(
    metadata: NovelReportMetadata,
    candidates: pd.DataFrame,
    literature: Sequence[TaskLiteratureEvidence],
    studies: Sequence[PrimaryExperimentalStudy],
    experiment: ExperimentMetadata,
    *,
    language: Literal["en", "zh"],
    report_path: Path,
    figure_path: Path,
    supporting_figures: Sequence[SupportingFigure] = (),
    reproduction_links: Sequence[ReproductionLink] = (),
) -> str:
    """Render one language from validated facts without reranking or retraining."""
    validated = _validated_candidates(candidates, metadata)
    task_records, study_records = _validate_literature(metadata, literature, studies)
    figures = _validate_supporting_figures(supporting_figures)
    title = metadata.title_en if language == "en" else metadata.title_zh
    figure_link = _markdown_link(report_path, figure_path)
    if language == "en":
        lines = [
            f"# {title}: novel candidate design",
            "",
            f"> Dataset `{metadata.dataset_id}`; {metadata.sample_scope} Evidence grade: "
            f"`{metadata.evidence_grade}`. Every listed material is an untested **candidate "
            "material**, not a measured optimum or validated mechanism.",
            "",
            "## Decision card",
            "",
            *_decision_table_lines(metadata, validated, language=language),
            "",
            f"![Three selected candidate materials with surrogate intervals]({figure_link})",
            "",
            f"Model scope: {metadata.model_scope}",
            "",
            "## Fingerprint versus primary experiments",
            "",
            *_literature_lines(task_records, study_records, language=language),
            "## Three complete candidate vectors",
            "",
            *_candidate_section_lines(metadata, validated, language=language),
            "## Controlled experiment matrix",
            "",
            *_experiment_lines(validated, metadata, experiment, language=language),
            "",
            "## Limitations",
            "",
            *[f"- {limitation}" for limitation in metadata.limitations],
            "- WaX is transport attribution, not a physical strengthening contribution. Surrogate "
            "predictions and literature consistency do not establish causality or global optimality.",
        ]
    else:
        sample_scope = metadata.sample_scope_zh or metadata.sample_scope
        evidence_grade = metadata.evidence_grade_zh or metadata.evidence_grade
        model_scope = metadata.model_scope_zh or metadata.model_scope
        limitations = metadata.limitations_zh or metadata.limitations
        lines = [
            f"# {title}：新材料候选设计",
            "",
            f"> 数据集 `{metadata.dataset_id}`；{sample_scope} 证据等级："
            f"`{evidence_grade}`。下列材料均是未经实验的**候选材料**，不是实测最优材料，"
            "也不是已验证机制。",
            "",
            "## 决策卡",
            "",
            *_decision_table_lines(metadata, validated, language=language),
            "",
            f"![三个候选材料及其代理模型预测区间]({figure_link})",
            "",
            f"模型范围：{model_scope}",
            "",
            "## 指纹与原始实验文献的对照",
            "",
            *_literature_lines(task_records, study_records, language=language),
            "## 三个完整候选向量",
            "",
            *_candidate_section_lines(metadata, validated, language=language),
            "## 对照实验矩阵",
            "",
            *_experiment_lines(validated, metadata, experiment, language=language),
            "",
            "## 局限性",
            "",
            *[f"- {limitation}" for limitation in limitations],
            "- WaX 是分布传输归因，不是物理强化贡献。代理模型预测和文献趋势一致性均不能"
            "证明因果关系或全局最优性。",
        ]
    if figures:
        heading = "Supporting retained PNGs" if language == "en" else "保留的支撑 PNG"
        lines.extend(["", f"## {heading}", ""])
        for figure in figures:
            label = figure.label_en if language == "en" else figure.label_zh
            lines.append(f"- [{label}]({_markdown_link(report_path, figure.path)})")
    if reproduction_links:
        heading = "Reproduction anchors" if language == "en" else "复现锚点"
        lines.extend(["", f"## {heading}", ""])
        lines.extend(
            f"- [{link.label}]({_markdown_link(report_path, link.path)})"
            for link in reproduction_links
        )
    lines.append("")
    rendered = "\n".join(lines)
    forbidden = ("$$", "\\[", "\\]", "\\begin{", "\\end{")
    if any(token in rendered for token in forbidden):
        raise ValueError("novel report renderer produced forbidden display-math markup")
    return rendered


def _pdf_safe(value: object) -> str:
    normalized = unicodedata.normalize("NFKD", str(value))
    return normalized.encode("ascii", "ignore").decode("ascii")


def _vector_rows(row: pd.Series, features: tuple[CandidateFeature, ...]) -> list[list[str]]:
    values = [f"{feature.name}: {_fmt(row[feature.name])} {feature.unit}" for feature in features]
    if len(values) % 2:
        values.append("")
    return [[values[index], values[index + 1]] for index in range(0, len(values), 2)]


def render_novel_report_pdf(
    metadata: NovelReportMetadata,
    candidates: pd.DataFrame,
    literature: Sequence[TaskLiteratureEvidence],
    studies: Sequence[PrimaryExperimentalStudy],
    experiment: ExperimentMetadata,
    *,
    path: Path,
    figure_path: Path,
    reproduction_links: Sequence[ReproductionLink] = (),
) -> None:
    """Render a selectable-text English PDF and reject output beyond five pages."""
    try:
        from reportlab.lib import colors
        from reportlab.lib.enums import TA_CENTER
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.lib.units import mm
        from reportlab.platypus import (
            Image,
            PageBreak,
            Paragraph,
            SimpleDocTemplate,
            Spacer,
            Table,
            TableStyle,
        )
    except ImportError as exc:  # pragma: no cover - base project declares reportlab
        raise RuntimeError("PDF publishing requires reportlab") from exc

    validated = _validated_candidates(candidates, metadata)
    task_records, study_records = _validate_literature(metadata, literature, studies)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="Small", parent=styles["BodyText"], fontSize=7.5, leading=9.3))
    styles.add(
        ParagraphStyle(
            name="Tiny",
            parent=styles["BodyText"],
            fontSize=6.7,
            leading=8.0,
        )
    )
    styles.add(
        ParagraphStyle(
            name="CenteredCaption",
            parent=styles["Small"],
            alignment=TA_CENTER,
        )
    )
    document = SimpleDocTemplate(
        str(path),
        pagesize=A4,
        rightMargin=14 * mm,
        leftMargin=14 * mm,
        topMargin=13 * mm,
        bottomMargin=13 * mm,
        title=_pdf_safe(f"{metadata.title_en}: novel candidate design"),
        author="WaX novel-candidate workflow",
        pageCompression=1,
    )
    body = styles["Small"]
    tiny = styles["Tiny"]
    story: list[object] = [
        Paragraph(escape(_pdf_safe(f"{metadata.title_en}: novel candidate design")), styles["Title"]),
        Paragraph(
            escape(
                _pdf_safe(
                    f"Dataset {metadata.dataset_id}; {metadata.sample_scope} Evidence grade: "
                    f"{metadata.evidence_grade}. All three outputs are untested candidate materials."
                )
            ),
            body,
        ),
        Spacer(1, 2 * mm),
    ]
    decision_data = [["Role", "Candidate", "Prediction interval", "Novelty / risk"]]
    for _, row in validated.iterrows():
        predictions = "; ".join(
            f"{objective.label}: {_prediction_text(row, objective)}"
            for objective in metadata.objectives
        )
        decision_data.append(
            [
                _role_label(str(row["selection_role"]), "en"),
                str(row["candidate_id"]),
                predictions,
                f"dataset={row['dataset_novelty_status']}; literature="
                f"{row['literature_novelty_status']}; {_dataset_novelty_text(row)}; "
                f"{row['risk_note']}",
            ]
        )
    decision_table = Table(
        [[Paragraph(escape(_pdf_safe(cell)), tiny) for cell in row] for row in decision_data],
        colWidths=(25 * mm, 31 * mm, 57 * mm, 53 * mm),
        repeatRows=1,
    )
    decision_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DDEBF7")),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#777777")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 3),
                ("RIGHTPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    story.extend(
        [
            decision_table,
            Spacer(1, 2 * mm),
            Image(str(figure_path), width=148 * mm, height=96 * mm, kind="proportional"),
            Paragraph(
                escape(_pdf_safe(f"Model scope: {metadata.model_scope}")),
                styles["CenteredCaption"],
            ),
            Paragraph(
                escape(
                    "Lifecycle boundary: only a winner passing the pre-registered independent "
                    "experiment may become the best validated material."
                ),
                body,
            ),
            PageBreak(),
        ]
    )

    composition = tuple(feature for feature in metadata.features if feature.role == "composition")
    process = tuple(feature for feature in metadata.features if feature.role == "process")
    for candidate_index, (_, row) in enumerate(validated.iterrows()):
        story.extend(
            [
                Paragraph(
                    escape(
                        _pdf_safe(
                            f"Candidate {candidate_index + 1}: {row['candidate_id']} "
                            f"({_role_label(str(row['selection_role']), 'en')})"
                        )
                    ),
                    styles["Heading1"],
                ),
                Paragraph(
                    escape(
                        _pdf_safe(
                            "; ".join(
                                f"{objective.label}: {_prediction_text(row, objective)}"
                                for objective in metadata.objectives
                            )
                            + ". Surrogate prediction; not a measured property."
                        )
                    ),
                    body,
                ),
                Paragraph("Complete composition vector", styles["Heading2"]),
            ]
        )
        composition_rows = _vector_rows(row, composition) if composition else [["Not applicable", ""]]
        composition_table = Table(
            [[Paragraph(escape(_pdf_safe(cell)), tiny) for cell in table_row] for table_row in composition_rows],
            colWidths=(83 * mm, 83 * mm),
        )
        composition_table.setStyle(
            TableStyle(
                [
                    ("GRID", (0, 0), (-1, -1), 0.2, colors.HexColor("#AAAAAA")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ]
            )
        )
        story.extend([composition_table, Paragraph("Complete process vector", styles["Heading2"])])
        process_rows = _vector_rows(row, process) if process else [["No process fields", ""]]
        process_table = Table(
            [[Paragraph(escape(_pdf_safe(cell)), tiny) for cell in table_row] for table_row in process_rows],
            colWidths=(83 * mm, 83 * mm),
        )
        process_table.setStyle(
            TableStyle(
                [
                    ("GRID", (0, 0), (-1, -1), 0.2, colors.HexColor("#AAAAAA")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ]
            )
        )
        story.extend(
            [
                process_table,
                Spacer(1, 2 * mm),
                Paragraph(
                    escape(
                        _pdf_safe(
                            f"Novelty: dataset={row['dataset_novelty_status']}; "
                            f"literature={row['literature_novelty_status']}; "
                            f"{_dataset_novelty_text(row)}. Search note: "
                            f"{row['novelty_search_note']} Risk: {row['risk_note']}"
                        )
                    ),
                    body,
                ),
            ]
        )
        if candidate_index < len(validated) - 1:
            story.append(PageBreak())

    story.extend([PageBreak(), Paragraph("Mechanism audit and experiment", styles["Heading1"])])
    by_id = {study.study_id: study for study in study_records}
    for record in task_records:
        fingerprint = "; ".join(
            f"{trend.feature_name} {trend.direction} {_fmt(trend.range_low)}-"
            f"{_fmt(trend.range_high)} {trend.unit}"
            for trend in record.fingerprint_trends
        )
        story.append(
            Paragraph(
                escape(
                    _pdf_safe(
                        f"{record.task_id}: verdict={_verdict_label(record.trend_verdict, 'en')}; "
                        f"fingerprint={fingerprint}. Boundary: {record.applicability_boundary}"
                    )
                ),
                body,
            )
        )
        for hypothesis in record.mechanism_hypotheses:
            story.append(
                Paragraph(
                    escape(
                        _pdf_safe(
                            f"Hypothesis: {hypothesis.hypothesis} Mediators: "
                            f"{', '.join(hypothesis.mediators)}. Falsifiers: "
                            f"{'; '.join(hypothesis.falsifiers)}"
                        )
                    ),
                    tiny,
                )
            )
        references = "; ".join(
            f"{by_id[study_id].doi} ({by_id[study_id].year})" for study_id in record.study_ids
        )
        story.append(Paragraph(escape(_pdf_safe(f"Primary experiments: {references}")), tiny))

    experiment_rows = [["Arm", "Independent units", "Technical replicates", "Measurements"]]
    for material_id in [*validated["candidate_id"].astype(str), experiment.anchor_id]:
        experiment_rows.append(
            [
                material_id,
                str(experiment.independent_units),
                str(experiment.technical_replicates),
                ", ".join(experiment.measurements),
            ]
        )
    experiment_table = Table(
        [[Paragraph(escape(_pdf_safe(cell)), tiny) for cell in row] for row in experiment_rows],
        colWidths=(39 * mm, 32 * mm, 34 * mm, 61 * mm),
        repeatRows=1,
    )
    experiment_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2F0D9")),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#777777")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    story.extend(
        [
            Spacer(1, 2 * mm),
            experiment_table,
            Paragraph(
                escape(
                    _pdf_safe(
                        f"Freeze: {', '.join(experiment.frozen_variables)}. Advancement gate: "
                        f"{experiment.advancement_gate} Phase prescreen: {experiment.phase_prescreen}."
                    )
                ),
                tiny,
            ),
            Paragraph(
                escape(
                    "Independent heats or batches are experimental units; technical replicates do "
                    "not replace them. Paired objectives use the same units. Record actual vectors "
                    "and failed specimens."
                ),
                tiny,
            ),
            Paragraph("Limitations: " + escape(_pdf_safe("; ".join(metadata.limitations))), tiny),
        ]
    )
    if reproduction_links:
        story.append(
            Paragraph(
                escape(
                    _pdf_safe(
                        "Reproduction anchors: "
                        + "; ".join(f"{link.label}={link.path}" for link in reproduction_links)
                    )
                ),
                tiny,
            )
        )
    story.append(
        Paragraph(
            "All outputs remain candidate materials. Only an experiment-qualified winner may be "
            "called the best validated material.",
            body,
        )
    )
    document.build(story)
    if document.page > PDF_PAGE_LIMIT:
        path.unlink(missing_ok=True)
        raise ValueError(
            f"novel candidate PDF exceeded the {PDF_PAGE_LIMIT}-page limit ({document.page} pages)"
        )


def _commit(staged: list[tuple[Path, Path]]) -> None:
    committed: list[tuple[Path, Path | None]] = []
    backups: list[Path] = []
    try:
        for temporary, target in staged:
            backup: Path | None = None
            if target.exists():
                backup = _temporary_target(target)
                try:
                    os.replace(target, backup)
                except Exception:
                    backup.unlink(missing_ok=True)
                    raise
                backups.append(backup)
            committed.append((target, backup))
            os.replace(temporary, target)
    except Exception as error:
        restore_errors: list[Exception] = []
        for target, backup in reversed(committed):
            try:
                if backup is None:
                    target.unlink(missing_ok=True)
                else:
                    os.replace(backup, target)
            except Exception as restore_error:  # pragma: no cover - filesystem failure
                restore_errors.append(restore_error)
        for temporary, _ in staged:
            temporary.unlink(missing_ok=True)
        for backup in backups:
            backup.unlink(missing_ok=True)
        if restore_errors:
            raise RuntimeError("report commit failed and previous files could not be restored") from error
        raise
    for backup in backups:
        backup.unlink(missing_ok=True)


def build_novel_candidate_report(
    output_dir: str | Path,
    metadata: NovelReportMetadata,
    candidates: pd.DataFrame,
    literature: Sequence[TaskLiteratureEvidence],
    studies: Sequence[PrimaryExperimentalStudy],
    experiment: ExperimentMetadata,
    *,
    supporting_figures: Sequence[SupportingFigure] = (),
    reproduction_links: Sequence[ReproductionLink] = (),
) -> NovelReportPaths:
    """Atomically publish EN Markdown/PDF, ZH Markdown, and one 600-dpi PNG.

    Candidate ordering, predictions, literature verdicts, and advancement rules are accepted as
    inputs and never recalculated.  Missing bounded web novelty evidence is reported as not audited.
    """
    destination = Path(output_dir)
    final_paths = _report_paths(destination, metadata)
    validated = _validated_candidates(candidates, metadata)
    task_records, study_records = _validate_literature(metadata, literature, studies)
    figures = _validate_supporting_figures(supporting_figures)

    temporary_figure = _temporary_target(final_paths.figure_png)
    temporary_en_md = _temporary_target(final_paths.english_markdown)
    temporary_pdf = _temporary_target(final_paths.english_pdf)
    temporary_zh_md = _temporary_target(final_paths.chinese_markdown)
    staged = [
        (temporary_figure, final_paths.figure_png),
        (temporary_en_md, final_paths.english_markdown),
        (temporary_pdf, final_paths.english_pdf),
        (temporary_zh_md, final_paths.chinese_markdown),
    ]
    try:
        _plot_candidates(temporary_figure, metadata, validated)
        temporary_en_md.write_text(
            render_novel_report_markdown(
                metadata,
                validated,
                task_records,
                study_records,
                experiment,
                language="en",
                report_path=final_paths.english_markdown,
                figure_path=final_paths.figure_png,
                supporting_figures=figures,
                reproduction_links=reproduction_links,
            ),
            encoding="utf-8",
            newline="\n",
        )
        render_novel_report_pdf(
            metadata,
            validated,
            task_records,
            study_records,
            experiment,
            path=temporary_pdf,
            figure_path=temporary_figure,
            reproduction_links=reproduction_links,
        )
        temporary_zh_md.write_text(
            render_novel_report_markdown(
                metadata,
                validated,
                task_records,
                study_records,
                experiment,
                language="zh",
                report_path=final_paths.chinese_markdown,
                figure_path=final_paths.figure_png,
                supporting_figures=figures,
                reproduction_links=reproduction_links,
            ),
            encoding="utf-8",
            newline="\n",
        )
        _commit(staged)
    except Exception:
        for temporary, _ in staged:
            temporary.unlink(missing_ok=True)
        raise
    return final_paths
