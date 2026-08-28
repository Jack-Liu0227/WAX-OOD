"""Advisor-ready task reports rebuilt from retained evidence and current configuration."""

from __future__ import annotations

import os
import re
import tempfile
import unicodedata
from dataclasses import dataclass
from html import escape
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from .benchmarks import summarize_benchmark
from .config import AnalysisConfig, DatasetSpec, TaskSpec
from .data import load_dataset, resolve_treatment_rule
from .evidence import build_evidence_summary
from .extensions import build_experiment_candidates
from .local_regions import build_local_regions
from .performance_levels import stable_top_count

Language = Literal["en", "zh"]
MAX_DECISION_ROWS = 5
PDF_MAX_PAGE_COUNT = 10
COMPOSITION_DISPLAY_ZERO_TOLERANCE = 1e-6
LOCAL_STATUS_ORDER = (
    "wax_causal_candidate",
    "causal_response_only",
    "direction_conflict",
    "source_validation_unavailable",
    "weak_source_support",
)

_INPUT_FILES = {
    "candidate_trace": "candidate_trace.csv",
    "wax_summary": "wax_persistence_summary.csv",
    "response_summary": "causal_effect_summary.csv",
    "response_curve": "dose_response_summary.csv",
}
_REQUIRED_COLUMNS = {
    "candidate_trace": {
        "task_id",
        "feature_name",
        "role",
        "selection_source",
        "selection_repeat",
        "selection_score",
    },
    "wax_summary": {
        "task_id",
        "feature_name",
        "hps",
        "threshold_appearances",
        "threshold_count",
        "stable_wax_candidate",
        "status",
        "distribution_direction",
        "direction_consistency",
        "consensus_iou",
        "candidate_range_low",
        "candidate_range_high",
        "median_wax_contribution_pct",
    },
    "response_summary": {
        "task_id",
        "feature_name",
        "role",
        "n",
        "treatment_type",
        "support_low",
        "support_high",
        "identified_grid_points",
        "median_direction_stability",
        "median_source_stability",
        "status",
        "source_validation",
        "adjustment_columns",
    },
    "response_curve": {
        "task_id",
        "feature_name",
        "grid_value",
        "baseline_value",
        "effect_from_baseline",
        "effect_ci_low",
        "effect_ci_high",
        "response_status",
        "source_validation",
        "direction_stability",
        "source_direction_stability",
        "support_n",
        "source_n",
    },
}
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


@dataclass(frozen=True)
class DerivedReportTables:
    """Tables deterministically recoverable from the four retained CSV files."""

    candidate_trace: pd.DataFrame
    wax_summary: pd.DataFrame
    response_summary: pd.DataFrame
    response_curve: pd.DataFrame
    local_design_regions: pd.DataFrame
    candidate_benchmark: pd.DataFrame
    evidence_summary: pd.DataFrame
    experiment_candidates: pd.DataFrame


@dataclass(frozen=True)
class DecisionRow:
    feature_name: str
    status: str
    response_direction: str
    proposed_value_low: float
    proposed_value_high: float
    model_baseline_value: float
    treatment_type: str
    effect_change: float
    minimum_support_n: int
    source_direction_stability: float
    evidence_grade: str
    allowed_wording: str


@dataclass(frozen=True)
class BenchmarkRow:
    selection_source: str
    selections: int
    supported_responses: int
    supported_regions: int
    response_identification_rate: float
    region_identification_rate: float


@dataclass(frozen=True)
class SelectorSummary:
    selection_source: str
    selection_records: int
    unique_features: int
    feature_names: tuple[str, ...]


@dataclass(frozen=True)
class SelectorFeatureRow:
    selection_source: str
    feature_name: str
    role: str
    score: float


@dataclass(frozen=True)
class RandomRepeatRow:
    repeat: int
    role_features: tuple[tuple[str, tuple[str, ...]], ...]


@dataclass(frozen=True)
class WaxFeatureRow:
    feature_name: str
    role: str
    threshold_appearances: int
    threshold_count: int
    hps: float
    direction: str
    range_low: float
    range_high: float
    contribution_pct: float
    direction_consistency: float
    interval_iou: float


@dataclass(frozen=True)
class ThresholdCountRow:
    fraction: float
    high_performance_n: int
    reference_n: int


@dataclass(frozen=True)
class ResponseSegmentRow:
    feature_name: str
    segment_label: str
    selection_sources: str
    response_direction: str
    range_low: float
    range_high: float
    effect_change: float
    minimum_support_n: int
    minimum_source_n: float
    source_direction_stability: float
    status: str


@dataclass(frozen=True)
class ValidationPlan:
    feature_name: str | None
    value_low: float
    value_mid: float
    value_high: float
    model_baseline_value: float
    model_baseline_in_domain: bool
    rationale: str


@dataclass(frozen=True)
class TreatmentMetadata:
    feature_name: str
    role: str
    treatment_type: str
    replacement_strategy: str
    reference_component: str | None
    positive_only: bool
    threshold: float
    adjustment_strategy: str
    adjustment_columns: tuple[str, ...]


@dataclass(frozen=True)
class ReproductionLink:
    label: str
    target: str


@dataclass(frozen=True)
class ReportPayload:
    """Language-neutral facts shared by both Markdown reports and the PDF."""

    analysis_name: str
    dataset_id: str
    task_id: str
    task_label: str
    target_column: str
    objective: str
    dataset_path: str
    sample_id_column: str
    source_column: str | None
    task_sample_count: int | None
    source_count: int | None
    threshold_counts: tuple[ThresholdCountRow, ...]
    response_model_n_min: int | None
    response_model_n_max: int | None
    decision_status: str
    decision_rows: tuple[DecisionRow, ...]
    benchmark_rows: tuple[BenchmarkRow, ...]
    selector_summaries: tuple[SelectorSummary, ...]
    selector_feature_rows: tuple[SelectorFeatureRow, ...]
    random_repeat_rows: tuple[RandomRepeatRow, ...]
    wax_feature_rows: tuple[WaxFeatureRow, ...]
    response_segment_rows: tuple[ResponseSegmentRow, ...]
    validation_plan: ValidationPlan
    validation_treatment: TreatmentMetadata | None
    stable_wax_features: int
    supported_responses: int
    supported_feature_names: tuple[str, ...]
    presence_response_count: int
    strong_regions: int
    local_segment_count: int
    local_feature_count: int
    local_status_counts: tuple[tuple[str, int], ...]
    source_validation_unavailable: int
    source_validation_status: str
    source_gate_applied: bool
    adjustment_feature_count: int
    evidence_counts: tuple[tuple[str, int], ...]
    moderate_reason_counts: tuple[tuple[str, int], ...]
    thresholds: tuple[float, ...]
    rank_limit: int
    minimum_hps: float
    minimum_direction_consistency: float
    minimum_interval_iou: float
    highood_quantile: float
    minimum_range_support: int
    discovery_bootstrap_replicates: int
    folds: int
    seeds: tuple[int, ...]
    spline_knots: int
    ridge_alphas: tuple[float, ...]
    grid_points: int
    bootstrap_replicates: int
    minimum_local_support: int
    minimum_source_support: int
    minimum_direction_stability: float
    support_quantiles: tuple[float, float]
    random_baseline_repeats: int
    figure_paths: tuple[Path, Path, Path, Path]
    figure_links: tuple[str, str, str, str]
    reproduction_links: tuple[ReproductionLink, ...]


@dataclass(frozen=True)
class PublishResult:
    generated: tuple[Path, ...]
    pruned: tuple[Path, ...]
    tasks: tuple[str, ...]


def _read_validated_table(path: Path, name: str, task_id: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"required report input is missing: {path}")
    table = pd.read_csv(path)
    missing = sorted(_REQUIRED_COLUMNS[name] - set(table.columns))
    if missing:
        raise ValueError(f"{path} is missing required columns: {', '.join(missing)}")
    observed = set(table["task_id"].dropna().astype(str))
    if not table.empty and observed != {task_id}:
        raise ValueError(
            f"{path} must contain exactly task_id={task_id!r}; observed {sorted(observed)!r}"
        )
    return table


def _normalise_boolean(series: pd.Series, *, source: str) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.astype(bool)
    normalized = series.astype(str).str.strip().str.lower()
    valid = normalized.isin({"true", "false"})
    if not bool(valid.all()):
        invalid = sorted(set(series.loc[~valid].astype(str)))
        raise ValueError(f"{source} contains invalid boolean values: {invalid!r}")
    return normalized.eq("true")


def derive_report_tables(
    task_dir: Path,
    task_id: str,
    *,
    minimum_source_stability: float,
    objective: str = "maximize",
) -> DerivedReportTables:
    """Rebuild all report-only tables from the four retained task CSV files."""
    loaded = {
        name: _read_validated_table(task_dir / filename, name, task_id)
        for name, filename in _INPUT_FILES.items()
    }
    wax_summary = loaded["wax_summary"].copy()
    wax_summary["stable_wax_candidate"] = _normalise_boolean(
        wax_summary["stable_wax_candidate"],
        source=str(task_dir / _INPUT_FILES["wax_summary"]),
    )
    response_curve = loaded["response_curve"]
    report_curve = response_curve.loc[
        ~response_curve["feature_name"].astype(str).str.endswith("__presence")
    ].copy()
    regions = build_local_regions(
        report_curve,
        wax_summary,
        loaded["candidate_trace"],
        minimum_source_stability=minimum_source_stability,
        objective=objective,
    )
    benchmark = summarize_benchmark(loaded["candidate_trace"], loaded["response_summary"], regions)
    evidence = build_evidence_summary(wax_summary, loaded["response_summary"], regions)
    experiments = build_experiment_candidates(regions, evidence)
    return DerivedReportTables(
        candidate_trace=loaded["candidate_trace"],
        wax_summary=wax_summary,
        response_summary=loaded["response_summary"],
        response_curve=response_curve,
        local_design_regions=regions,
        candidate_benchmark=benchmark,
        evidence_summary=evidence,
        experiment_candidates=experiments,
    )


def _figure_paths(
    config: AnalysisConfig, dataset: DatasetSpec, task: TaskSpec
) -> tuple[tuple[Path, Path, Path, Path], tuple[str, str, str, str]]:
    figure_dir = config.output_root / dataset.dataset_id / "figures" / task.task_id
    suffixes = (
        "candidate_benchmark",
        "response_segment_panorama",
        "local_design_regions",
        "wax_fingerprint",
    )
    paths = tuple(figure_dir / f"figure_{task.task_id}_{suffix}.png" for suffix in suffixes)
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"required report figure is missing: {path}")
        with path.open("rb") as handle:
            if handle.read(len(_PNG_SIGNATURE)) != _PNG_SIGNATURE:
                raise ValueError(f"required report figure is not a PNG: {path}")
    links = tuple(f"figures/{task.task_id}/{path.name}" for path in paths)
    return paths, links  # type: ignore[return-value]


def _safe_float(value: object) -> float:
    numeric = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    return float(numeric) if pd.notna(numeric) else float("nan")


def _display_treatment_value(value: object, treatment_type: str) -> float:
    numeric = _safe_float(value)
    if (
        treatment_type == "composition_substitution"
        and pd.notna(numeric)
        and -COMPOSITION_DISPLAY_ZERO_TOLERANCE <= numeric < 0
    ):
        return 0.0
    return numeric


def _effect_change_within_interval(
    feature_curve: pd.DataFrame,
    *,
    feature_name: str,
    interval_low: float,
    interval_high: float,
    response_low: float,
    response_high: float,
) -> float:
    """Interpolate endpoint effects for the reported WaX-overlap interval."""
    endpoints = np.asarray([interval_low, interval_high, response_low, response_high], dtype=float)
    if not bool(np.isfinite(endpoints).all()) or interval_low > interval_high:
        raise ValueError(f"invalid report interval for feature {feature_name!r}")

    points = pd.DataFrame(
        {
            "grid_value": pd.to_numeric(feature_curve["grid_value"], errors="coerce"),
            "effect_from_baseline": pd.to_numeric(
                feature_curve["effect_from_baseline"], errors="coerce"
            ),
        }
    )
    finite = np.isfinite(points["grid_value"]) & np.isfinite(points["effect_from_baseline"])
    points = points.loc[
        finite & points["grid_value"].between(response_low, response_high)
    ]
    points = (
        points.groupby("grid_value", as_index=False, sort=True)["effect_from_baseline"]
        .mean()
        .sort_values("grid_value", kind="stable")
    )
    if points.empty:
        raise ValueError(
            f"cannot derive report endpoint effects for feature {feature_name!r}: "
            "the modeled response segment has no finite curve points"
        )

    grid = points["grid_value"].to_numpy(dtype=float)
    effects = points["effect_from_baseline"].to_numpy(dtype=float)
    domain_low = float(grid[0])
    domain_high = float(grid[-1])
    tolerance = max(abs(domain_low), abs(domain_high), 1.0) * 1e-10
    if interval_low < domain_low - tolerance or interval_high > domain_high + tolerance:
        raise ValueError(
            f"reported interval for feature {feature_name!r} lies outside its modeled "
            f"response segment [{domain_low}, {domain_high}]"
        )
    clipped_low = min(max(interval_low, domain_low), domain_high)
    clipped_high = min(max(interval_high, domain_low), domain_high)
    effect_low = float(np.interp(clipped_low, grid, effects))
    effect_high = float(np.interp(clipped_high, grid, effects))
    return effect_high - effect_low


def _decision_rows(
    experiments: pd.DataFrame,
    response_curve: pd.DataFrame,
    response_summary: pd.DataFrame,
) -> tuple[DecisionRow, ...]:
    if experiments.empty:
        return ()
    rows: list[DecisionRow] = []
    for row in experiments.head(MAX_DECISION_ROWS).itertuples(index=False):
        feature_summary = response_summary.loc[
            response_summary["feature_name"].astype(str).eq(str(row.feature_name))
        ]
        treatment_type = (
            str(feature_summary["treatment_type"].iloc[0])
            if not feature_summary.empty
            else "unknown"
        )
        feature_curve = response_curve.loc[
            response_curve["feature_name"].astype(str).eq(str(row.feature_name))
        ]
        baseline = (
            _safe_float(feature_curve["baseline_value"].iloc[0])
            if not feature_curve.empty
            else float("nan")
        )
        proposed_value_low = _safe_float(row.proposed_value_low)
        proposed_value_high = _safe_float(row.proposed_value_high)
        effect_change = _effect_change_within_interval(
            feature_curve,
            feature_name=str(row.feature_name),
            interval_low=proposed_value_low,
            interval_high=proposed_value_high,
            response_low=_safe_float(row.response_range_low),
            response_high=_safe_float(row.response_range_high),
        )
        rows.append(
            DecisionRow(
                feature_name=str(row.feature_name),
                status=str(row.status),
                response_direction=str(row.response_direction),
                proposed_value_low=_display_treatment_value(proposed_value_low, treatment_type),
                proposed_value_high=_display_treatment_value(
                    proposed_value_high, treatment_type
                ),
                model_baseline_value=_display_treatment_value(baseline, treatment_type),
                treatment_type=treatment_type,
                effect_change=effect_change,
                minimum_support_n=int(row.minimum_support_n),
                source_direction_stability=_safe_float(row.source_direction_stability),
                evidence_grade=str(row.evidence_grade),
                allowed_wording=str(row.allowed_wording),
            )
        )
    return tuple(rows)


def _benchmark_rows(benchmark: pd.DataFrame) -> tuple[BenchmarkRow, ...]:
    if benchmark.empty:
        return ()
    rows: list[BenchmarkRow] = []
    for row in benchmark.sort_values("selection_source", kind="stable").itertuples(index=False):
        rows.append(
            BenchmarkRow(
                selection_source=str(row.selection_source),
                selections=int(row.selections),
                supported_responses=int(row.supported_responses),
                supported_regions=int(row.supported_regions),
                response_identification_rate=_safe_float(row.response_identification_rate),
                region_identification_rate=_safe_float(row.region_identification_rate),
            )
        )
    return tuple(rows)


def _selector_summaries(trace: pd.DataFrame) -> tuple[SelectorSummary, ...]:
    summaries: list[SelectorSummary] = []
    for source, group in trace.groupby("selection_source", sort=True):
        feature_names = tuple(dict.fromkeys(group["feature_name"].astype(str)))
        summaries.append(
            SelectorSummary(
                selection_source=str(source),
                selection_records=len(group),
                unique_features=len(feature_names),
                feature_names=feature_names,
            )
        )
    return tuple(summaries)


def _selector_feature_rows(trace: pd.DataFrame) -> tuple[SelectorFeatureRow, ...]:
    """Return the exact non-random selector records in deterministic report order."""
    selected = trace.loc[~trace["selection_source"].astype(str).eq("random")].copy()
    if selected.empty:
        return ()
    source_order = pd.Categorical(
        selected["selection_source"], categories=["wax", "ml_importance"], ordered=True
    )
    selected = selected.assign(_source_order=source_order).sort_values(
        ["_source_order", "selection_score", "feature_name"],
        ascending=[True, False, True],
        kind="stable",
    )
    return tuple(
        SelectorFeatureRow(
            selection_source=str(row.selection_source),
            feature_name=str(row.feature_name),
            role=str(row.role),
            score=_safe_float(row.selection_score),
        )
        for row in selected.itertuples(index=False)
    )


def _random_repeat_rows(trace: pd.DataFrame) -> tuple[RandomRepeatRow, ...]:
    random = trace.loc[trace["selection_source"].astype(str).eq("random")].copy()
    if random.empty:
        return ()
    rows: list[RandomRepeatRow] = []
    for repeat, group in random.groupby("selection_repeat", sort=True):
        role_features = tuple(
            (
                str(role),
                tuple(role_group["feature_name"].astype(str).sort_values(kind="stable")),
            )
            for role, role_group in group.groupby("role", sort=True)
        )
        rows.append(RandomRepeatRow(repeat=int(repeat) + 1, role_features=role_features))
    return tuple(rows)


def _wax_feature_rows(
    wax_summary: pd.DataFrame, response_summary: pd.DataFrame
) -> tuple[WaxFeatureRow, ...]:
    stable = wax_summary.loc[wax_summary["stable_wax_candidate"]].sort_values(
        ["hps", "median_wax_contribution_pct", "feature_name"],
        ascending=[False, False, True],
        kind="stable",
    )
    rows: list[WaxFeatureRow] = []
    for row in stable.itertuples(index=False):
        feature_summary = response_summary.loc[
            response_summary["feature_name"].astype(str).eq(str(row.feature_name))
        ]
        treatment_type = (
            str(feature_summary["treatment_type"].iloc[0])
            if not feature_summary.empty
            else "unknown"
        )
        rows.append(
            WaxFeatureRow(
                feature_name=str(row.feature_name),
                role=(
                    str(getattr(row, "role"))
                    if hasattr(row, "role")
                    else (
                        str(feature_summary["role"].iloc[0])
                        if not feature_summary.empty and "role" in feature_summary
                        else "unknown"
                    )
                ),
                threshold_appearances=int(row.threshold_appearances),
                threshold_count=int(row.threshold_count),
                hps=_safe_float(row.hps),
                direction=str(row.distribution_direction),
                range_low=_display_treatment_value(row.candidate_range_low, treatment_type),
                range_high=_display_treatment_value(row.candidate_range_high, treatment_type),
                contribution_pct=_safe_float(row.median_wax_contribution_pct),
                direction_consistency=_safe_float(row.direction_consistency),
                interval_iou=_safe_float(row.consensus_iou),
            )
        )
    return tuple(rows)


def _dataset_report_scope(
    dataset: DatasetSpec,
    task: TaskSpec,
    thresholds: tuple[float, ...],
) -> tuple[int | None, int | None, tuple[ThresholdCountRow, ...]]:
    """Read task-level counts without inferring them from treatment-specific fitted rows."""
    if not dataset.path.is_file():
        return None, None, ()
    frame = load_dataset(dataset)
    target = pd.to_numeric(frame[task.target_column], errors="coerce")
    valid = frame.loc[target.notna()]
    sample_count = len(valid)
    if sample_count < 1:
        return 0, 0 if dataset.source_column else None, ()
    source_count = (
        int(valid["__source_id__"].nunique()) if dataset.source_column is not None else None
    )
    threshold_counts = tuple(
        ThresholdCountRow(
            fraction=threshold,
            high_performance_n=stable_top_count(sample_count, threshold),
            reference_n=sample_count - stable_top_count(sample_count, threshold),
        )
        for threshold in thresholds
    )
    return sample_count, source_count, threshold_counts


def _response_segment_rows(
    regions: pd.DataFrame,
    response_summary: pd.DataFrame,
) -> tuple[ResponseSegmentRow, ...]:
    if regions.empty or "response_range_low" not in regions:
        return ()
    plotted = regions.loc[regions["response_range_low"].notna()].copy()
    if plotted.empty:
        return ()
    plotted = plotted.sort_values(
        ["feature_name", "response_range_low", "response_range_high"], kind="stable"
    )
    treatment_types = (
        response_summary.drop_duplicates("feature_name")
        .set_index("feature_name")["treatment_type"]
        .astype(str)
        .to_dict()
    )
    counters: dict[str, int] = {}
    rows: list[ResponseSegmentRow] = []
    for row in plotted.itertuples(index=False):
        feature = str(row.feature_name)
        counters[feature] = counters.get(feature, 0) + 1
        treatment_type = treatment_types.get(feature, "unknown")
        rows.append(
            ResponseSegmentRow(
                feature_name=feature,
                segment_label=f"S{counters[feature]}",
                selection_sources=str(row.selection_sources),
                response_direction=str(row.response_direction),
                range_low=_display_treatment_value(row.response_range_low, treatment_type),
                range_high=_display_treatment_value(row.response_range_high, treatment_type),
                effect_change=_safe_float(row.effect_change),
                minimum_support_n=int(row.minimum_support_n),
                minimum_source_n=_safe_float(row.minimum_source_n),
                source_direction_stability=_safe_float(row.source_direction_stability),
                status=str(row.status),
            )
        )
    return tuple(rows)


def _validation_plan(
    decision_rows: tuple[DecisionRow, ...],
    tables: DerivedReportTables,
) -> ValidationPlan:
    if decision_rows:
        row = decision_rows[0]
        low, high, baseline = (
            row.proposed_value_low,
            row.proposed_value_high,
            row.model_baseline_value,
        )
        treatment_type = row.treatment_type
        rationale = row.status
        feature = row.feature_name
    else:
        non_presence = tables.response_summary.loc[
            ~tables.response_summary["feature_name"].astype(str).str.endswith("__presence")
        ]
        supported = non_presence.loc[non_presence["status"].eq("supported")]
        selected = supported if not supported.empty else non_presence
        if selected.empty:
            feature = None
            low = high = baseline = float("nan")
            treatment_type = "unknown"
            rationale = "no_estimable_treatment"
        else:
            summary_row = selected.iloc[0]
            feature = str(summary_row["feature_name"])
            treatment_type = str(summary_row["treatment_type"])
            feature_curve = tables.response_curve.loc[
                tables.response_curve["feature_name"].astype(str).eq(feature)
            ].sort_values("grid_value", kind="stable")
            low = _safe_float(summary_row.get("support_low", feature_curve["grid_value"].min()))
            high = _safe_float(summary_row.get("support_high", feature_curve["grid_value"].max()))
            baseline = (
                _safe_float(feature_curve["baseline_value"].iloc[0])
                if not feature_curve.empty
                else float("nan")
            )
            rationale = "no_supported_intervention_region"
    low = _display_treatment_value(low, treatment_type)
    high = _display_treatment_value(high, treatment_type)
    baseline = _display_treatment_value(baseline, treatment_type)
    midpoint = (low + high) / 2 if pd.notna(low) and pd.notna(high) else float("nan")
    baseline_in_domain = bool(
        pd.notna(baseline)
        and pd.notna(low)
        and pd.notna(high)
        and min(low, high) <= baseline <= max(low, high)
    )
    return ValidationPlan(
        feature_name=feature,
        value_low=low,
        value_mid=midpoint,
        value_high=high,
        model_baseline_value=baseline,
        model_baseline_in_domain=baseline_in_domain,
        rationale=rationale,
    )


def _validation_treatment(
    dataset: DatasetSpec,
    plan: ValidationPlan,
    tables: DerivedReportTables,
) -> TreatmentMetadata | None:
    if plan.feature_name is None:
        return None
    feature = plan.feature_name
    trace_match = tables.candidate_trace.loc[
        tables.candidate_trace["feature_name"].astype(str).eq(feature)
    ]
    summary_match = tables.response_summary.loc[
        tables.response_summary["feature_name"].astype(str).eq(feature)
    ]
    if not trace_match.empty:
        role = str(trace_match["role"].iloc[0])
    elif not summary_match.empty:
        role = str(summary_match["role"].iloc[0])
    else:
        return None
    rule = resolve_treatment_rule(dataset, feature, role)
    if not summary_match.empty:
        fitted_type = str(summary_match["treatment_type"].iloc[0])
        if fitted_type != rule.type:
            raise ValueError(
                f"treatment type mismatch for {feature!r}: config={rule.type!r}, "
                f"response_summary={fitted_type!r}"
            )
    return TreatmentMetadata(
        feature_name=feature,
        role=role,
        treatment_type=rule.type,
        replacement_strategy=rule.replacement_strategy,
        reference_component=rule.reference_component,
        positive_only=rule.positive_only,
        threshold=rule.threshold,
        adjustment_strategy=rule.adjustment_strategy,
        adjustment_columns=rule.adjustment_columns,
    )


def _response_model_n_bounds(response_summary: pd.DataFrame) -> tuple[int | None, int | None]:
    values = pd.to_numeric(response_summary["n"], errors="coerce").dropna()
    if values.empty:
        return None, None
    return int(values.min()), int(values.max())


def _source_validation_scope(response_summary: pd.DataFrame) -> tuple[str, bool]:
    statuses = set(response_summary["source_validation"].dropna().astype(str))
    if not statuses:
        return "not_estimable", False
    if statuses == {"available"}:
        return "available", True
    if statuses == {"unavailable"}:
        return "unavailable", False
    return "mixed", "available" in statuses


def _relative_target(report_root: Path, target: Path) -> str:
    return os.path.relpath(target, start=report_root).replace(os.sep, "/")


def _reproduction_links(
    config: AnalysisConfig, dataset: DatasetSpec, task: TaskSpec
) -> tuple[ReproductionLink, ...]:
    report_root = config.output_root / dataset.dataset_id
    task_root = report_root / "source_data" / task.task_id
    model_root = config.model_root or config.project_root / "models" / "wax_causal_discovery"
    targets = [
        ("Candidate trace", task_root / _INPUT_FILES["candidate_trace"]),
        ("WaX persistence summary", task_root / _INPUT_FILES["wax_summary"]),
        ("Causal-effect summary", task_root / _INPUT_FILES["response_summary"]),
        ("Dose-response summary", task_root / _INPUT_FILES["response_curve"]),
        ("Resolved run configuration", config.output_root / "resolved_config.yaml"),
        ("Run manifest and hashes", config.output_root / "manifest.json"),
        (
            "Workflow implementation",
            config.project_root / "src" / "wax_causal_discovery" / "workflow.py",
        ),
        (
            "Plotting implementation",
            config.project_root / "src" / "wax_causal_discovery" / "plotting.py",
        ),
        (
            "Report derivation and renderer",
            config.project_root / "src" / "wax_causal_discovery" / "reporting.py",
        ),
        ("Task replay bundle", model_root / task.task_id / "replay_v1.joblib"),
    ]
    return tuple(
        ReproductionLink(label=label, target=_relative_target(report_root, path))
        for label, path in targets
    )


def _adjustment_feature_count(response_summary: pd.DataFrame) -> int:
    names: set[str] = set()
    for value in response_summary["adjustment_columns"].dropna().astype(str):
        names.update(name.strip() for name in value.split(",") if name.strip())
    return len(names)


def _moderate_reason_counts(evidence_summary: pd.DataFrame) -> tuple[tuple[str, int], ...]:
    """Separate scientifically different routes into the moderate evidence tier."""
    counts = {
        "source_validation_unavailable": 0,
        "supported_without_wax_overlap": 0,
        "weak_source_support": 0,
        "other": 0,
    }
    moderate = evidence_summary.loc[
        evidence_summary["evidence_grade"].eq("moderate_observational_candidate")
    ]
    for row in moderate.itertuples(index=False):
        source_validation = str(getattr(row, "source_validation", ""))
        region_statuses = set(str(getattr(row, "region_status", "")).split(","))
        if source_validation != "available" or "source_validation_unavailable" in region_statuses:
            reason = "source_validation_unavailable"
        elif "weak_source_support" in region_statuses:
            reason = "weak_source_support"
        elif getattr(row, "response_status", "") == "supported":
            reason = "supported_without_wax_overlap"
        else:
            reason = "other"
        counts[reason] += 1
    return tuple((name, count) for name, count in counts.items() if count)


def build_report_payload(
    config: AnalysisConfig, dataset: DatasetSpec, task: TaskSpec
) -> ReportPayload:
    """Validate minimal inputs and assemble one task's report facts."""
    task_dir = config.output_root / dataset.dataset_id / "source_data" / task.task_id
    tables = derive_report_tables(
        task_dir,
        task.task_id,
        minimum_source_stability=config.estimator.minimum_direction_stability,
        objective=task.objective,
    )
    figure_paths, figure_links = _figure_paths(config, dataset, task)
    regions = tables.local_design_regions
    strong = (
        regions.loc[regions["status"].eq("wax_causal_candidate")] if not regions.empty else regions
    )
    if not strong.empty:
        validation_by_feature = (
            tables.response_summary.loc[:, ["feature_name", "source_validation"]]
            .drop_duplicates("feature_name")
            .set_index("feature_name")["source_validation"]
        )
        invalid_strong = strong.loc[
            ~strong["feature_name"].map(validation_by_feature).eq("available")
        ]
        if not invalid_strong.empty:
            names = sorted(set(invalid_strong["feature_name"].astype(str)))
            raise ValueError(
                "strong observational regions require available source validation: "
                + ", ".join(names)
            )
    strong_regions = len(strong)
    source_unavailable = (
        int(regions["status"].eq("source_validation_unavailable").sum()) if not regions.empty else 0
    )
    plotted_regions = (
        regions.loc[regions["response_range_low"].notna()] if not regions.empty else regions
    )
    local_counts = (
        plotted_regions["status"].value_counts()
        if not plotted_regions.empty
        else pd.Series(dtype="int64")
    )
    local_status_counts = tuple(
        (name, int(local_counts[name])) for name in LOCAL_STATUS_ORDER if name in local_counts
    )
    evidence_counts = tuple(
        (str(name), int(count))
        for name, count in tables.evidence_summary["evidence_grade"]
        .value_counts()
        .sort_index()
        .items()
    )
    decision_rows = _decision_rows(
        tables.experiment_candidates,
        tables.response_curve,
        tables.response_summary,
    )
    non_presence_summary = tables.response_summary.loc[
        ~tables.response_summary["feature_name"].astype(str).str.endswith("__presence")
    ]
    supported_names = tuple(
        dict.fromkeys(
            non_presence_summary.loc[
                non_presence_summary["status"].eq("supported"), "feature_name"
            ].astype(str)
        )
    )
    plan = _validation_plan(decision_rows, tables)
    model_n_min, model_n_max = _response_model_n_bounds(tables.response_summary)
    source_validation_status, source_gate_applied = _source_validation_scope(
        tables.response_summary
    )
    task_sample_count, source_count, threshold_counts = _dataset_report_scope(
        dataset, task, config.discovery.thresholds
    )
    return ReportPayload(
        analysis_name=config.analysis_name,
        dataset_id=dataset.dataset_id,
        task_id=task.task_id,
        task_label=task.label or task.task_id,
        target_column=task.target_column,
        objective=task.objective,
        dataset_path=_relative_target(
            config.output_root / dataset.dataset_id, dataset.path
        ),
        sample_id_column=dataset.sample_id_column,
        source_column=dataset.source_column,
        task_sample_count=task_sample_count,
        source_count=source_count,
        threshold_counts=threshold_counts,
        response_model_n_min=model_n_min,
        response_model_n_max=model_n_max,
        decision_status=(
            "prioritized_intervention_regions"
            if strong_regions > 0
            else "no_supported_intervention_region"
        ),
        decision_rows=decision_rows,
        benchmark_rows=_benchmark_rows(tables.candidate_benchmark),
        selector_summaries=_selector_summaries(tables.candidate_trace),
        selector_feature_rows=_selector_feature_rows(tables.candidate_trace),
        random_repeat_rows=_random_repeat_rows(tables.candidate_trace),
        wax_feature_rows=_wax_feature_rows(tables.wax_summary, tables.response_summary),
        response_segment_rows=_response_segment_rows(
            tables.local_design_regions, tables.response_summary
        ),
        validation_plan=plan,
        validation_treatment=_validation_treatment(dataset, plan, tables),
        stable_wax_features=int(tables.wax_summary["stable_wax_candidate"].sum()),
        supported_responses=int(tables.response_summary["status"].eq("supported").sum()),
        supported_feature_names=supported_names,
        presence_response_count=int(
            (
                tables.response_summary["status"].eq("supported")
                & tables.response_summary["feature_name"].astype(str).str.endswith("__presence")
            ).sum()
        ),
        strong_regions=strong_regions,
        local_segment_count=len(plotted_regions),
        local_feature_count=(
            int(plotted_regions["feature_name"].nunique()) if not plotted_regions.empty else 0
        ),
        local_status_counts=local_status_counts,
        source_validation_unavailable=source_unavailable,
        source_validation_status=source_validation_status,
        source_gate_applied=source_gate_applied,
        adjustment_feature_count=_adjustment_feature_count(tables.response_summary),
        evidence_counts=evidence_counts,
        moderate_reason_counts=_moderate_reason_counts(tables.evidence_summary),
        thresholds=config.discovery.thresholds,
        rank_limit=config.discovery.rank_limit,
        minimum_hps=config.discovery.minimum_hps,
        minimum_direction_consistency=config.discovery.minimum_direction_consistency,
        minimum_interval_iou=config.discovery.minimum_interval_iou,
        highood_quantile=config.discovery.highood_quantile,
        minimum_range_support=config.discovery.minimum_range_support,
        discovery_bootstrap_replicates=config.discovery.bootstrap_replicates,
        folds=config.estimator.folds,
        seeds=config.estimator.seeds,
        spline_knots=config.estimator.spline_knots,
        ridge_alphas=config.estimator.ridge_alphas,
        grid_points=config.estimator.grid_points,
        bootstrap_replicates=config.estimator.bootstrap_replicates,
        minimum_local_support=config.estimator.minimum_local_support,
        minimum_source_support=config.estimator.minimum_source_support,
        minimum_direction_stability=config.estimator.minimum_direction_stability,
        support_quantiles=config.estimator.support_quantiles,
        random_baseline_repeats=config.random_baseline_repeats,
        figure_paths=figure_paths,
        figure_links=figure_links,
        reproduction_links=_reproduction_links(config, dataset, task),
    )


def _fmt(value: float, *, digits: int = 3) -> str:
    if pd.isna(value):
        return "NA"
    return f"{value:.{digits}g}"


def _pct(value: float) -> str:
    if pd.isna(value):
        return "NA"
    return f"{100.0 * value:.1f}%"


def _md(value: object) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def _decision_text(payload: ReportPayload, language: Language) -> str:
    if language == "en":
        if payload.decision_status == "prioritized_intervention_regions":
            return (
                f"Prioritize experimental validation of {payload.strong_regions} WaX-aligned "
                "observational intervention region(s). These are candidates, not causal proof."
            )
        return (
            "No supported intervention region was identified. Do not convert the distribution "
            "fingerprint into a design recommendation; collect targeted validation data first."
        )
    if payload.decision_status == "prioritized_intervention_regions":
        return (
            f"优先实验验证 {payload.strong_regions} 个与 WaX 方向一致的观察性干预区间。"
            "这些区间仅为候选，不构成因果证明。"
        )
    return "未识别到受支持的干预区间。不得把分布指纹直接写成设计建议，应先补充定向验证数据。"


def _status_zh(value: str) -> str:
    return {
        "wax_causal_candidate": "WaX 对齐的观察性候选",
        "causal_response_only": "仅受支持建模响应",
        "source_validation_unavailable": "缺少来源验证",
        "weak_source_support": "来源支持较弱",
        "direction_conflict": "方向冲突",
        "strong_observational_candidate": "强观察性候选",
        "moderate_observational_candidate": "中等观察性候选",
        "distribution_discovery_only": "仅分布发现",
        "unsupported_or_conflicting": "不支持或冲突",
        "insufficient_or_conflicting": "证据不足或冲突",
    }.get(value, value)


def _status_en(value: str) -> str:
    return {
        "wax_causal_candidate": "WaX-aligned",
        "causal_response_only": "response-only",
        "direction_conflict": "direction conflict",
        "source_validation_unavailable": "source validation unavailable",
        "weak_source_support": "weak source support",
    }.get(value, value.replace("_", " "))


def _moderate_reason_text(payload: ReportPayload, language: Language) -> str:
    counts = dict(payload.moderate_reason_counts)
    if not counts:
        return ""
    if language == "en":
        parts: list[str] = []
        if count := counts.get("source_validation_unavailable", 0):
            parts.append(f"{count} lack source validation")
        if count := counts.get("supported_without_wax_overlap", 0):
            parts.append(
                f"{count} retain source-validated supported responses but have no WaX overlap"
            )
        if count := counts.get("weak_source_support", 0):
            parts.append(f"{count} overlap WaX but miss the source-stability threshold")
        if count := counts.get("other", 0):
            parts.append(f"{count} have another explicitly retained limitation")
        return "Moderate-grade reasons are kept distinct: " + "; ".join(parts) + "."

    parts = []
    if count := counts.get("source_validation_unavailable", 0):
        parts.append(f"{count} 个缺少来源验证")
    if count := counts.get("supported_without_wax_overlap", 0):
        parts.append(f"{count} 个已有来源验证和受支持响应、但没有 WaX 重叠")
    if count := counts.get("weak_source_support", 0):
        parts.append(f"{count} 个与 WaX 重叠、但未达到来源稳定性阈值")
    if count := counts.get("other", 0):
        parts.append(f"{count} 个保留了其他明确限制")
    return "中等证据的原因分开报告：" + "；".join(parts) + "。"


def _local_index_decision_text(payload: ReportPayload, language: Language) -> str:
    if payload.decision_rows:
        row = payload.decision_rows[0]
        if language == "en":
            return (
                f"For the first validation row, `{row.feature_name}` has a segment classified as "
                f"{row.response_direction}, spanning {_fmt(row.proposed_value_low)} to "
                f"{_fmt(row.proposed_value_high)}, relative to baseline "
                f"{_fmt(row.model_baseline_value)}, with minimum local support "
                f"{row.minimum_support_n} and source-direction stability "
                f"{_fmt(row.source_direction_stability)}."
            )
        return (
            f"首个验证行 `{row.feature_name}` 的 {row.response_direction} 片段为 "
            f"{_fmt(row.proposed_value_low)}–{_fmt(row.proposed_value_high)}，基线为 "
            f"{_fmt(row.model_baseline_value)}，最小局部支持样本数为 {row.minimum_support_n}，"
            f"来源方向稳定性为 {_fmt(row.source_direction_stability)}。"
        )
    if payload.local_segment_count:
        return (
            "No segment met the WaX-aligned decision criteria; the populated index is a negative "
            "WaX-alignment result, not an empty response result."
            if language == "en"
            else "没有片段达到 WaX 对齐决策标准；该非空索引是 WaX 对齐的负结果，而不是空响应结果。"
        )
    return (
        "No supported directional segment was identified; the empty index is the publishable "
        "negative result."
        if language == "en"
        else "没有识别到受支持的定向片段；空索引本身就是可发表的负结果。"
    )


def _decision_table(payload: ReportPayload, language: Language) -> list[str]:
    if not payload.decision_rows:
        return [
            "No validation interval met the report's candidate criteria."
            if language == "en"
            else "没有验证区间达到本报告的候选标准。"
        ]
    if language == "en":
        lines = [
            "| Feature | Proposed interval and baseline | Modeled segment | Evidence | Next action |",
            "|---|---:|---|---|---|",
        ]
        for row in payload.decision_rows:
            lines.append(
                "| "
                + " | ".join(
                    [
                        _md(row.feature_name),
                        f"{_fmt(row.proposed_value_low)}–{_fmt(row.proposed_value_high)}; "
                        f"model baseline {_fmt(row.model_baseline_value)}",
                        f"{_md(row.response_direction)}; change {_fmt(row.effect_change)}; "
                        f"minimum support {row.minimum_support_n}",
                        f"{_md(row.evidence_grade)} ({_md(row.status)})",
                        "Controlled validation",
                    ]
                )
                + " |"
            )
        return lines
    lines = [
        "| 特征 | 建议验证区间与基线 | 建模响应片段 | 证据等级 | 下一步 |",
        "|---|---:|---|---|---|",
    ]
    for row in payload.decision_rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    _md(row.feature_name),
                    f"{_fmt(row.proposed_value_low)}–{_fmt(row.proposed_value_high)}；"
                    f"模型基线 {_fmt(row.model_baseline_value)}",
                    f"{_md(row.response_direction)}；变化 {_fmt(row.effect_change)}；"
                    f"最小支持样本 {row.minimum_support_n}",
                    f"{_status_zh(row.evidence_grade)}（{_status_zh(row.status)}）",
                    "实施对照验证",
                ]
            )
            + " |"
        )
    return lines


def _benchmark_table(payload: ReportPayload, language: Language) -> list[str]:
    if not payload.benchmark_rows:
        return ["Benchmark unavailable." if language == "en" else "候选基准不可用。"]
    if language == "en":
        lines = [
            "| Selector | Selections | Supported responses | Supported regions | Response rate | Region rate |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    else:
        lines = [
            "| 候选选择器 | 选择次数 | 受支持响应 | 受支持区间 | 响应识别率 | 区间识别率 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    for row in payload.benchmark_rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    _md(row.selection_source),
                    str(row.selections),
                    str(row.supported_responses),
                    str(row.supported_regions),
                    _pct(row.response_identification_rate),
                    _pct(row.region_identification_rate),
                ]
            )
            + " |"
        )
    return lines


def _short_feature_list(names: tuple[str, ...], *, limit: int = 6) -> str:
    if not names:
        return "none"
    shown = ", ".join(f"`{name}`" for name in names[:limit])
    remainder = len(names) - limit
    return f"{shown} (plus {remainder} more)" if remainder > 0 else shown


def _selector_details(payload: ReportPayload, language: Language) -> str:
    if not payload.selector_summaries:
        return (
            "No selector records were available."
            if language == "en"
            else "没有可用的候选选择记录。"
        )
    parts: list[str] = []
    for row in payload.selector_summaries:
        features = _short_feature_list(row.feature_names)
        if language == "en":
            parts.append(
                f"`{row.selection_source}` contributed {row.selection_records} selection records "
                f"covering {row.unique_features} unique features: {features}"
            )
        else:
            parts.append(
                f"`{row.selection_source}` 产生 {row.selection_records} 条选择记录，覆盖 "
                f"{row.unique_features} 个唯一特征：{features}"
            )
    separator = "; " if language == "en" else "；"
    return separator.join(parts) + ("." if language == "en" else "。")


def _benchmark_details(payload: ReportPayload, language: Language) -> str:
    if not payload.benchmark_rows:
        return "No benchmark row was estimable." if language == "en" else "没有可估计的基准行。"
    parts: list[str] = []
    for row in payload.benchmark_rows:
        if language == "en":
            parts.append(
                f"{row.selection_source}: {_pct(row.region_identification_rate)} region rate from "
                f"{row.selections} records"
            )
        else:
            parts.append(
                f"{row.selection_source}：基于 {row.selections} 条记录的区间识别率为 "
                f"{_pct(row.region_identification_rate)}"
            )
    return ("; ".join(parts) + ".") if language == "en" else ("；".join(parts) + "。")


def _wax_details(payload: ReportPayload, language: Language) -> str:
    if not payload.wax_feature_rows:
        return (
            "No feature met the configured cross-threshold WaX stability rule."
            if language == "en"
            else "没有特征满足配置的跨阈值 WaX 稳定性规则。"
        )
    parts: list[str] = []
    for row in payload.wax_feature_rows[:3]:
        if language == "en":
            parts.append(
                f"`{row.feature_name}` shifted {row.direction} over "
                f"{_fmt(row.range_low)}–{_fmt(row.range_high)}, with HPS {_fmt(row.hps)}, "
                f"direction consistency {_fmt(row.direction_consistency)}, interval IoU "
                f"{_fmt(row.interval_iou)}, and median transport share "
                f"{_fmt(row.contribution_pct)}%"
            )
        else:
            parts.append(
                f"`{row.feature_name}` 在 {_fmt(row.range_low)}–{_fmt(row.range_high)} 区间呈 "
                f"{row.direction} 方向偏移，HPS 为 {_fmt(row.hps)}，方向一致性为 "
                f"{_fmt(row.direction_consistency)}，区间交并比为 {_fmt(row.interval_iou)}，"
                f"中位传输贡献占比为 {_fmt(row.contribution_pct)}%"
            )
    return ("; ".join(parts) + ".") if language == "en" else ("；".join(parts) + "。")


def _model_n_text(payload: ReportPayload, language: Language) -> str:
    low, high = payload.response_model_n_min, payload.response_model_n_max
    if low is None or high is None:
        return (
            "No response model was estimable from the retained summaries; no task-level sample "
            "count is inferred."
            if language == "en"
            else "没有可估计的响应模型；本报告不会据此推断任务层面的样本总数。"
        )
    if low == high:
        return (
            f"The model-specific fitted summaries report n={low}; this is an estimand-specific "
            "analysis count, not a claimed task-level sample count."
            if language == "en"
            else f"各模型汇总报告的特定估计量样本数为 n={low}；它不是任务层面的样本总数。"
        )
    return (
        f"Model-specific fitted summaries report n={low}–{high}; variation reflects treatment "
        "masks or estimands, so the upper value is not presented as the task sample count."
        if language == "en"
        else f"不同模型汇总报告 n={low}–{high}；差异来自处理掩码或估计量，不能把上限称为任务样本数。"
    )


def _source_gate_text(payload: ReportPayload, language: Language) -> str:
    if payload.source_validation_status == "available":
        return (
            f"Source validation is available: the minimum-source gate was applied at "
            f"{payload.minimum_source_support} sources for the strong observational tier."
            if language == "en"
            else f"来源验证可用，因此最小来源门槛已应用，要求至少 {payload.minimum_source_support} 个来源；"
            "只有通过该门槛的行才能进入强观察性候选层。"
        )
    if payload.source_validation_status == "mixed":
        return (
            f"Source validation is mixed. The minimum-source gate of "
            f"{payload.minimum_source_support} sources was applied only to available rows; unavailable "
            "rows were not gated and cannot enter the strong observational tier."
            if language == "en"
            else f"来源验证状态混合：最小来源门槛 {payload.minimum_source_support} 只应用于来源可验证的行；"
            "不可验证的行未应用该门槛，也不能进入强观察性候选层。"
        )
    if payload.source_validation_status == "unavailable":
        return (
            "Source validation is unavailable, so the minimum-source gate was not applied; "
            "these rows cannot enter the strong observational tier."
            if language == "en"
            else "来源验证不可用，因此最小来源门槛未应用；这些行不能进入强观察性候选层。"
        )
    return (
        "No response model was estimable, so the minimum-source gate was not applied and no row "
        "can enter the strong observational tier."
        if language == "en"
        else "没有可估计的响应模型，因此最小来源门槛未应用，也没有行能进入强观察性候选层。"
    )


def _treatment_action_text(payload: ReportPayload, language: Language) -> str:
    metadata = payload.validation_treatment
    if metadata is None:
        return "" if language == "en" else ""
    feature = f"`{metadata.feature_name}`"
    if metadata.treatment_type == "composition_substitution":
        if metadata.replacement_strategy == "reference_component":
            reference = f"`{metadata.reference_component}`"
            return (
                f"Implement {feature} as a composition substitution: replace the configured "
                f"reference component {reference} while preserving the modeled pair total and "
                "composition closure; do not hold every other composition fixed."
                if language == "en"
                else f"把 {feature} 作为成分替代实施：增加该成分时替代配置的参考组分 {reference}，"
                "保持建模成分对总量和成分闭合，而不是固定其余全部成分。"
            )
        return (
            f"Implement {feature} as a composition substitution: offset its increase by reducing "
            "the active remainder components proportionally, preserving composition closure rather "
            "than holding all components fixed."
            if language == "en"
            else f"把 {feature} 作为成分替代实施：增加该成分时按比例减少其余活跃成分，保持成分闭合，"
            "而不是固定其余全部成分。"
        )
    if metadata.treatment_type == "zero_inflated":
        return (
            f"Test only executable positive-dose levels for {feature}; the absent-versus-present "
            "contrast is a separate estimand. Keep prespecified adjustment conditions stable where "
            "physically feasible."
            if language == "en"
            else f"对 {feature} 只测试可执行的正剂量水平；有无处理属于另一个估计量。"
            "在物理可行时保持预先指定的调整条件稳定。"
        )
    return (
        "Keep prespecified adjustment conditions stable where physically feasible, without "
        "claiming that every correlated control can be fixed."
        if language == "en"
        else "在物理可行时保持预先指定的调整条件稳定，但不声称所有相关控制量都能固定。"
    )


def _validation_text(payload: ReportPayload, language: Language) -> str:
    plan = payload.validation_plan
    if plan.feature_name is None:
        if language == "en":
            return (
                "No response model was estimable, so no treatment level is recommended. First collect "
                "a minimal auditable panel with treatment values spanning feasible support, the target, "
                "sample identities, and at least three independent source or batch labels; then rerun "
                "the configured model before proposing a dose interval."
            )
        return (
            "没有可估计的响应模型，因此不推荐任何处理水平。应先采集一组最小且可审计的数据，覆盖可行"
            "处理范围，并记录目标、样本身份以及至少三个独立来源或批次；随后重新运行配置模型，得到支持"
            "证据后再提出剂量区间。"
        )
    if language == "en":
        treatment_type = (
            payload.validation_treatment.treatment_type
            if payload.validation_treatment is not None
            else "single-treatment"
        )
        reason = (
            "confirm the leading aligned region"
            if payload.decision_status == "prioritized_intervention_regions"
            else "resolve the highest-priority evidence gap without promoting it to a recommendation"
        )
        source_step = (
            "block allocation by the recorded source groups"
            if payload.source_validation_status == "available"
            else "record at least three independent source or batch groups so source stability becomes estimable"
        )
        baseline_note = (
            f"The value {_fmt(plan.model_baseline_value)} is the model reference only, not a proposed "
            "experimental level."
            if not plan.model_baseline_in_domain
            else f"The model reference is {_fmt(plan.model_baseline_value)}; include it experimentally "
            "only when it is physically executable, because reference status alone does not make it a "
            "required treatment level."
        )
        return (
            f"Run one controlled `{treatment_type}` panel for `{plan.feature_name}` to {reason}. Test "
            f"the executable low, middle, and high values {_fmt(plan.value_low)}, "
            f"{_fmt(plan.value_mid)}, and {_fmt(plan.value_high)}; all three come from the candidate or "
            f"observed support. {baseline_note} {_treatment_action_text(payload, language)} Also "
            f"{source_step}. Pre-specify `{payload.target_column}` as the primary endpoint, randomize "
            "run order, replicate each level, and reserve a confirmatory batch. The decision changes only "
            "if the ordered contrast agrees with the modeled direction and its interval excludes a null "
            "or practically negligible effect."
        )
    reason = (
        "确认当前首位对齐区间"
        if payload.decision_status == "prioritized_intervention_regions"
        else "解决最优先证据缺口，且不把它提前写成推荐"
    )
    source_step = (
        "按已有来源组分块分配"
        if payload.source_validation_status == "available"
        else "记录至少三个独立来源或批次，使来源稳定性可以估计"
    )
    treatment_type = (
        payload.validation_treatment.treatment_type
        if payload.validation_treatment is not None
        else "single-treatment"
    )
    baseline_note = (
        f"{_fmt(plan.model_baseline_value)} 仅是模型参考值，不是建议的实验水平。"
        if not plan.model_baseline_in_domain
        else f"模型参考值为 {_fmt(plan.model_baseline_value)}；只有物理可执行时才把它纳入实验，"
        "参考值身份本身并不要求设置该水平。"
    )
    return (
        f"只安排一项针对 `{plan.feature_name}` 的 `{treatment_type}` 对照验证，以{reason}。实验低、中、"
        "高水平分别为 "
        f"{_fmt(plan.value_low)}、{_fmt(plan.value_mid)} 和 {_fmt(plan.value_high)}，三者均来自候选区间或"
        f"观测支持范围。{baseline_note}{_treatment_action_text(payload, language)}同时{source_step}。"
        f"预先指定 `{payload.target_column}` 为主要终点，随机化实验顺序，每个水平设置重复，并保留"
        "独立确认批次。只有当有序对比与建模方向一致，且区间排除无效或实践上可忽略的效应时，"
        "才更新当前决策。"
    )


def _reproduction_anchor_lines(payload: ReportPayload) -> list[str]:
    return [f"- [{link.label}]({link.target})" for link in payload.reproduction_links]


def _render_concise_report_markdown_legacy(
    payload: ReportPayload, *, language: Language
) -> str:
    """Render one concise Markdown report without display mathematics."""
    benchmark_link, panorama_link, regions_link, fingerprint_link = payload.figure_links
    evidence = ", ".join(f"{name}: {count}" for name, count in payload.evidence_counts) or "none"
    if language == "en":
        decision_heading = (
            "Priority validation candidates"
            if payload.decision_status == "prioritized_intervention_regions"
            else "Evidence gaps (not a design recommendation)"
        )
        lines = [
            f"# {payload.task_label}: core results",
            "",
            f"> Dataset `{payload.dataset_id}`; target `{payload.target_column}`; "
            f"objective `{payload.objective}`. {_model_n_text(payload, language)} "
            "Observational report: WaX is a distribution screen, modeled "
            "responses depend on the stated adjustment and support rules, and no row is an "
            "experimentally validated causal effect.",
            "",
            "## Decision",
            "",
            f"**{_decision_text(payload, language)}**",
            "",
            "| Stable WaX features | Supported responses | Strong aligned regions | "
            "WaX-overlap regions lacking source validation |",
            "|---:|---:|---:|---:|",
            f"| {payload.stable_wax_features} | {payload.supported_responses} | "
            f"{payload.strong_regions} | {payload.source_validation_unavailable} |",
            "",
            f"The evidence inventory contains {evidence}. A supported response is a cross-fitted, "
            "locally supported modeled response; a strong aligned region additionally overlaps a "
            "stable WaX range in the compatible direction. Neither status establishes experimental "
            f"causality or a global optimum. {_moderate_reason_text(payload, language)}",
            "",
            f"## {decision_heading}",
            "",
            *_decision_table(payload, language),
            "",
            "At most five rows are kept in implementation order. Intervals join adjacent supported "
            "grid points; interior values were not necessarily tested. Change uses linear interpolation "
            "on the retained curve grid to compare the reported WaX-overlap endpoints, while curve "
            "effect is baseline-relative.",
            "",
            "## Method and evidence ladder",
            "",
            f"WaX persistence was evaluated at performance thresholds "
            f"{', '.join(_fmt(value, digits=2) for value in payload.thresholds)}. HPS counts threshold "
            "appearances relative to the configured threshold count; direction and interval overlap "
            "must also pass their stability rules. Candidate-response models used "
            f"{payload.folds}-fold cross-fitting, seeds {', '.join(map(str, payload.seeds))}, "
            f"{payload.grid_points} grid points, and {payload.bootstrap_replicates} bootstrap replicates. "
            f"Local support required at least {payload.minimum_local_support} samples, with "
            f"direction stability at least "
            f"{_fmt(payload.minimum_direction_stability)} inside the "
            f"{_fmt(payload.support_quantiles[0])}–{_fmt(payload.support_quantiles[1])} support quantiles. "
            f"The retained response specifications name {payload.adjustment_feature_count} distinct "
            "adjustment features across candidate models.",
            "",
            _source_gate_text(payload, language),
            "",
            "The evidence ladder is deliberately one-way. WaX supplies descriptive high-performance "
            "distribution shifts. ML importance and matched Random provide predictive-screening "
            "comparators. Cross-fitted curves provide modeled responses under adjustment assumptions. "
            f"Only {payload.strong_regions} region(s) reached the observational WaX-aligned candidate "
            "stage, and zero reached experimentally validated causality. A lower rung cannot inherit "
            "the wording of a higher rung.",
            "",
            "## Core views",
            "",
            "### 1. Candidate-selection benchmark",
            "",
            *_benchmark_table(payload, language),
            "",
            f"![Candidate-selection benchmark]({benchmark_link})",
            "",
            f"{_benchmark_details(payload, language)} Rates use selection records; repeated "
            "matched-Random draws may recur and are not unique-feature fractions. "
            f"{_selector_details(payload, language)} This is screening efficiency, not causal accuracy.",
            "",
            "### 2. Response-segment panorama",
            "",
            f"![Response-segment panorama]({panorama_link})",
            "",
            f"The panorama covers retained non-presence curves; supported features are "
            f"{_short_feature_list(payload.supported_feature_names)}. Its "
            f"{payload.presence_response_count} supported presence contrast(s) are separate binary "
            "estimands. Zero means no modeled change from baseline; points, bootstrap bands, and pale "
            "spans show the grid, uncertainty, and contiguous support. Unstable or unsupported points "
            "block extrapolation.",
            "",
            "### 3. Local response-segment index",
            "",
            f"![Local response-segment index]({regions_link})",
            "",
            f"The index contains {payload.local_segment_count} segment(s) across "
            f"{payload.local_feature_count} feature(s); status counts are "
            + (
                ", ".join(
                    f"{_status_en(name)}: {count}" for name, count in payload.local_status_counts
                )
                if payload.local_status_counts
                else "none"
            )
            + ". Within each feature, S labels increase with treatment; they are not ranks, and native "
            "scales are not comparable. Blue is the full modeled-response span. Green, red, orange, "
            "and purple mark only the WaX-overlap subrange: aligned, conflicting, source-unvalidated, "
            "or weak-source. WaX-only features remain in the fingerprint. This index is derived "
            "navigation, not independent evidence.",
            "",
            _local_index_decision_text(payload, language),
            "",
            "### 4. WaX distribution fingerprint",
            "",
            f"![WaX fingerprint]({fingerprint_link})",
            "",
            f"{_wax_details(payload, language)} HPS and direction consistency measure persistence "
            "across thresholds; median WaX contribution is a transport share, not improvement, physical "
            "contribution, or causality. Shift direction and consensus range describe distribution "
            "movement, not an optimum. Response alignment is required for the strongest observational tier.",
            "",
            "## What the evidence supports",
            "",
            "Together, the four views support only the decision-table grade, not transportability to "
            "new families, batches, or routes. Source grouping is "
            f"{payload.source_validation_status}. Control imputation and nuisance models are fitted only "
            "on each training fold; the unsupervised treatment spline basis is fitted once on the full "
            "task treatment support before cross-fitting. Unmeasured confounding, composition closure, "
            "correlated processing, edge sparsity, model form, and multiple comparisons remain. Joint, "
            "Pareto, diagnostic, and legacy figures are outside this core set.",
            "",
            "## Next controlled validation",
            "",
            _validation_text(payload, language),
            "",
            "## Reproduction anchors",
            "",
            "The four CSVs are the retained numerical core; benchmark, region, evidence, and "
            "experiment-candidate views are rebuilt from them. The resolved configuration, manifest, "
            "code, and replay bundle identify the exact run and allow no-fit replay of the same task.",
            "",
            *_reproduction_anchor_lines(payload),
            "",
        ]
    else:
        decision_heading = (
            "优先验证候选"
            if payload.decision_status == "prioritized_intervention_regions"
            else "证据缺口（不构成设计建议）"
        )
        lines = [
            f"# {payload.task_label}：核心结果",
            "",
            f"> 数据集 `{payload.dataset_id}`；目标 `{payload.target_column}`；优化方向 "
            f"`{payload.objective}`。{_model_n_text(payload, language)}报告解释本次运行的"
            "观察性证据：WaX 是分布筛选，建模响应依赖既定调整集和支持规则，任何一行都不代表已由实验"
            "验证的因果效应。",
            "",
            "## 决策结论",
            "",
            f"**{_decision_text(payload, language)}**",
            "",
            "| 稳定 WaX 特征 | 受支持响应 | 强对齐区间 | 缺少来源验证的 WaX 重叠区间 |",
            "|---:|---:|---:|---:|",
            f"| {payload.stable_wax_features} | {payload.supported_responses} | "
            f"{payload.strong_regions} | {payload.source_validation_unavailable} |",
            "",
            "证据等级计数为："
            + (
                "，".join(f"{_status_zh(name)}：{count}" for name, count in payload.evidence_counts)
                or "无"
            )
            + "。受支持响应表示交叉拟合后在局部支持范围内可识别的建模响应；强对齐区间还要求该"
            "响应与稳定 WaX 区间方向一致并发生重叠。两者都不能替代实验因果性，也不能推出全局最优值。"
            f"{_moderate_reason_text(payload, language)}",
            "",
            f"## {decision_heading}",
            "",
            *_decision_table(payload, language),
            "",
            "决策表最多五行，并保持实现代码给出的证据顺序。表中区间由方向一致的相邻支持网格点合并"
            "得到，并不意味着区间内每个值都经过物理实验。变化量在保留的曲线网格上做线性插值，"
            "比较报告中的 WaX 重叠区间端点，而曲线效应始终相对于表中基线。",
            "",
            "## 方法与证据阶梯",
            "",
            f"WaX 稳定性使用 {', '.join(_fmt(value, digits=2) for value in payload.thresholds)} 性能阈值。"
            "HPS 表示特征出现阈值数占配置阈值总数的比例，同时还要通过方向一致性和区间重叠规则。"
            f"候选响应模型采用 {payload.folds} 折交叉拟合，随机种子为 "
            f"{', '.join(map(str, payload.seeds))}，每条曲线使用 {payload.grid_points} 个网格点和 "
            f"{payload.bootstrap_replicates} 次自助重采样。局部支持至少需要 "
            f"{payload.minimum_local_support} 个样本，方向稳定性"
            f"阈值为 {_fmt(payload.minimum_direction_stability)}，支持分位范围为 "
            f"{_fmt(payload.support_quantiles[0])}–{_fmt(payload.support_quantiles[1])}。保留的响应规格在各"
            f"候选模型中共列出 {payload.adjustment_feature_count} 个不同调整特征。",
            "",
            _source_gate_text(payload, language),
            "",
            "交叉拟合把每个样本的响应残差和处理残差都交给未见过该样本的折内模型产生；当来源标识可用"
            "时，同一来源不会被拆到训练折和评估折两边。随后只在观测支持范围内拟合平滑处理响应，并用"
            "多随机种子和自助重采样检查方向是否稳定。这个过程降低同样本拟合造成的乐观偏差，但仍依赖"
            "调整变量充分、处理编码正确以及不同来源之间可比较等假设。",
            "",
            "证据阶梯只能逐级加强，不能倒推。WaX 给出高性能样本相对参考分布的描述性偏移；机器学习"
            "重要性和角色匹配随机基线只比较预测筛选；交叉拟合曲线是在调整假设下的建模响应；只有 WaX "
            f"方向和响应区间一致的 {payload.strong_regions} 个区间进入强观察性候选层；进入实验验证因果层"
            "的数量为零。",
            "",
            "## 四个核心视图",
            "",
            "### 1. 候选选择基准",
            "",
            *_benchmark_table(payload, language),
            "",
            f"![候选选择基准]({benchmark_link})",
            "",
            f"{_benchmark_details(payload, language)} 柱高以选择记录为分母，因此角色匹配随机方法的重复"
            "抽样可以多次计入，不能把柱高误读为唯一特征的比例。"
            f"{_selector_details(payload, language)} 本图只比较筛选效率；识别到受支持区间不等于因果准确率。",
            "",
            f"随机基线重复 {payload.random_baseline_repeats} 次并匹配特征角色；机器学习按折外误差变化"
            "排序。两种柱的分母不同，须连同记录数和特征身份阅读。",
            "",
            "### 2. 响应片段全景图",
            "",
            f"![响应片段全景图]({panorama_link})",
            "",
            f"全景图覆盖保留的非存在性处理曲线。受支持的特征为 "
            f"{_short_feature_list(payload.supported_feature_names)}；另有 "
            f"{payload.presence_response_count} 个受支持的存在性对比，它们估计有或无处理的差异，不能当作"
            "正剂量区间。水平零线表示相对基线没有建模变化；点和不确定性带来自保留网格与自助重采样"
            "结果；浅灰跨度合并方向兼容的相邻支持点。灰色、不稳定或超出支持范围的点，正是反对向外"
            "推断的证据。",
            "",
            "纵轴是相对任务基线的调整后效应，不是原始目标预测。置信带跨零时不能只凭均值定方向；"
            "局部样本数与来源稳定性共同限制片段边界，该边界不是自然相界或工艺容差。",
            "",
            "### 3. 局部响应片段索引",
            "",
            f"![局部响应片段索引]({regions_link})",
            "",
            f"该索引包含 {payload.local_segment_count} 个片段、涉及 {payload.local_feature_count} 个特征；"
            "状态计数为"
            + (
                "，".join(
                    f"{_status_zh(name)}：{count}" for name, count in payload.local_status_counts
                )
                if payload.local_status_counts
                else "无"
            )
            + "。每个特征内的 S1、S2 等标签按处理值从低到高编号，不是证据排名；各子图保留原始横轴"
            "尺度，线长不可跨特征比较。蓝色表示完整建模响应范围；"
            "证据色只覆盖与 WaX 区间实际重叠的部分：绿为对齐、红为冲突、橙为缺少来源验证、紫为"
            "来源支持较弱。只有 WaX 而没有响应片段的特征仍见于指纹图。本图用于快速定位，不构成独立证据。",
            "",
            _local_index_decision_text(payload, language),
            "",
            "### 4. WaX 分布指纹",
            "",
            f"![WaX 分布指纹]({fingerprint_link})",
            "",
            f"{_wax_details(payload, language)} HPS 和方向一致性描述特征在多个高性能阈值下是否反复出现；"
            "中位 WaX 贡献是向高性能分布传输的份额，不是目标性能增量、物理贡献或因果归因。类似地，"
            "高或低的偏移方向以及共识区间只描述分布移动的位置，并非自动得到的最优设定。只有该方向"
            "与响应全景图相符时，特征才能进入最强观察性证据层。",
            "",
            "## 证据支持范围",
            "",
            "综合四个视图，只能按决策表中的等级安排优先验证，不能推出结果可迁移到新材料或系统、来源"
            "批次或加工路线。当前来源分组验证状态为 "
            f"`{payload.source_validation_status}`。控制变量插补和干扰模型只在每个训练折内拟合；不使用"
            "目标信息的处理样条基底则在交叉拟合前，基于完整任务的处理支持范围拟合一次。"
            "剩余威胁包括未测混杂、成分闭合约束、相关加工变量、区间边缘支持稀疏、模型形式依赖以及"
            "多候选比较。本核心报告有意排除联合响应、Pareto、诊断和旧版图，因为它们不属于本次核心"
            "决策集合。",
            "",
            "方向冲突、来源验证缺失和仅分布发现都会限制候选升级；只有方向、不确定性和来源稳定性"
            "同时过关才可称强观察性候选，仍不等于机制确认或可跨任务迁移。",
            "",
            "## 下一项对照验证",
            "",
            _validation_text(payload, language),
            "",
            "## 复现锚点",
            "",
            "四个 CSV 是保留的数值核心；候选基准、区间、证据和实验候选视图均由它们重新派生。解析后"
            "配置、清单、相关代码和任务回放包共同标识本次运行，并支持对同一任务执行不重新拟合的回放。",
            "复现时应先用清单核对四表、上游输入、代码和回放包的哈希，再读取解析后配置中的任务顺序、"
            "阈值、随机种子和支持参数；随后运行任务回放并重新发布报告。若配置、处理网格、样本身份或"
            "特征顺序发生变化，现有回放包不再适用，必须重新拟合并生成新的清单。归档目录和同名旧报告"
            "不能替代当前运行锚点。",
            "",
            *_reproduction_anchor_lines(payload),
            "",
        ]
    rendered = "\n".join(lines)
    forbidden = ("$$", "\\[", "\\]", "\\begin{", "\\end{")
    if any(token in rendered for token in forbidden):
        raise ValueError("report renderer produced forbidden display-math markup")
    return rendered


def _threshold_count_table(payload: ReportPayload, language: Language) -> list[str]:
    if not payload.threshold_counts:
        return [
            "Task-level threshold counts are unavailable because the configured source dataset "
            "was not present during report-only rendering."
            if language == "en"
            else "仅渲染报告时未找到配置的数据集，因此无法给出任务层面的阈值样本数。"
        ]
    if language == "en":
        lines = [
            "| High-performance cutoff | High-performance samples | Reference samples |",
            "|---:|---:|---:|",
        ]
    else:
        lines = [
            "| 高性能阈值 | 高性能样本数 | 参考样本数 |",
            "|---:|---:|---:|",
        ]
    lines.extend(
        f"| Top {100 * row.fraction:.0f}% | {row.high_performance_n} | {row.reference_n} |"
        for row in payload.threshold_counts
    )
    return lines


def _selector_feature_table(
    payload: ReportPayload, source: str, language: Language
) -> list[str]:
    rows = [row for row in payload.selector_feature_rows if row.selection_source == source]
    if not rows:
        return [
            f"No `{source}` feature was retained."
            if language == "en"
            else f"没有保留 `{source}` 特征。"
        ]
    score_label = "HPS used for selection" if source == "wax" else "Permutation importance"
    if language == "en":
        lines = [
            f"| Rank | Feature | Role | {score_label} |",
            "|---:|---|---|---:|",
        ]
    else:
        score_label_zh = "用于选择的 HPS" if source == "wax" else "置换重要性"
        lines = [
            f"| 排名 | 特征 | 角色 | {score_label_zh} |",
            "|---:|---|---|---:|",
        ]
    lines.extend(
        f"| {index} | `{_md(row.feature_name)}` | {_md(row.role)} | {_fmt(row.score)} |"
        for index, row in enumerate(rows, start=1)
    )
    return lines


def _random_repeat_table(payload: ReportPayload, language: Language) -> list[str]:
    if not payload.random_repeat_rows:
        return [
            "No matched-Random record was retained."
            if language == "en"
            else "没有保留角色匹配的 Random 记录。"
        ]
    roles = tuple(
        dict.fromkeys(
            role
            for row in payload.random_repeat_rows
            for role, _features in row.role_features
        )
    )
    heading = "Repeat" if language == "en" else "重复"
    lines = [
        "| " + " | ".join([heading, *roles]) + " |",
        "|" + "|".join(["---:", *("---" for _ in roles)]) + "|",
    ]
    for row in payload.random_repeat_rows:
        by_role = dict(row.role_features)
        cells = [", ".join(by_role.get(role, ())) or "none" for role in roles]
        lines.append("| " + " | ".join([str(row.repeat), *map(_md, cells)]) + " |")
    return lines


def _wax_feature_table(payload: ReportPayload, language: Language) -> list[str]:
    if not payload.wax_feature_rows:
        return [
            "No feature passed the configured cross-threshold WaX stability gates."
            if language == "en"
            else "没有特征通过配置的跨阈值 WaX 稳定性门槛。"
        ]
    if language == "en":
        lines = [
            "| Rank | Feature | Role | HPS | Contribution | Consensus interval | Shift | IoU |",
            "|---:|---|---|---:|---:|---:|---|---:|",
        ]
    else:
        lines = [
            "| 排名 | 特征 | 角色 | HPS | 迁移贡献 | 共识区间 | 偏移方向 | IoU |",
            "|---:|---|---|---:|---:|---:|---|---:|",
        ]
    for index, row in enumerate(payload.wax_feature_rows, start=1):
        interval = (
            f"{_fmt(row.range_low)} (point mass)"
            if np.isclose(row.range_low, row.range_high)
            else f"{_fmt(row.range_low)}-{_fmt(row.range_high)}"
        )
        lines.append(
            "| "
            + " | ".join(
                [
                    str(index),
                    f"`{_md(row.feature_name)}`",
                    _md(row.role),
                    f"{_fmt(row.hps)} ({row.threshold_appearances}/{row.threshold_count})",
                    f"{_fmt(row.contribution_pct)}%",
                    interval,
                    _md(row.direction),
                    _fmt(row.interval_iou),
                ]
            )
            + " |"
        )
    return lines


def _response_segment_table(payload: ReportPayload, language: Language) -> list[str]:
    if not payload.response_segment_rows:
        return [
            "No supported directional segment was retained."
            if language == "en"
            else "没有保留受支持的定向响应片段。"
        ]
    if language == "en":
        lines = [
            "| Feature | Segment | Range | Direction | Effect change | Min. local/source support | Status |",
            "|---|---:|---:|---|---:|---:|---|",
        ]
    else:
        lines = [
            "| 特征 | 片段 | 范围 | 方向 | 效应变化 | 最小局部/来源支持 | 状态 |",
            "|---|---:|---:|---|---:|---:|---|",
        ]
    for row in payload.response_segment_rows:
        source_n = _fmt(row.minimum_source_n) if np.isfinite(row.minimum_source_n) else "NA"
        lines.append(
            "| "
            + " | ".join(
                [
                    f"`{_md(row.feature_name)}`",
                    row.segment_label,
                    f"{_fmt(row.range_low)}-{_fmt(row.range_high)}",
                    _md(row.response_direction),
                    _fmt(row.effect_change),
                    f"{row.minimum_support_n}/{source_n}",
                    _md(row.status),
                ]
            )
            + " |"
        )
    return lines


def _task_scope_text(payload: ReportPayload, language: Language) -> str:
    if payload.task_sample_count is None:
        return _model_n_text(payload, language)
    if language == "en":
        source = (
            f"{payload.source_count} unique `{payload.source_column}` groups"
            if payload.source_column is not None
            else "no configured publication/source grouping field"
        )
        return (
            f"The task contains {payload.task_sample_count} rows with a finite target and {source}. "
            f"{_model_n_text(payload, language)}"
        )
    source = (
        f"{payload.source_count} 个唯一 `{payload.source_column}` 来源组"
        if payload.source_column is not None
        else "未配置论文或来源分组字段"
    )
    return (
        f"该任务包含 {payload.task_sample_count} 条目标值有限的记录，{source}。"
        f"{_model_n_text(payload, language)}"
    )


def _render_detailed_report_en(payload: ReportPayload) -> list[str]:
    benchmark_link, panorama_link, regions_link, fingerprint_link = payload.figure_links
    decision_heading = (
        "Priority validation candidates"
        if payload.decision_status == "prioritized_intervention_regions"
        else "Evidence gaps (not a design recommendation)"
    )
    source_split = (
        f"source-grouped by `{payload.source_column}`"
        if payload.source_column is not None
        else "row-level shuffled because no source field is configured"
    )
    decision = _decision_text(payload, "en")
    stable_names = _short_feature_list(
        tuple(row.feature_name for row in payload.wax_feature_rows), limit=8
    )
    ml_names = _short_feature_list(
        tuple(
            row.feature_name
            for row in payload.selector_feature_rows
            if row.selection_source == "ml_importance"
        ),
        limit=8,
    )
    lines = [
        f"# {payload.task_label} Core Results: WaX Discovery, Local Responses, and Design Use",
        "",
        "## Executive summary",
        "",
        f"This report explains the complete current-run analysis for dataset `{payload.dataset_id}` "
        f"and target `{payload.target_column}`. {_task_scope_text(payload, 'en')} The workflow combines "
        "three distinct questions: WaX asks which variables shift persistently in high-performance "
        "samples; cross-validated permutation importance asks which variables a predictive model "
        "uses; and orthogonal local-response modeling asks whether changing a screened variable is "
        "associated with a supported response after adjustment.",
        "",
        f"The stable WaX features are {stable_names}. The ML-importance candidates are {ml_names}. "
        f"Across all screened candidates, {payload.supported_responses} response model(s) were supported "
        f"and {payload.strong_regions} interval(s) reached the WaX-aligned observational candidate tier. "
        f"WaX-overlap regions lacking source validation: {payload.source_validation_unavailable}. "
        f"{decision} None of these stages is prospective experimental proof or a global optimum.",
        "",
        "## 1. What was done and what was analyzed",
        "",
        "### 1.1 Data, target, and high-performance thresholds",
        "",
        "| Item | Current setting |",
        "|---|---|",
        f"| Dataset | `{payload.dataset_id}` (`{_md(payload.dataset_path)}`) |",
        f"| Target and objective | `{payload.target_column}`; `{payload.objective}` |",
        f"| Task sample count | {payload.task_sample_count if payload.task_sample_count is not None else 'not available in report-only mode'} |",
        f"| Sample identifier | `{payload.sample_id_column}` |",
        f"| Source/group field | `{payload.source_column}` ({payload.source_count} groups) |"
        if payload.source_column is not None
        else "| Source/group field | Not configured; validation uses row-level folds |",
        f"| Response-model fitted counts | {_model_n_text(payload, 'en')} |",
        "",
        *_threshold_count_table(payload, "en"),
        "",
        "The Top fractions are nested rank thresholds applied to the same task rows, not independent "
        "training or test sets. The implementation uses the documented stable rounded Top-k count. "
        "A smaller fraction defines a stricter high-performance group; all remaining task rows form "
        "the reference group for that threshold.",
        "",
        "### 1.2 End-to-end execution chain",
        "",
        "```text",
        "validated task rows -> four high-performance/reference splits -> WaX persistence fingerprint",
        "-> WaX, ML-importance, and role-matched Random candidates -> treatment encoding and controls",
        "-> grouped or row-level cross-fitting -> support/uncertainty/direction gates -> local segments",
        "-> WaX-response alignment -> decision table, four figures, and controlled-validation plan",
        "```",
        "",
        "Every reported feature identity and score comes from `candidate_trace.csv`; every persistent "
        "WaX range comes from `wax_persistence_summary.csv`; response-model support and adjustment sets "
        "come from `causal_effect_summary.csv`; and curve values, uncertainty, baselines, and local "
        "support come from `dose_response_summary.csv`. Derived benchmark and segment views are rebuilt "
        "from those four tables rather than read from stale exports.",
        "",
        "### 1.3 WaX: persistent distribution shifts associated with high performance",
        "",
        f"For each Top threshold, WaX compares the multivariate feature distribution of the high-performance "
        f"group with the reference group using the configured exact optimal-transport calculation. A feature's "
        f"contribution percentage is its transport contribution divided by the sum across active features. "
        f"Within each feature, the high-OOD subset is the upper {_fmt(1 - payload.highood_quantile)} share of "
        "positive sample contributions, and its 10th-90th percentile values provide a threshold-specific "
        f"candidate interval. Interval uncertainty uses {payload.discovery_bootstrap_replicates} bootstrap "
        "resamples.",
        "",
        f"HPS equals threshold appearances divided by {len(payload.thresholds)}. A stable feature must have "
        f"HPS at least {_fmt(payload.minimum_hps)}, direction consistency at least "
        f"{_fmt(payload.minimum_direction_consistency)}, at least {payload.minimum_range_support} supporting "
        f"intervals, and median pairwise interval IoU at least {_fmt(payload.minimum_interval_iou)}. The "
        "consensus range is the median of supported threshold endpoints. These gates make persistence "
        "auditable; they do not turn association into intervention evidence.",
        "",
        *_wax_feature_table(payload, "en"),
        "",
        "A WaX contribution is a share of distributional transport toward the high-performance group. "
        "It is not a percentage improvement in the target, a physical contribution, a regression "
        "coefficient, or a causal effect. A point-mass interval must be treated as a discrete presence/absence "
        "question rather than a continuous optimum.",
        "",
        "### 1.4 ML importance: features used by the predictive screen",
        "",
        f"ML importance uses {payload.folds} cross-validation folds, {source_split}. Within every fold, median "
        "imputation is fitted only on the training rows. A `HistGradientBoostingRegressor` is then fitted with "
        "`max_iter=150`, `learning_rate=0.05`, `max_leaf_nodes=15`, `l2_regularization=1.0`, and "
        f"`random_state={payload.seeds[0]}`. Each feature is permuted five times in the held-out fold with "
        f"`random_state={payload.seeds[0] + 101}` and negative mean-squared-error scoring; the report retains "
        "the median importance across folds.",
        "",
        "The score is the held-out error increase after a feature is permuted. It therefore measures "
        "predictive dependence under this model and split, not the target change caused by one unit of the "
        "feature. The number of ML candidates is matched to the WaX feature-role quota so the benchmark does "
        "not confound selector quality with candidate-set size or composition/process balance.",
        "",
        *_selector_feature_table(payload, "ml_importance", "en"),
        "",
        "### 1.5 Matched Random: the control selector",
        "",
        f"Random is a matched control, not an additional discovery method. It uses fixed seed "
        f"`{payload.seeds[0] + 313}` and {payload.random_baseline_repeats} repeats. Within each repeat it "
        "draws without replacement from features not selected by WaX while matching the number of features "
        "in each role. A feature may reappear in another repeat, so benchmark denominators are selection "
        "records rather than unique-feature counts.",
        "",
        *_random_repeat_table(payload, "en"),
        "",
        "### 1.6 Orthogonal local-response modeling",
        "",
        f"Each distinct candidate is encoded according to its configured treatment rule. Continuous or "
        f"positive-dose treatments use a quantile spline basis with up to {payload.spline_knots} knots; "
        "composition substitutions preserve closure using the configured replacement rule; and zero-inflated "
        "variables keep the absent/present contrast separate from positive-dose magnitude. Controls follow "
        "the configured adjustment strategy rather than being selected from the outcome.",
        "",
        f"For every seed {', '.join(map(str, payload.seeds))}, {payload.folds}-fold cross-fitting predicts the "
        "outcome with the same histogram gradient-boosting model and predicts the treatment basis with a "
        "`RandomForestRegressor` using 120 trees, depth 6, minimum leaf size 5, and `max_features=0.8`. "
        "Control imputation and nuisance models are fitted only inside each training fold. The unsupervised "
        "treatment spline basis is fitted once on the full task treatment support before cross-fitting. "
        f"Residual outcome is regressed on residual treatment basis by `RidgeCV` over alphas "
        f"{', '.join(_fmt(value) for value in payload.ridge_alphas)}.",
        "",
        f"The curve uses {payload.grid_points} points over the observed Q{100 * payload.support_quantiles[0]:.0f}-"
        f"Q{100 * payload.support_quantiles[1]:.0f} support. Its vertical axis is modeled target effect relative "
        "to the encoded median baseline, not a raw target prediction. Uncertainty uses "
        f"{payload.bootstrap_replicates} source-group or row bootstrap resamples. A grid point needs at least "
        f"{payload.minimum_local_support} local samples"
        + (
            f" and {payload.minimum_source_support} sources"
            if payload.source_gate_applied
            else ""
        )
        + f", and direction must agree across at least {_pct(payload.minimum_direction_stability)} of seeds. "
        "Adjacent supported points with the same direction are merged into one local segment. These controls "
        "reduce optimistic in-sample interpretation but cannot remove unmeasured confounding.",
        "",
        _source_gate_text(payload, "en"),
        "",
        "## 2. What results were obtained and how to read them",
        "",
        "### 2.1 Candidate-method benchmark",
        "",
        *_benchmark_table(payload, "en"),
        "",
        f"![Candidate-method benchmark]({benchmark_link})",
        "",
        f"{_benchmark_details(payload, 'en')} The numerator counts candidate records that produced a "
        "supported modeled response or local region, while the denominator is all records from that selector. "
        "Both a WaX-aligned region and a response-only region count as identified in this benchmark. Consequently, "
        "a rate of 100% means screening efficiency for these candidates, not 100% causal-discovery accuracy. "
        f"{_selector_details(payload, 'en')}",
        "",
        "### 2.2 Full response grid and supported local segments",
        "",
        f"![Full response grid and segment panorama]({panorama_link})",
        "",
        "The horizontal axis retains each feature's original treatment unit. The vertical axis is adjusted "
        "effect from that feature's model baseline. The black curve is the across-seed response, uncertainty "
        "is shown by the bootstrap bands, and point colors distinguish increasing, decreasing, uncertain, "
        "unstable, and out-of-support states. Pale spans merge adjacent supported points. A confidence interval "
        "crossing zero, insufficient local samples, weak source support, or unstable seed direction prevents a "
        "point from being promoted even when its mean response is large.",
        "",
        *_response_segment_table(payload, "en"),
        "",
        "Effect change is the modeled difference between the two segment endpoints. It is useful for ranking "
        "within a feature but is not guaranteed experimental gain. Native units and support widths differ, so "
        "effect sizes and horizontal lengths should not be compared mechanically across unrelated treatments. "
        f"There are also {payload.presence_response_count} supported presence contrast(s); those binary estimands "
        "are deliberately excluded from the positive-dose segment table.",
        "",
        "### 2.3 Local response-segment index",
        "",
        f"![Local response-segment index]({regions_link})",
        "",
        f"The index compresses {payload.local_segment_count} segment(s) from "
        f"{payload.local_feature_count} feature(s). Within a feature, S1, S2, and later labels follow treatment "
        "value rather than evidence rank. Blue denotes the full modeled-response span; an evidence color covers "
        "only the actual WaX-overlap subrange. Green is WaX-aligned, red is a direction conflict, orange marks "
        "unavailable source validation, and purple marks weak source stability. This view is derived from the "
        "panorama and WaX table and is not an independent estimate.",
        "",
        _local_index_decision_text(payload, "en"),
        "",
        "### 2.4 WaX high-performance distribution fingerprint",
        "",
        f"![WaX distribution fingerprint]({fingerprint_link})",
        "",
        f"{_wax_details(payload, 'en')} Bar length is median transport contribution across thresholds where a "
        "feature appears. Labels report the consensus interval and HPS, while color reports whether the "
        "high-performance distribution shifted high or low. Persistence makes a distributional clue more "
        "repeatable across thresholds; it does not show that intervening at the labeled value will improve the "
        "target. Response alignment and prospective validation are separate gates.",
        "",
        "### 2.5 Integrated decision",
        "",
        _moderate_reason_text(payload, "en"),
        "",
        f"## {decision_heading}",
        "",
        *_decision_table(payload, "en"),
        "",
        "Decision-table effect changes are calculated by linear interpolation on the retained curve grid at "
        "the actual WaX-overlap endpoints. The model baseline is a reference for the response curve, not "
        "automatically an experimental level. The table is capped at five rows by evidence order; an empty "
        "table is a complete negative result rather than permission to promote a weaker feature.",
        "",
        "The evidence ladder is one-way: WaX provides descriptive shift evidence; permutation importance "
        "provides predictive dependence; cross-fitted curves provide modeled response; WaX-response-source "
        "alignment provides an observational intervention candidate; only a controlled prospective result "
        "can provide experimental validation. A lower tier cannot inherit the wording of a higher tier.",
        "",
        "## 3. Materials-design use and next experiment",
        "",
        "### 3.1 What can be used now",
        "",
        "The current output supports prioritization at exactly the grade shown in the decision table. "
        "It can guide which variable and observed interval to test first, and it can identify where the "
        "available data do not support extrapolation. It does not establish transferability to a new alloy "
        "family, processing route, laboratory, or batch. Composition closure, correlated processing, sparse "
        "boundaries, model form, multiple candidate comparisons, and unmeasured confounding remain material "
        "limitations.",
        "",
        "### 3.2 Next controlled validation",
        "",
        _validation_text(payload, "en"),
        "",
        "### 3.3 Claims not supported by this report",
        "",
        "- A WaX interval is not a global optimum, phase-stability window, or CALPHAD result.",
        "- Permutation importance is not a physical contribution or a one-unit causal effect.",
        "- A modeled local segment is not a newly observed experiment and should not be extrapolated beyond support.",
        "- A high benchmark rate is not causal accuracy, and matched Random is a comparator rather than a discovery method.",
        "- Presence/absence effects and positive-dose magnitude effects are separate estimands.",
        "",
        "## 4. Reproduction anchors",
        "",
        "The four retained CSVs are the numerical core. The resolved configuration supplies task order, "
        "thresholds, folds, seeds, support gates, and treatment rules. The manifest and replay bundle establish "
        "same-run identity and allow report reconstruction without silently mixing archives. Report generation "
        "does not refit models or change scientific tables.",
        "",
        *_reproduction_anchor_lines(payload),
        "",
    ]
    return lines


def _render_detailed_report_zh(payload: ReportPayload) -> list[str]:
    benchmark_link, panorama_link, regions_link, fingerprint_link = payload.figure_links
    decision_heading = (
        "优先验证候选"
        if payload.decision_status == "prioritized_intervention_regions"
        else "证据缺口（不构成设计建议）"
    )
    source_split = (
        f"按 `{payload.source_column}` 来源分组"
        if payload.source_column is not None
        else "由于没有配置来源字段而采用行级随机划分"
    )
    stable_names = _short_feature_list(
        tuple(row.feature_name for row in payload.wax_feature_rows), limit=8
    )
    ml_names = _short_feature_list(
        tuple(
            row.feature_name
            for row in payload.selector_feature_rows
            if row.selection_source == "ml_importance"
        ),
        limit=8,
    )
    lines = [
        f"# {payload.task_label} 核心结果：WaX 发现、局部响应与材料设计用途",
        "",
        "## 摘要",
        "",
        f"本报告完整说明数据集 `{payload.dataset_id}`、目标 `{payload.target_column}` 的当前运行流程。"
        f"{_task_scope_text(payload, 'zh')} 工作流回答三个互补但不能混写的问题：WaX 寻找在高性能样本中"
        "反复发生稳定分布偏移的变量；交叉验证置换重要性判断预测模型依赖哪些变量；正交化局部响应模型"
        "则在给定调整集、观测支持和不确定性门槛下，估计改变候选变量时目标相对基线的响应。",
        "",
        f"稳定 WaX 特征为 {stable_names}；ML importance 候选为 {ml_names}。全部候选中有 "
        f"{payload.supported_responses} 个响应模型受到支持，{payload.strong_regions} 个区间进入 WaX 对齐的"
        f"强观察性候选层；缺少来源验证的 WaX 重叠区间：{payload.source_validation_unavailable}。"
        f"{_decision_text(payload, 'zh')} 这些结果都不是前瞻实验因果证明，也不能解释为全局最优。",
        "",
        "## 1. 做了什么、分析了什么",
        "",
        "### 1.1 数据、目标与高性能阈值",
        "",
        "| 项目 | 当前设置 |",
        "|---|---|",
        f"| 数据集 | `{payload.dataset_id}`（`{_md(payload.dataset_path)}`） |",
        f"| 目标与优化方向 | `{payload.target_column}`；`{payload.objective}` |",
        f"| 任务样本数 | {payload.task_sample_count if payload.task_sample_count is not None else '仅渲染模式下不可用'} |",
        f"| 样本标识 | `{payload.sample_id_column}` |",
        f"| 来源/分组字段 | `{payload.source_column}`（{payload.source_count} 组） |"
        if payload.source_column is not None
        else "| 来源/分组字段 | 未配置；验证采用行级划分 |",
        f"| 响应模型拟合样本数 | {_model_n_text(payload, 'zh')} |",
        "",
        *_threshold_count_table(payload, "zh"),
        "",
        "Top 5%、10%、15% 和 20% 是对同一任务样本施加的嵌套排名阈值，并不是四套独立训练集或测试集。"
        "代码按记录的稳定四舍五入 Top-k 规则计算高性能样本数；阈值越严格，高性能组越小，其余有效任务样本"
        "构成该阈值的参考组。",
        "",
        "### 1.2 从原始数据到报告的执行链",
        "",
        "```text",
        "有效任务样本 → 四组高性能/参考划分 → WaX 跨阈值持久性指纹",
        "→ WaX、ML importance、角色匹配 Random 候选 → 处理编码与调整变量",
        "→ 来源分组或行级交叉拟合 → 支持/不确定性/方向门槛 → 局部响应片段",
        "→ WaX—响应对齐 → 决策表、四张核心图和对照验证方案",
        "```",
        "",
        "报告中的候选身份与分数来自 `candidate_trace.csv`；稳定 WaX 区间来自 "
        "`wax_persistence_summary.csv`；响应支持、处理类型和调整集来自 `causal_effect_summary.csv`；"
        "曲线、置信区间、基线和局部支持来自 `dose_response_summary.csv`。候选基准、局部片段和证据等级"
        "均由这四张表重新派生，不读取同名旧结果。",
        "",
        "### 1.3 WaX：与高性能相关的稳定分布偏移",
        "",
        f"每个 Top 阈值下，WaX 使用配置的精确最优传输计算比较高性能组与参考组的多变量特征分布。"
        "单个特征的贡献百分比等于该特征传输贡献除以全部活跃特征贡献之和。对每个特征，再从正样本贡献中"
        f"保留上部 {_fmt(1 - payload.highood_quantile)} 比例的高 OOD 样本，以其第 10—90 百分位得到该阈值的"
        f"候选区间；区间不确定性使用 {payload.discovery_bootstrap_replicates} 次自助重采样。",
        "",
        f"HPS 等于特征出现阈值数除以 {len(payload.thresholds)}。稳定候选要求 HPS 不低于 "
        f"{_fmt(payload.minimum_hps)}、方向一致性不低于 {_fmt(payload.minimum_direction_consistency)}、至少 "
        f"{payload.minimum_range_support} 个阈值提供区间，并且区间两两 IoU 的中位数不低于 "
        f"{_fmt(payload.minimum_interval_iou)}。最终共识范围取受支持阈值端点的中位数。门槛提高了跨阈值可重复性，"
        "但不会把观察关联自动变成干预证据。",
        "",
        *_wax_feature_table(payload, "zh"),
        "",
        "WaX 贡献只表示向高性能分布传输时的相对份额，不是目标性能提升百分比、物理贡献、回归系数或因果效应。"
        "若上下端点相同，应把它解释为离散点质量或有无成分问题，不能当作连续最优区间。",
        "",
        "### 1.4 ML importance：预测筛选依赖的特征",
        "",
        f"ML importance 使用 {payload.folds} 折交叉验证，具体为{source_split}。每一折只用训练部分拟合中位数"
        "缺失值填补，然后训练 `HistGradientBoostingRegressor`：`max_iter=150`、"
        "`learning_rate=0.05`、`max_leaf_nodes=15`、`l2_regularization=1.0`、"
        f"`random_state={payload.seeds[0]}`。在验证折逐列打乱特征，每列重复五次，置换种子为 "
        f"`{payload.seeds[0] + 101}`，评分采用负均方误差，最终对各折重要性取中位数。",
        "",
        "置换分数表示打乱该特征后折外误差增加多少，因此衡量的是当前模型和划分下的预测依赖，不表示特征增加"
        "一个单位会让目标改变多少。ML 候选按 WaX 的特征角色配额截取，使方法比较不会混入候选数量或成分/工艺"
        "比例差异。",
        "",
        *_selector_feature_table(payload, "ml_importance", "zh"),
        "",
        "#### WaX 与 ML importance 为什么既互补又不能互换",
        "",
        "| 比较问题 | WaX | ML importance |",
        "|---|---|---|",
        "| 比较对象 | 高性能组与参考组的分布 | 打乱特征前后的折外预测误差 |",
        "| 是否依赖预测模型 | 否 | 是 |",
        "| 是否给出高性能区间 | 是，但只是分布范围 | 否 |",
        "| 能否直接称为因果 | 不能 | 不能 |",
        "",
        "同一特征被两种方法共同选中，表示它既呈现稳定的高性能分布差异，又携带折外预测信息，因此适合优先进入"
        "响应建模；但共同入选仍不等于因果。WaX 独有特征可能反映预测模型未充分利用的分布指纹，ML 独有特征则"
        "可能对预测有用，却没有通过当前多阈值稳定性门槛。后续局部响应与来源稳定性检查正是为了区分这些情况。",
        "",
        "### 1.5 匹配 Random：对照选择器",
        "",
        f"Random 是匹配对照，不是额外的发现方法。它使用固定种子 `{payload.seeds[0] + 313}`，重复 "
        f"{payload.random_baseline_repeats} 次；每次从未被 WaX 选中的特征池内无放回抽样，并匹配各角色候选数。"
        "无放回只约束单次重复，同一特征可以在另一轮再次出现，所以基准图分母是候选记录数，而不是唯一特征数。",
        "",
        *_random_repeat_table(payload, "zh"),
        "",
        "### 1.6 正交化局部响应模型",
        "",
        f"每个唯一候选按配置的处理规则编码。连续变量或正剂量变量使用最多 {payload.spline_knots} 个分位数结点的"
        "样条基；成分替换按配置的参考组分或比例余量保持成分闭合；零膨胀变量则将有无处理对比与正剂量大小分开。"
        "调整变量由配置策略确定，而不是根据目标结果临时挑选。",
        "",
        f"对随机种子 {', '.join(map(str, payload.seeds))} 分别执行 {payload.folds} 折交叉拟合。结果干扰模型使用"
        "同一 HistGradientBoosting，处理样条干扰模型使用 `RandomForestRegressor`，参数为 120 棵树、深度 6、"
        "最小叶节点 5、`max_features=0.8`。Control imputation and nuisance models are fitted only "
        "inside each training fold；也就是控制变量插补和干扰模型只在每个训练折内拟合。The unsupervised treatment "
        "spline basis is fitted once on the full task treatment support before cross-fitting；处理样条基不使用目标，"
        "在交叉拟合前基于完整任务的处理支持范围拟合一次。随后用 `RidgeCV` 将结果残差回归到处理基残差，候选 "
        f"alpha 为 {', '.join(_fmt(value) for value in payload.ridge_alphas)}。",
        "",
        f"曲线在观测 Q{100 * payload.support_quantiles[0]:.0f}—Q{100 * payload.support_quantiles[1]:.0f} 范围内设置 "
        f"{payload.grid_points} 个网格点。纵轴是相对编码后中位基线的调整效应，不是原始目标预测值。不确定性来自 "
        f"{payload.bootstrap_replicates} 次来源组或行级自助重采样。每个网格点至少需要 "
        f"{payload.minimum_local_support} 个局部样本"
        + (
            f"和 {payload.minimum_source_support} 个来源"
            if payload.source_gate_applied
            else ""
        )
        + f"，且至少 {_pct(payload.minimum_direction_stability)} 的随机种子方向一致。相邻、同方向、受支持的网格点"
        "合并成局部片段。该流程降低了同样本拟合的乐观偏差，但仍不能消除未测混杂。",
        "",
        "交叉拟合的关键是：某个样本的结果残差和处理残差都由没有见过该样本的折内模型产生；当来源标签可用时，"
        "同一来源也不会同时落在训练侧与验证侧。随后，Ridge 只拟合这两类折外残差之间的关系，从而减少高维控制"
        "变量直接过拟合带来的偏差。曲线效应始终相对同一处理的模型基线，网格点的置信区间、局部样本数、来源数"
        "和跨种子方向一致性必须一起阅读，不能只挑选均值最高或最低的点。",
        "",
        _source_gate_text(payload, "zh"),
        "",
        "## 2. 得到了什么结果、应该怎样阅读",
        "",
        "### 2.1 候选方法基准",
        "",
        *_benchmark_table(payload, "zh"),
        "",
        f"![候选方法基准]({benchmark_link})",
        "",
        f"{_benchmark_details(payload, 'zh')} 分子是产生受支持建模响应或局部区间的候选记录，分母是该选择器的"
        "全部候选记录。WaX 对齐区间和仅响应区间都会计入“识别”，因此 100% 只表示当前候选的筛选效率，"
        f"绝不等于因果发现准确率 100%。{_selector_details(payload, 'zh')}",
        "",
        "### 2.2 完整响应网格与局部片段",
        "",
        f"![完整响应网格与片段全景图]({panorama_link})",
        "",
        "横轴保留各特征的原始处理单位；纵轴是相对该特征模型基线的调整效应。黑线表示跨种子响应，灰带表示"
        "自助法不确定性，点颜色区分增加、降低、不确定、不稳定和超出支持，浅色背景合并相邻受支持点。置信区间"
        "跨零、局部样本不足、来源支持过弱或跨种子方向不稳定，都会阻止网格点晋级，即使均值效应看起来很大。",
        "",
        *_response_segment_table(payload, "zh"),
        "",
        "效应变化是片段两个端点之间的建模差值，可以用于同一特征内排序，但不保证实验增益。不同处理的单位、"
        "支持宽度和基线不同，不能机械比较不同特征的线长或效应大小。另有 "
        f"{payload.presence_response_count} 个受支持的有无处理对比；它们是二元估计量，故不混入正剂量片段表。",
        "",
        "### 2.3 局部响应片段索引",
        "",
        f"![局部响应片段索引]({regions_link})",
        "",
        f"该索引压缩了 {payload.local_feature_count} 个特征的 {payload.local_segment_count} 个片段。每个特征内的 "
        "S1、S2 按处理值从低到高编号，并非证据排名。蓝色覆盖完整建模响应范围，证据颜色只覆盖与 WaX 实际重叠"
        "的子区间：绿色为方向对齐，红色为方向冲突，橙色为来源验证不可用，紫色为来源稳定性不足。该图由响应"
        "全景和 WaX 证据压缩而来，不构成独立估计。",
        "",
        _local_index_decision_text(payload, "zh"),
        "",
        "### 2.4 WaX 高性能分布指纹",
        "",
        f"![WaX 高性能分布指纹]({fingerprint_link})",
        "",
        f"{_wax_details(payload, 'zh')} 柱长是特征实际出现阈值上的 WaX 迁移贡献中位数，标签给出共识区间和 HPS，"
        "颜色表示高性能分布向高值还是低值移动。跨阈值持久性提高了分布线索的重复性，但不能证明把变量设置在"
        "标签区间就会改善目标；响应对齐和前瞻实验是另外两道门槛。",
        "",
        "### 2.5 综合决策",
        "",
        _moderate_reason_text(payload, "zh"),
        "",
        f"## {decision_heading}",
        "",
        *_decision_table(payload, "zh"),
        "",
        "决策表的效应变化在保留曲线网格上，对实际 WaX 重叠端点进行线性插值得到。模型基线只是曲线参考，不自动"
        "成为实验水平。决策表按实现的证据顺序最多保留五行；空表是完整的负结果，不能据此把较弱特征提升为推荐。",
        "",
        "证据阶梯只能单向增强：WaX 提供描述性分布偏移；置换重要性提供预测依赖；交叉拟合曲线提供调整假设下的"
        "建模响应；WaX、响应和来源稳定性共同对齐后才进入观察性干预候选；只有受控前瞻实验才能提供实验验证。"
        "低证据层不能继承高证据层的措辞。",
        "",
        "片段状态也不能混写：`causal_response_only` 表示存在受支持响应但没有稳定 WaX 重叠；"
        "`direction_conflict` 表示 WaX 偏移与任务有利响应方向相反；`source_validation_unavailable` 表示无法执行"
        "来源门槛；`weak_source_support` 表示重叠存在但跨来源方向稳定性不足；只有 `wax_causal_candidate` 同时通过"
        "分布、方向、局部支持和来源检查。即使达到最后一类，准确措辞仍是“观察性候选”，不是“已证实机制”。",
        "",
        "## 3. 材料设计用途与下一步实验",
        "",
        "### 3.1 当前可以怎样使用",
        "",
        "当前输出只能按决策表给出的证据等级安排变量与观测区间的验证优先级，并指出哪些区域缺少外推支持。"
        "它不能证明结论可迁移到新的材料体系、加工路线、实验室或批次。成分闭合、工艺变量相关、边界稀疏、模型"
        "形式、多候选比较和未测混杂仍是实质限制。",
        "",
        "向导师解释时可以把当前结论分成四句话。第一，WaX 告诉我们高性能样本在哪些变量上呈现重复的分布差异；"
        "第二，ML importance 与匹配 Random 检查这种筛选是否比预测依赖或角色匹配对照更有效；第三，交叉拟合响应"
        "曲线只在已有数据支持范围内估计相对基线的局部变化；第四，只有 WaX 区间、响应方向、不确定性和来源稳定性"
        "同时通过时，才把区间排入受控实验优先级。这个叙述保留了每一步的作用，也避免把筛选、预测、响应和因果"
        "验证压缩成一个含义含混的“推荐值”。",
        "",
        "报告没有单独划出一个永久测试集：候选重要性和响应模型使用折外预测完成内部评价或残差化，同一条记录只在"
        "其验证折产生折外结果；完成当前任务的证据汇总后，保留的是每折输出、聚合表与 replay 身份，而不是用测试折"
        "再次调参。对于配置了来源字段的任务，同一论文、DOI 或参考来源不会同时出现在一折的训练侧和验证侧；没有"
        "来源字段的任务只能进行行级随机折分，因此其跨来源可解释性更弱，报告会明确保留这一边界。",
        "",
        "### 3.2 下一项对照验证",
        "",
        _validation_text(payload, "zh"),
        "",
        "### 3.3 本报告不支持的表述",
        "",
        "- WaX 区间不是全局最优、相稳定窗口或 CALPHAD 结果。",
        "- 置换重要性不是物理贡献，也不是单位变化的因果效应。",
        "- 局部响应片段不是新做的实验，不能越过观测支持范围外推。",
        "- 高候选识别率不是因果准确率，匹配 Random 只是对照。",
        "- 有无处理效应与正剂量大小效应是不同估计量。",
        "",
        "## 4. 复现锚点",
        "",
        "四张保留 CSV 是数值核心。解析后配置给出任务顺序、阈值、折数、种子、支持门槛和处理规则；manifest 与"
        "replay 包用于确认同一次运行，并允许在不混入归档结果的情况下重建报告。报告生成本身不会重新拟合模型，"
        "也不会改变科学表。",
        "",
        "复现时应先核对 manifest 中四张核心表、配置、代码和 replay 的哈希，再确认任务 ID、目标列、样本标识、"
        "来源字段与特征顺序。随后由四表重新派生候选基准和局部区间，并使用同一图形顺序发布双语报告。如果配置、"
        "处理网格、样本身份、特征顺序或 replay 身份发生变化，旧报告不能作为当前运行的替代，必须重新拟合或生成"
        "新的可审计产物。",
        "",
        *_reproduction_anchor_lines(payload),
        "",
    ]
    return lines


def render_report_markdown(payload: ReportPayload, *, language: Language) -> str:
    """Render one advisor-ready Markdown report from language-neutral retained evidence."""
    lines = (
        _render_detailed_report_en(payload)
        if language == "en"
        else _render_detailed_report_zh(payload)
    )
    rendered = "\n".join(lines)
    forbidden = ("$$", "\\[", "\\]", "\\begin{", "\\end{")
    if any(token in rendered for token in forbidden):
        raise ValueError("report renderer produced forbidden display-math markup")
    return rendered


def _pdf_safe(value: object) -> str:
    text = str(value).replace("℃", " deg C").replace("–", "-").replace("—", "-")
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")


def _draw_wrapped(
    canvas, text: str, *, x: float, y: float, width: int = 92, leading: int = 14
) -> float:
    words = _pdf_safe(text).split()
    lines: list[str] = []
    current: list[str] = []
    for word in words:
        if current and len(" ".join([*current, word])) > width:
            lines.append(" ".join(current))
            current = [word]
        else:
            current.append(word)
    if current:
        lines.append(" ".join(current))
    for line in lines:
        canvas.drawString(x, y, line)
        y -= leading
    return y


def _draw_image(
    canvas, path: Path, *, x: float, y: float, max_width: float, max_height: float
) -> None:
    from reportlab.lib.utils import ImageReader

    image = ImageReader(str(path))
    width, height = image.getSize()
    scale = min(max_width / width, max_height / height)
    draw_width = width * scale
    draw_height = height * scale
    canvas.drawImage(
        image,
        x + (max_width - draw_width) / 2,
        y + (max_height - draw_height) / 2,
        width=draw_width,
        height=draw_height,
        preserveAspectRatio=True,
        mask="auto",
    )


def _render_fixed_pdf_legacy(payload: ReportPayload, path: Path) -> None:
    """Render a fixed five-page English PDF with the four retained figures."""
    try:
        from reportlab.lib.pagesizes import A4, landscape
        from reportlab.pdfgen import canvas as pdf_canvas
    except ImportError as exc:  # pragma: no cover - exercised only without report extra
        raise RuntimeError("PDF publishing requires reportlab") from exc

    page_width, page_height = A4
    canvas = pdf_canvas.Canvas(str(path), pagesize=A4, pageCompression=1)

    def start_page(number: int, title: str) -> float:
        canvas.setTitle(_pdf_safe(f"{payload.task_label}: core results"))
        canvas.setFont("Helvetica-Bold", 16)
        canvas.drawString(48, page_height - 54, _pdf_safe(title))
        canvas.setFont("Helvetica", 8)
        canvas.drawRightString(page_width - 48, 28, f"Page {number} of 5")
        canvas.setFont("Helvetica", 10)
        return page_height - 82

    y = start_page(1, f"{payload.task_label}: core results")
    canvas.setFont("Helvetica-Bold", 11)
    canvas.drawString(48, y, "Decision")
    canvas.setFont("Helvetica", 10)
    y = _draw_wrapped(canvas, _decision_text(payload, "en"), x=48, y=y - 18)
    y -= 10
    canvas.setFont("Helvetica-Bold", 11)
    canvas.drawString(48, y, "Task and headline evidence")
    canvas.setFont("Helvetica", 10)
    facts = (
        f"Dataset: {payload.dataset_id} | Target: {payload.target_column} | "
        f"Objective: {payload.objective}"
    )
    y = _draw_wrapped(canvas, facts, x=48, y=y - 18)
    y = _draw_wrapped(
        canvas,
        f"Stable WaX features: {payload.stable_wax_features}; supported responses: "
        f"{payload.supported_responses}; strong aligned regions: {payload.strong_regions}; "
        "WaX-overlap regions lacking source validation: "
        f"{payload.source_validation_unavailable}.",
        x=48,
        y=y - 6,
    )
    y -= 12
    canvas.setFont("Helvetica-Bold", 11)
    canvas.drawString(48, y, "Validation queue (maximum five rows)")
    canvas.setFont("Helvetica", 9)
    y -= 18
    if payload.decision_rows:
        for index, row in enumerate(payload.decision_rows, start=1):
            text = (
                f"{index}. {row.feature_name}: {_fmt(row.proposed_value_low)} to "
                f"{_fmt(row.proposed_value_high)}; {row.response_direction}; "
                f"overlap-endpoint change {_fmt(row.effect_change)}; {row.evidence_grade}."
            )
            y = _draw_wrapped(canvas, text, x=54, y=y, width=102, leading=12) - 5
    else:
        y = _draw_wrapped(
            canvas,
            "No interval met the candidate criteria. Retain this as a negative design result.",
            x=54,
            y=y,
        )
    canvas.setFont("Helvetica", 8)
    _draw_wrapped(
        canvas,
        "Interpretation boundary: candidate regions are observational and require prospective or "
        "controlled confirmation before design use.",
        x=48,
        y=max(y - 18, 80),
        width=110,
        leading=11,
    )
    canvas.showPage()

    y = start_page(2, "Candidate-selection benchmark")
    canvas.setFont("Helvetica", 9)
    if payload.benchmark_rows:
        for row in payload.benchmark_rows:
            y = (
                _draw_wrapped(
                    canvas,
                    f"{row.selection_source}: {row.selections} selections; response rate "
                    f"{_pct(row.response_identification_rate)}; region rate "
                    f"{_pct(row.region_identification_rate)}.",
                    x=48,
                    y=y,
                    width=105,
                    leading=12,
                )
                - 3
            )
    else:
        canvas.drawString(48, y, "Benchmark unavailable.")
        y -= 16
    _draw_image(
        canvas,
        payload.figure_paths[0],
        x=48,
        y=92,
        max_width=page_width - 96,
        max_height=min(560, max(220, y - 112)),
    )
    canvas.showPage()

    start_page(3, "Local response evidence")
    canvas.setFont("Helvetica", 9)
    _draw_wrapped(
        canvas,
        "Read response direction only where uncertainty, local support, and source stability agree. "
        "Intervals outside observed support are not design recommendations.",
        x=48,
        y=page_height - 84,
        width=108,
        leading=12,
    )
    _draw_image(
        canvas,
        payload.figure_paths[1],
        x=48,
        y=92,
        max_width=page_width - 96,
        max_height=610,
    )
    canvas.showPage()

    page_width, page_height = landscape(A4)
    canvas.setPageSize((page_width, page_height))
    start_page(4, "Local response-segment index")
    canvas.setFont("Helvetica", 9)
    _draw_wrapped(
        canvas,
        "Within each feature, S labels order supported segments by treatment, not evidence; native "
        "x-axis scales are not comparable. Blue is the full modeled-response span, while evidence "
        "colors cover only the WaX-overlap subrange.",
        x=48,
        y=page_height - 84,
        width=108,
        leading=12,
    )
    _draw_image(
        canvas,
        payload.figure_paths[2],
        x=48,
        y=70,
        max_width=page_width - 96,
        max_height=page_height - 175,
    )
    canvas.showPage()

    page_width, page_height = A4
    canvas.setPageSize(A4)
    start_page(5, "WaX fingerprint and reproducibility")
    canvas.setFont("Helvetica", 9)
    _draw_wrapped(
        canvas,
        "Threshold persistence strengthens discovery priority but does not independently identify an "
        "intervention effect. The evidence grade preserves conflicts and missing source validation.",
        x=48,
        y=page_height - 84,
        width=108,
        leading=12,
    )
    _draw_image(
        canvas,
        payload.figure_paths[3],
        x=48,
        y=190,
        max_width=page_width - 96,
        max_height=470,
    )
    canvas.setFont("Helvetica", 8)
    _draw_wrapped(
        canvas,
        "Rebuild inputs: "
        + ", ".join(link.label for link in payload.reproduction_links[:4])
        + ". Results remain local to observed "
        "support and the configured adjustment set.",
        x=48,
        y=164,
        width=115,
        leading=11,
    )
    canvas.save()


def _pdf_inline(value: str) -> str:
    """Convert the small inline Markdown subset used by reports into ReportLab markup."""
    text = escape(_pdf_safe(value))
    text = re.sub(r"`([^`]+)`", r'<font name="Courier">\1</font>', text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"\[([^]]+)]\(([^)]+)\)", r"\1 (\2)", text)
    return text


def _markdown_pdf_story(payload: ReportPayload, markdown: str, doc_width: float):
    """Translate the report's constrained Markdown into a flowing Platypus story."""
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.platypus import Image as PdfImage
    from reportlab.platypus import Paragraph, Spacer, Table, TableStyle

    styles = getSampleStyleSheet()
    body = ParagraphStyle(
        "AdvisorBody",
        parent=styles["BodyText"],
        fontName="Helvetica",
        fontSize=9.3,
        leading=12.3,
        spaceAfter=4,
        textColor=colors.HexColor("#202020"),
    )
    quote = ParagraphStyle(
        "AdvisorQuote",
        parent=body,
        leftIndent=12,
        borderColor=colors.HexColor("#B8C7D9"),
        borderWidth=0.7,
        borderPadding=5,
        backColor=colors.HexColor("#F4F7FA"),
    )
    code = ParagraphStyle(
        "AdvisorCode",
        parent=body,
        fontName="Courier",
        fontSize=7.2,
        leading=9.0,
        leftIndent=8,
        backColor=colors.HexColor("#F5F5F5"),
        borderPadding=5,
    )
    heading_styles = {
        1: ParagraphStyle(
            "AdvisorTitle",
            parent=styles["Title"],
            fontName="Helvetica-Bold",
            fontSize=18,
            leading=22,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#183B66"),
            spaceAfter=13,
        ),
        2: ParagraphStyle(
            "AdvisorH2",
            parent=styles["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=12.3,
            leading=15,
            textColor=colors.HexColor("#1F4E79"),
            spaceBefore=8,
            spaceAfter=5,
        ),
        3: ParagraphStyle(
            "AdvisorH3",
            parent=styles["Heading3"],
            fontName="Helvetica-Bold",
            fontSize=9.8,
            leading=12,
            textColor=colors.HexColor("#2E5D96"),
            spaceBefore=6,
            spaceAfter=4,
        ),
    }
    table_cell = ParagraphStyle(
        "AdvisorTableCell",
        parent=body,
        fontSize=7.0,
        leading=8.5,
        spaceAfter=0,
    )
    story: list[object] = []
    lines = markdown.splitlines()
    image_paths = iter(payload.figure_paths)
    image_index = 0
    index = 0

    def add_paragraph(parts: list[str], style=body) -> None:
        text = " ".join(part.strip() for part in parts if part.strip())
        if text:
            story.append(Paragraph(_pdf_inline(text), style))

    while index < len(lines):
        stripped = lines[index].strip()
        if not stripped:
            index += 1
            continue
        if stripped == "```text":
            code_lines: list[str] = []
            index += 1
            while index < len(lines) and lines[index].strip() != "```":
                code_lines.append(_pdf_safe(lines[index]))
                index += 1
            story.append(Paragraph("<br/>".join(map(escape, code_lines)), code))
            story.append(Spacer(1, 4))
            index += 1
            continue
        heading = re.match(r"^(#{1,3})\s+(.+)$", stripped)
        if heading:
            level = len(heading.group(1))
            story.append(Paragraph(_pdf_inline(heading.group(2)), heading_styles[level]))
            index += 1
            continue
        image_match = re.match(r"^!\[([^]]*)]\(([^)]+)\)$", stripped)
        if image_match:
            image_path = next(image_paths)
            pdf_image = PdfImage(str(image_path))
            max_heights = (235.0, 305.0, 300.0, 235.0)
            max_height = max_heights[min(image_index, len(max_heights) - 1)]
            image_index += 1
            scale = min(doc_width / pdf_image.imageWidth, max_height / pdf_image.imageHeight, 1.0)
            pdf_image.drawWidth = pdf_image.imageWidth * scale
            pdf_image.drawHeight = pdf_image.imageHeight * scale
            story.append(Spacer(1, 3))
            story.append(pdf_image)
            story.append(
                Paragraph(
                    f"<i>{_pdf_inline(image_match.group(1))}</i>",
                    ParagraphStyle(
                        "AdvisorCaption",
                        parent=body,
                        fontSize=7.2,
                        leading=8.6,
                        alignment=TA_CENTER,
                        textColor=colors.HexColor("#4A4A4A"),
                        spaceAfter=5,
                    ),
                )
            )
            index += 1
            continue
        if stripped.startswith("|") and index + 1 < len(lines):
            table_lines: list[str] = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                table_lines.append(lines[index].strip())
                index += 1
            if len(table_lines) >= 2:
                raw_rows = [
                    [cell.strip() for cell in row.strip("|").split("|")]
                    for row in table_lines
                ]
                data_rows = [raw_rows[0], *raw_rows[2:]]
                column_count = max(len(row) for row in data_rows)
                normalized = [row + [""] * (column_count - len(row)) for row in data_rows]
                cells = [
                    [Paragraph(_pdf_inline(cell), table_cell) for cell in row]
                    for row in normalized
                ]
                first_weight = 1.25 if column_count <= 5 else 1.5
                unit = doc_width / (first_weight + column_count - 1)
                widths = [unit * first_weight, *(unit for _ in range(column_count - 1))]
                table = Table(cells, colWidths=widths, repeatRows=1, hAlign="LEFT")
                table.setStyle(
                    TableStyle(
                        [
                            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#D8E7F3")),
                            ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#183B66")),
                            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#8FA6B8")),
                            ("VALIGN", (0, 0), (-1, -1), "TOP"),
                            ("LEFTPADDING", (0, 0), (-1, -1), 2.5),
                            ("RIGHTPADDING", (0, 0), (-1, -1), 2.5),
                            ("TOPPADDING", (0, 0), (-1, -1), 2.2),
                            ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2),
                        ]
                    )
                )
                story.extend([table, Spacer(1, 5)])
            continue
        if stripped.startswith(">"):
            add_paragraph([stripped.lstrip("> ")], quote)
            index += 1
            continue
        if re.match(r"^(?:[-*]|\d+\.)\s+", stripped):
            marker_match = re.match(r"^((?:[-*])|(?:\d+\.))\s+(.+)$", stripped)
            assert marker_match is not None
            marker, content = marker_match.groups()
            bullet = "bullet" if marker in {"-", "*"} else marker.rstrip(".")
            story.append(
                Paragraph(
                    _pdf_inline(content),
                    ParagraphStyle(
                        "AdvisorList",
                        parent=body,
                        leftIndent=13,
                        firstLineIndent=-8,
                    ),
                    bulletText=bullet,
                )
            )
            index += 1
            continue
        paragraph: list[str] = [stripped]
        index += 1
        while index < len(lines):
            candidate = lines[index].strip()
            if (
                not candidate
                or candidate.startswith("#")
                or candidate.startswith("|")
                or candidate.startswith("![")
                or candidate == "```text"
                or candidate.startswith(">")
                or re.match(r"^(?:[-*]|\d+\.)\s+", candidate)
            ):
                break
            paragraph.append(candidate)
            index += 1
        add_paragraph(paragraph)
    return story


def render_report_pdf(payload: ReportPayload, path: Path) -> None:
    """Render a flowing advisor-ready English PDF with four retained figures, at most ten pages."""
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.units import mm
        from reportlab.platypus import SimpleDocTemplate
    except ImportError as exc:  # pragma: no cover - exercised only without report extra
        raise RuntimeError("PDF publishing requires reportlab") from exc

    document = SimpleDocTemplate(
        str(path),
        pagesize=A4,
        rightMargin=15 * mm,
        leftMargin=15 * mm,
        topMargin=15 * mm,
        bottomMargin=15 * mm,
        title=_pdf_safe(f"{payload.task_label}: advisor-ready core results"),
        author="WAX reproducible reporting workflow",
        pageCompression=1,
    )

    def decorate_page(canvas, doc) -> None:
        canvas.saveState()
        canvas.setTitle(_pdf_safe(f"{payload.task_label}: advisor-ready core results"))
        canvas.setFont("Helvetica", 7)
        canvas.setFillColorRGB(0.35, 0.35, 0.35)
        canvas.drawString(document.leftMargin, 8 * mm, _pdf_safe(payload.task_label))
        canvas.drawRightString(
            A4[0] - document.rightMargin, 8 * mm, f"Page {doc.page}"
        )
        canvas.restoreState()

    markdown = render_report_markdown(payload, language="en")
    story = _markdown_pdf_story(payload, markdown, document.width)
    document.build(story, onFirstPage=decorate_page, onLaterPages=decorate_page)
    page_count = len(re.findall(rb"/Type\s*/Page(?!s)", path.read_bytes()))
    if page_count > PDF_MAX_PAGE_COUNT:
        raise ValueError(
            f"advisor-ready core PDF has {page_count} pages; maximum is {PDF_MAX_PAGE_COUNT}"
        )


def report_paths(
    config: AnalysisConfig, dataset: DatasetSpec, task: TaskSpec
) -> tuple[Path, Path, Path]:
    root = config.output_root / dataset.dataset_id
    return (
        root / f"{task.task_id}_core_results_report_en.md",
        root / f"{task.task_id}_core_results_report_en.pdf",
        root / f"{task.task_id}_core_results_report_zh.md",
    )


def _temporary_target(target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, raw_path = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=target.parent
    )
    os.close(descriptor)
    return Path(raw_path)


def _stage_payload(
    payload: ReportPayload,
    targets: tuple[Path, Path, Path],
) -> list[tuple[Path, Path]]:
    staged: list[tuple[Path, Path]] = []
    try:
        english_md, english_pdf, chinese_md = targets
        temporary = _temporary_target(english_md)
        staged.append((temporary, english_md))
        temporary.write_text(
            render_report_markdown(payload, language="en"),
            encoding="utf-8",
            newline="\n",
        )
        temporary_pdf = _temporary_target(english_pdf)
        staged.append((temporary_pdf, english_pdf))
        render_report_pdf(payload, temporary_pdf)
        temporary = _temporary_target(chinese_md)
        staged.append((temporary, chinese_md))
        temporary.write_text(
            render_report_markdown(payload, language="zh"),
            encoding="utf-8",
            newline="\n",
        )
    except Exception:
        for temporary, _ in staged:
            temporary.unlink(missing_ok=True)
        raise
    return staged


def _commit(staged: list[tuple[Path, Path]]) -> tuple[Path, ...]:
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
    except Exception as commit_error:
        restore_errors: list[Exception] = []
        for target, backup in reversed(committed):
            try:
                if backup is None:
                    target.unlink(missing_ok=True)
                else:
                    os.replace(backup, target)
            except Exception as restore_error:  # pragma: no cover - exceptional filesystem failure
                restore_errors.append(restore_error)
        for temporary, _ in staged:
            temporary.unlink(missing_ok=True)
        for backup in backups:
            backup.unlink(missing_ok=True)
        if restore_errors:
            raise RuntimeError(
                "report commit failed and at least one previous report could not be restored"
            ) from commit_error
        raise
    for backup in backups:
        backup.unlink(missing_ok=True)
    return tuple(target for _, target in staged)


def build_task_reports(
    config: AnalysisConfig, dataset: DatasetSpec, task: TaskSpec
) -> tuple[Path, ...]:
    """Build advisor-ready EN Markdown/PDF and ZH Markdown for one task."""
    payload = build_report_payload(config, dataset, task)
    return _commit(_stage_payload(payload, report_paths(config, dataset, task)))


def _prune_stale_reports(config: AnalysisConfig, desired: set[Path]) -> tuple[Path, ...]:
    pruned: list[Path] = []
    normalized_desired = {path.resolve() for path in desired}
    for dataset in config.datasets:
        for task in dataset.tasks:
            for candidate in report_paths(config, dataset, task):
                if not candidate.is_file() or candidate.resolve() in normalized_desired:
                    continue
                candidate.unlink()
                pruned.append(candidate)
    return tuple(pruned)


def publish_reports(config: AnalysisConfig, *, prune_managed: bool = False) -> PublishResult:
    """Strictly publish the report triplet for every configured task."""
    jobs: list[tuple[ReportPayload, tuple[Path, Path, Path]]] = []
    for dataset in config.datasets:
        for task in dataset.tasks:
            jobs.append(
                (build_report_payload(config, dataset, task), report_paths(config, dataset, task))
            )
    staged: list[tuple[Path, Path]] = []
    try:
        for payload, targets in jobs:
            staged.extend(_stage_payload(payload, targets))
    except Exception:
        for temporary, _ in staged:
            temporary.unlink(missing_ok=True)
        raise
    generated = _commit(staged)
    desired = {path for _, targets in jobs for path in targets}
    pruned = _prune_stale_reports(config, desired) if prune_managed else ()
    return PublishResult(
        generated=generated,
        pruned=pruned,
        tasks=tuple(payload.task_id for payload, _ in jobs),
    )


def is_managed_report_name(name: str, task_ids: tuple[str, ...] = ()) -> bool:
    """Return whether a basename is an exact report name for a configured task ID."""
    return name in {
        candidate
        for task_id in task_ids
        for candidate in (
            f"{task_id}_core_results_report_en.md",
            f"{task_id}_core_results_report_en.pdf",
            f"{task_id}_core_results_report_zh.md",
        )
    }
