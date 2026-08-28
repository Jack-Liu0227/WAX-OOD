"""Validated configuration for novel-material candidate design and reporting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


def _resolve(root: Path, value: object) -> Path:
    path = Path(str(value))
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


@dataclass(frozen=True, slots=True)
class CandidateGenerationSpec:
    pool_size: int
    candidate_count: int
    seed: int
    elite_fraction: float
    novelty_quantiles: tuple[float, float]
    exact_tolerance: float
    strata: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class SurrogateSpec:
    model_names: tuple[str, ...]
    select_top: int
    tuning_table: Path
    seeds: tuple[int, ...]
    folds: int
    n_estimators: int
    min_samples_leaf: int
    max_features: float
    interval_quantile: float


@dataclass(frozen=True, slots=True)
class ExperimentSpec:
    independent_units_per_condition: int
    technical_tensile_replicates: int
    standardized_advancement_effect: float
    single_property_first: bool
    characterization_all: tuple[str, ...]
    characterization_selected: tuple[str, ...]
    phase_prescreen: bool


@dataclass(frozen=True, slots=True)
class PairedOutcomeSpec:
    dataset_id: str
    first_task: str
    second_task: str
    report_id: str


@dataclass(frozen=True, slots=True)
class ReportSpec:
    languages: tuple[str, ...]
    english_pdf: bool
    single_report_suffix: str
    pareto_report_suffix: str
    lifecycle_label: str
    validated_label: str


@dataclass(frozen=True, slots=True)
class NovelDesignConfig:
    project_root: Path
    analysis_config: Path
    literature_config: Path
    novelty_search_config: Path
    output_root: Path
    model_root: Path
    dpi: int
    generation: CandidateGenerationSpec
    surrogate: SurrogateSpec
    experiment: ExperimentSpec
    composition_only_datasets: tuple[str, ...]
    target_units: dict[str, str]
    paired_outcomes: tuple[PairedOutcomeSpec, ...]
    reporting: ReportSpec
    schema_version: int = 1

    def __post_init__(self) -> None:
        if self.schema_version != 1:
            raise ValueError("novel candidate design schema_version must be 1")
        if self.dpi != 600:
            raise ValueError("novel design figures must use 600 dpi")
        if self.generation.candidate_count != 3:
            raise ValueError("the report contract requires exactly three candidate roles")
        if self.generation.strata != ("robust", "mechanism", "frontier"):
            raise ValueError("candidate strata must be robust, mechanism, frontier in that order")
        low, high = self.generation.novelty_quantiles
        if not 0 < low < high < 1:
            raise ValueError("novelty_quantiles must be ordered inside (0, 1)")
        if self.generation.pool_size < 100:
            raise ValueError("candidate pool_size must be at least 100")
        if not 0 < self.generation.elite_fraction <= 1:
            raise ValueError("elite_fraction must be in (0, 1]")
        if self.surrogate.select_top < 1 or self.surrogate.select_top > len(
            self.surrogate.model_names
        ):
            raise ValueError("surrogate select_top is inconsistent with model_names")
        if self.surrogate.folds < 2 or not self.surrogate.seeds:
            raise ValueError("surrogate fitting requires folds >= 2 and at least one seed")
        if not 0.5 < self.surrogate.interval_quantile < 1:
            raise ValueError("interval_quantile must be in (0.5, 1)")
        if any(
            not str(task_id).strip() or not str(unit).strip()
            for task_id, unit in self.target_units.items()
        ):
            raise ValueError("target_units must contain non-empty task IDs and units")
        project = self.project_root.resolve()
        for path, name in ((self.output_root, "output_root"), (self.model_root, "model_root")):
            resolved = path.resolve()
            try:
                resolved.relative_to(project)
            except ValueError as exc:
                raise ValueError(f"{name} must be inside project_root") from exc
            if resolved == project:
                raise ValueError(f"{name} must be a strict descendant of project_root")
        if _is_relative_to(self.output_root, self.model_root) or _is_relative_to(
            self.model_root, self.output_root
        ):
            raise ValueError("output_root and model_root must not overlap")


def _tuple(raw: Any) -> tuple[str, ...]:
    if raw in (None, ""):
        return ()
    if isinstance(raw, str):
        return (raw,)
    return tuple(str(value) for value in raw)


def load_novel_design_config(path: str | Path) -> NovelDesignConfig:
    """Load the versioned novel-candidate configuration relative to the project root."""

    config_path = Path(path).resolve()
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    project_root = config_path.parents[2]
    generation_raw = raw.get("candidate_generation", {})
    surrogate_raw = raw.get("surrogate", {})
    experiment_raw = raw.get("experiment", {})
    reporting_raw = raw.get("reporting", {})
    novelty = tuple(
        float(value) for value in generation_raw.get("novelty_quantiles", (0.95, 0.99))
    )
    if len(novelty) != 2:
        raise ValueError("novelty_quantiles must contain exactly two values")
    generation = CandidateGenerationSpec(
        pool_size=int(generation_raw.get("pool_size", 6000)),
        candidate_count=int(generation_raw.get("candidate_count", 3)),
        seed=int(generation_raw.get("seed", 20260823)),
        elite_fraction=float(generation_raw.get("elite_fraction", 0.3)),
        novelty_quantiles=(novelty[0], novelty[1]),
        exact_tolerance=float(generation_raw.get("exact_tolerance", 1e-10)),
        strata=_tuple(generation_raw.get("strata", ("robust", "mechanism", "frontier"))),
    )
    surrogate = SurrogateSpec(
        model_names=_tuple(
            surrogate_raw.get(
                "model_names", ("sklearn_rf", "xgboost", "lightgbm", "catboost", "mlp")
            )
        ),
        select_top=int(surrogate_raw.get("select_top", 3)),
        tuning_table=_resolve(
            project_root,
            surrogate_raw.get(
                "tuning_table", "output/acquisition/model_comparison/model_tuning.csv"
            ),
        ),
        seeds=tuple(int(value) for value in surrogate_raw.get("seeds", (42, 43, 44, 45, 46))),
        folds=int(surrogate_raw.get("folds", 5)),
        n_estimators=int(surrogate_raw.get("n_estimators", 256)),
        min_samples_leaf=int(surrogate_raw.get("min_samples_leaf", 3)),
        max_features=float(surrogate_raw.get("max_features", 0.7)),
        interval_quantile=float(surrogate_raw.get("interval_quantile", 0.9)),
    )
    experiment = ExperimentSpec(
        independent_units_per_condition=int(
            experiment_raw.get("independent_units_per_condition", 3)
        ),
        technical_tensile_replicates=int(
            experiment_raw.get("technical_tensile_replicates", 2)
        ),
        standardized_advancement_effect=float(
            experiment_raw.get("standardized_advancement_effect", 0.2)
        ),
        single_property_first=bool(experiment_raw.get("single_property_first", True)),
        characterization_all=_tuple(
            experiment_raw.get("characterization_all", ("tensile", "XRD", "SEM", "EBSD"))
        ),
        characterization_selected=_tuple(
            experiment_raw.get("characterization_selected", ("TEM",))
        ),
        phase_prescreen=bool(experiment_raw.get("phase_prescreen", False)),
    )
    paired = tuple(
        PairedOutcomeSpec(
            dataset_id=str(item["dataset_id"]),
            first_task=str(item["first_task"]),
            second_task=str(item["second_task"]),
            report_id=str(item["report_id"]),
        )
        for item in raw.get("paired_outcomes", ())
    )
    reporting = ReportSpec(
        languages=_tuple(reporting_raw.get("languages", ("en", "zh"))),
        english_pdf=bool(reporting_raw.get("english_pdf", True)),
        single_report_suffix=str(
            reporting_raw.get("single_report_suffix", "novel_material_design_report")
        ),
        pareto_report_suffix=str(reporting_raw.get("pareto_report_suffix", "report")),
        lifecycle_label=str(reporting_raw.get("lifecycle_label", "candidate_material")),
        validated_label=str(reporting_raw.get("validated_label", "best_validated_material")),
    )
    return NovelDesignConfig(
        project_root=project_root,
        analysis_config=_resolve(project_root, raw.get("analysis_config", "all_tasks.yaml"))
        if Path(str(raw.get("analysis_config", "all_tasks.yaml"))).is_absolute()
        else (config_path.parent / str(raw.get("analysis_config", "all_tasks.yaml"))).resolve(),
        literature_config=_resolve(
            project_root,
            raw.get("literature_config", "novel_candidate_literature.yaml"),
        )
        if Path(
            str(raw.get("literature_config", "novel_candidate_literature.yaml"))
        ).is_absolute()
        else (
            config_path.parent
            / str(raw.get("literature_config", "novel_candidate_literature.yaml"))
        ).resolve(),
        novelty_search_config=_resolve(
            project_root,
            raw.get("novelty_search_config", "novel_candidate_novelty_search.yaml"),
        )
        if Path(
            str(
                raw.get(
                    "novelty_search_config", "novel_candidate_novelty_search.yaml"
                )
            )
        ).is_absolute()
        else (
            config_path.parent
            / str(
                raw.get(
                    "novelty_search_config", "novel_candidate_novelty_search.yaml"
                )
            )
        ).resolve(),
        output_root=_resolve(
            project_root,
            raw.get("output_root", "output/paper_figures/wax_causal_discovery/novel_design"),
        ),
        model_root=_resolve(
            project_root,
            raw.get("model_root", "models/wax_causal_discovery_novel_design"),
        ),
        dpi=int(raw.get("dpi", 600)),
        generation=generation,
        surrogate=surrogate,
        experiment=experiment,
        composition_only_datasets=_tuple(raw.get("composition_only_datasets", ())),
        target_units={str(key): str(value) for key, value in raw.get("target_units", {}).items()},
        paired_outcomes=paired,
        reporting=reporting,
        schema_version=int(raw.get("schema_version", 1)),
    )
