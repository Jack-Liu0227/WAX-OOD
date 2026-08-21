"""Task-specific raw-scale shift effects used by Supplementary Figures S15-S16."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

TASK_ORDER: tuple[str, ...] = (
    "al_uts",
    "hea_el",
    "hea_uts",
    "matbench_steel_ys",
    "steel_el",
    "steel_uts",
    "ti_el",
    "ti_uts",
)
TASK_LABELS: dict[str, str] = {
    "al_uts": "Al-UTS",
    "hea_el": "HEA-El",
    "hea_uts": "HEA-UTS",
    "matbench_steel_ys": "Matbench Steel-YS",
    "steel_el": "Steel-El",
    "steel_uts": "Steel-UTS",
    "ti_el": "Ti-El",
    "ti_uts": "Ti-UTS",
}
PREDICTORS: tuple[str, ...] = ("z_Rx", "z_Ry", "interaction_raw")
PREDICTOR_LABELS: dict[str, str] = {
    "z_Rx": r"$z(R_x)$",
    "z_Ry": r"$z(R_y)$",
    "interaction_raw": r"$z(R_x)z(R_y)$",
}
REQUIRED_COLUMNS = frozenset(
    {"task_id", "environment_id", "model_id", "Rx", "Ry", "nrmse"}
)

WX_COLOR = "#7C6CCF"
WY_COLOR = "#E28E2C"
INTERACTION_COLOR = "#59656B"
INK = "#20272B"
MID_GRAY = "#767676"
LIGHT_GRAY = "#D8D8D8"


@dataclass(frozen=True)
class RegressionFit:
    names: tuple[str, ...]
    coefficients: np.ndarray
    fitted: np.ndarray
    residuals: np.ndarray
    r2: float
    rank: int


@dataclass
class _ModelAnalysis:
    group_id: str
    task_id: str | None
    frame: pd.DataFrame
    fit: RegressionFit
    bootstrap_parameters: pd.DataFrame
    scaling: dict[str, dict[str, float]]
    task_levels: tuple[str, ...]
    model_levels: tuple[str, ...]
    seed: int


@dataclass
class TaskEffectBundle:
    model_runs: pd.DataFrame
    coefficients: pd.DataFrame
    bootstrap_coefficients: pd.DataFrame
    partial_effects: pd.DataFrame
    statistics: dict[str, object]


def configure_style() -> None:
    """Apply the restrained manuscript plotting style."""

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 6.2,
            "axes.labelsize": 6.2,
            "xtick.labelsize": 5.4,
            "ytick.labelsize": 5.4,
            "axes.linewidth": 0.65,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
        }
    )


def load_model_runs(path: Path) -> pd.DataFrame:
    """Load and validate the existing raw-NRMSE model-environment table."""

    if not path.is_file():
        raise FileNotFoundError(path)
    return validate_model_runs(pd.read_csv(path))


def validate_model_runs(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate the fixed 8-task, 80-environment, 12-model analysis contract."""

    missing = REQUIRED_COLUMNS.difference(frame.columns)
    if missing:
        raise ValueError(f"model-run table is missing columns: {sorted(missing)}")
    work = frame.copy()
    for field in ("task_id", "environment_id", "model_id"):
        work[field] = work[field].astype(str)
        if work[field].str.strip().eq("").any():
            raise ValueError(f"model-run table contains empty {field} values")
    for field in ("Rx", "Ry", "nrmse"):
        work[field] = pd.to_numeric(work[field], errors="raise")
    numeric = work[["Rx", "Ry", "nrmse"]].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("model-run table contains non-finite Rx, Ry, or NRMSE")
    if work[["Rx", "Ry"]].le(0).any().any() or work["nrmse"].lt(0).any():
        raise ValueError("Rx and Ry must be positive and NRMSE must be non-negative")
    actual_tasks = tuple(dict.fromkeys(work["task_id"]))
    if set(actual_tasks) != set(TASK_ORDER):
        raise ValueError(
            f"expected tasks {list(TASK_ORDER)}, found {sorted(set(actual_tasks))}"
        )
    if work.duplicated(["task_id", "environment_id", "model_id"]).any():
        raise ValueError("model-run table contains duplicate task/environment/model rows")
    if len(work) != 960:
        raise ValueError(f"expected 960 model-environment rows, found {len(work)}")

    task_rank = {task: index for index, task in enumerate(TASK_ORDER)}
    work["_task_rank"] = work["task_id"].map(task_rank)
    work = work.sort_values(
        ["_task_rank", "environment_id", "model_id"], kind="stable"
    ).drop(columns="_task_rank")
    reference_models: tuple[str, ...] | None = None
    for task_id in TASK_ORDER:
        task_rows = work[work["task_id"].eq(task_id)]
        environments = task_rows["environment_id"].drop_duplicates()
        if len(environments) != 10 or len(task_rows) != 120:
            raise ValueError(
                f"{task_id} must contain 10 environments and 120 rows; "
                f"found {len(environments)} environments and {len(task_rows)} rows"
            )
        counts = task_rows.groupby("environment_id")["model_id"].nunique()
        if not counts.eq(12).all():
            raise ValueError(f"{task_id} does not contain 12 models in every environment")
        models = tuple(sorted(task_rows["model_id"].unique()))
        if reference_models is None:
            reference_models = models
        elif models != reference_models:
            raise ValueError("the 12-model set is not identical across tasks")
        for field in ("Rx", "Ry"):
            spread = task_rows.groupby("environment_id")[field].agg(
                lambda values: float(values.max() - values.min())
            )
            if spread.gt(1e-12).any():
                raise ValueError(f"{field} varies across models within one environment")
    return work.reset_index(drop=True)


def _environment_table(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[["task_id", "environment_id", "Rx", "Ry"]].drop_duplicates(
        ["task_id", "environment_id"]
    ).reset_index(drop=True)


def _standardize(
    frame: pd.DataFrame,
    *,
    task_specific: bool,
) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    environments = _environment_table(frame)
    output = frame.drop(columns=[*PREDICTORS], errors="ignore").copy()
    scaling: dict[str, dict[str, float]] = {}
    standardized_groups: list[pd.DataFrame] = []
    groups = (
        environments.groupby("task_id", sort=False)
        if task_specific
        else [("pooled", environments)]
    )
    for group_id, group in groups:
        rows = group.copy()
        values: dict[str, float] = {}
        for field in ("Rx", "Ry"):
            mean = float(rows[field].mean())
            std = float(rows[field].std(ddof=0))
            if not np.isfinite(std) or std <= 0:
                raise ValueError(f"cannot standardize {field} for {group_id}: SD={std}")
            rows[f"z_{field}"] = (rows[field] - mean) / std
            values[f"{field}_mean"] = mean
            values[f"{field}_std"] = std
        scaling[str(group_id)] = values
        standardized_groups.append(rows)
    standardized = pd.concat(standardized_groups, ignore_index=True)
    output = output.merge(
        standardized[["task_id", "environment_id", "z_Rx", "z_Ry"]],
        on=["task_id", "environment_id"],
        how="left",
        validate="many_to_one",
    )
    output["interaction_raw"] = output["z_Rx"] * output["z_Ry"]
    return output, scaling


def _design_matrix(
    frame: pd.DataFrame,
    task_levels: Sequence[str],
    model_levels: Sequence[str],
) -> tuple[np.ndarray, tuple[str, ...]]:
    arrays: list[np.ndarray] = [np.ones(len(frame), dtype=float)]
    names: list[str] = ["Intercept"]
    for predictor in PREDICTORS:
        arrays.append(frame[predictor].to_numpy(dtype=float))
        names.append(predictor)
    for task_id in task_levels[1:]:
        arrays.append(frame["task_id"].eq(task_id).to_numpy(dtype=float))
        names.append(f"task[{task_id}]")
    for model_id in model_levels[1:]:
        arrays.append(frame["model_id"].eq(model_id).to_numpy(dtype=float))
        names.append(f"model[{model_id}]")
    return np.column_stack(arrays), tuple(names)


def _fit_regression(
    frame: pd.DataFrame,
    task_levels: Sequence[str],
    model_levels: Sequence[str],
) -> RegressionFit:
    matrix, names = _design_matrix(frame, task_levels, model_levels)
    target = frame["nrmse"].to_numpy(dtype=float)
    rank = int(np.linalg.matrix_rank(matrix))
    if rank != matrix.shape[1]:
        raise ValueError(
            f"full-data design is rank deficient: rank={rank}, columns={matrix.shape[1]}"
        )
    coefficients = np.linalg.lstsq(matrix, target, rcond=None)[0]
    fitted = matrix @ coefficients
    residuals = target - fitted
    total = float(np.sum((target - target.mean()) ** 2))
    r2 = 1.0 - float(np.sum(residuals**2)) / total
    return RegressionFit(names, coefficients, fitted, residuals, r2, rank)


def _bootstrap_parameters(
    frame: pd.DataFrame,
    task_levels: Sequence[str],
    model_levels: Sequence[str],
    replicates: int,
    seed: int,
    *,
    stratify_by_task: bool,
) -> pd.DataFrame:
    matrix, names = _design_matrix(frame, task_levels, model_levels)
    target = frame["nrmse"].to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    tasks = tuple(task_levels) if stratify_by_task else (str(frame["task_id"].iloc[0]),)
    environment_ids: dict[str, np.ndarray] = {}
    row_groups: dict[tuple[str, str], np.ndarray] = {}
    for task_id in tasks:
        task_mask = frame["task_id"].eq(task_id).to_numpy()
        values = frame.loc[task_mask, "environment_id"].drop_duplicates().to_numpy()
        environment_ids[task_id] = values
        for environment_id in values:
            row_groups[(task_id, str(environment_id))] = np.flatnonzero(
                task_mask & frame["environment_id"].eq(environment_id).to_numpy()
            )

    coefficient_rows = np.full((replicates, len(names)), np.nan, dtype=float)
    ranks = np.empty(replicates, dtype=int)
    unique_counts = np.empty(replicates, dtype=int)
    for replicate in range(replicates):
        selected: list[np.ndarray] = []
        unique_keys: set[tuple[str, str]] = set()
        for task_id in tasks:
            choices = environment_ids[task_id]
            sampled = rng.choice(choices, size=len(choices), replace=True)
            for environment_id in sampled:
                key = (task_id, str(environment_id))
                unique_keys.add(key)
                selected.append(row_groups[key])
        rows = np.concatenate(selected)
        sample_matrix = matrix[rows]
        rank = int(np.linalg.matrix_rank(sample_matrix))
        ranks[replicate] = rank
        unique_counts[replicate] = len(unique_keys)
        if rank == matrix.shape[1]:
            coefficient_rows[replicate] = np.linalg.lstsq(
                sample_matrix, target[rows], rcond=None
            )[0]
    output = pd.DataFrame(coefficient_rows, columns=names)
    output.insert(0, "replicate", np.arange(replicates, dtype=int))
    output.insert(1, "full_rank", ranks == matrix.shape[1])
    output.insert(2, "rank", ranks)
    output.insert(3, "matrix_columns", matrix.shape[1])
    output.insert(4, "unique_environment_count", unique_counts)
    return output


def _reference_vector(
    frame: pd.DataFrame,
    task_levels: Sequence[str],
    model_levels: Sequence[str],
) -> tuple[np.ndarray, tuple[str, ...]]:
    matrix, names = _design_matrix(frame, task_levels, model_levels)
    reference = matrix.mean(axis=0)
    reference[names.index("Intercept")] = 1.0
    for predictor in PREDICTORS:
        reference[names.index(predictor)] = 0.0
    return reference, names


def _analyze_model(
    frame: pd.DataFrame,
    group_id: str,
    task_id: str | None,
    scaling: dict[str, dict[str, float]],
    task_levels: tuple[str, ...],
    bootstrap_replicates: int,
    seed: int,
    min_valid_bootstrap: int,
) -> _ModelAnalysis:
    model_levels = tuple(sorted(frame["model_id"].unique()))
    fit = _fit_regression(frame, task_levels, model_levels)
    bootstrap = _bootstrap_parameters(
        frame,
        task_levels,
        model_levels,
        bootstrap_replicates,
        seed,
        stratify_by_task=task_id is None,
    )
    valid = int(bootstrap["full_rank"].sum())
    if valid < min_valid_bootstrap:
        raise ValueError(
            f"{group_id} has only {valid}/{bootstrap_replicates} full-rank bootstrap replicates"
        )
    return _ModelAnalysis(
        group_id=group_id,
        task_id=task_id,
        frame=frame,
        fit=fit,
        bootstrap_parameters=bootstrap,
        scaling=scaling,
        task_levels=task_levels,
        model_levels=model_levels,
        seed=seed,
    )


def _bootstrap_p(values: np.ndarray) -> float:
    return float(min(1.0, 2.0 * min(np.mean(values <= 0), np.mean(values >= 0))))


def _coefficient_table(analyses: Sequence[_ModelAnalysis]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for analysis in analyses:
        valid = analysis.bootstrap_parameters[analysis.bootstrap_parameters["full_rank"]]
        for predictor in PREDICTORS:
            values = valid[predictor].to_numpy(dtype=float)
            index = analysis.fit.names.index(predictor)
            rows.append(
                {
                    "group_id": analysis.group_id,
                    "task_id": analysis.task_id or "pooled",
                    "task_label": (
                        TASK_LABELS[analysis.task_id]
                        if analysis.task_id is not None
                        else "Pooled overview"
                    ),
                    "predictor": predictor,
                    "predictor_label": PREDICTOR_LABELS[predictor],
                    "estimate": float(analysis.fit.coefficients[index]),
                    "ci_low": float(np.quantile(values, 0.025)),
                    "ci_high": float(np.quantile(values, 0.975)),
                    "bootstrap_p": _bootstrap_p(values),
                    "bootstrap_replicates": len(analysis.bootstrap_parameters),
                    "valid_bootstrap_replicates": len(valid),
                    "rank_deficient_replicates": int(
                        (~analysis.bootstrap_parameters["full_rank"]).sum()
                    ),
                    "environment_count": int(
                        analysis.frame["environment_id"].nunique()
                    ),
                    "model_count": int(analysis.frame["model_id"].nunique()),
                    "model_run_count": len(analysis.frame),
                    "r2": analysis.fit.r2,
                    "standardization_scope": (
                        "80 pooled environments"
                        if analysis.task_id is None
                        else "10 environments within task"
                    ),
                }
            )
    return pd.DataFrame.from_records(rows)


def _bootstrap_export_table(analyses: Sequence[_ModelAnalysis]) -> pd.DataFrame:
    groups: list[pd.DataFrame] = []
    for analysis in analyses:
        output = analysis.bootstrap_parameters[
            [
                "replicate",
                "full_rank",
                "rank",
                "matrix_columns",
                "unique_environment_count",
                *PREDICTORS,
            ]
        ].copy()
        reference, names = _reference_vector(
            analysis.frame, analysis.task_levels, analysis.model_levels
        )
        coefficient_matrix = analysis.bootstrap_parameters[list(names)].to_numpy(
            dtype=float
        )
        output["reference_prediction"] = coefficient_matrix @ reference
        output.insert(0, "group_id", analysis.group_id)
        output.insert(1, "task_id", analysis.task_id or "pooled")
        output.insert(2, "seed", analysis.seed)
        groups.append(output)
    return pd.concat(groups, ignore_index=True)


def _partial_effect_table(
    analyses: Sequence[_ModelAnalysis],
    grid_points: int,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    task_analyses = [analysis for analysis in analyses if analysis.task_id is not None]
    for panel_index, analysis in enumerate(task_analyses):
        task_id = str(analysis.task_id)
        scaling = analysis.scaling[task_id]
        reference, names = _reference_vector(
            analysis.frame, analysis.task_levels, analysis.model_levels
        )
        valid = analysis.bootstrap_parameters[analysis.bootstrap_parameters["full_rank"]]
        bootstrap_values = valid[list(names)].to_numpy(dtype=float)
        for predictor, raw_field, other in (
            ("z_Rx", "Rx", "z_Ry"),
            ("z_Ry", "Ry", "z_Rx"),
        ):
            raw_values = (
                analysis.frame[["environment_id", raw_field]]
                .drop_duplicates("environment_id")[raw_field]
                .to_numpy(dtype=float)
            )
            raw_grid = np.linspace(
                np.quantile(raw_values, 0.05),
                np.quantile(raw_values, 0.95),
                grid_points,
            )
            mean = scaling[f"{raw_field}_mean"]
            std = scaling[f"{raw_field}_std"]
            z_grid = (raw_grid - mean) / std
            for raw_value, z_value in zip(raw_grid, z_grid):
                vector = reference.copy()
                vector[names.index(predictor)] = z_value
                vector[names.index(other)] = 0.0
                vector[names.index("interaction_raw")] = 0.0
                predictions = bootstrap_values @ vector
                rows.append(
                    {
                        "panel": chr(ord("a") + panel_index),
                        "task_id": task_id,
                        "task_label": TASK_LABELS[task_id],
                        "predictor": predictor,
                        "raw_field": raw_field,
                        "severity_ratio": float(raw_value),
                        "standardized_value": float(z_value),
                        "estimate": float(vector @ analysis.fit.coefficients),
                        "ci_low": float(np.quantile(predictions, 0.025)),
                        "ci_high": float(np.quantile(predictions, 0.975)),
                        "environment_count": 10,
                        "model_count": 12,
                        "valid_bootstrap_replicates": len(valid),
                    }
                )
    return pd.DataFrame.from_records(rows)


def analyze_task_effects(
    frame: pd.DataFrame,
    *,
    bootstrap_replicates: int = 2000,
    seed: int = 42,
    min_valid_bootstrap: int = 1900,
    grid_points: int = 80,
) -> TaskEffectBundle:
    """Fit pooled and task-specific raw-NRMSE models and derive plotting data."""

    if bootstrap_replicates < 20:
        raise ValueError("bootstrap_replicates must be at least 20")
    if not 1 <= min_valid_bootstrap <= bootstrap_replicates:
        raise ValueError("min_valid_bootstrap must be within the requested replicate count")
    if grid_points < 20:
        raise ValueError("grid_points must be at least 20")
    validated = validate_model_runs(frame)
    pooled_frame, pooled_scaling = _standardize(validated, task_specific=False)
    pooled = _analyze_model(
        pooled_frame,
        "pooled",
        None,
        pooled_scaling,
        TASK_ORDER,
        bootstrap_replicates,
        seed,
        min_valid_bootstrap,
    )
    analyses: list[_ModelAnalysis] = [pooled]
    task_scaling: dict[str, dict[str, float]] = {}
    for task_index, task_id in enumerate(TASK_ORDER):
        task_rows = validated[validated["task_id"].eq(task_id)].copy()
        standardized, scaling = _standardize(task_rows, task_specific=True)
        task_scaling[task_id] = scaling[task_id]
        analyses.append(
            _analyze_model(
                standardized,
                task_id,
                task_id,
                scaling,
                (task_id,),
                bootstrap_replicates,
                seed + 100 + task_index,
                min_valid_bootstrap,
            )
        )

    coefficients = _coefficient_table(analyses)
    bootstrap = _bootstrap_export_table(analyses)
    partial_effects = _partial_effect_table(analyses, grid_points)
    if len(partial_effects) != len(TASK_ORDER) * 2 * grid_points:
        raise AssertionError("partial-effect table has an unexpected row count")
    task_statistics: dict[str, object] = {}
    for analysis in analyses[1:]:
        task_id = str(analysis.task_id)
        task_coefficients = coefficients[coefficients["task_id"].eq(task_id)]
        task_partial = partial_effects[partial_effects["task_id"].eq(task_id)]
        task_statistics[task_id] = {
            "label": TASK_LABELS[task_id],
            "seed": analysis.seed,
            "environment_count": 10,
            "model_count": 12,
            "model_run_count": 120,
            "scaling": task_scaling[task_id],
            "r2": analysis.fit.r2,
            "rank_deficient_bootstrap_replicates": int(
                (~analysis.bootstrap_parameters["full_rank"]).sum()
            ),
            "negative_partial_prediction_count": int(
                task_partial[["estimate", "ci_low", "ci_high"]].lt(0).sum().sum()
            ),
            "coefficients": task_coefficients[
                ["predictor", "estimate", "ci_low", "ci_high", "bootstrap_p"]
            ].to_dict(orient="records"),
        }
    pooled_coefficients = coefficients[coefficients["task_id"].eq("pooled")]
    statistics: dict[str, object] = {
        "scale": "raw",
        "target": "NRMSE",
        "formula": (
            "NRMSE ~ z(Rx) + z(Ry) + z(Rx)*z(Ry) + model "
            "(task-specific); pooled model also includes task fixed effects"
        ),
        "source_rows": len(validated),
        "task_count": len(TASK_ORDER),
        "environment_count": 80,
        "environments_per_task": 10,
        "model_count": 12,
        "model_runs_per_task": 120,
        "bootstrap_replicates": bootstrap_replicates,
        "minimum_valid_bootstrap_replicates": min_valid_bootstrap,
        "bootstrap_unit": "split environment; all 12 model rows retained together",
        "standardization_ddof": 0,
        "partial_effect_grid_points": grid_points,
        "pooled": {
            "seed": seed,
            "scaling": pooled_scaling["pooled"],
            "r2": pooled.fit.r2,
            "rank_deficient_bootstrap_replicates": int(
                (~pooled.bootstrap_parameters["full_rank"]).sum()
            ),
            "coefficients": pooled_coefficients[
                ["predictor", "estimate", "ci_low", "ci_high", "bootstrap_p"]
            ].to_dict(orient="records"),
        },
        "tasks": task_statistics,
        "figure_contract": {
            "core_conclusion": (
                "Task-specific estimates test whether the pooled target-shift effect is "
                "directionally consistent or concentrated in a subset of tasks."
            ),
            "archetype": "quantitative grid",
            "figure_s15": "task-specific absolute partial effects",
            "figure_s16": "pooled-versus-task coefficient comparison",
        },
    }
    return TaskEffectBundle(
        model_runs=validated,
        coefficients=coefficients,
        bootstrap_coefficients=bootstrap,
        partial_effects=partial_effects,
        statistics=statistics,
    )


def render_task_partial_effects(bundle: TaskEffectBundle) -> plt.Figure:
    """Render the 8-row task-specific partial-effect grid for Figure S15."""

    configure_style()
    figure, axes = plt.subplots(
        len(TASK_ORDER),
        2,
        figsize=(183 / 25.4, 235 / 25.4),
        sharey="row",
    )
    for row_index, task_id in enumerate(TASK_ORDER):
        task_rows = bundle.partial_effects[bundle.partial_effects["task_id"].eq(task_id)]
        row_limits: list[float] = []
        for column_index, (predictor, color) in enumerate(
            (("z_Rx", WX_COLOR), ("z_Ry", WY_COLOR))
        ):
            axis = axes[row_index, column_index]
            rows = task_rows[task_rows["predictor"].eq(predictor)]
            x = rows["severity_ratio"].to_numpy(dtype=float)
            estimate = rows["estimate"].to_numpy(dtype=float)
            low = rows["ci_low"].to_numpy(dtype=float)
            high = rows["ci_high"].to_numpy(dtype=float)
            axis.fill_between(x, low, high, color=color, alpha=0.18, linewidth=0)
            axis.plot(x, estimate, color=color, linewidth=1.25)
            axis.grid(axis="y", color=LIGHT_GRAY, linewidth=0.45, alpha=0.7)
            axis.tick_params(length=2.5, width=0.55)
            row_limits.extend([float(low.min()), float(high.max()), *estimate.tolist()])
            if row_index == len(TASK_ORDER) - 1:
                axis.set_xlabel(r"$R_x$" if predictor == "z_Rx" else r"$R_y$")
        lower = min(row_limits)
        upper = max(row_limits)
        padding = max(0.04 * (upper - lower), 0.02)
        axes[row_index, 0].set_ylim(lower - padding, upper + padding)
        axes[row_index, 0].text(
            -0.24,
            1.02,
            chr(ord("a") + row_index),
            transform=axes[row_index, 0].transAxes,
            fontsize=8,
            fontweight="bold",
            va="bottom",
        )
        axes[row_index, 0].text(
            -0.15,
            1.02,
            TASK_LABELS[task_id],
            transform=axes[row_index, 0].transAxes,
            fontsize=6.5,
            fontweight="bold",
            va="bottom",
        )
    figure.text(0.32, 0.987, r"Covariate severity, $R_x$", ha="center", va="top")
    figure.text(0.76, 0.987, r"Target severity, $R_y$", ha="center", va="top")
    figure.supylabel("Predicted NRMSE", x=0.035, fontsize=6.5)
    figure.subplots_adjust(
        left=0.15,
        right=0.985,
        top=0.965,
        bottom=0.055,
        hspace=0.58,
        wspace=0.18,
    )
    return figure


def render_task_coefficient_forest(bundle: TaskEffectBundle) -> plt.Figure:
    """Render pooled and task-specific coefficients for Figure S16."""

    configure_style()
    figure, axes = plt.subplots(
        1,
        3,
        figsize=(183 / 25.4, 110 / 25.4),
        sharey=True,
    )
    group_order = ("pooled", *TASK_ORDER)
    labels = ["Pooled overview", *(TASK_LABELS[task] for task in TASK_ORDER)]
    colors = (WX_COLOR, WY_COLOR, INTERACTION_COLOR)
    axis_labels = (
        r"Effect of $z(R_x)$ on NRMSE",
        r"Effect of $z(R_y)$ on NRMSE",
        r"Effect of $z(R_x)z(R_y)$ on NRMSE",
    )
    y = np.arange(len(group_order), dtype=float)
    for panel_index, (axis, predictor, color, axis_label) in enumerate(
        zip(axes, PREDICTORS, colors, axis_labels)
    ):
        rows = (
            bundle.coefficients[bundle.coefficients["predictor"].eq(predictor)]
            .set_index("group_id")
            .loc[list(group_order)]
        )
        for row_index, (_, row) in enumerate(rows.iterrows()):
            marker = "D" if row_index == 0 else "o"
            size = 4.2 if row_index == 0 else 3.5
            axis.errorbar(
                float(row["estimate"]),
                y[row_index],
                xerr=np.array(
                    [
                        [float(row["estimate"] - row["ci_low"])],
                        [float(row["ci_high"] - row["estimate"])],
                    ]
                ),
                fmt=marker,
                color=color if row_index == 0 else INK,
                ecolor=color if row_index == 0 else MID_GRAY,
                markerfacecolor=color if row_index == 0 else "white",
                markeredgewidth=0.75,
                markersize=size,
                elinewidth=0.8,
                capsize=1.8,
                zorder=3,
            )
        axis.axvline(0.0, color=INK, linewidth=0.7, linestyle=(0, (3, 2)), zorder=1)
        axis.grid(axis="y", color=LIGHT_GRAY, linewidth=0.45, alpha=0.65)
        axis.set_xlabel(axis_label)
        axis.tick_params(length=2.5, width=0.55)
        axis.text(
            -0.11,
            1.03,
            chr(ord("a") + panel_index),
            transform=axis.transAxes,
            fontsize=8,
            fontweight="bold",
            va="bottom",
        )
    axes[0].set_yticks(y, labels)
    axes[0].invert_yaxis()
    for axis in axes[1:]:
        axis.tick_params(labelleft=False)
    figure.subplots_adjust(left=0.20, right=0.985, top=0.95, bottom=0.14, wspace=0.30)
    return figure


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(
        prefix=f"{path.stem}_", suffix=path.suffix, dir=path.parent
    )
    os.close(handle)
    temporary = Path(temporary_name)
    try:
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(
        prefix=f"{path.stem}_", suffix=path.suffix, dir=path.parent
    )
    os.close(handle)
    temporary = Path(temporary_name)
    try:
        frame.to_csv(temporary, index=False, encoding="utf-8-sig")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_save_figure(figure: plt.Figure, path: Path, dpi: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(
        prefix=f"{path.stem}_", suffix=".png", dir=path.parent
    )
    os.close(handle)
    temporary = Path(temporary_name)
    try:
        figure.savefig(
            temporary,
            format="png",
            dpi=dpi,
            facecolor="white",
            bbox_inches=None,
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _coefficient_sentence(row: pd.Series) -> str:
    estimate = float(row["estimate"])
    low = float(row["ci_low"])
    high = float(row["ci_high"])
    return f"{estimate:.3f} (95% CI {low:.3f} to {high:.3f})"


def build_legend(bundle: TaskEffectBundle) -> str:
    """Build self-contained English legends for the two supplementary figures."""

    del bundle
    figure_s15 = (
        "**Supplementary Figure S15 | Task-specific partial effects of shift "
        "severity on raw-scale prediction error.** **a-h,** Separate ordinary "
        "least-squares models for Al-UTS, HEA-El, HEA-UTS, Matbench Steel-YS, "
        "Steel-El, Steel-UTS, Ti-El and Ti-UTS. Purple curves vary $R_x$ while "
        "$R_y$ is fixed at its task-specific standardized mean; orange curves "
        "vary $R_y$ while $R_x$ is fixed at its task-specific standardized mean. "
        "The interaction is therefore zero, and model fixed effects are averaged "
        "equally across the 12 models. Lines show absolute predicted NRMSE and "
        "bands show percentile 95% confidence intervals from 2,000 "
        "environment-cluster bootstrap replicates. Each task contains 10 "
        "non-Random-CV OOD environments and 120 model-environment records. "
        "The two axes within a task share a y-scale; y-scales differ across tasks."
    )
    figure_s16 = (
        "**Supplementary Figure S16 | Pooled and task-specific adjusted shift "
        "coefficients.** **a,** Standardized $R_x$ coefficient. **b,** Standardized "
        "$R_y$ coefficient. **c,** $R_x$-by-$R_y$ interaction coefficient. Points "
        "show ordinary least-squares estimates on raw NRMSE and horizontal lines "
        "show percentile 95% confidence intervals from 2,000 split-environment "
        "cluster-bootstrap replicates; the dashed line denotes zero. The pooled "
        "model includes task and model fixed effects across 80 environments, "
        "whereas each task-specific model includes model fixed effects across 10 "
        "environments. Pooled predictors are standardized over all 80 environments "
        "and task-specific predictors within each task, so coefficients compare "
        "direction and stability rather than an identical raw change in severity."
    )
    return (
        f"{figure_s15}\n\n{figure_s16}\n\n"
        "Source data are provided in the accompanying CSV files.\n"
    )


def _task_interpretation(rows: pd.DataFrame) -> str:
    statements: list[str] = []
    for predictor in PREDICTORS:
        row = rows[rows["predictor"].eq(predictor)].iloc[0]
        label = {
            "z_Rx": "$R_x$",
            "z_Ry": "$R_y$",
            "interaction_raw": "交互项",
        }[predictor]
        low = float(row["ci_low"])
        high = float(row["ci_high"])
        if low > 0:
            conclusion = "呈稳定正向关联"
        elif high < 0:
            conclusion = "呈稳定负向关联"
        else:
            conclusion = "95%区间跨0，方向不稳定"
        statements.append(f"{label}={_coefficient_sentence(row)}，{conclusion}")
    return "；".join(statements) + "。"


def build_chinese_analysis(bundle: TaskEffectBundle) -> str:
    """Build a concise, data-driven Chinese analysis document."""

    lines = [
        "# Figure 2b逐任务原始尺度效应分析",
        "",
        "![Figure S15](figure_s15_task_partial_effects_raw.png)",
        "",
        "![Figure S16](figure_s16_task_coefficients_raw.png)",
        "",
        "## 分析目的",
        "",
        "正文Figure 2b给出80个OOD环境的pooled结果。本分析将同一模型分别拟合到8个任务，判断总体$R_y$效应是否跨任务方向一致，或主要由少数任务驱动。",
        "",
        "## 模型与推断单位",
        "",
        r"每个任务拟合 $\mathrm{NRMSE}_{em}=\alpha_t+\beta_{x,t}z_t(R_{x,e})+\beta_{y,t}z_t(R_{y,e})+\beta_{xy,t}z_t(R_{x,e})z_t(R_{y,e})+\gamma_{m,t}+\varepsilon_{em}$。",
        "",
        r"标准化为 $z_t(q_e)=(q_e-\bar q_t)/s_{q,t}$，均值和总体标准差只由该任务的10个独立环境计算。每个环境的12个模型记录整体进入2,000次cluster bootstrap，因此有效偏移信息量是10个环境，而不是120行。",
        "",
        "## Figure S15",
        "",
        "左列在$R_y$固定为任务内均值时改变$R_x$；右列在$R_x$固定为任务内均值时改变$R_y$。曲线是12个模型固定效应等权平均后的绝对预测NRMSE，阴影为环境bootstrap 95%区间。每一行左右图共享y轴，但不同任务的y轴范围不同。线性OLS没有非负约束，因此若区间进入负值会原样保留。",
        "",
        "## Figure S16",
        "",
        "森林图直接比较pooled与逐任务系数。点在0右侧表示偏移增大与NRMSE升高相关，左侧表示与NRMSE降低相关；只有95%区间不跨0时，方向才在环境重采样下稳定。pooled和task系数使用不同标准化范围，因此主要比较方向与稳定性，不应解释为相同原始$R$增量的效应。",
        "",
        "## 数值结果",
        "",
        "| 分析 | $z(R_x)$ | $z(R_y)$ | 交互项 | $R^2$ |",
        "|---|---:|---:|---:|---:|",
    ]
    for group_id in ("pooled", *TASK_ORDER):
        rows = bundle.coefficients[bundle.coefficients["group_id"].eq(group_id)]
        label = "Pooled overview" if group_id == "pooled" else TASK_LABELS[group_id]
        lookup = rows.set_index("predictor")
        lines.append(
            "| "
            + " | ".join(
                [
                    label,
                    _coefficient_sentence(lookup.loc["z_Rx"]),
                    _coefficient_sentence(lookup.loc["z_Ry"]),
                    _coefficient_sentence(lookup.loc["interaction_raw"]),
                    f"{float(rows['r2'].iloc[0]):.3f}",
                ]
            )
            + " |"
        )
    lines.extend(["", "## 逐任务解读", ""])
    for task_id in TASK_ORDER:
        rows = bundle.coefficients[bundle.coefficients["task_id"].eq(task_id)]
        lines.append(f"- **{TASK_LABELS[task_id]}**：{_task_interpretation(rows)}")
    lines.extend(
        [
            "",
            "## 解释边界",
            "",
            "单任务只有10个独立OOD环境，置信区间通常明显宽于pooled结果。单任务区间跨0不能否定80个环境pooled模型中的总体效应，也不能证明严格无关联。该分析描述分布偏移与预测误差的调整后关联，不提供因果证据。",
            "",
        ]
    )
    return "\n".join(lines)


def _validate_png(path: Path, expected_dpi: int) -> None:
    with Image.open(path) as image:
        image.verify()
    with Image.open(path) as image:
        if image.width <= 0 or image.height <= 0:
            raise ValueError(f"empty PNG dimensions: {path}")
        dpi = image.info.get("dpi")
        if dpi is None or any(abs(float(value) - expected_dpi) > 1.0 for value in dpi):
            raise ValueError(f"unexpected PNG DPI for {path}: {dpi}")
        if image.convert("L").getextrema()[0] == image.convert("L").getextrema()[1]:
            raise ValueError(f"blank PNG: {path}")


def export_task_effects(
    bundle: TaskEffectBundle,
    output_dir: Path,
    *,
    dpi: int = 600,
) -> list[Path]:
    """Write PNG-only figures, source data, statistics, and analysis documents."""

    if dpi < 300:
        raise ValueError("publication export DPI must be at least 300")
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "partial_figure": output_dir / "figure_s15_task_partial_effects_raw.png",
        "forest_figure": output_dir / "figure_s16_task_coefficients_raw.png",
        "partial_csv": output_dir / "task_partial_effects_raw.csv",
        "coefficients_csv": output_dir / "task_coefficients_raw.csv",
        "bootstrap_csv": output_dir / "task_bootstrap_coefficients_raw.csv",
        "statistics": output_dir / "task_effect_statistics_raw.json",
        "legend": output_dir / "figure2_task_effects_legend.md",
        "analysis": output_dir / "figure2_task_effects_analysis_zh.md",
    }
    partial_figure = render_task_partial_effects(bundle)
    forest_figure = render_task_coefficient_forest(bundle)
    try:
        _atomic_save_figure(partial_figure, outputs["partial_figure"], dpi)
        _atomic_save_figure(forest_figure, outputs["forest_figure"], dpi)
    finally:
        plt.close(partial_figure)
        plt.close(forest_figure)
    _atomic_write_csv(bundle.partial_effects, outputs["partial_csv"])
    _atomic_write_csv(bundle.coefficients, outputs["coefficients_csv"])
    _atomic_write_csv(bundle.bootstrap_coefficients, outputs["bootstrap_csv"])
    _atomic_write_text(
        outputs["statistics"],
        json.dumps(bundle.statistics, indent=2, ensure_ascii=False) + "\n",
    )
    _atomic_write_text(outputs["legend"], build_legend(bundle))
    _atomic_write_text(outputs["analysis"], build_chinese_analysis(bundle))
    _validate_png(outputs["partial_figure"], dpi)
    _validate_png(outputs["forest_figure"], dpi)
    forbidden = {".pdf", ".svg", ".tif", ".tiff", ".eps"}
    unexpected = [path for path in output_dir.iterdir() if path.suffix.lower() in forbidden]
    if unexpected:
        raise ValueError(f"non-PNG figure exports found: {unexpected}")
    return list(outputs.values())
