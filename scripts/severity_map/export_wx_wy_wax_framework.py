"""Build a publication-grade Wx-Wy-WaX conceptual and empirical figure.

The script joins the Pure OOD severity map (Wx/Wy), model predictions from the
WaX DuckDB, and per-feature WaX attributions.  All quantitative panels are
computed from real data; the schematic panel introduces notation only.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import gridspec
from matplotlib.patches import FancyBboxPatch, Rectangle
from scipy.stats import false_discovery_control, pearsonr, spearmanr


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ANALYSIS_ID = "wax_v2_p1_q2_cc_train_standard_median_vfa0_vfr1e-08_exact_i1000000"
DEFAULT_SEVERITY_CSV = PROJECT_ROOT / "output" / "yx_severity_map" / "csv" / "yx_split_distances.csv"
DEFAULT_DB = PROJECT_ROOT / "wax_error_relationship" / "data" / "results.duckdb"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "output" / "paper_figures" / "wx_wy_wax_framework"

TASK_MAP = {
    "Al-UTS": "al_uts",
    "HEA-El": "hea_el",
    "HEA-UTS": "hea_uts",
    "Matbench Steel-YS": "matbench_steel_ys",
    "Steel-El": "steel_el",
    "Steel-UTS": "steel_uts",
    "Ti-El": "ti_el",
    "Ti-UTS": "ti_uts",
}
TASK_ORDER = tuple(TASK_MAP.values())
TASK_LABELS = {
    "al_uts": "Al-UTS",
    "hea_el": "HEA-El",
    "hea_uts": "HEA-UTS",
    "matbench_steel_ys": "Matbench Steel-YS",
    "steel_el": "Steel-El",
    "steel_uts": "Steel-UTS",
    "ti_el": "Ti-El",
    "ti_uts": "Ti-UTS",
}

METHODS = (
    ("random_cv", "RandCV", "#7884B4", "o"),
    ("target_extrapolation", "Extra.", "#E28E2C", "s"),
    ("loco", "LOCO", "#7C6CCF", "^"),
    ("sparse_x_single", "SX-sgl", "#42949E", "D"),
    ("sparse_x_cluster", "SX-cls", "#0F4D92", "P"),
    ("sparse_y_single", "SY-sgl", "#D9544D", "v"),
    ("sparse_y_cluster", "SY-cls", "#9A4D8E", "X"),
)
METHOD_LABEL = {strategy: label for strategy, label, _, _ in METHODS}
METHOD_COLOR = {strategy: color for strategy, _, color, _ in METHODS}
METHOD_MARKER = {strategy: marker for strategy, _, _, marker in METHODS}
METHOD_RANK = {strategy: index for index, (strategy, _, _, _) in enumerate(METHODS)}

WX_COLOR = "#7C6CCF"
WY_COLOR = "#E28E2C"
ERROR_COLOR = "#315A78"
INK = "#20272B"
MID_GRAY = "#767676"
LIGHT_GRAY = "#D8D8D8"
PALE_BLUE = "#EAF1F7"
PALE_ORANGE = "#FCF0E3"
PALE_PURPLE = "#F1EDF9"

MAIN_PREDICTORS = ("z_log_Rx", "z_log_Ry", "interaction")
EXTENDED_PREDICTORS = (
    "z_log_Rx",
    "z_log_Ry",
    "z_pattern_distance",
    "z_hhi",
    "z_top1_share",
    "z_composition_share",
    "interaction",
)


@dataclass(frozen=True)
class RegressionResult:
    names: tuple[str, ...]
    coefficients: np.ndarray
    fitted: np.ndarray
    residuals: np.ndarray
    r2: float


@dataclass
class AnalysisBundle:
    environments: pd.DataFrame
    protocol_summary: pd.DataFrame
    model_runs: pd.DataFrame
    feature_rows: pd.DataFrame
    ti_matrix: pd.DataFrame
    main_fit: RegressionResult
    extended_fit: RegressionResult
    main_bootstrap: pd.DataFrame
    extended_bootstrap: pd.DataFrame
    partial_effects: pd.DataFrame
    variance_decomposition: pd.DataFrame
    feature_correlations: pd.DataFrame
    statistics: dict[str, object]


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 5.4,
            "axes.titlesize": 6.0,
            "axes.labelsize": 5.4,
            "xtick.labelsize": 4.7,
            "ytick.labelsize": 4.7,
            "axes.linewidth": 0.65,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "legend.fontsize": 4.6,
        }
    )


def _fold_rank(value: object) -> int:
    text = str(value)
    if text == "single":
        return 0
    if text.startswith("fold_"):
        try:
            return int(text.split("_", 1)[1])
        except ValueError:
            return 999
    return 999


def _pretty_feature(value: object) -> str:
    text = str(value).replace("_", " ")
    if text.startswith("Thermo-Mechanical Treatment Temperature"):
        return "TMT temp. (°C)"
    if text.startswith("Solution Temperature"):
        return "Solution temp. (°C)"
    if text.startswith("Aging Temperature"):
        return "Aging temp. (°C)"
    if text.startswith("Solution Time"):
        return "Solution time (h)"
    if text.startswith("Aging Time"):
        return "Aging time (h)"
    return text


def load_environments(severity_csv: Path) -> pd.DataFrame:
    raw = pd.read_csv(severity_csv)
    required = {
        "task_id",
        "strategy",
        "method_short",
        "fold",
        "space",
        "split_w",
        "test_n",
        "status",
    }
    missing = required.difference(raw.columns)
    if missing:
        raise ValueError(f"severity table is missing columns: {sorted(missing)}")
    raw = raw[raw["task_id"].isin(TASK_MAP) & raw["status"].astype(str).eq("ok")].copy()
    raw["task_id"] = raw["task_id"].map(TASK_MAP)
    raw["base_strategy"] = raw["strategy"].replace(
        {"random_cv_baseline": "random_cv"}
    )
    raw["split_w"] = pd.to_numeric(raw["split_w"], errors="coerce")
    raw["test_n"] = pd.to_numeric(raw["test_n"], errors="coerce")
    if raw["split_w"].isna().any() or raw["test_n"].isna().any() or raw["test_n"].le(0).any():
        raise ValueError("severity table contains invalid split_w or test_n values")

    baseline_records: list[dict[str, object]] = []
    baseline_rows = raw[raw["base_strategy"].eq("random_cv")]
    for (task_id, space), group in baseline_rows.groupby(
        ["task_id", "space"], sort=False
    ):
        baseline_records.append(
            {
                "task_id": task_id,
                "space": space,
                "weighted_w": float(
                    np.average(
                        group["split_w"].to_numpy(dtype=float),
                        weights=group["test_n"].to_numpy(dtype=float),
                    )
                ),
            }
        )
    baseline = (
        pd.DataFrame.from_records(baseline_records)
        .pivot(index="task_id", columns="space", values="weighted_w")
        .rename(columns={"X-space": "Wx_random", "Y-space": "Wy_random"})
    )
    environment = (
        raw.pivot_table(
            index=["task_id", "base_strategy", "fold"],
            columns="space",
            values="split_w",
            aggfunc="first",
        )
        .reset_index()
        .rename(
            columns={
                "fold": "fold_label",
                "X-space": "Wx",
                "Y-space": "Wy",
            }
        )
    )
    if environment[["Wx", "Wy"]].isna().any().any():
        raise ValueError("one or more environments are missing Wx or Wy")
    environment = environment.join(baseline, on="task_id")
    environment["Rx"] = environment["Wx"] / environment["Wx_random"]
    environment["Ry"] = environment["Wy"] / environment["Wy_random"]
    environment["log_Rx"] = np.log(environment["Rx"])
    environment["log_Ry"] = np.log(environment["Ry"])
    environment["method_label"] = environment["base_strategy"].map(METHOD_LABEL)
    environment["environment_id"] = (
        environment["task_id"].astype(str)
        + "/"
        + environment["base_strategy"].astype(str)
        + "/"
        + environment["fold_label"].astype(str)
    )
    environment["_task_rank"] = environment["task_id"].map(
        {task: index for index, task in enumerate(TASK_ORDER)}
    )
    environment["_method_rank"] = environment["base_strategy"].map(METHOD_RANK)
    environment["_fold_rank"] = environment["fold_label"].map(_fold_rank)
    environment = environment.sort_values(
        ["_task_rank", "_method_rank", "_fold_rank"], kind="stable"
    ).drop(columns=["_task_rank", "_method_rank", "_fold_rank"])
    if len(environment) != 120 or environment["task_id"].nunique() != 8:
        raise ValueError(
            f"expected 120 environments across 8 tasks, found {len(environment)} across "
            f"{environment['task_id'].nunique()} tasks"
        )
    return environment.reset_index(drop=True)


def load_weighted_protocol_summary(severity_csv: Path) -> pd.DataFrame:
    """Reproduce the task-protocol severity map using test-size-weighted folds."""
    raw = pd.read_csv(severity_csv)
    required = {
        "task_id",
        "strategy",
        "fold",
        "space",
        "split_w",
        "test_n",
        "status",
    }
    missing = required.difference(raw.columns)
    if missing:
        raise ValueError(f"severity table is missing columns: {sorted(missing)}")
    raw = raw[raw["task_id"].isin(TASK_MAP) & raw["status"].astype(str).eq("ok")].copy()
    raw["task_id"] = raw["task_id"].map(TASK_MAP)
    raw["base_strategy"] = raw["strategy"].replace(
        {"random_cv_baseline": "random_cv"}
    )
    raw["split_w"] = pd.to_numeric(raw["split_w"], errors="coerce")
    raw["test_n"] = pd.to_numeric(raw["test_n"], errors="coerce")
    raw = raw[raw["split_w"].notna() & raw["test_n"].gt(0)].copy()

    records: list[dict[str, object]] = []
    for keys, group in raw.groupby(
        ["task_id", "base_strategy", "space"], sort=False
    ):
        records.append(
            {
                "task_id": keys[0],
                "base_strategy": keys[1],
                "space": keys[2],
                "weighted_w": float(
                    np.average(
                        group["split_w"].to_numpy(dtype=float),
                        weights=group["test_n"].to_numpy(dtype=float),
                    )
                ),
                "n_folds": int(group["fold"].nunique()),
                "test_n": int(group["test_n"].sum()),
            }
        )
    folded = pd.DataFrame.from_records(records)
    summary = (
        folded.pivot_table(
            index=["task_id", "base_strategy"],
            columns="space",
            values="weighted_w",
            aggfunc="first",
        )
        .reset_index()
        .rename(columns={"X-space": "Wx", "Y-space": "Wy"})
    )
    baseline = (
        summary[summary["base_strategy"].eq("random_cv")][["task_id", "Wx", "Wy"]]
        .rename(columns={"Wx": "Wx_random", "Wy": "Wy_random"})
        .drop_duplicates("task_id")
    )
    summary = summary.merge(baseline, on="task_id", how="left", validate="many_to_one")
    summary["Rx"] = summary["Wx"] / summary["Wx_random"]
    summary["Ry"] = summary["Wy"] / summary["Wy_random"]
    summary["log_Rx"] = np.log(summary["Rx"])
    summary["log_Ry"] = np.log(summary["Ry"])
    summary["method_label"] = summary["base_strategy"].map(METHOD_LABEL)
    summary["_task_rank"] = summary["task_id"].map(
        {task: index for index, task in enumerate(TASK_ORDER)}
    )
    summary["_method_rank"] = summary["base_strategy"].map(METHOD_RANK)
    summary = summary.sort_values(
        ["_task_rank", "_method_rank"], kind="stable"
    ).drop(columns=["_task_rank", "_method_rank"])
    if len(summary) != 56:
        raise ValueError(f"expected 56 weighted task-protocol rows, found {len(summary)}")
    return summary.reset_index(drop=True)


def _train_target_sd(path: str, target: str) -> float:
    frame = pd.read_csv(path, usecols=[target])
    values = pd.to_numeric(frame[target], errors="coerce").dropna()
    value = float(values.std(ddof=1))
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"invalid training target SD for {path}: {value}")
    return value


def load_model_runs(
    db_path: Path,
    analysis_id: str,
    environments: pd.DataFrame,
) -> pd.DataFrame:
    query = """
        SELECT
            v.task_id,
            v.base_strategy,
            v.fold_label,
            v.split_id,
            v.model_id,
            MAX(v.model_name) AS model_name,
            MAX(v.model_family) AS model_family,
            sp.train_path,
            t.target,
            SQRT(AVG(POWER(v.y_pred - v.y_true, 2))) AS rmse,
            COUNT(*) AS sample_count
        FROM v_samples AS v
        JOIN splits AS sp ON v.split_id = sp.split_id
        JOIN tasks AS t ON v.task_id = t.task_id
        WHERE v.analysis_id = ?
          AND v.ood_mode = 'pure_ood'
          AND v.y_true IS NOT NULL
          AND v.y_pred IS NOT NULL
        GROUP BY
            v.task_id, v.base_strategy, v.fold_label, v.split_id,
            v.model_id, sp.train_path, t.target
    """
    with duckdb.connect(str(db_path), read_only=True) as connection:
        connection.execute("SET threads = 1")
        runs = connection.execute(query, [analysis_id]).fetchdf()
    cache: dict[tuple[str, str], float] = {}
    for path, target in runs[["train_path", "target"]].drop_duplicates().itertuples(index=False):
        cache[(str(path), str(target))] = _train_target_sd(str(path), str(target))
    runs["train_target_sd"] = [
        cache[(str(path), str(target))]
        for path, target in runs[["train_path", "target"]].itertuples(index=False)
    ]
    runs["nrmse"] = runs["rmse"] / runs["train_target_sd"]
    runs["log_nrmse"] = np.log1p(runs["nrmse"])
    runs = runs.merge(
        environments,
        on=["task_id", "base_strategy", "fold_label"],
        how="inner",
        validate="many_to_one",
    )
    runs["_task_rank"] = runs["task_id"].map(
        {task: index for index, task in enumerate(TASK_ORDER)}
    )
    runs["_method_rank"] = runs["base_strategy"].map(METHOD_RANK)
    runs["_fold_rank"] = runs["fold_label"].map(_fold_rank)
    runs = runs.sort_values(
        ["_task_rank", "_method_rank", "_fold_rank", "model_id"], kind="stable"
    ).drop(columns=["_task_rank", "_method_rank", "_fold_rank"])
    if len(runs) != 1440 or runs["model_id"].nunique() != 12:
        raise ValueError(
            f"expected 1,440 runs from 12 models, found {len(runs)} from "
            f"{runs['model_id'].nunique()} models"
        )
    if not np.isfinite(runs[["rmse", "nrmse", "log_nrmse"]].to_numpy(dtype=float)).all():
        raise ValueError("non-finite RMSE/NRMSE values detected")
    return runs.reset_index(drop=True)


def validate_wx_against_duckdb(
    db_path: Path,
    analysis_id: str,
    environments: pd.DataFrame,
) -> None:
    query = """
        SELECT task_id, base_strategy, fold_label, MAX(wax_distance) AS duckdb_wx
        FROM v_task_overview
        WHERE analysis_id = ? AND ood_mode = 'pure_ood' AND status = 'analyzed'
        GROUP BY task_id, base_strategy, fold_label
    """
    with duckdb.connect(str(db_path), read_only=True) as connection:
        wax = connection.execute(query, [analysis_id]).fetchdf()
    check = environments.merge(
        wax,
        on=["task_id", "base_strategy", "fold_label"],
        how="left",
        validate="one_to_one",
    )
    if check["duckdb_wx"].isna().any():
        raise ValueError("one or more severity environments are missing from the WaX database")
    tolerance = 1e-8 + 1e-8 * np.abs(check["Wx"].to_numpy(dtype=float))
    difference = np.abs(check["Wx"].to_numpy(dtype=float) - check["duckdb_wx"].to_numpy(dtype=float))
    if np.any(difference > tolerance):
        raise ValueError(f"severity Wx and DuckDB wax_distance disagree; max difference={difference.max()}")


def load_feature_patterns(
    db_path: Path,
    analysis_id: str,
    environments: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    query = """
        WITH split_w AS (
            SELECT analysis_id, split_id, MAX(wax_distance) AS wax_distance
            FROM sample_wax
            WHERE analysis_id = ?
            GROUP BY analysis_id, split_id
        )
        SELECT
            sp.task_id,
            sp.base_strategy,
            sp.fold_label,
            g.split_id,
            g.feature_name,
            ft.role,
            g.global_feature_wax_relevance,
            sw.wax_distance
        FROM global_feature_wax AS g
        JOIN splits AS sp USING (split_id)
        JOIN features AS ft USING (split_id, feature_name)
        JOIN split_w AS sw USING (analysis_id, split_id)
        WHERE g.analysis_id = ? AND sp.ood_mode = 'pure_ood'
    """
    with duckdb.connect(str(db_path), read_only=True) as connection:
        feature_rows = connection.execute(query, [analysis_id, analysis_id]).fetchdf()
    feature_rows = feature_rows[
        feature_rows[["task_id", "base_strategy", "fold_label"]]
        .apply(tuple, axis=1)
        .isin(
            set(
                environments[["task_id", "base_strategy", "fold_label"]]
                .apply(tuple, axis=1)
                .tolist()
            )
        )
    ].copy()
    feature_rows["feature_share"] = (
        feature_rows["global_feature_wax_relevance"] / feature_rows["wax_distance"]
    )
    share_sum = feature_rows.groupby("split_id")["feature_share"].sum()
    if not np.allclose(share_sum.to_numpy(dtype=float), 1.0, rtol=1e-8, atol=1e-8):
        raise ValueError(
            f"feature shares do not sum to one; max deviation={np.max(np.abs(share_sum - 1.0))}"
        )
    feature_rows["method_label"] = feature_rows["base_strategy"].map(METHOD_LABEL)
    feature_rows["_task_rank"] = feature_rows["task_id"].map(
        {task: index for index, task in enumerate(TASK_ORDER)}
    )
    feature_rows["_method_rank"] = feature_rows["base_strategy"].map(METHOD_RANK)
    feature_rows["_fold_rank"] = feature_rows["fold_label"].map(_fold_rank)
    feature_rows = feature_rows.sort_values(
        ["_task_rank", "_method_rank", "_fold_rank", "feature_name"], kind="stable"
    ).drop(columns=["_task_rank", "_method_rank", "_fold_rank"])

    descriptors: list[dict[str, object]] = []
    for task_id, task_rows in feature_rows.groupby("task_id", sort=False):
        wide = task_rows.pivot_table(
            index=["split_id", "base_strategy", "fold_label"],
            columns="feature_name",
            values="feature_share",
            fill_value=0.0,
        ).reset_index()
        features = [
            column
            for column in wide.columns
            if column not in {"split_id", "base_strategy", "fold_label"}
        ]
        baseline = (
            wide[wide["base_strategy"].eq("random_cv")][features]
            .mean()
            .to_numpy(dtype=float)
        )
        roles = (
            task_rows[["feature_name", "role"]]
            .drop_duplicates("feature_name")
            .set_index("feature_name")["role"]
            .to_dict()
        )
        for _, row in wide.iterrows():
            vector = row[features].to_numpy(dtype=float)
            denominator = float(np.linalg.norm(vector) * np.linalg.norm(baseline))
            pattern_distance = (
                float(1.0 - np.dot(vector, baseline) / denominator)
                if denominator > 0
                else np.nan
            )
            composition_share = float(
                sum(row[feature] for feature in features if roles.get(feature) == "composition")
            )
            descriptors.append(
                {
                    "task_id": task_id,
                    "base_strategy": row["base_strategy"],
                    "fold_label": row["fold_label"],
                    "split_id": row["split_id"],
                    "pattern_distance": pattern_distance,
                    "hhi": float(np.sum(vector**2)),
                    "top1_share": float(np.max(vector)),
                    "composition_share": composition_share,
                }
            )
    descriptor_frame = pd.DataFrame.from_records(descriptors)
    environment_features = environments.merge(
        descriptor_frame,
        on=["task_id", "base_strategy", "fold_label"],
        how="left",
        validate="one_to_one",
    )
    if environment_features[
        ["pattern_distance", "hhi", "top1_share", "composition_share"]
    ].isna().any().any():
        raise ValueError("missing WaX pattern descriptors")

    ti_rows = feature_rows[feature_rows["task_id"].eq("ti_uts")].copy()
    ti_matrix = ti_rows.pivot_table(
        index="feature_name",
        columns=["base_strategy", "fold_label"],
        values="feature_share",
        fill_value=0.0,
    )
    if ti_matrix.shape != (15, 15):
        raise ValueError(f"expected a 15 x 15 Ti-UTS feature matrix, found {ti_matrix.shape}")
    return feature_rows, environment_features, ti_matrix


def standardize_environment_predictors(
    environments: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    output = environments.copy()
    fields = (
        "log_Rx",
        "log_Ry",
        "pattern_distance",
        "hhi",
        "top1_share",
        "composition_share",
    )
    scaling: dict[str, dict[str, float]] = {}
    for field in fields:
        mean = float(output[field].mean())
        std = float(output[field].std(ddof=0))
        if not np.isfinite(std) or std <= 0:
            raise ValueError(f"cannot standardize {field}: SD={std}")
        output[f"z_{field}"] = (output[field] - mean) / std
        scaling[field] = {"mean": mean, "std": std}
    output["interaction"] = output["z_log_Rx"] * output["z_log_Ry"]
    return output, scaling


def _design_matrix(
    frame: pd.DataFrame,
    predictors: Sequence[str],
    task_levels: Sequence[str],
    model_levels: Sequence[str],
) -> tuple[np.ndarray, tuple[str, ...]]:
    arrays: list[np.ndarray] = [np.ones(len(frame), dtype=float)]
    names: list[str] = ["Intercept"]
    for predictor in predictors:
        arrays.append(frame[predictor].to_numpy(dtype=float))
        names.append(predictor)
    for task in task_levels[1:]:
        arrays.append(frame["task_id"].astype(str).eq(task).to_numpy(dtype=float))
        names.append(f"task[{task}]")
    for model in model_levels[1:]:
        arrays.append(frame["model_id"].astype(str).eq(model).to_numpy(dtype=float))
        names.append(f"model[{model}]")
    return np.column_stack(arrays), tuple(names)


def fit_regression(
    frame: pd.DataFrame,
    predictors: Sequence[str],
    task_levels: Sequence[str],
    model_levels: Sequence[str],
) -> RegressionResult:
    matrix, names = _design_matrix(frame, predictors, task_levels, model_levels)
    target = frame["log_nrmse"].to_numpy(dtype=float)
    coefficients = np.linalg.lstsq(matrix, target, rcond=None)[0]
    fitted = matrix @ coefficients
    residuals = target - fitted
    total = float(np.sum((target - target.mean()) ** 2))
    r2 = 1.0 - float(np.sum(residuals**2)) / total
    return RegressionResult(names, coefficients, fitted, residuals, r2)


def _bootstrap_row_indices(
    frame: pd.DataFrame,
    rng: np.random.Generator,
) -> np.ndarray:
    selected: list[np.ndarray] = []
    for task in TASK_ORDER:
        task_envs = frame.loc[frame["task_id"].eq(task), "environment_id"].drop_duplicates().to_numpy()
        sampled = rng.choice(task_envs, size=len(task_envs), replace=True)
        for environment_id in sampled:
            selected.append(np.flatnonzero(frame["environment_id"].to_numpy() == environment_id))
    return np.concatenate(selected)


def bootstrap_regression(
    frame: pd.DataFrame,
    predictors: Sequence[str],
    task_levels: Sequence[str],
    model_levels: Sequence[str],
    replicates: int,
    seed: int,
) -> pd.DataFrame:
    matrix, names = _design_matrix(frame, predictors, task_levels, model_levels)
    target = frame["log_nrmse"].to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    records = np.empty((replicates, matrix.shape[1]), dtype=float)
    for index in range(replicates):
        rows = _bootstrap_row_indices(frame, rng)
        records[index] = np.linalg.lstsq(matrix[rows], target[rows], rcond=None)[0]
    return pd.DataFrame(records, columns=names)


def _stratified_environment_bootstrap(
    environments: pd.DataFrame,
    replicates: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    output = np.empty(replicates, dtype=float)
    for index in range(replicates):
        groups = []
        for task in TASK_ORDER:
            task_rows = environments[environments["task_id"].eq(task)]
            sampled = rng.integers(0, len(task_rows), size=len(task_rows))
            groups.append(task_rows.iloc[sampled])
        sample = pd.concat(groups, ignore_index=True)
        output[index] = spearmanr(sample["log_Rx"], sample["log_Ry"]).statistic
    return output


def distance_correlation(x: Iterable[float], y: Iterable[float]) -> float:
    x_array = np.asarray(list(x), dtype=float)[:, None]
    y_array = np.asarray(list(y), dtype=float)[:, None]
    a = np.abs(x_array - x_array.T)
    b = np.abs(y_array - y_array.T)
    a_centered = a - a.mean(0)[None, :] - a.mean(1)[:, None] + a.mean()
    b_centered = b - b.mean(0)[None, :] - b.mean(1)[:, None] + b.mean()
    dcov2 = float(np.mean(a_centered * b_centered))
    dvar_x = float(np.mean(a_centered * a_centered))
    dvar_y = float(np.mean(b_centered * b_centered))
    denominator = math.sqrt(max(dvar_x * dvar_y, 0.0))
    return math.sqrt(max(dcov2 / denominator, 0.0)) if denominator > 0 else 0.0


def adjusted_rank_correlation(
    frame: pd.DataFrame,
    controls: Sequence[str] = ("task_id", "base_strategy"),
) -> tuple[float, float]:
    """Correlation of rank residuals after removing additive categorical controls."""
    x_rank = frame["log_Rx"].rank(method="average").to_numpy(dtype=float)
    y_rank = frame["log_Ry"].rank(method="average").to_numpy(dtype=float)
    dummy_frame = pd.get_dummies(
        frame[list(controls)].astype(str), drop_first=True, dtype=float
    )
    design = np.column_stack([np.ones(len(frame)), dummy_frame.to_numpy(dtype=float)])
    x_residual = x_rank - design @ np.linalg.lstsq(design, x_rank, rcond=None)[0]
    y_residual = y_rank - design @ np.linalg.lstsq(design, y_rank, rcond=None)[0]
    result = pearsonr(x_residual, y_residual)
    return float(result.statistic), float(result.pvalue)


def severity_sensitivity_table(environments: pd.DataFrame) -> pd.DataFrame:
    pooled = spearmanr(environments["log_Rx"], environments["log_Ry"])
    adjusted_r, adjusted_p = adjusted_rank_correlation(environments)
    non_randcv = environments[~environments["base_strategy"].eq("random_cv")]
    non_randcv_result = spearmanr(non_randcv["log_Rx"], non_randcv["log_Ry"])
    return pd.DataFrame.from_records(
        [
            {
                "analysis": "pooled_spearman",
                "n": len(environments),
                "estimate": float(pooled.statistic),
                "p_value": float(pooled.pvalue),
                "controls": "none",
            },
            {
                "analysis": "task_method_adjusted_rank_correlation",
                "n": len(environments),
                "estimate": adjusted_r,
                "p_value": adjusted_p,
                "controls": "task_id + base_strategy",
            },
            {
                "analysis": "non_randcv_spearman",
                "n": len(non_randcv),
                "estimate": float(non_randcv_result.statistic),
                "p_value": float(non_randcv_result.pvalue),
                "controls": "RandCV excluded",
            },
        ]
    )


def hsic_permutation_test(
    x: Iterable[float],
    y: Iterable[float],
    permutations: int,
    seed: int,
) -> tuple[float, float]:
    x_array = np.asarray(list(x), dtype=float)[:, None]
    y_array = np.asarray(list(y), dtype=float)[:, None]

    def kernel(values: np.ndarray) -> np.ndarray:
        distances = (values - values.T) ** 2
        positive = distances[distances > 0]
        scale = float(np.median(positive)) if positive.size else 1.0
        return np.exp(-distances / max(2.0 * scale, 1e-12))

    def center(matrix: np.ndarray) -> np.ndarray:
        return matrix - matrix.mean(0)[None, :] - matrix.mean(1)[:, None] + matrix.mean()

    k_centered = center(kernel(x_array))
    l_centered = center(kernel(y_array))
    denominator = float((len(x_array) - 1) ** 2)
    observed = float(np.sum(k_centered * l_centered) / denominator)
    rng = np.random.default_rng(seed)
    exceed = 0
    for _ in range(permutations):
        permutation = rng.permutation(len(y_array))
        permuted = l_centered[np.ix_(permutation, permutation)]
        statistic = float(np.sum(k_centered * permuted) / denominator)
        exceed += int(statistic >= observed)
    return observed, (exceed + 1.0) / (permutations + 1.0)


def partial_effect_data(
    frame: pd.DataFrame,
    fit: RegressionResult,
    bootstrap: pd.DataFrame,
    scaling: dict[str, dict[str, float]],
    task_levels: Sequence[str],
    model_levels: Sequence[str],
) -> pd.DataFrame:
    matrix, names = _design_matrix(frame, MAIN_PREDICTORS, task_levels, model_levels)
    reference = matrix.mean(axis=0)
    reference[names.index("Intercept")] = 1.0
    rows: list[dict[str, float | str]] = []
    bootstrap_values = bootstrap[list(names)].to_numpy(dtype=float)
    for predictor, raw_field, other in (
        ("z_log_Rx", "log_Rx", "z_log_Ry"),
        ("z_log_Ry", "log_Ry", "z_log_Rx"),
    ):
        raw = frame[raw_field].drop_duplicates().to_numpy(dtype=float)
        raw_grid = np.linspace(np.quantile(raw, 0.05), np.quantile(raw, 0.95), 80)
        z_grid = (raw_grid - scaling[raw_field]["mean"]) / scaling[raw_field]["std"]
        for raw_value, z_value in zip(raw_grid, z_grid):
            vector = reference.copy()
            vector[names.index(predictor)] = z_value
            vector[names.index(other)] = 0.0
            vector[names.index("interaction")] = 0.0
            predictions = bootstrap_values @ vector
            rows.append(
                {
                    "predictor": predictor,
                    "severity_ratio": float(np.exp(raw_value)),
                    "estimate": float(vector @ fit.coefficients),
                    "ci_low": float(np.quantile(predictions, 0.025)),
                    "ci_high": float(np.quantile(predictions, 0.975)),
                }
            )
    return pd.DataFrame.from_records(rows)


def shapley_r2_decomposition(
    frame: pd.DataFrame,
    task_levels: Sequence[str],
    model_levels: Sequence[str],
) -> pd.DataFrame:
    blocks = {
        "Covariate shift": ("z_log_Rx",),
        "Target shift": ("z_log_Ry",),
        "WaX pattern": (
            "z_pattern_distance",
            "z_hhi",
            "z_top1_share",
            "z_composition_share",
        ),
        "Interaction": ("interaction",),
    }
    base_r2 = fit_regression(frame, (), task_levels, model_levels).r2
    contributions = {block: 0.0 for block in blocks}
    permutations = list(itertools.permutations(blocks))
    for permutation in permutations:
        selected: list[str] = []
        previous = base_r2
        for block in permutation:
            selected.extend(blocks[block])
            current = fit_regression(frame, selected, task_levels, model_levels).r2
            contributions[block] += current - previous
            previous = current
    for block in contributions:
        contributions[block] /= len(permutations)
    full_r2 = fit_regression(frame, EXTENDED_PREDICTORS, task_levels, model_levels).r2
    rows = [{"block": "Task + model", "r2_share": base_r2}]
    rows.extend({"block": block, "r2_share": value} for block, value in contributions.items())
    rows.append({"block": "Residual", "r2_share": max(0.0, 1.0 - full_r2)})
    output = pd.DataFrame.from_records(rows)
    output["percent_total_variance"] = 100.0 * output["r2_share"]
    return output


def feature_correlation_table(
    environments: pd.DataFrame,
    feature_rows: pd.DataFrame,
) -> tuple[pd.DataFrame, str, float, float]:
    ti_env = environments[environments["task_id"].eq("ti_uts")].copy()
    ti_rows = feature_rows[feature_rows["task_id"].eq("ti_uts")].copy()
    wide = ti_rows.pivot_table(
        index=["base_strategy", "fold_label"],
        columns="feature_name",
        values="feature_share",
        fill_value=0.0,
    ).reset_index()
    joined = ti_env.merge(wide, on=["base_strategy", "fold_label"], validate="one_to_one")
    feature_columns = [
        column
        for column in wide.columns
        if column not in {"base_strategy", "fold_label"}
    ]
    mean_share = joined[feature_columns].mean().sort_values(ascending=False)
    top_feature = str(mean_share.index[0])
    records = []
    for feature in feature_columns:
        result = spearmanr(joined["Ry"], joined[feature])
        records.append(
            {
                "feature_name": feature,
                "mean_share": float(mean_share[feature]),
                "spearman_r": float(result.statistic),
                "spearman_p": float(result.pvalue),
            }
        )
    output = pd.DataFrame.from_records(records)
    output["spearman_q"] = false_discovery_control(output["spearman_p"].to_numpy(dtype=float))
    top_result = spearmanr(joined["Ry"], joined[top_feature])
    pattern_result = spearmanr(joined["Ry"], joined["pattern_distance"])
    return output, top_feature, float(top_result.statistic), float(pattern_result.statistic)


def _coefficient_summary(
    fit: RegressionResult,
    bootstrap: pd.DataFrame,
    predictors: Sequence[str],
) -> pd.DataFrame:
    rows = []
    for predictor in predictors:
        index = fit.names.index(predictor)
        values = bootstrap[predictor].to_numpy(dtype=float)
        rows.append(
            {
                "predictor": predictor,
                "estimate": float(fit.coefficients[index]),
                "ci_low": float(np.quantile(values, 0.025)),
                "ci_high": float(np.quantile(values, 0.975)),
                "bootstrap_p": float(
                    min(1.0, 2.0 * min(np.mean(values <= 0.0), np.mean(values >= 0.0)))
                ),
            }
        )
    return pd.DataFrame.from_records(rows)


def prepare_analysis(
    severity_csv: Path,
    db_path: Path,
    analysis_id: str,
    bootstrap_replicates: int = 2000,
    hsic_permutations: int = 2000,
    seed: int = 42,
) -> AnalysisBundle:
    environments = load_environments(severity_csv)
    protocol_summary = load_weighted_protocol_summary(severity_csv)
    validate_wx_against_duckdb(db_path, analysis_id, environments)
    feature_rows, environment_features, ti_matrix = load_feature_patterns(
        db_path, analysis_id, environments
    )
    environment_features, scaling = standardize_environment_predictors(environment_features)
    model_runs = load_model_runs(db_path, analysis_id, environment_features)
    task_levels = tuple(TASK_ORDER)
    model_levels = tuple(sorted(model_runs["model_id"].astype(str).unique()))
    main_fit = fit_regression(model_runs, MAIN_PREDICTORS, task_levels, model_levels)
    extended_fit = fit_regression(model_runs, EXTENDED_PREDICTORS, task_levels, model_levels)
    main_bootstrap = bootstrap_regression(
        model_runs,
        MAIN_PREDICTORS,
        task_levels,
        model_levels,
        bootstrap_replicates,
        seed,
    )
    extended_bootstrap = bootstrap_regression(
        model_runs,
        EXTENDED_PREDICTORS,
        task_levels,
        model_levels,
        bootstrap_replicates,
        seed + 1,
    )
    partial_effects = partial_effect_data(
        model_runs,
        main_fit,
        main_bootstrap,
        scaling,
        task_levels,
        model_levels,
    )
    variance_decomposition = shapley_r2_decomposition(model_runs, task_levels, model_levels)
    feature_correlations, top_feature, top_feature_rho, pattern_rho = feature_correlation_table(
        environment_features, feature_rows
    )

    spearman = spearmanr(environment_features["log_Rx"], environment_features["log_Ry"])
    pearson = pearsonr(environment_features["log_Rx"], environment_features["log_Ry"])
    adjusted_rank_r, adjusted_rank_p = adjusted_rank_correlation(environment_features)
    non_randcv = environment_features[
        ~environment_features["base_strategy"].eq("random_cv")
    ]
    non_randcv_spearman = spearmanr(non_randcv["log_Rx"], non_randcv["log_Ry"])
    protocol_spearman = spearmanr(
        protocol_summary["log_Rx"], protocol_summary["log_Ry"]
    )
    protocol_raw_pearson = pearsonr(protocol_summary["Rx"], protocol_summary["Ry"])
    protocol_log_pearson = pearsonr(
        protocol_summary["log_Rx"], protocol_summary["log_Ry"]
    )
    spearman_boot = _stratified_environment_bootstrap(
        environment_features, bootstrap_replicates, seed + 2
    )
    dcor = distance_correlation(environment_features["log_Rx"], environment_features["log_Ry"])
    hsic, hsic_p = hsic_permutation_test(
        environment_features["log_Rx"],
        environment_features["log_Ry"],
        hsic_permutations,
        seed + 3,
    )
    main_coefficients = _coefficient_summary(main_fit, main_bootstrap, MAIN_PREDICTORS)
    extended_coefficients = _coefficient_summary(
        extended_fit, extended_bootstrap, EXTENDED_PREDICTORS
    )
    ti_pattern = spearmanr(
        environment_features.loc[environment_features["task_id"].eq("ti_uts"), "Ry"],
        environment_features.loc[
            environment_features["task_id"].eq("ti_uts"), "pattern_distance"
        ],
    )
    significant_features = int((feature_correlations["spearman_q"] < 0.05).sum())
    statistics: dict[str, object] = {
        "analysis_id": analysis_id,
        "counts": {
            "tasks": int(environment_features["task_id"].nunique()),
            "methods": int(environment_features["base_strategy"].nunique()),
            "environments": int(len(environment_features)),
            "models": int(model_runs["model_id"].nunique()),
            "model_runs": int(len(model_runs)),
        },
        "normalization": {
            "randcv_baseline": "test_n_weighted_mean_per_task_and_space",
            "split_ratio": "split_w / weighted_randcv_w",
        },
        "severity_relationship": {
            "spearman_r": float(spearman.statistic),
            "spearman_p": float(spearman.pvalue),
            "spearman_ci": [
                float(np.quantile(spearman_boot, 0.025)),
                float(np.quantile(spearman_boot, 0.975)),
            ],
            "pearson_r": float(pearson.statistic),
            "pearson_p": float(pearson.pvalue),
            "distance_correlation": float(dcor),
            "hsic": float(hsic),
            "hsic_permutation_p": float(hsic_p),
            "task_method_adjusted_rank_r": adjusted_rank_r,
            "task_method_adjusted_rank_p": adjusted_rank_p,
            "non_randcv_spearman_r": float(non_randcv_spearman.statistic),
            "non_randcv_spearman_p": float(non_randcv_spearman.pvalue),
            "weighted_protocol_n": int(len(protocol_summary)),
            "weighted_protocol_spearman_r": float(protocol_spearman.statistic),
            "weighted_protocol_spearman_p": float(protocol_spearman.pvalue),
            "weighted_protocol_raw_pearson_r": float(protocol_raw_pearson.statistic),
            "weighted_protocol_raw_pearson_p": float(protocol_raw_pearson.pvalue),
            "weighted_protocol_log_pearson_r": float(protocol_log_pearson.statistic),
            "weighted_protocol_log_pearson_p": float(protocol_log_pearson.pvalue),
        },
        "main_model": {
            "r2": float(main_fit.r2),
            "coefficients": main_coefficients.to_dict(orient="records"),
        },
        "extended_model": {
            "r2": float(extended_fit.r2),
            "coefficients": extended_coefficients.to_dict(orient="records"),
        },
        "ti_uts": {
            "environments": 15,
            "features": 15,
            "top_mean_feature": top_feature,
            "top_feature_spearman_r": float(top_feature_rho),
            "significant_single_features_fdr_0_05": significant_features,
            "pattern_distance_spearman_r": float(pattern_rho),
            "pattern_distance_spearman_p": float(ti_pattern.pvalue),
        },
        "scaling": scaling,
        "bootstrap_replicates": bootstrap_replicates,
        "hsic_permutations": hsic_permutations,
        "seed": seed,
    }
    return AnalysisBundle(
        environments=environment_features,
        protocol_summary=protocol_summary,
        model_runs=model_runs,
        feature_rows=feature_rows,
        ti_matrix=ti_matrix,
        main_fit=main_fit,
        extended_fit=extended_fit,
        main_bootstrap=main_bootstrap,
        extended_bootstrap=extended_bootstrap,
        partial_effects=partial_effects,
        variance_decomposition=variance_decomposition,
        feature_correlations=feature_correlations,
        statistics=statistics,
    )


def _card(ax: plt.Axes, title: str, facecolor: str = "#FFFFFF") -> None:
    ax.set_axis_off()
    ax.add_patch(
        FancyBboxPatch(
            (0.01, 0.02),
            0.98,
            0.94,
            boxstyle="round,pad=0.012,rounding_size=0.04",
            transform=ax.transAxes,
            facecolor=facecolor,
            edgecolor="#C9CDD0",
            linewidth=0.65,
            clip_on=False,
        )
    )
    ax.text(0.5, 0.91, title, transform=ax.transAxes, ha="center", va="top", fontweight="bold")


def _gaussian(x: np.ndarray, mean: float, width: float) -> np.ndarray:
    return np.exp(-0.5 * ((x - mean) / width) ** 2)


def _draw_framework_distributions(ax: plt.Axes) -> None:
    _card(ax, "(i) Input distributions", PALE_BLUE)
    x = np.linspace(0.12, 0.88, 140)
    for row, offset in enumerate((0.66, 0.46, 0.26)):
        id_curve = 0.085 * _gaussian(x, 0.45 + 0.03 * row, 0.10)
        ood_curve = 0.085 * _gaussian(x, 0.64 - 0.02 * row, 0.085)
        ax.fill_between(x, offset, offset + id_curve, color="#7EA6D8", alpha=0.75, transform=ax.transAxes)
        ax.fill_between(x, offset, offset + ood_curve, color="#F2A365", alpha=0.68, transform=ax.transAxes)
        ax.text(0.08, offset + 0.02, rf"$X_{{{row + 1}}}$", transform=ax.transAxes, ha="right")
    ax.text(0.16, 0.11, "ID", color="#4B79B5", transform=ax.transAxes)
    ax.text(0.55, 0.11, "OOD", color="#D87532", transform=ax.transAxes)


def _draw_framework_decomposition(ax: plt.Axes, feature_example: pd.DataFrame) -> None:
    _card(ax, "(ii) WaX decomposition", PALE_PURPLE)
    example = feature_example.sort_values("feature_share", ascending=False).head(5)
    widths = example["feature_share"].to_numpy(dtype=float)
    widths = widths / max(widths.max(), 1e-12)
    y = np.linspace(0.68, 0.28, len(example))
    for yi, width, feature in zip(y, widths, example["feature_name"]):
        ax.add_patch(Rectangle((0.32, yi - 0.03), 0.48 * width, 0.06, transform=ax.transAxes, color=WX_COLOR, alpha=0.78))
        ax.text(0.27, yi, _pretty_feature(feature), transform=ax.transAxes, ha="right", va="center", fontsize=4.2)
    ax.text(0.5, 0.13, r"$W_x=\sum_k R_k,\quad R_k=\sum_iR_{ik}$", transform=ax.transAxes, ha="center")


def _draw_framework_axes(ax: plt.Axes) -> None:
    _card(ax, "(iii) Two shift magnitudes", "#FFFFFF")
    for center, color, label, y in ((0.31, WX_COLOR, r"$W_x$", 0.61), (0.68, WY_COLOR, r"$W_y$", 0.34)):
        x = np.linspace(0.08, 0.91, 180)
        left = 0.09 * _gaussian(x, center - 0.10, 0.075)
        right = 0.09 * _gaussian(x, center + 0.13, 0.065)
        ax.fill_between(x, y, y + left, color="#7EA6D8", alpha=0.55, transform=ax.transAxes)
        ax.fill_between(x, y, y + right, color="#F2A365", alpha=0.55, transform=ax.transAxes)
        ax.annotate("", xy=(center + 0.09, y + 0.055), xytext=(center - 0.06, y + 0.055), xycoords=ax.transAxes, arrowprops=dict(arrowstyle="<->", color=color, lw=1.2))
        ax.text(center + 0.015, y + 0.075, label, color=color, transform=ax.transAxes, fontweight="bold")
    ax.text(0.5, 0.15, "$W_x$: covariate shift\n$W_y$: marginal target shift", transform=ax.transAxes, ha="center", va="center")


def _draw_framework_quadrants(ax: plt.Axes, environments: pd.DataFrame) -> None:
    _card(ax, "(iv) OOD severity plane", "#FAF8FD")
    inset = ax.inset_axes([0.23, 0.27, 0.65, 0.53])
    inset.scatter(environments["log_Rx"], environments["log_Ry"], s=5, c="#A79ACD", alpha=0.38, linewidths=0)
    inset.axvline(0, color=LIGHT_GRAY, lw=0.6)
    inset.axhline(0, color=LIGHT_GRAY, lw=0.6)
    inset.set_xlabel(r"Covariate severity $\log R_x$", labelpad=0.4, fontsize=4.1)
    inset.set_ylabel(r"Target severity $\log R_y$", labelpad=0.4, fontsize=4.1)
    inset.tick_params(labelsize=3.8)


def _panel_scatter_severity(ax: plt.Axes, bundle: AnalysisBundle) -> None:
    for strategy, label, color, marker in METHODS:
        rows = bundle.environments[bundle.environments["base_strategy"].eq(strategy)]
        ax.scatter(rows["log_Rx"], rows["log_Ry"], s=10, color=color, marker=marker, alpha=0.72, edgecolors="white", linewidths=0.25, label=label)
    stats = bundle.statistics["severity_relationship"]
    ci = stats["spearman_ci"]
    ax.text(
        0.02,
        0.98,
        f"Pooled $\\rho_s$={stats['spearman_r']:.2f} [{ci[0]:.2f}, {ci[1]:.2f}]\n"
        f"Weighted task-protocol $\\rho_s$={stats['weighted_protocol_spearman_r']:.2f}, "
        f"$p$={stats['weighted_protocol_spearman_p']:.3f}",
        transform=ax.transAxes,
        va="top",
        fontsize=4.5,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 0.8},
    )
    ax.set_xlabel(r"Covariate severity, $\log R_x$")
    ax.set_ylabel(r"Target severity, $\log R_y$")
    ax.set_title("(i) Pooled severity map")
    ax.legend(ncol=2, loc="lower right", handletextpad=0.25, columnspacing=0.55, borderaxespad=0.2)


def _panel_partial_effect(ax: plt.Axes, bundle: AnalysisBundle, predictor: str, color: str, title: str) -> None:
    rows = bundle.partial_effects[bundle.partial_effects["predictor"].eq(predictor)]
    ax.fill_between(rows["severity_ratio"], rows["ci_low"], rows["ci_high"], color=color, alpha=0.18, linewidth=0)
    ax.plot(rows["severity_ratio"], rows["estimate"], color=color, lw=1.4)
    ax.set_xscale("log")
    ax.set_xlabel(r"$R_x$" if predictor == "z_log_Rx" else r"$R_y$")
    ax.set_title(title)
    if predictor == "z_log_Rx":
        ax.set_ylabel("Predicted log NRMSE")
    coefficient = bundle.statistics["main_model"]["coefficients"]
    record = next(item for item in coefficient if item["predictor"] == predictor)
    ax.text(
        0.03,
        0.96,
        f"$\\beta$={record['estimate']:.2f}\n95% CI [{record['ci_low']:.2f}, {record['ci_high']:.2f}]",
        transform=ax.transAxes,
        va="top",
        fontsize=4.2,
    )


def _panel_response_surface(ax: plt.Axes, bundle: AnalysisBundle) -> None:
    fit = bundle.main_fit
    names = fit.names
    x_values = np.linspace(-1.7, 2.0, 60)
    y_values = np.linspace(-1.7, 2.0, 60)
    xx, yy = np.meshgrid(x_values, y_values)
    model_levels = tuple(sorted(bundle.model_runs["model_id"].astype(str).unique()))
    design, design_names = _design_matrix(
        bundle.model_runs, MAIN_PREDICTORS, TASK_ORDER, model_levels
    )
    if design_names != names:
        raise ValueError("response-surface design does not match the fitted main model")
    reference = design.mean(axis=0)
    reference[names.index("Intercept")] = 1.0
    matrix = np.tile(reference, (xx.size, 1))
    matrix[:, names.index("z_log_Rx")] = xx.ravel()
    matrix[:, names.index("z_log_Ry")] = yy.ravel()
    matrix[:, names.index("interaction")] = (xx * yy).ravel()
    zz = (matrix @ fit.coefficients).reshape(xx.shape)
    contour = ax.contourf(xx, yy, zz, levels=12, cmap="viridis")
    ax.contour(xx, yy, zz, levels=6, colors="white", linewidths=0.3, alpha=0.6)
    ax.set_xlabel(r"standardized $\log R_x$")
    ax.set_ylabel(r"standardized $\log R_y$")
    interaction = next(item for item in bundle.statistics["main_model"]["coefficients"] if item["predictor"] == "interaction")
    ax.set_title("(iii) Error response surface", pad=10.0)
    ax.text(
        0.5,
        1.015,
        rf"interaction $\beta$={interaction['estimate']:.3f}, "
        rf"95% CI [{interaction['ci_low']:.3f}, {interaction['ci_high']:.3f}]",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=3.7,
        color=INK,
    )
    ax.figure.colorbar(contour, ax=ax, fraction=0.035, pad=0.02).set_label("Predicted log NRMSE", fontsize=4.2)


def _panel_variance(ax: plt.Axes, bundle: AnalysisBundle) -> None:
    colors = {
        "Task + model": "#6F7472",
        "Covariate shift": WX_COLOR,
        "Target shift": WY_COLOR,
        "WaX pattern": "#9A4D8E",
        "Interaction": "#C9A66B",
        "Residual": "#E3E3E3",
    }
    left = 0.0
    for row in bundle.variance_decomposition.itertuples(index=False):
        width = float(row.percent_total_variance)
        ax.barh([0], [width], left=left, height=0.42, color=colors[row.block], edgecolor="white", linewidth=0.4)
        if width >= 5:
            ax.text(left + width / 2, 0, f"{width:.0f}%", ha="center", va="center", fontsize=4.0, color="white" if row.block != "Residual" else INK)
        left += width
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.7, 0.7)
    ax.set_yticks([])
    ax.set_xlabel("Share of total variance (%)")
    ax.set_title("(iv) Explained variance")
    legend_rows = list(bundle.variance_decomposition.itertuples(index=False))
    for index, row in enumerate(legend_rows):
        column = index % 2
        line = index // 2
        x = 0.03 + 0.49 * column
        y = 0.32 - 0.14 * line
        ax.text(x, y, "■", color=colors[row.block], transform=ax.transAxes, fontsize=4.2, va="center")
        ax.text(x + 0.07, y, row.block, transform=ax.transAxes, fontsize=3.8, va="center")


def _ti_environment_order() -> list[tuple[str, str]]:
    return [
        *[("random_cv", f"fold_{index}") for index in range(5)],
        ("target_extrapolation", "single"),
        *[("loco", f"fold_{index}") for index in range(5)],
        ("sparse_x_single", "single"),
        ("sparse_x_cluster", "single"),
        ("sparse_y_single", "single"),
        ("sparse_y_cluster", "single"),
    ]


def _ti_matrix_ordered(bundle: AnalysisBundle) -> tuple[pd.DataFrame, list[str], list[str]]:
    matrix = bundle.ti_matrix.copy()
    columns = _ti_environment_order()
    matrix = matrix.reindex(columns=pd.MultiIndex.from_tuples(columns))
    order = matrix.mean(axis=1).sort_values(ascending=False).index
    matrix = matrix.loc[order]
    feature_labels = [_pretty_feature(feature) for feature in matrix.index]
    environment_labels = []
    for strategy, fold in columns:
        if strategy == "random_cv":
            environment_labels.append(f"RandCV-{fold.removeprefix('fold_')}")
        elif strategy == "loco":
            environment_labels.append(f"LOCO-{fold.removeprefix('fold_')}")
        else:
            environment_labels.append(METHOD_LABEL[strategy])
    return matrix, feature_labels, environment_labels


def _panel_ti_bar(ax: plt.Axes, bundle: AnalysisBundle) -> None:
    rows = bundle.feature_rows[
        bundle.feature_rows["task_id"].eq("ti_uts")
        & bundle.feature_rows["base_strategy"].eq("target_extrapolation")
        & bundle.feature_rows["fold_label"].eq("single")
    ].sort_values("feature_share", ascending=True)
    ax.barh([_pretty_feature(value) for value in rows["feature_name"]], 100 * rows["feature_share"], color=WX_COLOR, alpha=0.82)
    ax.set_xlabel(r"Contribution to $W_x$ (%)")
    ax.set_title(r"(i) Extra. decomposition: $W_x=\sum_kR_k$")
    ax.tick_params(axis="y", labelsize=4.1)
    ax.text(0.98, 0.02, f"sum = {100 * rows['feature_share'].sum():.1f}%", transform=ax.transAxes, ha="right", fontsize=4.2)


def _panel_ti_heatmap(ax: plt.Axes, bundle: AnalysisBundle) -> None:
    matrix, feature_labels, environment_labels = _ti_matrix_ordered(bundle)
    image = ax.imshow(100 * matrix.to_numpy(dtype=float), cmap="Purples", aspect="auto", interpolation="nearest")
    ax.set_yticks(range(len(feature_labels)))
    ax.set_yticklabels(feature_labels, fontsize=3.8)
    ax.set_xticks(range(len(environment_labels)))
    ax.set_xticklabels(environment_labels, rotation=52, ha="right", fontsize=3.35)
    for boundary in (4.5, 5.5, 10.5, 12.5):
        ax.axvline(boundary, color="#C9CDD0", lw=0.45)
    ax.tick_params(length=0)
    ax.set_title("(ii) Across 15 OOD environments")
    colorbar = ax.figure.colorbar(image, ax=ax, fraction=0.025, pad=0.02)
    colorbar.set_label(r"$100R_k/W_x$ (%)", fontsize=4.2)
    colorbar.ax.tick_params(labelsize=3.6)


def _ti_scatter_data(bundle: AnalysisBundle) -> tuple[pd.DataFrame, str]:
    ti_env = bundle.environments[bundle.environments["task_id"].eq("ti_uts")].copy()
    ti_rows = bundle.feature_rows[bundle.feature_rows["task_id"].eq("ti_uts")].copy()
    wide = ti_rows.pivot_table(index=["base_strategy", "fold_label"], columns="feature_name", values="feature_share", fill_value=0.0).reset_index()
    top_feature = str(bundle.statistics["ti_uts"]["top_mean_feature"])
    return ti_env.merge(wide, on=["base_strategy", "fold_label"], validate="one_to_one"), top_feature


def _panel_ti_relationship(ax: plt.Axes, bundle: AnalysisBundle, relation: str) -> None:
    rows, top_feature = _ti_scatter_data(bundle)
    x_field = top_feature if relation == "feature" else "pattern_distance"
    for strategy, label, color, marker in METHODS:
        subset = rows[rows["base_strategy"].eq(strategy)]
        ax.scatter(subset[x_field], subset["Ry"], color=color, marker=marker, s=11, alpha=0.78, edgecolors="white", linewidths=0.25)
    result = spearmanr(rows[x_field], rows["Ry"])
    if relation == "feature":
        xlabel = f"{_pretty_feature(top_feature)} share"
        title = "(iii-a) Top feature"
        suffix = (
            "\nBH-FDR: "
            f"{bundle.statistics['ti_uts']['significant_single_features_fdr_0_05']}/15"
        )
    else:
        xlabel = "Pattern distance"
        title = "(iii-b) Pattern distance"
        suffix = ""
    ax.set_xlabel(xlabel)
    if relation == "feature":
        ax.set_ylabel(r"Target severity $R_y$")
    ax.set_yscale("log")
    ax.set_title(title, fontsize=4.6, pad=1.0)
    ax.text(0.03, 0.96, rf"$\rho_s$={result.statistic:.2f}, $p$={result.pvalue:.3g}{suffix}", transform=ax.transAxes, va="top", fontsize=3.9)


def _panel_coefficients(ax: plt.Axes, bundle: AnalysisBundle) -> None:
    labels = {
        "z_log_Ry": "Target shift $R_y$",
        "z_log_Rx": "Covariate shift $R_x$",
        "z_pattern_distance": "WaX pattern distance",
        "z_top1_share": "Top-feature share",
        "z_composition_share": "Composition share",
        "z_hhi": "Contribution concentration",
        "interaction": r"$R_x\times R_y$ interaction",
    }
    summary = pd.DataFrame(bundle.statistics["extended_model"]["coefficients"])
    order = ["z_log_Ry", "z_log_Rx", "z_pattern_distance", "z_top1_share", "z_composition_share", "z_hhi", "interaction"]
    summary = summary.set_index("predictor").loc[order].reset_index()
    y = np.arange(len(summary))[::-1]
    for yi, row in zip(y, summary.itertuples(index=False)):
        color = WY_COLOR if row.predictor == "z_log_Ry" else WX_COLOR if row.predictor == "z_log_Rx" else MID_GRAY
        ax.plot([row.ci_low, row.ci_high], [yi, yi], color=color, lw=1.0)
        ax.plot(row.estimate, yi, "o", color=color, ms=2.8)
    ax.axvline(0, color=MID_GRAY, ls="--", lw=0.7)
    ax.set_yticks(y)
    ax.set_yticklabels([labels[value] for value in summary["predictor"]], fontsize=4.1)
    ax.set_xlabel("Standardized effect on log NRMSE")
    ax.set_title("(iv) Adjusted standardized effects")


def render_figure(bundle: AnalysisBundle) -> plt.Figure:
    configure_style()
    fig = plt.figure(figsize=(183 / 25.4, 160 / 25.4), facecolor="white")
    outer = gridspec.GridSpec(
        3,
        1,
        figure=fig,
        height_ratios=[1.0, 1.12, 1.35],
        left=0.075,
        right=0.985,
        bottom=0.06,
        top=0.925,
        hspace=0.62,
    )

    a_grid = outer[0].subgridspec(1, 4, wspace=0.22, width_ratios=[1.0, 1.05, 1.18, 1.05])
    a_axes = [fig.add_subplot(a_grid[0, index]) for index in range(4)]
    ti_extra = bundle.feature_rows[
        bundle.feature_rows["task_id"].eq("ti_uts")
        & bundle.feature_rows["base_strategy"].eq("target_extrapolation")
    ]
    _draw_framework_distributions(a_axes[0])
    _draw_framework_decomposition(a_axes[1], ti_extra)
    _draw_framework_axes(a_axes[2])
    _draw_framework_quadrants(a_axes[3], bundle.environments)

    b_grid = outer[1].subgridspec(1, 4, wspace=0.38, width_ratios=[1.15, 1.20, 1.05, 0.95])
    b1 = fig.add_subplot(b_grid[0, 0])
    b2_grid = b_grid[0, 1].subgridspec(1, 2, wspace=0.33)
    b2x = fig.add_subplot(b2_grid[0, 0])
    b2y = fig.add_subplot(b2_grid[0, 1])
    b3 = fig.add_subplot(b_grid[0, 2])
    b4 = fig.add_subplot(b_grid[0, 3])
    _panel_scatter_severity(b1, bundle)
    _panel_partial_effect(b2x, bundle, "z_log_Rx", WX_COLOR, "(ii-a) $R_x$ effect")
    _panel_partial_effect(b2y, bundle, "z_log_Ry", WY_COLOR, "(ii-b) $R_y$ effect")
    _panel_response_surface(b3, bundle)
    _panel_variance(b4, bundle)

    c_grid = outer[2].subgridspec(1, 4, wspace=0.53, width_ratios=[0.85, 1.25, 1.08, 1.22])
    c1 = fig.add_subplot(c_grid[0, 0])
    c2 = fig.add_subplot(c_grid[0, 1])
    c3_grid = c_grid[0, 2].subgridspec(1, 2, wspace=0.36)
    c3a = fig.add_subplot(c3_grid[0, 0])
    c3b = fig.add_subplot(c3_grid[0, 1])
    c4 = fig.add_subplot(c_grid[0, 3])
    _panel_ti_bar(c1, bundle)
    _panel_ti_heatmap(c2, bundle)
    _panel_ti_relationship(c3a, bundle, "feature")
    _panel_ti_relationship(c3b, bundle, "pattern")
    _panel_coefficients(c4, bundle)

    for label, title, spec in (
        ("a", "Conceptual framework: covariate shift, target shift and WaX attribution", outer[0]),
        ("b", "Empirical evidence across 120 Pure OOD environments", outer[1]),
        ("c", "Ti-UTS feature explanation and robustness of target-shift effects", outer[2]),
    ):
        position = spec.get_position(fig)
        fig.text(position.x0 - 0.025, position.y1 + 0.032, label, fontsize=8.0, fontweight="bold", va="bottom")
        fig.text(position.x0, position.y1 + 0.032, title, fontsize=6.4, fontweight="bold", va="bottom")

    fig.suptitle(
        "Covariate shift, target shift and WaX feature attribution under Pure OOD",
        fontsize=8.2,
        fontweight="bold",
        y=0.992,
    )
    return fig


def write_source_data(bundle: AnalysisBundle, output_dir: Path) -> None:
    source_dir = output_dir / "source_data"
    source_dir.mkdir(parents=True, exist_ok=True)
    bundle.environments.to_csv(source_dir / "panel_b_environment_severity.csv", index=False, encoding="utf-8-sig")
    bundle.protocol_summary.to_csv(
        source_dir / "panel_b_weighted_protocol_severity.csv",
        index=False,
        encoding="utf-8-sig",
    )
    bundle.model_runs.to_csv(source_dir / "panel_b_model_nrmse.csv", index=False, encoding="utf-8-sig")
    bundle.partial_effects.to_csv(source_dir / "panel_b_partial_effects.csv", index=False, encoding="utf-8-sig")
    bundle.variance_decomposition.to_csv(source_dir / "panel_b_variance_decomposition.csv", index=False, encoding="utf-8-sig")
    severity_sensitivity_table(bundle.environments).to_csv(
        source_dir / "panel_b_severity_sensitivity.csv", index=False, encoding="utf-8-sig"
    )
    bundle.feature_rows.to_csv(source_dir / "panel_c_feature_contributions.csv", index=False, encoding="utf-8-sig")
    bundle.feature_correlations.to_csv(source_dir / "panel_c_feature_correlations.csv", index=False, encoding="utf-8-sig")
    bundle.main_bootstrap.to_csv(source_dir / "main_model_bootstrap_coefficients.csv", index=False, encoding="utf-8-sig")
    bundle.extended_bootstrap.to_csv(source_dir / "extended_model_bootstrap_coefficients.csv", index=False, encoding="utf-8-sig")
    (output_dir / "statistics.json").write_text(
        json.dumps(bundle.statistics, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def write_figure_legend(bundle: AnalysisBundle, output_dir: Path) -> None:
    stats = bundle.statistics
    severity = stats["severity_relationship"]
    legend = f"""# Figure legend

**Covariate shift, target shift and WaX feature attribution under Pure OOD.**

**a,** Conceptual separation of covariate severity ($W_x$), marginal target severity
($W_y$) and the WaX feature decomposition $W_x=\\sum_k R_k$. **b,** Empirical
analysis of {stats['counts']['environments']} Pure OOD environments across
{stats['counts']['tasks']} tasks. Severity ratios are normalized to each task's
test-size-weighted RandCV distance. The association between log $R_x$ and log $R_y$ was
Spearman $\\rho={severity['spearman_r']:.3f}$ (task-stratified 95% bootstrap CI
{severity['spearman_ci'][0]:.3f} to {severity['spearman_ci'][1]:.3f}); distance
correlation was {severity['distance_correlation']:.3f} and the HSIC permutation
$p$ value was {severity['hsic_permutation_p']:.4g}. In the test-size-weighted
task-protocol summary used by the earlier severity map
($n={severity['weighted_protocol_n']}$), Spearman
$\\rho={severity['weighted_protocol_spearman_r']:.3f}$
($p={severity['weighted_protocol_spearman_p']:.3g}$), whereas Pearson correlation
on the untransformed ratios was
$r={severity['weighted_protocol_raw_pearson_r']:.3f}$
($p={severity['weighted_protocol_raw_pearson_p']:.3g}$). After adjustment for task and
OOD strategy, the rank-residual association was
$r={severity['task_method_adjusted_rank_r']:.3f}$
($p={severity['task_method_adjusted_rank_p']:.3g}$); after excluding RandCV,
Spearman $\\rho={severity['non_randcv_spearman_r']:.3f}$
($p={severity['non_randcv_spearman_p']:.3g}$). Thus, the apparent association depends
on the unit of analysis, fold aggregation and OOD strategy, and is not interpreted
as an intrinsic coupling between the two shift measures. Partial effects, response surface
and standardized coefficients derive from OLS models with task and model fixed
effects. Confidence intervals use split-environment cluster bootstrap resampling.
Prediction error is $\\log(1+\\mathrm{{RMSE}}/\\mathrm{{SD}}(y_{{train}}))$.
**c,** Ti-UTS feature contributions across 15 environments. Each heatmap column
sums to 100%. Single-feature correlations use Spearman tests with Benjamini-Hochberg
FDR correction. WaX pattern distance is one minus cosine similarity to the mean
Ti-UTS RandCV contribution vector.

Data comprise {stats['counts']['model_runs']} model-environment observations from
{stats['counts']['models']} models. Bootstrap replicates: {stats['bootstrap_replicates']}.
HSIC permutations: {stats['hsic_permutations']}. $W_y$ is a marginal target-distribution
Wasserstein distance and is not interpreted as conditional $W(Y\\mid X)$.
Source data are provided in the accompanying source-data files.
"""
    (output_dir / "figure_legend.md").write_text(legend, encoding="utf-8")


def export_outputs(
    bundle: AnalysisBundle,
    output_dir: Path,
    formats: Sequence[str],
    png_dpi: int,
    tiff_dpi: int,
) -> list[Path]:
    requested_formats = tuple(str(file_format).lower() for file_format in formats)
    if requested_formats != ("png",):
        raise ValueError("generated figures must use PNG-only output")
    output_dir.mkdir(parents=True, exist_ok=True)
    write_source_data(bundle, output_dir)
    write_figure_legend(bundle, output_dir)
    figure = render_figure(bundle)
    stem = output_dir / "figure_wx_wy_wax_framework"
    outputs: list[Path] = []
    for file_format in requested_formats:
        path = stem.with_suffix(f".{file_format}")
        figure.savefig(path, dpi=png_dpi, facecolor="white")
        outputs.append(path)
    plt.close(figure)
    return outputs


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--severity-csv", type=Path, default=DEFAULT_SEVERITY_CSV)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--analysis-id", default=DEFAULT_ANALYSIS_ID)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--hsic-permutations", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--formats", nargs="+", choices=("png",), default=["png"])
    parser.add_argument("--png-dpi", type=int, default=300)
    parser.add_argument("--tiff-dpi", type=int, default=600)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.bootstrap < 20:
        raise ValueError("bootstrap must be at least 20")
    if args.hsic_permutations < 20:
        raise ValueError("hsic-permutations must be at least 20")
    bundle = prepare_analysis(
        args.severity_csv,
        args.db,
        args.analysis_id,
        bootstrap_replicates=args.bootstrap,
        hsic_permutations=args.hsic_permutations,
        seed=args.seed,
    )
    outputs = export_outputs(
        bundle,
        args.output_dir,
        args.formats,
        args.png_dpi,
        args.tiff_dpi,
    )
    print(json.dumps(bundle.statistics, indent=2, ensure_ascii=False))
    for path in outputs:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
