"""Matched random and predictive-importance candidate baselines."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.model_selection import KFold

from .config import AnalysisConfig, TaskSpec


def _folds(n: int, groups: np.ndarray | None, folds: int, seed: int):
    indices = np.arange(n)
    if groups is None or len(np.unique(groups)) < 2:
        yield from KFold(n_splits=min(folds, n), shuffle=True, random_state=seed).split(indices)
        return
    unique = np.unique(groups)
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(unique)
    assignments = {group: offset % min(folds, len(unique)) for offset, group in enumerate(shuffled)}
    for fold in range(min(folds, len(unique))):
        test = np.asarray([assignments[group] == fold for group in groups])
        yield indices[~test], indices[test]


def _ml_importance(
    frame: pd.DataFrame,
    task: TaskSpec,
    features: list[str],
    groups: np.ndarray | None,
    folds: int,
    seed: int,
) -> pd.Series:
    if not features:
        return pd.Series(dtype=float)
    x = frame[features].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    y = pd.to_numeric(frame[task.target_column], errors="coerce").to_numpy(dtype=float)
    values: list[np.ndarray] = []
    for train, test in _folds(len(frame), groups, folds, seed):
        imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        x_train = imputer.fit_transform(x[train])
        x_test = imputer.transform(x[test])
        model = HistGradientBoostingRegressor(
            max_iter=150,
            learning_rate=0.05,
            max_leaf_nodes=15,
            l2_regularization=1.0,
            random_state=seed,
        )
        model.fit(x_train, y[train])
        importance = permutation_importance(
            model,
            x_test,
            y[test],
            n_repeats=5,
            random_state=seed + 101,
            scoring="neg_mean_squared_error",
        )
        values.append(np.asarray(importance.importances_mean, dtype=float))
    return pd.Series(np.median(np.stack(values), axis=0), index=features)


def select_benchmark_candidates(
    frame: pd.DataFrame,
    task: TaskSpec,
    roles: dict[str, str],
    wax_summary: pd.DataFrame,
    config: AnalysisConfig,
    source_available: bool,
    excluded_features: set[str] | None = None,
) -> pd.DataFrame:
    """Return WaX, matched-random, and ML-importance candidate traces."""
    excluded = excluded_features or set()
    stable = wax_summary[
        wax_summary["stable_wax_candidate"]
        & ~wax_summary["feature_name"].isin(excluded)
    ].sort_values(
        ["hps", "median_wax_contribution_pct", "feature_name"],
        ascending=[False, False, True],
        kind="stable",
    )
    wax_features = stable["feature_name"].head(config.discovery.rank_limit).tolist()
    rows: list[dict[str, object]] = [
        {
            "task_id": task.task_id,
            "feature_name": feature,
            "role": roles[feature],
            "selection_source": "wax",
            "selection_repeat": 0,
            "selection_score": float(stable.set_index("feature_name").loc[feature, "hps"]),
        }
        for feature in wax_features
    ]
    available = [feature for feature in roles if feature in frame.columns and feature not in excluded]
    groups = frame["__source_id__"].astype(str).to_numpy() if source_available else None
    ml_scores = _ml_importance(
        frame,
        task,
        available,
        groups,
        config.estimator.folds,
        config.estimator.seeds[0],
    ).sort_values(ascending=False)
    role_counts = pd.Series([roles[feature] for feature in wax_features]).value_counts().to_dict()
    if not role_counts:
        role_counts = {"composition": 1, "process": 1}
    for role, count in sorted(role_counts.items()):
        selected = [feature for feature in ml_scores.index if roles.get(feature) == role][: int(count)]
        rows.extend(
            {
                "task_id": task.task_id,
                "feature_name": feature,
                "role": role,
                "selection_source": "ml_importance",
                "selection_repeat": 0,
                "selection_score": float(ml_scores[feature]),
            }
            for feature in selected
        )
    rng = np.random.default_rng(config.estimator.seeds[0] + 313)
    excluded_random = set(wax_features) | excluded
    for repeat in range(config.random_baseline_repeats):
        for role, count in sorted(role_counts.items()):
            pool = [
                feature
                for feature in available
                if roles.get(feature) == role and feature not in excluded_random
            ]
            if not pool:
                continue
            selected = rng.choice(pool, size=min(int(count), len(pool)), replace=False)
            rows.extend(
                {
                    "task_id": task.task_id,
                    "feature_name": str(feature),
                    "role": role,
                    "selection_source": "random",
                    "selection_repeat": repeat,
                    "selection_score": np.nan,
                }
                for feature in selected
            )
    return pd.DataFrame(rows)


def summarize_benchmark(
    candidate_trace: pd.DataFrame,
    response_summary: pd.DataFrame,
    design_regions: pd.DataFrame,
) -> pd.DataFrame:
    if candidate_trace.empty:
        return pd.DataFrame()
    response = response_summary.loc[:, ["task_id", "feature_name", "status"]].drop_duplicates()
    response = response.rename(columns={"status": "response_status"})
    merged = candidate_trace.merge(response, on=["task_id", "feature_name"], how="left")
    if not design_regions.empty:
        supported = (
            design_regions.assign(supported_region=lambda x: x["status"].isin(["wax_causal_candidate", "causal_response_only"]))
            .groupby(["task_id", "feature_name"], as_index=False)["supported_region"]
            .max()
        )
        merged = merged.merge(supported, on=["task_id", "feature_name"], how="left")
    else:
        merged["supported_region"] = False
    merged["supported_region"] = (
        merged["supported_region"].astype("boolean").fillna(False).astype(bool)
    )
    return (
        merged.groupby(["task_id", "selection_source"], sort=True, as_index=False)
        .agg(
            selections=("feature_name", "size"),
            unique_features=("feature_name", "nunique"),
            supported_responses=("response_status", lambda x: int((x == "supported").sum())),
            supported_regions=("supported_region", "sum"),
        )
        .assign(
            response_identification_rate=lambda x: x["supported_responses"] / x["selections"],
            region_identification_rate=lambda x: x["supported_regions"] / x["selections"],
        )
    )
