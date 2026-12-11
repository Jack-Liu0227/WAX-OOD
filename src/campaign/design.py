"""Model inputs and evaluation for the simulated design protocol."""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from scipy.integrate import trapezoid
from scipy.stats import rankdata, spearmanr
from sklearn.model_selection import KFold, ParameterGrid
from threadpoolctl import threadpool_limits

from model import fit_model

from .data import CampaignData, initial_indices
from .evaluation import GROUP
from .metrics import KEYS

_DEFAULT_FIT_MODEL = fit_model


def design_model_features(data: CampaignData, data_spec: dict, model_spec: dict) -> pd.DataFrame:
    if model_spec["name"] != "tabpfn_text":
        return data.features
    composition = [col for col, role in data_spec["feature_roles"].items() if role == "composition"]
    text = model_spec["parameters"].get("text_columns", [])
    if not composition or not text or set(text) - set(data.text_features):
        raise ValueError("TabPFN Text needs configured composition and processing text columns")
    features = pd.concat([data.features[composition], data.text_features[text]], axis=1)
    exclusions = data_spec.get("processing_text_exclusions", {})
    if not isinstance(exclusions, dict) or set(exclusions) - set(data.text_features):
        raise ValueError("Processing text exclusions must name declared text columns")
    for col in text:
        excerpts = exclusions.get(col, [])
        if not isinstance(excerpts, list) or any(
            not isinstance(excerpt, str) or not excerpt.strip() for excerpt in excerpts
        ):
            raise ValueError(f"Processing text exclusions for {col} must be a list of strings")
        for excerpt in excerpts:
            features[col] = features[col].str.replace(excerpt, "", regex=False).str.strip()
        if not features[col].map(lambda value: isinstance(value, str) and bool(value.strip())).all():
            raise ValueError(f"Missing or non-text processing description in {col}")
    return features


def _evaluate_rf_trial(
    spec: dict[str, Any],
    features: pd.DataFrame,
    targets: np.ndarray,
    ids: np.ndarray,
    initial: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    errors = []
    for train, validation in folds:
        train_idx, val_idx = initial[train], initial[validation]
        model = fit_model(
            spec,
            features.iloc[train_idx],
            targets[train_idx],
            sample_ids=ids[train_idx].tolist(),
            seed=1,
        )
        errors.extend(np.abs(model.predict(features.iloc[val_idx]) - targets[val_idx]))
    return {"parameters": spec["parameters"], "cv_mae": float(np.mean(errors))}


def freeze_rf(
    data: CampaignData,
    specification: dict,
    *,
    fraction: float,
    grid: dict,
    jobs: int = 10,
) -> tuple[dict, dict[str, Any]]:
    """Select parameters by MAE on CV folds contained entirely in seed 1 S1 L0."""
    initial = initial_indices(data, {"scenario": "S1"}, 1, fraction, design_protocol=True)
    if len(initial) < 5:
        raise ValueError("RF cross-validation needs at least five seed 1 S1 labels")
    folds = list(KFold(n_splits=5, shuffle=True, random_state=1).split(initial))
    specs = [{"name": "rf", "parameters": {**specification["parameters"], **changes}}
             for changes in ParameterGrid(grid)]
    effective_jobs = 1 if fit_model is not _DEFAULT_FIT_MODEL else max(1, int(jobs))
    if effective_jobs == 1 or len(specs) <= 1:
        trials = [
            _evaluate_rf_trial(spec, data.features, data.targets, data.ids, initial, folds)
            for spec in specs
        ]
    else:
        with threadpool_limits(limits=1), parallel_config(backend="loky", inner_max_num_threads=1):
            trials = Parallel(n_jobs=min(effective_jobs, len(specs)))(
                delayed(_evaluate_rf_trial)(
                    spec, data.features, data.targets, data.ids, initial, folds
                )
                for spec in specs
            )
    best = min(trials, key=lambda row: row["cv_mae"])
    return {"name": "rf", "parameters": best["parameters"]}, {
        "seed": 1, "scenario": "S1", "folds": 5, "initial_ids": data.ids[initial].tolist(),
        "trials": trials, "selected": best,
    }


def design_metrics(rounds: pd.DataFrame, selections: pd.DataFrame) -> pd.DataFrame:
    keys = GROUP + [key for key in KEYS if key != "hidden_cluster"]
    picks = dict(tuple(selections.groupby(keys, sort=False)))
    rows = []
    for identity, group in rounds.groupby(keys, dropna=False, sort=False):
        # Group on a non-null case ID to join S1, which has no hidden cluster.
        selected = picks[identity]
        group = group.sort_values("round")
        last = group.iloc[-1]
        budget = int(last.acquired)
        discovery = group.top_found.to_numpy() - group.top_found.iloc[0]
        ideal = np.minimum(group.acquired, last.top_total - group.top_found.iloc[0])
        row = {**dict(zip(keys, identity, strict=True)), "hidden_cluster": last.hidden_cluster,
               "budget": budget,
               "audc": trapezoid(discovery, group.acquired) / trapezoid(ideal, group.acquired),
               "top_found": int(discovery[-1]), "best_measured": last.best_measured,
               "best_gap": last.best_gap, "rounds_run": int(last["round"])}
        masks = {"top": selected.is_top}
        if last.scenario not in {"S1", "random"}:
            masks.update(cluster=selected.is_hidden_cluster,
                         top_in_cluster=selected.is_top & selected.is_hidden_cluster)
        # Batch order is fixed before any member of that batch is revealed.
        batch_size = selected.groupby("round").sample_id.transform("size")
        positions = selected.acquired_at_batch_end - batch_size + selected.batch_rank
        for name, mask in masks.items():
            row[f"first_{name}"] = int(positions[mask].min()) if mask.any() else budget + 1
            row[f"hit_{name}"] = bool(mask.any())
        rows.append(row)
    return pd.DataFrame(rows)


def coverage_diagnostics(selections: pd.DataFrame) -> pd.DataFrame:
    keys = GROUP + ["scenario", "case", "policy", "covered"]
    rows = []
    for identity, part in selections.groupby(keys, sort=False):
        rho = (spearmanr(part.sigma, part.absolute_error).statistic
               if part.sigma.nunique() > 1 and part.absolute_error.nunique() > 1 else np.nan)
        rows.append({**dict(zip(keys, identity, strict=True)), "n_selected": len(part),
                     "miss_count": int(part.outside_2sigma.sum()),
                     "miss_rate": part.outside_2sigma.mean(), "spearman": rho})
    return pd.DataFrame(rows)


def exact_signed_rank(difference: np.ndarray) -> tuple[float, float]:
    """Two-sided signed-rank test conditional on observed absolute ranks, including ties."""
    nonzero = difference[difference != 0]
    doubled_ranks = (2 * rankdata(np.abs(nonzero))).astype(int)
    positive = int(doubled_ranks[nonzero > 0].sum())
    total = int(doubled_ranks.sum())
    lower = min(positive, total - positive)
    counts = Counter({0: 1})
    for rank in doubled_ranks:
        counts.update({value + int(rank): count for value, count in counts.items()})
    p = sum(count for value, count in counts.items() if min(value, total - value) <= lower)
    return lower / 2, p / (2 ** len(nonzero))


def design_comparisons(metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(20261109)
    keys = GROUP + ["scenario"]
    for identity, scenario in metrics.groupby(keys, sort=True):
        baseline = ["ucb", "ei"]
        wide = scenario.pivot(index=["seed", "case"], columns="policy", values="audc")
        if not {"regime_aware", *baseline}.issubset(wide.columns):
            continue
        paired = wide[["regime_aware", *baseline]].dropna()
        if paired.empty:
            continue
        if len(paired) != len(wide):
            raise ValueError("AUDC comparison requires the same seed and cluster pairs for all rules")
        seed_means = paired.groupby(level="seed").mean()
        comparator = max(baseline, key=lambda name: seed_means[name].median())
        contrasts = [("scenario", seed_means)]
        if identity[-1] not in {"S1", "random"}:
            contrasts.extend(paired.groupby(level="case", sort=True))
        for scope, group in contrasts:
            difference = (group.regime_aware - group[comparator]).to_numpy()
            medians = np.median(rng.choice(difference, size=(10_000, len(difference))), axis=1)
            w, p = exact_signed_rank(difference)
            rows.append({**dict(zip(keys, identity, strict=True)), "case": scope,
                         "comparator": comparator, "n_paired_seeds": len(difference),
                         "mean_difference": difference.mean(), "median_difference": np.median(difference),
                         "bootstrap_95_low": np.quantile(medians, 0.025),
                         "bootstrap_95_high": np.quantile(medians, 0.975), "W": w, "p_value": p})
    result = pd.DataFrame(rows)
    if not result.empty:
        result["bh_adjusted_p"] = np.nan
        for _, family in result.loc[result.case.eq("scenario")].groupby(keys[1:]):
            ordered = family.p_value.sort_values()
            adjusted = ordered.to_numpy() * len(ordered) / np.arange(1, len(ordered) + 1)
            result.loc[ordered.index, "bh_adjusted_p"] = np.minimum(
                1, np.minimum.accumulate(adjusted[::-1])[::-1]
            )
    return result
