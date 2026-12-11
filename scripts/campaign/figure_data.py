"""Auditable seed-level summaries for the Set-SA-BO manuscript figures."""

from __future__ import annotations

import gzip
import io
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, t

STRATEGY_POLICIES = [
    "random", "greedy", "ei", "ucb", "ei_global", "set_ry_grid", "set_ry", "set_ry_bidir",
    "set_rx", "set_rx_fixed", "set_sa_bo",
]


def seed_summary(frame: pd.DataFrame, groups: list[str], value: str) -> pd.DataFrame:
    """Average cases/models within a seed before a two-sided Student-t interval."""
    means = frame.groupby([*groups, "seed"], observed=True, dropna=False)[value].mean()
    summary = means.groupby(groups, observed=True, dropna=False).agg(
        mean="mean", std="std", n_seeds="count"
    ).reset_index()
    half = t.ppf(0.975, summary.n_seeds - 1) * summary["std"] / np.sqrt(summary.n_seeds)
    summary["ci_low"], summary["ci_high"] = summary["mean"] - half, summary["mean"] + half
    return summary


def paired_effects(metrics: pd.DataFrame, *, endpoint: str = "normalized_discovery_auc") -> pd.DataFrame:
    """Retain literal per-seed factorial effects with complete paired identities."""
    keys = ["task_id", "model_id", "acquisition_rule", "case", "scenario", "seed"]
    policies = ["ei", "set_ry", "set_rx", "set_sa_bo"]
    selected = metrics.loc[metrics.policy.isin(policies)]
    if selected.duplicated([*keys, "policy"]).any():
        raise ValueError("Duplicate run identities in factorial figure inputs")
    pivot = selected.pivot(index=keys, columns="policy", values=endpoint)
    if set(policies) - set(pivot.columns) or pivot[policies].isna().any().any():
        raise ValueError("Factorial figure inputs require all four policies for every paired run")
    result = pivot.reset_index()
    result["ry_gain"] = result.set_ry - result.ei
    result["rx_gain"] = result.set_rx - result.ei
    result["full_gain"] = result.set_sa_bo - result.ei
    result["interaction"] = result.set_sa_bo - result.set_ry - result.set_rx + result.ei
    return result


def resolve_policies(frame: pd.DataFrame, configured: list[str] | None = None) -> list[str]:
    """Return active policies preserving preferred/configured ordering."""
    present = set(frame["policy"].dropna().astype(str).unique())
    base = list(configured) if configured else list(STRATEGY_POLICIES)
    ordered = [policy for policy in base if policy in present]
    extras = sorted(present - set(ordered))
    return [*ordered, *extras]


def paired_strategy_effects(
    metrics: pd.DataFrame,
    *,
    endpoint: str = "normalized_discovery_auc",
    policies: list[str] | None = None,
    baseline: str = "ei",
) -> pd.DataFrame:
    """Return complete per-run differences for every active policy against baseline."""
    keys = ["task_id", "model_id", "acquisition_rule", "case", "scenario", "seed"]
    missing_columns = {*keys, "policy", endpoint} - set(metrics.columns)
    if missing_columns:
        raise ValueError(f"Strategy comparison is missing columns: {sorted(missing_columns)}")
    if policies is None:
        active = list(STRATEGY_POLICIES)
        selected = metrics.loc[metrics.policy.isin(active)]
        if selected.duplicated([*keys, "policy"]).any():
            raise ValueError("Duplicate run identities in paired strategy inputs")
        pivot = selected.pivot(index=keys, columns="policy", values=endpoint)
        if set(active) - set(pivot.columns) or pivot[active].isna().any().any():
            raise ValueError(f"Paired strategy inputs require all {len(active)} policies for every run identity")
    else:
        active = resolve_policies(metrics, policies)
        if baseline not in active:
            raise ValueError(f"Paired strategy baseline '{baseline}' is missing from campaign metrics")
        selected = metrics.loc[metrics.policy.isin(active)]
        if selected.duplicated([*keys, "policy"]).any():
            raise ValueError("Duplicate run identities in paired strategy inputs")
        pivot = selected.pivot(index=keys, columns="policy", values=endpoint)
        if pivot[active].isna().any().any():
            raise ValueError("Paired strategy inputs require complete paired runs across active policies")
    rows = []
    for policy in active:
        if policy == baseline:
            continue
        effect = pivot[[baseline, policy]].reset_index().rename(
            columns={baseline: "baseline_value", policy: "strategy_value"}
        )
        effect["policy"] = policy
        effect["baseline"] = baseline
        effect["endpoint"] = endpoint
        effect["gain"] = effect.strategy_value - effect.baseline_value
        rows.append(effect)
    return pd.concat(rows, ignore_index=True)


def initial_model_scorecard(database: Path, metrics: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Use only L0 OOF predictions to rank models against later discovery outcomes."""
    rows = []
    with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as connection:
        for key, blob in connection.execute(
            "SELECT run_key, calibration_observations FROM runs "
            "WHERE json_extract(run_key, '$[5]') = 'set_ry' ORDER BY run_key"
        ):
            task, model, acquisition, case, seed, policy = json.loads(key)
            if policy != "set_ry" or blob is None:
                continue
            columns = {
                "sample_id", "round", "split_status", "split_type", "mu", "sigma_raw",
                "actual_y", "target_denominator", "train_ids_sha256",
            }
            frames = []
            with gzip.GzipFile(fileobj=io.BytesIO(blob)) as stream:
                for chunk in pd.read_csv(stream, dtype={"sample_id": str}, chunksize=4096,
                                         usecols=lambda name, columns=columns: name in columns):
                    first_round = chunk["round"].eq(1)
                    frames.append(chunk.loc[first_round])
                    if chunk["round"].gt(1).any():
                        break
            initial = pd.concat(frames, ignore_index=True)
            if "split_status" in initial:
                initial = initial.loc[initial.split_status.eq("used")]
            ood = initial.loc[initial.split_type.isin(["frontier", "cluster"])].copy()
            if ood.empty:
                raise ValueError(f"L0 scorecard has no usable OOD observations: {key}")
            alpha = 0.1
            z = 1.6448536269514722
            low, high = ood.mu - z * ood.sigma_raw, ood.mu + z * ood.sigma_raw
            ood["score"] = (
                high - low + 2 / alpha * np.maximum(low - ood.actual_y, 0)
                + 2 / alpha * np.maximum(ood.actual_y - high, 0)
            ) / ood.target_denominator
            score = ood.groupby("sample_id").score.mean().mean()
            rows.append({
                "task_id": task, "model_id": model, "acquisition_rule": acquisition,
                "case": case, "seed": seed, "initial_ood_winkler": float(score),
                "initial_ood_unique_ids": ood.sample_id.nunique(),
                "initial_train_ids_sha256": initial.train_ids_sha256.iloc[0],
                "score_scope": "L0_only_frontier_and_cluster_OOF_sample_mean_raw_intervals",
            })
    keys = ["task_id", "model_id", "acquisition_rule", "case", "seed"]
    scores = pd.DataFrame(rows)
    outcomes = metrics.loc[metrics.policy.isin(["ei", "set_sa_bo"])]
    outcome_pivot = outcomes.pivot(index=keys, columns="policy", values="normalized_discovery_auc")
    if len(scores) != len(outcome_pivot) or outcome_pivot.isna().any().any():
        raise ValueError("L0 scorecard requires each model's paired OOF fit and both campaign outcomes")
    joined = scores.merge(outcome_pivot.reset_index(), on=keys, validate="one_to_one")
    if len(joined) != len(scores):
        raise ValueError("L0 scorecard identities do not match campaign outcome identities")
    contexts = []
    for values, group in joined.groupby(["task_id", "case", "seed"], sort=True):
        for policy in ("ei", "set_sa_bo"):
            tau = kendalltau(-group.initial_ood_winkler, group[policy]).statistic
            contexts.append({
                **dict(zip(("task_id", "case", "seed"), values, strict=True)),
                "policy": policy, "n_models": len(group), "kendall_tau": float(tau),
                "tied_rank": bool(np.isnan(tau)),
                "interpretation": "two_models_give_concordant_discordant_or_tied_pair_only",
            })
    return joined, pd.DataFrame(contexts)
