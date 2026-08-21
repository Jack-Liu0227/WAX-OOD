from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd
from scipy import stats

from .local_support import DEFAULT_K_VALUES, partial_spearman


def benjamini_hochberg(values: Iterable[float]) -> np.ndarray:
    pvalues = np.asarray(list(values), dtype=float)
    adjusted = np.full_like(pvalues, np.nan)
    valid = np.flatnonzero(np.isfinite(pvalues))
    if not len(valid):
        return adjusted
    order = valid[np.argsort(pvalues[valid])]
    ranked = pvalues[order] * len(order) / np.arange(1, len(order) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adjusted[order] = np.clip(ranked, 0.0, 1.0)
    return adjusted


def _correlation(x: pd.Series, y: pd.Series) -> dict[str, float | int]:
    frame = pd.DataFrame({"x": pd.to_numeric(x, errors="coerce"), "y": pd.to_numeric(y, errors="coerce")}).dropna()
    if len(frame) < 3 or frame["x"].nunique() < 2 or frame["y"].nunique() < 2:
        return {
            "n": len(frame),
            "spearman_r": np.nan,
            "spearman_p": np.nan,
            "pearson_r": np.nan,
            "pearson_p": np.nan,
        }
    spearman = stats.spearmanr(frame["x"], frame["y"])
    pearson = stats.pearsonr(frame["x"], frame["y"])
    return {
        "n": len(frame),
        "spearman_r": float(spearman.statistic),
        "spearman_p": float(spearman.pvalue),
        "pearson_r": float(pearson.statistic),
        "pearson_p": float(pearson.pvalue),
    }


def _scopes(samples: pd.DataFrame) -> list[tuple[str, set[str]]]:
    output = [("combined", set(samples["sample_id"]))]
    for subset, group in samples.groupby("test_subset", sort=True):
        if subset != "combined" or len(group) != len(samples):
            output.append((str(subset), set(group["sample_id"])))
    return output


def correlation_analysis(samples: pd.DataFrame, feature_table: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    for scope, sample_ids in _scopes(samples):
        scoped_samples = samples[samples["sample_id"].isin(sample_ids)].copy()
        metrics = _correlation(
            scoped_samples["sample_wax_intensity"],
            np.log1p(scoped_samples["relative_error"]),
        )
        records.append(
            {
                "scope": scope,
                "relation": "sample_wax_to_error",
                "feature": "__all__",
                "role": "all",
                "x": "sample_wax_intensity",
                "y": "log1p_relative_error",
                **metrics,
            }
        )
        absolute_error = pd.to_numeric(scoped_samples.get("absolute_error"), errors="coerce")
        support_signals = [("sample_wax", "sample_wax_intensity")]
        support_signals.extend(
            (f"knn_k{k}", f"knn_distance_k{k}")
            for k in DEFAULT_K_VALUES
            if f"knn_distance_k{k}" in scoped_samples
        )
        for signal, column in support_signals:
            records.append(
                {
                    "scope": scope,
                    "relation": f"{signal}_to_absolute_error",
                    "feature": "__all__",
                    "role": "all",
                    "x": column,
                    "y": "absolute_error",
                    **_correlation(scoped_samples[column], absolute_error),
                }
            )
            if "target_extremity" in scoped_samples:
                partial = partial_spearman(
                    scoped_samples[column], absolute_error, scoped_samples["target_extremity"]
                )
                records.append(
                    {
                        "scope": scope,
                        "relation": f"{signal}_to_absolute_error_partial_target_extremity",
                        "feature": "__all__",
                        "role": "all",
                        "x": column,
                        "y": "absolute_error",
                        "control": "target_extremity",
                        **partial,
                        "pearson_r": np.nan,
                        "pearson_p": np.nan,
                    }
                )
        if "target_extremity" in scoped_samples:
            records.append(
                {
                    "scope": scope,
                    "relation": "target_extremity_to_absolute_error",
                    "feature": "__all__",
                    "role": "target_control",
                    "x": "target_extremity",
                    "y": "absolute_error",
                    **_correlation(scoped_samples["target_extremity"], absolute_error),
                }
            )
        scoped_features = feature_table[feature_table["sample_id"].isin(sample_ids)]
        sample_lookup = scoped_samples.set_index("sample_id")
        for (feature, role), group in scoped_features.groupby(["feature", "role"], sort=True):
            joined = group.join(
                sample_lookup[["sample_wax_intensity", "relative_error"]],
                on="sample_id",
                validate="many_to_one",
            )
            relationships = (
                ("raw_feature_to_wax", "raw_value", "sample_wax_intensity", joined["sample_wax_intensity"]),
                ("raw_feature_to_error", "raw_value", "log1p_relative_error", np.log1p(joined["relative_error"])),
                ("deviation_to_wax", "absolute_deviation", "sample_wax_intensity", joined["sample_wax_intensity"]),
                ("deviation_to_error", "absolute_deviation", "log1p_relative_error", np.log1p(joined["relative_error"])),
                ("feature_wax_to_error", "feature_wax_relevance", "log1p_relative_error", np.log1p(joined["relative_error"])),
            )
            for relation, x_name, y_name, y_values in relationships:
                records.append(
                    {
                        "scope": scope,
                        "relation": relation,
                        "feature": feature,
                        "role": role,
                        "x": x_name,
                        "y": y_name,
                        **_correlation(joined[x_name], y_values),
                    }
                )
    output = pd.DataFrame.from_records(records)
    if output.empty:
        return output
    output["spearman_q"] = np.nan
    output["pearson_q"] = np.nan
    if "control" not in output:
        output["control"] = ""
    output["control"] = output["control"].fillna("")
    for _, indices in output.groupby(["scope", "relation"], sort=False).groups.items():
        output.loc[indices, "spearman_q"] = benjamini_hochberg(output.loc[indices, "spearman_p"])
        output.loc[indices, "pearson_q"] = benjamini_hochberg(output.loc[indices, "pearson_p"])
    return output


def _standardized_effects(x: np.ndarray, mediator: np.ndarray, y: np.ndarray) -> tuple[float, float, float, float, float]:
    stacked = np.column_stack([x, mediator, y]).astype(float)
    standard_deviation = stacked.std(axis=0, ddof=0)
    if np.any(standard_deviation <= np.finfo(float).eps):
        raise ValueError("zero variance")
    standardized = (stacked - stacked.mean(axis=0)) / standard_deviation
    correlation = np.corrcoef(standardized, rowvar=False)
    r_xm, r_xy, r_my = correlation[0, 1], correlation[0, 2], correlation[1, 2]
    denominator = 1.0 - r_xm**2
    if denominator <= 1e-10:
        raise ValueError("X and mediator are collinear")
    a = r_xm
    b = (r_my - r_xm * r_xy) / denominator
    direct = (r_xy - r_xm * r_my) / denominator
    indirect = a * b
    return float(a), float(b), float(r_xy), float(direct), float(indirect)


def _bootstrap_indirect(
    x: np.ndarray,
    mediator: np.ndarray,
    y: np.ndarray,
    *,
    iterations: int,
    rng: np.random.Generator,
) -> np.ndarray:
    effects: list[np.ndarray] = []
    sample_count = len(x)
    chunk_size = max(1, min(256, 1_000_000 // max(1, sample_count)))
    epsilon = np.finfo(float).eps
    generated = 0
    while generated < iterations:
        size = min(chunk_size, iterations - generated)
        indices = rng.integers(0, sample_count, size=(size, sample_count))
        x_values = x[indices]
        mediator_values = mediator[indices]
        y_values = y[indices]
        x_centered = x_values - x_values.mean(axis=1, keepdims=True)
        mediator_centered = mediator_values - mediator_values.mean(axis=1, keepdims=True)
        y_centered = y_values - y_values.mean(axis=1, keepdims=True)
        x_scale = np.sqrt(np.mean(np.square(x_centered), axis=1))
        mediator_scale = np.sqrt(np.mean(np.square(mediator_centered), axis=1))
        y_scale = np.sqrt(np.mean(np.square(y_centered), axis=1))
        valid = (x_scale > epsilon) & (mediator_scale > epsilon) & (y_scale > epsilon)
        with np.errstate(divide="ignore", invalid="ignore"):
            r_xm = np.mean(x_centered * mediator_centered, axis=1) / (x_scale * mediator_scale)
            r_xy = np.mean(x_centered * y_centered, axis=1) / (x_scale * y_scale)
            r_my = np.mean(mediator_centered * y_centered, axis=1) / (mediator_scale * y_scale)
            r_xm = np.clip(r_xm, -1.0, 1.0)
            denominator = 1.0 - np.square(r_xm)
            valid &= denominator > 1e-10
            indirect = r_xm * (r_my - r_xm * r_xy) / denominator
        valid &= np.isfinite(indirect)
        effects.append(indirect[valid])
        generated += size
    return np.concatenate(effects) if effects else np.asarray([], dtype=float)


def _mediation_record(
    scope: str,
    feature: str,
    role: str,
    x: pd.Series,
    mediator: pd.Series,
    y: pd.Series,
    *,
    iterations: int,
    min_n: int,
    rng: np.random.Generator,
) -> dict[str, object]:
    data = pd.DataFrame({"x": x, "m": mediator, "y": y}).apply(pd.to_numeric, errors="coerce").dropna()
    base: dict[str, object] = {"scope": scope, "feature": feature, "role": role, "n": len(data)}
    if len(data) < min_n:
        return {**base, "status": "insufficient_n"}
    try:
        a, b, total, direct, indirect = _standardized_effects(
            data["x"].to_numpy(), data["m"].to_numpy(), data["y"].to_numpy()
        )
    except ValueError as exc:
        return {**base, "status": str(exc)}
    bootstrap = _bootstrap_indirect(
        data["x"].to_numpy(),
        data["m"].to_numpy(),
        data["y"].to_numpy(),
        iterations=iterations,
        rng=rng,
    )
    if len(bootstrap) < max(100, int(iterations * 0.8)):
        return {**base, "status": "insufficient_valid_bootstrap"}
    nonpositive = (np.count_nonzero(bootstrap <= 0) + 1) / (len(bootstrap) + 1)
    nonnegative = (np.count_nonzero(bootstrap >= 0) + 1) / (len(bootstrap) + 1)
    return {
        **base,
        "status": "ok",
        "a": a,
        "b": b,
        "total_effect": total,
        "direct_effect": direct,
        "indirect_effect": indirect,
        "indirect_ci_low": float(np.quantile(bootstrap, 0.025)),
        "indirect_ci_high": float(np.quantile(bootstrap, 0.975)),
        "indirect_p": min(1.0, 2.0 * min(nonpositive, nonnegative)),
        "bootstrap_valid": len(bootstrap),
    }


def mediation_analysis(
    samples: pd.DataFrame,
    feature_table: pd.DataFrame,
    *,
    iterations: int = 2_000,
    min_n: int = 20,
    random_state: int = 42,
) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    seed_sequence = np.random.SeedSequence(random_state)
    scopes = _scopes(samples)
    child_seeds = iter(seed_sequence.spawn(max(1, len(scopes) * (feature_table["feature"].nunique() + 2))))
    for scope, sample_ids in scopes:
        scoped_samples = samples[samples["sample_id"].isin(sample_ids)].set_index("sample_id")
        scoped_features = feature_table[feature_table["sample_id"].isin(sample_ids)]
        y = np.log1p(scoped_samples["relative_error"])
        for (feature, role), group in scoped_features.groupby(["feature", "role"], sort=True):
            indexed = group.set_index("sample_id")
            records.append(
                _mediation_record(
                    scope,
                    str(feature),
                    str(role),
                    indexed["absolute_deviation"],
                    indexed["feature_wax_relevance"],
                    y,
                    iterations=iterations,
                    min_n=min_n,
                    rng=np.random.default_rng(next(child_seeds)),
                )
            )
        for role, group in scoped_features.groupby("role", sort=True):
            deviation = group.pivot(index="sample_id", columns="feature", values="absolute_deviation")
            relevance = group.groupby("sample_id")["feature_wax_relevance"].sum()
            group_shift = pd.Series(
                np.sqrt(np.square(deviation).sum(axis=1)),
                index=deviation.index,
            )
            records.append(
                _mediation_record(
                    scope,
                    f"__{role}__",
                    str(role),
                    group_shift,
                    relevance,
                    y,
                    iterations=iterations,
                    min_n=min_n,
                    rng=np.random.default_rng(next(child_seeds)),
                )
            )
    output = pd.DataFrame.from_records(records)
    if output.empty:
        return output
    output["indirect_q"] = np.nan
    for _, indices in output.groupby("scope", sort=False).groups.items():
        if "indirect_p" in output:
            output.loc[indices, "indirect_q"] = benjamini_hochberg(output.loc[indices, "indirect_p"])
    return output


def quantile_trend(samples: pd.DataFrame, bins: int = 5) -> pd.DataFrame:
    valid = samples[["sample_wax_intensity", "relative_error"]].dropna().copy()
    if len(valid) < 3:
        return pd.DataFrame()
    actual_bins = min(bins, valid["sample_wax_intensity"].nunique(), len(valid))
    if actual_bins < 2:
        return pd.DataFrame()
    valid["bin"] = pd.qcut(valid["sample_wax_intensity"], actual_bins, duplicates="drop")
    return (
        valid.groupby("bin", observed=True)
        .agg(
            wax_median=("sample_wax_intensity", "median"),
            error_median=("relative_error", "median"),
            error_q25=("relative_error", lambda values: values.quantile(0.25)),
            error_q75=("relative_error", lambda values: values.quantile(0.75)),
            n=("relative_error", "size"),
        )
        .reset_index(drop=True)
    )
