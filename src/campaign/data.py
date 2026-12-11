"""Data preparation, deduplication, and scenario generation for simulated design campaigns."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class CampaignData:
    """Read-only dataset context encapsulating evaluation targets and cluster identities."""

    ids: np.ndarray
    features: pd.DataFrame
    targets: np.ndarray
    clusters: np.ndarray
    top: np.ndarray
    high: np.ndarray
    provenance: pd.DataFrame
    high_threshold: float
    top_threshold: float
    text_features: pd.DataFrame = field(default_factory=pd.DataFrame)


def prepare_data(
    frame: pd.DataFrame,
    spec: dict[str, Any],
    *,
    composition_clusters: bool = False,
) -> CampaignData:
    """Pre-compute evaluation thresholds, deduplicate records, and fix KMeans clusters."""
    identity = list(spec["identity_columns"])
    roles = dict(spec["feature_roles"])
    features = list(roles)
    target = str(spec["target"])
    id_column = str(spec["id_column"])
    property_columns = list(spec.get("property_columns", [target]))

    text = list(spec.get("text_columns", []))
    excluded = {id_column, target, *property_columns}
    if excluded.intersection(features + identity + text):
        raise ValueError("Target and property columns must not be included in feature roles")
    if len(set(identity)) != len(identity) or not set(features).issubset(identity):
        raise ValueError("Identity columns must include every model feature")
    if len(set(text)) != len(text) or set(text).intersection(features):
        raise ValueError("Text columns must be unique and separate from numeric features")
    if not features or set(roles.values()) - {"composition", "processing", "structure"}:
        raise ValueError(
            "All feature roles must be explicitly declared as 'composition', 'processing', or 'structure'"
        )

    required = set(identity + features + text + [target, id_column])
    if missing := required - set(frame.columns):
        raise ValueError(f"Missing required columns in dataset: {sorted(missing)}")

    if frame[id_column].isna().any() or frame[id_column].astype(str).duplicated().any():
        raise ValueError("Sample IDs must be present and unique before deduplication")
    if frame[id_column].astype(str).str.strip().eq("").any():
        raise ValueError("Sample IDs must not be empty")
    if frame[identity].isna().any().any():
        raise ValueError("Missing values in identity columns; resolve before deduplication")

    numeric_cols = features + [target]
    values = frame[numeric_cols].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(values.to_numpy(dtype=float)).all():
        raise ValueError("Campaign features and target must contain finite numeric values")

    clean_frame = frame.copy()
    clean_frame[numeric_cols] = values
    if "identity_decimals" in spec:
        decimals = spec["identity_decimals"]
        if type(decimals) is not int or not 0 <= decimals <= 15:
            raise ValueError("identity_decimals must be an integer between 0 and 15")
        numeric_identity = clean_frame[identity].select_dtypes(include="number").columns
        if not np.isfinite(clean_frame[numeric_identity].to_numpy(dtype=float)).all():
            raise ValueError("Numeric identity columns must be finite")
        clean_frame[numeric_identity] = clean_frame[numeric_identity].round(decimals)
    clean_frame[id_column] = clean_frame[id_column].astype(str)
    duplicate_policy = spec.get("duplicate_policy", "legacy_mean")
    if duplicate_policy not in {"legacy_mean", "forbid"}:
        raise ValueError("duplicate_policy must be 'legacy_mean' or 'forbid'")
    duplicate_rows = clean_frame.duplicated(identity, keep=False)
    if duplicate_policy == "forbid":
        if duplicate_rows.any():
            colliding_ids = clean_frame.loc[duplicate_rows, id_column].tolist()
            raise ValueError(
                "Curated input must have one explicit record per identity; no target mean or "
                f"row-order selection is permitted. Colliding IDs: {colliding_ids}"
            )
        provenance_columns = list(spec.get("provenance_columns", []))
        if len(set(provenance_columns)) != len(provenance_columns) or not set(
            provenance_columns
        ).issubset(clean_frame.columns):
            raise ValueError("provenance_columns must be distinct columns in the curated input")
        provenance = clean_frame[[id_column, *provenance_columns]].rename(
            columns={id_column: "sample_id"}
        )
        provenance["source_ids"] = provenance["sample_id"].map(
            lambda sample_id: json.dumps([sample_id], ensure_ascii=False)
        )
        provenance["repeat_count"] = 1
        unique_df = clean_frame.copy().reset_index(drop=True)
    else:
        # Legacy target averaging is only for reproducibility of released inputs.
        records: list[pd.Series] = []
        provenance_records: list[dict[str, Any]] = []
        for _, group in clean_frame.groupby(identity, sort=False, dropna=False):
            record = group.iloc[0].copy()
            record[target] = float(group[target].mean())
            records.append(record)
            provenance_records.append(
                {
                    "sample_id": str(record[id_column]),
                    "source_ids": json.dumps(group[id_column].tolist(), ensure_ascii=False),
                    "repeat_count": len(group),
                    **(
                        {"distinct_processing_texts": len(group[text].drop_duplicates())}
                        if text
                        else {}
                    ),
                }
            )
        unique_df = pd.DataFrame(records).reset_index(drop=True)
        provenance = pd.DataFrame(provenance_records)
    x = unique_df[features].astype(float)
    y = unique_df[target].to_numpy(dtype=float)
    ids = unique_df[id_column].to_numpy(dtype=str)

    if len(y) < 3:
        raise ValueError("At least three unique alloy/processing identities are required")

    top_fraction = float(spec.get("top_fraction", 0.05))
    high_quantile = float(spec.get("high_quantile", 0.80))
    if not 0.0 < top_fraction < 1.0 or not 0.0 < high_quantile < 1.0:
        raise ValueError("top_fraction and high_quantile must lie strictly between 0 and 1")

    # Fixed KMeans clustering on standardized input features
    cluster_cfg = spec.get("clusters", {"count": 5, "seed": 42, "n_init": 10})
    cluster_count = int(cluster_cfg.get("count", 5))
    if not 1 <= cluster_count <= len(y):
        raise ValueError("Invalid cluster count configured")

    clustering_features = x
    if composition_clusters:
        clustering_features = x[[name for name in features if roles[name] == "composition"]]
    variable = clustering_features.loc[:, clustering_features.nunique() > 1]
    if variable.empty:
        raise ValueError("No varying features available for KMeans clustering")

    scaled_x = StandardScaler().fit_transform(variable.to_numpy())
    clusters = KMeans(
        n_clusters=cluster_count,
        n_init=cluster_cfg.get("n_init", 10),
        random_state=cluster_cfg.get("seed", 42),
    ).fit_predict(scaled_x)
    if len(np.unique(clusters)) != cluster_count:
        raise ValueError(
            "Fewer distinct clusters than configured; revise the clustering specification"
        )

    top_count = int(np.ceil(top_fraction * len(y)))
    top_indices = np.lexsort((ids, -y))[:top_count]
    top_mask = np.zeros(len(y), dtype=bool)
    top_mask[top_indices] = True
    top_threshold = float(y[top_indices[-1]])

    high_threshold = float(np.quantile(y, high_quantile))
    high_mask = y >= high_threshold

    return CampaignData(
        ids=ids,
        features=x,
        targets=y,
        clusters=clusters,
        top=top_mask,
        high=high_mask,
        provenance=provenance,
        high_threshold=high_threshold,
        top_threshold=top_threshold,
        text_features=unique_df[text],
    )


def _eligible_mask(
    data: CampaignData,
    case: dict[str, Any],
    *,
    word_protocol: bool = False,
    design_protocol: bool = False,
) -> np.ndarray:
    """Return boolean mask of pool records eligible for initial L0 sampling."""
    scenario = str(case["scenario"])
    frontier_eligible = (
        data.targets < data.high_threshold
        if design_protocol
        else data.targets <= data.high_threshold
        if word_protocol
        else ~data.high
    )
    if scenario == "random":
        return ~data.top
    if scenario == "S1":
        if design_protocol:
            frontier_eligible = frontier_eligible & ~data.top
        return frontier_eligible
    if scenario == "S2":
        hidden = case["hidden_cluster"]
        eligible_mask = data.clusters != hidden
        if not word_protocol:
            eligible_mask = eligible_mask & ~data.top
        return eligible_mask
    if scenario == "S3":
        hidden = case["hidden_cluster"]
        eligible_mask = (data.clusters != hidden) & frontier_eligible
        if not word_protocol:
            eligible_mask = eligible_mask & ~data.top
        return eligible_mask
    raise ValueError(f"Unsupported scenario: {scenario}")


def make_cases(
    data: CampaignData,
    batch_size: int,
    scenarios: Sequence[str] = ("S1", "S2", "S3"),
    *,
    initial_fraction: float | None = None,
    min_samples: int = 5,
    min_initial_samples: int | None = None,
    word_protocol: bool = False,
    design_protocol: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate campaign evaluation scenarios and audit skipped infeasible clusters."""
    cases: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    if "random" in scenarios:
        cases.append({"case": "random_split", "scenario": "random", "hidden_cluster": None})

    if "S1" in scenarios:
        cases.append({"case": "S1_top20", "scenario": "S1", "hidden_cluster": None})

    minimum = max(2 if design_protocol else min_samples + 1, int(min_initial_samples or 0))
    for cluster in sorted(np.unique(data.clusters)):
        cluster_mask = data.clusters == cluster
        size = int(np.sum(cluster_mask))
        has_top = bool(np.any(data.top & cluster_mask))
        if not has_top:
            continue

        for scenario in ("S2", "S3"):
            if scenario not in scenarios:
                continue
            case = {
                "case": f"{scenario}_cluster_{cluster}",
                "scenario": scenario,
                "hidden_cluster": int(cluster),
            }
            if size < 2 * batch_size:
                skipped.append({**case, "size": size, "reason": "fewer_than_two_batches"})
            elif initial_fraction is not None:
                eligible_count = int(
                    np.sum(
                        _eligible_mask(
                            data, case, word_protocol=word_protocol, design_protocol=design_protocol
                        )
                    )
                )
                init_size = int(np.ceil(initial_fraction * eligible_count))
                if init_size < minimum or init_size >= len(data.ids):
                    skipped.append({
                        **case,
                        "size": size,
                        "eligible_outside_cluster": eligible_count,
                        "reason": "insufficient_eligible_outside_cluster",
                    })
                else:
                    cases.append(case)
            else:
                cases.append(case)

    return cases, skipped


def initial_indices(
    data: CampaignData,
    case: dict[str, Any],
    seed: int,
    initial_fraction: float,
    min_samples: int = 5,
    *,
    word_protocol: bool = False,
    design_protocol: bool = False,
) -> np.ndarray:
    """Sample initial labelled set L0 uniformly at random from eligible scenario subset."""
    eligible = np.flatnonzero(
        _eligible_mask(data, case, word_protocol=word_protocol, design_protocol=design_protocol)
    )

    size = int(np.ceil(initial_fraction * len(eligible)))
    minimum = 2 if design_protocol else min_samples + 1
    if size < minimum or size >= len(data.ids):
        raise ValueError(
            f"Initial labelled size ({size}) must be at least {minimum} "
            f"and leave remaining candidate pool (total: {len(data.ids)})"
        )

    rng = np.random.default_rng(seed)
    initial = np.sort(rng.choice(eligible, size=size, replace=False))
    if design_protocol:
        pool = np.ones(len(data.ids), dtype=bool)
        pool[initial] = False
        if data.top[initial].any() or not (data.top[pool].any() and (~data.top[pool]).any()):
            raise ValueError("Design campaign requires every Top alloy and ordinary alloys in U0")
    return initial
