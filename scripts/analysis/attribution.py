from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from scripts.data_processing.partitions import SplitJob
from scripts.data_processing.predictions import normalize_sample_id
from wax import AttributionConfig, OTConfig, PreprocessConfig, WaxPipeline

ADDITIVITY_ATOL = 1e-08


def feature_pattern_descriptors(
    feature_rows: pd.DataFrame, *, baseline_strategy: str, selected_role: str = "composition"
) -> pd.DataFrame:
    """Derive fold-level pattern descriptors from additive feature contributions.

    The reference pattern is the unweighted mean of the baseline fold vectors,
    exactly as in the publication. Feature order follows the explicit table keys.
    """
    keys = ["task_id", "split_id", "base_strategy", "fold_label"]
    required = [*keys, "feature_name", "role", "global_feature_wax_relevance", "wax_distance"]
    if missing := set(required).difference(feature_rows.columns):
        raise ValueError(f"Missing feature contribution columns: {sorted(missing)}")
    rows = feature_rows[required].copy()
    if rows[keys + ["feature_name", "role"]].isna().any().any():
        raise ValueError("Feature contribution identities and roles must be present")
    if rows.duplicated(["task_id", "split_id", "feature_name"]).any():
        raise ValueError("Duplicate split/feature identities")
    values = rows[["global_feature_wax_relevance", "wax_distance"]].to_numpy(float)
    if not np.isfinite(values).all() or (values[:, 1] <= 0).any() or (values[:, 0] < 0).any():
        raise ValueError("Feature contributions must be nonnegative with positive finite distance")
    rows["feature_share"] = values[:, 0] / values[:, 1]
    totals = rows.groupby(["task_id", "split_id"]).feature_share.sum()
    if not np.allclose(totals, 1, rtol=1e-8, atol=1e-8):
        raise ValueError("Feature shares do not sum to one")
    records = []
    for task, group in rows.groupby("task_id", sort=False):
        if (group.groupby("feature_name").role.nunique() != 1).any():
            raise ValueError(f"Inconsistent feature roles for {task}")
        if (
            (
                group.groupby("split_id")[["wax_distance", "base_strategy", "fold_label"]].nunique()
                != 1
            )
            .any()
            .any()
        ):
            raise ValueError(f"Inconsistent split identities or distance for {task}")
        wide = group.pivot(index=keys[1:], columns="feature_name", values="feature_share").fillna(0)
        baseline = wide[wide.index.get_level_values("base_strategy") == baseline_strategy]
        if baseline.empty:
            raise ValueError(f"Missing reference strategy {baseline_strategy!r} for {task}")
        reference = baseline.mean().to_numpy(float)
        roles = group.drop_duplicates("feature_name").set_index("feature_name").role
        selection = [roles[name] == selected_role for name in wide.columns]
        for identity, row in wide.iterrows():
            vector = row.to_numpy(float)
            denominator = float(np.linalg.norm(vector) * np.linalg.norm(reference))
            records.append(
                {
                    "task_id": task,
                    **dict(zip(keys[1:], identity)),
                    "pattern_distance": float(1 - np.dot(vector, reference) / denominator),
                    "hhi": float(np.sum(vector**2)),
                    "top1_share": float(np.max(vector)),
                    "composition_share": float(sum(vector[selection])),
                }
            )
    return pd.DataFrame.from_records(records)


@dataclass(frozen=True, slots=True)
class WaxSettings:
    p: float = 1.0
    q: float = 2.0
    alpha: float | None = None
    beta: float | None = None
    solver: str = "exact"
    reg: float | None = None
    device: str = "auto"
    scaler: str = "standard"
    missing: str = "median"
    fit_scope: str = "train"
    variance_floor_abs: float = 0.0
    variance_floor_rel: float = 1e-08
    attribution_mode: str = "coupling_conditioned"
    max_dense_bytes: int = 1 << 30
    max_iter: int = 1000000

    def __post_init__(self) -> None:
        if self.scaler not in {"standard", "robust", "minmax", "none"}:
            raise ValueError("scaler must be standard, robust, minmax, or none")
        if self.missing not in {"median", "raise"}:
            raise ValueError("missing must be median or raise")
        if self.fit_scope not in {"train", "joint"}:
            raise ValueError("fit_scope must be train or joint")
        if self.attribution_mode not in {"coupling_conditioned", "gradient"}:
            raise ValueError("attribution_mode must be coupling_conditioned or gradient")
        if self.variance_floor_abs < 0 or self.variance_floor_rel < 0:
            raise ValueError("variance floors must be non-negative")
        if self.max_dense_bytes <= 0:
            raise ValueError("max_dense_bytes must be positive")
        if self.max_iter <= 0:
            raise ValueError("max_iter must be positive")
        if self.attribution_mode == "coupling_conditioned":
            if not np.isclose(self.p, 1.0) or not np.isclose(self.q, 2.0):
                raise ValueError("coupling_conditioned attribution requires p=1 and q=2")
            if self.alpha is not None and (not np.isclose(self.alpha, 1.0)):
                raise ValueError("coupling_conditioned attribution requires alpha=1 when set")
            if self.beta is not None and (not np.isclose(self.beta, 2.0)):
                raise ValueError("coupling_conditioned attribution requires beta=2 when set")

    def as_dict(self) -> dict[str, Any]:
        return {
            "p": self.p,
            "q": self.q,
            "alpha": self.alpha,
            "beta": self.beta,
            "solver": self.solver,
            "reg": self.reg,
            "device": self.device,
            "scaler": self.scaler,
            "missing": self.missing,
            "fit_scope": self.fit_scope,
            "variance_floor_abs": self.variance_floor_abs,
            "variance_floor_rel": self.variance_floor_rel,
            "attribution_mode": self.attribution_mode,
            "max_dense_bytes": self.max_dense_bytes,
            "max_iter": self.max_iter,
            "weights": "uniform",
        }


@dataclass(slots=True)
class WaxComputation:
    distance: float
    source_sample_ids: tuple[str, ...]
    sample_ids: tuple[str, ...]
    feature_names: tuple[str, ...]
    feature_roles: dict[str, str]
    target_relevance: np.ndarray
    target_feature_relevance: np.ndarray
    source_scaled: np.ndarray
    target_scaled: np.ndarray
    matched_scaled: np.ndarray
    source_relevance: np.ndarray
    source_feature_relevance: np.ndarray
    feature_relevance: np.ndarray
    preprocess_metadata: dict[str, Any]
    cache_key: str
    cache_hit: bool = False

    @property
    def signed_deviation(self) -> np.ndarray:
        return self.target_scaled - self.matched_scaled

    @property
    def absolute_deviation(self) -> np.ndarray:
        return np.abs(self.signed_deviation)


def _identity_hash(identity: dict[str, Any], path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(str(identity.get("row_hash", "")).encode("utf-8"))
    if path.is_file():
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    elif not identity.get("row_hash"):
        raise FileNotFoundError(f"Missing split input: {path}")
    return digest.hexdigest()


def wax_cache_key(
    job: SplitJob,
    settings: WaxSettings,
    *,
    train: pd.DataFrame | None = None,
    test: pd.DataFrame | None = None,
) -> str:
    if (train is None) != (test is None):
        raise ValueError("Supply both train and test frames for cache identity")
    payload = {
        "train_hash": _identity_hash(job.train_identity, job.train_path),
        "test_hash": _identity_hash(job.test_identity, job.test_path),
        "features": list(job.feature_columns),
        "roles": job.feature_roles,
        "settings": settings.as_dict(),
        "schema_version": 6,
        "task": [
            job.mode,
            job.alloy,
            job.dataset,
            job.target,
            job.strategy,
            job.scenario,
            job.fold_index,
        ],
    }
    if train is not None and test is not None:
        for label, frame in (("train", train), ("test", test)):
            columns = [
                "ID",
                *job.feature_columns,
                *([job.target] if job.target in frame.columns else []),
            ]
            selected = frame.loc[:, columns]
            digest = hashlib.sha256(
                json.dumps([(c, str(selected[c].dtype)) for c in columns]).encode("utf-8")
            )
            digest.update(
                pd.util.hash_pandas_object(selected, index=False).to_numpy(dtype="uint64").tobytes()
            )
            payload[label + "_frame_sha256"] = digest.hexdigest()
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _sample_ids(frame: pd.DataFrame, label: str) -> tuple[str, ...]:
    if "ID" not in frame.columns:
        raise ValueError(f"{label} split file has no ID column")
    if frame["ID"].isna().any() or frame["ID"].astype(str).eq("").any():
        raise ValueError(f"{label} split file contains missing sample IDs")
    values = tuple(
        value if isinstance(value, str) else normalize_sample_id(value) for value in frame["ID"]
    )
    if len(set(values)) != len(values):
        raise ValueError(f"{label} split file contains duplicate sample IDs")
    return values


def _numeric_feature_frames(
    train: pd.DataFrame, test: pd.DataFrame, features: tuple[str, ...]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_features = train.loc[:, features].apply(pd.to_numeric, errors="coerce")
    test_features = test.loc[:, features].apply(pd.to_numeric, errors="coerce")
    train_output = train.copy()
    test_output = test.copy()
    train_output.loc[:, features] = train_features
    test_output.loc[:, features] = test_features
    return (train_output, test_output)


def _load_cache(path: Path, job: SplitJob, cache_key: str) -> WaxComputation:
    with np.load(path, allow_pickle=False) as data:
        if int(data["schema_version"].item()) != 6 or str(data["cache_key"].item()) != cache_key:
            raise ValueError(f"WaX cache metadata mismatch: {path}")
        source_sample_ids = tuple(str(value) for value in data["source_sample_ids"].tolist())
        sample_ids = tuple(str(value) for value in data["sample_ids"].tolist())
        feature_names = tuple(str(value) for value in data["feature_names"].tolist())
        expected_order = tuple(
            feature for feature in job.feature_columns if feature in feature_names
        )
        if feature_names != expected_order:
            raise ValueError(f"WaX cache feature mismatch: {path}")
        preprocess_metadata = json.loads(str(data["preprocess_json"].item()))
        computation = WaxComputation(
            distance=float(data["distance"]),
            source_sample_ids=source_sample_ids,
            sample_ids=sample_ids,
            feature_names=feature_names,
            feature_roles={feature: job.feature_roles[feature] for feature in feature_names},
            target_relevance=data["target_relevance"].astype(float),
            target_feature_relevance=data["target_feature_relevance"].astype(float),
            source_scaled=data["source_scaled"].astype(float),
            target_scaled=data["target_scaled"].astype(float),
            matched_scaled=data["matched_scaled"].astype(float),
            source_relevance=data["source_relevance"].astype(float),
            source_feature_relevance=data["source_feature_relevance"].astype(float),
            feature_relevance=data["feature_relevance"].astype(float),
            preprocess_metadata=preprocess_metadata,
            cache_key=cache_key,
            cache_hit=True,
        )
    return computation


def compute_or_load_wax(
    job: SplitJob,
    train: pd.DataFrame,
    test: pd.DataFrame,
    settings: WaxSettings,
    *,
    cache_dir: str | Path,
    force: bool = False,
) -> WaxComputation:
    cache_key = wax_cache_key(job, settings, train=train, test=test)
    cache_path = Path(cache_dir) / f"{cache_key}.npz"
    if cache_path.is_file() and (not force):
        cached = _load_cache(cache_path, job, cache_key)
        if cached.source_sample_ids != _sample_ids(train, "train"):
            raise ValueError(f"WaX cache source identity mismatch: {cache_path}")
        if cached.sample_ids != _sample_ids(test, "test"):
            raise ValueError(f"WaX cache sample identity mismatch: {cache_path}")
        return cached
    train_ready, test_ready = _numeric_feature_frames(train, test, job.feature_columns)
    train_ids = _sample_ids(train_ready, "train")
    test_ids = _sample_ids(test_ready, "test")
    train_ready.index = pd.Index(train_ids, name="sample_id")
    test_ready.index = pd.Index(test_ids, name="sample_id")
    pipeline = WaxPipeline(
        preprocess=PreprocessConfig(
            scaler=settings.scaler,
            missing=settings.missing,
            fit_scope=settings.fit_scope,
            variance_floor_abs=settings.variance_floor_abs,
            variance_floor_rel=settings.variance_floor_rel,
        ),
        ot=OTConfig(
            solver=settings.solver,
            p=settings.p,
            q=settings.q,
            reg=settings.reg,
            max_iter=settings.max_iter,
        ),
        attribution=AttributionConfig(
            alpha=settings.alpha,
            beta=settings.beta,
            mode=settings.attribution_mode,
            max_dense_bytes=settings.max_dense_bytes,
        ),
        device=settings.device,
    )
    result = pipeline.analyze(train_ready, test_ready, feature_cols=job.feature_columns)
    target_feature = result.sample_feature_relevance("target")
    source_feature = result.sample_feature_relevance("source")
    matched = result.matched_feature_values("target")
    feature_names = tuple(str(feature) for feature in target_feature.columns)
    target_scaled = result._target_scaled.copy()
    source_scaled = result._source_scaled.copy()
    preprocess_metadata = dict(result.metadata["preprocess"])
    computation = WaxComputation(
        distance=float(result.distance),
        source_sample_ids=train_ids,
        sample_ids=test_ids,
        feature_names=feature_names,
        feature_roles={feature: job.feature_roles[feature] for feature in feature_names},
        target_relevance=result.target_relevance.to_numpy(dtype=float),
        target_feature_relevance=target_feature.to_numpy(dtype=float),
        source_scaled=np.asarray(source_scaled, dtype=float),
        target_scaled=np.asarray(target_scaled, dtype=float),
        matched_scaled=matched.to_numpy(dtype=float),
        source_relevance=result.source_relevance.to_numpy(dtype=float),
        source_feature_relevance=source_feature.to_numpy(dtype=float),
        feature_relevance=result.feature_relevance.to_numpy(dtype=float),
        preprocess_metadata=preprocess_metadata,
        cache_key=cache_key,
    )
    np.testing.assert_allclose(
        computation.target_feature_relevance.sum(axis=1),
        computation.target_relevance,
        rtol=1e-08,
        atol=ADDITIVITY_ATOL,
    )
    np.testing.assert_allclose(
        computation.target_feature_relevance.sum(axis=0),
        computation.feature_relevance,
        rtol=1e-08,
        atol=ADDITIVITY_ATOL,
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache_path.with_name(cache_path.name + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(
            stream,
            schema_version=np.asarray(6),
            cache_key=np.asarray(cache_key),
            distance=np.asarray(computation.distance),
            source_sample_ids=np.asarray(computation.source_sample_ids),
            sample_ids=np.asarray(computation.sample_ids),
            feature_names=np.asarray(computation.feature_names),
            target_relevance=computation.target_relevance,
            target_feature_relevance=computation.target_feature_relevance,
            source_scaled=computation.source_scaled,
            target_scaled=computation.target_scaled,
            matched_scaled=computation.matched_scaled,
            source_relevance=computation.source_relevance,
            source_feature_relevance=computation.source_feature_relevance,
            feature_relevance=computation.feature_relevance,
            preprocess_json=np.asarray(
                json.dumps(computation.preprocess_metadata, sort_keys=True, separators=(",", ":"))
            ),
        )
    temporary.replace(cache_path)
    return computation


def build_wax_tables(
    job: SplitJob, test: pd.DataFrame, computation: WaxComputation
) -> tuple[pd.DataFrame, pd.DataFrame]:
    sample_count = len(computation.sample_ids)
    if computation.distance > 0:
        wax_share = computation.target_relevance / computation.distance
    else:
        wax_share = np.zeros(sample_count, dtype=float)
    samples = pd.DataFrame(
        {
            "sample_id": computation.sample_ids,
            "test_subset": [
                job.test_subsets.get(sample_id, "combined") for sample_id in computation.sample_ids
            ],
            "wax_distance": computation.distance,
            "sample_wax_relevance": computation.target_relevance,
            "sample_wax_share": wax_share,
            "sample_wax_intensity": wax_share * sample_count,
        }
    )
    records: list[pd.DataFrame] = []
    for feature_index, feature in enumerate(computation.feature_names):
        feature_frame = pd.DataFrame(
            {
                "sample_id": computation.sample_ids,
                "feature": feature,
                "role": computation.feature_roles[feature],
                "raw_value": pd.to_numeric(test[feature], errors="coerce").to_numpy(),
                "scaled_value": computation.target_scaled[:, feature_index],
                "matched_scaled_value": computation.matched_scaled[:, feature_index],
                "signed_deviation": computation.signed_deviation[:, feature_index],
                "absolute_deviation": computation.absolute_deviation[:, feature_index],
                "feature_wax_relevance": computation.target_feature_relevance[:, feature_index],
                "global_feature_wax_relevance": computation.feature_relevance[feature_index],
            }
        )
        records.append(feature_frame)
    long = pd.concat(records, ignore_index=True)
    grouped = (
        long.groupby(["sample_id", "role"], sort=False)["feature_wax_relevance"]
        .sum()
        .unstack(fill_value=0.0)
    )
    for role in ("composition", "process"):
        values = grouped[role] if role in grouped.columns else pd.Series(0.0, index=grouped.index)
        samples[f"{role}_wax_relevance"] = samples["sample_id"].map(values).fillna(0.0)
    return (samples, long)


def build_preprocessing_table(job: SplitJob, computation: WaxComputation) -> pd.DataFrame:
    """Return one auditable preprocessing row for every manifest feature."""
    statistics = computation.preprocess_metadata.get("feature_statistics", [])
    variance_floor = float(computation.preprocess_metadata.get("variance_floor_effective", 0.0))
    records = []
    for entry in statistics:
        feature = str(entry["feature"])
        records.append(
            {
                "feature": feature,
                "role": job.feature_roles[feature],
                "active": bool(entry["active"]),
                "exclusion_reason": entry.get("exclusion_reason"),
                "training_mean": entry.get("training_mean"),
                "training_std": entry.get("training_std"),
                "fit_mean": entry.get("fit_mean"),
                "fit_std": entry.get("fit_std"),
                "variance_floor": variance_floor,
            }
        )
    return pd.DataFrame.from_records(records)
