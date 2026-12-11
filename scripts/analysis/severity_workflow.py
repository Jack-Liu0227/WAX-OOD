from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import delayed

from scripts._shared.parallel import DEFAULT_JOBS, run_parallel, validate_jobs
from scripts.analysis.severity import (
    SPLIT_COLUMNS,
    WSettings,
    split_distances,
)
from scripts.data_processing.severity_splits import SeveritySplit, load_frames

_DEFAULT_SPLIT_DISTANCES = split_distances

CACHE_SCHEMA_VERSION = 6
YX_SUMMARY_COLUMNS: tuple[str, ...] = (
    "task_key",
    "task_id",
    "alloy",
    "dataset",
    "target",
    "method_short",
    "Wy",
    "Wx",
    "Wy_random",
    "Wx_random",
    "Ry",
    "Rx",
    "n_folds_y",
    "n_folds_x",
    "test_n_y",
    "test_n_x",
)


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cache_key(split: SeveritySplit, settings: WSettings) -> str:
    """Hash the split contents plus transport settings so results are reusable."""
    payload = {
        "task_id": split.task_id,
        "task_key": split.task_key,
        "strategy": split.strategy,
        "fold": split.fold,
        "train": _file_digest(split.train_path),
        "test": _file_digest(split.test_path),
        "features": list(split.feature_columns),
        "target": split.target,
        "representation_id": split.representation_id,
        "embedding_model": split.embedding_model,
        "trace_features": None
        if split.trace_features_path is None
        else _file_digest(split.trace_features_path),
        "trace_projection": None
        if split.trace_projection_path is None
        else _file_digest(split.trace_projection_path),
        "settings": settings.as_dict(),
        "schema_version": CACHE_SCHEMA_VERSION,
    }
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _cache_rows(path: Path) -> list[dict[str, object]] | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    rows = payload.get("rows")
    if payload.get("schema_version") != CACHE_SCHEMA_VERSION:
        return None
    return rows if isinstance(rows, list) and rows else None


def _compute_single_split(
    split: SeveritySplit,
    settings: WSettings,
    *,
    cache_path: Path | None,
    keep_feature_relevance: bool,
    top_pair_count: int,
    continue_on_error: bool,
) -> dict[str, object]:
    try:
        train, test = load_frames(split)
        distances = split_distances(
            train,
            test,
            feature_columns=split.feature_columns,
            target_column=split.target,
            settings=settings,
            keep_feature_relevance=keep_feature_relevance,
        )
    except Exception as exc:
        if not continue_on_error:
            raise
        expected_spaces = ["X-space", "Y-space"]
        error_text = f"{type(exc).__name__}: {exc}"
        failure = {
            "split_key": split.key,
            "task_id": split.task_id,
            "strategy": split.strategy,
            "fold": split.fold,
            "representation_id": split.representation_id,
            "embedding_model": split.embedding_model or "none",
            "error": error_text,
        }
        rows = [
            {
                "task_key": split.task_key,
                "task_id": split.task_id,
                "alloy": split.alloy,
                "dataset": split.dataset,
                "target": split.target,
                "strategy": split.strategy,
                "method_short": split.method_short,
                "fold": split.fold,
                "space": space,
                "split_w": np.nan,
                "train_n": 0,
                "test_n": 0,
                "dimension": len(split.feature_columns) if space == "X-space" else 1,
                "representation_id": split.representation_id,
                "representation_kind": split.representation_kind,
                "embedding_model": split.embedding_model or "none",
                "status": "failed",
                "error": error_text,
            }
            for space in expected_spaces
        ]
        return {"rows": rows, "failure": failure, "attribution": None}

    rows = [
        {
            "task_key": split.task_key,
            "task_id": split.task_id,
            "alloy": split.alloy,
            "dataset": split.dataset,
            "target": split.target,
            "strategy": split.strategy,
            "method_short": split.method_short,
            "fold": split.fold,
            "space": space,
            "split_w": distance.distance,
            "train_n": distance.train_n,
            "test_n": distance.test_n,
            "dimension": distance.dimension,
            "representation_id": split.representation_id,
            "representation_kind": split.representation_kind,
            "embedding_model": split.embedding_model or "none",
            "status": "ok",
            "error": None,
        }
        for space, distance in distances.items()
    ]
    attribution_bundle = None
    if keep_feature_relevance and "X-space" in distances:
        feature_records: list[dict[str, object]] = []
        train_records: list[dict[str, object]] = []
        test_records: list[dict[str, object]] = []
        pair_records: list[dict[str, object]] = []
        preprocessing_records: list[dict[str, object]] = []
        _collect_attribution_records(
            split,
            train,
            test,
            distances["X-space"],
            feature_records=feature_records,
            train_records=train_records,
            test_records=test_records,
            pair_records=pair_records,
            preprocessing_records=preprocessing_records,
            top_pair_count=top_pair_count,
        )
        attribution_bundle = {
            "feature_records": feature_records,
            "train_records": train_records,
            "test_records": test_records,
            "pair_records": pair_records,
            "preprocessing_records": preprocessing_records,
        }
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps(
                {
                    "schema_version": CACHE_SCHEMA_VERSION,
                    "rows": rows,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return {"rows": rows, "failure": None, "attribution": attribution_bundle}


def compute_split_table(
    splits: list[SeveritySplit],
    settings: WSettings,
    *,
    cache_dir: Path | None = None,
    force: bool = False,
    attribution_dir: Path | None = None,
    top_pair_count: int = 100,
    continue_on_error: bool = False,
    jobs: int = DEFAULT_JOBS,
) -> pd.DataFrame:
    """Compute X/Y severity for every split, reusing safe caches."""
    jobs = validate_jobs(jobs)
    ordered_results: list[dict[str, object] | None] = [None] * len(splits)
    pending: list[tuple[int, object]] = []
    for idx, split in enumerate(splits):
        cache_path = None
        if cache_dir is not None:
            cache_path = cache_dir / f"{cache_key(split, settings)}.json"
            if not force and attribution_dir is None:
                cached = _cache_rows(cache_path)
                if cached is not None:
                    ordered_results[idx] = {"rows": cached, "failure": None, "attribution": None}
                    continue
        pending.append(
            (
                idx,
                delayed(_compute_single_split)(
                    split,
                    settings,
                    cache_path=cache_path,
                    keep_feature_relevance=attribution_dir is not None,
                    top_pair_count=top_pair_count,
                    continue_on_error=continue_on_error,
                ),
            )
        )
    if pending:
        effective_jobs = 1 if split_distances is not _DEFAULT_SPLIT_DISTANCES else jobs
        computed = run_parallel([call for _, call in pending], jobs=effective_jobs)
        for (idx, _), item in zip(pending, computed, strict=True):
            ordered_results[idx] = item

    records: list[dict[str, object]] = []
    feature_records: list[dict[str, object]] = []
    train_records: list[dict[str, object]] = []
    test_records: list[dict[str, object]] = []
    pair_records: list[dict[str, object]] = []
    preprocessing_records: list[dict[str, object]] = []
    failure_records: list[dict[str, object]] = []
    for item in ordered_results:
        assert item is not None
        records.extend(item["rows"])  # type: ignore[arg-type]
        if item["failure"] is not None:
            failure_records.append(item["failure"])  # type: ignore[arg-type]
        if item["attribution"] is not None:
            attr = item["attribution"]  # type: ignore[assignment]
            feature_records.extend(attr["feature_records"])
            train_records.extend(attr["train_records"])
            test_records.extend(attr["test_records"])
            pair_records.extend(attr["pair_records"])
            preprocessing_records.extend(attr["preprocessing_records"])

    if attribution_dir is not None:
        _write_attribution_tables(
            Path(attribution_dir),
            feature_records=feature_records,
            train_records=train_records,
            test_records=test_records,
            pair_records=pair_records,
            preprocessing_records=preprocessing_records,
            failure_records=failure_records,
        )
    return pd.DataFrame.from_records(records, columns=list(SPLIT_COLUMNS))


def _collect_attribution_records(
    split: SeveritySplit,
    train: pd.DataFrame,
    test: pd.DataFrame,
    distance,
    *,
    feature_records: list[dict[str, object]],
    train_records: list[dict[str, object]],
    test_records: list[dict[str, object]],
    pair_records: list[dict[str, object]],
    preprocessing_records: list[dict[str, object]],
    top_pair_count: int,
) -> None:
    """Collect conservative Wx feature, sample, and transport-pair contributions."""
    if distance.feature_relevance is None:
        return
    base = {
        "split_key": split.key,
        "task_id": split.task_id,
        "strategy": split.strategy,
        "method_short": split.method_short,
        "fold": split.fold,
        "representation_id": split.representation_id,
        "representation_kind": split.representation_kind,
        "embedding_model": split.embedding_model or "none",
        "Wx": float(distance.distance),
    }
    metadata = dict(distance.preprocess_metadata or {})
    statistics = {
        str(entry.get("feature")): entry
        for entry in metadata.get("feature_statistics", [])
        if isinstance(entry, dict)
    }
    active_contributions = distance.feature_relevance.to_dict()
    for feature in split.feature_columns:
        stat = statistics.get(feature, {})
        contribution = float(active_contributions.get(feature, 0.0))
        feature_records.append(
            {
                **base,
                "feature": feature,
                "contribution": contribution,
                "contribution_fraction": contribution / distance.distance
                if distance.distance > 0
                else 0.0,
                "active": bool(stat.get("active", feature in active_contributions)),
                "exclusion_reason": stat.get("exclusion_reason"),
                "training_mean": stat.get("training_mean"),
                "training_std": stat.get("training_std"),
                "fit_mean": stat.get("fit_mean"),
                "fit_std": stat.get("fit_std"),
            }
        )
    train_ids = _sample_ids(train)
    test_ids = _sample_ids(test)
    if distance.source_relevance is not None:
        for sample_id, contribution in zip(
            train_ids, distance.source_relevance.to_numpy(dtype=float), strict=True
        ):
            train_records.append(
                {
                    **base,
                    "sample_id": sample_id,
                    "contribution": float(contribution),
                    "contribution_fraction": float(contribution) / distance.distance
                    if distance.distance > 0
                    else 0.0,
                }
            )
    if distance.target_relevance is not None:
        for sample_id, contribution in zip(
            test_ids, distance.target_relevance.to_numpy(dtype=float), strict=True
        ):
            test_records.append(
                {
                    **base,
                    "sample_id": sample_id,
                    "contribution": float(contribution),
                    "contribution_fraction": float(contribution) / distance.distance
                    if distance.distance > 0
                    else 0.0,
                }
            )
    pair = distance.pair_relevance
    coupling = distance.coupling
    if pair is not None and coupling is not None and pair.size:
        flat = np.asarray(pair, dtype=float).ravel()
        count = min(max(int(top_pair_count), 0), int(np.count_nonzero(flat > 0.0)))
        if count:
            indices = np.argsort(flat, kind="stable")[-count:][::-1]
            for rank, flat_index in enumerate(indices, start=1):
                source_index, target_index = np.unravel_index(flat_index, pair.shape)
                contribution = float(pair[source_index, target_index])
                mass = float(coupling[source_index, target_index])
                pair_records.append(
                    {
                        **base,
                        "rank": rank,
                        "train_sample_id": train_ids[source_index],
                        "test_sample_id": test_ids[target_index],
                        "coupling_mass": mass,
                        "ground_distance": contribution / mass if mass > 0 else np.nan,
                        "contribution": contribution,
                        "contribution_fraction": contribution / distance.distance
                        if distance.distance > 0
                        else 0.0,
                    }
                )
    feature_sum = float(distance.feature_relevance.sum())
    train_sum = (
        float(distance.source_relevance.sum()) if distance.source_relevance is not None else np.nan
    )
    test_sum = (
        float(distance.target_relevance.sum()) if distance.target_relevance is not None else np.nan
    )
    for label, value in (
        ("feature", feature_sum),
        ("train sample", train_sum),
        ("test sample", test_sum),
    ):
        if not np.isclose(value, float(distance.distance), rtol=1e-08, atol=1e-10):
            raise RuntimeError(
                f"{split.key} {label} contributions do not conserve Wx: sum={value}, Wx={distance.distance}"
            )
    preprocessing_records.append(
        {
            **base,
            "preprocess": metadata,
            "feature_contribution_sum": feature_sum,
            "train_contribution_sum": train_sum,
            "test_contribution_sum": test_sum,
            "feature_conservation_error": feature_sum - float(distance.distance),
            "train_conservation_error": train_sum - float(distance.distance),
            "test_conservation_error": test_sum - float(distance.distance),
        }
    )


def _write_attribution_tables(
    output_dir: Path,
    *,
    feature_records: list[dict[str, object]],
    train_records: list[dict[str, object]],
    test_records: list[dict[str, object]],
    pair_records: list[dict[str, object]],
    preprocessing_records: list[dict[str, object]],
    failure_records: list[dict[str, object]],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for filename, rows in (
        ("feature_contributions.csv", feature_records),
        ("train_sample_contributions.csv", train_records),
        ("test_sample_contributions.csv", test_records),
        ("top_transport_pairs.csv", pair_records),
        ("failures.csv", failure_records),
    ):
        pd.DataFrame.from_records(rows).to_csv(
            output_dir / filename, index=False, encoding="utf-8-sig"
        )
    (output_dir / "preprocessing_manifest.json").write_text(
        json.dumps(preprocessing_records, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def _sample_ids(frame: pd.DataFrame) -> list[str]:
    if "ID" in frame.columns:
        return frame["ID"].astype(str).tolist()
    return [str(value) for value in frame.index.tolist()]
