"""End-to-end three-space severity-map workflow."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

from .distances import WSettings, split_distances
from .plotting import plot_by_task, plot_overview, plot_yz_by_task, plot_yz_overview
from .splits import SeveritySplit, discover_splits, load_frames
from .summary import SUMMARY_COLUMNS, SPLIT_COLUMNS, build_severity_summary
from .zspace import ZEmbeddingSettings, ZSpaceModel, rebuild_zspace_models

CACHE_SCHEMA_VERSION = 5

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


def _uses_representation_projection(split: SeveritySplit) -> bool:
    return (
        split.representation_kind != "native"
        and split.trace_projection_path is not None
        and split.trace_projection_path.is_file()
    )

@dataclass(frozen=True, slots=True)
class SeverityMapConfig:
    project_root: Path
    splits_root: Path
    output_dir: Path
    settings: WSettings = field(default_factory=WSettings)
    tasks: tuple[str, ...] | None = None
    methods: tuple[str, ...] | None = None
    formats: tuple[str, ...] = ("png", "pdf")
    dpi: int = 300
    force: bool = False
    figures: bool = True
    by_task_figures: bool = False
    zspace_settings: ZEmbeddingSettings | None = None
    zspace_model_dir: Path | None = None
    rebuild_zspace: bool = False
    legacy_coordinate_root: Path | None = None
    verify_zspace_versions: bool = True
    legacy_joint_settings: WSettings | None = None
    write_attributions: bool = False
    top_pair_count: int = 100


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cache_key(
    split: SeveritySplit,
    settings: WSettings,
    z_model: ZSpaceModel | None = None,
) -> str:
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
        "trace_features": (
            None
            if split.trace_features_path is None
            else _file_digest(split.trace_features_path)
        ),
        "trace_projection": (
            None
            if split.trace_projection_path is None
            else _file_digest(split.trace_projection_path)
        ),
        "settings": settings.as_dict(),
        "z_coordinate_sha256": None if z_model is None else z_model.coordinate_hash,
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


def compute_split_table(
    splits: list[SeveritySplit],
    settings: WSettings,
    *,
    cache_dir: Path | None = None,
    force: bool = False,
    z_models: Mapping[str, ZSpaceModel] | None = None,
    attribution_dir: Path | None = None,
    top_pair_count: int = 100,
    continue_on_error: bool = False,
) -> pd.DataFrame:
    """Compute Wx/Wy and optional Wz for every split, reusing safe caches."""

    records: list[dict[str, object]] = []
    feature_records: list[dict[str, object]] = []
    train_records: list[dict[str, object]] = []
    test_records: list[dict[str, object]] = []
    pair_records: list[dict[str, object]] = []
    preprocessing_records: list[dict[str, object]] = []
    failure_records: list[dict[str, object]] = []
    for split in splits:
        z_model = None
        # Representation-specific projections are authoritative for OFM/text/
        # composition runs.  Historical task-level Z models are only a fallback
        # for legacy manifests that do not carry projection_2d.csv.
        has_trace_projection = _uses_representation_projection(split)
        if z_models is not None and not has_trace_projection:
            try:
                z_model = z_models[split.task_id]
            except KeyError as exc:
                raise KeyError(f"no Z-space model was supplied for {split.task_id}") from exc
        cache_path = None
        if cache_dir is not None:
            cache_path = cache_dir / f"{cache_key(split, settings, z_model)}.json"
            if not force and attribution_dir is None:
                cached = _cache_rows(cache_path)
                if cached is not None:
                    records.extend(cached)
                    continue

        try:
            train, test = load_frames(split)
            z_coordinates = None
            if has_trace_projection:
                z_coordinates = pd.read_csv(split.trace_projection_path)
            distances = split_distances(
                train,
                test,
                feature_columns=split.feature_columns,
                target_column=split.target,
                settings=settings,
                keep_feature_relevance=attribution_dir is not None,
                z_model=z_model,
                z_coordinates=z_coordinates,
            )
        except Exception as exc:
            if not continue_on_error:
                raise
            expected_spaces = ["X-space", "Y-space"]
            if z_model is not None or has_trace_projection:
                expected_spaces.append("Z-space")
            error_text = f"{type(exc).__name__}: {exc}"
            failure_records.append(
                {
                    "split_key": split.key,
                    "task_id": split.task_id,
                    "strategy": split.strategy,
                    "fold": split.fold,
                    "representation_id": split.representation_id,
                    "embedding_model": split.embedding_model or "none",
                    "error": error_text,
                }
            )
            for space in expected_spaces:
                records.append(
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
                        "dimension": (
                            len(split.feature_columns)
                            if space == "X-space"
                            else (1 if space == "Y-space" else 2)
                        ),
                        "representation_id": split.representation_id,
                        "representation_kind": split.representation_kind,
                        "embedding_model": split.embedding_model or "none",
                        "status": "failed",
                        "error": error_text,
                    }
                )
            continue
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
        records.extend(rows)
        if attribution_dir is not None and "X-space" in distances:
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
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(
                json.dumps(
                    {
                        "schema_version": CACHE_SCHEMA_VERSION,
                        "z_coordinate_sha256": (
                            None if z_model is None else z_model.coordinate_hash
                        ),
                        "rows": rows,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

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


def _sample_ids(frame: pd.DataFrame) -> list[str]:
    if "ID" in frame.columns:
        return frame["ID"].astype(str).tolist()
    return [str(value) for value in frame.index.tolist()]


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
                "contribution_fraction": (
                    contribution / distance.distance if distance.distance > 0 else 0.0
                ),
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
                    "contribution_fraction": (
                        float(contribution) / distance.distance if distance.distance > 0 else 0.0
                    ),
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
                    "contribution_fraction": (
                        float(contribution) / distance.distance if distance.distance > 0 else 0.0
                    ),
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
                        "contribution_fraction": (
                            contribution / distance.distance if distance.distance > 0 else 0.0
                        ),
                    }
                )

    feature_sum = float(distance.feature_relevance.sum())
    train_sum = (
        float(distance.source_relevance.sum())
        if distance.source_relevance is not None
        else np.nan
    )
    test_sum = (
        float(distance.target_relevance.sum())
        if distance.target_relevance is not None
        else np.nan
    )
    for label, value in (
        ("feature", feature_sum),
        ("train sample", train_sum),
        ("test sample", test_sum),
    ):
        if not np.isclose(value, float(distance.distance), rtol=1e-8, atol=1e-10):
            raise RuntimeError(
                f"{split.key} {label} contributions do not conserve Wx: "
                f"sum={value}, Wx={distance.distance}"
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
        pd.DataFrame.from_records(rows).to_csv(output_dir / filename, index=False, encoding="utf-8-sig")
    (output_dir / "preprocessing_manifest.json").write_text(
        json.dumps(preprocessing_records, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def _summary_with_failed_groups_dropped(split_table: pd.DataFrame) -> pd.DataFrame:
    """Build a summary while isolating task/profile groups with failed baselines."""

    if split_table.empty:
        return build_severity_summary(split_table)
    work = split_table.copy()
    work["split_w"] = pd.to_numeric(work["split_w"], errors="coerce")
    ready_groups: list[pd.DataFrame] = []
    group_columns = [
        "task_key",
        "task_id",
        "alloy",
        "dataset",
        "target",
        "representation_id",
        "representation_kind",
        "embedding_model",
    ]
    for _, group in work.groupby(group_columns, dropna=False, sort=False):
        spaces = set(group["space"].astype(str))
        baseline = group[group["method_short"].eq("RandCV")]
        required = {"X-space", "Y-space"}
        if "Z-space" in spaces:
            required.add("Z-space")
        baseline_valid = True
        for space in required:
            space_rows = baseline.loc[baseline["space"].eq(space)]
            if (
                space_rows.empty
                or not space_rows["status"].astype(str).eq("ok").all()
                or not space_rows["split_w"].notna().all()
                or not space_rows["split_w"].gt(0).all()
            ):
                baseline_valid = False
                break
        if not baseline_valid:
            continue
        complete_methods: list[pd.DataFrame] = []
        for _, method_group in group.groupby("method_short", sort=False):
            method_spaces = set(method_group["space"].astype(str))
            if not required.issubset(method_spaces):
                continue
            if not method_group["status"].astype(str).eq("ok").all():
                continue
            if not method_group["split_w"].notna().all():
                continue
            complete_methods.append(method_group)
        if complete_methods:
            ready_groups.append(pd.concat(complete_methods, ignore_index=True))
    if not ready_groups:
        return pd.DataFrame(columns=SUMMARY_COLUMNS)
    return build_severity_summary(pd.concat(ready_groups, ignore_index=True))


def run_severity_map(config: SeverityMapConfig) -> Path:
    """Run the whole pipeline and return the output directory."""

    splits = discover_splits(
        config.splits_root,
        project_root=config.project_root,
        tasks=config.tasks,
        methods=config.methods,
    )
    output_dir = Path(config.output_dir)
    csv_dir = output_dir / "csv"
    csv_dir.mkdir(parents=True, exist_ok=True)

    z_models: dict[str, ZSpaceModel] | None = None
    if config.zspace_settings is not None:
        model_dir = config.zspace_model_dir or (
            Path(config.project_root) / "models" / "severity_map" / "zspace"
        )
        legacy_z_splits = [
            split
            for split in splits
            if not _uses_representation_projection(split)
        ]
        z_models = (
            rebuild_zspace_models(
                legacy_z_splits,
                model_dir,
                settings=config.zspace_settings,
                force=config.rebuild_zspace,
                verify_versions=config.verify_zspace_versions,
                legacy_reference_root=config.legacy_coordinate_root,
            )
            if legacy_z_splits
            else {}
        )

    split_table = compute_split_table(
        splits,
        config.settings,
        cache_dir=output_dir / "_cache",
        force=config.force,
        z_models=z_models,
        attribution_dir=(output_dir / "attributions") if config.write_attributions else None,
        top_pair_count=config.top_pair_count,
        continue_on_error=True,
    )
    summary = _summary_with_failed_groups_dropped(split_table)
    split_table.to_csv(
        csv_dir / "severity_split_distances.csv", index=False, encoding="utf-8-sig"
    )
    summary.to_csv(csv_dir / "severity_summary.csv", index=False, encoding="utf-8-sig")
    yx_splits = split_table[split_table["space"].isin(("X-space", "Y-space"))].copy()
    yx_summary = summary.loc[:, [column for column in YX_SUMMARY_COLUMNS if column in summary]]
    yx_splits.to_csv(csv_dir / "yx_split_distances.csv", index=False, encoding="utf-8-sig")
    yx_summary.to_csv(csv_dir / "yx_severity_summary.csv", index=False, encoding="utf-8-sig")
    (csv_dir / "run_config.json").write_text(
        json.dumps(
            {
                "splits_root": str(config.splits_root),
                "settings": config.settings.as_dict(),
                "preprocessing_profile": (
                    "ood_trainref" if config.settings.fit_scope == "train" else "legacy_joint"
                ),
                "splits": len(splits),
                "tasks": sorted(summary["task_id"].unique().tolist()) if not summary.empty else [],
                "zspace": None
                if config.zspace_settings is None
                else {
                    "settings": config.zspace_settings.as_dict(),
                    "model_dir": str(
                        config.zspace_model_dir
                        or Path(config.project_root) / "models" / "severity_map" / "zspace"
                    ),
                    "model_hashes": {
                        task: model.coordinate_hash for task, model in (z_models or {}).items()
                    },
                    "verify_versions": config.verify_zspace_versions,
                    "legacy_coordinate_root": (
                        None
                        if config.legacy_coordinate_root is None
                        else str(config.legacy_coordinate_root)
                    ),
                },
                "schema_version": CACHE_SCHEMA_VERSION,
                "legacy_joint_profile": config.legacy_joint_settings is not None,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    if config.figures and not summary.empty:
        raw_yx_dir = output_dir / "figures" / "raw_wy_wx"
        plot_overview(
            summary,
            raw_yx_dir,
            title="Pure OOD: raw Wy-Wx across tasks",
            formats=config.formats,
            dpi=config.dpi,
            highlight_region=None,
            stem="wy_wx_all_tasks",
            x_column="Wy",
            y_column="Wx",
            x_label=r"$W_y$",
            y_label=r"$W_x$",
        )
        if config.by_task_figures:
            plot_by_task(
                summary,
                raw_yx_dir,
                scope_label="Pure OOD raw Wy-Wx",
                formats=config.formats,
                dpi=config.dpi,
                stem="wy_wx",
                x_column="Wy",
                y_column="Wx",
                x_label=r"$W_y$",
                y_label=r"$W_x$",
            )
        figures_dir = output_dir / "figures" / "yx_severity_map"
        plot_overview(summary, figures_dir, formats=config.formats, dpi=config.dpi)
        if config.by_task_figures:
            plot_by_task(summary, figures_dir, formats=config.formats, dpi=config.dpi)
        if summary["Rz"].notna().any():
            raw_yz_dir = output_dir / "figures" / "raw_wy_wz"
            plot_overview(
                summary,
                raw_yz_dir,
                title="Pure OOD: raw Wy-Wz across tasks",
                formats=config.formats,
                dpi=config.dpi,
                highlight_region=None,
                stem="wy_wz_all_tasks",
                x_column="Wy",
                y_column="Wz",
                x_label=r"$W_y$",
                y_label=r"$W_z$",
            )
            if config.by_task_figures:
                plot_by_task(
                    summary,
                    raw_yz_dir,
                    scope_label="Pure OOD raw Wy-Wz",
                    formats=config.formats,
                    dpi=config.dpi,
                    stem="wy_wz",
                    x_column="Wy",
                    y_column="Wz",
                    x_label=r"$W_y$",
                    y_label=r"$W_z$",
                )
            yz_figures_dir = output_dir / "figures" / "yz_severity_map"
            plot_yz_overview(summary, yz_figures_dir, formats=config.formats, dpi=config.dpi)
            if config.by_task_figures:
                plot_yz_by_task(summary, yz_figures_dir, formats=config.formats, dpi=config.dpi)
    if config.legacy_joint_settings is not None:
        legacy_dir = output_dir / "profiles" / "legacy_joint"
        run_severity_map(
            replace(
                config,
                output_dir=legacy_dir,
                settings=config.legacy_joint_settings,
                legacy_joint_settings=None,
                write_attributions=False,
                figures=False,
                by_task_figures=False,
            )
        )
    return output_dir
