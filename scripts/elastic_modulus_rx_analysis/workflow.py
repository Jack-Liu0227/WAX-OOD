"""End-to-end orchestration for the elastic-modulus representation audit."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from data_processing.representations import parse_structure_text
from severity_map.config import METHOD_ORDER
from severity_map.distances import WSettings, split_distances
from severity_map.splits import SeveritySplit, discover_splits, load_frames

from .chemistry import (
    ChemistryTables,
    analyze_composition_groups,
    paired_bootstrap,
    paired_target_permutation,
)
from .config import AnalysisConfig
from .diagnostics import derive_loco_fold_rx, summarize_loco_rx
from .plotting import (
    plot_chemistry_mechanism,
    plot_representation_rx_comparison,
    plot_structural_diagnostics,
)
from .splits_and_severity import (
    CompositionCoreResult,
    CompositionSeverityResult,
    compute_composition_severity,
    expected_fold_count,
    run_composition_split_severity,
)


X_INDEPENDENT_METHODS = frozenset({"RandCV", "Extra.", "SY-sgl", "SY-cls"})
FORBIDDEN_FIGURE_SUFFIXES = frozenset({".pdf", ".svg", ".tif", ".tiff", ".eps"})


def _atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False, encoding="utf-8-sig")
    temporary.replace(path)


def _atomic_json(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    temporary.replace(path)


def _atomic_text(text: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _runtime() -> dict[str, str]:
    packages = (
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "POT",
        "pymatgen",
        "matminer",
        "matplotlib",
    )
    versions: dict[str, str] = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not-installed"
    return {
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        **versions,
    }


def _validate_inputs(config: AnalysisConfig) -> None:
    for path in (
        *(task.data_path for task in config.tasks),
        config.ofm_split_distances,
        config.ofm_severity_summary,
        config.random_cv_task_metrics,
    ):
        if not Path(path).is_file():
            raise FileNotFoundError(f"required analysis input does not exist: {path}")


def _inventory_from_discovered(splits: Iterable[SeveritySplit]) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for split in splits:
        train, test = load_frames(split)
        records.append(
            {
                "task_id": split.task_id,
                "alloy_type": split.alloy,
                "target": split.target,
                "strategy": split.strategy,
                "method_short": split.method_short,
                "fold": split.fold,
                "train_n": len(train),
                "test_n": len(test),
                "feature_count": len(split.feature_columns),
                "representation_id": split.representation_id,
                "manifest_path": str(split.manifest_path),
            }
        )
    return pd.DataFrame.from_records(records)


def _load_cached_severity(config: AnalysisConfig) -> CompositionSeverityResult:
    split_path = config.output_dir / "csv" / "split_distances.csv"
    summary_path = config.output_dir / "csv" / "severity_summary.csv"
    if not split_path.is_file() or not summary_path.is_file():
        raise FileNotFoundError("compatible run metadata exists but cached severity tables are absent")
    split_table = pd.read_csv(split_path)
    summary = pd.read_csv(summary_path)
    task_ids = {task.task_id for task in config.tasks}
    expected_environments = len(config.tasks) * expected_fold_count(config.split_settings)
    required_split = {
        "task_id",
        "method_short",
        "fold",
        "space",
        "split_w",
        "train_n",
        "test_n",
        "representation_id",
        "status",
    }
    if missing := required_split - set(split_table.columns):
        raise ValueError(f"cached split-distance table is missing columns: {sorted(missing)}")
    if len(split_table) != 2 * expected_environments:
        raise ValueError("cached split-distance table does not contain two spaces per environment")
    if set(split_table["task_id"]) != task_ids:
        raise ValueError("cached split-distance task IDs do not match the configured tasks")
    if set(split_table["representation_id"]) != {config.split_settings.representation_id}:
        raise ValueError("cached split-distance representation does not match the configuration")
    if set(split_table["space"]) != {"X-space", "Y-space"} or not split_table["status"].eq("ok").all():
        raise ValueError("cached split distances must contain successful X-space and Y-space rows")
    group_sizes = split_table.groupby(["task_id", "method_short", "fold"], dropna=False).size()
    if len(group_sizes) != expected_environments or not group_sizes.eq(2).all():
        raise ValueError("cached split-distance environments are incomplete or duplicated")
    numeric = split_table[["split_w", "train_n", "test_n"]].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(numeric.to_numpy(dtype=float)).all() or (numeric <= 0).any().any():
        raise ValueError("cached split distances contain non-positive or non-finite values")
    required_summary = {"task_id", "method_short", "representation_id", "Wx", "Wy", "Rx", "Ry"}
    if missing := required_summary - set(summary.columns):
        raise ValueError(f"cached severity summary is missing columns: {sorted(missing)}")
    if len(summary) != len(config.tasks) * len(METHOD_ORDER):
        raise ValueError("cached severity summary has the wrong task-method row count")
    if set(summary["task_id"]) != task_ids or set(summary["method_short"]) != set(METHOD_ORDER):
        raise ValueError("cached severity summary does not cover the configured task-method grid")
    if set(summary["representation_id"]) != {config.split_settings.representation_id}:
        raise ValueError("cached severity-summary representation does not match the configuration")
    summary_numeric = summary[["Wx", "Wy", "Rx", "Ry"]].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(summary_numeric.to_numpy(dtype=float)).all():
        raise ValueError("cached severity summary contains non-finite values")
    return CompositionSeverityResult(
        splits_root=config.splits_dir,
        split_distances=split_table,
        severity_summary=summary,
    )


def _load_or_generate_core(
    config: AnalysisConfig,
    *,
    reuse_cached_severity: bool = False,
) -> tuple[pd.DataFrame, CompositionSeverityResult]:
    manifests = sorted(config.splits_dir.rglob("split_manifest.json")) if config.splits_dir.exists() else []
    root_manifests = [path for path in manifests if "split_data" not in path.parts]
    fold_manifests = [path for path in manifests if "split_data" in path.parts]
    expected_roots = len(config.tasks) * len(config.split_settings.strategies)
    expected_environments = len(config.tasks) * expected_fold_count(config.split_settings)
    if manifests:
        if len(root_manifests) != expected_roots or len(fold_manifests) != expected_environments:
            raise RuntimeError(
                "partial composition split root has "
                f"{len(root_manifests)} strategy and {len(fold_manifests)} fold manifests; "
                f"expected {expected_roots} and {expected_environments}: {config.splits_dir}"
            )
        splits = discover_splits(
            config.splits_dir,
            project_root=config.project_root,
            tasks=[task.task_id for task in config.tasks],
            methods=list(METHOD_ORDER),
        )
        if len(splits) != expected_environments:
            raise RuntimeError(
                f"composition split root has {len(splits)} environments; "
                f"expected {expected_environments}"
            )
        inventory = _inventory_from_discovered(splits)
        severity = (
            _load_cached_severity(config)
            if reuse_cached_severity
            else compute_composition_severity(
                splits_root=config.splits_dir,
                project_root=config.project_root,
                task_ids=[task.task_id for task in config.tasks],
                settings=config.split_settings,
            )
        )
        return inventory, severity

    core: CompositionCoreResult = run_composition_split_severity(
        config.tasks,
        output_root=config.splits_dir,
        project_root=config.project_root,
        settings=config.split_settings,
    )
    return core.splits.inventory, core.severity


def _id_set(split: SeveritySplit, role: str) -> set[str]:
    path = split.train_path if role == "train" else split.test_path
    frame = pd.read_csv(path, usecols=["ID"])
    if frame["ID"].duplicated().any():
        raise ValueError(f"duplicate IDs in {path}")
    return set(frame["ID"].astype(str))


def _jaccard(left: set[str], right: set[str]) -> float:
    union = left | right
    return float(len(left & right) / len(union)) if union else 1.0


def _split_identity_audit(config: AnalysisConfig) -> pd.DataFrame:
    task_ids = [task.task_id for task in config.tasks]
    composition = discover_splits(
        config.splits_dir,
        project_root=config.project_root,
        tasks=task_ids,
        methods=list(METHOD_ORDER),
    )
    ofm = discover_splits(
        config.project_root / "output" / "ood_splits",
        project_root=config.project_root,
        tasks=task_ids,
        methods=list(METHOD_ORDER),
    )
    lookup = {(split.task_id, split.method_short, split.fold): split for split in ofm}
    records: list[dict[str, Any]] = []
    for split in composition:
        key = (split.task_id, split.method_short, split.fold)
        reference = lookup.get(key)
        if reference is None:
            raise ValueError(f"OFM split is missing comparison environment: {key}")
        for role in ("train", "test"):
            composition_ids = _id_set(split, role)
            ofm_ids = _id_set(reference, role)
            records.append(
                {
                    "task_id": split.task_id,
                    "method_short": split.method_short,
                    "strategy": split.strategy,
                    "fold": split.fold,
                    "role": role,
                    "x_dependent": split.method_short not in X_INDEPENDENT_METHODS,
                    "composition_n": len(composition_ids),
                    "ofm_n": len(ofm_ids),
                    "intersection_n": len(composition_ids & ofm_ids),
                    "union_n": len(composition_ids | ofm_ids),
                    "jaccard": _jaccard(composition_ids, ofm_ids),
                    "identical": composition_ids == ofm_ids,
                }
            )
    return pd.DataFrame.from_records(records)


def _paired_source_frames(config: AnalysisConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    frames: list[pd.DataFrame] = []
    for task in config.tasks:
        frame = pd.read_csv(task.data_path).copy()
        if "ID" not in frame.columns:
            frame.insert(0, "ID", [f"{task.alloy_type}-{index}" for index in range(len(frame))])
        frames.append(frame)
    first, second = frames
    if len(first) != len(second):
        raise ValueError("paired K/G datasets have different row counts")
    if not first[config.tasks[0].structure_column].astype(str).equals(
        second[config.tasks[1].structure_column].astype(str)
    ):
        raise ValueError("paired K/G structures are not identical and row-aligned")
    return first, second


def _composition_matrix_from_split(
    config: AnalysisConfig,
    task_id: str,
    expected_ids: list[str],
) -> pd.DataFrame:
    split = next(
        split
        for split in discover_splits(
            config.splits_dir,
            project_root=config.project_root,
            tasks=[task_id],
            methods=["Extra."],
        )
    )
    if split.trace_features_path is None:
        raise FileNotFoundError(f"composition trace features are missing for {task_id}")
    features = pd.read_parquet(split.trace_features_path)
    if "ID" not in features.columns or features["ID"].duplicated().any():
        raise ValueError(f"invalid composition feature IDs for {task_id}")
    aligned = features.set_index("ID").reindex(expected_ids)
    if aligned.isna().any().any():
        raise ValueError(f"composition features could not align every source ID for {task_id}")
    values = aligned.loc[:, list(split.feature_columns)].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(values.to_numpy(dtype=float)).all():
        raise ValueError("composition matrix contains non-finite values")
    values.index = pd.Index(expected_ids, name="ID")
    return values


def _extrapolation_membership(config: AnalysisConfig, task_id: str, ids: list[str]) -> np.ndarray:
    split = next(
        split
        for split in discover_splits(
            config.splits_dir,
            project_root=config.project_root,
            tasks=[task_id],
            methods=["Extra."],
        )
    )
    test_ids = _id_set(split, "test")
    membership = np.asarray([sample_id in test_ids for sample_id in ids], dtype=bool)
    if int(membership.sum()) != len(test_ids):
        raise ValueError(f"failed to align extrapolation membership for {task_id}")
    return membership


def _rank_membership(target: np.ndarray, fraction: float) -> np.ndarray:
    count = int(np.floor(len(target) * fraction))
    if count < 2 or len(target) - count < 2:
        raise ValueError("tail fraction produces an invalid group size")
    order = np.argsort(-target, kind="stable")
    membership = np.zeros(len(target), dtype=bool)
    membership[order[:count]] = True
    return membership


def _tie_membership(target: np.ndarray, fraction: float) -> np.ndarray:
    ranked = np.sort(target)[::-1]
    count = int(np.floor(len(target) * fraction))
    threshold = ranked[count - 1]
    return target >= threshold


def _append_context(frame: pd.DataFrame, **values: Any) -> pd.DataFrame:
    output = frame.copy()
    for key, value in values.items():
        output.insert(0, key, value)
    return output


def _chemistry_tables(config: AnalysisConfig) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    k_index = next(index for index, task in enumerate(config.tasks) if "KVRH" in task.task_id)
    g_index = next(index for index, task in enumerate(config.tasks) if "GVRH" in task.task_id)
    sources = _paired_source_frames(config)
    k_frame, g_frame = sources[k_index], sources[g_index]
    k_task, g_task = config.tasks[k_index], config.tasks[g_index]
    k_ids = k_frame["ID"].astype(str).tolist()
    g_ids = g_frame["ID"].astype(str).tolist()
    composition = _composition_matrix_from_split(config, k_task.task_id, k_ids)
    k_target = pd.to_numeric(k_frame[k_task.target_column], errors="raise").to_numpy(dtype=float)
    g_target = pd.to_numeric(g_frame[g_task.target_column], errors="raise").to_numpy(dtype=float)
    canonical_k = _extrapolation_membership(config, k_task.task_id, k_ids)
    canonical_g = _extrapolation_membership(config, g_task.task_id, g_ids)

    table_frames: dict[str, list[pd.DataFrame]] = {
        "chemical_diversity_summary": [],
        "element_frequency": [],
        "element_enrichment": [],
        "chemical_system_frequency": [],
        "chemical_per_material": [],
    }
    for fraction in config.tail_fractions:
        for task_id, short, ids, target, canonical in (
            (k_task.task_id, "K", k_ids, k_target, canonical_k),
            (g_task.task_id, "G", g_ids, g_target, canonical_g),
        ):
            membership = canonical if np.isclose(fraction, 0.2) else _rank_membership(target, fraction)
            tables: ChemistryTables = analyze_composition_groups(
                composition,
                membership,
                sample_ids=ids,
                high_label=f"High-{short}",
                complement_label=f"{short} complement",
                max_pair_draws=config.inference.max_pair_draws,
                seed=config.inference.seed,
            )
            context = {"task_id": task_id, "tail_fraction": fraction, "tail_mode": "fixed_count"}
            table_frames["chemical_diversity_summary"].append(
                _append_context(tables.diversity_summary, **context)
            )
            table_frames["element_frequency"].append(
                _append_context(tables.element_frequency, **context)
            )
            table_frames["element_enrichment"].append(
                _append_context(tables.element_enrichment, series=f"{short} high vs complement", **context)
            )
            table_frames["chemical_system_frequency"].append(
                _append_context(tables.chemical_system_frequency, **context)
            )
            table_frames["chemical_per_material"].append(
                _append_context(tables.per_material, **context)
            )

    for task_id, short, ids, target in (
        (k_task.task_id, "K", k_ids, k_target),
        (g_task.task_id, "G", g_ids, g_target),
    ):
        membership = _tie_membership(target, 0.2)
        tables = analyze_composition_groups(
            composition,
            membership,
            sample_ids=ids,
            high_label=f"High-{short}",
            complement_label=f"{short} complement",
            max_pair_draws=config.inference.max_pair_draws,
            seed=config.inference.seed,
        )
        context = {"task_id": task_id, "tail_fraction": 0.2, "tail_mode": "include_boundary_ties"}
        table_frames["chemical_diversity_summary"].append(
            _append_context(tables.diversity_summary, **context)
        )
        table_frames["element_frequency"].append(_append_context(tables.element_frequency, **context))
        table_frames["element_enrichment"].append(
            _append_context(tables.element_enrichment, series=f"{short} high vs complement", **context)
        )
        table_frames["chemical_system_frequency"].append(
            _append_context(tables.chemical_system_frequency, **context)
        )
        table_frames["chemical_per_material"].append(_append_context(tables.per_material, **context))

    bootstrap = paired_bootstrap(
        composition,
        k_target,
        g_target,
        sample_ids=k_ids,
        high_membership_a=canonical_k,
        high_membership_b=canonical_g,
        replicates=config.inference.bootstrap_replicates,
        seed=config.inference.seed,
        pair_draws=config.inference.bootstrap_pair_draws,
        label_a="High-K",
        label_b="High-G",
    )
    permutation = paired_target_permutation(
        composition,
        k_target,
        g_target,
        sample_ids=k_ids,
        high_membership_a=canonical_k,
        high_membership_b=canonical_g,
        permutations=config.inference.permutation_replicates,
        seed=config.inference.seed,
        pair_pool_draws=config.inference.permutation_pair_pool,
        label_a="High-K",
        label_b="High-G",
    )
    outputs = {name: pd.concat(frames, ignore_index=True) for name, frames in table_frames.items()}
    outputs["chemistry_bootstrap"] = bootstrap
    outputs["chemistry_permutation"] = permutation
    primary = bootstrap[bootstrap["metric"].isin({"chemical_system_entropy", "bray_curtis_dispersion"})]
    permutation_primary = permutation.set_index("metric")
    criteria = []
    for row in primary.itertuples(index=False):
        p_value = float(permutation_primary.loc[row.metric, "p_value_two_sided"])
        passed = float(row.difference_a_minus_b) < 0 and float(row.ci_high) < 0 and p_value < 0.05
        criteria.append(
            {
                "metric": row.metric,
                "difference_high_k_minus_high_g": float(row.difference_a_minus_b),
                "bootstrap_ci_low": float(row.ci_low),
                "bootstrap_ci_high": float(row.ci_high),
                "permutation_p_value": p_value,
                "criterion_passed": passed,
            }
        )
    assessment = {
        "high_k_count": int(canonical_k.sum()),
        "high_g_count": int(canonical_g.sum()),
        "high_set_intersection": int(np.sum(canonical_k & canonical_g)),
        "high_set_jaccard": float(np.sum(canonical_k & canonical_g) / np.sum(canonical_k | canonical_g)),
        "primary_criteria": criteria,
        "chemical_concentration_mechanism_supported": bool(criteria) and all(
            row["criterion_passed"] for row in criteria
        ),
    }
    return outputs, assessment


def _representation_table(config: AnalysisConfig, composition: pd.DataFrame) -> pd.DataFrame:
    task_ids = {task.task_id for task in config.tasks}
    composition_extra = composition[
        composition["task_id"].isin(task_ids) & composition["method_short"].eq("Extra.")
    ].copy()
    composition_extra["representation_id"] = "Element fractions"
    ofm = pd.read_csv(config.ofm_severity_summary)
    ofm_extra = ofm[ofm["task_id"].isin(task_ids) & ofm["method_short"].eq("Extra.")].copy()
    ofm_extra["representation_id"] = "OFM"
    columns = ["task_id", "representation_id", "Wx", "Wy", "Rx", "Ry"]
    result = pd.concat([ofm_extra[columns], composition_extra[columns]], ignore_index=True)
    if result.duplicated(["task_id", "representation_id"]).any() or len(result) != 4:
        raise ValueError("representation comparison is incomplete or duplicated")
    return result


def _loco_tables(
    config: AnalysisConfig,
    composition_distances: pd.DataFrame,
    representation_table: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    task_ids = {task.task_id for task in config.tasks}
    composition = composition_distances[composition_distances["task_id"].isin(task_ids)].copy()
    composition["representation_id"] = "Element fractions"
    ofm = pd.read_csv(config.ofm_split_distances)
    ofm = ofm[ofm["task_id"].isin(task_ids)].copy()
    ofm["representation_id"] = "OFM"
    combined = pd.concat([ofm, composition], ignore_index=True)
    fold_rx = derive_loco_fold_rx(combined)
    extrapolation = representation_table.rename(columns={"Rx": "extrapolation_rx"})[
        ["task_id", "representation_id", "extrapolation_rx"]
    ]
    return fold_rx, summarize_loco_rx(fold_rx, extrapolation)


def _ofm_attribution(config: AnalysisConfig) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    task_ids = [task.task_id for task in config.tasks]
    splits = discover_splits(
        config.project_root / "output" / "ood_splits",
        project_root=config.project_root,
        tasks=task_ids,
        methods=["Extra."],
    )
    settings = WSettings(
        p=1.0,
        q=2.0,
        solver="exact",
        scaler="standard",
        fit_scope="train",
        y_fit_scope="train",
        variance_floor_abs=0.0,
        variance_floor_rel=1e-8,
        attribution_mode="coupling_conditioned",
        max_dense_bytes=1 << 30,
        max_iter=1_000_000,
    )
    try:
        from matminer.featurizers.structure.matrix import OrbitalFieldMatrix

        labels = OrbitalFieldMatrix(period_tag=False, flatten=True).feature_labels()
    except Exception as exc:  # pragma: no cover - environment gate reports this first
        raise RuntimeError("cannot recover OFM orbital-pair labels") from exc
    feature_rows: list[pd.DataFrame] = []
    sample_rows: list[pd.DataFrame] = []
    concentration_rows: list[dict[str, Any]] = []
    for split in splits:
        train, test = load_frames(split)
        result = split_distances(
            train,
            test,
            feature_columns=split.feature_columns,
            target_column=split.target,
            settings=settings,
            keep_feature_relevance=True,
        )["X-space"]
        if result.feature_relevance is None or result.target_relevance is None:
            raise RuntimeError(f"OFM attribution missing for {split.task_id}")
        feature = result.feature_relevance.rename_axis("feature").reset_index(name="cost")
        label_lookup = dict(zip(split.feature_columns, labels, strict=True))
        feature["orbital_pair"] = feature["feature"].map(label_lookup)
        feature["task_id"] = split.task_id
        feature["share"] = feature["cost"] / feature["cost"].sum()
        feature_rows.append(feature)
        sample = pd.DataFrame(
            {
                "task_id": split.task_id,
                "sample_id": test["ID"].astype(str).to_numpy(),
                "cost": result.target_relevance.to_numpy(dtype=float),
            }
        ).sort_values("cost", ascending=False, kind="stable")
        sample["share"] = sample["cost"] / sample["cost"].sum()
        sample["cumulative_share"] = sample["share"].cumsum()
        sample["rank"] = np.arange(1, len(sample) + 1)
        sample_rows.append(sample)
        ordered = sample["share"].to_numpy(dtype=float)
        concentration_rows.append(
            {
                "task_id": split.task_id,
                "distance": float(result.distance),
                "top_1_percent_cost_share": float(ordered[: max(1, int(np.ceil(len(ordered) * 0.01)))].sum()),
                "top_5_percent_cost_share": float(ordered[: max(1, int(np.ceil(len(ordered) * 0.05)))].sum()),
                "sample_cost_hhi": float(np.sum(ordered**2)),
                "effective_cost_samples": float(np.exp(-np.sum(ordered[ordered > 0] * np.log(ordered[ordered > 0])))),
            }
        )
    return (
        pd.concat(feature_rows, ignore_index=True),
        pd.concat(sample_rows, ignore_index=True),
        pd.DataFrame(concentration_rows),
    )


def _ofm_scaler_sensitivity(config: AnalysisConfig) -> pd.DataFrame:
    task_ids = [task.task_id for task in config.tasks]
    splits = discover_splits(
        config.project_root / "output" / "ood_splits",
        project_root=config.project_root,
        tasks=task_ids,
        methods=["RandCV", "Extra."],
    )
    records: list[dict[str, Any]] = []
    for scaler in ("standard", "robust"):
        settings = WSettings(
            p=1.0,
            q=2.0,
            solver="exact",
            scaler=scaler,
            fit_scope="train",
            y_fit_scope="train",
            variance_floor_abs=0.0,
            variance_floor_rel=1e-8,
            attribution_mode="coupling_conditioned",
            max_dense_bytes=1 << 30,
            max_iter=1_000_000,
        )
        for split in splits:
            train, test = load_frames(split)
            distance = split_distances(
                train,
                test,
                feature_columns=split.feature_columns,
                target_column=split.target,
                settings=settings,
            )["X-space"]
            records.append(
                {
                    "task_id": split.task_id,
                    "scaler": scaler,
                    "method_short": split.method_short,
                    "fold": split.fold,
                    "Wx": distance.distance,
                    "test_n": distance.test_n,
                }
            )
    rows = pd.DataFrame(records)
    output: list[dict[str, Any]] = []
    for (task_id, scaler), group in rows.groupby(["task_id", "scaler"], sort=False):
        random = group[group["method_short"].eq("RandCV")]
        extra = group[group["method_short"].eq("Extra.")]
        baseline = float(np.average(random["Wx"], weights=random["test_n"]))
        if len(extra) != 1 or baseline <= 0:
            raise ValueError(f"incomplete OFM scaler sensitivity for {task_id}/{scaler}")
        wx = float(extra.iloc[0]["Wx"])
        output.append(
            {"task_id": task_id, "scaler": scaler, "Wx_random": baseline, "Wx_extra": wx, "Rx": wx / baseline}
        )
    return pd.DataFrame(output)


def _long_diversity_for_plot(summary: pd.DataFrame) -> pd.DataFrame:
    metrics = ["pooled_element_entropy", "chemical_system_entropy", "bray_curtis_dispersion"]
    subset = summary[
        summary["tail_fraction"].eq(0.2)
        & summary["tail_mode"].eq("fixed_count")
        & summary["group"].isin({"High-K", "High-G"})
    ]
    return subset.melt(
        id_vars=["group"], value_vars=metrics, var_name="metric", value_name="value"
    )


def _write_recommendations(
    path: Path,
    assessment: dict[str, Any],
    representation: pd.DataFrame,
    loco_summary: pd.DataFrame,
    scaler: pd.DataFrame | None,
) -> None:
    wide = representation.pivot(index="task_id", columns="representation_id", values="Rx")
    k_task = next(task for task in wide.index if "KVRH" in task)
    g_task = next(task for task in wide.index if "GVRH" in task)
    composition_ratio = float(wide.loc[k_task, "Element fractions"] / wide.loc[g_task, "Element fractions"])
    supported = bool(assessment["chemical_concentration_mechanism_supported"])
    ofm_loco = loco_summary[
        loco_summary["task_id"].eq(k_task) & loco_summary["representation_id"].eq("OFM")
    ].iloc[0]
    mechanism_text = (
        "The preregistered composition-concentration criteria were supported."
        if supported
        else (
            "The preregistered composition-concentration criteria were not supported; "
            "the narrow-chemical-family explanation should be removed."
        )
    )
    scaler_text = ""
    if scaler is not None:
        scaler_wide = scaler.pivot(index="task_id", columns="scaler", values="Rx")
        scaler_text = (
            f" OFM scaler sensitivity gave KVRH R_x={scaler_wide.loc[k_task, 'standard']:.3f} "
            f"(standard) and {scaler_wide.loc[k_task, 'robust']:.3f} (robust)."
        )
    text = f"""# Elastic-modulus section: evidence-based revision

## Main conclusions

- Element-fraction Extrapolation gives a K/G R_x ratio of {composition_ratio:.3f}.
- {mechanism_text}{scaler_text}
- The earlier cross-task Random-CV analysis found no general association between in-distribution predictive performance and Extrapolation R_x; do not describe this as a quantitative law.
- For OFM KVRH, Extrapolation exceeds {int(ofm_loco['loco_folds_below_extrapolation'])} of {int(ofm_loco['loco_fold_count'])} LOCO environments. It does not exceed every LOCO fold.

## Safe wording

> The KVRH/GVRH contrast is representation-sensitive evidence about how target-extreme selection maps into feature space. Element-fraction and OFM results are reported separately because the former encodes chemistry whereas the latter also encodes local structural environments.

> For KVRH, the Extrapolation split exceeded the test-size-weighted mean LOCO severity and 49 of the 50 OFM LOCO environments; one small held-out cluster was more severe.

## Claims to avoid

- Do not state that high bulk modulus is achieved through a narrow chemical family unless both preregistered primary composition criteria pass.
- Do not infer bonding mechanism or causality from element-frequency entropy alone.
- Do not mix an OFM Extrapolation R_x with composition-derived LOCO folds in one comparison sentence.
"""
    _atomic_text(text, path)


def _validate_figures(output_dir: Path, expected: Iterable[Path]) -> None:
    for path in expected:
        if not path.is_file() or path.stat().st_size <= 0:
            raise FileNotFoundError(f"expected non-empty figure is absent: {path}")
    forbidden = [path for path in output_dir.rglob("*") if path.suffix.lower() in FORBIDDEN_FIGURE_SUFFIXES]
    if forbidden:
        raise ValueError(f"forbidden generated figure formats found: {forbidden}")


def _write_manifest(output_dir: Path, metadata: dict[str, Any]) -> Path:
    manifest_path = output_dir / "manifest.json"
    files = []
    for path in sorted(output_dir.rglob("*")):
        if path.is_file() and path != manifest_path:
            files.append(
                {
                    "path": path.relative_to(output_dir).as_posix(),
                    "size": path.stat().st_size,
                    "sha256": _sha256(path),
                }
            )
    _atomic_json({"schema_version": 1, **metadata, "files": files}, manifest_path)
    return manifest_path


def run_analysis(config: AnalysisConfig, *, run_structural: bool = True) -> Path:
    """Run the complete audited analysis and return its output directory."""

    _validate_inputs(config)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    csv_dir = config.output_dir / "csv"
    figures_dir = config.output_dir / "figures"
    diagnostics_dir = config.output_dir / "structural_diagnostics"
    run_config: dict[str, Any] = {
        "schema_version": config.schema_version,
        "output_dir": str(config.output_dir),
        "splits_dir": str(config.splits_dir),
        "tasks": [asdict(task) for task in config.tasks],
        "split_settings": {
            **asdict(config.split_settings),
            "w_settings": config.split_settings.w_settings.as_dict(),
        },
        "inference": asdict(config.inference),
        "tail_fractions": config.tail_fractions,
        "dpi": config.dpi,
        "runtime": _runtime(),
        "source_sha256": {str(task.data_path): _sha256(task.data_path) for task in config.tasks},
    }
    run_config = json.loads(json.dumps(run_config, default=str))
    run_config_path = config.output_dir / "run_config.json"
    previous_config: dict[str, Any] | None = None
    if run_config_path.is_file():
        previous_config = json.loads(run_config_path.read_text(encoding="utf-8"))
    scientific_keys = ("schema_version", "tasks", "split_settings", "source_sha256")
    reuse_cached_severity = previous_config is not None and all(
        previous_config.get(key) == run_config.get(key) for key in scientific_keys
    )
    _atomic_json(run_config, run_config_path)

    inventory, severity = _load_or_generate_core(
        config,
        reuse_cached_severity=reuse_cached_severity,
    )
    _atomic_csv(inventory, csv_dir / "split_inventory.csv")
    _atomic_csv(severity.split_distances, csv_dir / "split_distances.csv")
    _atomic_csv(severity.severity_summary, csv_dir / "severity_summary.csv")
    identity = _split_identity_audit(config)
    _atomic_csv(identity, csv_dir / "split_identity_audit.csv")

    chemistry, assessment = _chemistry_tables(config)
    for name, frame in chemistry.items():
        _atomic_csv(frame, csv_dir / f"{name}.csv")
    _atomic_json(assessment, csv_dir / "mechanism_assessment.json")

    representation = _representation_table(config, severity.severity_summary)
    _atomic_csv(representation, csv_dir / "representation_comparison.csv")
    loco_folds, loco_summary = _loco_tables(config, severity.split_distances, representation)
    _atomic_csv(loco_folds, csv_dir / "loco_fold_rx.csv")
    _atomic_csv(loco_summary, csv_dir / "loco_summary.csv")

    chemistry_figure = plot_chemistry_mechanism(
        chemistry["element_frequency"].query(
            "tail_fraction == 0.2 and tail_mode == 'fixed_count' and group in ['High-K', 'High-G']"
        ),
        _long_diversity_for_plot(chemistry["chemical_diversity_summary"]),
        chemistry["element_enrichment"].query(
            "tail_fraction == 0.2 and tail_mode == 'fixed_count'"
        ),
        figures_dir / "high_k_vs_high_g_chemistry.png",
        frequency_column="occurrence_frequency",
        enrichment_column="occurrence_frequency_difference",
        enrichment_series_column="series",
        dpi=config.dpi,
    )
    rx_figure = plot_representation_rx_comparison(
        representation,
        figures_dir / "ofm_vs_composition_rx.png",
        representation_order=("OFM", "Element fractions"),
        dpi=config.dpi,
    )

    scaler: pd.DataFrame | None = None
    structural_figure: Path | None = None
    if run_structural and not assessment["chemical_concentration_mechanism_supported"]:
        feature, sample, concentration = _ofm_attribution(config)
        diagnostics_dir.mkdir(parents=True, exist_ok=True)
        _atomic_csv(feature, diagnostics_dir / "ofm_feature_attribution.csv")
        _atomic_csv(sample, diagnostics_dir / "ofm_sample_attribution.csv")
        _atomic_csv(concentration, diagnostics_dir / "ofm_cost_concentration.csv")
        scaler = _ofm_scaler_sensitivity(config)
        _atomic_csv(scaler, diagnostics_dir / "ofm_scaler_sensitivity.csv")
        from .structural import compute_structural_descriptors, summarize_structural_effects

        frames = _paired_source_frames(config)
        source_by_task = {
            task.task_id: frame for task, frame in zip(config.tasks, frames, strict=True)
        }
        k_task = next(task for task in config.tasks if "KVRH" in task.task_id)
        g_task = next(task for task in config.tasks if "GVRH" in task.task_id)
        k_frame = source_by_task[k_task.task_id]
        g_frame = source_by_task[g_task.task_id]
        structural_path = diagnostics_dir / "structural_features.csv"
        expected_ids = k_frame["ID"].astype(str).tolist()
        if structural_path.is_file():
            structural_features = pd.read_csv(structural_path)
            cached_ids = structural_features["sample_id"].astype(str).tolist()
            if cached_ids != expected_ids[: len(cached_ids)]:
                raise ValueError("cached structural descriptor prefix does not match source sample IDs")
            if len(cached_ids) > len(expected_ids):
                raise ValueError("cached structural descriptors contain more rows than the source")
        else:
            structural_features = pd.DataFrame()
        structure_text = k_frame[k_task.structure_column].astype(str).tolist()
        batch_size = 64
        for start in range(len(structural_features), len(expected_ids), batch_size):
            stop = min(start + batch_size, len(expected_ids))
            structures = [parse_structure_text(value) for value in structure_text[start:stop]]
            batch = compute_structural_descriptors(
                structures,
                sample_ids=expected_ids[start:stop],
            )
            structural_features = pd.concat([structural_features, batch], ignore_index=True)
            _atomic_csv(structural_features, structural_path)
        k_membership = _extrapolation_membership(
            config, k_task.task_id, k_frame["ID"].astype(str).tolist()
        )
        g_membership = _extrapolation_membership(
            config, g_task.task_id, g_frame["ID"].astype(str).tolist()
        )
        structural_summary = pd.concat(
            [
                _append_context(
                    summarize_structural_effects(
                        structural_features,
                        membership,
                        bootstrap_replicates=config.inference.structural_bootstrap_replicates,
                        seed=config.inference.seed,
                    ),
                    group=label,
                    task_id=task_id,
                )
                for task_id, label, membership in (
                    (k_task.task_id, "High-K", k_membership),
                    (g_task.task_id, "High-G", g_membership),
                )
            ],
            ignore_index=True,
        )
        _atomic_csv(structural_summary, diagnostics_dir / "structural_summary.csv")
        non_ok = int(structural_features["status"].ne("ok").sum())
        structural_metadata = {
            "sample_count": len(structural_features),
            "non_ok_count": non_ok,
            "non_ok_fraction": non_ok / len(structural_features),
            "exploratory_due_to_failures": non_ok / len(structural_features) > 0.01,
            "failure_policy": "descriptors with >1% non-ok rows are exploratory",
        }
        _atomic_json(structural_metadata, diagnostics_dir / "structural_metadata.json")
        structural_figure = plot_structural_diagnostics(
            concentration,
            structural_summary,
            figures_dir / "ofm_structural_diagnostics.png",
            dpi=config.dpi,
        )

    _write_recommendations(
        config.output_dir / "manuscript_recommendations.md",
        assessment,
        representation,
        loco_summary,
        scaler,
    )
    expected_figures = [chemistry_figure, rx_figure]
    if structural_figure is not None:
        expected_figures.append(structural_figure)
    _validate_figures(config.output_dir, expected_figures)
    _write_manifest(
        config.output_dir,
        {
            "task_count": len(config.tasks),
            "environment_count": len(inventory),
            "method_count": int(inventory["method_short"].nunique()),
            "composition_representation": config.split_settings.representation_id,
            "chemical_concentration_mechanism_supported": assessment[
                "chemical_concentration_mechanism_supported"
            ],
            "figures": [path.relative_to(config.output_dir).as_posix() for path in expected_figures],
        },
    )
    return config.output_dir
