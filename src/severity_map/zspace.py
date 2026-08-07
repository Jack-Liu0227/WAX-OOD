"""Reproducible task-level Z-space models used by the severity map.

The historical Wz definition is a fixed two-dimensional embedding for each
task.  It is rebuilt from the complete task trace as

``StandardScaler -> PCA(max 20 dimensions) -> t-SNE(2 dimensions)``.

t-SNE does not provide a meaningful out-of-sample transform here.  A
:class:`ZSpaceModel` is therefore a versioned coordinate lookup keyed by sample
identity, together with the fitted sklearn objects and reproducibility
metadata.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from dataclasses import asdict, dataclass, field
from importlib import metadata
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

from .config import TASK_ORDER
from .splits import SeveritySplit

ROW_ID_COLUMN = "__row_id__"
SOURCE_INDEX_COLUMN = "__source_index__"
ID_COLUMN = "ID"
Z_COLUMNS: tuple[str, str] = ("z_1", "z_2")
MODEL_SCHEMA_VERSION = 1


def _package_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def runtime_versions() -> dict[str, str | None]:
    """Return the dependency versions that can affect rebuilt coordinates."""

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
        "scipy": _package_version("scipy"),
        "joblib": _package_version("joblib"),
        "POT": _package_version("POT"),
        "torch": _package_version("torch"),
    }


@dataclass(frozen=True, slots=True)
class ZEmbeddingSettings:
    """Parameters and reproducibility checks for the historical Z embedding."""

    pca_max_components: int = 20
    n_components: int = 2
    perplexity_max: float = 30.0
    init: str = "pca"
    learning_rate: str | float = "auto"
    random_state: int = 42
    expected_python_version: str | None = None
    expected_sklearn_version: str | None = None
    legacy_tolerance: float = 1e-5

    def as_dict(self) -> dict[str, object]:
        return asdict(self)

    def validate_runtime(self) -> None:
        """Fail early when an explicitly requested rebuild environment differs."""

        versions = runtime_versions()
        expected = {
            "python": self.expected_python_version,
            "scikit-learn": self.expected_sklearn_version,
        }
        mismatches = [
            f"{name}={versions[name]!r} (expected {value!r})"
            for name, value in expected.items()
            if value is not None and versions[name] != value
        ]
        if mismatches:
            raise RuntimeError("Z-space runtime version mismatch: " + ", ".join(mismatches))


@dataclass(slots=True)
class ZSpaceModel:
    """One task's fitted historical embedding and fixed coordinate table."""

    task_id: str
    task_key: str
    alloy: str
    dataset: str
    target: str
    feature_columns: tuple[str, ...]
    settings: ZEmbeddingSettings
    scaler: StandardScaler
    pca: PCA
    tsne: TSNE
    coordinates: pd.DataFrame
    coordinate_hash: str
    input_hash: str
    manifest: dict[str, object] = field(default_factory=dict)
    model_dir: Path | None = None

    @property
    def model_hash(self) -> str:
        """Alias used by cache callers."""

        return self.coordinate_hash

    def coordinates_for(self, frame: pd.DataFrame, *, label: str = "samples") -> pd.DataFrame:
        """Return coordinates in ``frame`` order using ID first, source index second."""

        return align_z_coordinates(frame, self.coordinates, label=label)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _frame_bytes(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(
        index=False,
        lineterminator="\n",
        float_format="%.17g",
        na_rep="<NA>",
    ).encode("utf-8")


def _frame_hash(frame: pd.DataFrame) -> str:
    return hashlib.sha256(_frame_bytes(frame)).hexdigest()


def _canonical_key(series: pd.Series) -> pd.Series:
    """Create comparison keys without silently accepting missing identities."""

    if series.isna().any():
        return series.astype("string")
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().all() and np.allclose(numeric, np.round(numeric), rtol=0.0, atol=0.0):
        return numeric.round().astype("int64").astype("string")
    return series.astype("string")


def _aligned_by_key(
    frame: pd.DataFrame,
    coordinates: pd.DataFrame,
    key: str,
    *,
    label: str,
) -> pd.DataFrame | None:
    if key not in frame.columns or key not in coordinates.columns:
        return None
    frame_key = _canonical_key(frame[key])
    coordinate_key = _canonical_key(coordinates[key])
    if frame_key.isna().any() or coordinate_key.isna().any():
        return None
    duplicate_frame = frame_key[frame_key.duplicated(keep=False)].unique().tolist()
    duplicate_coordinates = coordinate_key[coordinate_key.duplicated(keep=False)].unique().tolist()
    if duplicate_frame:
        raise ValueError(f"{label} has duplicate {key} identities: {duplicate_frame[:5]}")
    if duplicate_coordinates:
        raise ValueError(
            f"Z-space coordinates have duplicate {key} identities: {duplicate_coordinates[:5]}"
        )
    lookup = coordinates.loc[:, [*Z_COLUMNS]].copy()
    lookup.index = pd.Index(coordinate_key, name=key)
    aligned = lookup.reindex(frame_key)
    if aligned.isna().any(axis=None):
        return None
    aligned.index = frame.index.copy()
    return aligned.astype(float)


def align_z_coordinates(
    frame: pd.DataFrame,
    coordinates: pd.DataFrame,
    *,
    label: str = "samples",
) -> pd.DataFrame:
    """Strictly map samples to fixed Z coordinates.

    A complete ID mapping is preferred.  If IDs are unavailable or contain
    unmatched values, the complete batch is mapped by ``__source_index__``.
    Partial mappings are never mixed.
    """

    missing_z = [column for column in Z_COLUMNS if column not in coordinates.columns]
    if missing_z:
        raise ValueError(f"Z-space coordinate table is missing columns: {missing_z}")
    by_id = _aligned_by_key(frame, coordinates, ID_COLUMN, label=label)
    if by_id is not None:
        return by_id
    by_source = _aligned_by_key(frame, coordinates, SOURCE_INDEX_COLUMN, label=label)
    if by_source is not None:
        return by_source

    available = [
        key
        for key in (ID_COLUMN, SOURCE_INDEX_COLUMN)
        if key in frame.columns and key in coordinates.columns
    ]
    if not available:
        raise KeyError(
            f"{label} cannot be mapped to Z-space: neither {ID_COLUMN!r} nor "
            f"{SOURCE_INDEX_COLUMN!r} is shared"
        )
    details: list[str] = []
    for key in available:
        frame_key = _canonical_key(frame[key])
        coordinate_key = set(_canonical_key(coordinates[key]).dropna())
        missing = frame_key[~frame_key.isin(coordinate_key)].dropna().unique().tolist()
        if missing:
            details.append(f"{key} missing {missing[:5]}")
    raise ValueError(f"{label} has missing Z-space coordinates: {'; '.join(details)}")


def _identity_table(trace: pd.DataFrame, master_path: Path | None) -> pd.DataFrame:
    identity_columns = [
        column for column in (ROW_ID_COLUMN, SOURCE_INDEX_COLUMN, ID_COLUMN) if column in trace.columns
    ]
    identities = trace.loc[:, identity_columns].copy()
    if ID_COLUMN not in identities.columns and master_path is not None:
        master = pd.read_csv(master_path)
        if ID_COLUMN in master.columns and SOURCE_INDEX_COLUMN in identities.columns:
            source = pd.to_numeric(identities[SOURCE_INDEX_COLUMN], errors="raise").to_numpy(dtype=int)
            if np.any(source < 0) or np.any(source >= len(master)):
                raise ValueError(f"trace source indices are outside master data: {master_path}")
            identities[ID_COLUMN] = master.iloc[source][ID_COLUMN].to_numpy()
    if ID_COLUMN not in identities.columns:
        identities[ID_COLUMN] = pd.NA
    if ROW_ID_COLUMN not in identities.columns:
        identities[ROW_ID_COLUMN] = np.arange(len(trace), dtype=int)
    if SOURCE_INDEX_COLUMN not in identities.columns:
        identities[SOURCE_INDEX_COLUMN] = identities[ROW_ID_COLUMN].to_numpy()
    return identities.loc[:, [ID_COLUMN, ROW_ID_COLUMN, SOURCE_INDEX_COLUMN]]


def _validated_trace(
    paths: Sequence[Path],
    feature_columns: tuple[str, ...],
) -> tuple[pd.DataFrame, str, list[dict[str, str]]]:
    if not paths:
        raise FileNotFoundError("no trace/x_space_features.parquet files were provided")
    canonical: pd.DataFrame | None = None
    canonical_hash: str | None = None
    sources: list[dict[str, str]] = []
    by_file_hash: dict[str, tuple[pd.DataFrame, str]] = {}
    for path in sorted(set(Path(value).resolve() for value in paths), key=str):
        if not path.is_file():
            raise FileNotFoundError(f"Z-space trace does not exist: {path}")
        file_hash = _sha256_file(path)
        if file_hash in by_file_hash:
            frame, content_hash = by_file_hash[file_hash]
        else:
            frame = pd.read_parquet(path)
            required = [ROW_ID_COLUMN, SOURCE_INDEX_COLUMN, *feature_columns]
            missing = [column for column in required if column not in frame.columns]
            if missing:
                raise ValueError(f"Z-space trace {path} is missing columns: {missing}")
            selected = frame.loc[:, required].copy()
            values = selected.loc[:, list(feature_columns)].apply(pd.to_numeric, errors="coerce")
            if not np.isfinite(values.to_numpy(dtype=float)).all():
                raise ValueError(f"Z-space trace contains missing or non-finite features: {path}")
            selected.loc[:, list(feature_columns)] = values
            content_hash = _frame_hash(selected)
            frame = frame.copy()
            by_file_hash[file_hash] = (frame, content_hash)
        sources.append({"path": str(path), "file_sha256": file_hash, "content_sha256": content_hash})
        if canonical is None:
            canonical = frame
            canonical_hash = content_hash
        elif content_hash != canonical_hash:
            required = [ROW_ID_COLUMN, SOURCE_INDEX_COLUMN, *feature_columns]
            try:
                pd.testing.assert_frame_equal(
                    canonical.loc[:, required].reset_index(drop=True),
                    frame.loc[:, required].reset_index(drop=True),
                    check_dtype=False,
                    check_exact=True,
                )
            except AssertionError as exc:
                raise ValueError(
                    "different splits do not share identical task-level Z-space input: "
                    f"{path}"
                ) from exc
    assert canonical is not None and canonical_hash is not None
    return canonical, canonical_hash, sources


def _task_metadata(splits: Sequence[SeveritySplit]) -> tuple[str, str, str, str, str]:
    values = {
        (split.task_id, split.task_key, split.alloy, split.dataset, split.target) for split in splits
    }
    if len(values) != 1:
        raise ValueError(f"Z-space model inputs mix task identities: {sorted(values)}")
    return next(iter(values))


def _model_directory(model_root: str | Path, task_id: str) -> Path:
    return Path(model_root) / task_id


def build_zspace_model(
    splits: Sequence[SeveritySplit],
    model_root: str | Path,
    *,
    settings: ZEmbeddingSettings | None = None,
    force: bool = False,
    verify_versions: bool = True,
    legacy_reference_root: str | Path | None = None,
) -> ZSpaceModel:
    """Build or load one task-level Z-space model from all matching split traces."""

    if not splits:
        raise ValueError("at least one split is required to build a Z-space model")
    task_id, task_key, alloy, dataset, target = _task_metadata(splits)
    if task_id not in TASK_ORDER:
        raise ValueError(f"Z-space is only supported for formal tasks; got {task_id!r}")
    settings = settings or ZEmbeddingSettings()
    if verify_versions:
        settings.validate_runtime()
    directory = _model_directory(model_root, task_id)
    if not force and (directory / "model.joblib").is_file():
        model = load_zspace_model(directory, verify_versions=verify_versions)
        if legacy_reference_root is not None:
            validate_legacy_coordinates(
                model,
                legacy_reference_root,
                tolerance=settings.legacy_tolerance,
            )
        return model

    features = {tuple(split.feature_columns) for split in splits}
    if len(features) != 1:
        raise ValueError(f"different splits declare different Z-space features for {task_id}")
    feature_columns = next(iter(features))
    if not feature_columns:
        raise ValueError(f"Z-space feature columns are empty for {task_id}")
    trace_paths = [split.trace_features_path for split in splits]
    missing_trace = [split.key for split, path in zip(splits, trace_paths) if path is None]
    if missing_trace:
        raise FileNotFoundError(
            f"formal Z-space input trace/x_space_features.parquet is missing for {missing_trace[:5]}"
        )
    trace, input_hash, trace_sources = _validated_trace(
        [Path(path) for path in trace_paths if path is not None], feature_columns
    )
    master_paths = {split.data_path for split in splits if split.data_path is not None}
    if len(master_paths) > 1:
        hashes = {_sha256_file(path): path for path in master_paths}
        if len(hashes) > 1:
            raise ValueError(f"different master datasets were found for {task_id}: {master_paths}")
    master_path = next(iter(master_paths), None)

    values = trace.loc[:, list(feature_columns)].to_numpy(dtype=float)
    n_samples, dimension = values.shape
    if n_samples < 2:
        raise ValueError(f"Z-space needs at least two task samples; got {n_samples}")
    pca_components = min(settings.pca_max_components, dimension, n_samples - 1)
    if pca_components < 1:
        raise ValueError("Z-space PCA has no valid components")
    perplexity = min(settings.perplexity_max, float(n_samples - 1))

    scaler = StandardScaler()
    scaled = scaler.fit_transform(values)
    pca = PCA(n_components=pca_components, random_state=settings.random_state)
    reduced = pca.fit_transform(scaled)
    tsne = TSNE(
        n_components=settings.n_components,
        perplexity=perplexity,
        init=settings.init,
        learning_rate=settings.learning_rate,
        random_state=settings.random_state,
    )
    # Materialize as float64 before hashing/saving.  sklearn currently returns
    # float32 here; retaining that dtype makes decimal CSV round-trips differ
    # by a few ulps even when the displayed coordinates are identical.
    embedded = np.asarray(tsne.fit_transform(reduced), dtype=np.float64)
    identities = _identity_table(trace, master_path)
    coordinates = identities.assign(
        **{Z_COLUMNS[0]: embedded[:, 0], Z_COLUMNS[1]: embedded[:, 1]}
    )
    coordinate_hash = _frame_hash(coordinates)
    versions = runtime_versions()
    manifest: dict[str, object] = {
        "schema_version": MODEL_SCHEMA_VERSION,
        "task_id": task_id,
        "task_key": task_key,
        "alloy": alloy,
        "dataset": dataset,
        "target": target,
        "n_samples": n_samples,
        "input_dimension": dimension,
        "feature_columns": list(feature_columns),
        "input_sha256": input_hash,
        "coordinate_sha256": coordinate_hash,
        "parameters": {
            "standard_scaler": {},
            "pca": {
                "n_components": pca_components,
                "random_state": settings.random_state,
            },
            "tsne": {
                "n_components": settings.n_components,
                "perplexity": perplexity,
                "init": settings.init,
                "learning_rate": settings.learning_rate,
                "random_state": settings.random_state,
            },
        },
        "settings": settings.as_dict(),
        "dependencies": versions,
        "platform": platform.platform(),
        "python_executable": sys.executable,
        "trace_sources": trace_sources,
        "master_data": None
        if master_path is None
        else {"path": str(master_path), "sha256": _sha256_file(master_path)},
        "assets": {
            "model": "model.joblib",
            "coordinates": "coordinates.csv",
            "manifest": "manifest.json",
        },
    }
    model = ZSpaceModel(
        task_id=task_id,
        task_key=task_key,
        alloy=alloy,
        dataset=dataset,
        target=target,
        feature_columns=feature_columns,
        settings=settings,
        scaler=scaler,
        pca=pca,
        tsne=tsne,
        coordinates=coordinates,
        coordinate_hash=coordinate_hash,
        input_hash=input_hash,
        manifest=manifest,
        model_dir=directory.resolve(),
    )
    directory.mkdir(parents=True, exist_ok=True)
    coordinates.to_csv(
        directory / "coordinates.csv",
        index=False,
        encoding="utf-8",
        lineterminator="\n",
        float_format="%.17g",
    )
    (directory / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    joblib.dump(model, directory / "model.joblib")
    if legacy_reference_root is not None:
        validate_legacy_coordinates(
            model,
            legacy_reference_root,
            tolerance=settings.legacy_tolerance,
        )
    return model


def _version_mismatches(stored: Mapping[str, object]) -> list[str]:
    current = runtime_versions()
    names = ("python", "numpy", "pandas", "scikit-learn", "scipy", "joblib")
    return [
        f"{name}: model={stored.get(name)!r}, runtime={current.get(name)!r}"
        for name in names
        if stored.get(name) is not None and stored.get(name) != current.get(name)
    ]


def load_zspace_model(
    model_dir: str | Path,
    *,
    verify_versions: bool = True,
) -> ZSpaceModel:
    """Load and integrity-check a saved task-level Z-space model."""

    directory = Path(model_dir)
    model_path = directory / "model.joblib"
    manifest_path = directory / "manifest.json"
    coordinate_path = directory / "coordinates.csv"
    for path in (model_path, manifest_path, coordinate_path):
        if not path.is_file():
            raise FileNotFoundError(f"incomplete Z-space model asset: {path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != MODEL_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported Z-space model schema {manifest.get('schema_version')!r}; "
            f"expected {MODEL_SCHEMA_VERSION}"
        )
    if verify_versions:
        mismatches = _version_mismatches(manifest.get("dependencies", {}))
        if mismatches:
            raise RuntimeError("Z-space model dependency mismatch: " + "; ".join(mismatches))
    model = joblib.load(model_path)
    if not isinstance(model, ZSpaceModel):
        raise TypeError(f"unexpected object in Z-space model: {type(model).__name__}")
    coordinates = pd.read_csv(coordinate_path, float_precision="round_trip")
    coordinate_hash = _frame_hash(coordinates)
    expected_hash = str(manifest.get("coordinate_sha256", ""))
    if coordinate_hash != expected_hash:
        raise ValueError(f"Z-space coordinate hash mismatch in {directory}")
    if model.coordinate_hash != expected_hash:
        raise ValueError(f"Z-space model and manifest coordinate hashes differ in {directory}")
    model.coordinates = coordinates
    model.manifest = manifest
    model.model_dir = directory.resolve()
    return model


def rebuild_zspace_models(
    splits: Iterable[SeveritySplit],
    model_root: str | Path,
    *,
    settings: ZEmbeddingSettings | None = None,
    force: bool = False,
    verify_versions: bool = True,
    legacy_reference_root: str | Path | None = None,
) -> dict[str, ZSpaceModel]:
    """Build/load all formal task models represented by ``splits``."""

    grouped: dict[str, list[SeveritySplit]] = {}
    for split in splits:
        if split.task_id in TASK_ORDER:
            grouped.setdefault(split.task_id, []).append(split)
    if not grouped:
        raise ValueError("no formal severity-map tasks were supplied for Z-space")
    return {
        task_id: build_zspace_model(
            grouped[task_id],
            model_root,
            settings=settings,
            force=force,
            verify_versions=verify_versions,
            legacy_reference_root=legacy_reference_root,
        )
        for task_id in TASK_ORDER
        if task_id in grouped
    }


def rebuild_zspace_model(
    splits: Sequence[SeveritySplit],
    model_root: str | Path,
    *,
    settings: ZEmbeddingSettings | None = None,
    verify_versions: bool = True,
    legacy_reference_root: str | Path | None = None,
) -> ZSpaceModel:
    """Force-rebuild one task model (singular convenience API)."""

    return build_zspace_model(
        splits,
        model_root,
        settings=settings,
        force=True,
        verify_versions=verify_versions,
        legacy_reference_root=legacy_reference_root,
    )


def load_zspace_models(
    tasks: Iterable[str],
    model_root: str | Path,
    *,
    verify_versions: bool = True,
) -> dict[str, ZSpaceModel]:
    """Load saved models for the requested formal task IDs."""

    requested = list(dict.fromkeys(str(task) for task in tasks))
    unsupported = [task for task in requested if task not in TASK_ORDER]
    if unsupported:
        raise ValueError(f"unsupported Z-space tasks: {unsupported}")
    return {
        task: load_zspace_model(_model_directory(model_root, task), verify_versions=verify_versions)
        for task in requested
    }


def legacy_coordinate_path(model: ZSpaceModel, reference_root: str | Path) -> Path:
    """Resolve the historical BERT_ML coordinate CSV for one task."""

    root = Path(reference_root)
    alloy_dir = "HEA_half" if model.alloy.casefold() == "hea" else model.alloy
    candidates = (
        root / alloy_dir / model.dataset / model.target / "csv" / "shared_embedding.csv",
        root / model.task_id / "csv" / "shared_embedding.csv",
        root / "shared_embedding.csv",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"cannot find historical shared_embedding.csv for {model.task_id} under {root}"
    )


def validate_legacy_coordinates(
    model: ZSpaceModel,
    reference_root: str | Path,
    *,
    tolerance: float = 1e-5,
) -> float:
    """Compare rebuilt coordinates with BERT_ML by ``__row_id__``."""

    reference_path = legacy_coordinate_path(model, reference_root)
    reference = pd.read_csv(reference_path)
    missing = [column for column in (ROW_ID_COLUMN, "x", "y") if column not in reference.columns]
    if missing:
        raise ValueError(f"legacy coordinate file is missing columns {missing}: {reference_path}")
    if reference[ROW_ID_COLUMN].duplicated().any():
        raise ValueError(f"legacy coordinates contain duplicate {ROW_ID_COLUMN}: {reference_path}")
    current = model.coordinates.loc[:, [ROW_ID_COLUMN, *Z_COLUMNS]].copy()
    if current[ROW_ID_COLUMN].duplicated().any():
        raise ValueError(f"rebuilt coordinates contain duplicate {ROW_ID_COLUMN}: {model.task_id}")
    compared = current.merge(reference, on=ROW_ID_COLUMN, how="outer", validate="one_to_one", indicator=True)
    unmatched = compared[compared["_merge"].ne("both")]
    if not unmatched.empty:
        raise ValueError(
            f"legacy coordinate identities differ for {model.task_id}: "
            f"{unmatched[[ROW_ID_COLUMN, '_merge']].head().to_dict('records')}"
        )
    errors = np.abs(
        compared.loc[:, list(Z_COLUMNS)].to_numpy(dtype=float)
        - compared.loc[:, ["x", "y"]].to_numpy(dtype=float)
    )
    maximum = float(errors.max(initial=0.0))
    if maximum > tolerance:
        raise ValueError(
            f"rebuilt Z-space coordinates for {model.task_id} differ from legacy by "
            f"{maximum:.6g}, above tolerance {tolerance:.6g}"
        )
    return maximum
