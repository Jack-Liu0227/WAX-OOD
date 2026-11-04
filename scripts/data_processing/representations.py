from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import re
import sys
from collections.abc import Iterable
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from scripts._shared.io import atomic_json, sha256


@dataclass(frozen=True)
class RepresentationResult:
    matrix: np.ndarray
    feature_names: tuple[str, ...]
    feature_roles: dict[str, str]
    projection: np.ndarray
    metadata: dict[str, Any]


_REPRESENTATION_CACHE_VERSION = 2
_REPRESENTATION_MEMORY_CACHE: dict[str, RepresentationResult] = {}
_ABC_RE = re.compile("^abc\\s*:\\s*(?P<values>.+)$", re.MULTILINE)
_ANGLES_RE = re.compile("^angles\\s*:\\s*(?P<values>.+)$", re.MULTILINE)
_SITE_RE = re.compile(
    "^\\s*\\d+\\s+(?P<species>\\S+)\\s+(?P<a>[-+0-9.eE]+)\\s+(?P<b>[-+0-9.eE]+)\\s+(?P<c>[-+0-9.eE]+)"
)
_MP_SHORT_DESCRIPTION_RE = re.compile("^.+ structure with \\d+ atomic sites\\.$", re.IGNORECASE)


def representation_runtime() -> dict[str, str]:
    """Return the dependency fingerprint relevant to representation geometry."""
    packages = ("numpy", "scikit-learn", "pymatgen", "matminer")
    versions: dict[str, str] = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not-installed"
    imported_versions = {"numpy": np.__version__, "scikit-learn": sklearn.__version__}
    distribution_versions = {
        f"{package}_distribution": version
        for package, version in versions.items()
        if package in imported_versions and version != imported_versions[package]
    }
    return {
        "python": platform.python_version(),
        "python_executable": sys.executable,
        **versions,
        **imported_versions,
        **distribution_versions,
    }


@lru_cache(maxsize=8192)
def parse_structure_text(text: str):
    """Reconstruct a Pymatgen Structure from ``str(Structure)`` output."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("structure text is empty")
    try:
        from pymatgen.core import Lattice, Structure
    except ImportError as exc:
        raise ImportError("pymatgen is required for structure representations") from exc
    abc_match = _ABC_RE.search(text)
    angles_match = _ANGLES_RE.search(text)
    if abc_match is None or angles_match is None:
        raise ValueError("structure text is missing abc or angles lines")
    abc = [float(value) for value in abc_match.group("values").split()[:3]]
    angles = [float(value) for value in angles_match.group("values").split()[:3]]
    if len(abc) != 3 or len(angles) != 3:
        raise ValueError("structure abc/angles must each contain three values")
    species: list[str] = []
    coords: list[list[float]] = []
    for line in text.splitlines():
        match = _SITE_RE.match(line)
        if match is None:
            continue
        species.append(match.group("species"))
        coords.append([float(match.group(name)) for name in ("a", "b", "c")])
    if not species:
        raise ValueError("structure text contains no parsable sites")
    return Structure(Lattice.from_parameters(*abc, *angles), species, coords)


def _structure_cache_key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def composition_matrix(structures: Iterable[Any]) -> tuple[np.ndarray, tuple[str, ...]]:
    """Return atomic-fraction composition vectors over the task element union."""
    structures = list(structures)
    compositions = [structure.composition.fractional_composition for structure in structures]
    elements = sorted(
        {str(element) for composition in compositions for element in composition.get_el_amt_dict()}
    )
    matrix = np.zeros((len(compositions), len(elements)), dtype=np.float32)
    positions = {element: index for index, element in enumerate(elements)}
    for row, composition in enumerate(compositions):
        for element, amount in composition.get_el_amt_dict().items():
            matrix[row, positions[str(element)]] = float(amount)
    return (matrix, tuple(elements))


def _project(
    matrix: np.ndarray,
    *,
    random_state: int,
    pca_components: int | None,
    direct_tsne: bool,
    perplexity_max: float = 30.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    values = np.asarray(matrix, dtype=np.float32)
    if len(values) < 2:
        return (
            np.column_stack([values[:, 0], np.zeros(len(values))]),
            {"projection": "identity_2d", "pca_components": 0},
        )
    reduced = values
    actual_pca = 0
    if not direct_tsne and pca_components:
        actual_pca = min(int(pca_components), values.shape[1], len(values) - 1)
        if actual_pca > 0 and values.shape[1] > actual_pca:
            reduced = PCA(n_components=actual_pca, random_state=random_state).fit_transform(values)
    if len(values) < 3:
        first = reduced[:, 0] if reduced.shape[1] else np.arange(len(reduced), dtype=float)
        second = reduced[:, 1] if reduced.shape[1] > 1 else np.zeros(len(reduced))
        return (
            np.column_stack([first, second]),
            {"projection": "identity_2d", "pca_components": actual_pca},
        )
    perplexity = min(float(perplexity_max), float(len(values) - 1))
    embedded = TSNE(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        learning_rate="auto",
        random_state=random_state,
    ).fit_transform(reduced)
    return (
        np.asarray(embedded, dtype=np.float32),
        {
            "projection": "tsne",
            "pca_components": actual_pca,
            "perplexity": perplexity,
            "random_state": random_state,
            "direct_tsne": direct_tsne,
        },
    )


def _representation_cache_path(
    frame: pd.DataFrame,
    *,
    cache_dir: str | Path,
    backend: str,
    structure_column: str,
    text_column: str,
    random_state: int,
    pca_components: int | None,
    text_model: str,
) -> Path:
    columns = [structure_column, *[c for c in ("ID", "__source_index__") if c in frame.columns]]
    if backend == "text_embedding":
        columns.append(text_column)
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise KeyError(f"representation cache input is missing columns: {missing}")
    digest = hashlib.sha256()
    digest.update(
        json.dumps(
            {
                "version": _REPRESENTATION_CACHE_VERSION,
                "backend": backend,
                "structure_column": structure_column,
                "text_column": text_column,
                "random_state": int(random_state),
                "pca_components": pca_components,
                "text_model": text_model,
                "row_count": len(frame),
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    )
    for column in columns:
        for value in frame[column].astype("string").fillna("").tolist():
            encoded = value.encode("utf-8")
            digest.update(len(encoded).to_bytes(8, "little"))
            digest.update(encoded)
    return Path(cache_dir) / f"{backend}_{digest.hexdigest()}.npz"


def build_structure_representation(
    frame: pd.DataFrame,
    *,
    backend: str,
    structure_column: str = "structure",
    text_column: str = "structure_description",
    random_state: int = 42,
    pca_components: int | None = 20,
    text_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    batch_size: int = 64,
    cache_dir: str | Path | None = None,
) -> RepresentationResult:
    """Build or load one structure representation and its fixed 2-D projection."""
    cache_path: Path | None = None
    if cache_dir is not None:
        cache_path = _representation_cache_path(
            frame,
            cache_dir=cache_dir,
            backend=backend,
            structure_column=structure_column,
            text_column=text_column,
            random_state=random_state,
            pca_components=pca_components,
            text_model=text_model,
        )
        memory_key = str(cache_path.resolve(strict=False))
        cached = _REPRESENTATION_MEMORY_CACHE.get(memory_key)
        if cached is not None:
            return cached
        if cache_path.is_file():
            record = json.loads(cache_path.with_suffix(".json").read_text(encoding="utf-8"))
            if (
                record.get("schema_version") != _REPRESENTATION_CACHE_VERSION
                or record.get("cache_key") != cache_path.stem
                or record.get("sha256") != sha256(cache_path)
            ):
                raise ValueError(f"representation cache identity mismatch: {cache_path}")
            with np.load(cache_path, allow_pickle=False) as arrays:
                cached = RepresentationResult(
                    matrix=arrays["matrix"].copy(),
                    feature_names=tuple(record["feature_names"]),
                    feature_roles=record["feature_roles"],
                    projection=arrays["projection"].copy(),
                    metadata=record["metadata"],
                )
            if cached.matrix.shape != (
                len(frame),
                len(cached.feature_names),
            ) or cached.projection.shape != (len(frame), 2):
                raise ValueError(f"representation cache shape mismatch: {cache_path}")
            if len(set(cached.feature_names)) != len(cached.feature_names) or set(
                cached.feature_roles
            ) != set(cached.feature_names):
                raise ValueError(f"representation cache feature order/roles mismatch: {cache_path}")
            if not np.isfinite(cached.matrix).all() or not np.isfinite(cached.projection).all():
                raise ValueError(f"representation cache contains nonfinite values: {cache_path}")
            if not isinstance(cached, RepresentationResult):
                raise TypeError(f"invalid representation cache payload: {cache_path}")
            if cached.matrix.shape[0] != len(frame):
                raise ValueError(f"representation cache row count mismatch: {cache_path}")
            _REPRESENTATION_MEMORY_CACHE[memory_key] = cached
            return cached
    result = _build_structure_representation_uncached(
        frame,
        backend=backend,
        structure_column=structure_column,
        text_column=text_column,
        random_state=random_state,
        pca_components=pca_components,
        text_model=text_model,
        batch_size=batch_size,
    )
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        runtime = representation_runtime()
        result = replace(
            result,
            metadata={
                **result.metadata,
                "cache_path": str(cache_path),
                "feature_runtime": runtime,
                "projection_runtime": runtime,
            },
        )
        temporary = cache_path.with_suffix(cache_path.suffix + ".tmp")
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, matrix=result.matrix, projection=result.projection)
        temporary.replace(cache_path)
        atomic_json(
            cache_path.with_suffix(".json"),
            {
                "schema_version": _REPRESENTATION_CACHE_VERSION,
                "cache_key": cache_path.stem,
                "sha256": sha256(cache_path),
                "feature_names": result.feature_names,
                "feature_roles": result.feature_roles,
                "metadata": result.metadata,
            },
        )
        _REPRESENTATION_MEMORY_CACHE[str(cache_path.resolve(strict=False))] = result
    return result


def _build_structure_representation_uncached(
    frame: pd.DataFrame,
    *,
    backend: str,
    structure_column: str,
    text_column: str,
    random_state: int,
    pca_components: int | None,
    text_model: str,
    batch_size: int,
) -> RepresentationResult:
    """Build a representation without consulting the persistent cache."""
    if structure_column not in frame.columns:
        raise KeyError(f"structure representation requires column {structure_column!r}")
    structure_text = frame[structure_column].astype("string")
    if structure_text.isna().any() or structure_text.str.strip().eq("").any():
        raise ValueError("structure representation contains missing structure text")
    structures = [parse_structure_text(value) for value in structure_text.tolist()]
    if backend == "composition":
        matrix, feature_names = composition_matrix(structures)
        projection, projection_meta = _project(
            matrix, random_state=random_state, pca_components=pca_components, direct_tsne=False
        )
        return RepresentationResult(
            matrix=matrix,
            feature_names=feature_names,
            feature_roles={name: "composition" for name in feature_names},
            projection=projection,
            metadata={"backend": backend, "structure_column": structure_column, **projection_meta},
        )
    if backend == "ofm":
        try:
            from matminer.featurizers.structure.matrix import OrbitalFieldMatrix
        except ImportError as exc:
            raise ImportError("matminer is required for OFM representations") from exc
        featurizer = OrbitalFieldMatrix(period_tag=False, flatten=True)
        rows = [
            np.asarray(featurizer.featurize(structure), dtype=np.float32)
            for structure in structures
        ]
        matrix = np.vstack(rows)
        feature_names = tuple(f"ofm_{index:04d}" for index in range(matrix.shape[1]))
        projection, projection_meta = _project(
            matrix, random_state=random_state, pca_components=None, direct_tsne=True
        )
        return RepresentationResult(
            matrix=matrix,
            feature_names=feature_names,
            feature_roles={name: "structure" for name in feature_names},
            projection=projection,
            metadata={
                "backend": backend,
                "feature_dimension": int(matrix.shape[1]),
                "structure_column": structure_column,
                **projection_meta,
            },
        )
    if backend != "text_embedding":
        raise ValueError(f"unsupported structure representation backend: {backend!r}")
    if text_column not in frame.columns:
        raise KeyError(f"text representation requires column {text_column!r}")
    texts = frame[text_column].fillna("").astype(str).tolist()
    if not all(text.strip() for text in texts):
        raise ValueError("text representation contains empty structure descriptions")
    matrix = _embed_texts(texts, text_model=text_model, batch_size=batch_size)
    projection, projection_meta = _project(
        matrix, random_state=random_state, pca_components=pca_components, direct_tsne=False
    )
    feature_names = tuple(f"text_{index:04d}" for index in range(matrix.shape[1]))
    text_metadata = _text_quality_stats(texts)
    return RepresentationResult(
        matrix=matrix,
        feature_names=feature_names,
        feature_roles={name: "text_embedding" for name in feature_names},
        projection=projection,
        metadata={
            "backend": backend,
            "text_column": text_column,
            "text_model": text_model,
            "feature_dimension": int(matrix.shape[1]),
            "text_quality": text_metadata,
            **projection_meta,
        },
    )


def _text_quality_stats(texts: list[str]) -> dict[str, Any]:
    """Describe the information content of structure-description inputs.

    Matbench MP exports contain short templated descriptions for several tasks.
    We do not silently discard them, but record this fact so downstream figures
    can distinguish a text embedding of a genuine crystallographic description
    from a formula/site-count template.
    """
    if not texts:
        return {
            "n_texts": 0,
            "length_chars": {"min": 0, "median": 0.0, "max": 0},
            "length_tokens": {"min": 0, "median": 0.0, "max": 0},
            "unique_text_fraction": 0.0,
            "template_like_fraction": 0.0,
            "is_template_dominated": False,
        }
    char_lengths = np.asarray([len(text) for text in texts], dtype=float)
    token_lengths = np.asarray([len(text.split()) for text in texts], dtype=float)
    template_like = np.asarray(
        [bool(_MP_SHORT_DESCRIPTION_RE.match(text.strip())) for text in texts]
    )
    return {
        "n_texts": len(texts),
        "length_chars": {
            "min": int(char_lengths.min()),
            "median": float(np.median(char_lengths)),
            "max": int(char_lengths.max()),
        },
        "length_tokens": {
            "min": int(token_lengths.min()),
            "median": float(np.median(token_lengths)),
            "max": int(token_lengths.max()),
        },
        "unique_text_fraction": float(len(set(texts)) / len(texts)),
        "template_like_fraction": float(template_like.mean()),
        "is_template_dominated": bool(template_like.mean() >= 0.8),
    }


def _embed_texts(texts: list[str], *, text_model: str, batch_size: int) -> np.ndarray:
    if text_model.startswith("sentence-transformers/") or "MiniLM" in text_model:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError("sentence-transformers is required for MiniLM embeddings") from exc
        model = SentenceTransformer(text_model)
        embeddings = model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return np.asarray(embeddings, dtype=np.float32)
    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
    except ImportError as exc:
        raise ImportError("transformers and torch are required for MaterialsBERT") from exc
    tokenizer = AutoTokenizer.from_pretrained(text_model, local_files_only=False)
    model = AutoModel.from_pretrained(text_model, local_files_only=False)
    model.eval()
    outputs: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            tokens = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=min(512, int(getattr(tokenizer, "model_max_length", 512))),
                return_tensors="pt",
            )
            hidden = model(**tokens).last_hidden_state
            mask = tokens["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
            outputs.append(pooled.cpu().numpy().astype(np.float32))
    return np.vstack(outputs)
