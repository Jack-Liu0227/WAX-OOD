from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import sys

import joblib
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
for import_root in (PROJECT_ROOT, SRC_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from data_processing.representations import (  # noqa: E402
    RepresentationResult,
    _project,
    _representation_cache_path,
    representation_runtime,
)


def _cache_path(args: argparse.Namespace, frame: pd.DataFrame) -> Path:
    return _representation_cache_path(
        frame,
        cache_dir=args.cache_dir,
        backend=args.backend,
        structure_column=args.structure_column,
        text_column=args.text_column,
        random_state=args.random_state,
        pca_components=args.pca_components,
        text_model=args.text_model,
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Stamp or reproject an existing persistent representation cache"
    )
    parser.add_argument("--data-file", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument(
        "--stage",
        choices=("stamp-features", "stamp-projection", "reproject"),
        required=True,
    )
    parser.add_argument("--backend", default="ofm")
    parser.add_argument("--structure-column", default="structure")
    parser.add_argument("--text-column", default="structure_description")
    parser.add_argument("--text-model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--pca-components", type=int, default=20)
    args = parser.parse_args()

    frame = pd.read_csv(args.data_file)
    cache_path = _cache_path(args, frame)
    result = joblib.load(cache_path)
    if not isinstance(result, RepresentationResult):
        raise TypeError(f"invalid representation cache payload: {cache_path}")
    if result.matrix.shape[0] != len(frame):
        raise ValueError(f"representation cache row count mismatch: {cache_path}")

    metadata = dict(result.metadata)
    runtime = representation_runtime()
    if args.stage == "stamp-features":
        metadata["feature_runtime"] = runtime
        metadata.setdefault("projection_runtime", runtime)
        updated = replace(result, metadata=metadata)
    elif args.stage == "stamp-projection":
        metadata["projection_runtime"] = runtime
        updated = replace(result, metadata=metadata)
    else:
        direct_tsne = args.backend == "ofm"
        projection, projection_metadata = _project(
            result.matrix,
            random_state=args.random_state,
            pca_components=None if direct_tsne else args.pca_components,
            direct_tsne=direct_tsne,
        )
        metadata.update(projection_metadata)
        metadata["projection_runtime"] = runtime
        updated = replace(result, projection=projection, metadata=metadata)

    temporary = cache_path.with_suffix(cache_path.suffix + ".tmp")
    joblib.dump(updated, temporary, compress=0)
    temporary.replace(cache_path)
    print(cache_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
