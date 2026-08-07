"""Compatibility facade for the modular split artifact implementation."""

from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
for import_root in (PROJECT_ROOT, SRC_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from scripts.data_processing.artifact_utils import (  # noqa: E402,F401
    _to_python_scalar,
    json_ready,
    save_json,
)
from scripts.data_processing.artifact_writer import (  # noqa: E402,F401
    SPLIT_MANIFEST_NAME,
    _dataset_name_from_path,
    _safe_path_part,
    _single_manifest_entry,
    build_split_output_dir,
    canonical_row_hash,
    dataset_name_from_path,
    extract_split_identity,
    safe_path_part,
    stable_hash,
    write_prepared_split,
    write_split_bundle,
)
from scripts.data_processing.trace_plotting import (  # noqa: E402,F401
    _empty_frame,
    _plot_cluster_sizes,
    _plot_projection_categories,
    _plot_projection_density,
    _plot_projection_highlight,
    _plot_y_density_curve,
    _write_table,
    write_trace_artifacts,
)
