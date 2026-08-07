"""Compatibility entry point for the modular OOD result importer."""

from __future__ import annotations

import sys
from pathlib import Path


WAX_ROOT = Path(__file__).resolve().parents[1]
if str(WAX_ROOT) not in sys.path:
    sys.path.insert(0, str(WAX_ROOT))

from scripts.ood_import.catalog import (  # noqa: E402,F401
    BERT_ROOT,
    DEFAULT_TARGET,
    FEWSHOT_ROOT,
    HYBRID_PROTOCOLS,
    PROJECT_ROOT,
    PURE_PROTOCOLS,
    TRADITIONAL_MODEL_DIRS,
    Bundle,
    Entry,
    build_bundles,
    excluded_sources,
    map_target,
)
from scripts.ood_import.file_transfer import (  # noqa: E402,F401
    copy_entry,
    path_for_io,
    sha256_file,
)
from scripts.ood_import.inventory import (  # noqa: E402,F401
    entries_from_inventory,
    inventory_stats,
    iter_source_files,
    open_inventory,
    scan,
)
from scripts.ood_import.reporting import (  # noqa: E402,F401
    add_metric_stats,
    consume_summary_file,
    flatten_numeric_json,
    write_csv,
    write_local_gitignore,
    write_readme,
    write_source_roots,
)
from scripts.ood_import.workflow import (  # noqa: E402,F401
    build_argument_parser,
    execute_copy,
    main,
    parse_args,
)


if __name__ == "__main__":
    raise SystemExit(main())
