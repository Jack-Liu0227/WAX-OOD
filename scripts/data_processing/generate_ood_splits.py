from __future__ import annotations

import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
for import_root in (PROJECT_ROOT, SRC_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from scripts.data_processing.split_generation import (  # noqa: E402
    build_argument_parser,
    generate as _generate,
)
from scripts.data_processing.strategy_config import (  # noqa: E402,F401
    HYBRID_STRATEGIES,
    METHOD_PARAMS,
    PURE_OOD_STRATEGIES,
    build_split_config,
    load_dataset_catalog,
    strategies_for_mode,
)


# Compatibility aliases retained for existing imports and tests.
_load_dataset_catalog = load_dataset_catalog
_strategies_for_mode = strategies_for_mode
_build_config = build_split_config


def generate(args):
    return _generate(args, project_root=PROJECT_ROOT)


def main() -> None:
    summaries = generate(build_argument_parser().parse_args())
    print(json.dumps({"generated": len(summaries), "splits": summaries}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
