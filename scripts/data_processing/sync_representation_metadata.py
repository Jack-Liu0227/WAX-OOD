from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import joblib


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
for import_root in (PROJECT_ROOT, SRC_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from data_processing.representations import RepresentationResult  # noqa: E402


def _replace_metadata(node: Any, metadata: dict[str, Any]) -> int:
    replacements = 0
    if isinstance(node, dict):
        current = node.get("representation_metadata")
        if isinstance(current, dict) and current.get("backend") == metadata.get("backend"):
            node["representation_metadata"] = metadata
            replacements += 1
        for value in node.values():
            replacements += _replace_metadata(value, metadata)
    elif isinstance(node, list):
        for value in node:
            replacements += _replace_metadata(value, metadata)
    return replacements


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Synchronize cached representation provenance into generated split JSON"
    )
    parser.add_argument("--cache-file", type=Path, required=True)
    parser.add_argument("--split-root", type=Path, action="append", required=True)
    args = parser.parse_args()

    result = joblib.load(args.cache_file)
    if not isinstance(result, RepresentationResult):
        raise TypeError(f"invalid representation cache payload: {args.cache_file}")
    metadata = dict(result.metadata)
    changed_files = 0
    replacement_count = 0
    for root in args.split_root:
        for path in sorted(root.rglob("*.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            replacements = _replace_metadata(payload, metadata)
            if not replacements:
                continue
            temporary = path.with_suffix(path.suffix + ".tmp")
            temporary.write_text(
                json.dumps(payload, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            temporary.replace(path)
            changed_files += 1
            replacement_count += replacements
    print(
        json.dumps(
            {"changed_files": changed_files, "replacements": replacement_count},
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
