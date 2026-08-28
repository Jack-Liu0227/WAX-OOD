"""Run the sole schema-v3 elastic-modulus representation comparison workflow."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
for import_root in (PROJECT_ROOT, SRC_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from scripts.elastic_modulus_rx_analysis.config import load_config  # noqa: E402
from scripts.elastic_modulus_rx_analysis.workflow import run_analysis, smoke_config  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "elastic_modulus_rx_analysis.yaml",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="override the canonical root (smoke output uses a sibling *_smoke directory)",
    )
    parser.add_argument("--smoke", action="store_true", help="run a dependency-light synthetic workflow")
    parser.add_argument(
        "--force-model-runs",
        action="store_true",
        help="force all 60 RandomCV and four canonical Extrapolation outer model fits",
    )
    parser.add_argument(
        "--migrate-legacy-layout",
        action="store_true",
        help="one-time staged migration of the two legacy output roots into schema v3",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    if args.migrate_legacy_layout and args.output_dir is not None:
        raise SystemExit("--output-dir cannot be combined with --migrate-legacy-layout")
    if args.output_dir is not None:
        config = replace(config, output_dir=args.output_dir.resolve(strict=False))
    if args.smoke:
        config = smoke_config(config)
    output = run_analysis(
        config,
        smoke=args.smoke,
        force_model_runs=args.force_model_runs,
        migrate_legacy_layout=args.migrate_legacy_layout,
    )
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    print(
        json.dumps(
            {
                "status": "ok",
                "schema_version": manifest["schema_version"],
                "output_dir": str(output),
                "file_count": len(manifest["files"]),
                "smoke": args.smoke,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
