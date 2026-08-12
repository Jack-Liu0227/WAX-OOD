"""Build train-reference Y-X and Y-Z pure-OOD severity maps."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
for import_root in (PROJECT_ROOT, SRC_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from severity_map import METHOD_ORDER, TASK_ORDER, ZEmbeddingSettings  # noqa: E402
from severity_map.distances import WSettings  # noqa: E402
from severity_map.workflow import SeverityMapConfig, run_severity_map  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits-root", type=Path, default=PROJECT_ROOT / "output" / "ood_splits")
    parser.add_argument(
        "--output-dir", type=Path, default=PROJECT_ROOT / "output" / "yx_severity_map"
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=PROJECT_ROOT / "models" / "severity_map" / "zspace",
        help="optional Z-space model directory when --with-zspace is enabled",
    )
    parser.add_argument("--tasks", nargs="+", choices=TASK_ORDER)
    parser.add_argument("--methods", nargs="+", choices=METHOD_ORDER)
    parser.add_argument("--p", type=float, default=1.0)
    parser.add_argument("--q", type=float, default=2.0)
    parser.add_argument("--solver", choices=("exact", "sinkhorn"), default="exact")
    parser.add_argument("--reg", type=float)
    parser.add_argument("--scaler", choices=("standard", "robust", "minmax"), default="standard")
    parser.add_argument("--fit-scope", choices=("train", "joint"), default="train")
    parser.add_argument("--variance-floor-abs", type=float, default=0.0)
    parser.add_argument("--variance-floor-rel", type=float, default=1e-8)
    parser.add_argument(
        "--attribution-mode",
        choices=("coupling_conditioned", "gradient"),
        default="coupling_conditioned",
    )
    parser.add_argument("--max-dense-bytes", type=int, default=1 << 30)
    parser.add_argument("--max-iter", type=int, default=1_000_000)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--formats", nargs="+", choices=("png",), default=["png"])
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--force", action="store_true", help="ignore cached distances")
    parser.add_argument("--no-figures", action="store_true")
    by_task = parser.add_mutually_exclusive_group()
    by_task.add_argument("--by-task-figures", action="store_true", dest="by_task_figures")
    by_task.add_argument("--no-by-task-figures", action="store_false", dest="by_task_figures")
    parser.set_defaults(by_task_figures=False)
    zspace = parser.add_mutually_exclusive_group()
    zspace.add_argument("--with-zspace", action="store_true", dest="with_zspace")
    zspace.add_argument("--no-zspace", action="store_false", dest="with_zspace")
    parser.set_defaults(with_zspace=True)
    parser.add_argument("--rebuild-zspace", action="store_true")
    parser.add_argument("--legacy-reference-dir", type=Path)
    parser.add_argument("--legacy-tolerance", type=float, default=1e-5)
    parser.add_argument("--expected-python-version", default="3.10.18")
    parser.add_argument("--expected-sklearn-version", default="1.6.1")
    parser.add_argument("--skip-version-check", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.solver == "sinkhorn" and args.reg is None:
        parser.error("--reg is required when --solver sinkhorn is selected")
    if args.attribution_mode == "coupling_conditioned" and (args.p != 1.0 or args.q != 2.0):
        parser.error("coupling_conditioned attribution requires --p 1 --q 2")

    config = SeverityMapConfig(
        project_root=PROJECT_ROOT,
        splits_root=args.splits_root,
        output_dir=args.output_dir,
        settings=WSettings(
            p=args.p,
            q=args.q,
            solver=args.solver,
            reg=args.reg,
            scaler=args.scaler,
            device=args.device,
            fit_scope=args.fit_scope,
            y_fit_scope="train" if args.fit_scope == "train" else "joint",
            variance_floor_abs=args.variance_floor_abs,
            variance_floor_rel=args.variance_floor_rel,
            attribution_mode=args.attribution_mode,
            max_dense_bytes=args.max_dense_bytes,
            max_iter=args.max_iter,
        ),
        tasks=tuple(args.tasks) if args.tasks else None,
        methods=tuple(args.methods) if args.methods else None,
        formats=tuple(args.formats),
        dpi=args.dpi,
        force=args.force,
        figures=not args.no_figures,
        by_task_figures=args.by_task_figures,
        zspace_settings=(
            ZEmbeddingSettings(
                expected_python_version=args.expected_python_version,
                expected_sklearn_version=args.expected_sklearn_version,
                legacy_tolerance=args.legacy_tolerance,
            )
            if args.with_zspace
            else None
        ),
        zspace_model_dir=args.models_dir,
        rebuild_zspace=args.rebuild_zspace,
        legacy_coordinate_root=args.legacy_reference_dir,
        verify_zspace_versions=not args.skip_version_check,
    )
    output_dir = run_severity_map(config)
    print(output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
