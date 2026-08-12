"""Build the three-space pure-OOD severity map (Y-X plus historical Y-Z)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
for import_root in (PROJECT_ROOT, SRC_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from severity_map import (  # noqa: E402
    METHOD_ORDER,
    TASK_ORDER,
    SeverityMapConfig,
    WSettings,
    ZEmbeddingSettings,
    discover_splits,
    rebuild_zspace_models,
    run_severity_map,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits-root", type=Path, default=PROJECT_ROOT / "output" / "ood_splits")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "output" / "severity_map")
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=PROJECT_ROOT / "models" / "severity_map" / "zspace",
    )
    parser.add_argument("--tasks", nargs="+", choices=TASK_ORDER)
    parser.add_argument("--methods", nargs="+", choices=METHOD_ORDER)
    parser.add_argument("--p", type=float, default=1.0, help="Wx/Wy transport exponent")
    parser.add_argument("--q", type=float, default=2.0, help="Wx/Wy ground metric")
    parser.add_argument("--solver", choices=("exact", "sinkhorn"), default="exact")
    parser.add_argument("--reg", type=float)
    parser.add_argument("--scaler", choices=("standard", "robust", "minmax"), default="standard")
    parser.add_argument(
        "--fit-scope",
        choices=("train", "joint"),
        default="train",
        help="formal OOD output uses train-only fitting; joint is retained for compatibility",
    )
    parser.add_argument("--variance-floor-abs", type=float, default=0.0)
    parser.add_argument("--variance-floor-rel", type=float, default=1e-8)
    parser.add_argument(
        "--attribution-mode",
        choices=("coupling_conditioned", "gradient"),
        default="coupling_conditioned",
    )
    parser.add_argument("--max-dense-bytes", type=int, default=1 << 30)
    parser.add_argument("--max-iter", type=int, default=1_000_000)
    parser.add_argument("--top-pair-count", type=int, default=100)
    parser.add_argument(
        "--no-legacy-joint",
        action="store_true",
        help="do not write the historical joint-preprocessing profile",
    )
    parser.add_argument("--no-attributions", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--formats", nargs="+", choices=("png",), default=["png"])
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--force", action="store_true", help="ignore cached split distances")
    parser.add_argument(
        "--rebuild-zspace",
        action="store_true",
        help="force reconstruction of task-level scaler/PCA/t-SNE assets",
    )
    parser.add_argument(
        "--legacy-reference-dir",
        type=Path,
        help="BERT_ML experiment1_all_ml_models root used only for coordinate validation",
    )
    parser.add_argument("--legacy-tolerance", type=float, default=1e-5)
    parser.add_argument("--expected-python-version", default="3.10.18")
    parser.add_argument("--expected-sklearn-version", default="1.6.1")
    parser.add_argument(
        "--skip-version-check",
        action="store_true",
        help="load/rebuild even when dependency versions differ from the recorded environment",
    )
    parser.add_argument(
        "--models-only",
        action="store_true",
        help="build/load and validate Z-space assets without computing split distances",
    )
    parser.add_argument("--no-zspace", action="store_true", help="run the legacy Y-X-only workflow")
    parser.add_argument("--no-figures", action="store_true")
    by_task = parser.add_mutually_exclusive_group()
    by_task.add_argument("--by-task-figures", action="store_true", dest="by_task_figures")
    by_task.add_argument("--no-by-task-figures", action="store_false", dest="by_task_figures")
    parser.set_defaults(by_task_figures=False)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.solver == "sinkhorn" and args.reg is None:
        parser.error("--reg is required when --solver sinkhorn is selected")
    if args.models_only and args.no_zspace:
        parser.error("--models-only cannot be combined with --no-zspace")
    if args.attribution_mode == "coupling_conditioned" and (args.p != 1.0 or args.q != 2.0):
        parser.error("coupling_conditioned attribution requires --p 1 --q 2")

    zspace_settings = None
    if not args.no_zspace:
        zspace_settings = ZEmbeddingSettings(
            expected_python_version=args.expected_python_version,
            expected_sklearn_version=args.expected_sklearn_version,
            legacy_tolerance=args.legacy_tolerance,
        )

    if args.models_only:
        splits = discover_splits(
            args.splits_root,
            project_root=PROJECT_ROOT,
            tasks=args.tasks,
            methods=args.methods,
        )
        legacy_splits = [
            split
            for split in splits
            if split.representation_kind == "native"
            or split.trace_projection_path is None
            or not split.trace_projection_path.is_file()
        ]
        if legacy_splits:
            rebuild_zspace_models(
                legacy_splits,
                args.models_dir,
                settings=zspace_settings,
                force=args.rebuild_zspace,
                verify_versions=not args.skip_version_check,
                legacy_reference_root=args.legacy_reference_dir,
            )
        print(args.models_dir)
        return 0

    formal_settings = WSettings(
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
    )
    legacy_settings = None
    if not args.no_legacy_joint and args.fit_scope == "train":
        legacy_settings = WSettings(
            p=args.p,
            q=args.q,
            solver=args.solver,
            reg=args.reg,
            scaler=args.scaler,
            device=args.device,
            fit_scope="joint",
            y_fit_scope="joint",
            variance_floor_abs=0.0,
            variance_floor_rel=0.0,
            attribution_mode="gradient",
            max_dense_bytes=args.max_dense_bytes,
            max_iter=args.max_iter,
        )

    config = SeverityMapConfig(
        project_root=PROJECT_ROOT,
        splits_root=args.splits_root,
        output_dir=args.output_dir,
        settings=formal_settings,
        tasks=tuple(args.tasks) if args.tasks else None,
        methods=tuple(args.methods) if args.methods else None,
        formats=tuple(args.formats),
        dpi=args.dpi,
        force=args.force,
        figures=not args.no_figures,
        by_task_figures=args.by_task_figures,
        zspace_settings=zspace_settings,
        zspace_model_dir=args.models_dir,
        rebuild_zspace=args.rebuild_zspace,
        legacy_coordinate_root=args.legacy_reference_dir,
        verify_zspace_versions=not args.skip_version_check,
        legacy_joint_settings=legacy_settings,
        write_attributions=not args.no_attributions,
        top_pair_count=args.top_pair_count,
    )
    output_dir = run_severity_map(config)
    print(output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
