from __future__ import annotations

import argparse
from dataclasses import replace
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
for import_root in (PROJECT_ROOT, SRC_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from scripts.ood_wax_analysis.predictions import SUPPORTED_MODELS  # noqa: E402
from scripts.ood_wax_analysis.wax_compute import WaxSettings  # noqa: E402
from scripts.ood_wax_analysis.workflow import (  # noqa: E402
    WorkflowConfig,
    run_workflow,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Analyze OOD feature shifts, WaX relevance, and model relative error."
    )
    parser.add_argument("--splits-root", type=Path, default=PROJECT_ROOT / "output" / "ood_splits")
    parser.add_argument("--ood-root", type=Path, default=PROJECT_ROOT / "OOD")
    parser.add_argument(
        "--output-dir", type=Path, default=PROJECT_ROOT / "output" / "ood_wax_error"
    )
    parser.add_argument("--models", nargs="+", choices=SUPPORTED_MODELS)
    parser.add_argument("--modes", nargs="+", choices=("pure_ood", "hybrid_ood"))
    parser.add_argument("--alloys", nargs="+")
    parser.add_argument("--targets", nargs="+")
    parser.add_argument("--strategies", nargs="+")
    parser.add_argument("--folds", nargs="+", type=int)
    parser.add_argument("--p", type=float, default=1.0)
    parser.add_argument("--q", type=float, default=2.0)
    parser.add_argument("--alpha", type=float)
    parser.add_argument("--beta", type=float)
    parser.add_argument("--solver", choices=("exact", "sinkhorn"), default="exact")
    parser.add_argument("--reg", type=float)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--scaler", choices=("standard", "robust", "minmax", "none"), default="standard"
    )
    parser.add_argument("--missing", choices=("median", "raise"), default="median")
    parser.add_argument("--fit-scope", choices=("train", "joint"), default="train")
    parser.add_argument("--variance-floor-abs", type=float, default=0.0)
    parser.add_argument("--variance-floor-rel", type=float, default=1e-8)
    parser.add_argument(
        "--attribution-mode",
        choices=("coupling_conditioned", "gradient"),
        default="coupling_conditioned",
    )
    parser.add_argument(
        "--attribution-modes",
        nargs="+",
        choices=("coupling_conditioned", "gradient"),
        help="Run multiple attribution methods sequentially with distinct analysis identities.",
    )
    parser.add_argument("--max-dense-bytes", type=int, default=1 << 30)
    parser.add_argument("--max-iter", type=int, default=1_000_000)
    parser.add_argument("--bootstrap", type=int, default=2_000)
    parser.add_argument("--min-inference-n", type=int, default=20)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--output-backend", choices=("files", "duckdb"), default="files")
    parser.add_argument("--database", type=Path)
    parser.add_argument("--analysis-id")
    parser.add_argument("--task-scope", type=Path)
    parser.add_argument("--no-static-plots", action="store_true")
    parser.add_argument("--replace-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    requested_modes = tuple(
        dict.fromkeys(args.attribution_modes or (args.attribution_mode,))
    )
    if args.solver == "sinkhorn" and args.reg is None:
        parser.error("--reg is required when --solver sinkhorn is selected")
    if args.bootstrap <= 0:
        parser.error("--bootstrap must be positive")
    if args.min_inference_n < 3:
        parser.error("--min-inference-n must be at least 3")
    if args.output_backend == "duckdb" and args.database is None:
        parser.error("--database is required with --output-backend duckdb")
    try:
        settings = WaxSettings(
            p=args.p,
            q=args.q,
            alpha=args.alpha,
            beta=args.beta,
            solver=args.solver,
            reg=args.reg,
            device=args.device,
            scaler=args.scaler,
            missing=args.missing,
            fit_scope=args.fit_scope,
            variance_floor_abs=args.variance_floor_abs,
            variance_floor_rel=args.variance_floor_rel,
            attribution_mode=requested_modes[0],
            max_dense_bytes=args.max_dense_bytes,
            max_iter=args.max_iter,
        )
    except ValueError as exc:
        parser.error(str(exc))
    analysis_id = args.analysis_id
    modes = requested_modes
    base_config = WorkflowConfig(
        project_root=PROJECT_ROOT,
        splits_root=args.splits_root,
        ood_root=args.ood_root,
        output_dir=args.output_dir,
        settings=settings,
        models=None if args.models is None else tuple(args.models),
        modes=None if args.modes is None else tuple(args.modes),
        alloys=None if args.alloys is None else tuple(args.alloys),
        targets=None if args.targets is None else tuple(args.targets),
        strategies=None if args.strategies is None else tuple(args.strategies),
        folds=None if args.folds is None else tuple(args.folds),
        bootstrap=args.bootstrap,
        min_inference_n=args.min_inference_n,
        random_state=args.random_state,
        force=args.force,
        strict=args.strict,
        dry_run=args.dry_run,
        output_backend=args.output_backend,
        database=args.database,
        analysis_id=analysis_id,
        task_scope=args.task_scope,
        static_plots=not args.no_static_plots,
        replace_run=args.replace_run,
    )
    try:
        outputs = []
        for attribution_mode in modes:
            method_settings = replace(settings, attribution_mode=attribution_mode)
            method_analysis_id = analysis_id
            if args.output_backend == "duckdb":
                prefix = analysis_id or "local_support_v3"
                method_analysis_id = (
                    prefix if len(modes) == 1 else f"{prefix}_{attribution_mode}"
                )
            config = replace(
                base_config,
                settings=method_settings,
                analysis_id=method_analysis_id,
                replace_run=args.replace_run,
            )
            outputs.append(run_workflow(config))
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    for output in outputs:
        print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
