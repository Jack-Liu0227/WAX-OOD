from __future__ import annotations

import argparse
from dataclasses import replace
from typing import Sequence

from scripts.acquisition_analysis import load_config, run_workflow
from scripts.acquisition_analysis.reporting import (
    write_acquisition_reports,
    write_secondary_acquisition_report,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description='Run label-safe offline acquisition experiments on LOCO manifests.'
    )
    parser.add_argument('--config', required=True, help='YAML or JSON experiment config')
    parser.add_argument(
        '--validate-only',
        action='store_true',
        help='validate the config without creating outputs',
    )
    parser.add_argument(
        '--no-resume',
        action='store_true',
        help='fail if the versioned output directory already exists',
    )
    parser.add_argument(
        '--fail-fast',
        action='store_true',
        help='stop on the first failed manifest or policy run',
    )
    parser.add_argument(
        '--secondary',
        action='store_true',
        help='write the geometry/oracle secondary report for a secondary-policy config',
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    if args.no_resume or args.fail_fast:
        runtime = replace(
            config.runtime,
            resume=False if args.no_resume else config.runtime.resume,
            fail_fast=True if args.fail_fast else config.runtime.fail_fast,
            max_workers=config.runtime.max_workers,
        )
        config = replace(config, runtime=runtime)
    if args.validate_only:
        print(f'valid acquisition config: {config.config_hash}')
        return 0
    output = run_workflow(config)
    try:
        if args.secondary:
            report = write_secondary_acquisition_report(output)
        else:
            report = write_acquisition_reports(output, expected_tasks=config.filters.task_ids or None)
    except Exception as error:
        if config.runtime.fail_fast:
            raise
        report = f'report_pending: {type(error).__name__}: {error}'
    print(f'acquisition outputs: {output}')
    print(f'acquisition report: {report}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
