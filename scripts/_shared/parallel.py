"""Shared parallel execution helpers and CLI worker defaults."""

from __future__ import annotations

import argparse
from collections.abc import Iterable
from typing import Any

from joblib import Parallel, parallel_config
from threadpoolctl import threadpool_limits

DEFAULT_JOBS = 10


def validate_jobs(jobs: int) -> int:
    """Validate a worker count and reject booleans or non-positive values."""
    if not isinstance(jobs, int) or isinstance(jobs, bool) or jobs < 1:
        raise ValueError("jobs must be a positive integer")
    return jobs


def add_jobs_argument(
    parser: argparse.ArgumentParser,
    *,
    default: int = DEFAULT_JOBS,
    help_text: str | None = None,
) -> None:
    """Register the standard ``--jobs`` worker flag on a CLI parser."""
    parser.add_argument(
        "--jobs",
        type=int,
        default=validate_jobs(default),
        help=help_text or f"Maximum parallel worker processes (default: {default})",
    )


def run_parallel(
    calls: Iterable[tuple[Any, tuple[Any, ...], dict[str, Any]]],
    *,
    jobs: int = DEFAULT_JOBS,
    return_as: str = "list",
    batch_size: int | str = "auto",
    backend: str = "loky",
) -> Any:
    """Execute ``joblib.delayed`` calls in parallel while preventing BLAS oversubscription.

    Falls back to in-process execution when ``jobs == 1`` or there is at most one item.
    """
    worker_count = validate_jobs(jobs)
    scheduled = list(calls)
    if not scheduled:
        return iter(()) if return_as in {"generator", "generator_unordered"} else []
    if worker_count == 1 or len(scheduled) == 1:
        if return_as in {"generator", "generator_unordered"}:
            def _sequential_iter():
                with threadpool_limits(limits=1):
                    for fn, args, kwargs in scheduled:
                        yield fn(*args, **kwargs)

            return _sequential_iter()
        with threadpool_limits(limits=1):
            return [fn(*args, **kwargs) for fn, args, kwargs in scheduled]
    with threadpool_limits(limits=1), parallel_config(backend=backend, inner_max_num_threads=1):
        return Parallel(
            n_jobs=min(worker_count, len(scheduled)),
            return_as=return_as,
            batch_size=batch_size,
        )(scheduled)
