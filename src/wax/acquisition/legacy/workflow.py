from __future__ import annotations

import hashlib
import importlib.metadata
import platform
import subprocess
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from scripts.ood_wax_analysis.splits import discover_split_jobs
from scripts.ood_wax_analysis.task_scope import job_task_id

from .config import ExperimentConfig
from .manifests import build_manifest_bundle
from .output import ResultStore, atomic_json
from .runner import _run_id, run_policy


def _git_value(project_root: Path, arguments: list[str]) -> str | None:
    completed = subprocess.run(
        ['git', *arguments],
        cwd=project_root,
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        return None
    return completed.stdout.strip()


def _split_manifest_digest(splits_root: Path) -> tuple[str, int]:
    """Hash split-manifest contents and relative names without reading bulk split data."""
    digest = hashlib.sha256()
    paths = sorted(splits_root.rglob('split_manifest.json'))
    root = splits_root.resolve()
    for path in paths:
        relative = path.resolve().relative_to(root).as_posix()
        digest.update(relative.encode('utf-8'))
        digest.update(b'\0')
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest(), len(paths)


def environment_manifest(config: ExperimentConfig) -> dict[str, Any]:
    packages = {}
    for name in (
        'alloy-wax',
        'numpy',
        'pandas',
        'scikit-learn',
        'scipy',
        'POT',
        'torch',
        'PyYAML',
    ):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    status = _git_value(config.project_root, ['status', '--short'])
    split_manifest_sha256, split_manifest_count = _split_manifest_digest(config.splits_root)
    return {
        'schema_version': 1,
        'created_at': datetime.now(timezone.utc).isoformat(),
        'python': sys.version,
        'platform': platform.platform(),
        'packages': packages,
        'git_head': _git_value(config.project_root, ['rev-parse', 'HEAD']),
        'git_dirty': bool(status),
        'git_status': status,
        'project_root': str(config.project_root),
        'splits_root': str(config.splits_root),
        'split_manifest_sha256': split_manifest_sha256,
        'split_manifest_count': split_manifest_count,
    }


def _failure_id(*values: object) -> str:
    serialized = '|'.join(str(value) for value in values).encode('utf-8')
    return hashlib.sha256(serialized).hexdigest()


def _failure_row(
    *,
    run_id: str,
    manifest_id: str,
    task_id: str,
    loco_cluster: int,
    policy: str,
    round_index: int,
    error: BaseException,
) -> dict[str, Any]:
    trace = traceback.format_exc()
    return {
        'failure_id': _failure_id(
            run_id,
            round_index,
            type(error).__name__,
            str(error),
        ),
        'run_id': run_id,
        'manifest_id': manifest_id,
        'task_id': task_id,
        'loco_cluster': loco_cluster,
        'policy': policy,
        'round': round_index,
        'error_type': type(error).__name__,
        'message': str(error),
        'traceback': trace,
        'retryable': True,
    }


def run_workflow(config: ExperimentConfig) -> Path:
    if not config.splits_root.is_dir():
        raise FileNotFoundError(f'split root does not exist: {config.splits_root}')
    store = ResultStore(
        config.output_dir,
        config_payload=config.as_dict(),
        config_hash=config.config_hash,
        environment=environment_manifest(config),
        resume=config.runtime.resume,
    )
    jobs = discover_split_jobs(
        config.splits_root,
        project_root=config.project_root,
        modes=['pure_ood'],
        alloys=config.filters.alloys or None,
        targets=config.filters.targets or None,
        strategies=['loco'],
        folds=config.filters.folds or None,
    )
    if config.filters.task_ids:
        selected = []
        for job in jobs:
            try:
                task_id = job_task_id(job)
            except ValueError:
                continue
            if task_id in set(config.filters.task_ids):
                selected.append(job)
        jobs = selected
    if not jobs:
        raise ValueError('no acquisition jobs matched the explicit task filter')
    summary = {
        'started_at': datetime.now(timezone.utc).isoformat(),
        'job_count': len(jobs),
        'manifest_count': 0,
        'run_count': 0,
        'complete_count': 0,
        'skipped_count': 0,
        'failure_count': 0,
    }
    for job in jobs:
        for partition_seed in config.partition.partition_seeds:
            try:
                bundle = build_manifest_bundle(
                    job,
                    config.partition,
                    partition_seed,
                )
                store.upsert(
                    'acquisition_manifest',
                    bundle.manifest.records(),
                )
                summary['manifest_count'] += 1
            except Exception as error:
                summary['failure_count'] += 1
                store.upsert(
                    'failure_log',
                    [
                        _failure_row(
                            run_id='manifest',
                            manifest_id='',
                            task_id=job.key,
                            loco_cluster=job.fold_index or 0,
                            policy='manifest',
                            round_index=0,
                            error=error,
                        )
                    ],
                )
                if config.runtime.fail_fast:
                    raise
                continue

            combinations = []
            for model_seed in config.seeds.model:
                for policy_name in config.policies:
                    acquisition_seeds = (
                        config.seeds.random_acquisition
                        if policy_name == 'random'
                        else config.seeds.acquisition
                    )
                    for acquisition_seed in acquisition_seeds:
                        combinations.append((policy_name, acquisition_seed, model_seed))
            summary['run_count'] += len(combinations)
            with ThreadPoolExecutor(max_workers=config.runtime.max_workers) as executor:
                futures = {
                    executor.submit(
                        run_policy,
                        bundle,
                        config,
                        store,
                        policy_name=policy_name,
                        acquisition_seed=acquisition_seed,
                        model_seed=model_seed,
                    ): (policy_name, acquisition_seed, model_seed)
                    for policy_name, acquisition_seed, model_seed in combinations
                }
                for future in as_completed(futures):
                    policy_name, acquisition_seed, model_seed = futures[future]
                    run_id = _run_id(
                        bundle,
                        config,
                        policy_name,
                        acquisition_seed,
                        model_seed,
                    )
                    try:
                        _, status = future.result()
                        if status == 'skipped_complete':
                            summary['skipped_count'] += 1
                        else:
                            summary['complete_count'] += 1
                    except Exception as error:
                        summary['failure_count'] += 1
                        checkpoint = store.load_checkpoint(run_id)
                        store.upsert(
                            'failure_log',
                            [
                                _failure_row(
                                    run_id=run_id,
                                    manifest_id=bundle.manifest.manifest_id,
                                    task_id=bundle.manifest.task_id,
                                    loco_cluster=bundle.manifest.loco_cluster,
                                    policy=policy_name,
                                    round_index=(
                                        int(checkpoint.get('round', 0))
                                        if checkpoint
                                        else 0
                                    ),
                                    error=error,
                                )
                            ],
                        )
                        if config.runtime.fail_fast:
                            for pending in futures:
                                pending.cancel()
                            raise
    summary['completed_at'] = datetime.now(timezone.utc).isoformat()
    summary['config_hash'] = config.config_hash
    atomic_json(config.output_dir / 'workflow_summary.json', summary)
    return config.output_dir
