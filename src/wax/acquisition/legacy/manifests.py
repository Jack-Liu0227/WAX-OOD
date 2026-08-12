from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any

import pandas as pd

from scripts.ood_wax_analysis.predictions import normalize_sample_id
from scripts.ood_wax_analysis.splits import SplitJob, load_split_frames
from scripts.ood_wax_analysis.task_scope import job_task_id

from .config import PartitionConfig


def _rank(seed: int, purpose: str, sample_id: str) -> str:
    value = f'{purpose}|{seed}|{sample_id}'.encode('utf-8')
    return hashlib.sha256(value).hexdigest()


def _ordered_ids(ids: list[str], seed: int, purpose: str) -> list[str]:
    return sorted(ids, key=lambda value: (_rank(seed, purpose, value), value))


def _normalize_frame(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    if 'ID' not in frame.columns:
        raise ValueError(f'{label} split has no ID column')
    output = frame.copy()
    output['ID'] = output['ID'].map(normalize_sample_id)
    if output['ID'].duplicated().any():
        duplicates = output.loc[output['ID'].duplicated(), 'ID'].tolist()
        raise ValueError(f'{label} split contains duplicate IDs: {duplicates[:5]}')
    return output.set_index('ID', drop=False)


def _held_out_cluster(job: SplitJob) -> int:
    payload = json.loads(job.manifest_path.read_text(encoding='utf-8'))
    for entry in payload.get('folds', []):
        if int(entry.get('fold_index', -1)) == int(job.fold_index):
            return int(entry.get('held_out_cluster_id', job.fold_index))
    if job.fold_index is None:
        raise ValueError('acquisition requires a multi-fold LOCO manifest')
    return int(job.fold_index)


@dataclass(frozen=True, slots=True)
class AcquisitionManifest:
    manifest_id: str
    task_id: str
    alloy: str
    target: str
    loco_cluster: int
    partition_seed: int
    randcv_seed: int
    feature_columns: tuple[str, ...]
    t0_ids: tuple[str, ...]
    pool_ids: tuple[str, ...]
    evaluation_ids: tuple[str, ...]
    randcv_ids: tuple[str, ...]
    source_manifest: str

    def assert_disjoint(self) -> None:
        groups = {
            't0': set(self.t0_ids),
            'pool': set(self.pool_ids),
            'evaluation': set(self.evaluation_ids),
            'randcv': set(self.randcv_ids),
        }
        for left_name, left_ids in groups.items():
            for right_name, right_ids in groups.items():
                if left_name >= right_name:
                    continue
                overlap = left_ids.intersection(right_ids)
                if overlap:
                    raise ValueError(
                        f'acquisition manifest roles overlap: {left_name}/{right_name} '
                        f'{sorted(overlap)[:5]}'
                    )

    def records(self) -> list[dict[str, Any]]:
        common = {
            'manifest_id': self.manifest_id,
            'task_id': self.task_id,
            'alloy': self.alloy,
            'target': self.target,
            'loco_cluster': self.loco_cluster,
            'partition_seed': self.partition_seed,
            'randcv_seed': self.randcv_seed,
            'source_manifest': self.source_manifest,
        }
        records: list[dict[str, Any]] = []
        source_by_role = {
            't0': 'loco_train',
            'acquisition_pool': 'loco_heldout',
            'evaluation': 'loco_heldout',
            'randcv_test': 'loco_train',
        }
        ids_by_role = {
            't0': self.t0_ids,
            'acquisition_pool': self.pool_ids,
            'evaluation': self.evaluation_ids,
            'randcv_test': self.randcv_ids,
        }
        for role, ids in ids_by_role.items():
            for position, sample_id in enumerate(ids):
                records.append(
                    {
                        **common,
                        'sample_id': sample_id,
                        'role': role,
                        'source_split': source_by_role[role],
                        'role_position': position,
                    }
                )
        return records


@dataclass(slots=True)
class ManifestBundle:
    manifest: AcquisitionManifest
    t0: pd.DataFrame
    pool: pd.DataFrame
    evaluation: pd.DataFrame
    randcv: pd.DataFrame

    def __post_init__(self) -> None:
        self.manifest.assert_disjoint()
        expected = {
            't0': set(self.manifest.t0_ids),
            'pool': set(self.manifest.pool_ids),
            'evaluation': set(self.manifest.evaluation_ids),
            'randcv': set(self.manifest.randcv_ids),
        }
        actual = {
            't0': set(self.t0.index),
            'pool': set(self.pool.index),
            'evaluation': set(self.evaluation.index),
            'randcv': set(self.randcv.index),
        }
        if expected != actual:
            raise ValueError('manifest IDs do not match the materialized role frames')

    def public_features(self, frame: pd.DataFrame) -> pd.DataFrame:
        missing = [
            feature
            for feature in self.manifest.feature_columns
            if feature not in frame.columns
        ]
        if missing:
            raise KeyError(f'missing acquisition features: {missing}')
        output = frame.loc[:, self.manifest.feature_columns].apply(
            pd.to_numeric,
            errors='coerce',
        )
        if self.manifest.target in output.columns:
            raise RuntimeError('candidate feature view unexpectedly contains the target')
        return output


def build_manifest_bundle(
    job: SplitJob,
    partition: PartitionConfig,
    partition_seed: int,
) -> ManifestBundle:
    if job.strategy != 'loco':
        raise ValueError(f'acquisition requires LOCO jobs, got {job.strategy}')
    train_raw, heldout_raw = load_split_frames(job)
    train = _normalize_frame(train_raw, 'LOCO train')
    heldout = _normalize_frame(heldout_raw, 'LOCO heldout')
    if set(train.index).intersection(heldout.index):
        raise ValueError('source LOCO train and heldout IDs overlap')
    if len(train) < 2:
        raise ValueError('LOCO train must contain at least two rows for fixed RandCV')
    if len(heldout) < 2:
        raise ValueError('LOCO heldout cluster must contain at least two rows for A/E')

    rand_count = int(math.ceil(len(train) * partition.randcv_fraction))
    rand_count = max(1, min(len(train) - 1, rand_count))
    ordered_train = _ordered_ids(
        train.index.tolist(),
        partition.randcv_seed,
        f'{job.key}|randcv',
    )
    rand_ids = tuple(ordered_train[:rand_count])
    rand_set = set(rand_ids)
    t0_ids = tuple(sample_id for sample_id in train.index if sample_id not in rand_set)

    pool_count = int(math.ceil(len(heldout) * partition.pool_fraction))
    pool_count = max(1, min(len(heldout) - 1, pool_count))
    ordered_heldout = _ordered_ids(
        heldout.index.tolist(),
        int(partition_seed),
        f'{job.key}|pool',
    )
    pool_ids = tuple(ordered_heldout[:pool_count])
    pool_set = set(pool_ids)
    evaluation_ids = tuple(
        sample_id for sample_id in heldout.index if sample_id not in pool_set
    )

    identity = {
        'schema_version': 1,
        'job_key': job.key,
        'train_identity': job.train_identity,
        'test_identity': job.test_identity,
        'partition_seed': int(partition_seed),
        'randcv_seed': partition.randcv_seed,
        'pool_fraction': partition.pool_fraction,
        'randcv_fraction': partition.randcv_fraction,
        't0_ids': list(t0_ids),
        'pool_ids': list(pool_ids),
        'evaluation_ids': list(evaluation_ids),
        'randcv_ids': list(rand_ids),
    }
    serialized = json.dumps(identity, sort_keys=True, separators=(',', ':'))
    manifest_id = hashlib.sha256(serialized.encode('utf-8')).hexdigest()
    manifest = AcquisitionManifest(
        manifest_id=manifest_id,
        task_id=job_task_id(job),
        alloy=job.alloy,
        target=job.target,
        loco_cluster=_held_out_cluster(job),
        partition_seed=int(partition_seed),
        randcv_seed=partition.randcv_seed,
        feature_columns=job.feature_columns,
        t0_ids=t0_ids,
        pool_ids=pool_ids,
        evaluation_ids=evaluation_ids,
        randcv_ids=rand_ids,
        source_manifest=str(job.manifest_path),
    )
    return ManifestBundle(
        manifest=manifest,
        t0=train.loc[list(t0_ids)].copy(),
        pool=heldout.loc[list(pool_ids)].copy(),
        evaluation=heldout.loc[list(evaluation_ids)].copy(),
        randcv=train.loc[list(rand_ids)].copy(),
    )
