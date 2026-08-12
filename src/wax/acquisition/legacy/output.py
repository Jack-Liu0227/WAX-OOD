from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Iterable

import pandas as pd


ACQUISITION_OUTPUT_SCHEMA_VERSION = 2


TABLE_SCHEMAS = {
    'acquisition_manifest': [
        'manifest_id',
        'task_id',
        'alloy',
        'target',
        'loco_cluster',
        'partition_seed',
        'randcv_seed',
        'source_manifest',
        'sample_id',
        'role',
        'source_split',
        'role_position',
    ],
    'acquisition_runs': [
        'run_id',
        'manifest_id',
        'task_id',
        'alloy',
        'target',
        'loco_cluster',
        'partition_seed',
        'acquisition_seed',
        'model_seed',
        'policy',
        'policy_role',
        'round',
        'budget_count',
        'budget_fraction',
        'pool_size_initial',
        'pool_size_remaining',
        'train_size',
        'wx_pool',
        'wx_evaluation_reference',
        'support_closure_reference',
        'local_knn_support_distance_reference',
        'wx_evaluation_dynamic',
        'local_knn_support_distance_dynamic',
        'relative_ood_mae',
        'ood_gap',
        'ood_gap_closure',
        'coupling_mass_error',
        'relevance_conservation_error',
        'preprocess_fit_ids_hash',
        'preprocess_fit_size',
        'reference_preprocess_fit_ids_hash',
        'reference_preprocess_fit_size',
        'active_feature_count',
        'model_params',
        'status',
    ],
    'selected_samples': [
        'run_id',
        'manifest_id',
        'task_id',
        'loco_cluster',
        'partition_seed',
        'acquisition_seed',
        'model_seed',
        'policy',
        'round',
        'budget_count',
        'selection_rank',
        'sample_id',
        'score',
        'score_definition',
        'wax_raw_relevance',
        'wax_share',
        'wax_intensity',
        'revealed_y',
    ],
    'policy_scores': [
        'run_id',
        'manifest_id',
        'task_id',
        'loco_cluster',
        'partition_seed',
        'acquisition_seed',
        'model_seed',
        'policy',
        'policy_role',
        'round',
        'budget_before',
        'candidate_id',
        'score',
        'score_definition',
        'wax_raw_relevance',
        'wax_share',
        'wax_intensity',
        'selected',
    ],
    'metric_summary': [
        'run_id',
        'manifest_id',
        'task_id',
        'alloy',
        'target',
        'loco_cluster',
        'partition_seed',
        'acquisition_seed',
        'model_seed',
        'policy',
        'policy_role',
        'round',
        'budget_count',
        'budget_fraction',
        'evaluation_split',
        'metric',
        'value',
        'n_samples',
        'native_unit',
    ],
    'failure_log': [
        'failure_id',
        'run_id',
        'manifest_id',
        'task_id',
        'loco_cluster',
        'policy',
        'round',
        'error_type',
        'message',
        'traceback',
        'retryable',
    ],
}

TABLE_KEYS = {
    'acquisition_manifest': ['manifest_id', 'sample_id'],
    'acquisition_runs': ['run_id', 'round'],
    'selected_samples': ['run_id', 'round', 'sample_id'],
    'policy_scores': ['run_id', 'round', 'candidate_id'],
    'metric_summary': ['run_id', 'round', 'evaluation_split', 'metric'],
    'failure_log': ['failure_id'],
}


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False),
        encoding='utf-8',
    )
    temporary.replace(path)


class ResultStore:
    def __init__(
        self,
        output_dir: str | Path,
        *,
        config_payload: dict[str, Any],
        config_hash: str,
        environment: dict[str, Any],
        resume: bool,
    ) -> None:
        self.output_dir = Path(output_dir)
        self._lock = threading.RLock()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir = self.output_dir / 'checkpoints'
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        config_path = self.output_dir / 'run_config.json'
        if config_path.is_file():
            existing = json.loads(config_path.read_text(encoding='utf-8'))
            if existing.get('config_hash') != config_hash:
                raise ValueError(
                    'output directory already contains a different acquisition config'
                )
            if not resume:
                raise FileExistsError(
                    'output directory already exists; enable resume or choose a new run_name'
                )
        else:
            atomic_json(
                config_path,
                {
                    'config_hash': config_hash,
                    'config': config_payload,
                },
            )
        atomic_json(self.output_dir / 'environment.json', environment)
        atomic_json(
            self.output_dir / 'schema.json',
            {
                'schema_version': ACQUISITION_OUTPUT_SCHEMA_VERSION,
                'tables': TABLE_SCHEMAS,
                'keys': TABLE_KEYS,
            },
        )
        for table, columns in TABLE_SCHEMAS.items():
            path = self.table_path(table)
            if not path.exists():
                self._write_frame(path, pd.DataFrame(columns=columns))
        self._key_sets: dict[str, set[tuple[str, ...]]] = {}
        for table, keys in TABLE_KEYS.items():
            path = self.table_path(table)
            existing = pd.read_csv(path, usecols=keys, dtype=str)
            self._key_sets[table] = {
                tuple(str(row[key]) for key in keys)
                for row in existing.to_dict(orient='records')
            }

    def table_path(self, table: str) -> Path:
        if table not in TABLE_SCHEMAS:
            raise KeyError(f'unknown acquisition output table: {table}')
        return self.output_dir / f'{table}.csv'

    @staticmethod
    def _write_frame(path: Path, frame: pd.DataFrame) -> None:
        temporary = path.with_suffix(path.suffix + '.tmp')
        frame.to_csv(temporary, index=False)
        temporary.replace(path)

    def upsert(self, table: str, rows: Iterable[dict[str, Any]]) -> None:
        with self._lock:
            records = list(rows)
            if not records:
                return
            columns = TABLE_SCHEMAS[table]
            incoming = pd.DataFrame.from_records(records)
            missing = [column for column in columns if column not in incoming.columns]
            if missing:
                raise ValueError(f'{table} rows are missing columns: {missing}')
            incoming = incoming.loc[:, columns]
            keys = TABLE_KEYS[table]
            known = self._key_sets[table]
            keep: list[bool] = []
            pending: set[tuple[str, ...]] = set()
            for row in incoming.to_dict(orient='records'):
                identity = tuple(str(row[key]) for key in keys)
                is_new = identity not in known and identity not in pending
                keep.append(is_new)
                if is_new:
                    pending.add(identity)
            incoming = incoming.loc[keep]
            if incoming.empty:
                return
            incoming.to_csv(
                self.table_path(table),
                mode='a',
                header=False,
                index=False,
            )
            known.update(pending)

    def checkpoint_path(self, run_id: str) -> Path:
        return self.checkpoint_dir / f'{run_id}.json'

    def load_checkpoint(self, run_id: str) -> dict[str, Any] | None:
        with self._lock:
            path = self.checkpoint_path(run_id)
            if not path.is_file():
                return None
            payload = json.loads(path.read_text(encoding='utf-8'))
            if payload.get('run_id') != run_id:
                raise ValueError(f'checkpoint run ID mismatch: {path}')
            return payload

    def save_checkpoint(self, run_id: str, payload: dict[str, Any]) -> None:
        with self._lock:
            atomic_json(self.checkpoint_path(run_id), {'run_id': run_id, **payload})
