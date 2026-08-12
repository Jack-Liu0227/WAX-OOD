from __future__ import annotations

import hashlib
import json
import math
import threading
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from .config import ExperimentConfig
from .evaluation import evaluate_round
from .manifests import ManifestBundle
from .output import ResultStore
from .policies import POLICY_ROLE, OracleLabelVault, create_policy
from .statistics import upsert_aulc
from .state import (
    RoundPreprocessor,
    TrainState,
    compute_wax_diagnostics,
    empty_wax_diagnostics,
    fit_model,
    wax_distance,
)


_SUPPORT_CACHE: dict[tuple[object, ...], dict[str, float]] = {}
_SUPPORT_CACHE_LOCK = threading.RLock()


@dataclass(slots=True)
class PreparedRound:
    state: TrainState
    train_frame: pd.DataFrame
    evaluation_x: pd.DataFrame
    evaluation_y: np.ndarray
    randcv_x: pd.DataFrame
    randcv_y: np.ndarray


@dataclass(slots=True)
class ReferenceGeometry:
    preprocessor: RoundPreprocessor
    evaluation_x: pd.DataFrame
    fit_ids_hash: str
    fit_size: int


def budget_targets(
    task_id: str,
    pool_size: int,
    config: ExperimentConfig,
) -> tuple[int, ...]:
    fixed = config.budgets.fixed_counts.get(task_id)
    if fixed is not None:
        values = {min(pool_size, int(value)) for value in fixed}
    else:
        values = {
            min(
                pool_size,
                0 if fraction == 0.0 else int(math.ceil(pool_size * fraction)),
            )
            for fraction in config.budgets.fractions
        }
    values.add(0)
    return tuple(sorted(values))


def acquisition_steps(
    targets: tuple[int, ...],
    batch_size: int,
    selection_mode: str = 'anchors',
) -> tuple[int, ...]:
    if selection_mode == 'anchors':
        return targets
    if selection_mode != 'sequential':
        raise ValueError('selection_mode must be anchors or sequential')
    steps = [0]
    current = 0
    for target in targets:
        while current < target:
            current = min(target, current + batch_size)
            steps.append(current)
    return tuple(steps)


def _target(frame: pd.DataFrame, column: str, label: str) -> np.ndarray:
    if column not in frame.columns:
        raise KeyError(f'{label} is missing target column {column}')
    values = pd.to_numeric(frame[column], errors='coerce').to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f'{label} target values must be finite')
    return values


def _run_id(
    bundle: ManifestBundle,
    config: ExperimentConfig,
    policy_name: str,
    acquisition_seed: int,
    model_seed: int,
) -> str:
    payload = {
        'schema_version': 1,
        'manifest_id': bundle.manifest.manifest_id,
        'config_hash': config.config_hash,
        'policy': policy_name,
        'acquisition_seed': int(acquisition_seed),
        'model_seed': int(model_seed),
    }
    serialized = json.dumps(payload, sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(serialized.encode('utf-8')).hexdigest()


def prepare_round(
    bundle: ManifestBundle,
    selected_ids: list[str],
    remaining_ids: list[str],
    config: ExperimentConfig,
    *,
    acquisition_seed: int,
    model_seed: int,
    round_index: int,
    compute_candidate_wax: bool = True,
) -> PreparedRound:
    if len(selected_ids) != len(set(selected_ids)):
        raise ValueError('selected IDs must be unique')
    if set(selected_ids).intersection(remaining_ids):
        raise ValueError('selected and remaining acquisition IDs overlap')
    pool_ids = set(bundle.manifest.pool_ids)
    if not set(selected_ids).issubset(pool_ids) or not set(remaining_ids).issubset(pool_ids):
        raise ValueError('acquisition state contains IDs outside the fixed pool')
    if set(bundle.manifest.evaluation_ids).intersection(selected_ids):
        raise ValueError('untouched evaluation IDs cannot enter training')

    selected_frame = bundle.pool.loc[selected_ids] if selected_ids else bundle.pool.iloc[:0]
    train_frame = pd.concat([bundle.t0, selected_frame], axis=0)
    train_public = bundle.public_features(train_frame)
    candidate_public = bundle.public_features(bundle.pool.loc[remaining_ids])
    evaluation_public = bundle.public_features(bundle.evaluation)
    randcv_public = bundle.public_features(bundle.randcv)
    target_name = bundle.manifest.target
    if target_name in candidate_public.columns:
        raise RuntimeError('candidate targets leaked into the policy feature view')

    preprocessor = RoundPreprocessor(config.preprocessing).fit(train_public)
    train_x = preprocessor.transform(train_public)
    candidate_x = preprocessor.transform(candidate_public)
    evaluation_x = preprocessor.transform(evaluation_public)
    randcv_x = preprocessor.transform(randcv_public)
    train_y = _target(train_frame, target_name, 'training data')
    model = fit_model(train_x, train_y, config.model, model_seed)
    wax = (
        compute_wax_diagnostics(train_x, candidate_x, config.wax)
        if compute_candidate_wax
        else empty_wax_diagnostics()
    )
    state = TrainState(
        train_ids=tuple(str(value) for value in train_frame.index),
        train_x=train_x,
        train_y=train_y,
        candidate_x=candidate_x,
        model=model,
        wax=wax,
        acquisition_seed=int(acquisition_seed),
        model_seed=int(model_seed),
        round_index=int(round_index),
        preprocess_metadata=preprocessor.metadata,
    )
    return PreparedRound(
        state=state,
        train_frame=train_frame,
        evaluation_x=evaluation_x,
        evaluation_y=_target(bundle.evaluation, target_name, 'evaluation data'),
        randcv_x=randcv_x,
        randcv_y=_target(bundle.randcv, target_name, 'RandCV test'),
    )


def prepare_reference_geometry(
    bundle: ManifestBundle,
    config: ExperimentConfig,
) -> ReferenceGeometry:
    t0_public = bundle.public_features(bundle.t0)
    evaluation_public = bundle.public_features(bundle.evaluation)
    preprocessor = RoundPreprocessor(config.preprocessing).fit(t0_public)
    return ReferenceGeometry(
        preprocessor=preprocessor,
        evaluation_x=preprocessor.transform(evaluation_public),
        fit_ids_hash=str(preprocessor.metadata['fit_ids_hash']),
        fit_size=int(preprocessor.metadata['fit_size']),
    )


def _local_support(evaluation_x: pd.DataFrame, train_x: pd.DataFrame) -> float:
    neighbor_count = min(5, len(train_x))
    distances = cdist(
        evaluation_x.to_numpy(dtype=float),
        train_x.to_numpy(dtype=float),
    )
    nearest = np.partition(distances, neighbor_count - 1, axis=1)[:, :neighbor_count]
    return float(np.mean(nearest))


def _support_metrics(
    bundle: ManifestBundle,
    prepared: PreparedRound,
    reference: ReferenceGeometry,
    config: ExperimentConfig,
) -> dict[str, float]:
    train_ids = tuple(str(value) for value in prepared.train_frame.index)
    key = (
        bundle.manifest.manifest_id,
        train_ids,
        reference.fit_ids_hash,
        config.wax.solver,
        config.wax.reg,
        config.wax.tol,
        config.wax.max_iter,
    )
    with _SUPPORT_CACHE_LOCK:
        cached = _SUPPORT_CACHE.get(key)
    if cached is not None:
        return cached
    reference_train_x = reference.preprocessor.transform(
        bundle.public_features(prepared.train_frame)
    )
    metrics = {
        'wx_evaluation_reference': wax_distance(
            reference_train_x,
            reference.evaluation_x,
            config.wax,
        ),
        'local_knn_support_distance_reference': _local_support(
            reference.evaluation_x,
            reference_train_x,
        ),
        'wx_evaluation_dynamic': float('nan'),
        'local_knn_support_distance_dynamic': _local_support(
            prepared.evaluation_x,
            prepared.state.train_x,
        ),
    }
    with _SUPPORT_CACHE_LOCK:
        return _SUPPORT_CACHE.setdefault(key, metrics)


def _common(
    bundle: ManifestBundle,
    run_id: str,
    policy_name: str,
    policy_role: str,
    acquisition_seed: int,
    model_seed: int,
) -> dict[str, Any]:
    manifest = bundle.manifest
    return {
        'run_id': run_id,
        'manifest_id': manifest.manifest_id,
        'task_id': manifest.task_id,
        'alloy': manifest.alloy,
        'target': manifest.target,
        'loco_cluster': manifest.loco_cluster,
        'partition_seed': manifest.partition_seed,
        'acquisition_seed': int(acquisition_seed),
        'model_seed': int(model_seed),
        'policy': policy_name,
        'policy_role': policy_role,
    }


def _score_metadata(
    policy_name: str,
    state: TrainState,
    sample_id: str,
) -> dict[str, Any]:
    if policy_name != 'wax_contribution':
        return {
            'score_definition': policy_name,
            'wax_raw_relevance': float('nan'),
            'wax_share': float('nan'),
            'wax_intensity': float('nan'),
        }
    position = state.candidate_x.index.get_loc(sample_id)
    distance = float(state.wax.distance)
    relevance = float(state.wax.target_relevance[position])
    share = relevance / distance if distance > 0.0 else 0.0
    intensity = len(state.candidate_x) * share
    return {
        'score_definition': 'm*R_l/W_x',
        'wax_raw_relevance': relevance,
        'wax_share': share,
        'wax_intensity': intensity,
    }


def _evaluate_and_store(
    bundle: ManifestBundle,
    prepared: PreparedRound,
    config: ExperimentConfig,
    store: ResultStore,
    reference: ReferenceGeometry,
    *,
    run_id: str,
    policy_name: str,
    policy_role: str,
    acquisition_seed: int,
    model_seed: int,
    round_index: int,
    budget_count: int,
    baselines: dict[str, float | None],
    final_round: bool,
) -> dict[str, float]:
    initial_train_y = _target(bundle.t0, bundle.manifest.target, 'initial training data')
    support_metrics = _support_metrics(bundle, prepared, reference, config)
    metric_rows, diagnostics = evaluate_round(
        prepared.state,
        prepared.evaluation_x,
        prepared.evaluation_y,
        prepared.randcv_x,
        prepared.randcv_y,
        support_metrics,
        initial_train_y=initial_train_y,
        baseline_wx_reference=baselines.get('baseline_wx_reference'),
        baseline_evaluation_mae=baselines.get('baseline_evaluation_mae'),
        baseline_ood_gap=baselines.get('baseline_ood_gap'),
    )
    common = _common(
        bundle,
        run_id,
        policy_name,
        policy_role,
        acquisition_seed,
        model_seed,
    )
    pool_size = len(bundle.manifest.pool_ids)
    budget_fraction = budget_count / pool_size if pool_size else 0.0
    store.upsert(
        'metric_summary',
        [
            {
                **common,
                'round': round_index,
                'budget_count': budget_count,
                'budget_fraction': budget_fraction,
                **row,
            }
            for row in metric_rows
        ],
    )
    state = prepared.state
    store.upsert(
        'acquisition_runs',
        [
            {
                **common,
                'round': round_index,
                'budget_count': budget_count,
                'budget_fraction': budget_fraction,
                'pool_size_initial': pool_size,
                'pool_size_remaining': len(state.candidate_x),
                'train_size': len(state.train_x),
                'wx_pool': state.wax.distance,
                'wx_evaluation_reference': diagnostics['wx_evaluation_reference'],
                'support_closure_reference': diagnostics['support_closure_reference'],
                'local_knn_support_distance_reference': diagnostics[
                    'local_knn_support_distance_reference'
                ],
                'wx_evaluation_dynamic': diagnostics['wx_evaluation_dynamic'],
                'local_knn_support_distance_dynamic': diagnostics[
                    'local_knn_support_distance_dynamic'
                ],
                'relative_ood_mae': diagnostics['relative_ood_mae'],
                'ood_gap': diagnostics['ood_gap'],
                'ood_gap_closure': diagnostics['ood_gap_closure'],
                'coupling_mass_error': state.wax.coupling_mass_error,
                'relevance_conservation_error': (
                    state.wax.relevance_conservation_error
                ),
                'preprocess_fit_ids_hash': state.preprocess_metadata[
                    'fit_ids_hash'
                ],
                'preprocess_fit_size': state.preprocess_metadata['fit_size'],
                'reference_preprocess_fit_ids_hash': reference.fit_ids_hash,
                'reference_preprocess_fit_size': reference.fit_size,
                'active_feature_count': state.preprocess_metadata[
                    'feature_count_active'
                ],
                'model_params': json.dumps(
                    asdict(config.model),
                    sort_keys=True,
                    separators=(',', ':'),
                ),
                'status': 'complete' if final_round else 'round_complete',
            }
        ],
    )
    return {
        'baseline_wx_reference': diagnostics['baseline_wx_reference'],
        'baseline_evaluation_mae': diagnostics['baseline_evaluation_mae'],
        'baseline_ood_gap': diagnostics['baseline_ood_gap'],
    }


def _summarize_run(
    store: ResultStore,
    run_id: str,
    bundle: ManifestBundle,
    policy_name: str,
    policy_role: str,
    acquisition_seed: int,
    model_seed: int,
) -> None:
    upsert_aulc(
        store,
        _common(
            bundle,
            run_id,
            policy_name,
            policy_role,
            acquisition_seed,
            model_seed,
        ),
    )


def run_policy(
    bundle: ManifestBundle,
    config: ExperimentConfig,
    store: ResultStore,
    *,
    policy_name: str,
    acquisition_seed: int,
    model_seed: int,
) -> tuple[str, str]:
    run_id = _run_id(
        bundle,
        config,
        policy_name,
        acquisition_seed,
        model_seed,
    )
    targets = budget_targets(bundle.manifest.task_id, len(bundle.pool), config)
    steps = acquisition_steps(
        targets,
        config.budgets.batch_size,
        config.budgets.selection_mode,
    )
    checkpoint = store.load_checkpoint(run_id) if config.runtime.resume else None
    if checkpoint is not None and checkpoint.get('status') == 'complete':
        _summarize_run(
            store,
            run_id,
            bundle,
            policy_name,
            POLICY_ROLE[policy_name],
            acquisition_seed,
            model_seed,
        )
        return run_id, 'skipped_complete'

    selected_ids = (
        [str(value) for value in checkpoint.get('selected_ids', [])]
        if checkpoint is not None
        else []
    )
    if len(selected_ids) != len(set(selected_ids)):
        raise ValueError('checkpoint contains duplicate selected IDs')
    if not set(selected_ids).issubset(bundle.manifest.pool_ids):
        raise ValueError('checkpoint selected IDs are outside the fixed pool')
    round_index = int(checkpoint.get('round', 0)) if checkpoint else 0
    if len(selected_ids) not in steps:
        raise ValueError('checkpoint budget is not part of the configured trajectory')
    baselines: dict[str, float | None] = {
        'baseline_wx_reference': (
            float(checkpoint['baseline_wx_reference'])
            if checkpoint is not None and checkpoint.get('baseline_wx_reference') is not None
            else None
        ),
        'baseline_evaluation_mae': (
            float(checkpoint['baseline_evaluation_mae'])
            if checkpoint is not None and checkpoint.get('baseline_evaluation_mae') is not None
            else None
        ),
        'baseline_ood_gap': (
            float(checkpoint['baseline_ood_gap'])
            if checkpoint is not None and checkpoint.get('baseline_ood_gap') is not None
            else None
        ),
    }
    remaining_ids = [
        sample_id
        for sample_id in bundle.manifest.pool_ids
        if sample_id not in set(selected_ids)
    ]
    reference = prepare_reference_geometry(bundle, config)

    oracle_vault = None
    if policy_name == 'oracle_error':
        oracle_vault = OracleLabelVault(
            bundle.pool[bundle.manifest.target].rename_axis('sample_id')
        )
    policy = create_policy(
        policy_name,
        acquisition_seed,
        config.wax,
        oracle_vault=oracle_vault,
    )
    if selected_ids:
        prior_labels = pd.to_numeric(
            bundle.pool.loc[selected_ids, bundle.manifest.target],
            errors='coerce',
        )
        prior_labels.index = prior_labels.index.astype(str)
        policy.update(selected_ids, prior_labels)

    prepared = prepare_round(
        bundle,
        selected_ids,
        remaining_ids,
        config,
        acquisition_seed=acquisition_seed,
        model_seed=model_seed,
        round_index=round_index,
        compute_candidate_wax=policy_name in {'wax_contribution', 'transport_marginal'},
    )
    policy_role = policy.role
    if checkpoint is None:
        final_round = len(steps) == 1
        baselines = _evaluate_and_store(
            bundle,
            prepared,
            config,
            store,
            reference,
            run_id=run_id,
            policy_name=policy_name,
            policy_role=policy_role,
            acquisition_seed=acquisition_seed,
            model_seed=model_seed,
            round_index=round_index,
            budget_count=0,
            baselines=baselines,
            final_round=final_round,
        )
        store.save_checkpoint(
            run_id,
            {
                'status': 'complete' if final_round else 'active',
                'round': round_index,
                'completed_budget_count': 0,
                'selected_ids': selected_ids,
                **baselines,
            },
        )
        if final_round:
            _summarize_run(
                store,
                run_id,
                bundle,
                policy_name,
                policy_role,
                acquisition_seed,
                model_seed,
            )
            return run_id, 'complete'

    for next_budget in (value for value in steps if value > len(selected_ids)):
        batch_size = next_budget - len(selected_ids)
        scores = policy.score(prepared.state, prepared.state.candidate_x)
        selected_now = policy.select(scores, batch_size, prepared.state)
        if len(selected_now) != batch_size:
            raise RuntimeError(
                f'{policy_name} selected {len(selected_now)} rows, expected {batch_size}'
            )
        if len(selected_now) != len(set(selected_now)):
            raise RuntimeError(f'{policy_name} selected duplicate IDs in one batch')
        if not set(selected_now).issubset(remaining_ids):
            raise RuntimeError(f'{policy_name} selected IDs outside the remaining pool')
        if set(selected_now).intersection(bundle.manifest.evaluation_ids):
            raise RuntimeError('untouched evaluation IDs were selected')

        next_round = round_index + 1
        common = _common(
            bundle,
            run_id,
            policy_name,
            policy_role,
            acquisition_seed,
            model_seed,
        )
        selected_set = set(selected_now)
        store.upsert(
            'policy_scores',
            [
                {
                    **common,
                    'round': next_round,
                    'budget_before': len(selected_ids),
                    'candidate_id': str(sample_id),
                    'score': float(scores.loc[sample_id]),
                    **_score_metadata(policy_name, prepared.state, str(sample_id)),
                    'selected': str(sample_id) in selected_set,
                }
                for sample_id in scores.index
            ],
        )

        revealed = pd.to_numeric(
            bundle.pool.loc[selected_now, bundle.manifest.target],
            errors='coerce',
        )
        revealed.index = revealed.index.astype(str)
        policy.update(selected_now, revealed)
        store.upsert(
            'selected_samples',
            [
                {
                    'run_id': run_id,
                    'manifest_id': bundle.manifest.manifest_id,
                    'task_id': bundle.manifest.task_id,
                    'loco_cluster': bundle.manifest.loco_cluster,
                    'partition_seed': bundle.manifest.partition_seed,
                    'acquisition_seed': acquisition_seed,
                    'model_seed': model_seed,
                    'policy': policy_name,
                    'round': next_round,
                    'budget_count': next_budget,
                    'selection_rank': rank,
                    'sample_id': sample_id,
                    'score': float(scores.loc[sample_id]),
                    **_score_metadata(policy_name, prepared.state, str(sample_id)),
                    'revealed_y': float(revealed.loc[sample_id]),
                }
                for rank, sample_id in enumerate(selected_now, start=1)
            ],
        )

        selected_ids.extend(selected_now)
        selected_lookup = set(selected_ids)
        remaining_ids = [
            sample_id
            for sample_id in bundle.manifest.pool_ids
            if sample_id not in selected_lookup
        ]
        round_index = next_round
        prepared = prepare_round(
            bundle,
            selected_ids,
            remaining_ids,
            config,
            acquisition_seed=acquisition_seed,
            model_seed=model_seed,
            round_index=round_index,
            compute_candidate_wax=policy_name in {'wax_contribution', 'transport_marginal'},
        )
        final_round = next_budget == steps[-1]
        baselines = _evaluate_and_store(
            bundle,
            prepared,
            config,
            store,
            reference,
            run_id=run_id,
            policy_name=policy_name,
            policy_role=policy_role,
            acquisition_seed=acquisition_seed,
            model_seed=model_seed,
            round_index=round_index,
            budget_count=next_budget,
            baselines=baselines,
            final_round=final_round,
        )
        store.save_checkpoint(
            run_id,
            {
                'status': 'complete' if final_round else 'active',
                'round': round_index,
                'completed_budget_count': next_budget,
                'selected_ids': selected_ids,
                **baselines,
            },
        )
        if final_round:
            _summarize_run(
                store,
                run_id,
                bundle,
                policy_name,
                policy_role,
                acquisition_seed,
                model_seed,
            )
    return run_id, 'complete'
