from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from scripts.acquisition_analysis.config import (
    BudgetConfig,
    ExperimentConfig,
    FilterConfig,
    ModelConfig,
    PartitionConfig,
    PreprocessConfig,
    RuntimeConfig,
    SeedConfig,
    WaxConfig,
)
from scripts.acquisition_analysis.manifests import (
    AcquisitionManifest,
    ManifestBundle,
)
from scripts.acquisition_analysis.output import (
    ACQUISITION_OUTPUT_SCHEMA_VERSION,
    ResultStore,
)
from scripts.acquisition_analysis.policies import (
    RandomPolicy,
)
from scripts.acquisition_analysis.runner import run_policy
from scripts.acquisition_analysis.state import (
    TrainState,
    compute_wax_diagnostics,
    fit_model,
)
from scripts.acquisition_analysis.workflow import environment_manifest


def _frame(prefix: str, count: int, offset: float, *, include_target: bool = True):
    ids = [f'{prefix}{index}' for index in range(count)]
    frame = pd.DataFrame(
        {
            'ID': ids,
            'f1': offset + np.arange(count, dtype=float),
            'f2': offset + np.arange(count, dtype=float) * 0.5,
        }
    ).set_index('ID', drop=False)
    if include_target:
        frame['target'] = frame['f1'] * 2.0 + frame['f2']
    return frame


def _bundle() -> ManifestBundle:
    t0 = _frame('t', 8, 0.0)
    pool = _frame('p', 6, 10.0)
    evaluation = _frame('e', 3, 20.0)
    randcv = _frame('r', 3, 30.0)
    manifest = AcquisitionManifest(
        manifest_id='synthetic-manifest',
        task_id='synthetic-task',
        alloy='Synthetic',
        target='target',
        loco_cluster=0,
        partition_seed=17,
        randcv_seed=314159,
        feature_columns=('f1', 'f2'),
        t0_ids=tuple(t0.index),
        pool_ids=tuple(pool.index),
        evaluation_ids=tuple(evaluation.index),
        randcv_ids=tuple(randcv.index),
        source_manifest='synthetic',
    )
    return ManifestBundle(manifest, t0, pool, evaluation, randcv)


def _config(tmp_path, policies=('random',)) -> ExperimentConfig:
    return ExperimentConfig(
        project_root=tmp_path,
        splits_root=tmp_path,
        output_root=tmp_path / 'outputs',
        run_name='test_run',
        filters=FilterConfig(),
        partition=PartitionConfig(),
        budgets=BudgetConfig(fractions=(0.0, 0.5, 1.0), batch_size=2),
        seeds=SeedConfig(acquisition=(101,), random_acquisition=(101,), model=(1001,)),
        model=ModelConfig(n_estimators=8, n_jobs=1),
        wax=WaxConfig(max_iter=10000),
        preprocessing=PreprocessConfig(),
        runtime=RuntimeConfig(resume=True, fail_fast=True),
        policies=tuple(policies),
    )


def test_manifest_roles_are_disjoint_and_candidate_features_have_no_target():
    bundle = _bundle()
    bundle.manifest.assert_disjoint()
    assert bundle.public_features(bundle.pool).columns.tolist() == ['f1', 'f2']
    assert set(bundle.manifest.evaluation_ids).isdisjoint(bundle.manifest.pool_ids)
    assert set(bundle.manifest.randcv_ids).isdisjoint(bundle.manifest.t0_ids)


def test_environment_manifest_records_split_input_hash(tmp_path):
    (tmp_path / 'split_manifest.json').write_text('{"version": 1}', encoding='utf-8')
    environment = environment_manifest(_config(tmp_path))
    assert environment['split_manifest_count'] == 1
    assert len(environment['split_manifest_sha256']) == 64


def test_wax_relevance_conserves_transport_distance():
    train = pd.DataFrame({'f1': [0.0, 1.0], 'f2': [0.0, 0.0]})
    pool = pd.DataFrame({'f1': [2.0, 3.0], 'f2': [0.0, 0.0]})
    diagnostics = compute_wax_diagnostics(train, pool, WaxConfig(max_iter=10000))
    assert diagnostics.coupling.shape == (2, 2)
    assert diagnostics.coupling_mass_error < 1e-8
    assert abs(diagnostics.relevance_conservation_error) < 1e-8
    assert np.isclose(diagnostics.target_relevance.sum(), diagnostics.distance)


def test_policy_scores_are_target_free_and_reproducible():
    bundle = _bundle()
    train_x = bundle.public_features(bundle.t0)
    candidate_x = bundle.public_features(bundle.pool)
    model = fit_model(
        train_x,
        bundle.t0['target'].to_numpy(dtype=float),
        ModelConfig(n_estimators=8),
        1001,
    )
    diagnostics = compute_wax_diagnostics(train_x, candidate_x, WaxConfig(max_iter=10000))
    state = TrainState(
        train_ids=tuple(bundle.t0.index),
        train_x=train_x,
        train_y=bundle.t0['target'].to_numpy(dtype=float),
        candidate_x=candidate_x,
        model=model,
        wax=diagnostics,
        acquisition_seed=101,
        model_seed=1001,
        round_index=0,
        preprocess_metadata={'fit_ids_hash': 'test', 'fit_size': len(train_x)},
    )
    assert 'target' not in state.candidate_x.columns
    first = RandomPolicy(101).score(state, candidate_x)
    second = RandomPolicy(101).score(state, candidate_x)
    assert first.equals(second)
    selected = RandomPolicy(101).select(first, 3, state)
    assert len(selected) == len(set(selected)) == 3


def test_runner_writes_all_tables_and_resume_skips_complete(tmp_path):
    bundle = _bundle()
    config = _config(tmp_path, policies=('random', 'wax_contribution', 'oracle_error'))
    environment = {'schema_version': 1, 'test': True}
    store = ResultStore(
        config.output_dir,
        config_payload=config.as_dict(),
        config_hash=config.config_hash,
        environment=environment,
        resume=True,
    )
    for policy in config.policies:
        run_id, status = run_policy(
            bundle,
            config,
            store,
            policy_name=policy,
            acquisition_seed=101,
            model_seed=1001,
        )
        assert status == 'complete'
        _, resumed = run_policy(
            bundle,
            config,
            store,
            policy_name=policy,
            acquisition_seed=101,
            model_seed=1001,
        )
        assert resumed == 'skipped_complete'

    runs = pd.read_csv(config.output_dir / 'acquisition_runs.csv')
    selected = pd.read_csv(config.output_dir / 'selected_samples.csv')
    scores = pd.read_csv(config.output_dir / 'policy_scores.csv')
    metrics = pd.read_csv(config.output_dir / 'metric_summary.csv')
    failures = pd.read_csv(config.output_dir / 'failure_log.csv')
    schema = pd.read_json(config.output_dir / 'schema.json', typ='series')
    assert set(runs['policy']) == set(config.policies)
    assert runs.groupby('run_id')['budget_count'].apply(lambda values: values.iloc[0] == 0).all()
    assert selected.duplicated(['run_id', 'sample_id']).sum() == 0
    assert set(selected['sample_id']).isdisjoint(bundle.manifest.evaluation_ids)
    assert {
        'mae',
        'nrmse',
        'relative_ood_mae',
        'support_closure_reference',
        'ood_degradation_ratio',
        'aulc_mae',
        'aulc_relative_ood_mae',
        'aulc_ood_degradation_ratio',
    }.issubset(set(metrics['metric']))
    assert failures.empty
    assert schema['schema_version'] == ACQUISITION_OUTPUT_SCHEMA_VERSION
    assert scores['candidate_id'].notna().all()
    assert runs.groupby('run_id')['reference_preprocess_fit_ids_hash'].nunique().eq(1).all()
    wax_scores = scores[scores['policy'] == 'wax_contribution']
    assert np.allclose(wax_scores['score'], wax_scores['wax_intensity'])


def test_result_store_append_is_thread_safe_and_idempotent(tmp_path):
    config = _config(tmp_path)
    store = ResultStore(
        config.output_dir,
        config_payload=config.as_dict(),
        config_hash=config.config_hash,
        environment={'schema_version': 2, 'test': True},
        resume=True,
    )

    def write_failure(index: int) -> None:
        store.upsert(
            'failure_log',
            [
                {
                    'failure_id': f'failure-{index}',
                    'run_id': f'run-{index}',
                    'manifest_id': 'manifest',
                    'task_id': 'task',
                    'loco_cluster': 0,
                    'policy': 'test',
                    'round': 0,
                    'error_type': 'Synthetic',
                    'message': 'test',
                    'traceback': '',
                    'retryable': False,
                }
            ],
        )

    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(write_failure, list(range(25)) * 2))
    failures = pd.read_csv(config.output_dir / 'failure_log.csv')
    assert len(failures) == 25
    assert failures['failure_id'].is_unique
