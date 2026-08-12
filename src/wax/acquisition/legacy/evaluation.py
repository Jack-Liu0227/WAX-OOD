from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

from .state import TrainState


def _regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    residual = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    mae = float(np.mean(np.abs(residual)))
    rmse = float(np.sqrt(np.mean(np.square(residual))))
    target_range = float(np.ptp(y_true))
    nrmse = rmse / target_range if target_range > 0.0 else float('nan')
    return {'mae': mae, 'rmse': rmse, 'nrmse': nrmse}


def _row(
    evaluation_split: str,
    metric: str,
    value: float,
    n_samples: int,
    *,
    native_unit: bool,
) -> dict[str, Any]:
    return {
        'evaluation_split': evaluation_split,
        'metric': metric,
        'value': float(value),
        'n_samples': int(n_samples),
        'native_unit': bool(native_unit),
    }


def evaluate_round(
    state: TrainState,
    evaluation_x: pd.DataFrame,
    evaluation_y: np.ndarray,
    randcv_x: pd.DataFrame,
    randcv_y: np.ndarray,
    support_metrics: dict[str, float],
    *,
    initial_train_y: np.ndarray,
    baseline_wx_reference: float | None,
    baseline_evaluation_mae: float | None,
    baseline_ood_gap: float | None,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    evaluation_values = evaluation_x.to_numpy(dtype=float)
    randcv_values = randcv_x.to_numpy(dtype=float)
    evaluation_prediction = state.model.predict(evaluation_values)
    randcv_prediction = state.model.predict(randcv_values)
    evaluation_metrics = _regression_metrics(evaluation_y, evaluation_prediction)
    randcv_metrics = _regression_metrics(randcv_y, randcv_prediction)

    records: list[dict[str, Any]] = []
    for metric, value in evaluation_metrics.items():
        records.append(
            _row(
                'evaluation',
                metric,
                value,
                len(evaluation_y),
                native_unit=metric in {'mae', 'rmse'},
            )
        )
    for metric, value in randcv_metrics.items():
        records.append(
            _row(
                'randcv_test',
                metric,
                value,
                len(randcv_y),
                native_unit=metric in {'mae', 'rmse'},
            )
        )

    ratio = (
        evaluation_metrics['mae'] / randcv_metrics['mae']
        if randcv_metrics['mae'] > 0.0
        else float('nan')
    )
    records.append(
        _row(
            'paired',
            'ood_degradation_ratio',
            ratio,
            min(len(evaluation_y), len(randcv_y)),
            native_unit=False,
        )
    )

    evaluation_mae = evaluation_metrics['mae']
    randcv_mae = randcv_metrics['mae']
    if baseline_evaluation_mae is None:
        baseline_evaluation_mae = evaluation_mae
    relative_ood_mae = (
        evaluation_mae / baseline_evaluation_mae
        if baseline_evaluation_mae > 0.0
        else float('nan')
    )
    ood_gap = evaluation_mae - randcv_mae
    if baseline_ood_gap is None:
        baseline_ood_gap = ood_gap
    ood_gap_closure = (
        1.0 - ood_gap / baseline_ood_gap
        if baseline_ood_gap > 0.0
        else float('nan')
    )
    records.extend(
        [
            _row(
                'paired',
                'relative_ood_mae',
                relative_ood_mae,
                len(evaluation_y),
                native_unit=False,
            ),
            _row(
                'paired',
                'ood_gap',
                ood_gap,
                min(len(evaluation_y), len(randcv_y)),
                native_unit=True,
            ),
            _row(
                'paired',
                'ood_gap_closure',
                ood_gap_closure,
                min(len(evaluation_y), len(randcv_y)),
                native_unit=False,
            ),
        ]
    )

    lower, upper = np.quantile(np.asarray(initial_train_y, dtype=float), [0.1, 0.9])
    extreme = (evaluation_y <= lower) | (evaluation_y >= upper)
    if extreme.any():
        extreme_mae = float(
            np.mean(np.abs(evaluation_prediction[extreme] - evaluation_y[extreme]))
        )
    else:
        extreme_mae = float('nan')
    records.append(
        _row(
            'evaluation',
            'target_extreme_mae',
            extreme_mae,
            int(extreme.sum()),
            native_unit=True,
        )
    )
    records.append(
        _row(
            'evaluation',
            'ry_wasserstein',
            wasserstein_distance(state.train_y, evaluation_y),
            len(evaluation_y),
            native_unit=True,
        )
    )

    wx_evaluation_dynamic = support_metrics['wx_evaluation_dynamic']
    wx_evaluation_reference = support_metrics['wx_evaluation_reference']
    if baseline_wx_reference is None:
        baseline_wx_reference = wx_evaluation_reference
    support_closure_reference = (
        1.0 - wx_evaluation_reference / baseline_wx_reference
        if baseline_wx_reference > 0.0
        else 0.0
    )
    local_support_dynamic = support_metrics['local_knn_support_distance_dynamic']
    local_support_reference = support_metrics['local_knn_support_distance_reference']
    records.extend(
        [
            _row(
                'support',
                'wx_evaluation_reference',
                wx_evaluation_reference,
                len(evaluation_x),
                native_unit=False,
            ),
            _row(
                'support',
                'support_closure_reference',
                support_closure_reference,
                len(evaluation_x),
                native_unit=False,
            ),
            _row(
                'support',
                'local_knn_support_distance_reference',
                local_support_reference,
                len(evaluation_x),
                native_unit=False,
            ),
            _row(
                'support_dynamic',
                'wx_evaluation_dynamic',
                wx_evaluation_dynamic,
                len(evaluation_x),
                native_unit=False,
            ),
            _row(
                'support_dynamic',
                'local_knn_support_distance_dynamic',
                local_support_dynamic,
                len(evaluation_x),
                native_unit=False,
            ),
        ]
    )
    diagnostics = {
        'evaluation_mae': evaluation_mae,
        'randcv_mae': randcv_mae,
        'relative_ood_mae': relative_ood_mae,
        'ood_gap': ood_gap,
        'ood_gap_closure': ood_gap_closure,
        'baseline_evaluation_mae': float(baseline_evaluation_mae),
        'baseline_ood_gap': float(baseline_ood_gap),
        'wx_evaluation_reference': wx_evaluation_reference,
        'support_closure_reference': support_closure_reference,
        'local_knn_support_distance_reference': local_support_reference,
        'wx_evaluation_dynamic': wx_evaluation_dynamic,
        'local_knn_support_distance_dynamic': local_support_dynamic,
        'baseline_wx_reference': float(baseline_wx_reference),
    }
    return records, diagnostics
