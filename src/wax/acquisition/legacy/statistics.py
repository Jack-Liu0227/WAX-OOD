from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .output import ResultStore


AULC_DEFINITIONS = (
    ('evaluation', 'mae', 'aulc_mae', True),
    ('paired', 'relative_ood_mae', 'aulc_relative_ood_mae', False),
    (
        'paired',
        'ood_degradation_ratio',
        'aulc_ood_degradation_ratio',
        False,
    ),
)


def _trapezoid(y: np.ndarray, x: np.ndarray) -> float:
    finite = np.isfinite(x) & np.isfinite(y)
    if finite.sum() < 2:
        return float('nan')
    if hasattr(np, 'trapezoid'):
        return float(np.trapezoid(y[finite], x[finite]))
    return float(np.trapz(y[finite], x[finite]))


def upsert_aulc(
    store: ResultStore,
    common: dict[str, Any],
) -> None:
    '''Summarize saved trajectories without entering policy or round state.'''

    table = pd.read_csv(store.table_path('metric_summary'))
    run_id = str(common['run_id'])
    outputs = []
    for evaluation_split, metric, output_metric, native_unit in AULC_DEFINITIONS:
        scoped = table[
            (table['run_id'].astype(str) == run_id)
            & (table['evaluation_split'] == evaluation_split)
            & (table['metric'] == metric)
        ].sort_values('budget_fraction')
        if scoped.empty:
            continue
        x = scoped['budget_fraction'].to_numpy(dtype=float)
        y = scoped['value'].to_numpy(dtype=float)
        span = float(np.max(x) - np.min(x))
        area = _trapezoid(y, x)
        if output_metric == 'aulc_relative_ood_mae' and span > 0.0:
            area = area / span
        outputs.append(
            {
                **common,
                'round': -1,
                'budget_count': -1,
                'budget_fraction': float(np.max(x)),
                'evaluation_split': 'trajectory',
                'metric': output_metric,
                'value': area,
                'n_samples': len(scoped),
                'native_unit': native_unit,
            }
        )
    store.upsert('metric_summary', outputs)
