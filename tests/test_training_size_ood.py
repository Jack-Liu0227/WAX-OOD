from __future__ import annotations

import pandas as pd

from training_size_ood import (
    TrainingSizeOODConfig,
    build_degradation_rows,
    iter_training_run_keys,
)


def test_training_size_keys_and_degradation_rows_are_deterministic(tmp_path) -> None:
    config = TrainingSizeOODConfig(
        proximity_csv=tmp_path / "proximity.csv",
        training_fractions=(0.5, 1.0),
        repeats=2,
    )
    assert list(iter_training_run_keys(config)) == [(0.5, 0), (0.5, 1), (1.0, 0)]
    rows = build_degradation_rows(
        task_id="toy-task",
        model_family="toy-family",
        model="toy-model",
        training_fraction=0.5,
        repeat_id=0,
        random_cv_mae=2.0,
        top20_mae=4.0,
        loco_mae=6.0,
    )
    assert pd.DataFrame(rows)["degradation_ratio"].tolist() == [2.0, 3.0]
