"""Verify parallel execution equivalence and default jobs=10 across active CLI parsers."""

from __future__ import annotations

import numpy as np
import pandas as pd

from model import fit_model
from scripts._shared.parallel import DEFAULT_JOBS
from scripts.data_processing.generation import build_argument_parser as gen_parser


def test_default_jobs_is_ten_across_cli_parsers() -> None:
    assert DEFAULT_JOBS == 10
    assert gen_parser().parse_args([]).jobs == 10


def test_ry_ensemble_parallel_matches_sequential() -> None:
    rng = np.random.default_rng(7)
    n_rows = 40
    x = pd.DataFrame({"f1": rng.normal(size=n_rows), "f2": rng.uniform(size=n_rows)})
    y = 3.0 * x["f1"].to_numpy() + 0.5 * x["f2"].to_numpy()
    ids = [f"s-{i:03d}" for i in range(n_rows)]
    base_params = {
        "members": [{"name": "ridge", "parameters": {"alpha": 1.0}}],
        "partition_mode": "quantile_gradient",
        "subset_fraction": 0.25,
        "include_random_partition": True,
        "train_fractions": [1.0],
        "ood_tail_fractions": [0.2, 0.6, 1.0],
        "repeats": 1,
    }
    seq = fit_model(
        {"name": "ry_weighted_ensemble", "parameters": {**base_params, "n_jobs": 1}},
        x,
        y,
        sample_ids=ids,
        seed=42,
    )
    par = fit_model(
        {"name": "ry_weighted_ensemble", "parameters": {**base_params, "n_jobs": 2}},
        x,
        y,
        sample_ids=ids,
        seed=42,
    )
    np.testing.assert_allclose(seq.predict(x), par.predict(x), atol=1e-12)
