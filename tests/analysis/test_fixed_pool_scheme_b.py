import numpy as np
import pytest

from model.ry_ensemble import RyWeightedEnsembleRegressor
from scripts.campaign.fixed_pool import _ensemble_weight_table


def test_scheme_b_weight_export_retains_each_partition_expert():
    model = RyWeightedEnsembleRegressor(
        "ry_weighted_ensemble",
        {
            "members": [{"name": "ridge", "parameters": {}}],
            "partition_mode": "quantile_gradient",
            "subset_fraction": 0.5,
            "include_random_partition": True,
        },
        seed=7,
    )
    model.last_batch_weights = np.asarray(
        [[0.2, 0.1], [0.3, 0.4], [0.5, 0.5]], dtype=float
    )

    result = _ensemble_weight_table(model, np.asarray(["sample-a", "sample-b"]))

    assert len(result) == 6
    assert result.groupby("sample_id").size().to_dict() == {"sample-a": 3, "sample-b": 3}
    assert result.loc[result.sample_id.eq("sample-a"), "partition_name"].tolist() == [
        "random", "quantile_01_low", "quantile_02_high",
    ]
    np.testing.assert_allclose(result.groupby("sample_id").weight.sum(), 1.0)
    assert result.base_member.eq("ridge").all()


def test_scheme_b_weight_export_rejects_expert_dimension_mismatch():
    model = RyWeightedEnsembleRegressor(
        "ry_weighted_ensemble",
        {"members": [{"name": "ridge", "parameters": {}}]},
        seed=7,
    )
    model.last_batch_weights = np.ones((1, 2))

    with pytest.raises(ValueError, match="dimensions do not match"):
        _ensemble_weight_table(model, np.asarray(["sample-a"]))
