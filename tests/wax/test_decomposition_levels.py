from __future__ import annotations

import numpy as np
import pandas as pd

from wax import OTConfig, PreprocessConfig, WaxPipeline


def test_set_group_feature_and_sample_decomposition_close() -> None:
    source = pd.DataFrame({"geom": [0.0, 1.0, 2.0], "rate": [0.0, 1.0, 2.0]}, index=["s0", "s1", "s2"])
    target = pd.DataFrame({"geom": [1.0, 2.0, 3.0], "rate": [1.0, 2.0, 3.0]}, index=["t0", "t1", "t2"])
    result = WaxPipeline(
        preprocess=PreprocessConfig(scaler="standard", missing="raise", fit_scope="joint"),
        ot=OTConfig(solver="exact", p=1.0, q=2.0),
    ).analyze(source, target, feature_cols=["geom", "rate"])
    tables = result.decompose(feature_groups={"geometry": ["geom"], "process": ["rate"]})
    assert np.isclose(tables.set_level.loc[0, "distance"], result.distance)
    assert np.isclose(tables.feature_level["relevance"].sum(), result.distance)
    assert np.isclose(tables.group_level["distance"].sum(), result.distance)
    assert all(abs(value) < 1e-8 for value in tables.checks.values())
