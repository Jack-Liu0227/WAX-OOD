from __future__ import annotations

import numpy as np
import pandas as pd

from regression import fit, shapley


def test_fit_and_shapley_are_dataset_agnostic() -> None:
    frame = pd.DataFrame(
        {
            "response_signal": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "geometry_code": [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
            "process_rate": [1.0, 1.5, 2.0, 2.5, 3.0, 3.5],
            "environment": ["e0", "e0", "e1", "e1", "e2", "e2"],
        }
    )
    result = fit(frame, "response_signal", ["geometry_code", "process_rate"], {"environment": "env"})
    assert result.rank >= 2
    shares = shapley(
        frame,
        "response_signal",
        {"geometry": ["geometry_code"], "process": ["process_rate"]},
        {"environment": "env"},
    )
    assert np.isclose(sum(shares.values()), 1.0)
