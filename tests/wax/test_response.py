from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from wax import analyze_shift_response


def test_wax_analyze_shift_response_is_dataset_agnostic() -> None:
    rng = np.random.default_rng(31)
    rows = []
    for chamber in ["c1", "c2"]:
        for batch in range(8):
            batch_id = f"{chamber}_{batch}"
            shift_a = rng.uniform(0.2, 3.0)
            shift_b = rng.uniform(0.5, 2.5)
            spread = rng.uniform(0.0, 1.0)
            for sensor in ["s0", "s1", "s2"]:
                err = (
                    0.5
                    + (0.3 if chamber == "c2" else 0.0)
                    + (0.2 if sensor == "s1" else 0.0)
                    + 1.1 * shift_a
                    - 0.6 * shift_b
                    + 0.4 * spread
                    + rng.normal(scale=0.05)
                )
                rows.append(
                    {
                        "chamber": chamber,
                        "sensor": sensor,
                        "batch_id": batch_id,
                        "shift_a": shift_a,
                        "shift_b": shift_b,
                        "spread": spread,
                        "drift_error": err,
                    }
                )
    frame = pd.DataFrame(rows)

    result = analyze_shift_response(
        frame,
        target="drift_error",
        predictors=("z_shift_a", "z_shift_b", "z_spread"),
        effects={"chamber": "ch", "sensor": "sen"},
        interactions={"shift_ab": ("z_shift_a", "z_shift_b")},
        standardize_fields=("shift_a", "shift_b", "spread"),
        environment_col="batch_id",
        blocks={
            "ShiftA": ("z_shift_a",),
            "ShiftB": ("z_shift_b",),
            "Spread": ("z_spread",),
            "Interaction": ("shift_ab",),
        },
        cluster="batch_id",
        strata="chamber",
        bootstrap_replicates=20,
        seed=9,
    )

    assert result.fit.used_fwl is True
    assert result.fit.r2 > 0.95
    assert "shift_ab" in result.predictors
    variance = result.variance_table()
    assert variance.loc[variance["level"] == "top_level", "r2_share"].sum() == pytest.approx(
        1.0, abs=1e-12
    )
    summary = result.summary_table()
    assert set(summary["predictor"]) == {"z_shift_a", "z_shift_b", "z_spread", "shift_ab"}
