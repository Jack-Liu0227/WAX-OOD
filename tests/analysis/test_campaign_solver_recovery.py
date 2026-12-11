"""Exercise the captured continuous calibration failure through its actual fit boundary."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from campaign.calibration import CalibrationSettings, _fit_scale_slope
from scripts.reproduce._campaign_solver_recovery import severity_solver_recovery


def captured_fit() -> tuple[list[np.ndarray], dict]:
    record = json.loads((Path(__file__).parent / "fixtures/campaign_solver_exhaustion.json")
                        .read_text(encoding="utf-8"))
    arrays = [np.asarray(record[name]) for name in ("r_fit", "y_fit", "mu_fit", "sigma_fit")]
    arguments = {name: record[name] for name in ("sigma_floor", "seed", "directional")}
    arguments["settings"] = CalibrationSettings(**record["settings"])
    return arrays, arguments


def test_exhausted_continuous_fit_reaches_the_same_bounded_optimum() -> None:
    arrays, arguments = captured_fit()
    with severity_solver_recovery(2000) as events:
        slope, _, metadata = _fit_scale_slope(*arrays, **arguments)
    assert slope == pytest.approx(10.0, abs=2e-6)
    assert metadata["lambda_fit_alpha"] == pytest.approx(0.19773172285173, abs=2e-6)
    assert len(events) == 1
    assert events[0]["original"]["nfev"] == 200
    assert events[0]["retry"]["success"]
    assert events[0]["retry"]["cost"] == pytest.approx(131.15531456415545, abs=2e-8)


def test_successful_original_fit_is_returned_unchanged() -> None:
    arrays, arguments = captured_fit()
    arguments["directional"] = True
    original = _fit_scale_slope(*arrays, **arguments)
    with severity_solver_recovery(2000) as events:
        recovered = _fit_scale_slope(*arrays, **arguments)
    assert recovered == original
    assert events == []


def test_an_unrelated_solver_failure_is_not_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from campaign import calibration

    calls = []
    failure = SimpleNamespace(success=False, status=0)

    def unrelated(*args, **kwargs):
        calls.append(kwargs)
        return failure

    monkeypatch.setattr(calibration, "least_squares", unrelated)
    with severity_solver_recovery(2000) as events:
        result = calibration.least_squares(lambda x: x, [0.0], loss="huber")
    assert result is failure
    assert len(calls) == 1
    assert events == []


def test_repeated_exhaustion_still_raises_the_original_failure() -> None:
    arrays, arguments = captured_fit()
    with (severity_solver_recovery(201) as events,
          pytest.raises(RuntimeError, match="maximum number of function evaluations")):
        _fit_scale_slope(*arrays, **arguments)
    assert len(events) == 1
    assert events[0]["status"] == "exhausted"
    assert not events[0]["retry"]["success"]


def test_supervisor_lock_rejects_a_second_process_and_releases_on_exit(tmp_path: Path) -> None:
    import subprocess
    import sys

    from scripts.reproduce.continue_campaign import supervisor_lock

    script = (
        "from pathlib import Path; import sys; "
        "from scripts.reproduce.continue_campaign import supervisor_lock; "
        "lock=supervisor_lock(Path(sys.argv[1])); lock.__enter__()"
    )
    with supervisor_lock(tmp_path):
        result = subprocess.run([sys.executable, "-B", "-c", script, str(tmp_path)],
                                capture_output=True, text=True, check=False)
    assert result.returncode != 0
    assert "Another supervisor owns this continuation directory" in result.stderr
    with supervisor_lock(tmp_path):
        assert (tmp_path / "supervisor.lock").is_file()
