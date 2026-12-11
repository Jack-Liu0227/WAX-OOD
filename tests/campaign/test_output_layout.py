from pathlib import Path

import pytest

from scripts.campaign.run import run


def test_cannot_write_under_an_existing_result_bundle(tmp_path):
    (tmp_path / "manifest.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="existing result bundle"):
        run(Path("configs/campaign/matrix.yaml"), output=tmp_path / "new_run")


def test_subset_does_not_write_default_output():
    config = Path("configs/campaign/matrix.yaml")
    with pytest.raises(ValueError, match="separate --output"):
        run(config, tasks=["Ti-UTS"], rounds_override=2)


def test_task_spec_cannot_be_run_as_an_experiment():
    with pytest.raises(ValueError, match="unified run configuration"):
        run(Path("configs/campaign/tasks/ti_uts.yaml"))
