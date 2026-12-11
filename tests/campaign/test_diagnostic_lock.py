"""Concurrent launches cannot interleave writes to a fixed-pool result bundle."""

import pytest

from scripts.campaign.fixed_pool import _output_lock


def test_diagnostic_output_has_one_writer_and_can_be_resumed(tmp_path):
    with (
        _output_lock(tmp_path),
        pytest.raises(RuntimeError, match="Another diagnostic writer"),
        _output_lock(tmp_path),
    ):
        pytest.fail("A second writer acquired the same output lock")
    with _output_lock(tmp_path):
        assert (tmp_path / ".run.lock").is_file()
