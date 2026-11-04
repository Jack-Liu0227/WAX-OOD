import json
from pathlib import Path

import pytest
import yaml

from scripts.reproduce import paper


def test_missing_variant_input_marks_the_whole_request_failed(tmp_path: Path, monkeypatch) -> None:
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    (inputs / "manifest.json").write_text(json.dumps({"schema_version": 1, "files": []}))
    config = tmp_path / "paper.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "schema_version": 2,
                "registry": {"Figure_S20": {"renderer": "figure_s20.py", "tables": {}}},
                "figures": ["Figure_S20"],
                "dpi": 600,
                "include_s20_variants": True,
            }
        )
    )
    output = tmp_path / "output"
    output.mkdir()
    monkeypatch.setattr(paper, "ROOT", tmp_path)
    monkeypatch.setattr(paper, "reproduce", lambda **kwargs: {"status": "pass", "figures": []})
    with pytest.raises(FileNotFoundError):
        paper.main(["--config", str(config), "--inputs", str(inputs), "--output", str(output)])
    report = json.loads((tmp_path / "output.failure.json").read_text(encoding="utf-8"))
    assert report["status"] == "fail"
    assert "Variant rendering failed" in report["error"]
    assert not list(output.iterdir())
