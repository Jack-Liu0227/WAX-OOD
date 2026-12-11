"""Regression coverage for the project documentation skill and its read-only validator."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path, PurePosixPath

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
VALIDATOR = REPO_ROOT / ".claude/skills/manage-docs/scripts/validate_docs.py"


@pytest.fixture(scope="module")
def validator():
    """Load the Skill script by path without treating .claude as a Python package."""

    spec = importlib.util.spec_from_file_location("manage_docs_validator", VALIDATOR)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("name", ["original8_sa_bo_execution.md", "four_feature_theory.md", "w2_results.md"])
def test_scientific_numbers_are_not_document_versions(validator, name: str) -> None:
    assert validator.filename_issue(PurePosixPath(name)) is None


@pytest.mark.parametrize(
    "name",
    [
        "v2_plan.md",
        "plan_version_3.md",
        "draft1_notes.md",
        "plan_2026-11-29.md",
        "summary_20261129.md",
        "latest_results.md",
        "最终报告.md",
    ],
)
def test_version_or_period_document_names_are_rejected(validator, name: str) -> None:
    assert validator.filename_issue(PurePosixPath(name)) is not None


def test_local_links_unicode_percent_encoded_and_duplicate_anchors(validator, tmp_path: Path) -> None:
    document = tmp_path / "docs" / "usage" / "guide.md"
    document.parent.mkdir(parents=True)
    target = tmp_path / "docs" / "theory" / "background.md"
    target.parent.mkdir()
    target.write_text("# A (B)!\n\n# A (B)!\n\n# 理论说明\n", encoding="utf-8")
    document.write_text(
        "[intro](../theory/background.md)\n"
        "[first](../theory/background.md#a-b)\n"
        "[second](../theory/background.md#a-b-1)\n"
        "[unicode](../theory/background.md#%E7%90%86%E8%AE%BA%E8%AF%B4%E6%98%8E)\n"
        "[external](https://example.com/missing.md)\n"
        "[generated](../../output/project/report.md)\n",
        encoding="utf-8",
    )
    assert validator.validate_local_document_links(document.read_text(), document, tmp_path) == []


def test_missing_doc_and_anchor_are_reported_without_writes(validator, tmp_path: Path) -> None:
    source = tmp_path / "docs" / "usage" / "guide.md"
    source.parent.mkdir(parents=True)
    target = tmp_path / "docs" / "development" / "api.md"
    target.parent.mkdir()
    target_bytes = b"# Existing section\n"
    target.write_bytes(target_bytes)
    source_text = "[missing](missing.md)\n[anchor](../development/api.md#absent)\n"
    source.write_text(source_text, encoding="utf-8")
    reasons = [issue.reason for issue in validator.validate_local_document_links(source_text, source, tmp_path)]
    assert any("missing document: missing.md" in reason for reason in reasons)
    assert any("missing heading anchor" in reason for reason in reasons)
    assert target.read_bytes() == target_bytes


def test_long_separators_code_and_comments_are_bounded(validator, tmp_path: Path) -> None:
    """Long delimiters cannot make link checking catastrophically backtrack."""

    line = "[" * 1000 + "`" * 1000 + "abc" + "`" * 1000 + "x" * 1000 + "`" * 1000
    text = f"""{line}
[ignored](missing.md)
    """
    links = list(validator.markdown_links(text))
    assert "missing.md" in links[0][1] or links == []
    assert not any(issue.reason.endswith("missing.md") for issue in validator.validate_local_document_links(
        "```text\n[missing](missing.md)\n```\n`[ignored](missing.md)`\n",
        tmp_path / "docs" / "usage" / "guide.md",
        tmp_path,
    ))


def test_legacy_encoding_link_check_does_not_transcode(validator, tmp_path: Path) -> None:
    document = tmp_path / "README.zh-CN.md"
    document.write_bytes("中文\r\n[b](docs/usage/guide.md)\r\n".encode("gb18030"))
    text = validator._read_for_links(document)
    assert list(validator.markdown_links(text)) == [(2, "docs/usage/guide.md")]


def test_local_archive_names_are_checked_but_archive_contents_are_not(validator, tmp_path: Path) -> None:
    archive = tmp_path / "docs" / "archive"
    archive.mkdir(parents=True)
    document = archive / "historical_plan.md"
    document.write_text("[old](missing.md)\n", encoding="utf-8")
    assert validator.audit_documents(tmp_path) == []
    document.rename(archive / "v2_historical_plan.md")
    issues = validator.audit_documents(tmp_path)
    assert [issue.path for issue in issues] == ["docs/archive/v2_historical_plan.md"]
    assert "version" in issues[0].reason


def test_cli_returns_clear_success_and_failure(validator, tmp_path: Path) -> None:
    success = subprocess.run(
        [sys.executable, str(VALIDATOR), "--repo-root", str(tmp_path)],
        check=False,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert success.returncode == 0, success.stderr
    assert "passed" in success.stdout
    bad = tmp_path / "docs" / "reported" / "2026-11-29_summary.md"
    bad.parent.mkdir(parents=True)
    bad.write_text("# Summary\n", encoding="utf-8")
    failure = subprocess.run(
        [sys.executable, str(VALIDATOR), "--repo-root", str(tmp_path)],
        check=False,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert failure.returncode == 1
    assert "date" in failure.stdout
    assert success.stderr == failure.stderr == ""


def test_current_document_layout_and_archive_policy() -> None:
    assert (REPO_ROOT / "AGENTS.md").is_file()
    assert (REPO_ROOT / ".claude/skills/manage-docs/SKILL.md").is_file()
    assert not (REPO_ROOT / "docs/library_usage.md").exists()
    assert not (REPO_ROOT / "docs/repository_layout.md").exists()
    assert not (REPO_ROOT / "doc").exists()
    assert not (REPO_ROOT / "theory").exists()
    result = subprocess.run(
        [sys.executable, str(VALIDATOR), "--repo-root", str(REPO_ROOT)],
        check=False,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    checked = subprocess.run(
        ["git", "check-ignore", "--no-index", "docs/archive/historical_plan.md"],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert checked.returncode == 0
    assert subprocess.run(
        ["git", "check-ignore", "--no-index", ".claude/skills/manage-docs/SKILL.md"],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    ).returncode != 0
    maintainable_text = (REPO_ROOT / "docs" / "README.md").read_text(encoding="utf-8")
    assert "generated reports" in maintainable_text.lower()
    strict_result = subprocess.run(
        [sys.executable, str(VALIDATOR), "--repo-root", str(REPO_ROOT), "--strict-usage"],
        check=False,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert strict_result.returncode == 0, strict_result.stdout + strict_result.stderr


def test_usage_guide_validation_catches_missing_sections_links_and_cli(
    validator, tmp_path: Path
) -> None:
    docs_dir = tmp_path / "docs"
    usage_dir = docs_dir / "usage"
    usage_dir.mkdir(parents=True)
    (docs_dir / "README.md").write_text(
        "# Documentation\n\n- [Usage](usage/README.md)\n", encoding="utf-8"
    )
    (usage_dir / "README.md").write_text("# Usage\n", encoding="utf-8")
    (usage_dir / "feature_a.md").write_text(
        "# Feature A\n\n## Quickstart\n\n"
        "```powershell\npython -B -m scripts.nonexistent.entry\n```\n",
        encoding="utf-8",
    )
    issues = validator.audit_documents(tmp_path, strict_usage=True)
    reasons = [issue.reason for issue in issues]
    assert any("missing link to usage document: feature_a.md" in reason for reason in reasons)
    assert any("missing link to usage document: usage/feature_a.md" in reason for reason in reasons)
    assert any("usage guide missing required H2 section: Troubleshooting" in reason for reason in reasons)
    assert any("referenced CLI module does not exist: scripts.nonexistent.entry" in reason for reason in reasons)


def test_usage_guide_validation_passes_complete_guide(validator, tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    usage_dir = docs_dir / "usage"
    usage_dir.mkdir(parents=True)
    script_file = tmp_path / "scripts" / "demo" / "run.py"
    script_file.parent.mkdir(parents=True)
    script_file.write_text("# demo\n", encoding="utf-8")

    (docs_dir / "README.md").write_text(
        "# Docs\n\n- [Usage](usage/README.md)\n- [Demo](usage/demo.md)\n",
        encoding="utf-8",
    )
    (usage_dir / "README.md").write_text(
        "# Usage\n\n- [Demo](demo.md)\n",
        encoding="utf-8",
    )
    (usage_dir / "demo.md").write_text(
        "# Demo Feature\n\n"
        "## Prerequisites and Installation\n\nPython 3.10+.\n\n"
        "## Quickstart\n\n```powershell\npython -B -m scripts.demo.run\n```\n\n"
        "## Concepts and Options\n\nOption A.\n\n"
        "## API and CLI Reference\n\nFlags.\n\n"
        "## Inputs, Configuration, and Outputs\n\nCSV in, CSV out.\n\n"
        "## End-to-End Workflows\n\nStep 1.\n\n"
        "## Troubleshooting\n\nCheck paths.\n\n"
        "## Related Documentation\n\n- [Usage](README.md)\n",
        encoding="utf-8",
    )
    assert validator.audit_documents(tmp_path, strict_usage=True) == []
