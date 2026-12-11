"""Validate stable documentation names, links, and open-source usage guide standards."""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlsplit

CATEGORIES = ("development", "usage", "theory", "other", "reported")
DOCUMENT_SUFFIXES = {".md", ".markdown", ".rst", ".adoc"}
VERSION_LABEL = re.compile(
    r"(?i)(?<![a-z0-9])(?:v(?:ersion)?|rev(?:ision)?|draft)[-_]?\d+[a-z]?(?![a-z0-9])"
)
REVISION_DATE = re.compile(
    r"(?<!\d)(?:19|20)\d{2}(?:[-_]\d{2}(?:[-_]\d{2})?|\d{4}(?:\d{2})?)?(?!\d)"
)
STATUS_LABELS = frozenset(
    {"final", "latest", "updated", "current", "最新", "最终", "终稿", "新版", "旧版", "更新"}
)
HEADING = re.compile(r"^ {0,3}(#{1,6})\s+(.+?)\s*#*\s*$")
SCRIPT_MODULE_INVOCATION = re.compile(r"(?:python\S*\s+(?:-[A-Za-z]+\s+)*-m\s+)(scripts\.[a-zA-Z0-9_.]+)")
PROJECT_DOCUMENT_ROOTS = {"docs", "doc", "theory", "src", "scripts", "configs", "models"}
USAGE_EXEMPT_FILES = frozenset({"README.md", "library.md", "campaign_report_template.md"})
REQUIRED_USAGE_SECTION_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Prerequisites and Installation", ("prerequisite", "installation")),
    ("Quickstart", ("quickstart", "quick start")),
    ("Concepts and Options", ("concept", "option", "strategy", "method")),
    ("API and CLI Reference", ("reference", "api", "cli")),
    ("Inputs, Configuration, and Outputs", ("input", "configuration", "output")),
    ("End-to-End Workflows", ("workflow", "recipe")),
    ("Troubleshooting", ("troubleshooting", "pitfall", "faq")),
    ("Related Documentation", ("related",)),
)
MAX_DOCUMENT_BYTES = 4 * 1024 * 1024


@dataclass(frozen=True, order=True)
class Issue:
    """A deterministic validation diagnostic."""

    path: str
    reason: str
    line: int = 0

    def render(self) -> str:
        location = self.path if self.line == 0 else f"{self.path}:{self.line}"
        return f"{location}: {self.reason}"


def filename_issue(path: Path) -> str | None:
    """Reject version-oriented names, not scientific quantities or task identities."""

    if path.suffix.lower() not in DOCUMENT_SUFFIXES:
        return None
    if VERSION_LABEL.search(path.stem):
        return "filename contains a version or revision identifier"
    if REVISION_DATE.search(path.stem):
        return "filename contains a revision or reporting-period date"
    if any(token.casefold() in STATUS_LABELS for token in re.split(r"[-_\s]+", path.stem)):
        return "filename describes revision status instead of a stable subject"
    if any(label in path.stem for label in STATUS_LABELS if any(ord(char) > 127 for char in label)):
        return "filename describes revision status instead of a stable subject"
    if re.search(r"(?:draft|阶段|草稿)[-_]?[0-9一二三四五六七八九十百〇零两]+", path.stem, re.IGNORECASE):
        return "filename describes revision status instead of a stable subject"
    return None


def _readable_lines(text: str) -> Iterator[tuple[int, str]]:
    """Hide fenced and inline code with bounded, linear delimiter processing."""

    fence_character = ""
    fence_length = 0
    for number, line in enumerate(text.splitlines(), start=1):
        prefix = line.lstrip(" ")
        while prefix.startswith(">"):
            prefix = prefix[1:].lstrip(" ")
        if len(prefix) - len(prefix.lstrip()) <= 3:
            candidate = prefix.lstrip()
            character = candidate[0] if candidate and candidate[0] in "`~" else ""
            length = len(candidate) - len(candidate.lstrip(character)) if character else 0
            if length >= 3:
                if fence_character == character and length >= fence_length:
                    fence_character = ""
                elif not fence_character:
                    fence_character, fence_length = character, length
                yield number, ""
                continue
        if fence_character:
            yield number, ""
        else:
            yield number, "".join(re.split(r"`+", line)[::2])


def markdown_links(text: str) -> Iterator[tuple[int, str]]:
    """Yield inline links without potentially backtracking regular expressions."""

    for number, line in _readable_lines(text):
        position = 0
        while (opening := line.find("[", position)) >= 0:
            if opening and line[opening - 1] == "!":
                position = opening + 1
                continue
            closing = line.find("](", opening + 1)
            if closing < 0:
                break
            boundary = line.find(")", closing + 2)
            if boundary < 0:
                break
            destination = line[closing + 2:boundary].strip()
            if destination.startswith("<") and ">" in destination:
                destination = destination[1:destination.index(">")]
            else:
                destination = destination.split(maxsplit=1)[0] if destination else ""
            if destination:
                yield number, destination
            position = boundary + 1


def heading_anchors(text: str) -> set[str]:
    """Create GitHub-style slugs, including punctuation and repeated headings."""

    counts: dict[str, int] = {}
    anchors: set[str] = set()
    for _, line in _readable_lines(text):
        if not (heading := HEADING.match(line)):
            continue
        title = re.sub(r"\s+", " ", heading.group(2)).strip().lower()
        slug = "".join(character for character in title if character.isalnum() or character in " _-")
        slug = re.sub(r"\s", "-", slug)
        suffix = counts.get(slug, 0)
        counts[slug] = suffix + 1
        anchors.add(f"{slug}-{suffix}" if suffix else slug)
    return anchors


def _headings_by_level(text: str) -> list[tuple[int, int, str]]:
    """Return (line_number, heading_level, heading_title) tuples outside code blocks."""

    found: list[tuple[int, int, str]] = []
    for number, line in _readable_lines(text):
        if not (heading := HEADING.match(line)):
            continue
        found.append((number, len(heading.group(1)), heading.group(2).strip()))
    return found


def _has_fenced_code_block(text: str) -> bool:
    for line in text.splitlines():
        stripped = line.lstrip(" ")
        if stripped.startswith(("```", "~~~")):
            return True
    return False


def _read_for_links(path: Path) -> str:
    """Extract ASCII links from legacy-encoded documents without transcoding them."""

    data = path.read_bytes()
    if len(data) > MAX_DOCUMENT_BYTES:
        raise ValueError(f"document exceeds {MAX_DOCUMENT_BYTES} bytes: {path}")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("ascii", errors="replace")


def _relative(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def validate_local_document_links(text: str, path: Path, root: Path) -> list[Issue]:
    """Check project-document links without requiring generated scientific artifacts."""

    issues: list[Issue] = []
    for number, raw_destination in markdown_links(text):
        parts = urlsplit(raw_destination)
        if parts.scheme or parts.netloc or not parts.path:
            continue
        target = (path.parent / PurePosixPath(unquote(parts.path))).resolve()
        try:
            relative_target = target.relative_to(root.resolve())
        except ValueError:
            issues.append(Issue(_relative(path, root), "documentation link leaves the repository", number))
            continue
        if target.suffix.lower() not in DOCUMENT_SUFFIXES:
            continue
        if relative_target.parts[0] not in PROJECT_DOCUMENT_ROOTS:
            continue
        if not target.is_file():
            issues.append(Issue(_relative(path, root), f"missing document: {raw_destination}", number))
            continue
        if parts.fragment and target.suffix.lower() in {".md", ".markdown"}:
            target_text = _read_for_links(target)
            if unquote(parts.fragment) not in heading_anchors(target_text):
                issues.append(Issue(_relative(path, root), f"missing heading anchor: {raw_destination}", number))
    return issues


def validate_usage_guide(path: Path, root: Path) -> list[Issue]:
    """Verify open-source structure and verified CLI module paths for a docs/usage feature guide."""

    issues: list[Issue] = []
    rel = _relative(path, root)
    text = _read_for_links(path)
    headings = _headings_by_level(text)
    if not any(level == 1 for _, level, _ in headings):
        issues.append(Issue(rel, "usage guide must contain a top-level H1 heading"))
    h2_titles = [title.casefold() for _, level, title in headings if level == 2]
    for label, keywords in REQUIRED_USAGE_SECTION_GROUPS:
        if not any(any(keyword in title for keyword in keywords) for title in h2_titles):
            issues.append(Issue(rel, f"usage guide missing required H2 section: {label}"))
    if not _has_fenced_code_block(text):
        issues.append(Issue(rel, "usage guide must include at least one fenced code/CLI example"))
    for line_no, line in enumerate(text.splitlines(), start=1):
        for match in SCRIPT_MODULE_INVOCATION.finditer(line):
            module_name = match.group(1)
            module_rel = Path(*module_name.split("."))
            py_path = root / module_rel.with_suffix(".py")
            pkg_init = root / module_rel / "__init__.py"
            if not py_path.is_file() and not pkg_init.is_file():
                issues.append(
                    Issue(rel, f"referenced CLI module does not exist: {module_name}", line_no)
                )
    return issues


def audit_usage_documentation(root: Path, *, strict_usage: bool = False) -> list[Issue]:
    """Validate docs/usage index coverage and open-source feature-guide compliance."""

    root = root.resolve()
    usage_dir = root / "docs" / "usage"
    usage_index = usage_dir / "README.md"
    if not strict_usage and not usage_index.is_file():
        return []
    issues: list[Issue] = []
    if not usage_dir.is_dir():
        return [Issue("docs/usage", "missing docs/usage directory")]
    usage_docs = sorted(path for path in usage_dir.glob("*.md") if path.is_file())
    if not usage_index.is_file():
        issues.append(Issue("docs/usage/README.md", "missing usage documentation index"))
        usage_index_targets: set[Path] = set()
    else:
        index_text = _read_for_links(usage_index)
        usage_index_targets = {
            (usage_index.parent / PurePosixPath(unquote(urlsplit(dest).path))).resolve()
            for _, dest in markdown_links(index_text)
            if not urlsplit(dest).scheme and urlsplit(dest).path
        }

    docs_index = root / "docs" / "README.md"
    docs_index_targets: set[Path] = set()
    if docs_index.is_file():
        docs_index_text = _read_for_links(docs_index)
        docs_index_targets = {
            (docs_index.parent / PurePosixPath(unquote(urlsplit(dest).path))).resolve()
            for _, dest in markdown_links(docs_index_text)
            if not urlsplit(dest).scheme and urlsplit(dest).path
        }
        if usage_index.is_file() and usage_index.resolve() not in docs_index_targets:
            issues.append(
                Issue("docs/README.md", "missing link to usage documentation index: usage/README.md")
            )

    for guide in usage_docs:
        if guide.name == "README.md":
            continue
        if usage_index.is_file() and guide.resolve() not in usage_index_targets:
            issues.append(
                Issue("docs/usage/README.md", f"missing link to usage document: {guide.name}")
            )
        if docs_index.is_file() and guide.resolve() not in docs_index_targets:
            issues.append(
                Issue("docs/README.md", f"missing link to usage document: usage/{guide.name}")
            )
        if guide.name not in USAGE_EXEMPT_FILES:
            issues.extend(validate_usage_guide(guide, root))

    return sorted(set(issues))


def managed_documents(root: Path) -> list[Path]:
    """Enumerate explicit project documentation, never broad research/output trees."""

    documents: list[Path] = []
    for category in (*CATEGORIES, "archive"):
        directory = root / "docs" / category
        if directory.is_dir():
            documents.extend(path for path in directory.rglob("*") if path.is_file())
    for directory in (root / "doc", root / "theory"):
        if directory.is_dir():
            documents.extend(path for path in directory.rglob("*") if path.is_file())
    for relative in (
        "src/README.md",
        "src/campaign/README.md",
        "src/campaign/SA_BO_METHODS.md",
        "src/model/README.md",
        "src/training_size_ood/PROVENANCE.md",
        "scripts/README.md",
        "configs/README.md",
        "models/README.md",
        ".claude/skills/manage-docs/SKILL.md",
    ):
        if (root / relative).is_file():
            documents.append(root / relative)
    skill_refs = root / ".claude" / "skills" / "manage-docs" / "references"
    if skill_refs.is_dir():
        documents.extend(path for path in skill_refs.glob("*.md") if path.is_file())
    documents.extend((root / "docs").glob("*.md"))
    documents.extend(root.glob("*.md"))
    return sorted(set(documents))


def audit_documents(root: Path, *, strict_usage: bool = False) -> list[Issue]:
    """Check names in active documents/local archives and links in active documents."""

    root = root.resolve()
    issues: list[Issue] = []
    for path in managed_documents(root):
        relative = path.relative_to(root)
        if (reason := filename_issue(path)) is not None:
            issues.append(Issue(relative.as_posix(), reason))
        if relative.parts[0] in {"doc", "theory"} and path.suffix.lower() in DOCUMENT_SUFFIXES:
            issues.append(Issue(relative.as_posix(), "legacy document location; classify it under docs/"))
        if relative.parts[:2] == ("docs", "archive") or path.suffix.lower() not in {".md", ".markdown"}:
            continue
        text = _read_for_links(path)
        issues.extend(validate_local_document_links(text, path, root))
    issues.extend(audit_usage_documentation(root, strict_usage=strict_usage))
    return sorted(set(issues))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument(
        "--strict-usage",
        action="store_true",
        help="Require docs/usage/README.md and open-source guide structure checks.",
    )
    args = parser.parse_args(argv)
    root = args.repo_root.resolve()
    if not root.is_dir():
        parser.error(f"repository root is not a directory: {root}")
    issues = audit_documents(root, strict_usage=args.strict_usage)
    for issue in issues:
        print(issue.render())
    if issues:
        return 1
    print("Documentation validation passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
