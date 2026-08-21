from __future__ import annotations

import argparse
import html
import json
import os
import re
import subprocess
import sys
import tempfile
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "arxiv_digest_ai4materials.json"
DEFAULT_SKILL_HOME = Path.home() / ".agents" / "skills" / "arxiv-digest"
DEFAULT_STORAGE = Path.home() / ".local" / "share" / "arxiv-digest"
DELIVERY_STATE_NAME = "wechat_delivery_state.json"
WECHAT_MARKDOWN_LIMIT = 3900


class DigestError(RuntimeError):
    """Raised when a complete, auditable digest cannot be produced."""


def load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def atomic_write_json(path: Path, value: Any) -> None:
    content = json.dumps(value, ensure_ascii=False, indent=2) + "\n"
    atomic_write_text(path, content)


def resolve_skill_home() -> Path:
    configured = os.environ.get("ARXIV_DIGEST_SKILL_HOME")
    skill_home = Path(configured).expanduser() if configured else DEFAULT_SKILL_HOME
    required = ("arxiv_fetch.py", "arxiv_rank.py")
    if not all((skill_home / "scripts" / name).is_file() for name in required):
        raise DigestError(
            "Cannot locate arxiv-digest scripts. Set ARXIV_DIGEST_SKILL_HOME to the skill path."
        )
    return skill_home


def resolve_storage() -> Path:
    configured = os.environ.get("ARXIV_DIGEST_HOME")
    return Path(configured).expanduser() if configured else DEFAULT_STORAGE


def synchronize_preferences(config: dict[str, Any], storage: Path) -> Path:
    preferences = dict(config["preferences"])
    preferences["last_updated"] = datetime.now(tz=timezone.utc).date().isoformat()
    path = storage / "arxiv_preferences.json"
    atomic_write_json(path, preferences)
    return path


def run_command(command: list[str]) -> None:
    completed = subprocess.run(
        command, cwd=PROJECT_ROOT, text=True, capture_output=True, check=False
    )
    if completed.returncode:
        detail = completed.stderr.strip() or completed.stdout.strip()
        raise DigestError(f"Command failed ({completed.returncode}): {detail}")
    if completed.stdout.strip():
        print(completed.stdout.strip())


def fetch_and_rank(
    config: dict[str, Any], run_dir: Path, *, period_override: str | None = None
) -> tuple[dict[str, Any], dict[str, Any]]:
    skill_home = resolve_skill_home()
    storage = resolve_storage()
    prefs_path = synchronize_preferences(config, storage)
    period = period_override or str(config["period"])
    fetched = run_dir / "fetched.json"
    manifest = run_dir / "fetch_manifest.json"
    ranked = run_dir / "ranked.json"
    selected = run_dir / "selected.json"
    scripts = skill_home / "scripts"

    run_command(
        [
            sys.executable,
            str(scripts / "arxiv_fetch.py"),
            "--prefs",
            str(prefs_path),
            "--storage-dir",
            str(storage),
            "--period",
            period,
            "--fast",
            "--output",
            str(fetched),
            "--manifest",
            str(manifest),
        ]
    )
    max_papers = int(config["max_papers"])
    run_command(
        [
            sys.executable,
            str(scripts / "arxiv_rank.py"),
            "--papers",
            str(fetched),
            "--manifest",
            str(manifest),
            "--prefs",
            str(prefs_path),
            "--period",
            period,
            "--top",
            str(max_papers),
            "--solid",
            "0",
            "--boundary",
            "0",
            "--output",
            str(ranked),
            "--selection-output",
            str(selected),
        ]
    )
    return load_json(manifest), load_json(selected)


def _authors(paper: dict[str, Any]) -> str:
    names = []
    for raw in paper.get("authors") or []:
        name = raw.get("name", "") if isinstance(raw, dict) else str(raw)
        if name.strip():
            names.append(" ".join(name.split()))
    if len(names) > 4:
        return ", ".join(names[:4]) + " et al."
    return ", ".join(names) or "Authors unavailable"


def _abstract_excerpt(abstract: str, limit: int = 420) -> str:
    normalized = " ".join(html.unescape(abstract).split())
    sentences = re.split(r"(?<=[.!?])\s+", normalized)
    excerpt = " ".join(sentences[:2]).strip()
    if len(excerpt) <= limit:
        return excerpt
    shortened = excerpt[: limit - 1].rsplit(" ", 1)[0]
    return shortened + "…"


def _reason_label(reason: str) -> str | None:
    if reason.startswith("topic:"):
        return reason.removeprefix("topic:")
    labels = {
        "watched-category": "关注分类",
        "active-coauthor": "活跃合作者",
        "favorite-author": "关注作者",
        "coauthor": "合作者",
        "second-degree": "合作网络",
    }
    prefix = reason.split(":", 1)[0]
    return labels.get(prefix)


def load_delivery_state(storage: Path) -> dict[str, Any]:
    path = storage / DELIVERY_STATE_NAME
    if not path.exists():
        return {"version": 1, "delivered_arxiv_ids": [], "deliveries": []}
    data = load_json(path)
    if not isinstance(data, dict):
        raise DigestError(f"Invalid delivery state: {path}")
    return data


def select_undelivered(
    selection: dict[str, Any], state: dict[str, Any], *, min_score: int, force: bool
) -> list[dict[str, Any]]:
    rows = list(selection.get("top_picks") or [])
    delivered = set(state.get("delivered_arxiv_ids") or [])
    return [
        row
        for row in rows
        if int(row.get("score", 0)) >= min_score
        and (force or str(row.get("arxiv_id", "")) not in delivered)
    ]


def build_digest(
    rows: list[dict[str, Any]], manifest: dict[str, Any], *, period: str, generated_at: datetime
) -> str:
    categories = manifest.get("categories") or manifest.get("requested_categories") or []
    fetched_count = manifest.get(
        "output_count", manifest.get("paper_count", manifest.get("total_papers", "?"))
    )
    header = [
        f"# AI 4 Materials 论文速递 | {generated_at:%Y-%m-%d %H:%M}",
        "",
        (
            f"> 窗口 `{period}` · 候选 `{fetched_count}` · "
            f"分类 `{', '.join(categories) if categories else '见检索清单'}` · 完整抓取"
        ),
        "",
    ]
    if not rows:
        return "\n".join(header + ["本时段没有尚未推送的高相关新论文。", ""])

    blocks = header
    for index, row in enumerate(rows, 1):
        paper = row["paper"]
        arxiv_id = str(row["arxiv_id"])
        reasons = [label for reason in row.get("reasons", []) if (label := _reason_label(reason))]
        blocks.extend(
            [
                f"## {index}. {paper['title'].strip()}",
                f"**{_authors(paper)}**",
                (
                    f"`{paper.get('primary_category', 'unknown')}` · "
                    f"相关度 `{row.get('score', 0)}` · arXiv `{arxiv_id}`"
                ),
                f"**匹配原因：** {', '.join(reasons) if reasons else '关注分类'}",
                f"**摘要摘录：** {_abstract_excerpt(str(paper.get('abstract', '')))}",
                f"[打开 arXiv](https://arxiv.org/abs/{arxiv_id})",
                "",
            ]
        )
    blocks.append("说明：内容为标题与摘要的自动筛选和摘录，结论请以论文全文为准。")
    blocks.append("")
    return "\n".join(blocks)


def _truncate_utf8(text: str, limit: int) -> str:
    encoded = text.encode("utf-8")
    if len(encoded) <= limit:
        return text
    return encoded[:limit].decode("utf-8", errors="ignore").rstrip() + "…"


def split_wecom_markdown(content: str, limit: int = WECHAT_MARKDOWN_LIMIT) -> list[str]:
    if limit < 100:
        raise ValueError("limit must be at least 100 bytes")
    blocks = content.strip().split("\n\n")
    chunks: list[str] = []
    current = ""
    for block in blocks:
        candidate = f"{current}\n\n{block}" if current else block
        if len(candidate.encode("utf-8")) <= limit:
            current = candidate
            continue
        if current:
            chunks.append(current)
        current = _truncate_utf8(block, limit)
    if current:
        chunks.append(current)
    return chunks


def _post_json(url: str, payload: dict[str, Any]) -> dict[str, Any]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        result = json.loads(response.read().decode("utf-8"))
    if not isinstance(result, dict):
        raise DigestError("Delivery endpoint returned a non-object response")
    return result


def send_wecom(content: str, webhook_url: str) -> None:
    for chunk in split_wecom_markdown(content):
        result = _post_json(webhook_url, {"msgtype": "markdown", "markdown": {"content": chunk}})
        if result.get("errcode") != 0:
            raise DigestError(f"WeCom delivery failed: {result.get('errmsg', 'unknown error')}")


def send_serverchan(content: str, send_key: str) -> None:
    url = f"https://sctapi.ftqq.com/{urllib.parse.quote(send_key, safe='')}.send"
    payload = urllib.parse.urlencode(
        {"title": "AI 4 Materials 论文速递", "desp": content}
    ).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        result = json.loads(response.read().decode("utf-8"))
    if result.get("code") != 0:
        raise DigestError(f"ServerChan delivery failed: {result.get('message', 'unknown error')}")


def deliver(content: str, provider: str) -> str:
    selected = provider
    if provider == "auto":
        if os.environ.get("WECOM_WEBHOOK_URL"):
            selected = "wecom"
        elif os.environ.get("SERVERCHAN_SENDKEY"):
            selected = "serverchan"
        else:
            return "pending"
    if selected == "wecom":
        webhook = os.environ.get("WECOM_WEBHOOK_URL")
        if not webhook:
            raise DigestError("WECOM_WEBHOOK_URL is not configured")
        send_wecom(content, webhook)
    elif selected == "serverchan":
        send_key = os.environ.get("SERVERCHAN_SENDKEY")
        if not send_key:
            raise DigestError("SERVERCHAN_SENDKEY is not configured")
        send_serverchan(content, send_key)
    else:
        raise DigestError(f"Unsupported delivery provider: {selected}")
    return selected


def update_delivery_state(
    storage: Path, state: dict[str, Any], rows: list[dict[str, Any]], provider: str
) -> None:
    delivered = list(state.get("delivered_arxiv_ids") or [])
    known = set(delivered)
    for row in rows:
        arxiv_id = str(row["arxiv_id"])
        if arxiv_id not in known:
            delivered.append(arxiv_id)
            known.add(arxiv_id)
    state["version"] = 1
    state["delivered_arxiv_ids"] = delivered[-5000:]
    history = list(state.get("deliveries") or [])
    history.append(
        {
            "delivered_at": datetime.now().astimezone().isoformat(),
            "provider": provider,
            "arxiv_ids": [str(row["arxiv_id"]) for row in rows],
        }
    )
    state["deliveries"] = history[-200:]
    atomic_write_json(storage / DELIVERY_STATE_NAME, state)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--period")
    parser.add_argument("--provider", choices=("auto", "wecom", "serverchan"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true", help="Include already delivered paper IDs")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_json(args.config)
    now = datetime.now().astimezone()
    period = args.period or str(config["period"])
    archive_root = Path(config["archive_dir"])
    if not archive_root.is_absolute():
        archive_root = PROJECT_ROOT / archive_root
    run_dir = archive_root / now.strftime("%Y-%m-%d") / now.strftime("%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=False)

    manifest, selection = fetch_and_rank(config, run_dir, period_override=period)
    storage = resolve_storage()
    state = load_delivery_state(storage)
    rows = select_undelivered(
        selection,
        state,
        min_score=int(config["min_score"]),
        force=args.force,
    )
    digest = build_digest(rows, manifest, period=period, generated_at=now)
    digest_path = run_dir / "digest.md"
    atomic_write_text(digest_path, digest)
    print(f"Digest written: {digest_path}")

    if args.dry_run:
        print("Dry run: delivery skipped")
        return 0
    if not rows and not bool(config.get("notify_when_empty", True)):
        print("No new papers: delivery suppressed")
        return 0

    provider = args.provider or str(config.get("delivery_provider", "auto"))
    delivered_by = deliver(digest, provider)
    if delivered_by == "pending":
        atomic_write_json(
            run_dir / "delivery_pending.json",
            {
                "reason": "Set WECOM_WEBHOOK_URL or SERVERCHAN_SENDKEY",
                "digest": str(digest_path),
            },
        )
        print("Delivery pending: no WeChat channel credential is configured")
        return 2
    update_delivery_state(storage, state, rows, delivered_by)
    print(f"Delivered via {delivered_by}: {len(rows)} paper(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
