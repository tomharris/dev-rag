from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from devrag.types import SearchResult
from devrag.utils.git import head_commit

CHANGED = "Changed on disk since indexed: text and line numbers may be out of date"
DELETED = "File no longer exists on disk"


@dataclass
class Freshness:
    stale: dict[str, str] = field(default_factory=dict)  # chunk id -> note
    footer: str = ""


def check_freshness(results: list[SearchResult], meta, now: datetime | None = None) -> Freshness:
    """Compare code and repo-doc results with the checkout they were indexed from.

    PR chunks share (repo, file_path) with code but describe history, so they
    are never stale.
    """
    current = [r for r in results if _is_checkout_chunk(r.metadata)]
    if not current:
        return Freshness()
    states = meta.get_repo_states()
    notes: dict[tuple[str, str], str] = {}
    out = Freshness()
    for r in current:
        repo, file_path = r.metadata["repo"], r.metadata["file_path"]
        if repo not in states:
            continue
        key = (repo, file_path)
        if key not in notes:
            indexed_hash = meta.get_file_hash(file_path, repo=repo)
            notes[key] = _file_note(states[repo].path, file_path, indexed_hash)
        if notes[key]:
            out.stale[r.chunk_id] = notes[key]
    repos = [r for r in dict.fromkeys(c.metadata["repo"] for c in current) if r in states]
    if repos:
        out.footer = "*Index: " + "; ".join(
            f"{repo} {describe_index(states[repo], now)}" for repo in repos) + "*"
    return out


def describe_index(state, now: datetime | None = None) -> str:
    """Describe how current a repo's index is: ``@ 10506ca, 2h ago``."""
    current = _last_success(state, now)
    if state.outcome == "partial":
        unit = "file" if state.files_failed == 1 else "files"
        return f"{current}, partial ({state.files_failed} {unit} failed)"
    if state.outcome in ("unfinished", "failed", "skipped"):
        return f"{current}, last attempt {state.outcome}"
    return current


def _last_success(state, now):
    if not state.last_indexed:
        return "(first indexing not finished)"
    age = _age(state.last_indexed, now or datetime.now(timezone.utc))
    if not state.commit:
        return age
    text = f"@ {state.commit[:7]}, {age}"
    head = head_commit(Path(state.path))
    if head and head != state.commit:
        text += f", HEAD is now {head[:7]}"
    return text


def _is_checkout_chunk(md: dict) -> bool:
    is_current = md.get("entity_type") or md.get("chunk_type") == "document"
    return bool(is_current and md.get("repo") and md.get("file_path"))


def _file_note(root: str, file_path: str, indexed_hash: str | None) -> str:
    base = Path(root).resolve()
    # A missing root is an unmounted drive, not a deleted file.
    if not indexed_hash or not base.is_dir():
        return ""
    try:
        path = (base / file_path).resolve()
        if not path.is_relative_to(base):
            return ""
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
    except (FileNotFoundError, NotADirectoryError):
        return DELETED
    except (OSError, RuntimeError):
        return ""
    return "" if digest == indexed_hash else CHANGED


def _age(last_indexed: str, now: datetime) -> str:
    # SQLite's CURRENT_TIMESTAMP is UTC without an offset.
    then = datetime.fromisoformat(last_indexed).replace(tzinfo=timezone.utc)
    minutes = max(0, int((now - then).total_seconds() // 60))
    if minutes < 1:
        return "just now"
    if minutes < 60:
        return f"{minutes}m ago"
    if minutes < 48 * 60:
        return f"{minutes // 60}h ago"
    return f"{minutes // (24 * 60)}d ago"
