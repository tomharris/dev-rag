"""Mine eval-case candidates from Claude Code session logs.

Each real user prompt is paired with the files Claude went on to ``Edit``
before the next prompt — an implicit relevance label. The raw prompt is
usually context-dependent ("yes, do it"), so candidates carry the assistant
text around it (``prev_assistant``, ``plan_text``) for a rewrite-and-review
pass that turns them into standalone queries; see ``evals/README.md``.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path

from devrag.ingest.session_indexer import _user_prompt_text

logger = logging.getLogger(__name__)

# Write is excluded: a file created in that turn didn't exist when the
# question was asked, so no index could have surfaced it.
EDIT_TOOLS = frozenset({"Edit", "MultiEdit", "NotebookEdit"})
# Edited after most feature work regardless of the question.
NOISE_FILENAMES = frozenset({"CLAUDE.md", "README.md", "CHANGELOG.md", "MEMORY.md"})
CONTEXT_CHARS = 1500


def _is_skipped_prompt(text: str) -> bool:
    return text.startswith(("<", "/")) or "[Request interrupted" in text


def _repo_relative(path: str, cwd: str | None, repos: dict[str, str]) -> tuple[str, str] | None:
    p = os.path.normpath(path)
    for name, root in repos.items():
        root = os.path.normpath(root)
        if p.startswith(root + os.sep):
            return name, Path(os.path.relpath(p, root)).as_posix()
    # Worktrees live outside the registered root; resolve via cwd and accept
    # the first repo that has the same relative path.
    if cwd and p.startswith(os.path.normpath(cwd) + os.sep):
        rel = os.path.relpath(p, cwd)
        for name, root in repos.items():
            if os.path.exists(os.path.join(root, rel)):
                return name, Path(rel).as_posix()
    return None


def _iter_turns(path: Path):
    with open(path, errors="replace") as f:
        for line in f:
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if entry.get("type") in ("user", "assistant") and not entry.get("isSidechain"):
                yield entry


def _mine_file(path: Path, repos: dict[str, str]) -> list[dict]:
    cases: list[dict] = []
    current: dict | None = None
    last_text = ""

    def flush() -> None:
        if current and current["edits"]:
            cases.append(current)

    for turn_idx, entry in enumerate(_iter_turns(path)):
        message = entry.get("message") or {}
        if entry["type"] == "user":
            if entry.get("isMeta"):
                continue
            text = _user_prompt_text(message)
            if text is None:
                continue
            flush()
            current = None
            if _is_skipped_prompt(text):
                continue
            current = {
                "id": f"{path.stem[:8]}-{turn_idx}",
                "query": text,
                "session_id": path.stem,
                "timestamp": entry.get("timestamp"),
                "prev_assistant": last_text[-CONTEXT_CHARS:],
                "plan_text": "",
                "edits": [],
            }
            continue
        for block in message.get("content") or []:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "text":
                last_text = block.get("text", "")
                if current is not None and not current["edits"] and len(current["plan_text"]) < CONTEXT_CHARS:
                    joined = f"{current['plan_text']}\n{last_text}" if current["plan_text"] else last_text
                    current["plan_text"] = joined[:CONTEXT_CHARS]
            elif current is not None and block.get("type") == "tool_use" and block.get("name") in EDIT_TOOLS:
                tool_input = block.get("input") or {}
                file_path = tool_input.get("file_path") or tool_input.get("notebook_path")
                located = file_path and _repo_relative(file_path, entry.get("cwd"), repos)
                if located and located not in current["edits"]:
                    current["edits"].append(located)
    flush()
    return cases


def mine_edit_cases(logs_dir: Path, repos: dict[str, str], max_files: int = 6) -> list[dict]:
    """Candidate eval cases: one per prompt whose edits land in a single registered repo.

    Edits to files that no longer exist (unretrievable from today's index) and
    to ``NOISE_FILENAMES`` are dropped before the per-case filters apply.
    """
    logs_dir = Path(logs_dir).expanduser()
    if not logs_dir.is_dir():
        return []
    out: list[dict] = []
    for path in sorted(logs_dir.glob("*/*.jsonl")):
        try:
            raw = _mine_file(path, repos)
        except OSError as e:
            logger.warning("Skipping %s: %s", path, e)
            continue
        for case in raw:
            edits = [
                (repo, rel) for repo, rel in case.pop("edits")
                if Path(rel).name not in NOISE_FILENAMES and (Path(repos[repo]) / rel).exists()
            ]
            if not edits or len(edits) > max_files or len({r for r, _ in edits}) != 1:
                continue
            case["repo"] = edits[0][0]
            case["expected_files"] = [rel for _, rel in edits]
            out.append(case)
    return out
