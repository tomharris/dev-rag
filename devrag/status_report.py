"""Per-source breakdown for ``devrag status`` and the MCP ``status()`` tool."""
from __future__ import annotations

import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from devrag.utils.github import bare_repo_name

# Worktree-per-ticket workflows create a project dir per session.
MAX_SESSION_PROJECTS = 10

# Project dirs are cwd paths with "/" and "." encoded as "-". A Claude Code
# worktree (<repo>/.claude/worktrees/<name>) groups under its repo; any other
# .../worktrees/<name> groups under the worktrees dir.
_CLAUDE_WORKTREE = re.compile(r"^(.+?)--claude-worktrees-.+$")
_WORKTREE = re.compile(r"^(.+?-worktrees)-.+$")


def source_breakdown_lines(meta, store, config, repos: list[str]) -> list[str]:
    return [
        *_github_lines("PRs", "PR", meta, "pr", repos,
                       {"diffs": store.count("pr_diffs"),
                        "discussions": store.count("pr_discussions")}),
        *_github_lines("Issues", "issue", meta, "issue", repos,
                       {"descriptions": store.count("issue_descriptions"),
                        "discussions": store.count("issue_discussions")}),
        *_jira_lines(meta, config,
                     {"descriptions": store.count("jira_descriptions"),
                      "discussions": store.count("jira_discussions")}),
        *_slack_lines(meta, store, config, store.count("slack_messages")),
        *_session_lines(meta, config, store.count("session_logs")),
    ]


def _header(title: str, keys: int, unit: str, counts: dict[str, int]) -> str:
    total = sum(counts.values())
    if not keys and not total:
        return f"{title}: not synced"
    parts = ", ".join(f"{name} {n}" for name, n in counts.items())
    detail = f" ({parts})" if len(counts) > 1 else ""
    return f"{title}: {keys} {_plural(keys, unit)}, {total} chunks{detail}"


def _github_lines(title, item, meta, source, repos, counts):
    breakdown = meta.get_source_breakdown(source)
    cursors = meta.get_sync_cursors(source)
    slugs = sorted(set(breakdown) | set(cursors))
    lines = [_header(title, len(slugs), "repo", counts)]
    for slug in slugs:
        items, chunks = breakdown.get(slug, (0, 0))
        lines.append(f"  {slug}: {items} {_plural(items, item)}, {chunks} chunks, "
                     f"{_synced(cursors.get(slug))}")
    synced = {bare_repo_name(s) for s in slugs}
    missing = [r for r in repos if r not in synced]
    if missing:
        lines.append(f"  Not synced: {', '.join(missing)}")
    return lines


def _jira_lines(meta, config, counts):
    breakdown = meta.get_source_breakdown("jira")
    cursors = meta.get_sync_cursors("jira")
    instance = config.jira.instance_url
    configured_cursor = None
    if instance:
        from devrag.ingest.jira_indexer import _make_cursor_key
        configured_cursor = cursors.get(_make_cursor_key(instance, config.jira.jql))
    instances = sorted(set(breakdown) | ({instance} if instance else set()))
    lines = [_header("Jira", len(breakdown), "instance", counts)]
    for url in instances:
        items, chunks = breakdown.get(url, (0, 0))
        cursor = configured_cursor if url == instance else None
        lines.append(f"  {url}: {items} {_plural(items, 'ticket')}, {chunks} chunks, "
                     f"{_synced(cursor)}")
    return lines


def _slack_lines(meta, store, config, total):
    breakdown = meta.get_source_breakdown("slack")
    cursors = meta.get_sync_cursors("slack")
    channels = sorted(set(breakdown) | set(cursors) | set(config.slack.channel_ids))
    synced = set(breakdown) | set(cursors)
    lines = [_header("Slack", len(synced), "channel", {"messages": total})]
    for channel in channels:
        _, chunks = breakdown.get(channel, (0, 0))
        name = _channel_name(store, channel)
        label = f"#{name} ({channel})" if name else channel
        lines.append(f"  {label}: {chunks} chunks, {_synced(cursors.get(channel))}")
    return lines


def _channel_name(store, channel_id: str) -> str:
    result = store.fetch_by_filter("slack_messages", {"channel_id": channel_id},
                                   limit=1, fields=["channel_name"])
    return result.metadatas[0].get("channel_name", "") if result.metadatas else ""


def _session_lines(meta, config, total):
    from devrag.ingest.session_indexer import CURSOR_KEY, is_excluded_project, session_project
    indexed = set(meta.get_source_breakdown("session"))
    cursor = meta.get_sync_cursors("session").get(CURSOR_KEY)
    logs_dir = Path(config.sessions.logs_dir).expanduser()
    on_disk: Counter[str] = Counter()
    found: Counter[str] = Counter()
    worktrees: dict[str, set[str]] = {}
    if logs_dir.is_dir():
        for path in logs_dir.rglob("*.jsonl"):
            dirname = session_project(path, logs_dir)
            if is_excluded_project(dirname, config.sessions.exclude_patterns):
                continue
            project = _session_project(dirname)
            on_disk[project] += 1
            found[project] += path.stem in indexed
            if project != dirname:
                worktrees.setdefault(project, set()).add(dirname)
    if not indexed and not total:
        head = "Sessions: not synced"
    else:
        head = (f"Sessions: {len(indexed)} {_plural(len(indexed), 'session')}, "
                f"{total} chunks, {_synced(cursor)}")
    lines = [head]
    if not logs_dir.is_dir():
        lines.append(f"  {logs_dir}: not found")
    ranked = sorted(on_disk.items(), key=lambda kv: (-kv[1], kv[0]))
    for project, count in ranked[:MAX_SESSION_PROJECTS]:
        line = f"  {project}: {found[project]} of {count} sessions indexed"
        if n := len(worktrees.get(project, ())):
            line += f", {n} {_plural(n, 'worktree')}"
        lines.append(line)
    rest = ranked[MAX_SESSION_PROJECTS:]
    if rest:
        rest_found = sum(found[p] for p, _ in rest)
        rest_total = sum(n for _, n in rest)
        lines.append(f"  ... {len(rest)} more {_plural(len(rest), 'project')}: "
                     f"{rest_found} of {rest_total} sessions indexed")
    return lines


def _session_project(dirname: str) -> str:
    if m := _CLAUDE_WORKTREE.match(dirname):
        return m.group(1)
    if m := _WORKTREE.match(dirname):
        return m.group(1)
    return dirname


def _synced(cursor: str | None) -> str:
    if not cursor:
        return "never synced"
    return f"synced through {_cursor_time(cursor)}"


def _cursor_time(cursor: str) -> str:
    """Render a cursor: ISO (GitHub), Jira ``Y/m/d H:M``, or epoch seconds (Slack, sessions)."""
    try:
        when = datetime.fromtimestamp(float(cursor), tz=timezone.utc)
    except ValueError:
        try:
            when = datetime.fromisoformat(cursor.replace("/", "-"))
        except ValueError:
            return cursor
        if when.tzinfo is not None:
            when = when.astimezone(timezone.utc)
    return when.strftime("%Y-%m-%d %H:%M")


def _plural(n: int, word: str) -> str:
    return word if n == 1 else f"{word}s"
