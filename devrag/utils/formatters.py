from __future__ import annotations

from typing import TYPE_CHECKING

from devrag.types import DocIndexStats, IndexStats, IssueSyncStats, JiraSyncStats, PRSyncStats, SearchResult, SessionSyncStats, SlackSyncStats, SliteSyncStats

if TYPE_CHECKING:
    from devrag.retrieve.freshness import Freshness
    from devrag.retrieve.repo_map import MapFile, MapSymbol, RepoMap


def _located(metadata: dict) -> str:
    """``repo/path`` for a chunk, or just the path when it carries no repo.

    Paths are stored repo-relative, so the repo name is what disambiguates
    ``internal/ingest/roster.go`` across a multi-repo index — it used to be
    implicit in the absolute path.
    """
    file_path = metadata.get("file_path", "")
    repo = metadata.get("repo", "")
    if repo and file_path:
        return f"{repo}/{file_path}"
    return file_path or "unknown"


_CHARS_PER_TOKEN = 4
_MAX_BODY_LINES = 50
# What every result shows, however small the token budget.
_SNIPPET_LINES = 5
_SNIPPET_CHARS = 400
_INDEX_TRUNCATED = "\n# ... (truncated)"


def _header(i: int, r: SearchResult, stale: str = "") -> tuple[list[str], str]:
    """Return a result's heading lines and its code-fence language."""
    md = r.metadata
    chunk_type = md.get("chunk_type", "")
    extra: list[str] = []
    fence = ""
    if "issue_number" in md and chunk_type in ("description", "comment"):
        title = f"[Issue #{md.get('issue_number', '?')}] "
        if chunk_type == "comment":
            title += f"Comment by {md.get('comment_author', '')}"
        else:
            title += f"{md.get('issue_title', '')} (by {md.get('issue_author', '')})"
    elif "ticket_key" in md and chunk_type in ("description", "comment"):
        title = f"[Jira {md.get('ticket_key', '?')}] "
        if chunk_type == "comment":
            title += f"Comment by {md.get('comment_author', '')}"
        else:
            title += md.get("ticket_summary", "")
    elif chunk_type == "session_exchange":
        title = f"[Session {str(md.get('session_id', '?'))[:8]}] {md.get('project_dir', '')}"
        if md.get("git_branch"):
            title += f" ({md['git_branch']})"
        if md.get("timestamp"):
            extra.append(f"*{md['timestamp']}*")
    elif chunk_type in ("slack_thread", "slack_window"):
        kind = "thread" if chunk_type == "slack_thread" else "conversation"
        title = f"[Slack #{md.get('channel_name', '?')}] {kind}"
        participants = md.get("participants", [])
        if participants:
            names = ", ".join(participants) if isinstance(participants, list) else str(participants)
            title += f" ({names})"
    elif chunk_type == "slite_page":
        title = f"[Slite] {md.get('page_title', 'Untitled')}"
        if md.get("section_path"):
            extra.append(f"*Section: {md['section_path']}*")
        if md.get("page_url"):
            extra.append(f"*URL: {md['page_url']}*")
    elif chunk_type in ("diff", "description", "review_comment"):
        fence = "diff"
        file_path = _located(md) if md.get("file_path") else ""
        title = f"[PR #{md.get('pr_number', '?')}] "
        if chunk_type == "review_comment":
            title += f"Review comment by {md.get('reviewer', '')} on {file_path}"
        elif chunk_type == "description":
            title += f"{md.get('pr_title', '')} (by {md.get('pr_author', '')})"
        else:
            title += f"{md.get('pr_title', '')} — {file_path}"
    elif chunk_type == "document":
        section_path = md.get("section_path", "")
        title = f"[{md.get('entity_name', section_path)}] {_located(md)}"
        if section_path:
            extra.append(f"*Section: {section_path}*")
    else:
        fence = md.get("language", "")
        location = _located(md)
        # line_range is a pre-formatted "start-end" string, not a pair —
        # indexing it yields the first two *characters*.
        if md.get("line_range"):
            location += f":{md['line_range']}"
        title = f"{md.get('entity_name', '')} ({location})"
    if stale:
        extra.append(f"*{stale}*")
    return [f"### {i}. {title} `{r.chunk_id}`", *extra], fence


def _render_result(i: int, r: SearchResult, max_lines: int, max_chars: int | None,
                   stale: str = "") -> str:
    """Render one result with its body cut to *max_lines* and *max_chars*."""
    header, fence = _header(i, r, stale)
    text = r.text.strip()
    index_truncated = text.endswith(_INDEX_TRUNCATED)
    lines = text.removesuffix(_INDEX_TRUNCATED).split("\n")
    shown: list[str] = []
    used = 0
    for line in lines[:max_lines]:
        if max_chars is not None and used + len(line) + 1 > max_chars:
            if not shown:
                shown.append(line[:max_chars])
            break
        shown.append(line)
        used += len(line) + 1
    cut = shown != lines
    signature = r.metadata.get("signature", "")
    if cut and signature and not any(signature in line for line in shown):
        shown.append(f"...\n{signature[:_SNIPPET_CHARS]}")
    # Only code can be re-read in full; other chunks end where the index does.
    if cut or (index_truncated and r.metadata.get("entity_type")):
        shown.append(f'# ... (truncated, get_chunk "{r.chunk_id}" for the rest)')
    elif index_truncated:
        shown.append("# ... (truncated)")
    return "\n".join([*header, f"```{fence}", *shown, "```", ""])


def format_search_results(results: list[SearchResult], max_tokens: int = 0,
                          freshness: Freshness | None = None) -> str:
    """Render results, spending *max_tokens* (0 = unlimited) on bodies in rank order.

    Every result keeps its heading and a snippet, so a budget too small for
    those is exceeded.
    """
    if not results:
        return "No results found."
    stale = freshness.stale if freshness else {}
    footer = [freshness.footer] if freshness and freshness.footer else []
    if max_tokens <= 0:
        rendered = [
            _render_result(i, r, _MAX_BODY_LINES, None, stale.get(r.chunk_id, ""))
            for i, r in enumerate(results, 1)
        ]
        return "\n".join(rendered + footer)
    rendered = [
        _render_result(i, r, _SNIPPET_LINES, _SNIPPET_CHARS, stale.get(r.chunk_id, ""))
        for i, r in enumerate(results, 1)
    ]
    spare = max_tokens * _CHARS_PER_TOKEN - len("\n".join(rendered + footer))
    for i, r in enumerate(results, 1):
        if spare <= 0:
            break
        snippet = rendered[i - 1]
        # The marker and signature can overhang, so shrink until it really fits.
        room = spare + min(len(snippet), _SNIPPET_CHARS)
        while room > _SNIPPET_CHARS:
            fuller = _render_result(i, r, _MAX_BODY_LINES, room, stale.get(r.chunk_id, ""))
            over = len(fuller) - len(snippet) - spare
            if over <= 0:
                if len(fuller) > len(snippet):
                    rendered[i - 1] = fuller
                    spare -= len(fuller) - len(snippet)
                break
            room -= over
    return "\n".join(rendered + footer)


def format_chunk(chunk_id: str, found, start_line: int = 0, max_tokens: int = 4000) -> str:
    """Render a `FoundChunk`, paging by *start_line* when it exceeds *max_tokens*."""
    if found is None:
        return f"No chunk with id `{chunk_id}`. Re-run the search: ids change on re-index."
    header, fence = _header(1, found.result)
    head = [header[0].replace("### 1. ", "### ", 1), *header[1:]]
    if found.note:
        head.append(f"*{found.note}*")
    last_line = found.first_line + len(found.lines) - 1
    start = max(start_line, found.first_line)
    if start > last_line:
        return "\n".join([*head, f"This chunk covers lines {found.first_line}-{last_line}."])
    # Room for the closing fence and the continuation line.
    room = max_tokens * _CHARS_PER_TOKEN - len("\n".join(head)) - 120
    shown: list[str] = []
    for line in found.lines[start - found.first_line:]:
        if room < len(line) + 1:
            if not shown:
                shown.append(line[:max(room, _SNIPPET_CHARS)])
            break
        shown.append(line)
        room -= len(line) + 1
    out = [*head, f"```{fence}", *shown, "```"]
    next_line = start + len(shown)
    if next_line <= last_line:
        out.append(f"Lines {start}-{next_line - 1} of {found.first_line}-{last_line}; "
                   f"continue with start_line={next_line} .")
    return "\n".join(out)


# Above this many matches, list locations instead of printing bodies.
_SYMBOL_BODY_LIMIT = 3


def format_symbols(symbol: str, results: list[SearchResult], limit: int = 20,
                   freshness: Freshness | None = None) -> str:
    if not results:
        from devrag.ingest.code_indexer import ENTITY_NODE_TYPES, LANGUAGE_EXTENSIONS
        unsupported = sorted(set(LANGUAGE_EXTENSIONS.values()) - set(ENTITY_NODE_TYPES))
        return (
            f"No definition of `{symbol}` in the index. Names match exactly and are "
            f"case-sensitive. Not indexed by symbol, use search instead: {', '.join(unsupported)}."
        )
    if len(results) <= _SYMBOL_BODY_LIMIT:
        return format_search_results(results, freshness=freshness)
    stale = freshness.stale if freshness else {}
    lines = []
    for r in results[:limit]:
        parent = r.metadata.get("parent_entity", "")
        suffix = f" (in {parent})" if parent else ""
        note = f" *{stale[r.chunk_id]}*" if r.chunk_id in stale else ""
        lines.append(
            f"- {_located(r.metadata)}:{r.metadata.get('line_range', '')}{suffix}: "
            f"`{r.metadata.get('signature', '')}` id `{r.chunk_id}`{note}"
        )
    if len(results) > limit:
        lines.append(f"... {len(results) - limit} more. Narrow with a repo or Parent.name.")
    if freshness and freshness.footer:
        lines.append(freshness.footer)
    return "\n".join(lines)


_MAP_MIN_TOKENS = 50
_MAP_SYMBOLS_PER_FILE = 5
_MAP_MEMBERS_PER_SYMBOL = 8
_MAP_SIGNATURE_CHARS = 100
_MAP_DIRECTORIES = 20
_MAP_DIRECTORY_SHARE = 0.25


def format_repo_map(repo_map: RepoMap, max_tokens: int = 2000, repos: list[str] | None = None,
                    footer: str = "") -> str:
    """Render a repo map in about *max_tokens*, dropping whole files to fit."""
    from devrag.retrieve.repo_map import directory_counts
    files = repo_map.files
    if not files:
        if repo_map.path and repo_map.repo in (repos or []):
            return f"Nothing indexed under `{repo_map.path}` in repo `{repo_map.repo}`."
        what = f"Nothing indexed for repo `{repo_map.repo}`." if repo_map.repo else "Name a repo."
        return f"{what} Indexed repos: {', '.join(repos or []) or 'none'}."

    budget = max(max_tokens, _MAP_MIN_TOKENS) * _CHARS_PER_TOKEN
    where = f"{repo_map.repo}/{repo_map.path}" if repo_map.path else repo_map.repo
    head = f"# {where}: {len(files)} files, {sum(f.symbol_count for f in files)} symbols"
    if len(head) > 100:
        head = head[:97] + "..."
    tail = "... {} more files. Narrow with path."
    room = budget - len(head) - len(tail) - 10 - (len(footer) + 1 if footer else 0)

    lines = [head]
    if len(files) > 1:
        dir_room = int(room * _MAP_DIRECTORY_SHARE)
        for rows in range(_MAP_DIRECTORIES, 0, -1):
            counts = directory_counts(files, repo_map.path, rows)
            block = "\n".join(
                f"- {d + '/' if d else '(root)'} {n} files, {s} symbols" for d, n, s in counts)
            if len(block) + 1 <= dir_room:
                lines.append(block)
                room -= len(block) + 1
                break

    cap = None if len(files) == 1 else _MAP_SYMBOLS_PER_FILE
    shown = 0
    for f in files:
        block = _format_map_file(f, cap)
        if len(block) + 1 > room:
            if len(files) > 1:
                break
            block = _fit_lines(block, room)
        lines.append(block)
        room -= len(block) + 1
        shown += 1
    if shown < len(files):
        lines.append(tail.format(len(files) - shown))
    if footer and len("\n".join([*lines, footer])) <= budget:
        lines.append(footer)
    return "\n".join(lines)


def _format_map_file(f: MapFile, cap: int | None) -> str:
    lines = [f"{f.path} ({f.symbol_count} symbols)"]
    symbols = f.symbols
    if cap and len(symbols) > cap:
        # Types with the most members first, then public before private.
        keep = sorted(symbols, key=lambda s: (-len(s.members), s.name.startswith("_"), s.line))
        symbols = sorted(keep[:cap], key=lambda s: s.line)
    for s in symbols:
        lines.append(_map_line(s))
        if not cap:
            lines += ["  " + _map_line(m) for m in s.members]
        elif s.members:
            names = sorted(dict.fromkeys(m.name for m in s.members), key=lambda n: n.startswith("_"))
            shown = names[:_MAP_MEMBERS_PER_SYMBOL]
            if len(names) > len(shown):
                shown.append(f"+{len(names) - len(shown)}")
            lines[-1] += f" [{', '.join(shown)}]"
    if len(symbols) < len(f.symbols):
        lines.append(f"  ... {len(f.symbols) - len(symbols)} more")
    return "\n".join(lines)


def _map_line(symbol: MapSymbol) -> str:
    return f"  {symbol.line}: {_cut(symbol.signature, _MAP_SIGNATURE_CHARS)}"


def _fit_lines(text: str, room: int) -> str:
    """Cut *text* at a line boundary, saying how many lines were dropped."""
    lines = text.split("\n")
    kept = 0
    used = len("  ... 99999 more lines")
    while kept < len(lines) and used + len(lines[kept]) + 1 <= room:
        used += len(lines[kept]) + 1
        kept += 1
    return "\n".join([*lines[:kept], f"  ... {len(lines) - kept} more lines"])


def _cut(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit - 3] + "..."


def format_index_stats(stats: IndexStats) -> str:
    parts = [
        f"Scanned {stats.files_scanned} files",
        f"Indexed {stats.files_indexed} files ({stats.chunks_created} chunks)",
        f"Skipped {stats.files_skipped} unchanged files",
    ]
    if stats.files_empty:
        parts.append(f"{stats.files_empty} files produced no chunks")
    if stats.files_failed:
        parts.append(f"{stats.files_failed} files failed (see logs)")
    if stats.files_removed:
        parts.append(f"Removed {stats.files_removed} deleted files")
    return ". ".join(parts) + "."


def format_doc_index_stats(stats: DocIndexStats) -> str:
    out = f"Scanned {stats.files_scanned} files. Indexed {stats.files_indexed} files ({stats.chunks_created} chunks)."
    if stats.files_failed:
        out += f" {stats.files_failed} files failed (see logs)."
    return out


def format_repo_doc_stats(stats: DocIndexStats) -> str:
    parts = [f"Docs: indexed {stats.files_indexed} ({stats.chunks_created} chunks)"]
    if stats.files_skipped:
        parts.append(f"skipped {stats.files_skipped} unchanged")
    if stats.files_failed:
        parts.append(f"{stats.files_failed} failed")
    if stats.files_removed:
        parts.append(f"removed {stats.files_removed} deleted")
    return ", ".join(parts) + "."


def format_pr_sync_stats(stats: PRSyncStats) -> str:
    parts = [
        f"Fetched {stats.prs_fetched} PRs",
        f"Indexed {stats.prs_indexed} PRs ({stats.chunks_created} chunks)",
    ]
    if stats.prs_skipped:
        parts.append(f"Skipped {stats.prs_skipped} unchanged PRs")
    return ". ".join(parts) + "."


def format_issue_sync_stats(stats: IssueSyncStats) -> str:
    parts = [
        f"Fetched {stats.issues_fetched} issues",
        f"Indexed {stats.issues_indexed} issues ({stats.chunks_created} chunks)",
    ]
    if stats.issues_skipped:
        parts.append(f"Skipped {stats.issues_skipped} issues (PRs or unchanged)")
    return ". ".join(parts) + "."


def format_slite_sync_stats(stats: SliteSyncStats) -> str:
    parts = [
        f"Fetched {stats.pages_fetched} Slite pages",
        f"Indexed {stats.pages_indexed} pages ({stats.chunks_created} chunks)",
    ]
    if stats.pages_skipped:
        parts.append(f"Skipped {stats.pages_skipped} pages")
    if stats.pages_errored:
        parts.append(f"Errored {stats.pages_errored} pages")
    return ". ".join(parts) + "."


def format_slack_sync_stats(stats: SlackSyncStats) -> str:
    parts = [
        f"Scanned {stats.channels_scanned} Slack channels",
        f"Indexed {stats.threads_indexed} threads + {stats.windows_indexed} windows ({stats.chunks_created} chunks)",
    ]
    if stats.channels_skipped:
        parts.append(f"Skipped {stats.channels_skipped} channels (no new messages)")
    if stats.channels_errored:
        parts.append(f"Errored {stats.channels_errored} channels")
    return ". ".join(parts) + "."


def format_session_sync_stats(stats: SessionSyncStats) -> str:
    parts = [
        f"Scanned {stats.files_scanned} session files",
        f"Indexed {stats.files_indexed} files ({stats.sessions_indexed} sessions, {stats.chunks_created} chunks)",
    ]
    if stats.files_skipped:
        parts.append(f"Skipped {stats.files_skipped} empty files")
    if stats.sessions_removed:
        parts.append(f"Removed {stats.sessions_removed} excluded sessions")
    return ". ".join(parts) + "."


def format_jira_sync_stats(stats: JiraSyncStats) -> str:
    parts = [
        f"Fetched {stats.tickets_fetched} Jira tickets",
        f"Indexed {stats.tickets_indexed} tickets ({stats.chunks_created} chunks)",
    ]
    if stats.tickets_skipped:
        parts.append(f"Skipped {stats.tickets_skipped} tickets")
    return ". ".join(parts) + "."
