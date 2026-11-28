from __future__ import annotations

from devrag.types import DocIndexStats, IndexStats, IssueSyncStats, JiraSyncStats, PRSyncStats, SearchResult, SessionSyncStats, SlackSyncStats, SliteSyncStats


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


def format_search_results(results: list[SearchResult]) -> str:
    if not results:
        return "No results found."
    lines: list[str] = []
    for i, r in enumerate(results, 1):
        chunk_type = r.metadata.get("chunk_type", "")
        if "issue_number" in r.metadata and chunk_type in ("description", "comment"):
            issue_num = r.metadata.get("issue_number", "?")
            issue_title = r.metadata.get("issue_title", "")
            if chunk_type == "comment":
                comment_author = r.metadata.get("comment_author", "")
                lines.append(f"### {i}. [Issue #{issue_num}] Comment by {comment_author}")
            else:
                issue_author = r.metadata.get("issue_author", "")
                lines.append(f"### {i}. [Issue #{issue_num}] {issue_title} (by {issue_author})")
            lines.append("```")
            text_lines = r.text.strip().split("\n")
            preview = "\n".join(text_lines[:50])
            if len(text_lines) > 50:
                preview += "\n# ... (truncated)"
            lines.append(preview)
            lines.append("```")
            lines.append("")
        elif "ticket_key" in r.metadata and chunk_type in ("description", "comment"):
            ticket_key = r.metadata.get("ticket_key", "?")
            ticket_summary = r.metadata.get("ticket_summary", "")
            if chunk_type == "comment":
                comment_author = r.metadata.get("comment_author", "")
                lines.append(f"### {i}. [Jira {ticket_key}] Comment by {comment_author}")
            else:
                lines.append(f"### {i}. [Jira {ticket_key}] {ticket_summary}")
            lines.append("```")
            text_lines = r.text.strip().split("\n")
            preview = "\n".join(text_lines[:50])
            if len(text_lines) > 50:
                preview += "\n# ... (truncated)"
            lines.append(preview)
            lines.append("```")
            lines.append("")
        elif chunk_type == "session_exchange":
            session_id = r.metadata.get("session_id", "?")
            project_dir = r.metadata.get("project_dir", "")
            timestamp = r.metadata.get("timestamp", "")
            git_branch = r.metadata.get("git_branch", "")
            header = f"### {i}. [Session {str(session_id)[:8]}] {project_dir}"
            if git_branch:
                header += f" ({git_branch})"
            lines.append(header)
            if timestamp:
                lines.append(f"*{timestamp}*")
            lines.append("```")
            text_lines = r.text.strip().split("\n")
            preview = "\n".join(text_lines[:50])
            if len(text_lines) > 50:
                preview += "\n# ... (truncated)"
            lines.append(preview)
            lines.append("```")
            lines.append("")
        elif chunk_type in ("slack_thread", "slack_window"):
            channel_name = r.metadata.get("channel_name", "?")
            participants = r.metadata.get("participants", [])
            kind = "thread" if chunk_type == "slack_thread" else "conversation"
            header = f"### {i}. [Slack #{channel_name}] {kind}"
            if participants:
                names = ", ".join(participants) if isinstance(participants, list) else str(participants)
                header += f" ({names})"
            lines.append(header)
            lines.append("```")
            text_lines = r.text.strip().split("\n")
            preview = "\n".join(text_lines[:50])
            if len(text_lines) > 50:
                preview += "\n# ... (truncated)"
            lines.append(preview)
            lines.append("```")
            lines.append("")
        elif chunk_type == "slite_page":
            page_title = r.metadata.get("page_title", "Untitled")
            section_path = r.metadata.get("section_path", "")
            page_url = r.metadata.get("page_url", "")
            lines.append(f"### {i}. [Slite] {page_title}")
            if section_path:
                lines.append(f"*Section: {section_path}*")
            if page_url:
                lines.append(f"*URL: {page_url}*")
            lines.append("```")
            text_lines = r.text.strip().split("\n")
            preview = "\n".join(text_lines[:50])
            if len(text_lines) > 50:
                preview += "\n# ... (truncated)"
            lines.append(preview)
            lines.append("```")
            lines.append("")
        elif chunk_type in ("diff", "description", "review_comment"):
            pr_num = r.metadata.get("pr_number", "?")
            pr_title = r.metadata.get("pr_title", "")
            file_path = _located(r.metadata) if r.metadata.get("file_path") else ""
            if chunk_type == "review_comment":
                reviewer = r.metadata.get("reviewer", "")
                lines.append(f"### {i}. [PR #{pr_num}] Review comment by {reviewer} on {file_path}")
            elif chunk_type == "description":
                pr_author = r.metadata.get("pr_author", "")
                lines.append(f"### {i}. [PR #{pr_num}] {pr_title} (by {pr_author})")
            else:
                lines.append(f"### {i}. [PR #{pr_num}] {pr_title} — {file_path}")
            lines.append("```diff")
            text_lines = r.text.strip().split("\n")
            preview = "\n".join(text_lines[:50])
            if len(text_lines) > 50:
                preview += "\n# ... (truncated)"
            lines.append(preview)
            lines.append("```")
            lines.append("")
        elif chunk_type == "document":
            file_path = _located(r.metadata)
            section_path = r.metadata.get("section_path", "")
            entity_name = r.metadata.get("entity_name", section_path)
            lines.append(f"### {i}. [{entity_name}] {file_path}")
            if section_path:
                lines.append(f"*Section: {section_path}*")
            lines.append("```")
            text_lines = r.text.strip().split("\n")
            preview = "\n".join(text_lines[:50])
            if len(text_lines) > 50:
                preview += "\n# ... (truncated)"
            lines.append(preview)
            lines.append("```")
            lines.append("")
        else:
            file_path = _located(r.metadata)
            # line_range is a pre-formatted "start-end" string, not a pair —
            # indexing it yields the first two *characters*.
            line_range = r.metadata.get("line_range", "")
            entity_name = r.metadata.get("entity_name", "")
            language = r.metadata.get("language", "")
            location = file_path
            if line_range:
                location += f":{line_range}"
            lines.append(f"### {i}. {entity_name} ({location})")
            lines.append(f"```{language}")
            text_lines = r.text.strip().split("\n")
            preview = "\n".join(text_lines[:50])
            if len(text_lines) > 50:
                preview += "\n# ... (truncated)"
            lines.append(preview)
            lines.append("```")
            lines.append("")
    return "\n".join(lines)


# Above this many matches, list locations instead of printing bodies.
_SYMBOL_BODY_LIMIT = 3


def format_symbols(symbol: str, results: list[SearchResult], limit: int = 20) -> str:
    if not results:
        from devrag.ingest.code_indexer import ENTITY_NODE_TYPES, LANGUAGE_EXTENSIONS
        unsupported = sorted(set(LANGUAGE_EXTENSIONS.values()) - set(ENTITY_NODE_TYPES))
        return (
            f"No definition of `{symbol}` in the index. Names match exactly and are "
            f"case-sensitive. Not indexed by symbol, use search instead: {', '.join(unsupported)}."
        )
    if len(results) <= _SYMBOL_BODY_LIMIT:
        return format_search_results(results)
    lines = []
    for r in results[:limit]:
        parent = r.metadata.get("parent_entity", "")
        suffix = f" (in {parent})" if parent else ""
        lines.append(
            f"- {_located(r.metadata)}:{r.metadata.get('line_range', '')}{suffix}: "
            f"`{r.metadata.get('signature', '')}`"
        )
    if len(results) > limit:
        lines.append(f"... {len(results) - limit} more. Narrow with a repo or Parent.name.")
    return "\n".join(lines)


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
    return ". ".join(parts) + "."


def format_jira_sync_stats(stats: JiraSyncStats) -> str:
    parts = [
        f"Fetched {stats.tickets_fetched} Jira tickets",
        f"Indexed {stats.tickets_indexed} tickets ({stats.chunks_created} chunks)",
    ]
    if stats.tickets_skipped:
        parts.append(f"Skipped {stats.tickets_skipped} tickets")
    return ". ".join(parts) + "."
