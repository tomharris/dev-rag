"""All-repos refresh orchestration.

Walks the registered-repo list and re-indexes each repo in place — code and,
optionally, docs — *without* the destructive full reset that ``reindex --all``
performs. External sync cursors (PRs/issues/Jira/Slite/Slack) are never touched.

The iteration is dependency-injected so it can be unit-tested without a real
embedder, vector store, or metadata DB. The CLI command and MCP tool are thin
wrappers that build the real dependencies and pass them in.
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path

from typing import Callable, ContextManager, Optional

from devrag.utils.git import head_commit


@dataclass
class RefreshSummary:
    """Outcome of a refresh sweep."""

    refreshed: int = 0
    partial: int = 0
    files_failed: int = 0
    aborted: int = 0
    skipped: int = 0
    skipped_repos: list[tuple[str, str]] = field(default_factory=list)

    def footer(self) -> str:
        text = f"Refreshed {self.refreshed} repo(s)"
        if self.partial:
            unit = "file" if self.files_failed == 1 else "files"
            text += f", partial {self.partial} ({self.files_failed} {unit} failed)"
        if self.aborted:
            text += f", failed {self.aborted}"
        if self.skipped:
            text += f", skipped {self.skipped} (missing directories)"
        return text + "."


def refresh_all_repos(
    repos: list[tuple[str, str]],
    *,
    index_repo: Callable[[Path, str, bool], object],
    index_repo_docs: Optional[Callable[[Path, str, bool], object]] = None,
    remove_repo: Optional[Callable[[str], int]] = None,
    lock: Optional[Callable[[str], ContextManager]] = None,
    full: bool = False,
    meta=None,
    log: Optional[Callable[[str], None]] = None,
) -> RefreshSummary:
    """Re-index every registered repo, skipping those whose directory is gone.

    Args:
        repos: ``(name, path)`` pairs, e.g. from ``MetadataDB.get_all_repos()``.
        index_repo: Called as ``index_repo(repo_dir, name, incremental)`` to
            (re-)index a repo's code.
        index_repo_docs: Optional; called the same way to index a repo's docs.
            Pass ``None`` to skip docs (e.g. when ``code.index_docs`` is off).
        remove_repo: Optional; called as ``remove_repo(name)`` before a ``full``
            re-index to clear the repo's existing chunks. Ignored when not
            ``full``. Returns the chunk count removed (used only for logging).
        lock: Optional; ``lock(name)`` is held while each repo is indexed.
        full: When ``True``, remove each repo's chunks then re-index
            non-incrementally; otherwise incremental (file-hash skip) re-index.
        log: Optional progress sink, called with human-readable lines.

    Returns:
        A :class:`RefreshSummary` counting refreshed and skipped repos.

    A missing repo directory is skipped (and counted) rather than aborting the
    sweep — a missing dir may be a temporarily unmounted drive, so pruning the
    registry stays the explicit job of ``index remove-repo``.
    """
    emit = log or (lambda _msg: None)
    incremental = not full
    summary = RefreshSummary()

    for name, path in repos:
        repo_dir = Path(path)
        if not repo_dir.is_dir():
            if meta:
                meta.skip_attempt(name, path)
            emit(
                f"⚠ skipping {name}: directory not found at {path} "
                f"(run 'devrag index remove-repo {name}' to drop it)"
            )
            summary.skipped += 1
            summary.skipped_repos.append((name, path))
            continue

        with lock(name) if lock is not None else nullcontext():
            commit = head_commit(repo_dir) if meta else ""
            if meta:
                meta.begin_attempt(name, path)
            failed = 0
            try:
                if full and remove_repo is not None:
                    removed = remove_repo(name)
                    emit(f"Cleared {removed} chunks for '{name}'.")
                emit(f"{'Re-indexing' if full else 'Refreshing'} {name} ({path})...")
                for stage in (index_repo, index_repo_docs):
                    if stage is not None:
                        stats = stage(repo_dir, name, incremental)
                        failed += getattr(stats, "files_failed", 0)
            except Exception as exc:
                if meta:
                    meta.finish_attempt(name, commit, failed, aborted=True)
                summary.aborted += 1
                emit(f"Failed to refresh {name}: {exc}")
                continue
            if meta:
                meta.finish_attempt(name, commit, failed)
            if failed:
                summary.partial += 1
                summary.files_failed += failed
                unit = "file" if failed == 1 else "files"
                emit(f"{name} partial ({failed} {unit} failed)")
            else:
                summary.refreshed += 1

    return summary


def refresh_checkouts(repos, meta, code, docs, *, log, lock=None, full=False,
                      clear_store=None, exclude_patterns=None):
    """Share attempt tracking and output across direct indexing, refresh and reindex."""
    from devrag.utils.formatters import format_index_stats, format_repo_doc_stats

    def scan(path, name, incremental):
        stats = code.scan(path, name, incremental)
        log(format_index_stats(stats))
        return stats

    def scan_docs(path, name, incremental):
        stats = docs.index_repo_docs(path, name, incremental, exclude_patterns=exclude_patterns)
        log(format_repo_doc_stats(stats))
        return stats

    def clear(name):
        ids = meta.repo_chunk_ids(name)
        if ids:
            clear_store.delete("code_chunks", ids)
            clear_store.delete("documents", ids)
        meta.remove_repo(name, keep_registry=True)
        return len(ids)

    return refresh_all_repos(
        repos, meta=meta, index_repo=scan, index_repo_docs=scan_docs if docs else None,
        remove_repo=clear if clear_store else None, lock=lock, full=full, log=log,
    )
