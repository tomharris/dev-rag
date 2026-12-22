"""All-repos refresh orchestration.

Walks the registered-repo list and re-indexes each repo in place — code and,
optionally, docs — *without* the destructive full reset that ``reindex --all``
performs. ``sync_github`` then runs an incremental PR and issue sync for every
GitHub repo synced before. Jira, Slite and Slack are never touched.

The iteration is dependency-injected so it can be unit-tested without a real
embedder, vector store, or metadata DB. The CLI command and MCP tool are thin
wrappers that build the real dependencies and pass them in.
"""
from __future__ import annotations

import os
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


@dataclass
class GitHubSyncSummary:
    """Outcome of the PR and issue syncs in a refresh."""

    synced: int = 0
    failed: int = 0
    skipped: int = 0

    def footer(self) -> str:
        if not (self.synced or self.failed or self.skipped):
            return ""
        text = f"Ran {self.synced} GitHub sync(s)"
        if self.failed:
            text += f", failed {self.failed}"
        if self.skipped:
            text += f", skipped {self.skipped} (no token)"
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
        return clear_checkout(clear_store, meta, name, keep_registry=True)

    return refresh_all_repos(
        repos, meta=meta, index_repo=scan, index_repo_docs=scan_docs if docs else None,
        remove_repo=clear if clear_store else None, lock=lock, full=full, log=log,
    )


def has_github_sources(meta) -> bool:
    return bool(meta.get_sync_cursors("pr") or meta.get_sync_cursors("issue"))


def sync_github(store, meta, embedder, sparse, config, log) -> GitHubSyncSummary:
    """Incrementally sync PRs and issues for each GitHub repo that has a cursor.

    A cursor exists once ``index prs`` / ``index issues`` has succeeded, so repos
    that were never synced are not pulled in. One failed sync doesn't stop the rest.
    """
    from devrag.ingest.issue_indexer import IssueIndexer
    from devrag.ingest.pr_indexer import PRIndexer
    from devrag.utils.formatters import format_issue_sync_stats, format_pr_sync_stats
    from devrag.utils.github import GitHubClient
    from devrag.utils.http import resolve_verify

    def pr_indexer(client):
        return PRIndexer(store, meta, embedder, sparse, client,
                         chunk_max_tokens=config.prs.chunk_max_tokens)

    def issue_indexer(client):
        return IssueIndexer(store, meta, embedder, sparse, client,
                            chunk_max_tokens=config.issues.chunk_max_tokens,
                            include_labels=config.issues.include_labels,
                            exclude_labels=config.issues.exclude_labels)

    summary = GitHubSyncSummary()
    for source, label, token_env, build, render in (
        ("pr", "PRs", config.prs.github_token_env, pr_indexer, format_pr_sync_stats),
        ("issue", "issues", config.issues.github_token_env, issue_indexer, format_issue_sync_stats),
    ):
        repos = sorted(meta.get_sync_cursors(source))
        if not repos:
            continue
        token = os.environ.get(token_env)
        if not token:
            summary.skipped += len(repos)
            log(f"⚠ skipping GitHub {label}: {token_env} environment variable not set.")
            continue
        client = GitHubClient(token=token, verify=resolve_verify(config.network.ca_bundle))
        try:
            indexer = build(client)
            for repo in repos:
                log(f"Syncing {label} for {repo}...")
                try:
                    log(render(indexer.sync(repo)))
                except Exception as exc:
                    summary.failed += 1
                    log(f"Failed to sync {label} for {repo}: {exc}")
                else:
                    summary.synced += 1
        finally:
            client.close()
    return summary


def clear_checkout(store, meta, name, *, keep_registry=False):
    ids = meta.repo_chunk_ids(name)
    if ids:
        store.delete("code_chunks", ids)
        store.delete("documents", ids)
    meta.remove_repo(name, keep_registry=keep_registry)
    return len(ids)


def remove_checkout(store, meta, name):
    from devrag.utils.locks import repo_lock

    with repo_lock(name):
        count = clear_checkout(store, meta, name)
    return f"Removed repo '{name}' ({count} chunks deleted)."


def registered_checkout(meta, name):
    repos = dict(meta.get_all_repos())
    if name not in repos:
        raise ValueError(f"Repo '{name}' not found. Registered repos: {', '.join(repos) or '(none)'}")
    path = repos[name]
    if not Path(path).is_dir():
        meta.skip_attempt(name, path)
        raise ValueError(f"Directory not found: {path}")
    return name, path


class RepositoryService:
    """Shared CLI and MCP operations within the writer lock."""

    def __init__(self, store, meta, embedder, sparse, config):
        from devrag.ingest.code_indexer import CodeIndexer
        from devrag.ingest.doc_indexer import DocIndexer

        self.store = store
        self.meta = meta
        self.embedder = embedder
        self.sparse = sparse
        self.config = config
        self.code = CodeIndexer(store, meta, embedder, sparse, config.code)
        self.docs = DocIndexer(store, meta, embedder, sparse, config) if config.code.index_docs else None
        self.exclude = config.code.exclude_patterns

    def run(self, repos, log, *, full=False, docs=True, clear=False, queued=False):
        from devrag.utils.locks import repo_lock

        return refresh_checkouts(
            repos, self.meta, self.code, self.docs if docs else None, log=log,
            lock=None if queued else repo_lock, full=full,
            clear_store=self.store if clear else None, exclude_patterns=self.exclude,
        )

    def sync_github(self, log):
        return sync_github(self.store, self.meta, self.embedder, self.sparse, self.config, log)
