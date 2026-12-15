from __future__ import annotations
import os
import re
from pathlib import Path
import typer

from devrag.utils.http import resolve_verify

_SINCE_PATTERN = re.compile(r"(\d+)d")


def _parse_since(since: str | None) -> int | None:
    """Parse a lookback period like ``90d`` into a day count.

    Every ``--since`` option shares this so a typo produces a proper usage error
    (exit code 2) rather than a raw ``ValueError`` traceback. The old
    ``int(since.rstrip("d"))`` stripped only trailing ``d``s, so ``90days``,
    ``3w`` and ``abc`` all crashed — and ``90dd`` was silently accepted as 90.

    Callers invoke this *before* building the store or loading embedding models,
    so a bad value fails instantly instead of after the startup cost.
    """
    if not since:
        return None
    match = _SINCE_PATTERN.fullmatch(since.strip())
    if not match:
        raise typer.BadParameter(
            f"invalid --since value {since!r}; expected a day count like '90d'"
        )
    return int(match.group(1))


app = typer.Typer(name="devrag", help="Local RAG system for developer teams.")
index_app = typer.Typer(help="Index code, docs, or PRs.")
config_app = typer.Typer(help="Manage configuration.")
hooks_app = typer.Typer(help="Manage git hooks that refresh the index.")
auth_app = typer.Typer(help="Obtain credentials for external sources.")
app.add_typer(index_app, name="index")
app.add_typer(config_app, name="config")
app.add_typer(auth_app, name="auth")
app.add_typer(hooks_app, name="hooks")


def _make_embedder(config):
    from devrag.ingest.embedder import OllamaEmbedder
    return OllamaEmbedder(
        model=config.embedding.model, ollama_url=config.embedding.ollama_url,
        batch_size=config.embedding.batch_size, max_tokens=config.embedding.max_tokens,
        use_task_prefixes=config.embedding.task_prefixes,
    )


def _make_sparse_encoder(config):
    from devrag.ingest.model_bundle import ensure_models, resolve_fastembed_cache_dir
    from devrag.ingest.sparse_encoder import BM25SparseEncoder
    ensure_models(config)
    return BM25SparseEncoder(
        model_name=config.sparse_embedding.model,
        batch_size=config.sparse_embedding.batch_size,
        cache_dir=str(resolve_fastembed_cache_dir(config)),
        split_identifiers=config.sparse_embedding.split_identifiers,
    )


def _get_search_components():
    from devrag.config import load_config
    from devrag.retrieve.hybrid_search import HybridSearch
    from devrag.retrieve.reranker import build_reranker
    from devrag.stores.qdrant_store import QdrantStore
    config = load_config(project_dir=Path.cwd())
    store = QdrantStore.from_config(config)
    embedder = _make_embedder(config)
    sparse_encoder = _make_sparse_encoder(config)
    hybrid = HybridSearch(store, embedder, sparse_encoder)
    reranker = build_reranker(config) if config.retrieval.rerank else None
    return hybrid, reranker, config


@app.command("download-models")
def download_models(
    force: bool = typer.Option(False, "--force", help="Re-download even if models are already cached"),
    url: str = typer.Option("", "--url", help="One-off override of the bundle URL"),
):
    """Download the reranker + BM25 model bundle into the local caches."""
    from devrag.config import load_config
    from devrag.ingest.model_bundle import download_bundle
    config = load_config(project_dir=Path.cwd())
    if url:
        config.network.model_bundle_url = url
    typer.echo("Downloading DevRAG model bundle...")
    download_bundle(config, force=force)
    typer.echo("Models ready.")


@app.command()
def search(
    query: str = typer.Argument(..., help="Search query text"),
    scope: str = typer.Option("all", help="Scope: all, code, prs, issues, jira, slite, slack, docs, sessions"),
    top_k: int = typer.Option(0, help="Number of results (0 = use configured default)"),
    repo: str = typer.Option("", help="Filter by repo name"),
    chunk_type: str = typer.Option("", "--chunk-type", help="Filter by chunk_type (e.g. diff, description, comment, slite_page, document, session_exchange)"),
    pr_number: int = typer.Option(0, "--pr-number", help="Filter to a specific PR number"),
    issue_number: int = typer.Option(0, "--issue-number", help="Filter to a specific issue number"),
    ticket_key: str = typer.Option("", "--ticket-key", help="Filter by Jira ticket key"),
    page_id: str = typer.Option("", "--page-id", help="Filter by Slite page id"),
    session_id: str = typer.Option("", "--session-id", help="Filter by Claude Code session UUID"),
    channel_id: str = typer.Option("", "--channel", help="Filter by Slack channel id"),
    file_path: str = typer.Option("", "--file-path", help="Exact file path match"),
    expand: bool | None = typer.Option(None, "--expand/--no-expand", help="Pull in PRs that touched a top code hit (and vice versa); default follows config"),
    max_tokens: int = typer.Option(0, "--max-tokens", help="Approximate output size (0 = configured default)"),
):
    """Search code, PRs, issues, and docs."""
    # embed_query() rejects blank text (a zero vector would match arbitrarily),
    # so catch it here as a usage error instead of a ValueError traceback.
    if not query.strip():
        raise typer.BadParameter("query must not be empty", param_hint="QUERY")
    from devrag.retrieve.freshness import check_freshness
    from devrag.retrieve.hybrid_search import search_rank_dedupe
    from devrag.retrieve.metrics import log_search
    from devrag.retrieve.query_router import QueryRouter
    from devrag.stores.metadata_db import MetadataDB
    from devrag.utils.formatters import format_search_results
    from devrag.utils.git import infer_repo
    hybrid, reranker, config = _get_search_components()
    final_k = top_k if top_k > 0 else config.retrieval.final_k
    router = QueryRouter()
    where: dict = {}
    if repo:
        where["repo"] = repo
    if chunk_type:
        where["chunk_type"] = chunk_type
    if pr_number:
        where["pr_number"] = pr_number
    if issue_number:
        where["issue_number"] = issue_number
    if ticket_key:
        where["ticket_key"] = ticket_key
    if page_id:
        where["page_id"] = page_id
    if session_id:
        where["session_id"] = session_id
    if channel_id:
        where["channel_id"] = channel_id
    if file_path:
        where["file_path"] = file_path
    collections = router.route(query, scope=scope, filters=where)
    meta = MetadataDB(str(Path("~/.local/share/devrag").expanduser() / "metadata.db"))
    prefer_repo = ""
    if not repo and config.retrieval.repo_boost:
        prefer_repo = infer_repo(Path.cwd(), meta.get_all_repos())
    timings: dict = {}
    # None follows config; an explicit --expand overrides it. An explicit
    # --scope always wins, since expansion crosses collections.
    results = search_rank_dedupe(hybrid, reranker, query, collections, where or None, config,
                                 final_k, prefer_repo, timings=timings,
                                 expand=False if scope != "all" else expand)
    if config.retrieval.log_queries:
        log_search(meta, query, collections, router.classify(query, scope=scope, filters=where),
                   timings, len(results))
    typer.echo(format_search_results(results, max_tokens or config.retrieval.max_result_tokens,
                                     check_freshness(results, meta)))


@app.command()
def symbol(
    name: str = typer.Argument(..., help="Exact symbol name, optionally qualified (Parent.name)"),
    repo: str = typer.Option("", help="Filter by repo name"),
):
    """Find where a symbol is defined, by exact name."""
    from devrag.config import load_config
    from devrag.retrieve.freshness import check_freshness
    from devrag.retrieve.symbols import find_symbol
    from devrag.stores.metadata_db import MetadataDB
    from devrag.stores.qdrant_store import QdrantStore
    from devrag.utils.formatters import format_symbols
    from devrag.utils.git import infer_repo
    store = QdrantStore.from_config(load_config(project_dir=Path.cwd()))
    meta = MetadataDB(str(Path("~/.local/share/devrag").expanduser() / "metadata.db"))
    prefer_repo = "" if repo else infer_repo(Path.cwd(), meta.get_all_repos())
    results = find_symbol(store, name, repo=repo, prefer_repo=prefer_repo)
    typer.echo(format_symbols(name, results, freshness=check_freshness(results, meta)))


@app.command("map")
def repo_map(
    path: str = typer.Argument("", help="Directory or file inside the repo"),
    repo: str = typer.Option("", help="Repo name (default: the current directory's repo)"),
    max_tokens: int = typer.Option(2000, "--max-tokens", help="Approximate output size"),
):
    """Outline a repo: directories, and the largest files with their symbols."""
    from devrag.config import load_config
    from devrag.retrieve.freshness import describe_index
    from devrag.retrieve.repo_map import build_repo_map
    from devrag.stores.metadata_db import MetadataDB
    from devrag.stores.qdrant_store import QdrantStore
    from devrag.utils.formatters import format_repo_map
    from devrag.utils.git import infer_repo
    store = QdrantStore.from_config(load_config(project_dir=Path.cwd()))
    meta = MetadataDB(str(Path("~/.local/share/devrag").expanduser() / "metadata.db"))
    states = meta.get_repo_states()
    repo = repo or infer_repo(Path.cwd(), meta.get_all_repos())
    typer.echo(format_repo_map(
        build_repo_map(store, repo, path), max_tokens=max_tokens, repos=sorted(states),
        footer=f"*Index: {repo} {describe_index(states[repo])}*" if repo in states else ""))


@app.command()
def chunk(
    chunk_id: str = typer.Argument(..., help="Chunk id, as shown in search results"),
    start_line: int = typer.Option(0, "--start-line", help="File line to start from"),
    max_tokens: int = typer.Option(4000, "--max-tokens", help="Approximate output size"),
):
    """Print one search result in full."""
    from devrag.config import load_config
    from devrag.retrieve.chunk_lookup import get_chunk
    from devrag.stores.metadata_db import MetadataDB
    from devrag.stores.qdrant_store import QdrantStore
    from devrag.utils.formatters import format_chunk
    store = QdrantStore.from_config(load_config(project_dir=Path.cwd()))
    meta = MetadataDB(str(Path("~/.local/share/devrag").expanduser() / "metadata.db"))
    typer.echo(format_chunk(chunk_id, get_chunk(store, meta, chunk_id),
                            start_line=start_line, max_tokens=max_tokens))


@index_app.command("repo")
def index_repo(
    path: str = typer.Argument(".", help="Path to repository"),
    full: bool = typer.Option(False, "--full", help="Full re-index (skip incremental)"),
    name: str = typer.Option("", "--name", help="Repo name (default: directory name)"),
    docs: bool = typer.Option(True, "--docs/--no-docs", help="Also index the repo's docs (md/txt/rst/…) into the documents collection"),
):
    """Index a local code repository (and, by default, its docs)."""
    from devrag.config import load_config
    from devrag.ingest.code_indexer import CodeIndexer
    from devrag.ingest.doc_indexer import DocIndexer
    from devrag.stores.qdrant_store import QdrantStore
    from devrag.stores.metadata_db import MetadataDB
    from devrag.utils.formatters import format_index_stats, format_repo_doc_stats
    from devrag.utils.locks import repo_lock
    config = load_config(project_dir=Path.cwd())
    store = QdrantStore.from_config(config)
    db_dir = Path("~/.local/share/devrag").expanduser()
    db_dir.mkdir(parents=True, exist_ok=True)
    meta = MetadataDB(str(db_dir / "metadata.db"))
    embedder = _make_embedder(config)
    sparse_encoder = _make_sparse_encoder(config)
    repo_path = Path(path).resolve()
    repo_name = name or repo_path.name
    indexer = CodeIndexer(store, meta, embedder, sparse_encoder, config.code)
    with repo_lock(repo_name):
        stats = indexer.index_repo(repo_path, incremental=not full, repo_name=repo_name)
        typer.echo(format_index_stats(stats))
        if docs and config.code.index_docs:
            doc_indexer = DocIndexer(store, meta, embedder, sparse_encoder, config)
            doc_stats = doc_indexer.index_repo_docs(
                repo_path, repo_name=repo_name, incremental=not full,
                exclude_patterns=config.code.exclude_patterns,
            )
            typer.echo(format_repo_doc_stats(doc_stats))


@index_app.command("remove-repo")
def remove_repo(
    name: str = typer.Argument(..., help="Repo name to remove from index"),
):
    """Remove all indexed data for a repository."""
    from devrag.config import load_config
    from devrag.stores.qdrant_store import QdrantStore
    from devrag.stores.metadata_db import MetadataDB
    config = load_config(project_dir=Path.cwd())
    store = QdrantStore.from_config(config)
    db_dir = Path("~/.local/share/devrag").expanduser()
    meta = MetadataDB(str(db_dir / "metadata.db"))
    chunk_ids = meta._conn.execute(
        "SELECT chunk_id FROM chunk_sources WHERE repo = ?", (name,)
    ).fetchall()
    if chunk_ids:
        ids = [r[0] for r in chunk_ids]
        # chunk_sources holds both code and doc chunks for the repo; IDs are
        # disjoint across collections, so delete from both (absent IDs are no-ops).
        store.delete("code_chunks", ids)
        store.delete("documents", ids)
    meta.remove_repo(name)
    typer.echo(f"Removed repo '{name}' ({len(chunk_ids)} chunks deleted).")


@index_app.command("refresh")
def index_refresh(
    full: bool = typer.Option(False, "--full", help="Full re-embed of every registered repo (skip incremental)"),
    path: str = typer.Option("", "--path", help="Refresh only the registered repo containing this path"),
):
    """Refresh all registered repos in place (incremental by default).

    Walks the code_repos registry and re-indexes each repo's code and docs
    without resetting external sync cursors. Missing repo directories are
    skipped with a warning rather than aborting the sweep. Use --full to force
    a clean per-repo rebuild (remove + non-incremental re-index). With --path,
    does nothing if a refresh of that repo is already waiting to start.
    """
    from devrag.stores.metadata_db import MetadataDB
    from devrag.utils.git import infer_repo
    from devrag.utils.locks import queued_repo_lock, repo_lock

    db_dir = Path("~/.local/share/devrag").expanduser()
    db_dir.mkdir(parents=True, exist_ok=True)
    meta = MetadataDB(str(db_dir / "metadata.db"))

    repos = meta.get_all_repos()
    if not repos:
        typer.echo("No code repos registered. Run 'devrag index repo .' to index code.")
        return
    if not path:
        _refresh_repos(repos, meta, full, lock=repo_lock)
        return
    name = infer_repo(Path(path), repos)
    if not name:
        typer.echo(f"No registered repo contains {path}.", err=True)
        raise typer.Exit(1)
    # Locked before the models load, so a queued refresh waits cheaply.
    with queued_repo_lock(name) as acquired:
        if not acquired:
            typer.echo(f"A refresh of {name} is already queued.")
            return
        _refresh_repos([(name, dict(repos)[name])], meta, full, lock=None)


def _refresh_repos(repos, meta, full, lock):
    from devrag.config import load_config
    from devrag.ingest.code_indexer import CodeIndexer
    from devrag.ingest.doc_indexer import DocIndexer
    from devrag.ingest.refresh import refresh_all_repos
    from devrag.stores.qdrant_store import QdrantStore
    from devrag.utils.formatters import format_index_stats, format_repo_doc_stats

    config = load_config(project_dir=Path.cwd())
    store = QdrantStore.from_config(config)
    embedder = _make_embedder(config)
    sparse_encoder = _make_sparse_encoder(config)
    indexer = CodeIndexer(store, meta, embedder, sparse_encoder, config.code)
    doc_indexer = DocIndexer(store, meta, embedder, sparse_encoder, config)

    def _index(repo_dir, name, incremental):
        stats = indexer.index_repo(repo_dir, incremental=incremental, repo_name=name)
        typer.echo(f"    {format_index_stats(stats)}")
        return stats

    def _index_docs(repo_dir, name, incremental):
        doc_stats = doc_indexer.index_repo_docs(
            repo_dir, repo_name=name, incremental=incremental,
            exclude_patterns=config.code.exclude_patterns,
        )
        typer.echo(f"    {format_repo_doc_stats(doc_stats)}")
        return doc_stats

    def _remove(name):
        chunk_ids = meta._conn.execute(
            "SELECT chunk_id FROM chunk_sources WHERE repo = ?", (name,)
        ).fetchall()
        ids = [r[0] for r in chunk_ids]
        if ids:
            store.delete("code_chunks", ids)
            store.delete("documents", ids)
        meta.remove_repo(name)
        return len(ids)

    summary = refresh_all_repos(
        repos,
        index_repo=_index,
        index_repo_docs=_index_docs if config.code.index_docs else None,
        remove_repo=_remove,
        lock=lock,
        full=full,
        log=typer.echo,
    )
    msg = f"Refreshed {summary.refreshed} repo(s)"
    if summary.skipped:
        msg += f", skipped {summary.skipped} (missing directories)"
    typer.echo(msg + ".")


def _hook_targets(path: str, all_repos: bool) -> list[tuple[str, Path]]:
    from devrag.stores.metadata_db import MetadataDB
    from devrag.utils.git import infer_repo
    meta = MetadataDB(str(Path("~/.local/share/devrag").expanduser() / "metadata.db"))
    repos = meta.get_all_repos()
    if all_repos:
        return [(name, Path(p)) for name, p in repos if Path(p).is_dir()]
    name = infer_repo(Path(path), repos)
    if not name:
        typer.echo(f"No registered repo contains {path}. Run 'devrag index repo' first.", err=True)
        raise typer.Exit(1)
    return [(name, Path(dict(repos)[name]))]


def _run_hook_command(targets, action) -> None:
    failed = False
    for name, repo_path in targets:
        try:
            outcomes = action(repo_path)
        except (ValueError, OSError) as exc:
            typer.echo(f"{name}: skipped: {exc}", err=True)
            failed = True
            continue
        for hook, outcome in outcomes or [("hooks", "nothing to do")]:
            typer.echo(f"{name}: {hook}: {outcome}")
    if failed:
        raise typer.Exit(1)


@hooks_app.command("install")
def hooks_install(
    path: str = typer.Argument(".", help="Path inside a registered repo"),
    all_repos: bool = typer.Option(False, "--all", help="Every registered repo"),
):
    """Refresh a repo's index in the background after each commit, merge and rebase."""
    import shutil
    import sys
    from devrag.utils.git_hooks import install_hooks
    devrag = shutil.which("devrag") or str(Path(sys.argv[0]).resolve())
    _run_hook_command(_hook_targets(path, all_repos), lambda p: install_hooks(p, devrag))


@hooks_app.command("uninstall")
def hooks_uninstall(
    path: str = typer.Argument(".", help="Path inside a registered repo"),
    all_repos: bool = typer.Option(False, "--all", help="Every registered repo"),
):
    """Remove the refresh hooks."""
    from devrag.utils.git_hooks import uninstall_hooks
    _run_hook_command(_hook_targets(path, all_repos), uninstall_hooks)


@index_app.command("docs")
def index_docs_cmd(
    path: str = typer.Argument(..., help="Path to docs directory"),
    glob: str = typer.Option("**/*.md", help="Glob pattern(s), comma-separated"),
):
    """Index a directory of documents."""
    from devrag.config import load_config
    from devrag.ingest.doc_indexer import DocIndexer
    from devrag.stores.qdrant_store import QdrantStore
    from devrag.stores.metadata_db import MetadataDB
    from devrag.utils.formatters import format_doc_index_stats
    config = load_config(project_dir=Path.cwd())
    store = QdrantStore.from_config(config)
    db_dir = Path("~/.local/share/devrag").expanduser()
    db_dir.mkdir(parents=True, exist_ok=True)
    meta = MetadataDB(str(db_dir / "metadata.db"))
    embedder = _make_embedder(config)
    sparse_encoder = _make_sparse_encoder(config)
    glob_patterns = [g.strip() for g in glob.split(",")]
    indexer = DocIndexer(store, meta, embedder, sparse_encoder, config)
    stats = indexer.index_docs(Path(path).resolve(), glob_patterns=glob_patterns)
    typer.echo(format_doc_index_stats(stats))


@index_app.command("prs")
def index_prs(
    repo: str = typer.Argument(..., help="GitHub repo (owner/name)"),
    repair: bool = typer.Option(False, "--repair", help="Reconcile the lookback window without moving the cursor."),
    since: str | None = typer.Option(None, help="Lookback period (e.g. 90d). If set, overrides the stored cursor; otherwise incremental sync from cursor (or 90d on first run)."),
):
    """Sync GitHub PRs for a repository."""
    days = _parse_since(since)
    from devrag.config import load_config
    from devrag.ingest.pr_indexer import PRIndexer
    from devrag.stores.qdrant_store import QdrantStore
    from devrag.stores.metadata_db import MetadataDB
    from devrag.utils.formatters import format_pr_sync_stats
    from devrag.utils.github import GitHubClient
    config = load_config(project_dir=Path.cwd())
    token = os.environ.get(config.prs.github_token_env)
    if not token:
        typer.echo(f"Error: {config.prs.github_token_env} environment variable not set.", err=True)
        raise typer.Exit(1)
    store = QdrantStore.from_config(config)
    db_dir = Path("~/.local/share/devrag").expanduser()
    db_dir.mkdir(parents=True, exist_ok=True)
    meta = MetadataDB(str(db_dir / "metadata.db"))
    embedder = _make_embedder(config)
    sparse_encoder = _make_sparse_encoder(config)
    github = GitHubClient(token=token, verify=resolve_verify(config.network.ca_bundle))
    indexer = PRIndexer(store, meta, embedder, sparse_encoder, github, chunk_max_tokens=config.prs.chunk_max_tokens)
    stats = indexer.sync(repo, since_days=days, repair=repair)
    typer.echo(format_pr_sync_stats(stats))


@index_app.command("issues")
def index_issues(
    repo: str = typer.Argument(..., help="GitHub repo (owner/name)"),
    repair: bool = typer.Option(False, "--repair", help="Reconcile the lookback window without moving the cursor."),
    since: str = typer.Option("90d", help="Lookback period (e.g. 90d)"),
):
    """Sync GitHub issues for a repository."""
    days = _parse_since(since)
    from devrag.config import load_config
    from devrag.ingest.issue_indexer import IssueIndexer
    from devrag.stores.qdrant_store import QdrantStore
    from devrag.stores.metadata_db import MetadataDB
    from devrag.utils.formatters import format_issue_sync_stats
    from devrag.utils.github import GitHubClient
    config = load_config(project_dir=Path.cwd())
    token = os.environ.get(config.issues.github_token_env)
    if not token:
        typer.echo(f"Error: {config.issues.github_token_env} environment variable not set.", err=True)
        raise typer.Exit(1)
    store = QdrantStore.from_config(config)
    db_dir = Path("~/.local/share/devrag").expanduser()
    db_dir.mkdir(parents=True, exist_ok=True)
    meta = MetadataDB(str(db_dir / "metadata.db"))
    embedder = _make_embedder(config)
    sparse_encoder = _make_sparse_encoder(config)
    github = GitHubClient(token=token, verify=resolve_verify(config.network.ca_bundle))
    indexer = IssueIndexer(store, meta, embedder, sparse_encoder, github, chunk_max_tokens=config.issues.chunk_max_tokens,
                           include_labels=config.issues.include_labels, exclude_labels=config.issues.exclude_labels)
    stats = indexer.sync(repo, since_days=days, repair=repair)
    typer.echo(format_issue_sync_stats(stats))


@index_app.command("jira")
def index_jira(
    repair: bool = typer.Option(False, "--repair", help="Reconcile the lookback window without moving the cursor."),
    since: str = typer.Option("90d", help="Lookback period (e.g. 90d)"),
):
    """Sync Jira Cloud tickets based on configured JQL filter."""
    days = _parse_since(since)
    from devrag.config import load_config
    from devrag.ingest.jira_indexer import JiraIndexer
    from devrag.stores.qdrant_store import QdrantStore
    from devrag.stores.metadata_db import MetadataDB
    from devrag.utils.formatters import format_jira_sync_stats
    from devrag.utils.jira_client import JiraClient
    config = load_config(project_dir=Path.cwd())
    if not config.jira.instance_url:
        typer.echo("Error: jira.instance_url not configured in ~/.config/devrag/devrag.yaml", err=True)
        raise typer.Exit(1)
    if not config.jira.jql:
        typer.echo("Error: jira.jql not configured in .devrag.yaml", err=True)
        raise typer.Exit(1)
    email = os.environ.get(config.jira.jira_email_env)
    token = os.environ.get(config.jira.jira_token_env)
    if not email or not token:
        typer.echo(f"Error: {config.jira.jira_email_env} and {config.jira.jira_token_env} environment variables must be set.", err=True)
        raise typer.Exit(1)
    store = QdrantStore.from_config(config)
    db_dir = Path("~/.local/share/devrag").expanduser()
    db_dir.mkdir(parents=True, exist_ok=True)
    meta = MetadataDB(str(db_dir / "metadata.db"))
    embedder = _make_embedder(config)
    sparse_encoder = _make_sparse_encoder(config)
    jira = JiraClient(instance_url=config.jira.instance_url, email=email, api_token=token,
                      verify=resolve_verify(config.network.ca_bundle))
    indexer = JiraIndexer(store, meta, embedder, sparse_encoder, jira, chunk_max_tokens=config.jira.chunk_max_tokens)
    stats = indexer.sync(config.jira.instance_url, config.jira.jql, since_days=days, repair=repair)
    typer.echo(format_jira_sync_stats(stats))


@index_app.command("slite")
def index_slite(
    since: str = typer.Option("90d", help="Lookback period (e.g. 90d)"),
):
    """Sync Slite pages for the configured workspace."""
    days = _parse_since(since)
    from devrag.config import load_config
    from devrag.ingest.slite_indexer import SliteIndexer
    from devrag.stores.qdrant_store import QdrantStore
    from devrag.stores.metadata_db import MetadataDB
    from devrag.utils.formatters import format_slite_sync_stats
    from devrag.utils.slite_client import SliteClient
    config = load_config(project_dir=Path.cwd())
    token = os.environ.get(config.slite.slite_token_env)
    if not token:
        typer.echo(f"Error: {config.slite.slite_token_env} environment variable not set.", err=True)
        raise typer.Exit(1)
    store = QdrantStore.from_config(config)
    db_dir = Path("~/.local/share/devrag").expanduser()
    db_dir.mkdir(parents=True, exist_ok=True)
    meta = MetadataDB(str(db_dir / "metadata.db"))
    embedder = _make_embedder(config)
    sparse_encoder = _make_sparse_encoder(config)
    slite = SliteClient(api_token=token, verify=resolve_verify(config.network.ca_bundle),
                        max_retries=config.slite.max_retries)
    indexer = SliteIndexer(store, meta, embedder, sparse_encoder, slite, chunk_max_tokens=config.slite.chunk_max_tokens,
                           chunk_overlap_tokens=config.slite.chunk_overlap_tokens,
                           channel_ids=config.slite.channel_ids)
    stats = indexer.sync(since_days=days)
    typer.echo(format_slite_sync_stats(stats))


@index_app.command("slack")
def index_slack(
    since: str = typer.Option("90d", help="Lookback period for first sync (e.g. 90d)"),
):
    """Sync Slack conversations using browser session credentials (no app required).

    Requires the xoxc token and xoxd cookie in the configured env vars
    (default SLACK_XOXC_TOKEN / SLACK_XOXD_COOKIE).
    """
    days = _parse_since(since)
    from devrag.config import load_config
    from devrag.ingest.slack_indexer import SlackIndexer
    from devrag.stores.qdrant_store import QdrantStore
    from devrag.stores.metadata_db import MetadataDB
    from devrag.utils.formatters import format_slack_sync_stats
    from devrag.utils.slack_client import SlackClient
    config = load_config(project_dir=Path.cwd())
    token = os.environ.get(config.slack.slack_token_env)
    cookie = os.environ.get(config.slack.slack_cookie_env)
    if not token or not cookie:
        typer.echo(
            f"Error: set {config.slack.slack_token_env} (xoxc token) and "
            f"{config.slack.slack_cookie_env} (xoxd cookie) environment variables.",
            err=True,
        )
        raise typer.Exit(1)
    store = QdrantStore.from_config(config)
    db_dir = Path("~/.local/share/devrag").expanduser()
    db_dir.mkdir(parents=True, exist_ok=True)
    meta = MetadataDB(str(db_dir / "metadata.db"))
    embedder = _make_embedder(config)
    sparse_encoder = _make_sparse_encoder(config)
    rpm = config.slack.requests_per_minute
    slack = SlackClient(token=token, cookie=cookie, ca_bundle=config.network.ca_bundle,
                        min_request_interval=(60.0 / rpm if rpm > 0 else 0.0),
                        max_retries=config.slack.max_retries)
    indexer = SlackIndexer(store, meta, embedder, sparse_encoder, slack,
                           chunk_max_tokens=config.slack.chunk_max_tokens,
                           chunk_overlap_tokens=config.slack.chunk_overlap_tokens,
                           channel_ids=config.slack.channel_ids,
                           gap_minutes=config.slack.gap_minutes,
                           max_reply_workers=config.slack.max_reply_workers)
    stats = indexer.sync(since_days=days)
    typer.echo(format_slack_sync_stats(stats))


@index_app.command("sessions")
def index_sessions(
    since: str | None = typer.Option(None, help="Lookback period (e.g. 30d). If set, overrides the stored cursor; otherwise incremental from cursor (or backfill_days on first run)."),
    logs_dir: str | None = typer.Option(None, "--logs-dir", help="Override sessions.logs_dir from config"),
):
    """Index local Claude Code JSONL session logs."""
    days = _parse_since(since)
    from devrag.config import load_config
    from devrag.ingest.session_indexer import SessionsIndexer
    from devrag.stores.qdrant_store import QdrantStore
    from devrag.stores.metadata_db import MetadataDB
    from devrag.utils.formatters import format_session_sync_stats
    config = load_config(project_dir=Path.cwd())
    store = QdrantStore.from_config(config)
    db_dir = Path("~/.local/share/devrag").expanduser()
    db_dir.mkdir(parents=True, exist_ok=True)
    meta = MetadataDB(str(db_dir / "metadata.db"))
    embedder = _make_embedder(config)
    sparse_encoder = _make_sparse_encoder(config)
    dir_path = Path((logs_dir or config.sessions.logs_dir)).expanduser()
    indexer = SessionsIndexer(store, meta, embedder, sparse_encoder, dir_path,
                              chunk_max_tokens=config.sessions.chunk_max_tokens,
                              backfill_days=config.sessions.backfill_days)
    stats = indexer.sync(since_days=days)
    typer.echo(format_session_sync_stats(stats))


@app.command()
def status():
    """Show indexing status."""
    from devrag.config import load_config
    from devrag.stores.qdrant_store import QdrantStore
    from devrag.stores.metadata_db import MetadataDB
    from devrag.retrieve.freshness import describe_index
    config = load_config(project_dir=Path.cwd())
    store = QdrantStore.from_config(config)
    db_dir = Path("~/.local/share/devrag").expanduser()
    db_dir.mkdir(parents=True, exist_ok=True)
    meta = MetadataDB(str(db_dir / "metadata.db"))
    indexed_files = meta.get_all_indexed_files()
    repos = meta.get_all_repos()
    lines = [
        f"Indexed files: {len(indexed_files)}",
    ]
    if repos:
        lines.append(f"Indexed repos: {len(repos)}")
        states = meta.get_repo_states()
        for repo_name, repo_path in repos:
            repo_files = meta.get_indexed_files_for_repo(repo_name)
            lines.append(f"  {repo_name}: {len(repo_files)} files ({repo_path}) "
                         f"{describe_index(states[repo_name])}")
    lines += [
        f"Code chunks: {store.count('code_chunks')}",
        f"PR diff chunks: {store.count('pr_diffs')}",
        f"PR discussion chunks: {store.count('pr_discussions')}",
        f"Issue description chunks: {store.count('issue_descriptions')}",
        f"Issue discussion chunks: {store.count('issue_discussions')}",
        f"Jira description chunks: {store.count('jira_descriptions')}",
        f"Jira discussion chunks: {store.count('jira_discussions')}",
        f"Slite page chunks: {store.count('slite_pages')}",
        f"Slack message chunks: {store.count('slack_messages')}",
        f"Document chunks: {store.count('documents')}",
        f"Session log chunks: {store.count('session_logs')}",
    ]
    stats = meta.get_query_stats()
    if stats["total_queries"] > 0:
        lines.append("")
        lines.append(f"Query stats ({stats['total_queries']} queries):")
        lines.append(f"  Avg latency: {stats['avg_total_ms']:.0f}ms")
        lines.append(f"  Avg results: {stats['avg_result_count']:.1f}")
    typer.echo("\n".join(lines))


@config_app.command("set")
def config_set(
    key: str = typer.Argument(..., help="Config key (e.g. embedding.model)"),
    value: str = typer.Argument(..., help="Config value"),
):
    """Set a config value in project .devrag.yaml."""
    import yaml
    config_path = Path.cwd() / ".devrag.yaml"
    data: dict = {}
    if config_path.exists():
        with open(config_path) as f:
            data = yaml.safe_load(f) or {}
    keys = key.split(".")
    current = data
    for k in keys[:-1]:
        if k not in current:
            current[k] = {}
        current = current[k]
    current[keys[-1]] = value
    with open(config_path, "w") as f:
        yaml.dump(data, f, default_flow_style=False)
    typer.echo(f"Set {key} = {value}")


@config_app.command("get")
def config_get(
    key: str = typer.Argument(..., help="Config key (e.g. embedding.model)"),
):
    """Get a config value."""
    from devrag.config import load_config
    config = load_config(project_dir=Path.cwd())
    keys = key.split(".")
    current = config
    for k in keys:
        if hasattr(current, k):
            current = getattr(current, k)
        else:
            typer.echo(f"Unknown key: {key}", err=True)
            raise typer.Exit(1)
    typer.echo(f"{key} = {current}")


@auth_app.command("slack")
def auth_slack(
    workspace: str = typer.Option(
        None, help="Slack workspace subdomain (the <x> in https://<x>.slack.com). "
                   "Falls back to slack.workspace in config."),
    browser: str = typer.Option(
        None, help="Where to read the `d` cookie from: slack (desktop app), "
                   "chrome/firefox/brave/edge/chromium. If unset, tries the Slack "
                   "desktop app first, then sweeps browsers."),
):
    """Obtain Slack session credentials from the desktop app and print shell exports.

    Reads the `d` cookie from the Slack desktop app by default (falling back to
    browsers) and the xoxc token from the desktop app's localStorage, validates
    the pair, then prints `export …` lines. Use it as:

        eval "$(devrag auth slack --workspace mycorp)"

    so the SLACK_XOXC_TOKEN / SLACK_XOXD_COOKIE env vars are set for `devrag index slack`.
    """
    import shlex
    from devrag.config import load_config
    from devrag.utils.slack_auth import read_d_cookie, read_xoxc_token_from_slack_app
    from devrag.utils.slack_client import SlackClient, SlackError

    config = load_config(project_dir=Path.cwd())
    ws = workspace or config.slack.workspace
    if not ws:
        typer.echo(
            "Error: no workspace given. Pass --workspace <subdomain> (the <x> in "
            "https://<x>.slack.com) or set slack.workspace in .devrag.yaml.",
            err=True,
        )
        raise typer.Exit(1)

    try:
        token = read_xoxc_token_from_slack_app(ws)
        cookie = read_d_cookie(browser=browser)
        identity = SlackClient(token=token, cookie=cookie, ca_bundle=config.network.ca_bundle).auth_test()
    except SlackError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1)

    token_env = config.slack.slack_token_env
    cookie_env = config.slack.slack_cookie_env
    # Confirmation + guidance go to stderr so `eval "$(…)"` only consumes the exports.
    typer.echo(
        f"✓ Authenticated as {identity.get('user')} on {identity.get('team')} "
        f"({ws}.slack.com).\n"
        "These session credentials expire when your browser session rotates — "
        f"re-run `eval \"$(devrag auth slack --workspace {ws})\"` when indexing "
        "starts failing with a re-extract error.",
        err=True,
    )
    # stdout: the only thing eval should capture, shell-quoted for safety.
    typer.echo(f"export {token_env}={shlex.quote(token)}")
    typer.echo(f"export {cookie_env}={shlex.quote(cookie)}")


@app.command()
def serve(
    transport: str = typer.Option("stdio", "--transport", help="stdio (local, default) or http (network)"),
    host: str = typer.Option("127.0.0.1", "--host", help="Bind address for --transport http. Use the machine's Tailscale IP to expose it to the tailnet only"),
    port: int = typer.Option(8765, "--port", help="Port for --transport http"),
    path: str = typer.Option("/mcp", "--path", help="HTTP path the MCP endpoint is served at"),
    read_only: bool = typer.Option(False, "--read-only", help="Expose only search and status; hide the index/sync tools"),
    auth: str = typer.Option("token", "--auth", help="none | token (shared bearer secret, for a private tailnet) | github (OAuth, required for a public endpoint / Claude connectors)"),
    token_env: str = typer.Option("DEVRAG_MCP_TOKEN", "--token-env", help="Env var holding the bearer token for --auth token"),
    public_url: str = typer.Option("", "--public-url", help="Externally visible base URL for --auth github, e.g. https://host.tailnet.ts.net. Must match what clients reach, not the bind address"),
    allow_user: list[str] = typer.Option([], "--allow-user", help="GitHub login permitted to use the server (repeatable). Required for --auth github"),
    prefer_repo: str = typer.Option("", "--prefer-repo", help="Repo to soft-boost when a client sends no --repo filter. Empty = no preference (the default over http, since the server's cwd is meaningless to a remote client)"),
):
    """Start the MCP server, over stdio (default) or HTTP for network clients."""
    if transport not in ("stdio", "http"):
        raise typer.BadParameter("transport must be 'stdio' or 'http'", param_hint="--transport")
    if auth not in ("none", "token", "github"):
        raise typer.BadParameter("auth must be 'none', 'token' or 'github'", param_hint="--auth")

    from devrag.mcp_server import build_github_auth, configure_server, mcp

    if transport == "stdio":
        # cwd is the caller's repo, so keep inferring the boost from it; a stdio
        # caller already owns the machine, so auth adds nothing.
        configure_server(read_only=read_only, prefer_repo=None)
        mcp.run()
        return

    auth_token = ""
    auth_provider = None
    middleware: tuple = ()
    label = "no auth"

    if auth == "token":
        auth_token = os.environ.get(token_env, "") if token_env else ""
        label = "token auth" if auth_token else "no auth"
    elif auth == "github":
        client_id = os.environ.get("DEVRAG_GITHUB_CLIENT_ID", "")
        client_secret = os.environ.get("DEVRAG_GITHUB_CLIENT_SECRET", "")
        missing = [
            name for name, value in (
                ("$DEVRAG_GITHUB_CLIENT_ID", client_id),
                ("$DEVRAG_GITHUB_CLIENT_SECRET", client_secret),
                ("--public-url", public_url),
                ("--allow-user", ",".join(allow_user)),
            ) if not value
        ]
        if missing:
            raise typer.BadParameter(
                f"--auth github requires {', '.join(missing)}", param_hint="--auth"
            )
        if not public_url.startswith("https://"):
            # Claude's connector infrastructure will not talk to plain HTTP, and
            # the OAuth metadata this URL is baked into has to match.
            raise typer.BadParameter("--public-url must be https://", param_hint="--public-url")
        auth_provider, allowlist = build_github_auth(
            client_id, client_secret, public_url, allow_user,
        )
        middleware = (allowlist,)
        label = f"github oauth ({', '.join(allow_user)})"

    if host == "0.0.0.0" and auth == "none":  # noqa: S104 - explicit user choice, warned about
        typer.echo(
            "Warning: binding 0.0.0.0 with --auth none. Bind the Tailscale IP "
            "(tailscale ip -4) or use --auth token so this isn't reachable from the LAN.",
            err=True,
        )
    if auth == "token" and not auth_token:
        typer.echo(f"Warning: --auth token but ${token_env} is empty; serving unauthenticated.", err=True)

    configure_server(read_only=read_only, auth_token=auth_token, prefer_repo=prefer_repo,
                     auth_provider=auth_provider, middleware=middleware)
    typer.echo(f"DevRAG MCP on http://{host}:{port}{path} "
               f"({'read-only' if read_only else 'read-write'}, {label})", err=True)
    mcp.run(transport="http", host=host, port=port, path=path)


eval_app = typer.Typer(help="Evaluate retrieval quality.")
app.add_typer(eval_app, name="eval")


@app.command()
def reindex(
    all_collections: bool = typer.Option(False, "--all", help="Clear all indexes, sync cursors, and vector collections, then re-index known code repos"),
    name: str = typer.Option("", "--name", help="Re-index a single repo by name (preserves other repos and external sources)"),
):
    """Reset and re-index everything, or re-index a single repo by name."""
    from devrag.config import load_config
    from devrag.ingest.code_indexer import CodeIndexer
    from devrag.ingest.doc_indexer import DocIndexer
    from devrag.stores.qdrant_store import QdrantStore
    from devrag.stores.metadata_db import MetadataDB
    from devrag.utils.formatters import format_index_stats, format_repo_doc_stats

    if not all_collections and not name:
        typer.echo("Usage: devrag reindex --all | --name <repo>")
        raise typer.Exit(1)

    def _reindex_repo_docs(doc_indexer, repo_dir, repo_name, config):
        if not config.code.index_docs:
            return
        doc_stats = doc_indexer.index_repo_docs(
            repo_dir, repo_name=repo_name, incremental=False,
            exclude_patterns=config.code.exclude_patterns,
        )
        typer.echo(f"    {format_repo_doc_stats(doc_stats)}")

    config = load_config(project_dir=Path.cwd())
    store = QdrantStore.from_config(config)
    db_dir = Path("~/.local/share/devrag").expanduser()
    db_dir.mkdir(parents=True, exist_ok=True)
    meta = MetadataDB(str(db_dir / "metadata.db"))

    if name:
        # Single-repo reindex: remove then re-index non-incrementally
        repos = meta.get_all_repos()
        match = next(((n, p) for n, p in repos if n == name), None)
        if not match:
            registered = [n for n, _ in repos]
            typer.echo(f"Repo '{name}' not found. Registered repos: {', '.join(registered) or '(none)'}")
            raise typer.Exit(1)
        repo_name, repo_path = match
        repo_dir = Path(repo_path)
        if not repo_dir.exists():
            typer.echo(f"Directory not found: {repo_path}")
            raise typer.Exit(1)

        # Remove existing chunks and metadata for this repo (code + docs)
        chunk_ids = meta._conn.execute(
            "SELECT chunk_id FROM chunk_sources WHERE repo = ?", (name,)
        ).fetchall()
        if chunk_ids:
            ids = [r[0] for r in chunk_ids]
            store.delete("code_chunks", ids)
            store.delete("documents", ids)
        meta.remove_repo(name)
        typer.echo(f"Cleared {len(chunk_ids)} chunks for '{name}'.")

        # Re-index
        embedder = _make_embedder(config)
        sparse_encoder = _make_sparse_encoder(config)
        indexer = CodeIndexer(store, meta, embedder, sparse_encoder, config.code)
        typer.echo(f"Re-indexing {repo_name} ({repo_path})...")
        stats = indexer.index_repo(repo_dir, incremental=False, repo_name=repo_name)
        typer.echo(format_index_stats(stats))
        _reindex_repo_docs(DocIndexer(store, meta, embedder, sparse_encoder, config), repo_dir, repo_name, config)
        return

    # --all: full reset
    from devrag.retrieve.query_router import ALL_COLLECTIONS

    # Save registered repos before clearing
    repos = meta.get_all_repos()

    # Clear all metadata and vector collections
    meta.reset_all()
    for coll in ALL_COLLECTIONS:
        store.delete_collection(coll)
    typer.echo("Cleared all indexes and sync cursors.")

    # Auto-reindex known code repos
    if repos:
        embedder = _make_embedder(config)
        sparse_encoder = _make_sparse_encoder(config)
        indexer = CodeIndexer(store, meta, embedder, sparse_encoder, config.code)
        doc_indexer = DocIndexer(store, meta, embedder, sparse_encoder, config)
        total_chunks = 0
        for repo_name, repo_path in repos:
            repo_dir = Path(repo_path)
            if not repo_dir.exists():
                typer.echo(f"  Skipping {repo_name} ({repo_path}) — directory not found.")
                continue
            typer.echo(f"  Re-indexing {repo_name} ({repo_path})...")
            stats = indexer.index_repo(repo_dir, incremental=False, repo_name=repo_name)
            total_chunks += stats.chunks_created
            typer.echo(f"    {format_index_stats(stats)}")
            _reindex_repo_docs(doc_indexer, repo_dir, repo_name, config)
        typer.echo(f"Re-indexed {len(repos)} code repo(s) ({total_chunks} chunks).")
    else:
        typer.echo("No code repos registered. Run 'devrag index repo .' to index code.")

    typer.echo("\nRe-sync external sources as needed:")
    typer.echo("  devrag index prs <owner/repo>")
    typer.echo("  devrag index issues <owner/repo>")
    typer.echo("  devrag index jira")
    typer.echo("  devrag index slite")


@eval_app.command("run")
def eval_run(
    queries_file: str = typer.Argument(..., help="Path to test queries JSONL file"),
    output: str = typer.Option("results.jsonl", help="Output file for results"),
    top_k: int = typer.Option(5, help="Number of results per query"),
    prefer_repo: str = typer.Option("", "--prefer-repo", help="Apply the active-repo boost for this repo (default: off, for reproducibility)"),
    group_by: str = typer.Option("hop_type", "--group-by", help="Test-case label to break metrics down by (e.g. hop_type, intent); empty to skip"),
    expand: bool | None = typer.Option(None, "--expand/--no-expand", help="Force related-chunk expansion on/off for an A/B; default follows config (auto)"),
):
    """Run eval queries through the production retrieval pipeline and compute metrics.

    Each JSONL case takes: `query`, optional `expected_files` (repo-relative) and
    `expected_prs`, an optional `scope` and `filters` dict passed through to
    search, and free-form labels (`hop_type`, `intent`) used for the breakdown.
    """
    from devrag.eval import load_test_queries, compute_metrics, compute_grouped_metrics, save_results
    from devrag.retrieve.hybrid_search import search_rank_dedupe
    from devrag.retrieve.query_router import QueryRouter
    hybrid, reranker, config = _get_search_components()
    router = QueryRouter()
    test_cases = load_test_queries(Path(queries_file))
    search_results_map: dict[str, list[dict]] = {}
    all_results: list[dict] = []
    for case in test_cases:
        query = case["query"]
        scope = case.get("scope", "all")
        filters = case.get("filters") or None
        collections = router.route(query, scope=scope, filters=filters)
        # Same call the CLI and MCP server make, so the baseline measures the
        # pipeline users actually get — dedupe and final-k slice included. The
        # previous implementation reranked straight to top_k and skipped both.
        results = search_rank_dedupe(
            hybrid, reranker, query, collections, filters,
            config, top_k, prefer_repo,
            expand=False if scope != "all" else expand,
        )
        result_metas = [r.metadata for r in results]
        search_results_map[query] = result_metas
        all_results.append({
            "query": query,
            "classification": router.classify(query, scope=scope, filters=filters),
            "hop_type": case.get("hop_type", ""),
            "results": result_metas,
        })
    metrics = compute_metrics(test_cases, search_results_map, k=top_k)
    save_results(all_results, Path(output))
    typer.echo(f"Evaluated {metrics['num_queries']} queries:")
    typer.echo(f"  Precision@{top_k}: {metrics[f'precision_at_{top_k}']:.3f}")
    typer.echo(f"  Recall@{top_k}: {metrics[f'recall_at_{top_k}']:.3f}")
    typer.echo(f"  MRR: {metrics['mrr']:.3f}")
    if group_by:
        grouped = compute_grouped_metrics(test_cases, search_results_map, key=group_by, k=top_k)
        typer.echo(f"\nBy {group_by}:")
        for name, m in grouped.items():
            typer.echo(
                f"  {name:<14} n={int(m['num_queries']):<3} "
                f"P@{top_k}={m[f'precision_at_{top_k}']:.3f}  "
                f"R@{top_k}={m[f'recall_at_{top_k}']:.3f}  "
                f"MRR={m['mrr']:.3f}"
            )
    typer.echo(f"\nResults saved to {output}")


@eval_app.command("mine-sessions")
def eval_mine_sessions(
    output: str = typer.Option("evals/runs/session-candidates.json", help="Where to write candidate cases (JSON)"),
    logs_dir: str = typer.Option("", "--logs-dir", help="Session log root (default: sessions.logs_dir from config)"),
    max_files: int = typer.Option(6, "--max-files", help="Drop prompts that edited more files than this"),
):
    """Mine eval-case candidates from Claude Code session logs.

    Pairs each user prompt with the files Claude then edited. Raw prompts are
    usually context-dependent, so the output is input to a rewrite-and-review
    pass (see evals/README.md), not a runnable eval set.
    """
    import json
    from devrag.config import load_config
    from devrag.eval_mining import mine_edit_cases
    from devrag.stores.metadata_db import MetadataDB
    config = load_config(project_dir=Path.cwd())
    meta = MetadataDB(str(Path("~/.local/share/devrag/metadata.db").expanduser()))
    repos = dict(meta.get_all_repos())
    if not repos:
        typer.echo("No code repos registered. Run 'devrag index repo .' first.", err=True)
        raise typer.Exit(1)
    cases = mine_edit_cases(Path(logs_dir or config.sessions.logs_dir), repos, max_files=max_files)
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(cases, indent=1))
    typer.echo(f"Mined {len(cases)} candidate cases from {len(repos)} registered repos -> {output}")


@eval_app.command("compare")
def eval_compare(
    file_a: str = typer.Argument(..., help="First results file"),
    file_b: str = typer.Argument(..., help="Second results file"),
):
    """Compare two eval result files."""
    from devrag.eval import load_results
    results_a = load_results(Path(file_a))
    results_b = load_results(Path(file_b))
    typer.echo(f"File A: {len(results_a)} queries from {file_a}")
    typer.echo(f"File B: {len(results_b)} queries from {file_b}")
    queries_a = {r["query"] for r in results_a}
    queries_b = {r["query"] for r in results_b}
    common = queries_a & queries_b
    typer.echo(f"Common queries: {len(common)}")
    for q in sorted(common):
        ra = next(r for r in results_a if r["query"] == q)
        rb = next(r for r in results_b if r["query"] == q)
        files_a = [m.get("file_path", m.get("pr_number", "?")) for m in ra.get("results", [])]
        files_b = [m.get("file_path", m.get("pr_number", "?")) for m in rb.get("results", [])]
        if files_a != files_b:
            typer.echo(f"  CHANGED: {q}")
            typer.echo(f"    A: {files_a[:3]}")
            typer.echo(f"    B: {files_b[:3]}")


if __name__ == "__main__":
    app()
