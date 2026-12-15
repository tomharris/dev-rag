"""Tests for the all-repos refresh orchestrator (`devrag.ingest.refresh`).

The orchestrator is dependency-injected so these tests exercise the iteration,
missing-directory handling, and incremental/full branching without a real
embedder, vector store, or metadata DB.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from devrag.ingest.refresh import RefreshSummary, refresh_all_repos


class _Recorder:
    """Records (name, incremental) for each index call and (name) for removals."""

    def __init__(self) -> None:
        self.indexed: list[tuple[str, bool]] = []
        self.doc_indexed: list[tuple[str, bool]] = []
        self.removed: list[str] = []

    def index_repo(self, repo_dir: Path, repo_name: str, incremental: bool):
        self.indexed.append((repo_name, incremental))
        return f"code:{repo_name}"

    def index_repo_docs(self, repo_dir: Path, repo_name: str, incremental: bool):
        self.doc_indexed.append((repo_name, incremental))
        return f"docs:{repo_name}"

    def remove_repo(self, name: str) -> int:
        self.removed.append(name)
        return 7


def _existing(tmp_path: Path, name: str) -> tuple[str, str]:
    d = tmp_path / name
    d.mkdir()
    return (name, str(d))


def test_incremental_refresh_indexes_each_repo(tmp_path):
    rec = _Recorder()
    repos = [_existing(tmp_path, "alpha"), _existing(tmp_path, "beta")]

    summary = refresh_all_repos(
        repos,
        index_repo=rec.index_repo,
        index_repo_docs=rec.index_repo_docs,
        remove_repo=rec.remove_repo,
        full=False,
    )

    assert rec.indexed == [("alpha", True), ("beta", True)]
    assert rec.doc_indexed == [("alpha", True), ("beta", True)]
    assert rec.removed == []  # incremental never removes
    assert summary == RefreshSummary(refreshed=2, skipped=0, skipped_repos=[])


def test_missing_directory_is_skipped_not_fatal(tmp_path):
    rec = _Recorder()
    repos = [
        _existing(tmp_path, "alpha"),
        ("ghost", str(tmp_path / "does-not-exist")),
        _existing(tmp_path, "beta"),
    ]

    summary = refresh_all_repos(
        repos,
        index_repo=rec.index_repo,
        index_repo_docs=rec.index_repo_docs,
        remove_repo=rec.remove_repo,
        full=False,
    )

    # Healthy repos still refreshed; ghost neither indexed nor removed.
    assert rec.indexed == [("alpha", True), ("beta", True)]
    assert summary.refreshed == 2
    assert summary.skipped == 1
    assert summary.skipped_repos == [("ghost", str(tmp_path / "does-not-exist"))]


def test_full_removes_then_reindexes_non_incrementally(tmp_path):
    rec = _Recorder()
    repos = [_existing(tmp_path, "alpha")]

    summary = refresh_all_repos(
        repos,
        index_repo=rec.index_repo,
        index_repo_docs=rec.index_repo_docs,
        remove_repo=rec.remove_repo,
        full=True,
    )

    assert rec.removed == ["alpha"]
    assert rec.indexed == [("alpha", False)]
    assert rec.doc_indexed == [("alpha", False)]
    assert summary == RefreshSummary(refreshed=1, skipped=0, skipped_repos=[])


def test_full_does_not_remove_missing_repo(tmp_path):
    rec = _Recorder()
    repos = [("ghost", str(tmp_path / "nope"))]

    summary = refresh_all_repos(
        repos,
        index_repo=rec.index_repo,
        index_repo_docs=rec.index_repo_docs,
        remove_repo=rec.remove_repo,
        full=True,
    )

    assert rec.removed == []  # never touch a repo we can't re-index
    assert rec.indexed == []
    assert summary.skipped == 1


def test_docs_skipped_when_doc_indexer_absent(tmp_path):
    rec = _Recorder()
    repos = [_existing(tmp_path, "alpha")]

    summary = refresh_all_repos(
        repos,
        index_repo=rec.index_repo,
        index_repo_docs=None,
        remove_repo=rec.remove_repo,
        full=False,
    )

    assert rec.indexed == [("alpha", True)]
    assert rec.doc_indexed == []
    assert summary.refreshed == 1


def test_empty_registry_returns_zeroed_summary():
    rec = _Recorder()

    summary = refresh_all_repos(
        [],
        index_repo=rec.index_repo,
        index_repo_docs=rec.index_repo_docs,
        remove_repo=rec.remove_repo,
        full=False,
    )

    assert summary == RefreshSummary(refreshed=0, skipped=0, skipped_repos=[])
    assert rec.indexed == []


def test_each_repo_is_indexed_under_its_own_lock(tmp_path):
    from contextlib import contextmanager
    events = []

    @contextmanager
    def lock(name):
        events.append(f"lock {name}")
        yield
        events.append(f"unlock {name}")

    refresh_all_repos(
        [_existing(tmp_path, "alpha"), _existing(tmp_path, "beta"), ("ghost", "/nope")],
        index_repo=lambda d, name, inc: events.append(f"code {name}"),
        index_repo_docs=lambda d, name, inc: events.append(f"docs {name}"),
        lock=lock,
    )

    assert events == [
        "lock alpha", "code alpha", "docs alpha", "unlock alpha",
        "lock beta", "code beta", "docs beta", "unlock beta",
    ]


def test_partial_and_skipped_repos_do_not_count_as_complete(tmp_path):
    from devrag.types import IndexStats, DocIndexStats
    repos = [_existing(tmp_path, name) for name in ("code", "docs", "healthy")]
    repos.append(("offline", str(tmp_path / "offline")))
    summary = refresh_all_repos(
        repos,
        index_repo=lambda path, name, inc: IndexStats(files_failed=2 if name == "code" else 0),
        index_repo_docs=lambda path, name, inc: DocIndexStats(files_failed=1 if name == "docs" else 0),
    )
    assert summary.refreshed == 1
    assert summary.partial == 2
    assert summary.files_failed == 3
    assert summary.skipped == 1


def test_cli_and_mcp_report_same_partial_docs(tmp_path, monkeypatch, vector_store, sparse_encoder):
    from typer.testing import CliRunner
    from devrag import cli, mcp_server
    from devrag.stores.metadata_db import MetadataDB

    class Offline:
        def embed(self, texts):
            raise RuntimeError("offline")

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "project"
    root.mkdir()
    (root / "README.md").write_text("example")
    meta = MetadataDB(str(tmp_path / ".local/share/devrag/metadata.db"))
    meta.register_repo("project", str(root))
    monkeypatch.setattr(cli, "_make_embedder", lambda config: Offline())
    monkeypatch.setattr(cli, "_make_sparse_encoder", lambda config: sparse_encoder)
    monkeypatch.setattr(mcp_server.QdrantStore, "from_config", lambda config: vector_store)
    monkeypatch.setattr(mcp_server, "_metadata_db", meta)
    monkeypatch.setattr(mcp_server, "_vector_store", vector_store)
    monkeypatch.setattr(mcp_server, "_sparse_encoder", sparse_encoder)
    monkeypatch.setattr(mcp_server, "_embedder", Offline())
    monkeypatch.setattr(mcp_server, "_config", None)
    runner = CliRunner()
    result = runner.invoke(cli.app, ["index", "refresh"])
    assert result.exit_code == 1
    expected = "Refreshed 0 repo(s), partial 1 (1 file failed)."
    assert result.stdout.rstrip().endswith(expected)
    assert mcp_server.refresh().endswith(expected)
    assert "partial (1 file failed)" in mcp_server.status()
    assert "partial (1 file failed)" in runner.invoke(cli.app, ["status"]).stdout
    meta.close()


def test_named_reindex_records_missing_checkout(tmp_path, monkeypatch, vector_store):
    from typer.testing import CliRunner
    from devrag import cli
    from devrag.stores.metadata_db import MetadataDB
    from devrag.stores.qdrant_store import QdrantStore

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(QdrantStore, "from_config", lambda config: vector_store)
    meta = MetadataDB(str(tmp_path / ".local/share/devrag/metadata.db"))
    meta.begin_attempt("api", str(tmp_path / "missing"))
    meta.finish_attempt("api", "abc1234", 0)

    result = CliRunner().invoke(cli.app, ["reindex", "--name", "api"])
    assert result.exit_code == 1
    state = meta.get_repo_states()["api"]
    assert state.outcome == "skipped"
    assert state.commit == "abc1234"
    meta.close()


def test_mcp_index_records_missing_registered_checkout(tmp_path, monkeypatch):
    from devrag import mcp_server
    from devrag.stores.metadata_db import MetadataDB

    monkeypatch.setenv("HOME", str(tmp_path))
    root = tmp_path / "missing"
    meta = MetadataDB(str(tmp_path / "metadata.db"))
    meta.begin_attempt("api", str(root))
    meta.finish_attempt("api", "abc1234", 0)
    monkeypatch.setattr(mcp_server, "_metadata_db", meta)

    assert mcp_server.index_repo(str(root), name="api") == f"Error: path '{root}' does not exist."
    state = meta.get_repo_states()["api"]
    assert state.outcome == "skipped"
    assert state.commit == "abc1234"
    meta.close()


def test_missing_path_does_not_mark_another_checkout_skipped(tmp_path):
    from devrag.stores.metadata_db import MetadataDB

    meta = MetadataDB(str(tmp_path / "metadata.db"))
    meta.begin_attempt("api", str(tmp_path / "registered"))
    meta.finish_attempt("api", "abc1234", 0)
    refresh_all_repos(
        [("api", str(tmp_path / "other"))], meta=meta, index_repo=lambda *_: None,
    )
    assert meta.get_repo_states()["api"].outcome == "complete"
    meta.close()
