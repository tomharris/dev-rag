from concurrent.futures import ThreadPoolExecutor, TimeoutError
from threading import Event

import pytest
import respx
from typer.testing import CliRunner

from devrag import cli, mcp_server
from devrag.stores.metadata_db import MetadataDB


class Dense:
    def embed(self, texts):
        return [[0.1] * 768 for _ in texts]


@pytest.fixture
def checkout(tmp_path, monkeypatch, vector_store, sparse_encoder):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    repo = tmp_path / "app"
    repo.mkdir()
    (repo / "README.md").write_text("first")
    meta = MetadataDB(str(tmp_path / ".local/share/devrag/metadata.db"))
    monkeypatch.setattr(cli, "_make_embedder", lambda config: Dense())
    monkeypatch.setattr(cli, "_make_sparse_encoder", lambda config: sparse_encoder)
    monkeypatch.setattr("devrag.stores.qdrant_store.QdrantClient", lambda **kw: vector_store._client)
    vector_store = mcp_server.QdrantStore.from_config(mcp_server.DevragConfig())
    monkeypatch.setattr(mcp_server, "_metadata_db", meta)
    monkeypatch.setattr(mcp_server, "_vector_store", vector_store)
    monkeypatch.setattr(mcp_server, "_sparse_encoder", sparse_encoder)
    monkeypatch.setattr(mcp_server, "_embedder", Dense())
    monkeypatch.setattr(mcp_server, "_config", None)
    yield repo, meta, vector_store
    meta.close()


def test_cli_and_mcp_share_repository_lifecycle(checkout):
    repo, meta, store = checkout
    runner = CliRunner()
    done = "Refreshed 1 repo(s)."
    assert runner.invoke(cli.app, ["index", "repo", str(repo)]).exit_code == 0
    assert mcp_server.refresh().endswith(done)
    assert mcp_server.reindex_repo("app").endswith(done)
    assert store.count("documents") == 1
    assert mcp_server.remove_repo("app") == "Removed repo 'app' (1 chunks deleted)."
    assert meta.get_all_repos() == []
    assert store.count("documents") == 0
    assert mcp_server.index_repo(str(repo)).endswith(done)
    assert runner.invoke(cli.app, ["index", "refresh"]).stdout.rstrip().endswith(done)
    assert runner.invoke(cli.app, ["reindex", "--name", "app"]).stdout.rstrip().endswith(done)
    assert runner.invoke(cli.app, ["index", "remove-repo", "app"]).exit_code == 0
    assert meta.get_all_repos() == []
    assert store.count("documents") == 0


@pytest.mark.parametrize("reset", [False, True])
def test_cleanup_waits_for_active_writer(checkout, monkeypatch, reset):
    repo, meta, store = checkout
    if not reset:
        meta.register_repo("app", str(repo))
    writing, release, started = Event(), Event(), Event()
    upsert = store.upsert

    def paused(**kwargs):
        writing.set()
        assert release.wait(10)
        upsert(**kwargs)

    def cleanup():
        started.set()
        args = ["reindex", "--all"] if reset else ["index", "remove-repo", "app"]
        return CliRunner().invoke(cli.app, args)

    monkeypatch.setattr(store, "upsert", paused)
    with ThreadPoolExecutor(2) as pool:
        writer = pool.submit(mcp_server.index_docs, str(repo)) if reset else pool.submit(mcp_server.refresh)
        assert writing.wait(10)
        cleanup_result = pool.submit(cleanup)
        try:
            assert started.wait(10)
            with pytest.raises(TimeoutError):
                cleanup_result.result(timeout=0.25)
        finally:
            release.set()
        writer.result(timeout=10)
        assert cleanup_result.result(timeout=10).exit_code == 0
    assert store.count("documents") == 0
    assert meta.get_all_repos() == []
    assert meta.get_chunks_for_file("README.md", "app") == []


API = "https://api.github.com/repos"
OLD, NEW = "2026-01-01T00:00:00Z", "2026-01-02T00:00:00Z"


def _item(number, **extra):
    return {"number": number, "title": "Add retries", "body": "Retry on 503", "state": "open",
            "user": {"login": "sam"}, "labels": [], "created_at": NEW, "updated_at": NEW,
            "merged_at": None, "html_url": "", **extra}


@pytest.fixture
def github(monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "test-token")
    with respx.mock(assert_all_called=False) as router:
        yield router


def _serve_pr(github, slug):
    github.get(f"{API}/{slug}/pulls").respond(json=[_item(7)])
    github.get(f"{API}/{slug}/pulls/7/files").respond(json=[])
    github.get(f"{API}/{slug}/pulls/7/comments").respond(json=[])


def _refresh_cli(*args):
    return CliRunner().invoke(cli.app, ["index", "refresh", *args])


@pytest.mark.parametrize("run", [lambda: _refresh_cli().stdout, lambda: mcp_server.refresh()],
                         ids=["cli", "mcp"])
def test_refresh_syncs_previously_synced_prs_and_issues(checkout, github, run):
    repo, meta, store = checkout
    meta.register_repo("app", str(repo))
    meta.set_pr_sync_cursor("acme/app", OLD)
    meta.set_issue_sync_cursor("acme/app", OLD)
    _serve_pr(github, "acme/app")
    github.get(f"{API}/acme/app/issues").respond(json=[_item(8)])
    github.get(f"{API}/acme/app/issues/8/comments").respond(json=[])

    output = run()

    assert output.rstrip().endswith("Ran 2 GitHub sync(s).")
    assert store.count("documents") == 1
    assert store.count("pr_diffs") == 1
    assert store.count("issue_descriptions") == 1
    assert meta.get_pr_sync_cursor("acme/app") == NEW
    assert meta.get_issue_sync_cursor("acme/app") == NEW


def test_refresh_syncs_github_without_registered_repos(checkout, github):
    _, meta, store = checkout
    meta.set_pr_sync_cursor("acme/app", OLD)
    _serve_pr(github, "acme/app")
    assert _refresh_cli().exit_code == 0
    assert store.count("pr_diffs") == 1


def test_refresh_continues_past_a_failed_github_sync_and_exits_1(checkout, github):
    _, meta, store = checkout
    meta.set_pr_sync_cursor("acme/app", OLD)
    meta.set_pr_sync_cursor("acme/aaa-deleted", OLD)
    github.get(f"{API}/acme/aaa-deleted/pulls").respond(404)
    _serve_pr(github, "acme/app")

    result = _refresh_cli()

    assert result.exit_code == 1
    assert "Failed to sync PRs for acme/aaa-deleted" in result.stdout
    assert "Ran 1 GitHub sync(s), failed 1." in result.stdout
    assert meta.get_pr_sync_cursor("acme/aaa-deleted") == OLD
    assert store.count("pr_diffs") == 1


def test_refresh_without_a_token_warns_and_still_indexes_code_and_docs(checkout, github, monkeypatch):
    repo, meta, store = checkout
    monkeypatch.delenv("GITHUB_TOKEN")
    meta.register_repo("app", str(repo))
    meta.set_pr_sync_cursor("acme/app", OLD)

    result = _refresh_cli()

    assert result.exit_code == 0
    assert "skipping GitHub PRs: GITHUB_TOKEN environment variable not set." in result.stdout
    assert store.count("documents") == 1
    assert not github.calls


@pytest.mark.parametrize("scoped", [False, True], ids=["no-github", "path"])
def test_refresh_leaves_github_alone_when_opted_out_or_scoped(checkout, github, scoped):
    repo, meta, store = checkout
    meta.register_repo("app", str(repo))
    meta.set_pr_sync_cursor("acme/app", OLD)
    result = _refresh_cli(*(["--path", str(repo)] if scoped else ["--no-github"]))
    assert result.exit_code == 0
    assert store.count("documents") == 1
    assert not github.calls
