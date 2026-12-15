from concurrent.futures import ThreadPoolExecutor, TimeoutError
from threading import Event

import pytest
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
