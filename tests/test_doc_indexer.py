import hashlib
import sqlite3
from pathlib import Path
from unittest.mock import MagicMock
import pytest
from devrag.ingest.doc_indexer import DocIndexer, chunk_document, split_markdown


def test_split_markdown_by_headings():
    text = "# Introduction\n\nThis is the intro.\n\n## Architecture\n\n### Components\n\nThe system has three parts.\n\n## Deployment\n\nDeploy with Docker.\n"
    sections = split_markdown(text)
    assert len(sections) >= 3
    paths = [s["section_path"] for s in sections]
    assert any("Introduction" in p for p in paths)
    assert any("Architecture" in p for p in paths)
    assert any("Deployment" in p for p in paths)


def test_split_markdown_preserves_hierarchy():
    text = "# Top\n\n## Middle\n\n### Bottom\n\nContent here.\n"
    sections = split_markdown(text)
    bottom = next(s for s in sections if "Bottom" in s["section_path"])
    assert bottom["section_path"] == "Top > Middle > Bottom"


def test_chunk_document_respects_max_tokens():
    long_text = "# Title\n\n" + ("This is a paragraph with enough words. " * 100 + "\n\n") * 5
    chunks = chunk_document(text=long_text, file_path="docs/long.md", max_tokens=100, overlap_tokens=10)
    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk.text) <= 100 * 4 + 200


def test_chunk_document_includes_metadata():
    text = "# API Guide\n\n## Authentication\n\nUse Bearer tokens.\n"
    chunks = chunk_document(text=text, file_path="docs/api.md", max_tokens=512, overlap_tokens=50)
    assert len(chunks) >= 1
    for chunk in chunks:
        assert chunk.metadata["file_path"] == "docs/api.md"
        assert chunk.metadata["language"] == "markdown"
        assert "section_path" in chunk.metadata
        assert chunk.metadata["chunk_type"] == "document"


def test_chunk_document_plain_text():
    text = "First paragraph.\n\nSecond paragraph.\n\nThird paragraph.\n"
    chunks = chunk_document(text=text, file_path="notes.txt", max_tokens=512, overlap_tokens=50)
    assert len(chunks) >= 1
    assert chunks[0].metadata["language"] == "text"


def test_chunk_ids_deterministic():
    text = "# Hello\n\nWorld.\n"
    c1 = chunk_document(text=text, file_path="a.md", max_tokens=512, overlap_tokens=50)
    c2 = chunk_document(text=text, file_path="a.md", max_tokens=512, overlap_tokens=50)
    assert [c.id for c in c1] == [c.id for c in c2]


def test_doc_indexer_indexes_directory(tmp_dir, sparse_encoder):
    docs_dir = tmp_dir / "docs"
    docs_dir.mkdir()
    (docs_dir / "guide.md").write_text("# User Guide\n\nHow to use the app.\n\n## Setup\n\nInstall deps.\n")
    (docs_dir / "notes.txt").write_text("Some plain text notes.\n")
    (docs_dir / "image.png").write_bytes(b"\x89PNG")
    store = MagicMock()
    meta = MagicMock()
    meta.get_file_hash.return_value = None
    embedder = MagicMock()
    embedder.embed = MagicMock(side_effect=lambda texts: [[0.1] * 768 for _ in texts])
    indexer = DocIndexer(store, meta, embedder, sparse_encoder)
    stats = indexer.index_docs(docs_dir, glob_patterns=["**/*.md", "**/*.txt"])
    assert stats.files_scanned >= 2
    assert stats.files_indexed >= 2
    assert stats.chunks_created >= 2
    store.upsert.assert_called()
    embedder.embed.assert_called()


# ---------------------------------------------------------------------------
# index_repo_docs — per-repo doc indexing alongside code
# ---------------------------------------------------------------------------

import subprocess

from devrag.stores.metadata_db import MetadataDB


def _git_init(repo: Path) -> None:
    subprocess.run(["git", "init", str(repo)], capture_output=True, check=True)
    subprocess.run(["git", "config", "user.email", "t@t.com"], cwd=str(repo), capture_output=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=str(repo), capture_output=True)


@pytest.fixture
def repo_doc_deps(tmp_dir, vector_store, sparse_encoder):
    meta = MetadataDB(str(tmp_dir / "meta.db"))
    embedder = MagicMock()
    embedder.embed = MagicMock(side_effect=lambda texts: [[0.1] * 768 for _ in texts])
    return vector_store, meta, embedder, sparse_encoder


def test_index_repo_docs_indexes_and_tags_repo(tmp_dir, repo_doc_deps):
    store, meta, embedder, sparse_encoder = repo_doc_deps
    repo = tmp_dir / "repo"
    repo.mkdir()
    _git_init(repo)
    (repo / "README.md").write_text("# Project\n\nWhat it does.\n\n## Usage\n\nRun it.\n")
    (repo / "docs").mkdir()
    (repo / "docs" / "guide.md").write_text("# Guide\n\nHow to use.\n")
    (repo / "main.py").write_text("def hello():\n    return 'world'\n")  # not a doc — must be ignored

    indexer = DocIndexer(store, meta, embedder, sparse_encoder)
    stats = indexer.index_repo_docs(repo, repo_name="myrepo")

    assert stats.files_scanned == 2  # only the two .md files, not main.py
    assert stats.files_indexed == 2
    assert stats.chunks_created >= 2
    assert store.count("documents") >= 2

    # Doc chunks are tracked under the repo namespace, and carry the repo tag.
    readme_chunks = meta.get_chunks_for_file("README.md", repo="myrepo")
    assert readme_chunks
    payload = store.get_by_ids("documents", readme_chunks[:1]).metadatas[0]
    assert payload["repo"] == "myrepo"
    assert payload["chunk_type"] == "document"


def test_index_repo_docs_incremental_skips_unchanged(tmp_dir, repo_doc_deps):
    store, meta, embedder, sparse_encoder = repo_doc_deps
    repo = tmp_dir / "repo"
    repo.mkdir()
    _git_init(repo)
    (repo / "README.md").write_text("# Project\n\nWhat it does.\n")
    indexer = DocIndexer(store, meta, embedder, sparse_encoder)
    s1 = indexer.index_repo_docs(repo, repo_name="myrepo")
    assert s1.files_indexed == 1
    embedder.embed.reset_mock()
    s2 = indexer.index_repo_docs(repo, repo_name="myrepo", incremental=True)
    assert s2.files_skipped == 1
    assert s2.files_indexed == 0
    embedder.embed.assert_not_called()


def test_index_repo_docs_removes_deleted_doc(tmp_dir, repo_doc_deps):
    store, meta, embedder, sparse_encoder = repo_doc_deps
    repo = tmp_dir / "repo"
    repo.mkdir()
    _git_init(repo)
    (repo / "README.md").write_text("# Project\n\nWhat it does.\n")
    (repo / "EXTRA.md").write_text("# Extra\n\nDelete me.\n")
    indexer = DocIndexer(store, meta, embedder, sparse_encoder)
    indexer.index_repo_docs(repo, repo_name="myrepo")
    extra_chunks = meta.get_chunks_for_file("EXTRA.md", repo="myrepo")
    assert extra_chunks

    (repo / "EXTRA.md").unlink()
    stats = indexer.index_repo_docs(repo, repo_name="myrepo")
    assert stats.files_removed == 1
    assert meta.get_chunks_for_file("EXTRA.md", repo="myrepo") == []
    # The deleted doc's chunks are gone from the documents collection.
    assert store.get_by_ids("documents", extra_chunks).ids == []


def test_index_repo_docs_isolates_failing_file(tmp_dir, repo_doc_deps):
    """One file that fails to embed is counted and skipped, not fatal — and the
    other files in the same repo still get indexed."""
    store, meta, embedder, sparse_encoder = repo_doc_deps
    repo = tmp_dir / "repo"
    repo.mkdir()
    _git_init(repo)
    (repo / "GOOD.md").write_text("# Good\n\nThis indexes fine.\n")
    (repo / "BAD.md").write_text("# Bad\n\nThis one explodes on embed.\n")

    def embed(texts):
        if any("explodes" in t for t in texts):
            raise RuntimeError("Ollama embed failed (400): input length exceeds context length")
        return [[0.1] * 768 for _ in texts]

    embedder.embed = MagicMock(side_effect=embed)
    indexer = DocIndexer(store, meta, embedder, sparse_encoder)
    stats = indexer.index_repo_docs(repo, repo_name="myrepo")

    assert stats.files_failed == 1
    assert stats.files_indexed == 1  # GOOD.md still got in
    assert meta.get_chunks_for_file("GOOD.md", repo="myrepo")


def test_failed_file_is_retried_not_skipped(tmp_dir, repo_doc_deps):
    """A file whose embed fails must NOT have its hash persisted, so the next
    incremental run retries it instead of treating it as done."""
    store, meta, embedder, sparse_encoder = repo_doc_deps
    repo = tmp_dir / "repo"
    repo.mkdir()
    _git_init(repo)
    (repo / "FLAKY.md").write_text("# Flaky\n\nFails the first time only.\n")

    calls = {"n": 0}

    def embed(texts):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("transient embed failure")
        return [[0.1] * 768 for _ in texts]

    embedder.embed = MagicMock(side_effect=embed)
    indexer = DocIndexer(store, meta, embedder, sparse_encoder)

    s1 = indexer.index_repo_docs(repo, repo_name="myrepo")
    assert s1.files_failed == 1
    assert meta.get_file_hash("FLAKY.md", repo="myrepo") is None

    # Second incremental run retries (hash was never stored) and succeeds.
    s2 = indexer.index_repo_docs(repo, repo_name="myrepo", incremental=True)
    assert s2.files_indexed == 1
    assert s2.files_skipped == 0
    assert meta.get_chunks_for_file("FLAKY.md", repo="myrepo")


def test_split_markdown_ignores_hash_comments_inside_code_fences():
    text = (
        "# Setup\n"
        "Install it:\n"
        "```bash\n"
        "# install dependencies\n"
        "uv sync\n"
        "```\n"
        "~~~yaml\n"
        "# retrieval settings\n"
        "top_k: 20\n"
        "~~~\n"
        "## Usage\n"
        "Run it.\n"
    )
    sections = split_markdown(text)
    assert [s["section_path"] for s in sections] == ["Setup", "Setup > Usage"]
    assert "uv sync" in sections[0]["content"] and "top_k: 20" in sections[0]["content"]


def test_split_markdown_unclosed_fence_swallows_rest():
    sections = split_markdown("# A\n```\n# not a heading\n")
    assert [s["section_path"] for s in sections] == ["A"]


def test_matching_readmes_are_independent(tmp_dir, repo_doc_deps):
    store, meta, *_ = repo_doc_deps
    indexer = DocIndexer(*repo_doc_deps)
    ids = {}
    for name in ("alpha", "beta"):
        root = tmp_dir / name
        root.mkdir()
        (root / "README.md").write_text(f"# Setup\n{name}")
        assert indexer.index_repo_docs(root, name).files_indexed == 1
        ids[name], = meta.get_chunks_for_file("README.md", repo=name)
    assert ids["alpha"] != ids["beta"]
    assert store.count("documents") == 2

    (tmp_dir / "alpha/README.md").write_text("# Setup\nupdated")
    indexer.index_repo_docs(tmp_dir / "alpha", "alpha")
    for name, expected in (("alpha", "updated"), ("beta", "beta")):
        assert meta.get_chunks_for_file("README.md", repo=name) == [ids[name]]
        result = store.get_by_ids("documents", [ids[name]])
        assert result.documents == [expected]
        assert result.metadatas[0]["repo"] == name

    (tmp_dir / "beta/README.md").unlink()
    assert indexer.index_repo_docs(tmp_dir / "beta", "beta").files_removed == 1
    assert not meta.get_chunks_for_file("README.md", repo="beta")
    assert store.count("documents") == 1
    assert store.get_by_ids("documents", [ids["alpha"]]).documents == ["updated"]


def test_upgrade_colliding_readmes_resumes_per_file(tmp_dir, vector_store, sparse_encoder, monkeypatch):
    db = str(tmp_dir / "legacy.db")
    path = "README.md"
    legacy = hashlib.sha256(b"doc:README.md:Setup:0").hexdigest()[:16]
    with sqlite3.connect(db) as conn:
        conn.execute("""CREATE TABLE file_hashes (
            repo TEXT, file_path TEXT, hash TEXT, last_indexed TIMESTAMP,
            PRIMARY KEY (repo, file_path))""")
        for name in ("alpha", "beta"):
            text = f"# Setup\n{name}"
            conn.execute("INSERT INTO file_hashes VALUES (?, ?, ?, NULL)",
                         (name, path, hashlib.sha256(text.encode()).hexdigest()))
            if name == "beta":  # alpha's checkout is initially unavailable
                (tmp_dir / name).mkdir()
                (tmp_dir / name / path).write_text(text)

    meta = MetadataDB(db)
    store = vector_store
    embedder = MagicMock()
    embedder.embed.side_effect = lambda texts: [[0.1] * 768 for _ in texts]
    # The last writer owns the only surviving mapping and point.
    meta.set_chunk_source(legacy, path, 0, 0, repo="beta")
    store.upsert("documents", [legacy], [[0.1] * 768], ["beta"],
                 [{"repo": "beta", "file_path": path}])
    meta.set_chunk_source("code", "main.py", 1, 2, repo="beta")
    store.upsert("code_chunks", ["code"], [[0.1] * 768], ["code"], [{}])
    standalone = tmp_dir / "standalone"
    standalone.mkdir()
    guide = standalone / "guide.md"
    guide.write_text("# Setup\nstandalone")
    original = hashlib.sha256(f"doc:{guide}:Setup:0".encode()).hexdigest()[:16]
    indexer = DocIndexer(store, meta, embedder, sparse_encoder)
    indexer.index_docs(standalone)
    assert meta.get_chunks_for_file(str(guide)) == [original]

    indexer.index_repo_docs(tmp_dir / "alpha", "alpha")
    assert meta.get_file_hash(path, repo="alpha")
    # Simulate an acknowledged upsert whose replacement isn't visible yet.
    with monkeypatch.context() as patch:
        patch.setattr(store, "upsert", MagicMock())
        assert indexer.index_repo_docs(tmp_dir / "beta", "beta").files_failed == 1
    assert legacy in meta.get_chunks_for_file(path, repo="beta")
    assert store.get_by_ids("documents", [legacy]).documents == ["beta"]
    meta.close()

    meta = MetadataDB(db)
    indexer = DocIndexer(store, meta, embedder, sparse_encoder)
    (tmp_dir / "alpha").mkdir()
    (tmp_dir / "alpha" / path).write_text("# Setup\nalpha")
    for name in ("beta", "alpha"):
        assert indexer.index_repo_docs(tmp_dir / name, name).files_indexed == 1
        current, = meta.get_chunks_for_file(path, repo=name)
        assert current != legacy
        assert store.get_by_ids("documents", [current]).documents == [name]
        assert indexer.index_repo_docs(tmp_dir / name, name).files_skipped == 1
    assert not store.get_by_ids("documents", [legacy]).ids
    assert store.count("documents") == 3
    assert store.get_by_ids("documents", [original]).documents == ["standalone"]
    assert meta.get_chunks_for_file("main.py", repo="beta") == ["code"]
    assert store.get_by_ids("code_chunks", ["code"]).documents == ["code"]
    meta.close()


def test_absolute_doc_migration_verifies_before_cleanup(tmp_dir, repo_doc_deps, monkeypatch):
    store, meta, *_ = repo_doc_deps
    root = tmp_dir / "repo"
    root.mkdir()
    path = root / "guide.md"
    path.write_text("# Setup\nnew")
    meta.set_file_hash(str(path), "legacy", repo="repo")
    meta.set_chunk_source("old", str(path), 0, 0, repo="repo")
    store.upsert("documents", ["old"], [[0.1] * 768], ["old"], [{"repo": "repo"}])
    indexer = DocIndexer(*repo_doc_deps)

    with monkeypatch.context() as patch:
        patch.setattr(store, "upsert", MagicMock())
        assert indexer.index_repo_docs(root, "repo").files_failed == 1
    assert store.get_by_ids("documents", ["old"]).documents == ["old"]
    assert meta.get_chunks_for_file(str(path), repo="repo") == ["old"]
    assert indexer.index_repo_docs(root, "repo").files_indexed == 1
    assert meta.get_file_hash(str(path), repo="repo") is None
    assert not store.get_by_ids("documents", ["old"]).ids
    ids = meta.get_chunks_for_file("guide.md", repo="repo")
    assert store.get_by_ids("documents", ids).documents == ["new"]


def test_repo_id_applies_to_all_split_chunks():
    text = "# Guide\n" + ("one two three four five six seven eight\n\n" * 5)

    def ids(repo):
        return [c.id for c in chunk_document(text, "guide.md", max_tokens=5,
                                             overlap_tokens=0, repo=repo)]

    alpha = ids("alpha")
    assert len(alpha) > 1
    assert alpha == ids("alpha")
    assert set(alpha).isdisjoint(ids("beta"))
    assert set(alpha).isdisjoint(ids(""))


def test_retry_after_interrupted_legacy_deletion(tmp_dir, repo_doc_deps, monkeypatch):
    store, meta, *_ = repo_doc_deps
    root = tmp_dir / "repo"
    root.mkdir()
    path = root / "guide.md"
    path.write_text("# Setup\ncontent")
    meta.set_file_hash(path.name, hashlib.sha256(path.read_bytes()).hexdigest(), repo="repo")
    meta.set_chunk_source("legacy", path.name, 0, 0, repo="repo")
    store.upsert("documents", ["legacy"], [[0.1] * 768], ["content"], [{"repo": "repo"}])
    indexer = DocIndexer(*repo_doc_deps)
    with monkeypatch.context() as patch:
        patch.setattr(store, "delete", MagicMock(side_effect=RuntimeError("interrupted")))
        assert indexer.index_repo_docs(root, "repo").files_failed == 1
    assert store.count("documents") == 2
    assert meta.get_chunks_for_file(path.name, repo="repo") == ["legacy"]

    assert indexer.index_repo_docs(root, "repo").files_indexed == 1
    assert store.count("documents") == 1
    assert not store.get_by_ids("documents", ["legacy"]).ids
    assert indexer.index_repo_docs(root, "repo").files_skipped == 1


@pytest.mark.parametrize("failure", ["embed", "batch", "commit"])
def test_recover_document_after_restart(tmp_dir, repo_doc_deps, monkeypatch, failure):
    store, meta, embedder, sparse = repo_doc_deps
    root = tmp_dir / "repo"
    root.mkdir()
    path = root / "guide.md"
    original = "# A\nfirst\n# B\nsecond"
    path.write_text(original)
    indexer = DocIndexer(*repo_doc_deps)
    indexer.index_repo_docs(root, "repo")
    old = set(meta.get_chunks_for_file(path.name, "repo"))
    digest = meta.get_file_hash(path.name, "repo")
    path.write_text("# A\nchanged\n# C\nextra\n# D\nlast")

    with monkeypatch.context() as patch:
        if failure == "embed":
            patch.setattr(embedder, "embed", MagicMock(side_effect=RuntimeError))
        elif failure == "batch":
            patch.setattr("devrag.stores.qdrant_store._UPSERT_BATCH_SIZE", 2)
            upsert = store._client.upsert
            def interrupt(**kwargs):
                upsert(**kwargs)
                raise RuntimeError("interrupted after first batch")
            patch.setattr(store._client, "upsert", interrupt)
        else:
            write = MetadataDB.write_file
            def interrupt(*args):
                write(*args)
                raise RuntimeError("before commit")
            patch.setattr(MetadataDB, "write_file", staticmethod(interrupt))
        assert indexer.index_repo_docs(root, "repo").files_failed == 1

    assert set(meta.get_chunks_for_file(path.name, "repo")) == old
    assert meta.get_file_hash(path.name, "repo") == digest
    if failure == "embed":
        assert store.count("documents") == 2
        assert not meta.pending_keys("documents", "repo")
    else:
        assert meta.pending_keys("documents", "repo") == {path.name}
    meta.close()
    store._client.close()
    from devrag.stores.qdrant_store import QdrantStore
    store = QdrantStore(path=str(tmp_dir / "qdrant"))
    meta = MetadataDB(str(tmp_dir / "meta.db"))
    # Revert to the committed hash. Pending work must override the hash skip.
    path.write_text(original)
    DocIndexer(store, meta, embedder, sparse).index_repo_docs(root, "repo")
    assert not meta.pending_keys("documents", "repo")
    assert set(meta.get_chunks_for_file(path.name, "repo")) == old
    assert store.count("documents") == 2
    assert set(store.get_by_ids("documents", list(old)).documents) == {"first", "second"}
    meta.close()
    store._client.close()
