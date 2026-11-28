import hashlib
import importlib

import pytest
from typer.testing import CliRunner

from devrag.ingest.code_indexer import extract_chunks_from_file
from devrag.retrieve.chunk_lookup import get_chunk
from devrag.stores.metadata_db import MetadataDB
from devrag.utils.formatters import format_chunk

BODY = "".join(f"    step_{i:03}()\n" for i in range(300))
SOURCE = "import os\n\n\ndef run(x):\n" + BODY + "\n\ndef other():\n    return 1\n"


@pytest.fixture
def meta(tmp_dir):
    return MetadataDB(str(tmp_dir / "m.db"))


@pytest.fixture
def root(tmp_dir):
    path = tmp_dir / "api"
    path.mkdir()
    return path


@pytest.fixture
def index(vector_store, meta, root):
    def _index(name, source, **overrides):
        path = root / name
        path.write_text(source)
        meta.register_repo("api", str(root))
        meta.set_file_hash(name, hashlib.sha256(path.read_bytes()).hexdigest(), repo="api")
        chunks = extract_chunks_from_file(path, repo_name="api", stored_path=name)
        vector_store.upsert("code_chunks", [c.id for c in chunks], [[0.1] * 768] * len(chunks),
                            [c.text for c in chunks], [{**c.metadata, **overrides} for c in chunks])
        return {c.metadata["entity_name"]: c for c in chunks}
    return _index


def test_returns_source_past_the_index_truncation_limit(vector_store, meta, index):
    chunk = index("a.py", SOURCE)["run"]
    assert "step_299()" not in chunk.text
    found = get_chunk(vector_store, meta, chunk.id)
    assert found.lines[0] == "def run(x):"
    assert found.lines[-1] == "    step_299()"
    assert (found.first_line, found.from_source) == (4, True)


def test_whole_file_chunk_returns_the_whole_file(vector_store, meta, index):
    chunk = index("a.sh", "echo start\n" + "echo middle\n" * 400 + "echo end\n")["a.sh"]
    assert get_chunk(vector_store, meta, chunk.id).lines[-1] == "echo end"


def test_file_changed_since_indexing_falls_back_to_indexed_text(vector_store, meta, index, root):
    chunk = index("a.py", SOURCE)["run"]
    (root / "a.py").write_text("SECRET = 1\n" + SOURCE)
    found = get_chunk(vector_store, meta, chunk.id)
    assert found.from_source is False
    assert "step_000()" in "\n".join(found.lines)
    assert "SECRET" not in "\n".join(found.lines)
    assert "changed since it was indexed" in found.note


def test_deleted_file_falls_back_to_indexed_text(vector_store, meta, index, root):
    chunk = index("a.py", SOURCE)["run"]
    (root / "a.py").unlink()
    found = get_chunk(vector_store, meta, chunk.id)
    assert found.from_source is False
    assert "def run(x):" in found.lines


def test_unregistered_repo_falls_back_to_indexed_text(vector_store, meta, index):
    chunk = index("a.py", SOURCE)["run"]
    meta.remove_repo("api")
    assert get_chunk(vector_store, meta, chunk.id).from_source is False


@pytest.mark.parametrize("kind", ["dotdot", "symlink"])
def test_never_reads_outside_the_repo_root(vector_store, meta, index, tmp_dir, root, kind):
    outside = tmp_dir / "secret.py"
    outside.write_text("SECRET = 1\n")
    stored = "../secret.py"
    if kind == "symlink":
        stored = "link.py"
        (root / stored).symlink_to(outside)
    # A matching hash, so only the containment check can refuse it.
    meta.set_file_hash(stored, hashlib.sha256(outside.read_bytes()).hexdigest(), repo="api")
    chunk = index("a.py", "def run(x):\n    return x\n", file_path=stored)["run"]
    found = get_chunk(vector_store, meta, chunk.id)
    assert found.from_source is False
    assert "SECRET" not in "\n".join(found.lines)


def test_non_code_chunk_returns_stored_text(vector_store, meta):
    vector_store.upsert("pr_diffs", ["d1"], [[0.1] * 768], ["+a\n+b"],
                        [{"chunk_type": "diff", "pr_number": 7, "pr_title": "T", "file_path": "a.py", "repo": "api"}])
    found = get_chunk(vector_store, meta, "d1")
    assert found.lines == ["+a", "+b"]
    assert "PR #7" in format_chunk("d1", found)


@pytest.mark.parametrize("chunk_id", ["nope", "", "  "])
def test_unknown_id_is_reported(vector_store, meta, chunk_id):
    assert get_chunk(vector_store, meta, chunk_id) is None
    assert "No chunk" in format_chunk(chunk_id, None)


def test_long_chunk_pages_without_gaps(vector_store, meta, index):
    chunk = index("a.py", SOURCE)["run"]
    found = get_chunk(vector_store, meta, chunk.id)
    seen, start, pages = [], 0, 0
    while True:
        out = format_chunk(chunk.id, found, start_line=start, max_tokens=400)
        seen += [ln for ln in out.splitlines() if "step_" in ln]
        pages += 1
        if "start_line=" not in out:
            break
        start = int(out.split("start_line=")[1].split()[0].strip(").`"))
        assert len(out) <= 400 * 4
    assert pages > 1
    assert seen == [f"    step_{i:03}()" for i in range(300)]


def test_start_line_past_the_end_says_so(vector_store, meta, index):
    chunk = index("a.py", SOURCE)["run"]
    out = format_chunk(chunk.id, get_chunk(vector_store, meta, chunk.id), start_line=9999)
    assert "lines 4-304" in out


def test_mcp_tool_and_cli_return_full_source(vector_store, meta, index, monkeypatch):
    chunk = index("a.py", SOURCE)["run"]
    import devrag.cli as cli
    import devrag.mcp_server as mod
    from devrag.stores.qdrant_store import QdrantStore
    mod = importlib.reload(mod)
    mod._vector_store, mod._metadata_db = vector_store, meta
    try:
        assert "step_299()" in mod.get_chunk(chunk.id)
    finally:
        importlib.reload(mod)
    monkeypatch.setattr(QdrantStore, "from_config", classmethod(lambda cls, config: vector_store))
    monkeypatch.setattr("devrag.stores.metadata_db.MetadataDB", lambda path: meta)
    result = CliRunner().invoke(cli.app, ["chunk", chunk.id])
    assert result.exit_code == 0
    assert "step_299()" in result.output


def test_search_applies_the_token_budget(monkeypatch):
    import devrag.mcp_server as mod
    from devrag.types import SearchResult
    mod = importlib.reload(mod)
    results = [SearchResult(chunk_id="c1", text="line of code\n" * 45, score=1.0, metadata={"file_path": "a.py"})]
    for name in ("_get_vector_store", "_get_embedder", "_get_sparse_encoder", "_get_reranker", "_get_metadata_db"):
        monkeypatch.setattr(mod, name, lambda: None)
    monkeypatch.setattr(mod, "search_rank_dedupe", lambda *a, **k: results)
    monkeypatch.setattr(mod, "log_search", lambda *a, **k: None)
    monkeypatch.setattr(mod, "_preferred_repo", lambda: "")
    try:
        assert len(mod.search("q", max_tokens=60)) <= 60 * 4
        assert mod.search("q", max_tokens=5000).count("line of code") == 45
    finally:
        monkeypatch.undo()
        importlib.reload(mod)
