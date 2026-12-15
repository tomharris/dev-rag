import hashlib
import subprocess
from datetime import datetime, timezone

import pytest

from devrag.ingest.code_indexer import CodeIndexer
from devrag.config import CodeConfig
from devrag.retrieve.freshness import CHANGED, DELETED, check_freshness
from devrag.stores.metadata_db import MetadataDB
from devrag.types import SearchResult
from devrag.utils.formatters import format_search_results, format_symbols

NOW = datetime(2026, 11, 28, 12, 0, tzinfo=timezone.utc)


@pytest.fixture
def meta(tmp_dir):
    return MetadataDB(str(tmp_dir / "m.db"))


@pytest.fixture
def root(tmp_dir, meta):
    path = tmp_dir / "api"
    path.mkdir()
    meta.register_repo("api", str(path))
    (path / "a.py").write_text("x = 1\n")
    meta.set_file_hash("a.py", hashlib.sha256(b"x = 1\n").hexdigest(), repo="api")
    return path


def _git(root, *args):
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=root,
        check=True, capture_output=True, text=True).stdout.strip()


def _commit(root):
    if not (root / ".git").exists():
        _git(root, "init", "-q")
    _git(root, "commit", "-q", "--allow-empty", "-m", "c")
    return _git(root, "rev-parse", "HEAD")


def _set_state(meta, commit, last_indexed):
    meta._conn.execute("UPDATE code_repos SET indexed_commit = ?, last_indexed = ?",
                       (commit, last_indexed))


def _code(chunk_id="c1", file_path="a.py", repo="api", **md):
    return SearchResult(chunk_id=chunk_id, text="x = 1", score=1.0, metadata={
        "entity_type": "function", "entity_name": "x", "repo": repo,
        "file_path": file_path, "line_range": "1-1", **md})


def test_unchanged_file_is_not_flagged(meta, root):
    assert check_freshness([_code()], meta, NOW).stale == {}


def test_changed_file_is_flagged(meta, root):
    (root / "a.py").write_text("x = 2\n")
    assert check_freshness([_code()], meta, NOW).stale == {"c1": CHANGED}


def test_deleted_file_is_flagged(meta, root):
    (root / "a.py").unlink()
    assert check_freshness([_code()], meta, NOW).stale == {"c1": DELETED}


def test_changed_repo_doc_is_flagged(meta, root):
    (root / "a.py").write_text("changed")
    doc = SearchResult("d1", "t", 1.0, {"chunk_type": "document", "repo": "api", "file_path": "a.py"})
    assert check_freshness([doc], meta, NOW).stale == {"d1": CHANGED}


def test_pr_diff_of_a_changed_file_is_not_flagged(meta, root):
    (root / "a.py").write_text("x = 2\n")
    pr = SearchResult("p1", "t", 1.0, {"chunk_type": "diff", "repo": "api", "file_path": "a.py"})
    result = check_freshness([pr], meta, NOW)
    assert (result.stale, result.footer) == ({}, "")


def test_missing_checkout_is_not_reported_as_deleted_files(meta, root):
    root.rename(root.parent / "moved")
    assert check_freshness([_code()], meta, NOW).stale == {}


def test_never_compares_files_outside_the_repo_root(meta, root):
    (root.parent / "secret").write_text("s")
    (root / "link.py").symlink_to(root.parent / "secret")
    meta.set_file_hash("link.py", "0" * 64, repo="api")
    assert check_freshness([_code(file_path="link.py")], meta, NOW).stale == {}


def test_unregistered_repo_has_no_footer(meta, root):
    result = check_freshness([_code(repo="gone")], meta, NOW)
    assert (result.stale, result.footer) == ({}, "")


@pytest.mark.parametrize("last_indexed,age", [
    ("2026-11-28 11:59:30", "just now"),
    ("2026-11-28 11:59:00", "1m ago"),
    ("2026-11-28 11:00:00", "1h ago"),
    ("2026-11-26 12:00:01", "47h ago"),
    ("2026-11-26 12:00:00", "2d ago"),
])
def test_footer_shows_commit_and_age(meta, root, last_indexed, age):
    sha = _commit(root)
    _set_state(meta, sha, last_indexed)
    assert check_freshness([_code()], meta, NOW).footer == f"*Index: api @ {sha[:7]}, {age}*"


def test_footer_shows_head_when_it_has_moved(meta, root):
    old = _commit(root)
    _set_state(meta, old, "2026-11-28 10:00:00")
    _git(root, "commit", "-q", "--allow-empty", "-m", "second")
    new = _git(root, "rev-parse", "HEAD")
    assert check_freshness([_code()], meta, NOW).footer == (
        f"*Index: api @ {old[:7]}, 2h ago, HEAD is now {new[:7]}*")


def test_footer_without_a_known_commit_shows_age_only(meta, root):
    _set_state(meta, "", "2026-11-28 10:00:00")
    assert check_freshness([_code()], meta, NOW).footer == "*Index: api 2h ago*"


def test_footer_before_the_first_run_finishes(meta, root):
    assert check_freshness([_code()], meta, NOW).footer == (
        "*Index: api (first indexing not finished)*")


class _Embedder:
    def embed(self, texts):
        return [[0.1] * 768 for _ in texts]


def test_indexing_records_the_commit_and_survives_re_registration(vector_store, sparse_encoder, meta, root):
    sha = _commit(root)
    CodeIndexer(vector_store, meta, _Embedder(), sparse_encoder, CodeConfig()).index_repo(root)
    meta.register_repo("api", str(root))
    state = meta.get_repo_states()["api"]
    assert state.commit == sha
    assert state.last_indexed is not None


def test_old_registry_gains_the_commit_column(tmp_dir):
    import sqlite3
    path = str(tmp_dir / "old.db")
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE code_repos (repo TEXT PRIMARY KEY, repo_path TEXT NOT NULL,
                                 last_indexed TIMESTAMP DEFAULT CURRENT_TIMESTAMP);
        INSERT INTO code_repos VALUES ('api', '/x', '2026-11-28 10:00:00');
    """)
    conn.close()
    state = MetadataDB(path).get_repo_states()["api"]
    assert (state.path, state.commit, state.last_indexed) == ("/x", "", "2026-11-28 10:00:00")


def test_search_output_marks_the_stale_result_only(meta, root):
    (root / "b.py").write_text("y\n")
    meta.set_file_hash("b.py", "0" * 64, repo="api")
    results = [_code("c1"), _code("c2", "b.py")]
    out = format_search_results(results, freshness=check_freshness(results, meta, NOW))
    first, second = out.split("### 2.")
    assert CHANGED not in first
    assert CHANGED in second
    assert out.endswith("*Index: api (first indexing not finished)*")


def test_freshness_text_stays_within_the_token_budget(meta, root):
    (root / "a.py").write_text("changed")
    r = _code()
    r.text = "\n".join(f"line {n} of the body" for n in range(45))
    out = format_search_results([r], max_tokens=200, freshness=check_freshness([r], meta, NOW))
    assert len(out) <= 200 * 4
    assert CHANGED in out and "*Index:" in out


def test_symbol_listing_marks_stale_locations(meta, root):
    (root / "a.py").write_text("changed")
    results = [_code(f"c{n}") for n in range(4)]
    out = format_symbols("x", results, freshness=check_freshness(results, meta, NOW))
    assert out.count(CHANGED) == 4
    assert out.endswith("*Index: api (first indexing not finished)*")


def test_failed_code_does_not_advance_last_success(root, meta, vector_store, sparse_encoder):
    from devrag.retrieve.freshness import describe_index
    class Offline:
        def embed(self, texts):
            raise RuntimeError("offline")

    first = _commit(root)
    CodeIndexer(vector_store, meta, _Embedder(), sparse_encoder).index_repo(root)
    previous = meta.get_repo_states()["api"]
    (root / "a.py").write_text("x = 2")
    second = _commit(root)
    stats = CodeIndexer(vector_store, meta, Offline(), sparse_encoder).index_repo(root)
    assert stats.files_failed == 1
    state = meta.get_repo_states()["api"]
    assert state.commit == first
    assert state.last_indexed == previous.last_indexed
    assert "partial (1 file failed)" in describe_index(state)
    CodeIndexer(vector_store, meta, _Embedder(), sparse_encoder).index_repo(root)
    state = meta.get_repo_states()["api"]
    assert state.commit == second
    assert "partial" not in describe_index(state)


def test_docs_failure_on_first_refresh_then_code_only_retry(root, meta, vector_store, sparse_encoder):
    from devrag.ingest.refresh import refresh_checkouts
    from devrag.ingest.doc_indexer import DocIndexer
    from devrag.retrieve.freshness import describe_index

    class Offline:
        def embed(self, texts):
            raise RuntimeError("offline")

    commit = _commit(root)
    (root / "guide.md").write_text("hello")
    code = CodeIndexer(vector_store, meta, _Embedder(), sparse_encoder)
    docs = DocIndexer(vector_store, meta, Offline(), sparse_encoder)
    repos = [("api", str(root))]
    result = refresh_checkouts(repos, meta, code, docs, log=lambda line: None)
    assert result.partial == 1
    state = meta.get_repo_states()["api"]
    assert state.commit == ""
    assert state.last_indexed is None
    assert "partial (1 file failed)" in describe_index(state)
    assert result.footer() == "Refreshed 0 repo(s), partial 1 (1 file failed)."

    result = refresh_checkouts(repos, meta, code, None, log=lambda line: None)
    assert result.footer() == "Refreshed 1 repo(s)."
    assert meta.get_repo_states()["api"].commit == commit


def test_missing_checkout_records_skip_without_losing_success(root, meta, vector_store, sparse_encoder):
    from devrag.ingest.refresh import refresh_checkouts
    from devrag.retrieve.freshness import describe_index
    commit = _commit(root)
    code = CodeIndexer(vector_store, meta, _Embedder(), sparse_encoder)
    code.index_repo(root)
    root.rename(root.with_name("unmounted"))
    result = refresh_checkouts([("api", str(root))], meta, code, None, log=lambda line: None)
    state = meta.get_repo_states()["api"]
    assert result.skipped == 1
    assert state.commit == commit
    assert "last attempt skipped" in describe_index(state)
