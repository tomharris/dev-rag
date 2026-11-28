from devrag.utils.formatters import format_search_results, format_index_stats, format_pr_sync_stats, format_doc_index_stats
from devrag.types import SearchResult, IndexStats


def test_format_search_results():
    # line_range is the pre-formatted "start-end" string the code indexer emits.
    results = [
        SearchResult(chunk_id="c1", text="def authenticate(user, pwd):\n    return check(user, pwd)",
            score=0.95, metadata={"file_path": "src/auth.py", "line_range": "10-15", "entity_name": "authenticate"}),
        SearchResult(chunk_id="c2", text="class AuthMiddleware:\n    pass",
            score=0.82, metadata={"file_path": "src/middleware.py", "line_range": "1-5", "entity_name": "AuthMiddleware"}),
    ]
    output = format_search_results(results)
    assert "src/auth.py" in output
    assert "authenticate" in output
    assert "src/middleware.py" in output
    assert "AuthMiddleware" in output


def test_format_search_results_renders_full_line_range():
    """Regression: line_range was indexed as a pair, so "239-288" rendered "2-3"."""
    results = [
        SearchResult(chunk_id="c1", text="Private Sub Foo()\nEnd Sub", score=0.9,
            metadata={"file_path": "MainForm.vb", "line_range": "239-288",
                      "entity_name": "Foo", "language": "vb"}),
    ]
    output = format_search_results(results)
    assert "MainForm.vb:239-288" in output
    assert "MainForm.vb:2-3" not in output


def test_format_search_results_empty():
    output = format_search_results([])
    assert "no results" in output.lower()


def test_format_index_stats():
    stats = IndexStats(files_scanned=100, files_indexed=20, files_skipped=78, files_removed=2, chunks_created=85)
    output = format_index_stats(stats)
    assert "100" in output
    assert "20" in output
    assert "78" in output
    assert "85" in output
    assert "no chunks" not in output  # hidden when zero


def test_format_index_stats_with_empty():
    stats = IndexStats(files_scanned=100, files_indexed=15, files_skipped=78, files_empty=5, chunks_created=60)
    output = format_index_stats(stats)
    assert "5 files produced no chunks" in output


def test_format_search_results_with_pr():
    results = [
        SearchResult(chunk_id="pr1", text="@@ -1,3 +1,5 @@\n+def new_auth():\n+    pass", score=0.9,
            metadata={"pr_number": 42, "pr_title": "Add new auth flow", "chunk_type": "diff",
                       "file_path": "src/auth.py", "pr_author": "alice"}),
        SearchResult(chunk_id="pr2", text="Consider using bcrypt here", score=0.8,
            metadata={"pr_number": 42, "pr_title": "Add new auth flow", "chunk_type": "review_comment",
                       "reviewer": "bob", "file_path": "src/auth.py"}),
    ]
    output = format_search_results(results)
    assert "PR #42" in output
    assert "Add new auth flow" in output
    assert "alice" in output or "auth.py" in output
    assert "bob" in output or "bcrypt" in output


def test_format_pr_sync_stats():
    from devrag.types import PRSyncStats
    stats = PRSyncStats(prs_fetched=50, prs_indexed=45, prs_skipped=5, chunks_created=200)
    output = format_pr_sync_stats(stats)
    assert "50" in output
    assert "45" in output
    assert "200" in output


def test_format_search_results_with_document():
    results = [
        SearchResult(
            chunk_id="doc1",
            text="Use Bearer tokens for all API requests.",
            score=0.9,
            metadata={
                "file_path": "docs/api.md",
                "chunk_type": "document",
                "section_path": "API Guide > Authentication",
                "entity_name": "Authentication",
            },
        ),
    ]
    output = format_search_results(results)
    assert "API Guide > Authentication" in output or "Authentication" in output
    assert "docs/api.md" in output
    assert "Bearer tokens" in output


def test_format_search_results_with_slack():
    results = [
        SearchResult(
            chunk_id="s1",
            text="[#deploys] thread:\n@Alice: how do we ship?\n@Bob: use the deploy script",
            score=0.9,
            metadata={
                "chunk_type": "slack_thread",
                "channel_name": "deploys",
                "channel_id": "C1",
                "participants": ["Alice", "Bob"],
            },
        ),
    ]
    output = format_search_results(results)
    assert "#deploys" in output
    assert "thread" in output
    assert "Alice" in output and "Bob" in output
    assert "deploy script" in output


def test_format_slack_sync_stats():
    from devrag.types import SlackSyncStats
    from devrag.utils.formatters import format_slack_sync_stats
    stats = SlackSyncStats(channels_scanned=5, threads_indexed=8, windows_indexed=12,
                           chunks_created=20, channels_skipped=2)
    output = format_slack_sync_stats(stats)
    assert "5" in output
    assert "8" in output
    assert "12" in output
    assert "20" in output


def test_format_doc_index_stats():
    from devrag.types import DocIndexStats
    stats = DocIndexStats(files_scanned=10, files_indexed=8, chunks_created=42)
    output = format_doc_index_stats(stats)
    assert "10" in output
    assert "8" in output
    assert "42" in output


def test_code_result_location_is_prefixed_with_the_repo():
    """Paths are repo-relative, so the repo name is what disambiguates them."""
    from devrag.types import SearchResult
    from devrag.utils.formatters import format_search_results
    out = format_search_results([SearchResult(
        chunk_id="c1", text="def f(): pass", score=1.0,
        metadata={"file_path": "src/main.py", "repo": "myrepo",
                  "entity_name": "f", "line_range": "1-1", "language": "python"},
    )])
    assert "myrepo/src/main.py:1-1" in out


def test_result_without_a_repo_shows_the_bare_path():
    from devrag.types import SearchResult
    from devrag.utils.formatters import format_search_results
    out = format_search_results([SearchResult(
        chunk_id="c1", text="hi", score=1.0,
        metadata={"file_path": "/abs/notes.md", "chunk_type": "document",
                  "entity_name": "notes"},
    )])
    assert "/abs/notes.md" in out


def _code_result(cid, lines, doc=0, **meta):
    text = "\n".join([f"# doc {i}" for i in range(doc)] + ["def run(x):"] + [f"    step_{i}()" for i in range(lines)])
    return SearchResult(chunk_id=cid, text=text, score=1.0, metadata={
        "file_path": "src/a.py", "repo": "api", "entity_name": "run", "entity_type": "function_definition",
        "line_range": "10-60", "line_start": 10, "line_end": 60, "signature": "def run(x):",
        "language": "python", **meta})


def test_every_result_shows_its_chunk_id():
    out = format_search_results([_code_result("aaa1", 2), _code_result("bbb2", 2)])
    assert "`aaa1`" in out
    assert "`bbb2`" in out


def test_unlimited_budget_shows_whole_bodies_without_a_marker():
    out = format_search_results([_code_result("aaa1", 40)], max_tokens=0)
    assert "step_39()" in out
    assert "truncated" not in out


def test_budget_is_spent_on_the_top_result_first():
    results = [_code_result(f"id{n}", 40, entity_name=f"run{n}") for n in range(5)]
    out = format_search_results(results, max_tokens=700)
    assert len(out) <= 700 * 4
    first, last = out.split("### ")[1], out.split("### ")[5]
    assert "step_39()" in first
    assert "step_39()" not in last
    assert 'get_chunk "id4"' in last
    assert "src/a.py:10-60" in last


def test_tiny_budget_still_locates_every_result():
    out = format_search_results([_code_result(f"id{n}", 40) for n in range(5)], max_tokens=1)
    assert out.count("src/a.py:10-60") == 5


def test_cut_body_still_shows_the_signature_below_a_long_doc_comment():
    out = format_search_results([_code_result("aaa1", 40, doc=20)], max_tokens=1)
    assert "def run(x):" in out
    assert "step_0()" not in out


def test_one_very_long_line_is_cut_to_the_budget():
    r = SearchResult(chunk_id="aaa1", text="x" * 8000, score=1.0, metadata={"file_path": "a.js"})
    assert len(format_search_results([r], max_tokens=300)) <= 300 * 4


def test_code_truncated_at_index_time_points_to_get_chunk():
    r = _code_result("aaa1", 2)
    r.text += "\n# ... (truncated)"
    out = format_search_results([r])
    assert out.count("truncated") == 1
    assert 'get_chunk "aaa1"' in out


def test_diff_truncated_at_index_time_does_not_promise_more():
    r = SearchResult(chunk_id="aaa1", text="+a\n# ... (truncated)", score=1.0, metadata={
        "chunk_type": "diff", "pr_number": 1, "file_path": "a.py"})
    out = format_search_results([r])
    assert "# ... (truncated)" in out
    assert "get_chunk" not in out


def test_budget_holds_when_the_marker_and_signature_are_added_to_a_cut_body():
    results = [_code_result(f"id{n}", 40, doc=45, signature="def run(x):") for n in range(3)]
    sizes = {b: len(format_search_results(results, max_tokens=b)) for b in range(300, 900, 7)}
    assert [b for b, size in sizes.items() if size > b * 4] == []
