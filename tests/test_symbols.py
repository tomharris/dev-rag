import importlib

import pytest
from typer.testing import CliRunner

from devrag.ingest.code_indexer import extract_chunks_from_file
from devrag.retrieve.symbols import find_symbol
from devrag.utils.formatters import format_symbols

FILES = [
    ("api", "src/client.py", "class Client:\n    def close(self):\n        return 1\n\n\ndef connect(host):\n    return host\n"),
    ("api", "tests/test_client.py", "def connect(fake):\n    return fake\n"),
    ("web", "src/server.py", "class Server:\n    def close(self):\n        return 2\n\n\ndef connect(port):\n    return port\n"),
    ("infra", "main.tf", 'resource "aws_s3_bucket" "logs" {\n  bucket = "x"\n}\n'),
    ("shop", "app/report.php", "<?php class Report {}\n"),
    ("rust", "src/pool.rs", "struct Pool;\nimpl Drop for Pool {\n    fn drop(&mut self) {}\n}\nstruct Row;\nimpl Drop for Row {\n    fn drop(&mut self) {}\n}\n"),
    ("gosvc", "pool.go", "package p\n\nfunc (p *Pool) Flush() {}\n\nfunc (r Row) Flush() {}\n"),
    ("rails", "app/report.rb", "class Admin::Report\n  def build; end\nend\n"),
]


@pytest.fixture
def store(vector_store, tmp_dir):
    for repo, path, source in FILES:
        src = tmp_dir / repo / path
        src.parent.mkdir(parents=True)
        src.write_text(source)
        chunks = extract_chunks_from_file(src, repo_name=repo, stored_path=path)
        vector_store.upsert(
            "code_chunks", [c.id for c in chunks], [[0.1] * 768] * len(chunks),
            [c.text for c in chunks], [c.metadata for c in chunks],
        )
    return vector_store


def _locations(results):
    return [(r.metadata["repo"], r.metadata["file_path"]) for r in results]


def test_finds_definitions_across_repos_with_test_files_last(store):
    assert _locations(find_symbol(store, "connect")) == [
        ("api", "src/client.py"), ("web", "src/server.py"), ("api", "tests/test_client.py"),
    ]


def test_preferred_repo_sorts_first(store):
    assert _locations(find_symbol(store, "connect", prefer_repo="web"))[0] == ("web", "src/server.py")


def test_repo_filter_excludes_other_repos(store):
    assert _locations(find_symbol(store, "connect", repo="web")) == [("web", "src/server.py")]


@pytest.mark.parametrize("symbol", ["Server.close", "Server::close", "Server#close"])
def test_qualified_name_selects_the_member_of_that_parent(store, symbol):
    assert _locations(find_symbol(store, symbol)) == [("web", "src/server.py")]


def test_rust_impl_method_is_found_by_its_type(store):
    [found] = find_symbol(store, "Pool::drop")
    assert (found.metadata["file_path"], found.metadata["line_range"]) == ("src/pool.rs", "3-3")


def test_go_method_is_found_by_its_receiver_type(store):
    [found] = find_symbol(store, "Pool.Flush")
    assert (found.metadata["file_path"], found.metadata["line_range"]) == ("pool.go", "3-3")


def test_dotted_terraform_name_is_matched_whole(store):
    assert _locations(find_symbol(store, "resource.aws_s3_bucket.logs")) == [("infra", "main.tf")]


@pytest.mark.parametrize("symbol", ["Report", "Admin::Report", "Report#build", "Admin::Report#build"])
def test_ruby_names_match_bare_and_scoped(store, symbol):
    assert _locations(find_symbol(store, symbol)) == [("rails", "app/report.rb")]


@pytest.mark.parametrize("symbol", ["conn", "Connect", "", "  ", "report.php", ".close", "Server."])
def test_partial_wrong_case_blank_and_filenames_do_not_match(store, symbol):
    assert find_symbol(store, symbol) == []


def test_missing_collection_returns_nothing(vector_store):
    assert find_symbol(vector_store, "connect") == []


def test_few_matches_render_location_signature_and_body(store):
    out = format_symbols("Server.close", find_symbol(store, "Server.close"))
    assert "web/src/server.py:2-3" in out
    assert "def close(self):" in out
    assert "return 2" in out


def test_many_matches_render_locations_only_and_report_the_cut(store):
    results = find_symbol(store, "connect") * 2
    out = format_symbols("connect", results, limit=5)
    assert out.count("src/client.py:6-7") == 2
    assert "return host" not in out
    assert "1 more" in out


def test_no_match_says_which_languages_lack_symbols():
    out = format_symbols("Report", [])
    assert "No definition of `Report`" in out
    assert "php" in out
    assert "ruby" not in out
    assert "python" not in out


def test_cli_symbol_command_prints_the_definition(store, monkeypatch):
    import devrag.cli as cli
    from devrag.stores.qdrant_store import QdrantStore
    monkeypatch.setattr(QdrantStore, "from_config", classmethod(lambda cls, config: store))
    result = CliRunner().invoke(cli.app, ["symbol", "connect", "--repo", "web"])
    assert result.exit_code == 0
    assert "web/src/server.py:6-7" in result.output


def test_mcp_tool_returns_the_definition_for_the_requested_repo(store):
    import devrag.mcp_server as mod
    mod = importlib.reload(mod)
    mod._vector_store = store
    try:
        out = mod.find_symbol("connect", repo="web")
    finally:
        importlib.reload(mod)
    assert "web/src/server.py:6-7" in out
    assert "api/" not in out


def test_module_constant_is_found_at_its_own_line(vector_store, tmp_dir):
    """Top-level bindings live in module_body chunks, listed in `symbols`."""
    src = tmp_dir / "router.py"
    src.write_text(
        "import re\n\n"
        'CODE_COLLECTIONS = ["code_chunks"]\n'
        'PR_COLLECTIONS = ["pr_diffs", "pr_discussions"]\n'
        "UNROUTED_COLLECTIONS = CODE_COLLECTIONS\n\n"
        "def route(q):\n    return UNROUTED_COLLECTIONS\n"
    )
    chunks = extract_chunks_from_file(src, repo_name="devrag", stored_path="router.py")
    vector_store.upsert(
        "code_chunks", [c.id for c in chunks], [[0.1] * 768] * len(chunks),
        [c.text for c in chunks], [c.metadata for c in chunks],
    )
    [found] = find_symbol(vector_store, "UNROUTED_COLLECTIONS")
    assert found.metadata["entity_type"] == "module_body"
    assert found.metadata["line_start"] == 5
    assert find_symbol(vector_store, "route")[0].metadata["entity_name"] == "route"
    assert find_symbol(vector_store, "UNROUTED_COLLECTIONS", repo="other") == []
