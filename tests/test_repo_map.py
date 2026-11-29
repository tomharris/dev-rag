import importlib

import pytest
from typer.testing import CliRunner

from devrag.ingest.code_indexer import extract_chunks_from_file
from devrag.retrieve.repo_map import MapFile, build_repo_map, directory_counts
from devrag.utils.formatters import format_repo_map

CLIENT = (
    "class Client:\n    def open(self):\n        return 1\n\n    def close(self):\n        return 2\n\n\n"
    "def connect(host):\n    return host\n"
)
FILES = [
    ("api", "src/net/client.py", CLIENT),
    ("api", "src/net/small.py", "def ping():\n    return 1\n"),
    ("api", "src/report.php", "<?php class Report {}\n"),
    ("api", "src/network.py", "def route():\n    return 1\n"),
    ("api", "tests/test_client.py", "".join(f"def test_{i}():\n    return {i}\n\n\n" for i in range(9))),
    ("web", "server.py", "def serve():\n    return 1\n"),
]


def _add(store, root, repo, path, source):
    src = root / repo / path
    src.parent.mkdir(parents=True, exist_ok=True)
    src.write_text(source)
    chunks = extract_chunks_from_file(src, repo_name=repo, stored_path=path)
    store.upsert(
        "code_chunks", [c.id for c in chunks], [[0.1] * 768] * len(chunks),
        [c.text for c in chunks], [c.metadata for c in chunks],
    )


@pytest.fixture
def store(vector_store, tmp_dir):
    for repo, path, source in FILES:
        _add(vector_store, tmp_dir, repo, path, source)
    return vector_store


def _names(symbol):
    return [m.name for m in symbol.members]


def _paths(repo_map):
    return [f.path for f in repo_map.files]


def test_files_rank_by_symbol_count_with_tests_last(store):
    assert _paths(build_repo_map(store, "api")) == [
        "src/net/client.py", "src/net/small.py", "src/network.py",
        "src/report.php", "tests/test_client.py",
    ]


def test_members_are_listed_under_their_class(store):
    client = build_repo_map(store, "api").files[0]
    assert [(s.line, s.signature, _names(s)) for s in client.symbols] == [
        (1, "class Client:", ["open", "close"]), (9, "def connect(host):", []),
    ]


def test_ruby_class_inside_an_unindexed_namespace_is_top_level(vector_store, tmp_dir):
    _add(vector_store, tmp_dir, "rails", "report.rb",
         "module Admin\n  class Report\n    def build; end\n  end\nend\n")
    [f] = build_repo_map(vector_store, "rails").files
    assert [(s.signature, _names(s)) for s in f.symbols] == [("class Report", ["build"])]


def test_same_named_methods_and_functions_are_both_kept(vector_store, tmp_dir):
    _add(vector_store, tmp_dir, "api", "a.py",
         "class A:\n    def run(self):\n        return 1\n\n\ndef run():\n    return 2\n")
    [f] = build_repo_map(vector_store, "api").files
    assert [(s.signature, _names(s)) for s in f.symbols] == [
        ("class A:", ["run"]), ("def run():", []),
    ]


@pytest.mark.parametrize("path", ["src/net", "src/net/", "./src/net"])
def test_path_narrows_on_whole_segments(store, path):
    assert _paths(build_repo_map(store, "api", path)) == ["src/net/client.py", "src/net/small.py"]


@pytest.mark.parametrize("path", [".", "/", ""])
def test_root_paths_cover_the_whole_repo(store, path):
    assert len(_paths(build_repo_map(store, "api", path))) == 5


def test_path_can_name_one_file(store):
    assert _paths(build_repo_map(store, "api", "src/net/client.py")) == ["src/net/client.py"]


@pytest.mark.parametrize("repo,path", [("api", "nope"), ("missing", ""), ("api", "../web")])
def test_nothing_indexed_there_gives_no_files(store, repo, path):
    assert build_repo_map(store, repo, path).files == []


def test_missing_collection_gives_no_files(vector_store):
    assert build_repo_map(vector_store, "api").files == []


def test_directories_count_every_file_and_symbol(store):
    out = format_repo_map(build_repo_map(store, "api"))
    assert "- src/net/ 2 files, 5 symbols" in out
    assert "- src/ 2 files, 1 symbols" in out
    assert "- tests/ 1 files, 9 symbols" in out


def test_renders_lines_signatures_and_members(store):
    out = format_repo_map(build_repo_map(store, "api"))
    assert "# api: 5 files, 15 symbols" in out
    assert "src/net/client.py (4 symbols)\n  1: class Client: [open, close]\n  9: def connect(host):" in out


def test_symbols_beyond_the_per_file_cap_are_counted(store):
    out = format_repo_map(build_repo_map(store, "api"))
    assert "  21: def test_5():" not in out
    assert "  ... 4 more" in out


def test_a_single_file_shows_every_symbol(store):
    out = format_repo_map(build_repo_map(store, "api", "tests/test_client.py"))
    assert "def test_8():" in out
    assert "more" not in out


def test_budget_drops_whole_files_and_says_how_many(store):
    full = format_repo_map(build_repo_map(store, "api"))
    out = format_repo_map(build_repo_map(store, "api"), max_tokens=80)
    assert "src/net/client.py (4 symbols)" in out
    assert "tests/test_client.py (" not in out
    assert "more files. Narrow with path" in out
    assert len(out) < len(full)


@pytest.mark.parametrize("max_tokens", [1, 50, 80, 120, 200])
def test_reply_stays_within_the_budget(store, max_tokens):
    out = format_repo_map(build_repo_map(store, "api"), max_tokens=max_tokens)
    assert len(out) <= max(max_tokens, 50) * 4


def test_budget_holds_for_a_large_repo(vector_store, tmp_dir):
    for i in range(60):
        _add(vector_store, tmp_dir, "big", f"some/long/directory/name{i}/module_{i}.py",
             f"def f{i}():\n    return 1\n")
    out = format_repo_map(build_repo_map(vector_store, "big"), max_tokens=300)
    assert len(out) <= 1200
    assert "- some/long/directory/ 60 files, 60 symbols" in out
    assert "module_0.py (1 symbols)" in out


def test_methods_of_a_nested_class_are_counted_but_not_listed(vector_store, tmp_dir):
    _add(vector_store, tmp_dir, "api", "a.py",
         "class Outer:\n    class Inner:\n        def deep(self):\n            return 1\n")
    [f] = build_repo_map(vector_store, "api").files
    assert [(s.signature, _names(s)) for s in f.symbols] == [("class Outer:", ["Inner"])]


def test_directories_split_only_as_far_as_the_row_limit():
    files = [MapFile(f"{d}/{i}.py", 1) for d in ("a/x", "a/y", "b") for i in range(2)]
    assert directory_counts(files, "", 2) == [("a", 4, 4), ("b", 2, 2)]
    assert directory_counts(files, "", 3) == [("a/x", 2, 2), ("a/y", 2, 2), ("b", 2, 2)]


def test_the_cap_keeps_classes_over_earlier_functions(vector_store, tmp_dir):
    _add(vector_store, tmp_dir, "api", "a.py", "".join(
        f"def f{i}():\n    return {i}\n\n\n" for i in range(9)) + CLIENT.split("def connect")[0])
    _add(vector_store, tmp_dir, "api", "b.py", "def g():\n    return 1\n")
    out = format_repo_map(build_repo_map(vector_store, "api"))
    assert "class Client: [open, close]" in out
    assert "def f3():" in out
    assert "def f4():" not in out


def test_private_names_give_way_to_public_ones(vector_store, tmp_dir):
    _add(vector_store, tmp_dir, "api", "a.py",
         "class A:\n" + "".join(f"    def _p{i}(self):\n        return 1\n\n" for i in range(8))
         + "    def pub(self):\n        return 1\n\n\n"
         + "".join(f"def _h{i}():\n    return 1\n\n\n" for i in range(5)) + "def entry():\n    return 1\n")
    _add(vector_store, tmp_dir, "api", "b.py", "def g():\n    return 1\n")
    out = format_repo_map(build_repo_map(vector_store, "api"))
    assert "class A: [pub, _p0, _p1, _p2, _p3, _p4, _p5, _p6, +1]" in out
    assert "def entry():" in out


def test_terraform_variables_and_outputs_do_not_raise_a_files_rank(vector_store, tmp_dir):
    _add(vector_store, tmp_dir, "infra", "a_variables.tf",
         "".join(f'variable "v{i}" {{\n  type = string\n}}\noutput "o{i}" {{\n  value = 1\n}}\n' for i in range(3)))
    _add(vector_store, tmp_dir, "infra", "main.tf", 'resource "aws_s3_bucket" "logs" {\n  bucket = "x"\n}\n')
    files = build_repo_map(vector_store, "infra").files
    assert [(f.path, f.symbol_count) for f in files] == [("main.tf", 1), ("a_variables.tf", 6)]


def test_a_single_file_lists_members_with_lines_and_signatures(store):
    out = format_repo_map(build_repo_map(store, "api", "src/net/client.py"))
    assert "  1: class Client:\n    2: def open(self):\n    5: def close(self):\n  9: def connect(host):" in out


def test_an_oversized_single_file_is_cut_at_a_line(store):
    out = format_repo_map(build_repo_map(store, "api", "tests/test_client.py"), max_tokens=50)
    assert len(out) <= 200
    assert "  1: def test_0():" in out
    assert out.endswith("more lines")


def test_footer_is_dropped_when_it_does_not_fit(store):
    footer = "*Index: " + "x" * 150 + "*"
    repo_map = build_repo_map(store, "api")
    assert footer not in format_repo_map(repo_map, max_tokens=50, footer=footer)
    assert format_repo_map(repo_map, footer=footer).endswith(footer)


def test_long_signatures_are_cut(vector_store, tmp_dir):
    _add(vector_store, tmp_dir, "api", "a.py", f"def f({', '.join(f'arg{i}' for i in range(60))}):\n    return 1\n")
    out = format_repo_map(build_repo_map(vector_store, "api"))
    assert max(len(line) for line in out.splitlines()) <= 140
    assert "..." in out


def test_empty_map_names_the_repos_that_exist(store):
    out = format_repo_map(build_repo_map(store, "nope"), repos=["api", "web"])
    assert out == "Nothing indexed for repo `nope`. Indexed repos: api, web."


def test_empty_path_names_the_path(store):
    out = format_repo_map(build_repo_map(store, "api", "nope"), repos=["api", "web"])
    assert out == "Nothing indexed under `nope` in repo `api`."


def test_cli_map_command_prints_the_outline(store, monkeypatch):
    import devrag.cli as cli
    from devrag.stores.qdrant_store import QdrantStore
    monkeypatch.setattr(QdrantStore, "from_config", classmethod(lambda cls, config: store))
    result = CliRunner().invoke(cli.app, ["map", "src/net", "--repo", "api"])
    assert result.exit_code == 0
    assert "# api/src/net: 2 files, 5 symbols" in result.output


@pytest.fixture
def server(store, tmp_dir):
    import devrag.mcp_server as mod
    from devrag.stores.metadata_db import MetadataDB
    mod = importlib.reload(mod)
    mod._vector_store = store
    mod._metadata_db = MetadataDB(str(tmp_dir / "meta.db"))
    mod._metadata_db.register_repo("api", str(tmp_dir / "api"))
    mod._default_prefer_repo = ""
    yield mod
    importlib.reload(mod)


def test_mcp_tool_outlines_the_repo_with_index_state(server):
    out = server.repo_map(repo="api")
    assert "src/net/client.py (4 symbols)" in out
    assert out.endswith("*Index: api (first indexing not finished)*")


def test_mcp_tool_lists_repos_when_none_is_active(server):
    assert server.repo_map() == "Name a repo. Indexed repos: api."


def test_mcp_tool_defaults_to_the_active_repo(server):
    server._default_prefer_repo = "api"
    assert server.repo_map().startswith("# api: 5 files")
