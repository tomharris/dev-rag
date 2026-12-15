import hashlib
import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from devrag.config import CodeConfig
from devrag.ingest import code_indexer as code_indexer_mod
from devrag.ingest.code_indexer import (
    ENTITY_NODE_TYPES,
    LANGUAGE_EXTENSIONS,
    CodeIndexer,
    extract_chunks_from_file,
)
from devrag.types import Chunk


def test_extract_chunks_from_python_file(sample_python_file):
    chunks = extract_chunks_from_file(sample_python_file, max_tokens=512)
    entity_names = [c.metadata["entity_name"] for c in chunks]
    assert "FileProcessor" in entity_names or any(
        c.metadata.get("parent_entity") == "FileProcessor" for c in chunks
    )
    assert "standalone_function" in entity_names

    func_chunk = next(c for c in chunks if c.metadata["entity_name"] == "standalone_function")
    assert func_chunk.metadata["language"] == "python"
    assert func_chunk.metadata["entity_type"] in ("function", "function_definition")
    assert "line_range" in func_chunk.metadata
    assert "def standalone_function" in func_chunk.text


def test_extract_chunks_from_typescript_file(sample_ts_file):
    chunks = extract_chunks_from_file(sample_ts_file, max_tokens=512)
    entity_names = [c.metadata["entity_name"] for c in chunks]
    assert "Server" in entity_names or "loadConfig" in entity_names
    assert any(c.metadata["language"] == "typescript" for c in chunks)


def test_extract_chunks_unsupported_language(tmp_dir):
    path = tmp_dir / "data.csv"
    path.write_text("a,b,c\n1,2,3\n")
    chunks = extract_chunks_from_file(path, max_tokens=512)
    assert chunks == []


def test_language_extensions_mapping():
    assert LANGUAGE_EXTENSIONS[".py"] == "python"
    assert LANGUAGE_EXTENSIONS[".ts"] == "typescript"
    assert LANGUAGE_EXTENSIONS[".js"] == "javascript"
    assert LANGUAGE_EXTENSIONS[".rs"] == "rust"
    assert LANGUAGE_EXTENSIONS[".go"] == "go"
    assert LANGUAGE_EXTENSIONS[".tf"] == "terraform"
    assert LANGUAGE_EXTENSIONS[".tfvars"] == "terraform"
    assert LANGUAGE_EXTENSIONS[".vb"] == "vb"
    assert LANGUAGE_EXTENSIONS[".cs"] == "csharp"
    assert LANGUAGE_EXTENSIONS[".config"] == "xml"


def test_entity_node_types_keys_are_mapped_languages():
    """Every ENTITY_NODE_TYPES key must be a grammar name some extension maps to.

    A key that no extension maps to is dead config: the language silently falls
    back to a single truncated whole-file chunk. This is exactly how `.cs` lost
    its AST chunking (mapped to "c_sharp", keyed as something else).
    """
    unreachable = set(ENTITY_NODE_TYPES) - set(LANGUAGE_EXTENSIONS.values())
    assert not unreachable, f"ENTITY_NODE_TYPES keys no extension maps to: {unreachable}"


def test_extract_chunks_from_terraform_file(tmp_dir):
    tf = tmp_dir / "main.tf"
    tf.write_text(
        'resource "aws_s3_bucket" "foo" {\n'
        '  bucket = "my-bucket"\n'
        '}\n'
        '\n'
        'variable "region" {\n'
        '  type    = string\n'
        '  default = "us-east-1"\n'
        '}\n'
        '\n'
        'module "vpc" {\n'
        '  source = "./vpc"\n'
        '}\n'
        '\n'
        'locals {\n'
        '  env = "prod"\n'
        '}\n'
    )
    chunks = extract_chunks_from_file(tf, max_tokens=512)
    names = [c.metadata["entity_name"] for c in chunks]
    assert "resource.aws_s3_bucket.foo" in names
    assert "variable.region" in names
    assert "module.vpc" in names
    assert "locals" in names
    for c in chunks:
        assert c.metadata["language"] == "terraform"
    # Each block occupies a distinct line range
    line_ranges = {c.metadata["line_range"] for c in chunks}
    assert len(line_ranges) == len(chunks)
    # Body is preserved in the chunk text
    resource_chunk = next(c for c in chunks if c.metadata["entity_name"] == "resource.aws_s3_bucket.foo")
    assert "my-bucket" in resource_chunk.text


VB_SOURCE = '''Imports System.Windows.Forms

Namespace Trax.Payroll
    Public Class PayrollForm
        Inherits System.Windows.Forms.Form

        Private Const MaxRows As Integer = 50
        Private _total As Decimal

        Public Event Recalculated(ByVal amount As Decimal)

#Region "Properties"
        Public Property Total() As Decimal
            Get
                Return _total
            End Get
            Set(ByVal value As Decimal)
                _total = value
            End Set
        End Property
#End Region

        Private Sub btnCalc_Click(ByVal sender As Object, ByVal e As EventArgs) Handles btnCalc.Click
            RecalcTotals()
        End Sub

        Public Sub RecalcTotals()
            With Me.grid
                .Refresh()
            End With
        End Sub
    End Class

    Public Module PayrollHelpers
        Public Function FormatCurrency(ByVal v As Decimal) As String
            Return v.ToString("C")
        End Function
    End Module
End Namespace
'''


def test_extract_chunks_from_vb_file(tmp_dir):
    """VB.NET entities survive the `vb` grammar's parse failures.

    The grammar cannot parse ``#Region``, ``Inherits``, ``Handles`` or ``With`` —
    this fixture has all four, so ``root_node.has_error`` is True. We rely on
    tree-sitter's error recovery to still yield correctly named entities.
    Written with a BOM (``utf-8-sig``) because .NET source routinely carries one.
    """
    p = tmp_dir / "PayrollForm.vb"
    p.write_text(VB_SOURCE, encoding="utf-8-sig")
    chunks = extract_chunks_from_file(p, max_tokens=512)
    names = [c.metadata["entity_name"] for c in chunks]

    for expected in (
        "PayrollForm", "Total", "btnCalc_Click", "RecalcTotals",
        "Recalculated", "PayrollHelpers", "FormatCurrency",
    ):
        assert expected in names, f"{expected} missing from {names}"

    for c in chunks:
        assert c.metadata["language"] == "vb"
        # Falling through to a whole-file chunk would mean AST chunking failed.
        assert c.metadata["entity_type"] != "file"

    by_name = {c.metadata["entity_name"]: c for c in chunks}
    assert by_name["btnCalc_Click"].metadata["parent_entity"] == "PayrollForm"
    assert by_name["RecalcTotals"].metadata["parent_entity"] == "PayrollForm"
    # A Module is a container: its members must not be swallowed into it.
    assert by_name["FormatCurrency"].metadata["parent_entity"] == "PayrollHelpers"

    # Consts and fields bind values; they are not entities.
    assert "MaxRows" not in names
    assert "_total" not in names

    # The BOM must not leak into chunk text or the signature line.
    for c in chunks:
        assert "﻿" not in c.text
        assert "﻿" not in c.metadata["signature"]
    assert by_name["PayrollForm"].metadata["signature"] == "Public Class PayrollForm"


CSHARP_SOURCE = '''using System;

namespace Trax.Util
{
    public class StringUtils
    {
        private const int MaxLen = 255;
        private string _name;

        public StringUtils(string name)
        {
            _name = name;
        }

        public string Name { get; set; }

        public string Other
        {
            get { return _name; }
        }

        public static string Trim(string input)
        {
            return input == null ? null : input.Trim();
        }
    }

    public interface IThing
    {
        void Do(int n);
    }

    public struct Point
    {
        public int X;
        public void Move(int dx) { X += dx; }
    }

    public enum Color { Red, Green }
}
'''


def test_extract_chunks_from_csharp_file(tmp_dir):
    """C# gets real AST chunking, not one truncated whole-file chunk.

    Regression test: `.cs` used to map to a grammar name with no
    ENTITY_NODE_TYPES entry, so every file collapsed to a single `file` chunk.
    """
    p = tmp_dir / "StringUtils.cs"
    p.write_text(CSHARP_SOURCE, encoding="utf-8-sig")
    chunks = extract_chunks_from_file(p, max_tokens=512)
    names = [c.metadata["entity_name"] for c in chunks]

    for expected in (
        "StringUtils", "Name", "Other", "Trim", "IThing", "Do", "Point", "Move", "Color",
    ):
        assert expected in names, f"{expected} missing from {names}"

    for c in chunks:
        assert c.metadata["language"] == "csharp"
        assert c.metadata["entity_type"] != "file"

    # Interfaces and structs are containers too.
    by_name = {c.metadata["entity_name"]: c for c in chunks}
    assert by_name["Do"].metadata["parent_entity"] == "IThing"
    assert by_name["Move"].metadata["parent_entity"] == "Point"

    # Consts, fields and enum members are not entities.
    for absent in ("MaxLen", "_name", "Red", "Green", "X"):
        assert absent not in names

    assert "﻿" not in by_name["StringUtils"].metadata["signature"]


def test_extract_chunks_survives_deeply_nested_expressions(tmp_dir):
    """Deep ASTs must not overflow the entity walker.

    Real VB.NET files reach AST depths over 1000 via long `&` concatenation
    chains building SQL/HTML (measured: 1036 in trax-apps' PayrollPendingCtl.vb).
    The walker only stops descending at matched entity nodes, so a deep
    expression that sits outside one — in a field initializer here, inside an
    ERROR node in the real file — is walked to the bottom. A recursive walker
    raises RecursionError and the file is lost on every run.
    """
    chain = " & ".join(f'"p{i}"' for i in range(2000))
    p = tmp_dir / "Deep.vb"
    p.write_text(
        "Public Class Big\n"
        "    Inherits Form\n"
        f"    Private s As String = {chain}\n"
        "End Class\n"
    )
    chunks = extract_chunks_from_file(p, max_tokens=512)
    names = [c.metadata["entity_name"] for c in chunks]
    assert "Big" in names


def test_extract_chunks_skips_oversized_file(tmp_dir):
    """Files over max_file_bytes are skipped; 0 disables the cap."""
    p = tmp_dir / "huge.py"
    p.write_text("def f():\n    return 1\n" + ("# pad\n" * 20_000))
    assert extract_chunks_from_file(p, max_tokens=512, max_file_bytes=1000) == []
    assert extract_chunks_from_file(p, max_tokens=512, max_file_bytes=0) != []


def test_chunk_ids_are_deterministic(sample_python_file):
    chunks1 = extract_chunks_from_file(sample_python_file, max_tokens=512)
    chunks2 = extract_chunks_from_file(sample_python_file, max_tokens=512)
    ids1 = [c.id for c in chunks1]
    ids2 = [c.id for c in chunks2]
    assert ids1 == ids2


def test_chunk_text_includes_context(sample_python_file):
    chunks = extract_chunks_from_file(sample_python_file, max_tokens=512)
    method_chunks = [c for c in chunks if c.metadata.get("parent_entity") == "FileProcessor"]
    if method_chunks:
        assert any("FileProcessor" in c.text or "read_file" in c.text for c in method_chunks)


# --- Integration tests for CodeIndexer class ---

from devrag.ingest.code_indexer import CodeIndexer
from devrag.stores.metadata_db import MetadataDB


@pytest.fixture
def indexer_deps(tmp_dir, vector_store, sparse_encoder):
    meta = MetadataDB(str(tmp_dir / "meta.db"))
    embedder = MagicMock()
    embedder.embed = MagicMock(side_effect=lambda texts: [[0.1] * 768 for _ in texts])
    return vector_store, meta, embedder, sparse_encoder


def test_code_indexer_indexes_repo(tmp_dir, indexer_deps):
    store, meta, embedder, sparse_encoder = indexer_deps
    repo = tmp_dir / "repo"
    repo.mkdir()
    import subprocess
    subprocess.run(["git", "init", str(repo)], capture_output=True, check=True)
    subprocess.run(["git", "config", "user.email", "t@t.com"], cwd=str(repo), capture_output=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=str(repo), capture_output=True)
    (repo / "main.py").write_text("def hello():\n    return 'world'\n")
    (repo / "utils.py").write_text("def add(a, b):\n    return a + b\n")
    subprocess.run(["git", "add", "."], cwd=str(repo), capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(repo), capture_output=True)
    indexer = CodeIndexer(store, meta, embedder, sparse_encoder)
    stats = indexer.index_repo(repo)
    assert stats.files_scanned >= 2
    assert stats.files_indexed >= 2
    assert stats.chunks_created >= 2
    assert store.count("code_chunks") >= 2


def test_code_indexer_incremental_skips_unchanged(tmp_dir, indexer_deps):
    store, meta, embedder, sparse_encoder = indexer_deps
    repo = tmp_dir / "repo"
    repo.mkdir()
    import subprocess
    subprocess.run(["git", "init", str(repo)], capture_output=True, check=True)
    subprocess.run(["git", "config", "user.email", "t@t.com"], cwd=str(repo), capture_output=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=str(repo), capture_output=True)
    (repo / "main.py").write_text("def hello():\n    return 'world'\n")
    subprocess.run(["git", "add", "."], cwd=str(repo), capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(repo), capture_output=True)
    indexer = CodeIndexer(store, meta, embedder, sparse_encoder)
    stats1 = indexer.index_repo(repo)
    assert stats1.files_indexed >= 1
    embedder.embed.reset_mock()
    stats2 = indexer.index_repo(repo, incremental=True)
    assert stats2.files_skipped >= 1
    assert stats2.files_indexed == 0
    embedder.embed.assert_not_called()


def test_code_indexer_isolates_failing_file(tmp_dir, indexer_deps):
    """One file that fails to embed is counted and skipped, not fatal — the rest
    of the repo still indexes, and the failed file is retried next run (no hash
    persisted)."""
    store, meta, embedder, sparse_encoder = indexer_deps
    repo = tmp_dir / "repo"
    repo.mkdir()
    import subprocess
    subprocess.run(["git", "init", str(repo)], capture_output=True, check=True)
    subprocess.run(["git", "config", "user.email", "t@t.com"], cwd=str(repo), capture_output=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=str(repo), capture_output=True)
    (repo / "good.py").write_text("def hello():\n    return 'world'\n")
    (repo / "bad.py").write_text("def explode():\n    return 'boom'\n")
    subprocess.run(["git", "add", "."], cwd=str(repo), capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(repo), capture_output=True)

    def embed(texts):
        if any("boom" in t for t in texts):
            raise RuntimeError("Ollama embed failed (400): input length exceeds context length")
        return [[0.1] * 768 for _ in texts]

    embedder.embed = MagicMock(side_effect=embed)
    indexer = CodeIndexer(store, meta, embedder, sparse_encoder)
    stats = indexer.index_repo(repo)

    assert stats.files_failed == 1
    assert stats.files_indexed >= 1  # good.py still indexed
    assert meta.get_file_hash("bad.py", repo=repo.name) is None  # retried next run


def test_extract_chunks_skips_empty_text_nodes(tmp_dir):
    """Nodes whose source text is empty/whitespace-only should be excluded."""
    code = "def foo():\n    return 1\n\ndef bar():\n    return 2\n"
    p = tmp_dir / "test.py"
    p.write_text(code)

    # Baseline: both functions produce chunks
    normal_chunks = extract_chunks_from_file(p, max_tokens=512)
    assert len(normal_chunks) == 2

    # Simulate an empty-text node by patching _node_to_text to return
    # whitespace for the first entity while leaving the rest unchanged.
    original_fn = code_indexer_mod._node_to_text
    call_count = 0

    def _fake_node_to_text(node, source):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return "   "
        return original_fn(node, source)

    with patch.object(code_indexer_mod, "_node_to_text", side_effect=_fake_node_to_text):
        filtered_chunks = extract_chunks_from_file(p, max_tokens=512)

    assert len(filtered_chunks) == 1
    assert filtered_chunks[0].metadata["entity_name"] == "bar"


def test_exported_ts_declarations_no_duplicate_ids(tmp_dir):
    """Exported TS declarations should not produce duplicate chunk IDs."""
    code = '''export function processData(input: string): string {
    return input.trim();
}

export class DataProcessor {
    run(): void {
        console.log("running");
    }
}

export interface Config {
    host: string;
}
'''
    p = tmp_dir / "exports.ts"
    p.write_text(code)
    chunks = extract_chunks_from_file(p, max_tokens=512)
    ids = [c.id for c in chunks]
    assert len(ids) == len(set(ids)), f"Duplicate chunk IDs found: {ids}"
    entity_names = [c.metadata["entity_name"] for c in chunks]
    assert "processData" in entity_names
    assert "DataProcessor" in entity_names


def test_whole_file_chunk_skips_empty_file(tmp_dir):
    """Empty files should produce no chunks."""
    p = tmp_dir / "empty.py"
    p.write_text("")
    chunks = extract_chunks_from_file(p, max_tokens=512)
    assert chunks == []


def test_whole_file_chunk_skips_whitespace_only_file(tmp_dir):
    """Files containing only whitespace should produce no chunks."""
    p = tmp_dir / "blank.py"
    p.write_text("   \n\n  \t  \n")
    chunks = extract_chunks_from_file(p, max_tokens=512)
    assert chunks == []


def test_code_indexer_skips_empty_file(tmp_dir, indexer_deps):
    """Empty files should not cause embedding or upsert errors."""
    store, meta, embedder, sparse_encoder = indexer_deps
    repo = tmp_dir / "repo"
    repo.mkdir()
    import subprocess
    subprocess.run(["git", "init", str(repo)], capture_output=True, check=True)
    subprocess.run(["git", "config", "user.email", "t@t.com"], cwd=str(repo), capture_output=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=str(repo), capture_output=True)
    (repo / "empty.py").write_text("")
    (repo / "real.py").write_text("def hello():\n    return 'world'\n")
    subprocess.run(["git", "add", "."], cwd=str(repo), capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(repo), capture_output=True)
    indexer = CodeIndexer(store, meta, embedder, sparse_encoder)
    stats = indexer.index_repo(repo)
    assert stats.files_indexed >= 1
    assert stats.chunks_created >= 1


def test_code_indexer_skips_oversized_file(tmp_dir, indexer_deps):
    """An oversized file is counted in files_empty, not files_failed."""
    store, meta, embedder, sparse_encoder = indexer_deps
    repo = tmp_dir / "repo"
    repo.mkdir()
    import subprocess
    subprocess.run(["git", "init", str(repo)], capture_output=True, check=True)
    subprocess.run(["git", "config", "user.email", "t@t.com"], cwd=str(repo), capture_output=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=str(repo), capture_output=True)
    (repo / "huge.py").write_text("def big():\n    return 1\n" + ("# pad\n" * 20_000))
    (repo / "real.py").write_text("def hello():\n    return 'world'\n")
    subprocess.run(["git", "add", "."], cwd=str(repo), capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(repo), capture_output=True)

    config = CodeConfig(max_file_bytes=1000)
    indexer = CodeIndexer(store, meta, embedder, sparse_encoder, config=config)
    stats = indexer.index_repo(repo)
    assert stats.files_empty == 1
    assert stats.files_failed == 0
    assert stats.files_indexed == 1


@pytest.mark.skipif(
    os.environ.get("SKIP_INTEGRATION", "1") == "1",
    reason="Set SKIP_INTEGRATION=0 to run; downloads tree-sitter grammars on a cold cache",
)
def test_every_language_extension_resolves():
    """Every grammar name in LANGUAGE_EXTENSIONS must actually load.

    A typo'd name is caught by _get_parser's bare except, logged only at INFO,
    and the extension silently indexes nothing.
    """
    import tree_sitter_language_pack as tslp
    for lang in sorted(set(LANGUAGE_EXTENSIONS.values())):
        assert tslp.get_language(lang) is not None, lang


def test_code_indexer_multi_repo_no_cross_deletion(tmp_dir, indexer_deps):
    """Indexing repo-b should not delete repo-a's data."""
    store, meta, embedder, sparse_encoder = indexer_deps
    import subprocess

    # Create repo-a
    repo_a = tmp_dir / "repo-a"
    repo_a.mkdir()
    subprocess.run(["git", "init", str(repo_a)], capture_output=True, check=True)
    subprocess.run(["git", "config", "user.email", "t@t.com"], cwd=str(repo_a), capture_output=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=str(repo_a), capture_output=True)
    (repo_a / "main.py").write_text("def hello_a():\n    return 'a'\n")
    subprocess.run(["git", "add", "."], cwd=str(repo_a), capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(repo_a), capture_output=True)

    # Create repo-b
    repo_b = tmp_dir / "repo-b"
    repo_b.mkdir()
    subprocess.run(["git", "init", str(repo_b)], capture_output=True, check=True)
    subprocess.run(["git", "config", "user.email", "t@t.com"], cwd=str(repo_b), capture_output=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=str(repo_b), capture_output=True)
    (repo_b / "app.py").write_text("def hello_b():\n    return 'b'\n")
    subprocess.run(["git", "add", "."], cwd=str(repo_b), capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(repo_b), capture_output=True)

    indexer = CodeIndexer(store, meta, embedder, sparse_encoder)
    stats_a = indexer.index_repo(repo_a, repo_name="repo-a")
    assert stats_a.files_indexed >= 1
    count_after_a = store.count("code_chunks")

    stats_b = indexer.index_repo(repo_b, repo_name="repo-b")
    assert stats_b.files_indexed >= 1
    assert stats_b.files_removed == 0  # Must not remove repo-a's files

    # Both repos' chunks should be present
    assert store.count("code_chunks") >= count_after_a + stats_b.chunks_created

    # Repo registry should have both
    repos = meta.get_all_repos()
    repo_names = {r[0] for r in repos}
    assert "repo-a" in repo_names
    assert "repo-b" in repo_names


def test_code_indexer_detects_removed_files(tmp_dir, indexer_deps):
    store, meta, embedder, sparse_encoder = indexer_deps
    repo = tmp_dir / "repo"
    repo.mkdir()
    import subprocess
    subprocess.run(["git", "init", str(repo)], capture_output=True, check=True)
    subprocess.run(["git", "config", "user.email", "t@t.com"], cwd=str(repo), capture_output=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=str(repo), capture_output=True)
    (repo / "main.py").write_text("def hello():\n    return 'world'\n")
    (repo / "old.py").write_text("def old():\n    pass\n")
    subprocess.run(["git", "add", "."], cwd=str(repo), capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(repo), capture_output=True)
    indexer = CodeIndexer(store, meta, embedder, sparse_encoder)
    indexer.index_repo(repo)
    initial_count = store.count("code_chunks")
    (repo / "old.py").unlink()
    subprocess.run(["git", "add", "."], cwd=str(repo), capture_output=True)
    subprocess.run(["git", "commit", "-m", "remove old"], cwd=str(repo), capture_output=True)
    stats = indexer.index_repo(repo)
    assert stats.files_removed >= 1
    assert store.count("code_chunks") < initial_count


_EXCLUDED_DIRS = ["vendor", "node_modules", "__pycache__", ".git"]


def _write_excluded_tree(repo):
    """Files under excluded dirs at the root and nested, and lookalikes to keep."""
    for parent in ("", "go/src/app/", "web/"):
        for name in _EXCLUDED_DIRS:
            d = repo / parent / name / "pkg"
            d.mkdir(parents=True)
            (d / "dep.py").write_text("def dep():\n    return 1\n")
            (d / "README.md").write_text("# Dependency\n\nThird party.\n")
    (repo / "app" / "vendors").mkdir(parents=True)
    (repo / "app" / "vendors" / "list.py").write_text("def list_vendors():\n    return []\n")
    (repo / "app" / "vendor.py").write_text("def vendor():\n    return 1\n")
    (repo / "app" / "vendor.md").write_text("# Vendor\n\nOur vendor model.\n")


def test_dependency_dirs_are_excluded_at_any_depth(tmp_dir, indexer_deps):
    from devrag.ingest.doc_indexer import DocIndexer

    store, meta, embedder, sparse_encoder = indexer_deps
    repo = tmp_dir / "repo"
    repo.mkdir()
    _write_excluded_tree(repo)
    # The old root-anchored patterns, as existing project configs spell them.
    old_style = ["vendor/**", "node_modules/**"]
    CodeIndexer(store, meta, embedder, sparse_encoder, CodeConfig(exclude_patterns=old_style)).index_repo(
        repo, repo_name="r")
    DocIndexer(store, meta, embedder, sparse_encoder).index_repo_docs(
        repo, repo_name="r", exclude_patterns=old_style)
    assert sorted(meta.get_indexed_files_for_repo("r")) == [
        "app/vendor.md", "app/vendor.py", "app/vendors/list.py",
    ]


def test_devragignore_can_keep_a_nested_vendor_dir(tmp_dir, indexer_deps):
    store, meta, embedder, sparse_encoder = indexer_deps
    repo = tmp_dir / "repo"
    repo.mkdir()
    _write_excluded_tree(repo)
    (repo / ".devragignore").write_text("!web/vendor/**\n")
    CodeIndexer(store, meta, embedder, sparse_encoder).index_repo(repo, repo_name="r")
    assert sorted(meta.get_indexed_files_for_repo("r")) == [
        "app/vendor.py", "app/vendors/list.py", "web/vendor/pkg/dep.py",
    ]


def test_reindex_drops_chunks_of_newly_excluded_files(tmp_dir, indexer_deps, monkeypatch):
    store, meta, embedder, sparse_encoder = indexer_deps
    repo = tmp_dir / "repo"
    (repo / "web" / "vendor").mkdir(parents=True)
    (repo / "web" / "vendor" / "dep.py").write_text("def dep():\n    return 1\n")
    (repo / "main.py").write_text("def main():\n    return 1\n")
    indexer = CodeIndexer(store, meta, embedder, sparse_encoder, CodeConfig(exclude_patterns=[]))
    with monkeypatch.context() as m:
        m.setattr("devrag.ingest.code_indexer._DEFAULT_EXCLUDE", ["vendor/**"])
        indexer.index_repo(repo, repo_name="r")
    vendored = meta.get_chunks_for_file("web/vendor/dep.py", repo="r")
    assert len(vendored) == 1
    stats = indexer.index_repo(repo, repo_name="r", incremental=True)
    assert stats.files_removed == 1
    assert store.get_by_ids("code_chunks", vendored).ids == []
    assert meta.get_indexed_files_for_repo("r") == ["main.py"]


def test_code_and_docs_coexist_without_cross_deletion(tmp_dir, indexer_deps):
    """Code and docs share the (repo, file_path) namespace; neither indexer's
    removed-file detection may delete the other's rows."""
    import subprocess

    from devrag.ingest.doc_indexer import DocIndexer

    store, meta, embedder, sparse_encoder = indexer_deps
    repo = tmp_dir / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", str(repo)], capture_output=True, check=True)
    subprocess.run(["git", "config", "user.email", "t@t.com"], cwd=str(repo), capture_output=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=str(repo), capture_output=True)
    (repo / "main.py").write_text("def hello():\n    return 'world'\n")
    (repo / "README.md").write_text("# Project\n\nDocs here.\n")

    code = CodeIndexer(store, meta, embedder, sparse_encoder)
    docs = DocIndexer(store, meta, embedder, sparse_encoder)

    code.index_repo(repo, repo_name="r")
    docs.index_repo_docs(repo, repo_name="r")

    readme_chunks = meta.get_chunks_for_file("README.md", repo="r")
    main_chunks = meta.get_chunks_for_file("main.py", repo="r")
    assert readme_chunks and main_chunks

    # Re-running the code indexer must NOT see README.md as a removed code file.
    stats = code.index_repo(repo, incremental=True, repo_name="r")
    assert stats.files_removed == 0
    assert meta.get_chunks_for_file("README.md", repo="r") == readme_chunks

    # Re-running the doc indexer must NOT see main.py as a removed doc file.
    doc_stats = docs.index_repo_docs(repo, repo_name="r", incremental=True)
    assert doc_stats.files_removed == 0
    assert meta.get_chunks_for_file("main.py", repo="r") == main_chunks


# --- Leading doc-comment capture ---
#
# tree-sitter parses a comment that precedes a declaration as an *extra sibling
# node in the parent*, not a child of the declaration. Every language whose
# convention is "doc comment above the declaration" therefore lost its
# documentation from the entity chunk until _leading_doc_comment was added.

def _one(chunks, name):
    return next(c for c in chunks if c.metadata["entity_name"] == name)


def test_doc_comment_attached_python_through_decorator(tmp_dir):
    """The comment sits above the *decorator*, so the walk must hoist through
    `decorated_definition` (which is in ENTITY_NODE_TYPES but yields no name,
    so `_collect_entity_nodes` emits the inner `function_definition`)."""
    p = tmp_dir / "m.py"
    p.write_text(
        "# Registers the retry handler.\n"
        "# Second line of the note.\n"
        "@decorator\n"
        "def helper(x):\n"
        "    return x\n"
    )
    text = _one(extract_chunks_from_file(p, max_tokens=512), "helper").text
    assert "Registers the retry handler." in text
    assert "Second line of the note." in text


def test_doc_comment_attached_typescript_jsdoc(tmp_dir):
    """JSDoc precedes the `export_statement` wrapper, not the function."""
    p = tmp_dir / "a.ts"
    p.write_text(
        "/**\n * Refreshes the OAuth token.\n */\n"
        "export function refresh(t: string) { return t; }\n"
    )
    assert "Refreshes the OAuth token." in _one(
        extract_chunks_from_file(p, max_tokens=512), "refresh"
    ).text


def test_doc_comment_attached_javascript_export(tmp_dir):
    """`_get_entity_name(export_statement, "javascript")` returns a truthy name,
    so export_statement needs explicit transparency during hoisting."""
    p = tmp_dir / "a.js"
    p.write_text("/** Serializes the payload. */\nexport function g() {}\n")
    assert "Serializes the payload." in _one(
        extract_chunks_from_file(p, max_tokens=512), "g"
    ).text


def test_doc_comment_attached_go(tmp_dir):
    p = tmp_dir / "m.go"
    p.write_text("package m\n\n// Foo dials the upstream.\n// Retries twice.\nfunc Foo() {}\n")
    text = _one(extract_chunks_from_file(p, max_tokens=512), "Foo").text
    assert "Foo dials the upstream." in text
    assert "Retries twice." in text


def test_doc_comment_attached_rust(tmp_dir):
    p = tmp_dir / "m.rs"
    p.write_text("/// Parses the manifest.\npub fn f() {}\n")
    assert "Parses the manifest." in _one(
        extract_chunks_from_file(p, max_tokens=512), "f"
    ).text


@pytest.mark.parametrize("header,parent", [
    ("impl Client", "Client"),
    ("impl Clone for Client", "Client"),
    ("impl<T: Debug> Stack<T>", "Stack"),
    ("impl crate::net::Client", "Client"),
    ("impl Iterator for net::Rows<u8>", "Rows"),
    ("impl<'a> Iterator for &'a mut Rows<'a>", "Rows"),
    ("impl Handler for dyn Service", "Service"),
    ("impl Handler for Box<dyn Service>", "Box"),
    ("impl Handler for u8", "u8"),
    ("impl Handler for (A, B)", None),
    ("impl Handler for [u8]", None),
    ("trait Handler", "Handler"),
])
def test_rust_method_records_the_type_it_is_implemented_on(tmp_dir, header, parent):
    p = tmp_dir / "m.rs"
    p.write_text(f"{header} {{\n    fn run(&self) {{}}\n}}\n")
    run = _one(extract_chunks_from_file(p, max_tokens=512), "run")
    assert run.metadata.get("parent_entity") == parent
    assert run.text.startswith(f"# In class {parent}\n") == (parent is not None)


def test_rust_impl_block_is_not_itself_a_chunk(tmp_dir):
    p = tmp_dir / "m.rs"
    p.write_text("struct A;\n\nimpl A {\n    fn run(&self) {}\n}\n\nfn free() {}\n")
    chunks = extract_chunks_from_file(p, max_tokens=512)
    assert [(c.metadata["entity_name"], c.metadata.get("parent_entity")) for c in chunks] == [
        ("A", None), ("run", "A"), ("free", None),
    ]


def test_rust_line_and_signature_are_the_declarations_not_the_doc_comments(tmp_dir):
    p = tmp_dir / "m.rs"
    p.write_text("/// Number of places.\n#[derive(Clone)]\npub struct Scale(u8);\n")
    scale = _one(extract_chunks_from_file(p, max_tokens=512), "Scale")
    assert (scale.metadata["line_start"], scale.metadata["signature"]) == (3, "pub struct Scale(u8);")


@pytest.mark.parametrize("receiver", [
    "s *Server", "s Server", "Server", "*Server", "_ Server", "s *(Server)", "s *Server[T]", "s Server[K, V]",
])
def test_go_method_records_its_receiver_type(tmp_dir, receiver):
    p = tmp_dir / "m.go"
    p.write_text(f"package p\n\nfunc ({receiver}) Close() error {{\n\treturn nil\n}}\n")
    close = _one(extract_chunks_from_file(p, max_tokens=512), "Close")
    assert close.metadata.get("parent_entity") == "Server"
    assert close.text.startswith("# In class Server\nfunc (")


def test_go_function_taking_a_type_has_no_parent(tmp_dir):
    p = tmp_dir / "m.go"
    p.write_text("package p\n\ntype Server struct{}\n\nfunc Run(s *Server) {}\n")
    chunks = extract_chunks_from_file(p, max_tokens=512)
    assert [(c.metadata["entity_name"], c.metadata.get("parent_entity")) for c in chunks] == [
        ("Server", None), ("Run", None),
    ]


def test_rust_chunk_text_is_doc_comment_then_declaration_without_attributes(tmp_dir):
    p = tmp_dir / "m.rs"
    p.write_text(
        "/// Number of places.\n#[derive(Clone)]\npub struct Scale(u8);\n\n"
        "impl Scale {\n    /// The count.\n    #[inline]\n    pub fn get(&self) -> u8 { self.0 }\n}\n"
    )
    chunks = extract_chunks_from_file(p, max_tokens=512)
    assert _one(chunks, "Scale").text == "/// Number of places.\npub struct Scale(u8);"
    get = _one(chunks, "get")
    assert get.text == "# In class Scale\n/// The count.\npub fn get(&self) -> u8 { self.0 }"
    assert get.metadata["line_range"] == "8-8"


def test_rust_comment_between_attribute_and_declaration_is_not_in_the_signature(tmp_dir):
    p = tmp_dir / "m.rs"
    p.write_text("#[test]\n// flaky on CI\nfn run() {}\n")
    run = _one(extract_chunks_from_file(p, max_tokens=512), "run")
    assert (run.metadata["line_start"], run.metadata["signature"]) == (3, "fn run() {}")
    assert run.text == "// flaky on CI\nfn run() {}"


def test_rust_doc_comments_can_be_left_out(tmp_dir):
    p = tmp_dir / "m.rs"
    p.write_text("/// Number of places.\npub struct Scale(u8);\n")
    [scale] = extract_chunks_from_file(p, max_tokens=512, include_doc_comments=False, index_file_headers=False)
    assert scale.text == "pub struct Scale(u8);"


def test_rust_long_doc_comment_keeps_the_lines_nearest_the_declaration(tmp_dir):
    p = tmp_dir / "m.rs"
    p.write_text("/// one\n/// two\n/// three\nfn run() {}\n")
    [run] = extract_chunks_from_file(p, max_tokens=512, doc_comment_max_lines=2, index_file_headers=False)
    assert run.text == "/// two\n/// three\nfn run() {}"


def test_rust_plain_comment_above_a_doc_comment_is_kept_with_it(tmp_dir):
    p = tmp_dir / "m.rs"
    p.write_text("fn a() {}\n\n// SAFETY: checked\n/// Runs.\nfn run() {}\n")
    assert _one(extract_chunks_from_file(p, max_tokens=512), "run").text == (
        "// SAFETY: checked\n/// Runs.\nfn run() {}")


def test_doc_comment_attached_csharp_class_and_method(tmp_dir):
    p = tmp_dir / "C.cs"
    p.write_text(
        "namespace N {\n"
        "  /// <summary>Wraps the audit log.</summary>\n"
        "  public class C {\n"
        "    /// <summary>Flushes pending writes.</summary>\n"
        "    [Obsolete]\n"
        "    public void M() { }\n"
        "  }\n"
        "}\n"
    )
    chunks = extract_chunks_from_file(p, max_tokens=512)
    assert "Wraps the audit log." in _one(chunks, "C").text
    assert "Flushes pending writes." in _one(chunks, "M").text


def test_doc_comment_attached_vb_despite_parse_errors(tmp_dir):
    """VB is the language where this matters most and is hardest: the grammar
    emits explicit `blank_line` sibling nodes, wraps `class_block` in
    `type_declaration`, and ~90% of real files carry ERROR nodes."""
    p = tmp_dir / "C.vb"
    p.write_text(
        '#Region "Helpers"\n'
        "''' <summary>Holds the payroll batch.</summary>\n"
        "Public Class C\n"
        "    ''' <summary>Posts the batch to the ledger.</summary>\n"
        "    Public Sub M()\n"
        '        Dim x = 1 & "a"\n'
        "    End Sub\n"
        "End Class\n"
        "#End Region\n"
    )
    chunks = extract_chunks_from_file(p, max_tokens=512)
    assert "Holds the payroll batch." in _one(chunks, "C").text
    assert "Posts the batch to the ledger." in _one(chunks, "M").text


def test_non_adjacent_comment_not_attached(tmp_dir):
    """A comment separated by a blank line documents nothing. Skipping VB's
    `blank_line` trivia must not defeat the line-gap check — measure the gap
    against a tracked anchor, not the trivia node."""
    py = tmp_dir / "gap.py"
    py.write_text("def first(): pass\n\n# UNRELATED_MARKER\n\ndef second(): pass\n")
    assert "UNRELATED_MARKER" not in _one(
        extract_chunks_from_file(py, max_tokens=512), "second"
    ).text

    vb = tmp_dir / "gap.vb"
    vb.write_text(
        "Public Class C\n"
        "    Public Sub M()\n"
        "    End Sub\n"
        "\n"
        "    ' UNRELATED_MARKER\n"
        "\n"
        "    Public Sub N()\n"
        "    End Sub\n"
        "End Class\n"
    )
    assert "UNRELATED_MARKER" not in _one(
        extract_chunks_from_file(vb, max_tokens=512), "N"
    ).text


def test_doc_comment_preserves_line_start_and_signature(tmp_dir):
    """line_start feeds _make_chunk_id, so it must stay the declaration line —
    shifting it to the comment would orphan every existing chunk."""
    p = tmp_dir / "s.py"
    p.write_text("# Doc line one.\n# Doc line two.\ndef helper(x):\n    return x\n")
    chunk = _one(extract_chunks_from_file(p, max_tokens=512), "helper")
    assert chunk.metadata["line_start"] == 3
    assert chunk.metadata["signature"] == "def helper(x):"


def test_doc_comments_do_not_change_chunk_ids(tmp_dir):
    """Chunk IDs must be identical whether or not doc comments are captured."""
    p = tmp_dir / "id.py"
    p.write_text("# Doc.\ndef helper(x):\n    return x\n")
    with_docs = extract_chunks_from_file(p, max_tokens=512, include_doc_comments=True)
    without = extract_chunks_from_file(p, max_tokens=512, include_doc_comments=False)
    assert [c.id for c in with_docs] == [c.id for c in without]
    assert "Doc." in _one(with_docs, "helper").text
    assert "Doc." not in _one(without, "helper").text


def test_doc_comment_truncated_from_front_past_max_lines(tmp_dir):
    """Keep the lines nearest the declaration — those describe it."""
    p = tmp_dir / "long.py"
    p.write_text(
        "# FIRST_MARKER\n"
        + "".join(f"# filler {i}\n" for i in range(10))
        + "# LAST_MARKER\n"
        "def helper(): pass\n"
    )
    text = _one(
        extract_chunks_from_file(p, max_tokens=512, doc_comment_max_lines=3), "helper"
    ).text
    assert "LAST_MARKER" in text
    assert "FIRST_MARKER" not in text


def test_doc_comment_cannot_crowd_out_code(tmp_dir):
    """A huge comment block above a declaration must not consume the chunk's
    whole token budget and truncate away the code itself."""
    p = tmp_dir / "big.py"
    p.write_text(
        "".join(f"# pad pad pad pad pad pad pad pad line {i}\n" for i in range(400))
        + "def helper():\n    return 'BODY_MARKER'\n"
    )
    text = _one(
        extract_chunks_from_file(p, max_tokens=128, doc_comment_max_lines=500), "helper"
    ).text
    assert "def helper" in text
    assert "BODY_MARKER" in text


def test_file_header_chunk_captures_module_docstring(tmp_dir):
    p = tmp_dir / "h.py"
    p.write_text(
        '"""This module reconciles the ledger against upstream."""\n'
        "# Owned by the payments team.\n"
        "\n"
        "def helper(): pass\n"
    )
    chunks = extract_chunks_from_file(p, max_tokens=512)
    header = [c for c in chunks if c.metadata["entity_type"] == "module_doc"]
    assert len(header) == 1
    assert "reconciles the ledger" in header[0].text
    assert "Owned by the payments team." in header[0].text


def test_file_header_chunk_skips_trivial_headers(tmp_dir):
    """A shebang or a one-word comment is not documentation."""
    for name, src in [
        ("sh.py", "#!/usr/bin/env python\ndef f(): pass\n"),
        ("short.py", "# tmp\ndef f(): pass\n"),
        ("none.py", "def f(): pass\n"),
    ]:
        p = tmp_dir / name
        p.write_text(src)
        chunks = extract_chunks_from_file(p, max_tokens=512)
        assert not [c for c in chunks if c.metadata["entity_type"] == "module_doc"], name


def test_file_header_chunk_disabled_by_flag(tmp_dir):
    p = tmp_dir / "off.py"
    p.write_text('"""A reasonably long module-level explanation here."""\ndef f(): pass\n')
    chunks = extract_chunks_from_file(p, max_tokens=512, index_file_headers=False)
    assert not [c for c in chunks if c.metadata["entity_type"] == "module_doc"]


def test_code_indexer_honors_doc_comment_config(tmp_dir, indexer_deps):
    """CodeConfig flags must reach extract_chunks_from_file."""
    store, meta, embedder, sparse_encoder = indexer_deps
    repo = tmp_dir / "cfgrepo"
    repo.mkdir()
    (repo / "m.py").write_text("# Reticulates the splines.\ndef helper(): pass\n")

    captured = {}
    real = code_indexer_mod.extract_chunks_from_file

    def spy(*args, **kwargs):
        captured.update(kwargs)
        return real(*args, **kwargs)

    config = CodeConfig(include_doc_comments=False, doc_comment_max_lines=7,
                        index_file_headers=False)
    with patch.object(code_indexer_mod, "extract_chunks_from_file", spy):
        CodeIndexer(store, meta, embedder, sparse_encoder, config=config).index_repo(
            repo, repo_name="cfgrepo"
        )

    assert captured["include_doc_comments"] is False
    assert captured["doc_comment_max_lines"] == 7
    assert captured["index_file_headers"] is False


def test_file_header_chunk_skips_license_boilerplate(tmp_dir):
    """A license grant is not documentation. Vendored files carry near-identical
    license headers, which would otherwise add a duplicate chunk each."""
    p = tmp_dir / "lic.py"
    p.write_text(
        '"""\n'
        "Copyright 2020-2021, CCL Forensics\n"
        "\n"
        "Permission is hereby granted, free of charge, to any person obtaining a copy\n"
        'of this software and associated documentation files, to deal in the Software.\n'
        '"""\n'
        "def f(): pass\n"
    )
    chunks = extract_chunks_from_file(p, max_tokens=512)
    assert not [c for c in chunks if c.metadata["entity_type"] == "module_doc"]


def test_file_header_chunk_kept_when_license_is_incidental(tmp_dir):
    """A real description that merely mentions a license must still be kept."""
    p = tmp_dir / "ok.py"
    p.write_text(
        '"""Vendored subset of the upstream reader (MIT, CCL Forensics).\n'
        "\n"
        "Pure-python Chromium LevelDB reader used to extract the desktop app's\n"
        "session token from its on-disk LocalStorage store.\n"
        '"""\n'
        "def f(): pass\n"
    )
    chunks = extract_chunks_from_file(p, max_tokens=512)
    header = [c for c in chunks if c.metadata["entity_type"] == "module_doc"]
    assert len(header) == 1
    assert "Chromium LevelDB reader" in header[0].text


def test_index_repo_stores_repo_relative_paths(tmp_dir, indexer_deps):
    """Chunk file_paths must match what GitHub reports in a PR diff.

    Absolute paths made the PR-to-code join impossible and leaked the indexing
    machine's home directory into every payload.
    """
    store, meta, embedder, sparse_encoder = indexer_deps
    repo = tmp_dir / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "main.py").write_text("def hello():\n    return 'world'\n")

    CodeIndexer(store, meta, embedder, sparse_encoder).index_repo(repo, repo_name="r")

    indexed = meta.get_indexed_files_for_repo("r")
    assert indexed == ["src/main.py"]
    assert meta.get_chunks_for_file("src/main.py", repo="r")


def test_reindex_after_path_change_removes_absolute_path_chunks(tmp_dir, indexer_deps):
    """A repo indexed under the old absolute-path scheme self-heals on the next run.

    The removed-file pass sees every old absolute path as missing, deletes its
    now-orphaned chunks, and the file is re-indexed under its relative path — so
    no manual reindex is needed and no orphans are left behind.
    """
    store, meta, embedder, sparse_encoder = indexer_deps
    repo = tmp_dir / "repo"
    repo.mkdir()
    (repo / "main.py").write_text("def hello():\n    return 'world'\n")

    # Simulate a pre-migration row: same file, absolute path, a stale chunk id.
    meta.set_file_hash(str(repo / "main.py"), "deadbeef", repo="r")
    meta.set_chunk_source("stale-chunk-id", str(repo / "main.py"), 1, 2, repo="r")

    stats = CodeIndexer(store, meta, embedder, sparse_encoder).index_repo(repo, repo_name="r")

    assert stats.files_removed == 1
    assert meta.get_chunks_for_file(str(repo / "main.py"), repo="r") == []
    assert meta.get_indexed_files_for_repo("r") == ["main.py"]


def _ruby_chunks(tmp_dir, source, **kwargs):
    path = tmp_dir / "sample.rb"
    path.write_text(source)
    return extract_chunks_from_file(path, **kwargs)


def _named(chunks, name):
    (chunk,) = [c for c in chunks if c.metadata["entity_name"] == name]
    return chunk


def test_ruby_extracts_classes_methods_and_singleton_methods(tmp_dir):
    chunks = _ruby_chunks(tmp_dir, (
        "class Report < Base\n"
        "  def build\n    1\n  end\n"
        "  def self.call(x)\n    x\n  end\n"
        "  class << self\n    def make; end\n  end\n"
        "  private def hidden; end\n"
        "  def name=(v); end\n"
        "end\n"
        "def top; end\n"
    ))
    assert [(c.metadata["entity_name"], c.metadata.get("parent_entity")) for c in chunks] == [
        ("Report", None), ("build", "Report"), ("call", "Report"), ("make", "Report"),
        ("hidden", "Report"), ("name=", "Report"), ("top", None),
    ]


def test_ruby_compact_class_name_splits_into_name_and_parent(tmp_dir):
    chunks = _ruby_chunks(tmp_dir, "class Admin::Billing::Report\n  def build; end\nend\n")
    assert _named(chunks, "Report").metadata["parent_entity"] == "Billing"
    assert _named(chunks, "build").metadata["parent_entity"] == "Report"


def test_ruby_namespace_only_module_is_not_an_entity(tmp_dir):
    chunks = _ruby_chunks(tmp_dir, (
        "module Admin\n  # docs\n  module Billing\n    class Report\n    end\n  end\nend\n"
    ))
    assert [(c.metadata["entity_name"], c.metadata.get("parent_entity")) for c in chunks] == [
        ("Report", "Billing"),
    ]


def test_ruby_module_with_behavior_is_an_entity(tmp_dir):
    chunks = _ruby_chunks(tmp_dir, "module Util\n  LIMIT = 3\n  class Inner; end\nend\n")
    assert [c.metadata["entity_name"] for c in chunks] == ["Util", "Inner"]


def test_ruby_file_of_only_empty_namespaces_keeps_whole_file_chunk(tmp_dir):
    chunks = _ruby_chunks(tmp_dir, "module Admin\n  module Billing\n  end\nend\n")
    assert "module Billing" in chunks[0].text


@pytest.mark.parametrize("code", [
    "RSpec.describe Report do\n  it 'works' do\n  end\nend",
    "RSpec.describe(Report) { it('works') }",
    "Bundler.require(:works)",
    "token = fetch(:works)",
])
def test_ruby_top_level_code_keeps_whole_file_chunk_alongside_entities(tmp_dir, code):
    chunks = _ruby_chunks(tmp_dir, f"{code}\ndef helper; end\n")
    assert {(c.metadata["entity_name"], c.metadata["entity_type"]) for c in chunks} == {
        ("sample.rb", "file"), ("helper", "method"),
    }
    assert "works" in chunks[0].text


def test_ruby_plain_class_file_has_no_whole_file_chunk(tmp_dir):
    chunks = _ruby_chunks(tmp_dir, "require 'json'\nclass Report\n  def build; end\nend\n")
    assert "file" not in {c.metadata["entity_type"] for c in chunks}


def test_ruby_methods_each_get_their_own_doc_comment(tmp_dir):
    chunks = _ruby_chunks(tmp_dir, (
        "# About the class.\nclass Report\n"
        "  # First doc.\n  def first; end\n\n"
        "  # Middle doc.\n  def middle; end\n\n"
        "  def undocumented; end\n\n"
        "  # Last doc.\n  def last; end\nend\n"
    ))
    docs = {
        name: [d for d in ("About", "First doc", "Middle doc", "Last doc") if d in _named(chunks, name).text]
        for name in ("first", "middle", "undocumented", "last")
    }
    assert docs == {
        "first": ["First doc"], "middle": ["Middle doc"], "undocumented": [], "last": ["Last doc"],
    }
    assert "About the class." in _named(chunks, "Report").text


def test_ruby_undocumented_last_method_does_not_take_the_first_methods_comment(tmp_dir):
    chunks = _ruby_chunks(tmp_dir, "class A\n  # First doc.\n  def x; end\n  def y; end\nend\n")
    assert "First doc" not in _named(chunks, "y").text


def test_ruby_magic_comments_are_not_a_file_header(tmp_dir):
    chunks = _ruby_chunks(tmp_dir, (
        "# typed: strict\n# frozen_string_literal: true\n\nclass Report\nend\n"
    ))
    assert [c.metadata["entity_name"] for c in chunks] == ["Report"]


def test_ruby_magic_comments_are_stripped_from_a_real_header(tmp_dir):
    doc = "# Carries subscription operations over Action Cable."
    chunks = _ruby_chunks(tmp_dir, f"# typed: strict\n\n{doc}\nmodule Admin\n  class Report; end\nend\n")
    assert [c.text for c in chunks if c.metadata["entity_type"] == "module_doc"] == [doc]


# ---------------------------------------------------------------------------
# Long files, shell functions and module-level statements
# ---------------------------------------------------------------------------

def test_long_whole_file_is_windowed_not_truncated(tmp_dir):
    """A file with no entity rules was cut at max_tokens * 4 chars: a 500-line
    script was indexed from its first ~40 lines."""
    path = tmp_dir / "settings.yaml"
    path.write_text("".join(f"key_{i}: value number {i}\n" for i in range(400)))
    chunks = extract_chunks_from_file(path, max_tokens=64)
    assert len(chunks) > 1
    assert all(c.metadata["entity_type"] == "file" for c in chunks)
    assert chunks[0].metadata["line_start"] == 1
    # Consecutive windows overlap and advance; later lines are indexed.
    starts = [c.metadata["line_start"] for c in chunks]
    assert starts == sorted(starts) and len(set(starts)) == len(starts)
    assert any("key_100:" in c.text for c in chunks)
    assert len({c.id for c in chunks}) == len(chunks)


def test_long_whole_file_first_window_keeps_old_chunk_id(tmp_dir):
    path = tmp_dir / "short.yaml"
    path.write_text("a: 1\nb: 2\n")
    (short,) = extract_chunks_from_file(path, max_tokens=64)
    path.write_text("".join(f"key_{i}: value number {i}\n" for i in range(400)))
    long_chunks = extract_chunks_from_file(path, max_tokens=64)
    assert long_chunks[0].id == short.id


def test_whole_file_windows_are_capped(tmp_dir):
    path = tmp_dir / "fixture.json"
    path.write_text("[\n" + "".join(f'  {{"id": {i}, "name": "row {i}"}},\n' for i in range(5000)) + "]\n")
    chunks = extract_chunks_from_file(path, max_tokens=64)
    assert len(chunks) == code_indexer_mod.MAX_FILE_WINDOWS
    assert chunks[-1].text.endswith("# ... (truncated)")


def test_bash_functions_are_chunked_and_top_level_code_kept(tmp_dir):
    path = tmp_dir / "listener.sh"
    path.write_text(
        "#!/usr/bin/env bash\n"
        "# Listens for approval requests and forwards them.\n"
        "set -euo pipefail\n"
        'POLL_INTERVAL="${POLL_INTERVAL:-30}"\n'
        'export APPROVAL_QUEUE="approvals"\n'
        "\n"
        "handle_request() {\n"
        '  local id="$1"\n'
        '  echo "handling $id"\n'
        "}\n"
        "\n"
        "function forward_request {\n"
        '  curl -s -X POST "$TARGET" -d "$1"\n'
        "}\n"
        "\n"
        "while true; do\n"
        '  for id in $(fetch_ids "$APPROVAL_QUEUE"); do handle_request "$id"; done\n'
        '  sleep "$POLL_INTERVAL"\n'
        "done\n"
    )
    chunks = extract_chunks_from_file(path, max_tokens=512)
    names = {c.metadata["entity_name"] for c in chunks if c.metadata["entity_type"] == "function_definition"}
    assert names == {"handle_request", "forward_request"}
    body = [c for c in chunks if c.metadata["entity_type"] == "module_body"]
    assert body, [c.metadata for c in chunks]
    assert any("while true" in c.text for c in body)
    assert "POLL_INTERVAL" in {s for c in body for s in c.metadata.get("symbols", [])}
    assert "APPROVAL_QUEUE" in {s for c in body for s in c.metadata.get("symbols", [])}
    # Function bodies are not repeated in module_body chunks.
    assert not any('echo "handling' in c.text for c in body)


def test_python_module_constants_get_a_module_body_chunk(tmp_dir):
    """query_router.py's routing tables (lines 1-132) were in no chunk, so
    find_symbol("UNROUTED_COLLECTIONS") found nothing."""
    path = tmp_dir / "router.py"
    path.write_text(
        '"""Routes queries to collections."""\n'
        "import re\n"
        "\n"
        'CODE_COLLECTIONS = ["code_chunks"]\n'
        'PR_COLLECTIONS = ["pr_diffs", "pr_discussions"]\n'
        "# Searched when no intent rule matches.\n"
        "UNROUTED_COLLECTIONS = CODE_COLLECTIONS\n"
        "A, B = 1, 2\n"
        "\n"
        "# Doc comment for route.\n"
        "def route(q):\n"
        "    return UNROUTED_COLLECTIONS\n"
        "\n"
        "class Router:\n"
        "    def go(self):\n"
        "        pass\n"
    )
    chunks = extract_chunks_from_file(path, max_tokens=512)
    (body,) = [c for c in chunks if c.metadata["entity_type"] == "module_body"]
    assert body.metadata["symbols"] == [
        "CODE_COLLECTIONS", "PR_COLLECTIONS", "UNROUTED_COLLECTIONS", "A", "B"]
    assert body.metadata["symbol_lines"] == [4, 5, 7, 8, 8]
    assert body.metadata["line_start"] == 4
    assert "import re" not in body.text  # imports are skipped
    assert "Routes queries" not in body.text  # docstring belongs to module_doc
    assert "Doc comment for route" not in body.text  # trailing comment is route's doc
    assert "def route" not in body.text and "class Router" not in body.text


def test_tiny_module_body_runs_are_skipped(tmp_dir):
    path = tmp_dir / "mod.py"
    path.write_text("import logging\nlogger = logging.getLogger(__name__)\n\ndef f():\n    pass\n")
    chunks = extract_chunks_from_file(path, max_tokens=512)
    assert not [c for c in chunks if c.metadata["entity_type"] == "module_body"]


def test_module_body_can_be_disabled(tmp_dir):
    path = tmp_dir / "consts.py"
    path.write_text("".join(f"CONSTANT_NUMBER_{i} = {i}\n" for i in range(10)) + "def f():\n    pass\n")
    on = extract_chunks_from_file(path, max_tokens=512)
    off = extract_chunks_from_file(path, max_tokens=512, index_module_body=False)
    assert any(c.metadata["entity_type"] == "module_body" for c in on)
    assert not any(c.metadata["entity_type"] == "module_body" for c in off)


def test_typescript_const_arrow_function_is_indexed(tmp_dir):
    """`export const handler = async () => {…}` matched no entity rule (an arrow
    function has no name), so it was indexed nowhere."""
    path = tmp_dir / "handler.ts"
    path.write_text(
        "import { db } from './db';\n"
        "\n"
        "export const handler = async (event: Event): Promise<Result> => {\n"
        "  const rows = await db.query('select * from approvals where id = $1', [event.id]);\n"
        "  return { status: 200, rows };\n"
        "};\n"
        "\n"
        "export enum Status { Pending, Approved }\n"
        "\n"
        "export class Service {\n"
        "  run(): void {}\n"
        "}\n"
    )
    chunks = extract_chunks_from_file(path, max_tokens=512)
    body = [c for c in chunks if c.metadata["entity_type"] == "module_body"]
    symbols = {s for c in body for s in c.metadata.get("symbols", [])}
    assert {"handler", "Status"} <= symbols
    assert not any("class Service" in c.text for c in body)


def test_rust_impl_block_is_not_repeated_as_module_body(tmp_dir):
    path = tmp_dir / "lib.rs"
    path.write_text(
        "pub const MAX_RETRIES: u32 = 5;\n"
        "pub static GREETING: &str = \"hello from the venue fake server\";\n"
        "\n"
        "pub struct Venue { id: u32 }\n"
        "\n"
        "impl Venue {\n"
        "    pub fn new(id: u32) -> Self { Venue { id } }\n"
        "    pub fn id(&self) -> u32 { self.id }\n"
        "}\n"
    )
    chunks = extract_chunks_from_file(path, max_tokens=512)
    body = [c for c in chunks if c.metadata["entity_type"] == "module_body"]
    assert {s for c in body for s in c.metadata.get("symbols", [])} == {"MAX_RETRIES", "GREETING"}
    assert not any("impl Venue" in c.text for c in body)


def test_go_const_block_symbols(tmp_dir):
    path = tmp_dir / "config.go"
    path.write_text(
        "package config\n"
        "\n"
        "const (\n"
        "\tDefaultTimeout = 30\n"
        "\tDefaultRetries = 5 // number of attempts before giving up\n"
        ")\n"
        "\n"
        "func Load() {}\n"
    )
    chunks = extract_chunks_from_file(path, max_tokens=512)
    body = [c for c in chunks if c.metadata["entity_type"] == "module_body"]
    assert {s for c in body for s in c.metadata.get("symbols", [])} == {"DefaultTimeout", "DefaultRetries"}


def test_rust_inner_doc_is_not_attached_to_following_item(tmp_dir):
    path = tmp_dir / "lib.rs"
    path.write_text(
        "//! Fake venue server used in integration tests.\n"
        "//! Serves canned responses.\n"
        "mod handlers;\n"
        "\n"
        "/// Starts the server.\n"
        "pub fn start() {}\n"
    )
    chunks = extract_chunks_from_file(path, max_tokens=512)
    by_name = {c.metadata["entity_name"]: c for c in chunks}
    assert "Fake venue server" not in by_name["handlers"].text
    assert "/// Starts the server." in by_name["start"].text


def test_contextual_text_names_repo_path_and_entity():
    from devrag.ingest.code_indexer import contextual_text
    meta = {"file_path": "devrag/retrieve/query_router.py", "repo": "dev-rag", "language": "python",
            "entity_name": "route", "entity_type": "function_definition", "parent_entity": "QueryRouter"}
    out = contextual_text("def route(self, q): ...", meta)
    first, rest = out.split("\n", 1)
    assert first == ("python file dev-rag/devrag/retrieve/query_router.py | "
                     "function definition QueryRouter.route")
    assert rest == "def route(self, q): ..."
    body = {"file_path": "r.py", "language": "python", "entity_name": "r.py",
            "entity_type": "module_body", "symbols": ["A", "B"]}
    assert contextual_text("A = 1", body).split("\n")[0] == "python file r.py | defines A, B"


def test_indexer_embeds_context_but_stores_raw_code(tmp_dir, indexer_deps):
    store, meta, embedder, sparse_encoder = indexer_deps
    chunk = Chunk(id="c1", text="def hello():\n    return 1\n", metadata={
        "file_path": "main.py", "repo": "demo", "language": "python",
        "entity_name": "hello", "entity_type": "function_definition", "line_start": 1, "line_end": 2})
    indexer = CodeIndexer(store, meta, embedder, sparse_encoder)
    indexer._index_chunks([chunk], "main.py", "hash", repo="demo")
    embedded = embedder.embed.call_args[0][0]
    assert embedded[0].startswith("python file demo/main.py | function definition hello\n")
    stored = store.fetch_by_filter("code_chunks", {"file_path": "main.py"}, limit=5)
    assert stored.documents == ["def hello():\n    return 1\n"]

    embedder.embed.reset_mock()
    off = CodeIndexer(store, meta, embedder, sparse_encoder, config=CodeConfig(embed_context=False))
    off._index_chunks([chunk], "main.py", "hash", repo="demo")
    assert embedder.embed.call_args[0][0] == ["def hello():\n    return 1\n"]


def test_empty_and_size_changes_replace_only_the_target_repo(tmp_dir, indexer_deps):
    store, meta, *_ = indexer_deps
    root = tmp_dir / "checkout"
    root.mkdir()
    path = root / "app.py"
    source = "def example(): return 1\n"
    path.write_text(source)
    indexer = CodeIndexer(*indexer_deps)
    for name in ("one", "two"):
        indexer.index_repo(root, repo_name=name)
    path.write_text("")
    assert indexer.index_repo(root, True, "one").files_empty == 1
    assert not meta.get_chunks_for_file("app.py", "one")
    assert store.count("code_chunks") == 1
    assert indexer.index_repo(root, True, "one").files_skipped == 1
    path.write_text(source)
    indexer.index_repo(root, True, "one")
    small = CodeIndexer(*indexer_deps, config=CodeConfig(max_file_bytes=5))
    assert small.index_repo(root, True, "one").files_empty == 1
    assert not meta.get_file_hash("app.py", "one")
    assert indexer.index_repo(root, True, "one").files_indexed == 1
    path.unlink()
    assert indexer.index_repo(root, True, "one").files_removed == 1
    assert store.count("code_chunks") == 1
    assert meta.get_chunks_for_file("app.py", "two")


@pytest.mark.parametrize("failure", ["read", "parser", "parse", "embed"])
def test_failed_code_update_keeps_previous_version(tmp_dir, indexer_deps, failure):
    store, meta, embed, _ = indexer_deps
    root = tmp_dir / "repo"
    root.mkdir()
    path = root / "app.py"
    path.write_text("def old(): return 1")
    indexer = CodeIndexer(*indexer_deps)
    indexer.index_repo(root)
    old = meta.get_chunks_for_file("app.py", "repo")
    digest = meta.get_file_hash("app.py", "repo")
    path.write_text("def new(): return 2")
    parser = MagicMock()
    parser.parse.side_effect = RuntimeError("parse")
    failures = {
        "read": patch.object(Path, "read_bytes", side_effect=OSError("read")),
        "parser": patch.object(code_indexer_mod.tslp, "get_language", side_effect=RuntimeError("missing")),
        "parse": patch.object(code_indexer_mod, "Parser", return_value=parser),
        "embed": patch.object(embed, "embed", side_effect=RuntimeError("embed")),
    }
    with patch.dict(code_indexer_mod._parser_cache, clear=True), failures[failure]:
        assert indexer.index_repo(root, True).files_failed == 1
    assert meta.get_file_hash("app.py", "repo") == digest
    assert meta.get_chunks_for_file("app.py", "repo") == old
    assert store.get_by_ids("code_chunks", old).ids == old
    assert indexer.index_repo(root, True).files_indexed == 1
    assert not store.get_by_ids("code_chunks", old).ids
