from __future__ import annotations

import hashlib
import logging
import re
from pathlib import Path
from typing import Any

import tree_sitter_language_pack as tslp
from tree_sitter import Node, Parser

from devrag.config import CodeConfig
from devrag.ingest.replacement import ReplacementWriter
from devrag.stores.metadata_db import MetadataDB
from devrag.stores.qdrant_store import QdrantStore
from devrag.types import Chunk, IndexStats
from devrag.utils.git import discover_files, head_commit, relative_to_repo

logger = logging.getLogger(__name__)

CHARS_PER_TOKEN = 4

# Files above this size are skipped: generated typed-DataSets, minified bundles
# and vendored blobs cost real parse time and yield one truncated chunk.
MAX_FILE_BYTES = 2_000_000

# A declaration's doc comment is trimmed to this many lines (from the front,
# keeping the lines nearest the declaration), and may claim at most this share
# of the chunk's char budget so it can never truncate away the code it documents.
DOC_COMMENT_MAX_LINES = 30
DOC_COMMENT_BUDGET_RATIO = 0.25

# A file header shorter than this is boilerplate (a shebang, `# tmp`), not
# documentation, and would only add a near-empty chunk per file.
FILE_HEADER_MIN_CHARS = 40

# Phrases that only appear in a license *grant*, not in prose that happens to
# name a license. Vendored files carry near-identical full license texts, so
# without this every one of them contributes a duplicate header chunk.
_LICENSE_HEADER_MARKERS = (
    "permission is hereby granted",
    "redistribution and use in source and binary",
    "licensed under the apache license",
    "gnu general public license",
    "without warranties or conditions of any kind",
    "spdx-license-identifier",
)

_RUBY_MAGIC_COMMENT = re.compile(
    r"#\s*(typed|frozen_string_literal|warn_indent|shareable_constant_value):"
)

# ---------------------------------------------------------------------------
# Language configuration
# ---------------------------------------------------------------------------

LANGUAGE_EXTENSIONS: dict[str, str] = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".rs": "rust",
    ".go": "go",
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".cxx": "cpp",
    ".hpp": "cpp",
    ".cs": "csharp",
    ".vb": "vb",
    ".java": "java",
    ".rb": "ruby",
    ".php": "php",
    ".swift": "swift",
    ".kt": "kotlin",
    ".kts": "kotlin",
    ".scala": "scala",
    ".lua": "lua",
    ".r": "r",
    ".R": "r",
    ".jl": "julia",
    ".ex": "elixir",
    ".exs": "elixir",
    ".hs": "haskell",
    ".ml": "ocaml",
    ".mli": "ocaml",
    ".sh": "bash",
    ".bash": "bash",
    ".toml": "toml",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".json": "json",
    ".tf": "terraform",
    ".tfvars": "terraform",
    # web.config / app.config. The `xml` grammar exposes no node with a `name`
    # field, so these can only ever produce a whole-file chunk.
    ".config": "xml",
}

# Node types that represent named entities we want to extract per language.
# A language absent from this map falls back to a single truncated whole-file
# chunk, so adding a LANGUAGE_EXTENSIONS entry without one here is half a feature.
# The line drawn is: declares a member with a signature or body = entity;
# binds a value (field, const, enum member) = not an entity.
ENTITY_NODE_TYPES: dict[str, list[str]] = {
    "python": [
        "function_definition",
        "class_definition",
        "decorated_definition",
    ],
    "javascript": [
        "function_declaration",
        "function_expression",
        "arrow_function",
        "class_declaration",
        "class_expression",
        "method_definition",
        "export_statement",
    ],
    "typescript": [
        "function_declaration",
        "function_expression",
        "arrow_function",
        "class_declaration",
        "class_expression",
        "method_definition",
        "interface_declaration",
        "type_alias_declaration",
    ],
    "tsx": [
        "function_declaration",
        "function_expression",
        "arrow_function",
        "class_declaration",
        "class_expression",
        "method_definition",
        "interface_declaration",
        "type_alias_declaration",
    ],
    "rust": [
        "function_item",
        "struct_item",
        "enum_item",
        "impl_item",
        "trait_item",
        "mod_item",
    ],
    "go": [
        "function_declaration",
        "method_declaration",
        "type_declaration",
    ],
    "terraform": [
        "block",
    ],
    # Namespaces are deliberately absent for VB/C#: a namespace is not a
    # container we descend into, so matching it would collapse a whole file to
    # one truncated namespace chunk and lose every class and method in it.
    "vb": [
        "class_block",
        "module_block",
        "structure_block",
        "interface_block",
        "enum_block",
        "method_declaration",
        "property_declaration",
        "event_declaration",
    ],
    "csharp": [
        "class_declaration",
        "struct_declaration",
        "record_declaration",
        "interface_declaration",
        "enum_declaration",
        "method_declaration",
        "constructor_declaration",
        "property_declaration",
    ],
    "ruby": [
        "class",
        "module",
        "method",
        "singleton_method",
    ],
    # Shell scripts were one whole-file chunk cut at chunk_max_tokens, so a
    # 500-line script was indexed from its first ~40 lines. Functions are now
    # chunks; the script's top-level commands go to `module_body` chunks.
    "bash": [
        "function_definition",
    ],
}

# A file too long for one chunk is cut into line windows rather than truncated
# (the old fallback indexed only its first chunk_max_tokens * 4 chars). Capped
# so a large data file (JSON fixtures, YAML dumps) can't flood the index.
MAX_FILE_WINDOWS = 16
WINDOW_OVERLAP_LINES = 3

# Top-level statements outside every entity (module constants, routing tables,
# a script's commands, JS `const f = () => …`) were indexed nowhere: a
# `module_body` chunk holds each contiguous run of them, and the names they bind
# go in its `symbols` payload so `find_symbol` can find them.
_MODULE_BODY_LANGUAGES = frozenset({"python", "javascript", "typescript", "tsx", "go", "rust", "bash"})
_IMPORT_NODE_TYPES = frozenset({
    "import_statement", "import_from_statement", "future_import_statement",  # Python, JS/TS
    "package_clause", "import_declaration",  # Go
    "use_declaration", "extern_crate_declaration",  # Rust
})
# Below this a run is boilerplate (`logger = logging.getLogger(__name__)`,
# `set -e`) that every file repeats, not worth a chunk of its own.
MODULE_BODY_MIN_CHARS = 80

# Entity nodes we still descend into, because their members are separate
# entities (methods in a class/module/struct/interface). Nodes matching
# `"class" in node.type` qualify implicitly.
_CONTAINER_NODE_TYPES = frozenset({
    "impl_item", "trait_item", "type_declaration",  # Rust / Go
    "module_block", "structure_block", "interface_block",  # VB
    "struct_declaration", "interface_declaration", "record_declaration",  # C#
    "module",  # Ruby
})

# Wrappers that are never an entity in their own right: we descend through them
# in `_collect_entity_nodes` to reach the real declaration, and rise back
# through them in `_hoist_to_doc_anchor` to find that declaration's doc comment.
# Shared so the two directions cannot drift — `export_statement` is listed in
# ENTITY_NODE_TYPES for javascript *and* yields a truthy `_get_entity_name`, so
# neither side can infer its transparency from the tables alone.
_TRANSPARENT_WRAPPER_NODE_TYPES = frozenset({"export_statement"})


# ---------------------------------------------------------------------------
# Parser cache
# ---------------------------------------------------------------------------

_parser_cache: dict[str, Parser] = {}


def _get_parser(language: str) -> Parser | None:
    """Get (or create and cache) a tree-sitter Parser for *language*."""
    if language in _parser_cache:
        return _parser_cache[language]
    try:
        lang = tslp.get_language(language)
        parser = Parser(lang)
        _parser_cache[language] = parser
        return parser
    except Exception as exc:
        logger.info("Cannot load tree-sitter grammar for %r: %s", language, exc)
        return None


# ---------------------------------------------------------------------------
# AST helpers
# ---------------------------------------------------------------------------

def _terraform_block_name(node: Node) -> str | None:
    """Build a dotted name for a Terraform ``block`` node.

    Terraform blocks have no ``name`` field; the shape is
    ``identifier string_lit* block_start body block_end``. Examples:
    ``resource "aws_s3_bucket" "foo"`` → ``resource.aws_s3_bucket.foo``;
    ``variable "region"`` → ``variable.region``; ``locals`` → ``locals``.
    """
    parts: list[str] = []
    for child in node.children:
        if child.type == "identifier":
            parts.append(child.text.decode("utf-8", errors="replace"))
        elif child.type == "string_lit":
            # string_lit wraps quoted_template_start, template_literal, quoted_template_end
            for sub in child.children:
                if sub.type == "template_literal":
                    parts.append(sub.text.decode("utf-8", errors="replace"))
                    break
        elif child.type in ("block_start", "body", "block_end"):
            break
    return ".".join(parts) if parts else None


def _get_entity_name(node: Node, language: str) -> str | None:
    """Return the identifier/name for an entity node, or None."""
    # Terraform blocks: identifier + string_lit labels, no name field
    if language == "terraform" and node.type == "block":
        return _terraform_block_name(node)

    # Direct name field (works for most languages)
    name_node = node.child_by_field_name("name")
    if name_node is not None:
        # Ruby `class Admin::Report`: the scope goes to parent_entity, so it
        # reads the same as `module Admin; class Report`.
        if language == "ruby" and name_node.type == "scope_resolution":
            name_node = name_node.child_by_field_name("name")
        return name_node.text.decode("utf-8", errors="replace")

    # TypeScript/JS export_statement wraps the real declaration
    if node.type == "export_statement":
        for child in node.children:
            if child.type not in ("export", "default", "declare"):
                inner = _get_entity_name(child, language)
                if inner:
                    return inner

    # Go method_declaration: receiver + function name
    if node.type == "method_declaration":
        field_id = node.child_by_field_name("name")
        if field_id:
            return field_id.text.decode("utf-8", errors="replace")

    # Go type_declaration wraps type_spec
    if node.type == "type_declaration":
        for child in node.children:
            if child.type == "type_spec":
                spec_name = child.child_by_field_name("name")
                if spec_name:
                    return spec_name.text.decode("utf-8", errors="replace")

    return None


def _get_entity_type(node: Node) -> str:
    """Return a normalised entity type string."""
    t = node.type
    # Normalise to simpler names
    if t in ("function_definition", "function_declaration", "function_item",
             "function_expression", "arrow_function", "method_definition",
             "method_declaration"):
        return t  # keep specific; tests check membership in set
    if t in ("class_definition", "class_declaration", "class_expression"):
        return t
    return t


def _rust_impl_type(node: Node) -> str | None:
    """Return the bare type name an ``impl`` block is for.

    ``impl_item`` has no ``name`` field, so this unwraps its ``type``:
    ``impl Clone for net::Stack<T>`` gives ``Stack``. Tuples and slices have no
    name.
    """
    current = node.child_by_field_name("type")
    while current is not None:
        if current.type in ("type_identifier", "primitive_type"):
            return current.text.decode("utf-8", errors="replace")
        field = _RUST_TYPE_WRAPPERS.get(current.type)
        current = current.child_by_field_name(field) if field else None
    return None


# Type node -> the field holding the type it wraps.
_RUST_TYPE_WRAPPERS = {
    "generic_type": "type",
    "reference_type": "type",
    "scoped_type_identifier": "name",
    "dynamic_type": "trait",
}


def _go_receiver_type(node: Node) -> str | None:
    """Return the bare type name a Go method is declared on."""
    receiver = node.child_by_field_name("receiver")
    if receiver is None:
        return None
    params = [c for c in receiver.named_children if c.type == "parameter_declaration"]
    current = params[0].child_by_field_name("type") if params else None
    while current is not None:
        if current.type == "type_identifier":
            return current.text.decode("utf-8", errors="replace")
        if current.type == "generic_type":
            current = current.child_by_field_name("type")
        elif current.type in ("pointer_type", "parenthesized_type"):
            current = current.named_children[0] if current.named_children else None
        else:
            return None
    return None


def _find_parent_class(node: Node, language: str) -> str | None:
    """Walk up the tree to find an enclosing class, if any."""
    class_types = {
        "python": {"class_definition"},
        "javascript": {"class_declaration", "class_expression"},
        "typescript": {"class_declaration", "class_expression"},
        "tsx": {"class_declaration", "class_expression"},
        "rust": {"impl_item", "trait_item"},
        "vb": {"class_block", "module_block", "structure_block", "interface_block"},
        "csharp": {
            "class_declaration", "struct_declaration",
            "record_declaration", "interface_declaration",
        },
        "ruby": {"class", "module"},
    }
    if language == "go":
        return _go_receiver_type(node)
    if language == "ruby":
        name_node = node.child_by_field_name("name")
        if name_node is not None and name_node.type == "scope_resolution":
            scope = name_node.child_by_field_name("scope")
            if scope is not None:
                return scope.text.decode("utf-8", errors="replace").split("::")[-1]
    enclosing = class_types.get(language, set())
    parent = node.parent
    while parent is not None:
        if parent.type == "impl_item":
            return _rust_impl_type(parent)
        if parent.type in enclosing:
            return _get_entity_name(parent, language)
        parent = parent.parent
    return None


def _leading_trivia(node: Node) -> list[Node]:
    """Return the attributes and comments an entity node starts with.

    Rust's grammar puts doc comments and attributes inside the item, under an
    ``attributes`` child.
    """
    children = node.children
    if not children or children[0].type != "attributes":
        return []
    end = 1
    while end < len(children) and (
        children[end].type == "attributes" or _is_comment_node(children[end].type)
    ):
        end += 1
    return children[:end]


def _declaration_start(node: Node) -> Node:
    """Return the node where the declaration itself begins."""
    trivia = _leading_trivia(node)
    return node.children[len(trivia)] if 0 < len(trivia) < len(node.children) else node


def _node_to_text(node: Node, source: bytes) -> str:
    """Extract the source text for a node, from its declaration on."""
    start = _declaration_start(node).start_byte
    return source[start:node.end_byte].decode("utf-8", errors="replace")


def _get_signature(node: Node, source_bytes: bytes) -> str:
    """Return the first line of an entity node as its signature."""
    return _node_to_text(node, source_bytes).split("\n")[0].strip()


def _is_comment_node(node_type: str) -> bool:
    """True for any grammar's comment node.

    Probed across every grammar in LANGUAGE_EXTENSIONS, this covers `comment`,
    `line_comment`, `block_comment`, `line_outer_doc_comment` and `multiline_comment`
    while excluding `comment_content` (a *child* of Lua's `comment`) and
    `inner_doc_comment_marker` (a child of Rust's `line_comment`). Deliberately a
    rule rather than a fifth per-language dict to maintain.
    """
    return node_type == "comment" or node_type.endswith("_comment")


def _is_ruby_namespace(node: Node) -> bool:
    """True for a Ruby module holding nothing but classes and modules.

    Its chunk would only repeat the text of the members it wraps.
    """
    if node.type != "module":
        return False
    body = node.child_by_field_name("body")
    return body is None or all(
        c.type in ("class", "module") or _is_comment_node(c.type) for c in body.named_children
    )


def _has_ruby_top_level_code(root: Node) -> bool:
    """True if code sits outside every entity (RSpec, ActiveAdmin, routes, scripts)."""
    for child in root.named_children:
        if child.type in ENTITY_NODE_TYPES["ruby"] or _is_comment_node(child.type):
            continue
        if child.type == "call":
            method = child.child_by_field_name("method")
            if child.child_by_field_name("receiver") is None and method is not None \
                    and method.text in (b"require", b"require_relative", b"load"):
                continue
        return True
    return False


def _hoist_to_doc_anchor(node: Node, target_types: list[str], language: str) -> Node:
    """Rise to the outermost wrapper that shares *node*'s end, for doc lookup.

    A doc comment precedes the whole declaration, which may be wrapped: Python's
    `decorated_definition` (the comment sits above the `@decorator`), TS/JS
    `export_statement`, and VB's `type_declaration` around `class_block`. Walking
    `prev_sibling` from the bare entity node misses the comment in all three.

    The `end_byte` equality test is what keeps this grammar-agnostic: a real
    wrapper ends exactly where its single child ends, whereas a member's parent
    (`declaration_list`, `class_body`) extends past it. We stop at any parent
    that would itself be emitted as its own chunk, so we never steal a
    container's doc comment for its first member.
    """
    current = node
    while True:
        parent = current.parent
        if parent is None or parent.end_byte != current.end_byte:
            return current
        # Ruby's body ends exactly where its last member does, but is no wrapper.
        if parent.type == "body_statement":
            return current
        if (
            parent.type not in _TRANSPARENT_WRAPPER_NODE_TYPES
            and parent.type in target_types
            and _get_entity_name(parent, language)
        ):
            return current
        current = parent


def _leading_doc_comment(
    node: Node,
    source: bytes,
    target_types: list[str],
    language: str,
    max_lines: int,
) -> str | None:
    """Return the comment block immediately above *node*, or None.

    tree-sitter attaches a preceding comment as an extra *sibling* in the
    parent, not as a child of the declaration it documents, so it has to be
    collected explicitly or every "doc comment above the declaration" language
    (JSDoc, Go, Rust `///`, C#/VB XML docs) loses its prose from the chunk.

    Two traps, both load-bearing:

    * The `vb` grammar emits an explicit `blank_line` node per newline, so the
      comment is never the immediate `prev_sibling` — whitespace-only siblings
      must be skipped or VB (where ~90% of files are error-recovered) gets
      nothing.
    * The blank-line gap is measured against `anchor_row`, not against the
      sibling we just skipped. Advancing the cursor over `blank_line` trivia and
      measuring from there silently defeats the check, which makes an unrelated
      comment two lines above a declaration look adjacent.
    """
    anchor = _hoist_to_doc_anchor(node, target_types, language)
    anchor_row = anchor.start_point[0]
    blocks: list[Node] = []
    current = anchor
    while True:
        prev = current.prev_sibling
        # A comment before Ruby's first member is a sibling of the body itself.
        if prev is None and current.parent is not None and current.parent.type == "body_statement":
            current = current.parent
            prev = current.prev_sibling
        if prev is None:
            break
        if not source[prev.start_byte:prev.end_byte].strip():
            current = prev  # whitespace-only trivia (VB `blank_line`)
            continue
        if not _is_comment_node(prev.type):
            break
        # Rust `//!` / `/*!` inner docs describe the enclosing module (they
        # are the file header), never the item after them — a `mod x;` right
        # below a crate's `//!` block otherwise took the whole crate doc.
        if language == "rust" and source[prev.start_byte:prev.start_byte + 3] in (b"//!", b"/*!"):
            break
        # A blank line between comment and declaration means it documents
        # nothing. Measured from the anchor, never from skipped trivia.
        if anchor_row - prev.end_point[0] > 1:
            break
        blocks.append(prev)
        current = prev
        anchor_row = prev.start_point[0]

    blocks.reverse()
    for trivia in _leading_trivia(node):
        inner = trivia.children if trivia.type == "attributes" else [trivia]
        blocks.extend(c for c in inner if _is_comment_node(c.type))
    if not blocks:
        return None
    # Trim from the front: the lines nearest the declaration describe it.
    # Rust's `doc_comment` span includes its trailing newline.
    last_row = blocks[-1].end_point[0] - (blocks[-1].end_point[1] == 0)
    while len(blocks) > 1 and last_row - blocks[0].start_point[0] + 1 > max_lines:
        blocks.pop(0)
    text = source[blocks[0].start_byte:blocks[-1].end_byte].decode("utf-8", errors="replace")
    return text.rstrip() or None


def _make_chunk_id(file_path: str, entity_name: str, line_start: int, repo: str = "") -> str:
    """Deterministic SHA-256-based chunk ID."""
    if repo:
        key = f"{repo}:{file_path}:{entity_name}:{line_start}"
    else:
        key = f"{file_path}:{entity_name}:{line_start}"
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def _collect_entity_nodes(
    root: Node,
    target_types: list[str],
    language: str,
) -> list[Node]:
    """Iterative walk collecting nodes whose type is in *target_types*.

    We stop descending into entity nodes to avoid double-collecting nested
    entities (e.g. methods inside a class) — EXCEPT we *do* descend into
    class-like containers so that their members are included.

    Iterative rather than recursive on purpose: the walk only stops at matched
    entity nodes, so a deep expression outside one (a field initializer, or
    anything inside an ERROR node — ~90% of real VB.NET files have them) is
    walked to the bottom. Real VB files reach AST depths over 1000 via long `&`
    concatenation chains, which overflows Python's recursion limit.
    """
    results: list[Node] = []
    # Children are pushed reversed so siblings pop in document order.
    stack: list[Node] = [root]
    while stack:
        node = stack.pop()
        # Treat export_statement as transparent wrapper — descend into
        # children so the real declaration is collected, not the wrapper.
        if node.type in _TRANSPARENT_WRAPPER_NODE_TYPES:
            stack.extend(reversed(node.children))
            continue
        if language == "ruby" and _is_ruby_namespace(node):
            stack.extend(reversed(node.children))
            continue
        if node.type in target_types and _get_entity_name(node, language):
            results.append(node)
            # Descend into children only for class-like containers, so we don't
            # double-count the innards of functions.
            if "class" in node.type or node.type in _CONTAINER_NODE_TYPES:
                stack.extend(reversed(node.children))
            continue
        stack.extend(reversed(node.children))
    return results


# ---------------------------------------------------------------------------
# Public extraction function
# ---------------------------------------------------------------------------

def extract_chunks_from_file(
    file_path: Path,
    max_tokens: int = 512,
    repo_name: str = "",
    max_file_bytes: int = MAX_FILE_BYTES,
    include_doc_comments: bool = True,
    doc_comment_max_lines: int = DOC_COMMENT_MAX_LINES,
    index_file_headers: bool = True,
    stored_path: str = "",
    index_module_body: bool = True,
    *, source: bytes | None = None, strict: bool = False,
) -> list[Chunk]:
    """Parse *file_path* with tree-sitter and return a list of Chunks.

    *file_path* is where the bytes are read from; *stored_path* is what goes into
    chunk metadata and chunk IDs. `CodeIndexer.index_repo` passes the
    repo-relative form so a chunk's `file_path` matches the path GitHub reports
    in a PR diff. Defaults to `str(file_path)` for direct callers.

    Returns an empty list for unsupported file types, parse errors, or files
    larger than *max_file_bytes* (0 disables the cap). The indexer supplies
    the same bytes it hashed and sets strict to propagate extraction failures.
    """
    suffix = file_path.suffix.lower()
    # Keep original suffix for lookup (e.g. .R vs .r)
    if suffix not in LANGUAGE_EXTENSIONS and file_path.suffix not in LANGUAGE_EXTENSIONS:
        return []
    language = LANGUAGE_EXTENSIONS.get(suffix) or LANGUAGE_EXTENSIONS.get(file_path.suffix)
    if language is None:
        return []

    parser = _get_parser(language)
    if parser is None:
        if strict:
            raise RuntimeError(f"No parser available for {language}")
        return []

    try:
        # stat() before read_bytes() so a multi-megabyte generated file is
        # never loaded into memory just to be discarded.
        if source is None and max_file_bytes:
            size = file_path.stat().st_size
            if size > max_file_bytes:
                logger.info(
                    "Skipping %s: %d bytes exceeds max_file_bytes=%d",
                    file_path, size, max_file_bytes,
                )
                return []
        if source is None:
            source = file_path.read_bytes()
    except OSError as exc:
        if strict:
            raise
        logger.warning("Cannot read %s: %s", file_path, exc)
        return []

    # Strip a UTF-8 BOM before parsing: .NET source is routinely BOM'd and the
    # U+FEFF otherwise leads the first chunk's text and its signature line.
    # Only column numbers shift. Hashes cover the original bytes.
    if source.startswith(b"\xef\xbb\xbf"):
        source = source[3:]

    try:
        tree = parser.parse(source)
    except Exception as exc:
        if strict:
            raise
        logger.warning("Parse error for %s: %s", file_path, exc)
        return []

    target_types = ENTITY_NODE_TYPES.get(language)
    if not target_types:
        # Fallback: whole-file chunk
        return _whole_file_chunk(file_path, source, language, repo_name, max_tokens,
                                 stored_path=stored_path)

    entity_nodes = _collect_entity_nodes(tree.root_node, target_types, language)

    if not entity_nodes:
        bindings = _top_level_bindings(tree.root_node, language) if index_module_body else []
        return _whole_file_chunk(file_path, source, language, repo_name, max_tokens,
                                 stored_path=stored_path, bindings=bindings)

    chunks: list[Chunk] = []
    str_file_path = stored_path or str(file_path)

    if language == "ruby" and _has_ruby_top_level_code(tree.root_node):
        chunks.extend(_whole_file_chunk(file_path, source, language, repo_name, max_tokens,
                                        stored_path=stored_path))
    elif index_file_headers:
        header = _file_header_chunk(
            tree.root_node, file_path, source, language, repo_name, max_tokens,
            stored_path=str_file_path,
        )
        if header is not None:
            chunks.append(header)

    if index_module_body and language in _MODULE_BODY_LANGUAGES:
        chunks.extend(_module_body_chunks(
            tree.root_node, entity_nodes, file_path, source, language, repo_name,
            max_tokens, stored_path=str_file_path,
        ))

    for node in entity_nodes:
        entity_name = _get_entity_name(node, language)
        if not entity_name:
            continue

        entity_type = _get_entity_type(node)
        parent_class = _find_parent_class(node, language)

        line_start = _declaration_start(node).start_point[0] + 1  # 1-based
        line_end = node.end_point[0] + 1

        raw_text = _node_to_text(node, source)
        if not raw_text.strip():
            continue

        max_chars = max_tokens * CHARS_PER_TOKEN

        parts: list[str] = []
        # Add class context prefix for methods
        if parent_class:
            parts.append(f"# In class {parent_class}")
        if include_doc_comments:
            doc = _leading_doc_comment(
                node, source, target_types, language, doc_comment_max_lines
            )
            if doc:
                # Cap the doc's share of the budget so a long comment block can
                # never truncate the code it documents out of its own chunk.
                doc_budget = int(max_chars * DOC_COMMENT_BUDGET_RATIO)
                if len(doc) > doc_budget:
                    doc = doc[:doc_budget].rstrip() + " …"
                parts.append(doc)
        parts.append(raw_text)
        text = "\n".join(parts)

        # Truncate if exceeds max_tokens
        if len(text) > max_chars:
            text = text[:max_chars] + "\n# ... (truncated)"

        chunk_id = _make_chunk_id(str_file_path, entity_name, line_start, repo=repo_name)

        metadata: dict[str, Any] = {
            "file_path": str_file_path,
            "language": language,
            "entity_name": entity_name,
            "entity_type": entity_type,
            "line_range": f"{line_start}-{line_end}",
            "line_start": line_start,
            "line_end": line_end,
            "signature": _get_signature(node, source),
        }
        if parent_class:
            metadata["parent_entity"] = parent_class
        if repo_name:
            metadata["repo"] = repo_name

        chunks.append(Chunk(id=chunk_id, text=text, metadata=metadata))

    return chunks


def _file_header_chunk(
    root: Node,
    file_path: Path,
    source: bytes,
    language: str,
    repo_name: str,
    max_tokens: int = 512,
    stored_path: str = "",
) -> Chunk | None:
    """Return a chunk for the file's leading comment block / module docstring.

    Entity chunks only ever cover declarations, so a file's top-level "what is
    this for" prose belongs to no chunk at all. Collected as one chunk per file
    rather than prefixed onto every entity, which would duplicate it N times.

    Returns None when the header is only boilerplate (a shebang, an encoding
    line), which is the common case and not worth a chunk.
    """
    blocks: list[Node] = []
    for child in root.children:
        text_bytes = source[child.start_byte:child.end_byte]
        if not text_bytes.strip():
            continue
        # Python's module docstring is a `string` in grammars before 1.28.
        if _is_comment_node(child.type) or child.type in ("docstring", "string"):
            blocks.append(child)
            continue
        break

    if not blocks:
        return None
    text = source[blocks[0].start_byte:blocks[-1].end_byte].decode(
        "utf-8", errors="replace"
    ).strip()
    # Strip a shebang / encoding line before judging substance.
    lines = [
        ln for ln in text.splitlines()
        if not ln.startswith("#!") and "coding:" not in ln
        and not (language == "ruby" and _RUBY_MAGIC_COMMENT.match(ln))
    ]
    text = "\n".join(lines).strip()
    if len(text) < FILE_HEADER_MIN_CHARS:
        return None
    lowered = text.lower()
    if any(marker in lowered for marker in _LICENSE_HEADER_MARKERS):
        return None

    max_chars = max_tokens * CHARS_PER_TOKEN
    if len(text) > max_chars:
        text = text[:max_chars] + "\n# ... (truncated)"

    str_file_path = stored_path or str(file_path)
    line_start = blocks[0].start_point[0] + 1
    line_end = blocks[-1].end_point[0] + 1
    metadata: dict[str, Any] = {
        "file_path": str_file_path,
        "language": language,
        "entity_name": file_path.name,
        "entity_type": "module_doc",
        "line_range": f"{line_start}-{line_end}",
        "line_start": line_start,
        "line_end": line_end,
    }
    if repo_name:
        metadata["repo"] = repo_name
    return Chunk(
        id=_make_chunk_id(str_file_path, "__module_doc__", line_start, repo=repo_name),
        text=text,
        metadata=metadata,
    )


_NO_ENTITY_TYPES = frozenset({"file", "module_doc", "module_body"})


def contextual_text(text: str, metadata: dict[str, Any]) -> str:
    """The text embedded (dense and BM25) for a code chunk.

    A chunk's code alone rarely says where it lives: a 40-line method body
    never names its file, repo or class, so "how does dev-rag's router pick
    collections" could not reach `QueryRouter.route` through either leg. One
    location line ahead of the code carries the repo, path, entity and, for
    module-level chunks, the names they define.
    """
    path = metadata.get("file_path", "")
    repo = metadata.get("repo", "")
    location = f"{repo}/{path}" if repo else path
    language = metadata.get("language", "")
    parts = [f"{language} file {location}".strip()]
    name = metadata.get("entity_name")
    entity_type = metadata.get("entity_type", "")
    if name and entity_type not in _NO_ENTITY_TYPES:
        parent = metadata.get("parent_entity")
        qualified = f"{parent}.{name}" if parent else name
        parts.append(f"{entity_type.replace('_', ' ')} {qualified}".strip())
    symbols = metadata.get("symbols")
    if symbols:
        parts.append("defines " + ", ".join(symbols[:30]))
    return " | ".join(parts) + "\n" + text


def _window_lines(text: str, first_line: int, max_chars: int) -> list[tuple[int, int, str]]:
    """Cut *text* into windows of whole lines, each at most *max_chars*.

    Returns (line_start, line_end, text) with 1-based inclusive line numbers.
    Consecutive windows share WINDOW_OVERLAP_LINES lines so a statement split at
    a boundary is whole in one of them. At most MAX_FILE_WINDOWS windows; the
    last is marked truncated when the text runs past them.
    """
    lines = text.rstrip("\n").split("\n")
    n = len(lines)
    windows: list[tuple[int, int, str]] = []
    i = 0
    while i < n and len(windows) < MAX_FILE_WINDOWS:
        size = 0
        j = i
        while j < n and (j == i or size + len(lines[j]) + 1 <= max_chars):
            size += len(lines[j]) + 1
            j += 1
        body = "\n".join(lines[i:j])
        if len(body) > max_chars:  # a single over-long line
            body = body[:max_chars] + "\n# ... (truncated)"
        if body.strip():
            windows.append((first_line + i, first_line + j - 1, body))
        if j >= n:
            break
        i = max(j - WINDOW_OVERLAP_LINES, i + 1)
    if windows and windows[-1][1] < first_line + n - 1:
        start, end, body = windows[-1]
        windows[-1] = (start, end, body + "\n# ... (truncated)")
    return windows


def _assign_symbols(
    windows: list[tuple[int, int, str]], bindings: list[tuple[str, int]],
) -> list[list[tuple[str, int]]]:
    """Give each binding to the first window whose line range holds it."""
    per_window: list[list[tuple[str, int]]] = [[] for _ in windows]
    for name, line in bindings:
        for k, (start, end, _) in enumerate(windows):
            if start <= line <= end:
                per_window[k].append((name, line))
                break
    return per_window


def _symbol_metadata(symbols: list[tuple[str, int]]) -> dict[str, Any]:
    if not symbols:
        return {}
    return {"symbols": [n for n, _ in symbols], "symbol_lines": [ln for _, ln in symbols]}


def _whole_file_chunk(
    file_path: Path,
    source: bytes,
    language: str,
    repo_name: str,
    max_tokens: int = 512,
    stored_path: str = "",
    bindings: list[tuple[str, int]] | None = None,
) -> list[Chunk]:
    """Return whole-file chunks when no entity nodes are found.

    A file that fits is one chunk, as before. A longer one is cut into line
    windows (`_window_lines`); the first keeps the old `__file__`/line-1 id.
    """
    str_file_path = stored_path or str(file_path)
    text = source.decode("utf-8", errors="replace")
    if not text.strip():
        return []
    max_chars = max_tokens * CHARS_PER_TOKEN
    if len(text) <= max_chars:
        windows = [(1, text.count("\n") + 1, text)]
    else:
        windows = _window_lines(text, 1, max_chars)
    chunks: list[Chunk] = []
    for (line_start, line_end, body), symbols in zip(windows, _assign_symbols(windows, bindings or [])):
        metadata: dict[str, Any] = {
            "file_path": str_file_path,
            "language": language,
            "entity_name": file_path.name,
            "entity_type": "file",
            "line_range": f"{line_start}-{line_end}",
            "line_start": line_start,
            "line_end": line_end,
            **_symbol_metadata(symbols),
        }
        if repo_name:
            metadata["repo"] = repo_name
        chunk_id = _make_chunk_id(str_file_path, "__file__", line_start, repo=repo_name)
        chunks.append(Chunk(id=chunk_id, text=body, metadata=metadata))
    return chunks


def _node_text(node: Node | None) -> str:
    if node is None or node.text is None:
        return ""
    return node.text.decode("utf-8", errors="replace")


def _children_of_types(node: Node, types: tuple[str, ...], depth: int = 2) -> list[Node]:
    """Named descendants of *node* of the given *types*, at most *depth* levels down."""
    found: list[Node] = []
    for child in node.named_children:
        if child.type in types:
            found.append(child)
        elif depth > 1:
            found.extend(_children_of_types(child, types, depth - 1))
    return found


def _python_targets(node: Node | None) -> list[str]:
    if node is None:
        return []
    if node.type == "identifier":
        return [_node_text(node)]
    if node.type in ("pattern_list", "tuple_pattern", "list_pattern"):
        return [_node_text(c) for c in node.named_children if c.type == "identifier"]
    return []


def _binding_names(node: Node, language: str) -> list[str]:
    """Names a top-level statement binds (constants, variables, aliases)."""
    t = node.type
    if language == "python":
        # The 1.28 grammar puts `assignment` directly under `module`; older
        # ones wrap it in `expression_statement`.
        if t == "assignment":
            return _python_targets(node.child_by_field_name("left"))
        if t == "expression_statement":
            for child in node.named_children:
                if child.type == "assignment":
                    return _python_targets(child.child_by_field_name("left"))
        return []
    if language in ("javascript", "typescript", "tsx"):
        if t == "export_statement":
            return [n for c in node.named_children for n in _binding_names(c, language)]
        if t in ("lexical_declaration", "variable_declaration"):
            names = []
            for decl in node.named_children:
                if decl.type == "variable_declarator":
                    name = decl.child_by_field_name("name")
                    if name is not None and name.type == "identifier":
                        names.append(_node_text(name))
            return names
        if t == "enum_declaration":
            name = _node_text(node.child_by_field_name("name"))
            return [name] if name else []
        return []
    if language == "go":
        if t in ("const_declaration", "var_declaration"):
            return [
                _node_text(n)
                for spec in _children_of_types(node, ("const_spec", "var_spec"))
                for n in spec.children_by_field_name("name")
            ]
        return []
    if language == "rust":
        if t in ("const_item", "static_item", "type_item"):
            name = _node_text(node.child_by_field_name("name"))
            return [name] if name else []
        return []
    if language == "bash":
        if t == "variable_assignment":
            name = _node_text(node.child_by_field_name("name"))
            return [name] if name else []
        if t == "declaration_command":  # export/readonly/declare X=…
            return [n for c in node.named_children if c.type == "variable_assignment"
                    for n in _binding_names(c, language)]
        return []
    return []


def _top_level_bindings(root: Node, language: str) -> list[tuple[str, int]]:
    if language not in _MODULE_BODY_LANGUAGES:
        return []
    return [
        (name, child.start_point[0] + 1)
        for child in root.named_children
        for name in _binding_names(child, language)
    ]


def _is_python_docstring(node: Node) -> bool:
    if node.type in ("docstring", "string"):
        return True
    return node.type == "expression_statement" and len(node.named_children) == 1 \
        and node.named_children[0].type == "string"


def _module_body_chunks(
    root: Node,
    entity_nodes: list[Node],
    file_path: Path,
    source: bytes,
    language: str,
    repo_name: str,
    max_tokens: int = 512,
    stored_path: str = "",
) -> list[Chunk]:
    """Chunks for top-level statements that belong to no entity.

    Walks the root's children and groups each contiguous run of statements that
    are neither an entity (nor a wrapper ending where one ends: `export`,
    `decorated_definition`) nor an import. The file's leading comment block is
    left to the `module_doc` chunk, and a run's trailing comments are left as
    the next entity's doc comment.
    """
    spans = [(n.start_byte, n.end_byte) for n in entity_nodes]

    def covered(node: Node) -> bool:
        # An entity, or a wrapper ending where one ends. A container whose
        # members are entities (a Rust `impl`, which is never a chunk itself)
        # would only repeat them.
        for start, end in spans:
            if start >= node.start_byte and end == node.end_byte:
                return True
            if node.type in _CONTAINER_NODE_TYPES and start >= node.start_byte and end <= node.end_byte:
                return True
        return False

    runs: list[list[Node]] = []
    current: list[Node] = []
    seen_code = False
    for child in root.named_children:
        if _is_comment_node(child.type):
            if seen_code:
                current.append(child)
            continue
        if language == "python" and not seen_code and _is_python_docstring(child):
            continue
        seen_code = True
        if covered(child) or child.type in _IMPORT_NODE_TYPES:
            if current:
                runs.append(current)
            current = []
            continue
        current.append(child)
    if current:
        runs.append(current)

    str_file_path = stored_path or str(file_path)
    max_chars = max_tokens * CHARS_PER_TOKEN
    chunks: list[Chunk] = []
    for run in runs:
        while run and _is_comment_node(run[-1].type):
            run.pop()
        if not run:
            continue
        text = source[run[0].start_byte:run[-1].end_byte].decode("utf-8", errors="replace")
        if len(text.strip()) < MODULE_BODY_MIN_CHARS:
            continue
        bindings = [
            (name, node.start_point[0] + 1)
            for node in run for name in _binding_names(node, language)
        ]
        # Start the first window at the run's line, not mid-line, so its text
        # and line numbers agree.
        first_line = run[0].start_point[0] + 1
        windows = _window_lines(text, first_line, max_chars)
        for (line_start, line_end, body), symbols in zip(windows, _assign_symbols(windows, bindings)):
            metadata: dict[str, Any] = {
                "file_path": str_file_path,
                "language": language,
                "entity_name": file_path.name,
                "entity_type": "module_body",
                "line_range": f"{line_start}-{line_end}",
                "line_start": line_start,
                "line_end": line_end,
                **_symbol_metadata(symbols),
            }
            if repo_name:
                metadata["repo"] = repo_name
            chunks.append(Chunk(
                id=_make_chunk_id(str_file_path, "__module_body__", line_start, repo=repo_name),
                text=body,
                metadata=metadata,
            ))
    return chunks


# ---------------------------------------------------------------------------
# CodeIndexer class
# ---------------------------------------------------------------------------

# The `**/` prefix is required: gitignore semantics root-anchor any pattern with
# an internal slash, so "vendor/**" would miss every nested occurrence.
_DEFAULT_EXCLUDE = [
    "*.min.js",
    "**/vendor/**",
    "**/node_modules/**",
    "*.lock",
    "*.generated.*",
    "**/__pycache__/**",
    "*.pyc",
    "**/.git/**",
    # .NET / Visual Studio generated code.
    "*.Designer.vb",
    "*.Designer.cs",
    "**/My Project/**",
    "**/Web References/**",
    "**/Crystal Reports Backup Files/**",
]

_COLLECTION = "code_chunks"


class CodeIndexer:
    """Indexes a repository's source code into the vector store + MetadataDB."""

    def __init__(
        self,
        store: QdrantStore,
        meta: MetadataDB,
        embedder: Any,
        sparse_encoder: Any,
        config: CodeConfig | None = None,
    ) -> None:
        self._meta = meta
        self._writer = ReplacementWriter(store, meta, embedder, sparse_encoder)
        self._config = config or CodeConfig()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def index_repo(
        self,
        repo_path: Path,
        incremental: bool = False,
        repo_name: str = "",
    ) -> IndexStats:
        """Scan *repo_path* and index all supported source files.

        When *incremental* is True, files whose SHA-256 content hash has not
        changed since the last run are skipped.
        """
        repo_name = repo_name or repo_path.name

        if not repo_path.is_dir():
            raise FileNotFoundError(repo_path)
        self._meta.begin_attempt(repo_name, str(repo_path))
        commit = head_commit(repo_path)
        try:
            stats = self.scan(repo_path, repo_name, incremental)
        except Exception:
            self._meta.finish_attempt(repo_name, commit, 0, aborted=True)
            raise
        self._meta.finish_attempt(repo_name, commit, stats.files_failed)
        return stats

    def scan(self, repo_path: Path, repo_name: str, incremental: bool) -> IndexStats:
        """Index code within a caller-managed repository attempt."""
        if not repo_path.is_dir():
            raise FileNotFoundError(repo_path)
        self._meta.ensure_doc_id_version()
        pending = self._meta.pending_keys(_COLLECTION, repo_name)

        stats = IndexStats()
        exclude = list(self._config.exclude_patterns) + _DEFAULT_EXCLUDE

        files = discover_files(repo_path, exclude_patterns=exclude)
        # Only keep files with supported extensions
        supported_files = [
            f for f in files
            if f.suffix.lower() in LANGUAGE_EXTENSIONS or f.suffix in LANGUAGE_EXTENSIONS
        ]
        stats.files_scanned = len(supported_files)

        # Paths are stored repo-relative (see `relative_to_repo`), so a chunk's
        # file_path matches what GitHub reports in a PR diff.
        rel_paths = {f: relative_to_repo(f, repo_path) for f in supported_files}
        current_paths = set(rel_paths.values())

        # Detect removed files — scoped to this repo and to code extensions only.
        # Docs indexed by DocIndexer share the same repo namespace in MetadataDB, so
        # we must not treat a doc file as a "removed code file" here.
        #
        # This also migrates a repo indexed before paths were relative: every old
        # absolute path is absent from `current_paths`, so it is removed here —
        # deleting its now-orphaned chunks — and re-indexed below under its
        # relative path. One expensive run, no manual reindex, no orphans.
        previously_indexed = set(self._meta.get_indexed_files_for_repo(repo_name))
        previously_code = {
            p for p in previously_indexed
            if Path(p).suffix.lower() in LANGUAGE_EXTENSIONS or Path(p).suffix in LANGUAGE_EXTENSIONS
        }
        removed = (previously_code | pending) - current_paths
        for removed_path in removed:
            try:
                self._writer.file(_COLLECTION, repo_name, removed_path, [], None)
                stats.files_removed += 1
            except Exception as exc:
                stats.files_failed += 1
                logger.warning("Failed to remove %s: %s", removed_path, exc)

        # Index / skip each file. A single file's failure (e.g. an embed 400 on
        # an oversized chunk) is logged and counted, not propagated — otherwise
        # one bad file aborts the whole repo, and under `index refresh` every
        # later repo too. _index_chunks persists the file hash only after a
        # successful upsert, so a failed file is retried on the next run.
        for file_path in supported_files:
            str_path = rel_paths[file_path]
            try:
                cap = self._config.max_file_bytes
                if cap and file_path.stat().st_size > cap:
                    # Do not cache exclusions. Raising the cap must reconsider this file.
                    if str_path in previously_code or str_path in pending:
                        self._writer.file(_COLLECTION, repo_name, str_path, [], None)
                    stats.files_empty += 1
                    continue
                source = file_path.read_bytes()
                cfg = self._config
                chunker = (1, cfg.chunk_max_tokens, cfg.include_doc_comments, cfg.doc_comment_max_lines,
                           cfg.index_file_headers, cfg.index_module_body, cfg.embed_context)
                file_hash = hashlib.sha256(repr(chunker).encode() + source).hexdigest()
                if incremental and str_path not in pending:
                    stored_hash = self._meta.get_file_hash(str_path, repo=repo_name)
                    if stored_hash == file_hash:
                        stats.files_skipped += 1
                        continue

                chunks = extract_chunks_from_file(
                    file_path,
                    source=source, strict=True,
                    max_tokens=self._config.chunk_max_tokens,
                    repo_name=repo_name,
                    max_file_bytes=self._config.max_file_bytes,
                    include_doc_comments=self._config.include_doc_comments,
                    doc_comment_max_lines=self._config.doc_comment_max_lines,
                    index_file_headers=self._config.index_file_headers,
                    stored_path=str_path,
                    index_module_body=self._config.index_module_body,
                )
                count = self._index_chunks(chunks, str_path, file_hash, repo=repo_name)
                if count:
                    stats.files_indexed += 1
                    stats.chunks_created += count
                else:
                    stats.files_empty += 1
            except Exception as exc:
                stats.files_failed += 1
                logger.warning("Failed to index %s: %s", file_path, exc)

        return stats

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _index_chunks(self, chunks: list[Chunk], file_path: str, file_hash: str,
                      repo: str = "") -> int:
        # An empty successful extraction still replaces the old inventory.
        chunks = list({c.id: c for c in chunks if c.text.strip()}.values())
        index_texts = None
        if self._config.embed_context:
            index_texts = [contextual_text(c.text, c.metadata) for c in chunks]
        self._writer.file(_COLLECTION, repo, file_path, chunks, file_hash, index_texts=index_texts)
        return len(chunks)
