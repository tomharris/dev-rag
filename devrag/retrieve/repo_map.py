from __future__ import annotations

import posixpath
from dataclasses import dataclass, field

from devrag.retrieve.symbols import NON_SYMBOL_TYPES, is_test_path

_FIELDS = ["file_path", "entity_type", "entity_name", "parent_entity", "line_start", "signature"]
_DECLARATIONS = ("variable.", "output.")


@dataclass
class MapSymbol:
    name: str
    line: int
    signature: str
    members: list[MapSymbol] = field(default_factory=list)


@dataclass
class MapFile:
    path: str
    symbol_count: int = 0
    weight: int = 0  # symbols, minus Terraform variables and outputs
    symbols: list[MapSymbol] = field(default_factory=list)


@dataclass
class RepoMap:
    repo: str
    path: str
    files: list[MapFile]


def build_repo_map(store, repo: str, path: str = "") -> RepoMap:
    """Outline the indexed code of *repo*, or of a directory or file within it.

    Files with the most symbols come first and test files last.
    """
    path = posixpath.normpath(path.strip() or ".").strip("/")
    path = "" if path == "." else path
    if not repo:
        return RepoMap(repo, path, [])
    # The count bounds any repo's share, so the result is never cut short.
    found = store.fetch_by_filter(
        "code_chunks", {"repo": repo}, limit=max(1, store.count("code_chunks")), fields=_FIELDS)
    by_file: dict[str, list[dict]] = {}
    for md in found.metadatas:
        file_path = md["file_path"]
        if not path or file_path == path or file_path.startswith(path + "/"):
            by_file.setdefault(file_path, []).append(md)
    files = [_outline(file_path, entities) for file_path, entities in by_file.items()]
    files.sort(key=lambda f: (is_test_path(f.path), -f.weight, -f.symbol_count, f.path))
    return RepoMap(repo, path, files)


def _outline(file_path: str, entities: list[dict]) -> MapFile:
    entities = [e for e in entities if e.get("entity_type") not in NON_SYMBOL_TYPES]
    entities.sort(key=lambda e: e["line_start"])
    out = MapFile(file_path, len(entities),
                  sum(not e["entity_name"].startswith(_DECLARATIONS) for e in entities))
    top: dict[str, MapSymbol] = {}
    nested: set[str] = set()
    for e in entities:
        name, parent = e["entity_name"], e.get("parent_entity")
        symbol = MapSymbol(name, e["line_start"], e.get("signature") or name)
        if parent in top:
            top[parent].members.append(symbol)
            nested.add(name)
        elif parent not in nested:
            # Includes members whose parent has no chunk here (Ruby namespaces,
            # Rust impls of a type defined in another file).
            out.symbols.append(symbol)
            top[name] = symbol
    return out


def directory_counts(files: list[MapFile], base: str, max_rows: int) -> list[tuple[str, int, int]]:
    """``(directory, files, symbols)`` rows covering every file exactly once.

    Starts at *base* and keeps splitting the directory with the most files
    while the rows still fit.
    """
    rows = {base: files}
    final: set[str] = set()
    while candidates := [d for d in rows if d not in final]:
        directory = max(candidates, key=lambda d: (len(rows[d]), d))
        split: dict[str, list[MapFile]] = {}
        for f in rows[directory]:
            rest = f.path[len(directory) + 1:] if directory else f.path
            head, sep, _ = rest.partition("/")
            child = posixpath.join(directory, head) if sep else directory
            split.setdefault(child, []).append(f)
        if len(rows) - 1 + len(split) > max_rows:
            final.add(directory)
            continue
        del rows[directory]
        rows.update(split)
        if directory in split:
            final.add(directory)
    return [(d, len(fs), sum(f.symbol_count for f in fs)) for d, fs in sorted(rows.items())]
