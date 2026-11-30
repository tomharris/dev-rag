from __future__ import annotations

import re

from devrag.types import SearchResult

# These entries carry a filename, not a symbol, in `entity_name`.
NON_SYMBOL_TYPES = frozenset({"file", "module_doc"})
_FETCH_LIMIT = 10_000
_QUALIFIED = re.compile(r"^(?P<parent>.+?)(?:\.|::|#)(?P<name>[^.:#]+)$")
_TEST_PATH = re.compile(
    r"(^|/)(tests?|specs?|__tests__)/|(^|/)test_[^/]*$|[._](test|spec)\.[^/]+$"
)


def is_test_path(path: str) -> bool:
    return bool(_TEST_PATH.search(path))


def find_symbol(store, symbol: str, repo: str = "", prefer_repo: str = "") -> list[SearchResult]:
    """Return the indexed definitions of *symbol*, matched exactly.

    Accepts `name` or `Parent.name` / `Parent::name` / `Parent#name`. Results
    from *prefer_repo* sort first, and test files sort last.
    """
    symbol = symbol.strip()
    if not symbol:
        return []
    # Whole name first: Terraform entity names are themselves dotted.
    results = _lookup(store, {"entity_name": symbol}, repo)
    qualified = _QUALIFIED.match(symbol)
    if not results and qualified:
        # parent_entity is the immediate parent, so a.b.Parent.name keeps Parent.
        parent = re.split(r"\.|::|#", qualified["parent"])[-1]
        results = _lookup(store, {"entity_name": qualified["name"], "parent_entity": parent}, repo)
    return sorted(results, key=lambda r: (
        is_test_path(r.metadata["file_path"]),
        r.metadata.get("repo", "") != prefer_repo,
        r.metadata.get("repo", ""),
        r.metadata["file_path"],
        r.metadata["line_start"],
    ))


def _lookup(store, where: dict, repo: str) -> list[SearchResult]:
    if repo:
        where = {**where, "repo": repo}
    found = store.fetch_by_filter("code_chunks", where, limit=_FETCH_LIMIT)
    return [
        SearchResult(chunk_id=i, text=text, score=0.0, metadata=meta)
        for i, text, meta in zip(found.ids, found.documents, found.metadatas)
        if meta.get("entity_type") not in NON_SYMBOL_TYPES
    ]
