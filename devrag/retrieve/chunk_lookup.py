from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from devrag.retrieve.query_router import ALL_COLLECTIONS
from devrag.types import SearchResult


@dataclass
class FoundChunk:
    result: SearchResult
    lines: list[str]
    first_line: int
    from_source: bool
    note: str = ""


def get_chunk(store, meta, chunk_id: str) -> FoundChunk | None:
    """Return a chunk in full.

    Index text is truncated at `chunk_max_tokens`, so code is read from the
    file. Only a file whose hash still matches the indexed one is read: the
    stored line range means nothing otherwise, and it keeps a remote client to
    content that was actually indexed.
    """
    chunk_id = chunk_id.strip()
    if not chunk_id:
        return None
    for collection in ALL_COLLECTIONS:
        found = store.get_by_ids(collection, [chunk_id])
        if found.ids:
            break
    else:
        return None
    result = SearchResult(chunk_id=chunk_id, text=found.documents[0], score=0.0,
                          metadata=found.metadatas[0])
    stored = result.text.split("\n")
    if collection != "code_chunks":
        return FoundChunk(result, stored, 1, False)
    md = result.metadata
    source = _read_unchanged(meta, md.get("repo", ""), md["file_path"])
    if source is None:
        return FoundChunk(result, stored, md["line_start"], False,
                          "Indexed text, possibly truncated: the file is missing or has "
                          "changed since it was indexed.")
    lines = source.split("\n")
    if md.get("entity_type") == "file":
        # Its stored line range covers only the truncated text.
        return FoundChunk(result, source.rstrip("\n").split("\n"), 1, True)
    return FoundChunk(result, lines[md["line_start"] - 1:md["line_end"]], md["line_start"], True)


def _read_unchanged(meta, repo: str, file_path: str) -> str | None:
    root = dict(meta.get_all_repos()).get(repo)
    indexed_hash = meta.get_file_hash(file_path, repo=repo)
    if not root or not indexed_hash:
        return None
    base = Path(root).resolve()
    try:
        path = (base / file_path).resolve()
        if not path.is_relative_to(base):
            return None
        data = path.read_bytes()
    except OSError:
        return None
    if hashlib.sha256(data).hexdigest() != indexed_hash:
        return None
    return data.decode("utf-8", errors="replace").removeprefix("﻿")
