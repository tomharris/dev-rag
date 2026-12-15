"""Recoverable replacement of a single source across vector collections."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from devrag.stores.metadata_db import MetadataDB
from devrag.types import Chunk


@dataclass(frozen=True)
class Source:
    kind: str
    scope: str
    key: str

    @property
    def identity(self) -> tuple[str, str, str]:
        return self.kind, self.scope, self.key


class ReplacementWriter:
    """Journal all possibly live IDs. A retry can use a newer source snapshot.

    Only IDs and source identity go in the journal. File scans reconstruct input
    from disk, including removals. Sync adapters must keep their cursor behind
    incomplete work. Readers can see mixed generations until completion.
    """

    def __init__(self, store, meta: MetadataDB, embedder, sparse_encoder):
        self.store = store
        self.meta = meta
        self.embedder = embedder
        self.sparse_encoder = sparse_encoder

    def replace(self, source: Source, groups: dict[str, list[Chunk]], *,
                inventory: Callable[[], dict[str, list[str]]],
                commit: Callable, index_texts: list[str] | None = None,
                verify: Callable | None = None) -> None:
        with self.meta.replacement_lock(source.identity):
            texts = index_texts if index_texts is not None else [
                c.text for chunks in groups.values() for c in chunks
            ]
            dense = self.embedder.embed(texts) if texts else []
            sparse = self.sparse_encoder.encode(texts) if texts else []
            size = sum(map(len, groups.values()))
            if len(dense) != size or len(sparse) != size:
                raise ValueError("Incomplete embeddings for replacement")

            desired = {name: [c.id for c in chunks] for name, chunks in groups.items()}
            old = self.meta.stage_replacement(source.identity, inventory(), desired)
            offset = 0
            for name, chunks in groups.items():
                if not chunks:
                    continue
                end = offset + len(chunks)
                self.store.upsert(
                    collection=name, ids=desired[name], embeddings=dense[offset:end],
                    documents=[c.text for c in chunks], metadatas=[c.metadata for c in chunks],
                    sparse_embeddings=sparse[offset:end], wait=True,
                )
                offset = end
            if verify:
                verify()
            for name, previous in old.items():
                obsolete = set(previous).difference(desired.get(name, []))
                if obsolete:
                    self.store.delete(name, sorted(obsolete))
            self.meta.finish_replacement(source.identity, commit)

    def file(self, collection: str, repo: str, path: str, chunks: list[Chunk],
             digest: str | None, *, version: int = 0, index_texts=None, verify=None):
        """A null digest removes the file. Empty files retain a real digest."""
        def commit(conn):
            MetadataDB.write_file(conn, repo, path, digest, chunks, version)

        self.replace(
            Source(collection, repo, path), {collection: chunks},
            inventory=lambda: {collection: self.meta.get_chunks_for_file(path, repo=repo)},
            commit=commit, index_texts=index_texts, verify=verify,
        )

    def remote(self, source: Source, groups: dict[str, list[Chunk]], where: dict):
        """Reconcile a complete remote item, including legacy unmapped points."""
        def commit(conn):
            ids = [c.id for chunks in groups.values() for c in chunks]
            MetadataDB.write_remote(conn, source.identity, ids)

        self.replace(
            source, groups, commit=commit,
            inventory=lambda: {name: self.store.ids_for_source(name, where) for name in groups},
        )
