from __future__ import annotations
import uuid
from pathlib import Path
from typing import TYPE_CHECKING

from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import UnexpectedResponse
from qdrant_client.models import (
    BinaryQuantization, BinaryQuantizationConfig, Distance, FieldCondition,
    Filter, FusionQuery, Fusion, MatchValue, Modifier, PayloadSchemaType,
    PointIdsList, PointStruct, Prefetch, ScalarQuantization,
    ScalarQuantizationConfig, ScalarType, SparseVector, SparseVectorParams,
    VectorParams,
)
from devrag.types import QueryResult

if TYPE_CHECKING:
    from devrag.config import DevragConfig


DENSE_VECTOR = "dense"
SPARSE_VECTOR = "bm25"

_UPSERT_BATCH_SIZE = 32

PAYLOAD_INDEX_FIELDS: dict[str, PayloadSchemaType] = {
    "repo": PayloadSchemaType.KEYWORD,
    "repo_full": PayloadSchemaType.KEYWORD,
    "file_path": PayloadSchemaType.KEYWORD,
    "pr_number": PayloadSchemaType.INTEGER,
    "issue_number": PayloadSchemaType.INTEGER,
    "ticket_key": PayloadSchemaType.KEYWORD,
    "page_id": PayloadSchemaType.KEYWORD,
    "session_id": PayloadSchemaType.KEYWORD,
    "channel_id": PayloadSchemaType.KEYWORD,
    "chunk_type": PayloadSchemaType.KEYWORD,
    "symbols": PayloadSchemaType.KEYWORD,  # top-level bindings, for find_symbol
}


def _to_uuid(string_id: str) -> str:
    """Convert a string ID to a deterministic UUID5 for Qdrant compatibility."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, string_id))


def _build_quantization_config(kind: str, always_ram: bool):
    if kind == "scalar":
        return ScalarQuantization(
            scalar=ScalarQuantizationConfig(type=ScalarType.INT8, always_ram=always_ram),
        )
    if kind == "binary":
        return BinaryQuantization(binary=BinaryQuantizationConfig(always_ram=always_ram))
    return None


class QdrantStore:
    def __init__(
        self,
        url: str | None = None,
        path: str | None = None,
        embedding_dim: int = 768,
        quantization: str = "",
        quantization_always_ram: bool = True,
    ) -> None:
        if path:
            self._client = QdrantClient(path=path)
        else:
            self._client = QdrantClient(url=url or "http://localhost:6333")
        self._bound_config = None
        self._embedding_dim = embedding_dim
        self._quantization_config = _build_quantization_config(quantization, quantization_always_ram)

    @classmethod
    def from_config(cls, config: "DevragConfig", *, rebuild=False) -> "QdrantStore":
        from devrag.stores.manifest import bind

        store = cls._connect(config)
        try:
            bind(store._client, config, rebuild=rebuild)
        except Exception:
            store._client.close()
            raise
        store._bound_config = config
        return store

    def check_manifest(self):
        from devrag.stores.manifest import bind

        if self._bound_config is not None:
            bind(self._client, self._bound_config)

    def finish_rebuild(self, config):
        from devrag.stores.manifest import bind

        bind(self._client, config, finish=True)

    @classmethod
    def _connect(cls, config: "DevragConfig") -> "QdrantStore":
        vs = config.vector_store
        if vs.qdrant_path:
            path = Path(vs.qdrant_path).expanduser()
            path.mkdir(parents=True, exist_ok=True)
            return cls(
                path=str(path), embedding_dim=vs.embedding_dim,
                quantization=vs.quantization, quantization_always_ram=vs.quantization_always_ram,
            )
        return cls(
            url=vs.qdrant_url, embedding_dim=vs.embedding_dim,
            quantization=vs.quantization, quantization_always_ram=vs.quantization_always_ram,
        )

    def _ensure_collection(self, collection: str) -> None:
        if self._client.collection_exists(collection):
            return
        kwargs: dict = {
            "collection_name": collection,
            "vectors_config": {
                DENSE_VECTOR: VectorParams(size=self._embedding_dim, distance=Distance.COSINE),
            },
            "sparse_vectors_config": {
                SPARSE_VECTOR: SparseVectorParams(modifier=Modifier.IDF),
            },
        }
        if self._quantization_config is not None:
            kwargs["quantization_config"] = self._quantization_config
        self._client.create_collection(**kwargs)
        for field_name, schema in PAYLOAD_INDEX_FIELDS.items():
            self._client.create_payload_index(
                collection_name=collection, field_name=field_name, field_schema=schema,
            )

    def upsert(
        self,
        collection: str,
        ids: list[str],
        embeddings: list[list[float]],
        documents: list[str],
        metadatas: list[dict],
        sparse_embeddings: list[SparseVector] | None = None,
        wait: bool = True,
    ) -> None:
        self._ensure_collection(collection)
        points = []
        for i, doc_id in enumerate(ids):
            payload = dict(metadatas[i]) if metadatas[i] else {}
            payload["_document"] = documents[i]
            payload["_original_id"] = doc_id
            vector: dict = {DENSE_VECTOR: embeddings[i]}
            if sparse_embeddings is not None:
                vector[SPARSE_VECTOR] = sparse_embeddings[i]
            points.append(PointStruct(id=_to_uuid(doc_id), vector=vector, payload=payload))
        for start in range(0, len(points), _UPSERT_BATCH_SIZE):
            batch = points[start:start + _UPSERT_BATCH_SIZE]
            self._client.upsert(collection_name=collection, points=batch, wait=wait)

    def _build_filter(self, where: dict | None) -> Filter | None:
        if not where:
            return None
        conditions = [FieldCondition(key=k, match=MatchValue(value=v)) for k, v in where.items()]
        return Filter(must=conditions)

    def _points_to_result(self, points) -> QueryResult:
        ids, documents, metadatas, distances = [], [], [], []
        for point in points:
            payload = dict(point.payload) if point.payload else {}
            original_id = payload.pop("_original_id", str(point.id))
            doc = payload.pop("_document", "")
            ids.append(original_id)
            documents.append(doc)
            metadatas.append(payload)
            distances.append(point.score)
        return QueryResult(ids=ids, documents=documents, metadatas=metadatas, distances=distances)

    def fetch_by_filter(self, collection: str, where: dict, limit: int = 10,
                        fields: list[str] | None = None) -> QueryResult:
        """Return up to *limit* points matching *where*, with no vector query.

        A metadata-only lookup ("which chunks belong to this file?"), used by
        related-chunk expansion. Scores are 0.0 — there is no query to score
        against; the caller assigns relevance. Hot filter fields carry payload
        indexes, so this is a lookup rather than a scan. *fields* limits the
        payload returned; the text is left out unless it names ``_document``.
        """
        if not where or not self._client.collection_exists(collection):
            return QueryResult(ids=[], documents=[], metadatas=[], distances=[])
        records, _ = self._client.scroll(
            collection_name=collection,
            scroll_filter=self._build_filter(where),
            limit=limit,
            with_payload=fields or True,
            with_vectors=False,
        )
        ids, documents, metadatas = [], [], []
        for record in records:
            payload = dict(record.payload) if record.payload else {}
            ids.append(payload.pop("_original_id", str(record.id)))
            documents.append(payload.pop("_document", ""))
            metadatas.append(payload)
        return QueryResult(ids=ids, documents=documents, metadatas=metadatas,
                           distances=[0.0] * len(ids))

    def query(
        self,
        collection: str,
        query_embedding: list[float],
        n_results: int = 10,
        where: dict | None = None,
    ) -> QueryResult:
        if not self._client.collection_exists(collection):
            return QueryResult(ids=[], documents=[], metadatas=[], distances=[])
        response = self._client.query_points(
            collection_name=collection,
            query=query_embedding,
            using=DENSE_VECTOR,
            limit=n_results,
            query_filter=self._build_filter(where),
            with_payload=True,
        )
        return self._points_to_result(response.points)

    def hybrid_query(
        self,
        collection: str,
        dense_embedding: list[float],
        sparse_embedding: SparseVector,
        n_results: int = 10,
        where: dict | None = None,
    ) -> QueryResult:
        if not self._client.collection_exists(collection):
            return QueryResult(ids=[], documents=[], metadatas=[], distances=[])
        query_filter = self._build_filter(where)
        prefetch = [
            Prefetch(query=dense_embedding, using=DENSE_VECTOR, limit=n_results, filter=query_filter),
            Prefetch(query=sparse_embedding, using=SPARSE_VECTOR, limit=n_results, filter=query_filter),
        ]
        response = self._client.query_points(
            collection_name=collection,
            prefetch=prefetch,
            query=FusionQuery(fusion=Fusion.RRF),
            limit=n_results,
            with_payload=True,
        )
        return self._points_to_result(response.points)

    def get_by_ids(self, collection: str, ids: list[str]) -> QueryResult:
        if not ids or not self._client.collection_exists(collection):
            return QueryResult(ids=[], documents=[], metadatas=[], distances=[])
        qdrant_ids = [_to_uuid(id) for id in ids]
        points = self._client.retrieve(collection_name=collection, ids=qdrant_ids, with_payload=True)
        out_ids, documents, metadatas = [], [], []
        for point in points:
            payload = dict(point.payload) if point.payload else {}
            original_id = payload.pop("_original_id", str(point.id))
            doc = payload.pop("_document", "")
            out_ids.append(original_id)
            documents.append(doc)
            metadatas.append(payload)
        return QueryResult(ids=out_ids, documents=documents, metadatas=metadatas, distances=[])

    def set_payload(self, collection: str, where: dict, payload: dict) -> int:
        """Overwrite *payload* fields on every point matching *where*.

        Used to rewrite a metadata field on already-indexed chunks without
        re-embedding them. Returns the number of points matched (0 if the
        collection does not exist yet).
        """
        if not self._client.collection_exists(collection):
            return 0
        query_filter = self._build_filter(where)
        matched = self._client.count(collection, count_filter=query_filter, exact=True).count
        if matched:
            self._client.set_payload(
                collection_name=collection, payload=payload, points=query_filter, wait=True
            )
        return matched

    def delete(self, collection: str, ids: list[str]) -> None:
        if not self._client.collection_exists(collection):
            return
        qdrant_ids = [_to_uuid(id) for id in ids]
        self._client.delete(collection_name=collection, points_selector=PointIdsList(points=qdrant_ids), wait=True)

    def delete_collection(self, collection: str) -> None:
        if self._client.collection_exists(collection):
            self._client.delete_collection(collection_name=collection)

    def count(self, collection: str) -> int:
        if not self._client.collection_exists(collection):
            return 0
        result = self._client.count(collection_name=collection, exact=True)
        return result.count

    def github_slugs(self, repo: str) -> set[str]:
        """Two distinct slugs suffice to rule out a bare-name join."""
        slugs = set()
        for name in ("pr_diffs", "pr_discussions", "issue_descriptions", "issue_discussions"):
            if not self._client.collection_exists(name):
                continue
            where = self._build_filter({"repo": repo})
            try:
                result = self._client.facet(
                    collection_name=name, key="repo_full", facet_filter=where, limit=2, exact=True,
                )
                slugs.update(hit.value for hit in result.hits)
            except UnexpectedResponse as exc:
                if exc.status_code != 400:
                    raise
                # Older collections lack the keyword index required by facets.
                offset = None
                while True:
                    points, offset = self._client.scroll(
                        collection_name=name, scroll_filter=where, limit=256, offset=offset,
                        with_payload=["repo_full"], with_vectors=False,
                    )
                    slugs.update(p.payload["repo_full"] for p in points if p.payload.get("repo_full"))
                    if offset is None or len(slugs) > 1:
                        break
            if len(slugs) > 1:
                break
        return slugs

    def ids_for_source(self, collection: str, where: dict) -> list[str]:
        """Read every matching ID, including points missing from SQLite."""
        if not where:
            raise ValueError("Source filters are required")
        if not self._client.collection_exists(collection):
            return []
        ids = []
        offset = None
        while True:
            records, offset = self._client.scroll(
                collection_name=collection, scroll_filter=self._build_filter(where),
                offset=offset, limit=256, with_payload=["_original_id"], with_vectors=False,
            )
            ids.extend(record.payload["_original_id"] for record in records)
            if offset is None:
                return ids
