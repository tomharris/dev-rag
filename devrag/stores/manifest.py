"""Pair the metadata database with a generation stored in Qdrant."""
import json
import sqlite3
import uuid
from contextlib import closing
from pathlib import Path

from filelock import FileLock
from qdrant_client.models import PointStruct

from devrag.retrieve.query_router import ALL_COLLECTIONS

COLLECTION = "devrag_index_manifest"
REBUILD = "Incompatible or incomplete index. Back up both stores, run devrag reindex --all and resync external sources."


def signature(config):
    dense, sparse = config.embedding, config.sparse_embedding
    return {
        "version": 1,
        "dense": [dense.provider, dense.model, config.vector_store.embedding_dim,
                  dense.task_prefixes, dense.max_tokens],
        "sparse": [sparse.model, sparse.split_identifiers],
        "remote_chunks": {
            key: getattr(config, key).chunk_max_tokens
            for key in ("prs", "issues", "jira", "slite", "slack", "sessions")
        },
        "overlap": [config.slite.chunk_overlap_tokens, config.slack.chunk_overlap_tokens],
        "gap": config.slack.gap_minutes,
    }


def bind(client, config, *, rebuild=False, finish=False):
    path = Path("~/.local/share/devrag/metadata.db").expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(path) + ".manifest.lock"), closing(sqlite3.connect(path)) as db:
        db.execute("CREATE TABLE IF NOT EXISTS index_manifest (id INTEGER PRIMARY KEY, state TEXT)")
        row = db.execute("SELECT state FROM index_manifest WHERE id=1").fetchone()
        if rebuild:
            db.execute("INSERT OR REPLACE INTO index_manifest VALUES (1, 'pending')")
            db.commit()
            return
        names = {c.name for c in client.get_collections().collections}
        expected = signature(config)
        if row and not finish:
            if row[0] == "pending" or COLLECTION not in names:
                raise RuntimeError(REBUILD)
            state = json.loads(row[0])
            if state.get("config") != expected:
                raise RuntimeError(REBUILD)
            points = client.retrieve(COLLECTION, ids=[1], with_payload=True)
            if len(points) != 1 or points[0].payload != state:
                raise RuntimeError(REBUILD)
            return
        if finish and row != ("pending",):
            raise RuntimeError(REBUILD)
        if names.intersection(ALL_COLLECTIONS):
            raise RuntimeError(REBUILD)
        if not finish:
            if COLLECTION in names:
                raise RuntimeError(REBUILD)
            tables = db.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            for (table,) in tables:
                if table in {"file_hashes", "chunk_sources", "pending_replacements"} or table.endswith("_sync_cursors"):
                    if db.execute('SELECT 1 FROM "' + table.replace('"', '""') + '" LIMIT 1').fetchone():
                        raise RuntimeError(REBUILD)
        state = {"generation": str(uuid.uuid4()), "config": expected}
        if COLLECTION not in names:
            client.create_collection(COLLECTION, vectors_config={})
        client.upsert(COLLECTION, points=[PointStruct(id=1, vector={}, payload=state)], wait=True)
        db.execute("INSERT OR REPLACE INTO index_manifest VALUES (1, ?)", (json.dumps(state),))
        db.commit()
