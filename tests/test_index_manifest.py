import pytest

from devrag.config import DevragConfig
from devrag.ingest.code_indexer import CodeIndexer
from devrag.ingest.doc_indexer import DocIndexer
from devrag.stores.metadata_db import MetadataDB
from devrag.stores.qdrant_store import QdrantStore


@pytest.fixture
def config(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    cfg = DevragConfig()
    cfg.vector_store.qdrant_path = str(tmp_path / "vectors")
    return cfg


@pytest.mark.parametrize("section,key,value", [
    ("embedding", "model", "another"),
    ("embedding", "task_prefixes", False),
    ("vector_store", "embedding_dim", 384),
    ("sparse_embedding", "split_identifiers", False),
    ("vector_store", "qdrant_path", "switched"),
])
def test_incompatible_store_requires_rebuild(config, section, key, value, tmp_path):
    QdrantStore.from_config(config)._client.close()
    if key == "qdrant_path":
        value = str(tmp_path / value)
    setattr(getattr(config, section), key, value)
    with pytest.raises(RuntimeError, match="devrag reindex --all"):
        QdrantStore.from_config(config)


def test_legacy_and_interrupted_rebuild_fail_closed(config):
    store = QdrantStore(path=config.vector_store.qdrant_path)
    store.upsert("documents", ["a"], [[0.1] * 768], ["abc"], [{}])
    store._client.close()
    with pytest.raises(RuntimeError, match="devrag reindex --all"):
        QdrantStore.from_config(config)
    store = QdrantStore.from_config(config, rebuild=True)
    store.delete_collection("documents")
    store._client.close()
    with pytest.raises(RuntimeError, match="devrag reindex --all"):
        QdrantStore.from_config(config)
    store = QdrantStore.from_config(config, rebuild=True)
    store.finish_rebuild(config)
    store._client.close()
    config.retrieval.top_k = 3
    assert QdrantStore.from_config(config).count("documents") == 0


class Dense:
    def embed(self, texts):
        return [[0.1] * 768 for _ in texts]


def test_only_changed_chunkers_reprocess_files(tmp_path, vector_store, sparse_encoder):
    config = DevragConfig()
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "main.py").write_text("def hello(): return 1")
    (repo / "README.md").write_text("# Heading\nBody")
    deps = vector_store, MetadataDB(str(tmp_path / "meta.db")), Dense(), sparse_encoder

    def refresh():
        code = CodeIndexer(*deps, config.code).index_repo(repo, incremental=True)
        docs = DocIndexer(*deps, config).index_repo_docs(repo, "repo")
        return code.files_indexed, docs.files_indexed

    assert refresh() == (1, 1)
    config.retrieval.top_k = 3
    assert refresh() == (0, 0)
    config.code.chunk_max_tokens = 128
    assert refresh() == (1, 0)
    config.documents.chunk_max_tokens = 128
    assert refresh() == (0, 1)
