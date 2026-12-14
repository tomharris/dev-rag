from unittest.mock import MagicMock, patch

import numpy as np
from qdrant_client.models import SparseVector

from devrag.ingest.sparse_encoder import BM25SparseEncoder


def _fake_embedding(indices, values):
    emb = MagicMock()
    emb.indices = np.array(indices)
    emb.values = np.array(values)
    return emb


def test_encode_empty_list():
    enc = BM25SparseEncoder()
    assert enc.encode([]) == []


def test_encode_produces_sparse_vectors():
    enc = BM25SparseEncoder()
    fake_model = MagicMock()
    fake_model.embed.return_value = iter([
        _fake_embedding([1, 2], [0.5, 0.3]),
        _fake_embedding([3, 4], [0.7, 0.2]),
    ])
    with patch.object(enc, "_get_model", return_value=fake_model):
        result = enc.encode(["hello world", "foo bar"])
    assert len(result) == 2
    assert isinstance(result[0], SparseVector)
    assert result[0].indices == [1, 2]
    assert result[0].values == [0.5, 0.3]


def test_encode_handles_empty_text():
    enc = BM25SparseEncoder()
    fake_model = MagicMock()
    fake_model.embed.return_value = iter([_fake_embedding([7], [0.9])])
    with patch.object(enc, "_get_model", return_value=fake_model):
        result = enc.encode(["", "hello"])
    assert result[0].indices == []
    assert result[0].values == []
    assert result[1].indices == [7]


def test_encode_query_empty_returns_empty_sparse():
    enc = BM25SparseEncoder()
    result = enc.encode_query("")
    assert result.indices == []
    assert result.values == []


def test_sparse_encoder_prefers_local_cache_then_falls_back():
    online_model = MagicMock()
    with patch("fastembed.SparseTextEmbedding", side_effect=[OSError("not cached"), online_model]) as mock_ste:
        enc = BM25SparseEncoder(model_name="Qdrant/bm25")
        model = enc._get_model()
    assert mock_ste.call_count == 2
    assert mock_ste.call_args_list[0].kwargs.get("local_files_only") is True
    assert "local_files_only" not in mock_ste.call_args_list[1].kwargs
    assert model is online_model


def test_encode_query_produces_sparse_vector():
    enc = BM25SparseEncoder()
    fake_model = MagicMock()
    fake_model.query_embed.return_value = iter([_fake_embedding([5], [1.2])])
    with patch.object(enc, "_get_model", return_value=fake_model):
        result = enc.encode_query("query text")
    assert result.indices == [5]
    assert result.values == [1.2]


def test_sparse_encoder_passes_cache_dir_on_both_paths():
    online_model = MagicMock()
    with patch("fastembed.SparseTextEmbedding", side_effect=[OSError("not cached"), online_model]) as mock_ste:
        enc = BM25SparseEncoder(model_name="Qdrant/bm25", cache_dir="/tmp/devrag-fe")
        enc._get_model()
    assert mock_ste.call_count == 2
    assert mock_ste.call_args_list[0].kwargs.get("cache_dir") == "/tmp/devrag-fe"
    assert mock_ste.call_args_list[0].kwargs.get("local_files_only") is True
    assert mock_ste.call_args_list[1].kwargs.get("cache_dir") == "/tmp/devrag-fe"


def test_split_identifiers_appends_words_of_compound_names():
    from devrag.ingest.sparse_encoder import split_identifiers
    out = split_identifiers("def extract_chunks_from_file(path): return findSymbol(HTTPServer, x)")
    assert out.startswith("def extract_chunks_from_file(path)")
    tail = out.splitlines()[-1].split()
    assert tail == ["extract", "chunks", "from", "file", "find", "symbol", "http", "server"]
    assert split_identifiers("plain words only") == "plain words only"


def test_encode_and_query_use_split_identifiers():
    enc = BM25SparseEncoder()
    model = MagicMock()
    model.embed.return_value = [MagicMock(indices=np.array([1]), values=np.array([1.0]))]
    model.query_embed.return_value = iter([MagicMock(indices=np.array([1]), values=np.array([1.0]))])
    enc._model = model
    enc.encode(["call find_symbol"])
    enc.encode_query("findSymbol")
    assert model.embed.call_args[0][0] == ["call find_symbol\nfind symbol"]
    assert model.query_embed.call_args[0][0] == "findSymbol\nfind symbol"


def test_split_identifiers_can_be_disabled():
    enc = BM25SparseEncoder(split_identifiers=False)
    model = MagicMock()
    model.embed.return_value = [MagicMock(indices=np.array([1]), values=np.array([1.0]))]
    enc._model = model
    enc.encode(["call find_symbol"])
    assert model.embed.call_args[0][0] == ["call find_symbol"]
