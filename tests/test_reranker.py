import json
import ssl
from unittest.mock import MagicMock, patch

import httpx
import pytest
import respx

from devrag.config import DevragConfig
from devrag.retrieve.reranker import FusedReranker, RemoteReranker, Reranker, build_reranker
from devrag.types import SearchResult


@patch("devrag.retrieve.reranker.CrossEncoder")
def test_reranker_reorders_by_relevance(mock_ce_class):
    mock_model = MagicMock()
    mock_ce_class.return_value = mock_model
    mock_model.rank.return_value = [
        {"corpus_id": 2, "score": 9.5},
        {"corpus_id": 0, "score": 7.2},
        {"corpus_id": 1, "score": 1.1},
    ]
    reranker = Reranker(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2")
    candidates = [
        SearchResult(chunk_id="chunk_1", text="auth code", score=0.9, metadata={}),
        SearchResult(chunk_id="chunk_2", text="unrelated", score=0.8, metadata={}),
        SearchResult(chunk_id="chunk_3", text="login handler", score=0.7, metadata={}),
    ]
    results = reranker.rerank("how does authentication work", candidates, top_k=2)
    assert len(results) == 2
    assert results[0].chunk_id == "chunk_3"
    assert results[1].chunk_id == "chunk_1"
    assert results[0].score > results[1].score


@patch("devrag.retrieve.reranker.CrossEncoder")
def test_reranker_with_fewer_candidates_than_top_k(mock_ce_class):
    mock_model = MagicMock()
    mock_ce_class.return_value = mock_model
    mock_model.rank.return_value = [{"corpus_id": 0, "score": 5.0}]
    reranker = Reranker(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2")
    candidates = [SearchResult(chunk_id="c1", text="only one", score=1.0, metadata={})]
    results = reranker.rerank("query", candidates, top_k=5)
    assert len(results) == 1


@patch("devrag.retrieve.reranker.CrossEncoder")
def test_reranker_empty_candidates(mock_ce_class):
    reranker = Reranker(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2")
    results = reranker.rerank("query", [], top_k=5)
    assert results == []


@patch("devrag.retrieve.reranker.CrossEncoder")
def test_reranker_passes_max_length_to_model(mock_ce_class):
    Reranker(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2", max_length=256)
    assert mock_ce_class.call_args.kwargs["max_length"] == 256


@patch("devrag.retrieve.reranker.CrossEncoder")
def test_reranker_prefers_local_cache(mock_ce_class):
    Reranker(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2")
    assert mock_ce_class.call_count == 1
    assert mock_ce_class.call_args.kwargs.get("local_files_only") is True


@patch("devrag.retrieve.reranker.CrossEncoder")
def test_reranker_falls_back_to_online_when_not_cached(mock_ce_class):
    online_model = MagicMock()
    mock_ce_class.side_effect = [OSError("not cached"), online_model]
    reranker = Reranker(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2")
    assert mock_ce_class.call_count == 2
    assert mock_ce_class.call_args_list[0].kwargs.get("local_files_only") is True
    assert "local_files_only" not in mock_ce_class.call_args_list[1].kwargs
    assert reranker._model is online_model


@patch("devrag.retrieve.reranker.CrossEncoder")
def test_reranker_clear_error_when_uncached_and_offline(mock_ce_class):
    mock_ce_class.side_effect = [
        OSError("not cached"),
        RuntimeError("Cannot send a request, as the client has been closed."),
    ]
    with pytest.raises(RuntimeError, match="devrag download-models"):
        Reranker(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2")


RERANK_URL = "http://reranker.test:1234"


def _candidates(*names):
    return [SearchResult(chunk_id=n, text=f"text {n}", score=0.0, metadata={"n": n}) for n in names]


class _LocalStub:
    """Stands in for the cross-encoder model with a fixed ranking."""

    def __init__(self, order):
        self._order = order

    def rank(self, query, documents):
        return [(i, 10.0 - pos) for pos, i in enumerate(self._order)]


def _remote_scores(*scores):
    return httpx.Response(200, json={"results": [
        {"index": i, "relevance_score": s} for i, s in enumerate(scores)
    ]})


def _fused(order, clock=lambda: 0.0, **kwargs):
    return FusedReranker(_LocalStub(order), RemoteReranker(RERANK_URL, **kwargs), clock=clock)


@respx.mock
def test_fused_reranker_combines_both_rankings():
    respx.post(f"{RERANK_URL}/v1/rerank").mock(return_value=_remote_scores(0.1, 0.5, 3.0, -2.0))
    # local: a b c d; remote: c b a d
    results = _fused([0, 1, 2, 3]).rerank("q", _candidates("a", "b", "c", "d"), top_k=4)
    assert [r.chunk_id for r in results] == ["a", "c", "b", "d"]
    assert [round(r.score, 6) for r in results] == [0.032266, 0.032266, 0.032258, 0.03125]
    assert results[0].metadata == {"n": "a"}


@respx.mock
def test_fused_reranker_lets_the_remote_change_the_winner():
    respx.post(f"{RERANK_URL}/v1/rerank").mock(return_value=_remote_scores(-5.0, 9.0, 1.0))
    # local: a b c; remote: b c a
    results = _fused([0, 1, 2]).rerank("q", _candidates("a", "b", "c"), top_k=2)
    assert [r.chunk_id for r in results] == ["b", "a"]


@respx.mock
@pytest.mark.parametrize("model,expected", [
    ("", {"query": "q", "documents": ["text a"]}),
    ("gte", {"query": "q", "documents": ["text a"], "model": "gte"}),
])
def test_remote_reranker_sends_the_model_only_when_set(model, expected):
    route = respx.post(f"{RERANK_URL}/v1/rerank").mock(return_value=_remote_scores(1.0))
    RemoteReranker(RERANK_URL + "/", model=model).rank("q", ["text a"])
    assert json.loads(route.calls.last.request.content) == expected


@respx.mock
@pytest.mark.parametrize("reply", [
    httpx.ConnectError("refused"),
    httpx.ReadTimeout("slow"),
    httpx.Response(500, json={"results": [{"index": 0, "relevance_score": 1.0},
                                          {"index": 1, "relevance_score": 2.0}]}),
    httpx.Response(200, json={"error": "Unexpected endpoint or method."}),
    httpx.Response(200, text="not json"),
    httpx.Response(200, json=[]),
    httpx.Response(200, json={"results": [{"index": 1, "relevance_score": 1.0}]}),
    httpx.Response(200, json={"results": [{"index": 1, "relevance_score": 1.0}] * 2}),
    httpx.Response(200, json={"results": [{"index": 0, "relevance_score": 1.0},
                                          {"index": 7, "relevance_score": 2.0}]}),
    httpx.Response(200, text='{"results": [{"index": 0, "relevance_score": NaN},'
                             ' {"index": 1, "relevance_score": 2.0}]}'),
], ids=["refused", "timeout", "500", "error-body", "not-json", "list", "missing",
        "duplicate", "out-of-range", "nan"])
def test_fused_reranker_uses_the_local_ranking_when_the_remote_fails(reply):
    route = respx.post(f"{RERANK_URL}/v1/rerank")
    route.side_effect = [reply]
    results = _fused([0, 1]).rerank("q", _candidates("a", "b"), top_k=2)
    assert [(r.chunk_id, r.score) for r in results] == [("a", 10.0), ("b", 9.0)]


@respx.mock
def test_fused_reranker_skips_an_unreachable_remote_until_the_cooldown_ends():
    now = [100.0]
    route = respx.post(f"{RERANK_URL}/v1/rerank")
    route.side_effect = [httpx.ConnectTimeout("asleep"), _remote_scores(1.0, 9.0)]
    reranker = _fused([0, 1], clock=lambda: now[0])
    reranker.rerank("q", _candidates("a", "b"))
    now[0] = 159.0
    reranker.rerank("q", _candidates("a", "b"))
    assert route.call_count == 1
    now[0] = 160.0
    reranker.rerank("q", _candidates("a", "b"))
    assert route.call_count == 2


@respx.mock
def test_fused_reranker_retries_immediately_after_a_rejected_request():
    route = respx.post(f"{RERANK_URL}/v1/rerank")
    route.side_effect = [httpx.Response(400, text="too long"), _remote_scores(1.0, 9.0)]
    reranker = _fused([0, 1])
    reranker.rerank("q", _candidates("a", "b"))
    reranker.rerank("q", _candidates("a", "b"))
    assert route.call_count == 2


@respx.mock
def test_fused_reranker_does_not_call_the_remote_without_candidates():
    route = respx.post(f"{RERANK_URL}/v1/rerank").mock(return_value=_remote_scores())
    assert _fused([]).rerank("q", []) == []
    assert route.call_count == 0


@respx.mock
@patch("devrag.retrieve.reranker.CrossEncoder")
def test_configured_remote_url_is_used(mock_ce_class):
    mock_ce_class.return_value.rank.return_value = [
        {"corpus_id": 0, "score": 3.0}, {"corpus_id": 1, "score": 2.0},
        {"corpus_id": 2, "score": 1.0}]
    respx.post(f"{RERANK_URL}/v1/rerank").mock(return_value=_remote_scores(-5.0, 9.0, 1.0))
    config = DevragConfig()
    config.retrieval.remote_reranker_url = RERANK_URL
    results = build_reranker(config).rerank("q", _candidates("a", "b", "c"), top_k=1)
    assert results[0].chunk_id == "b"


@patch("devrag.retrieve.reranker.CrossEncoder")
def test_no_remote_by_default(mock_ce_class):
    mock_ce_class.return_value.rank.return_value = [{"corpus_id": 0, "score": 3.0}]
    with respx.mock:  # any HTTP request would raise
        results = build_reranker(DevragConfig()).rerank("q", _candidates("a"))
    assert [(r.chunk_id, r.score) for r in results] == [("a", 3.0)]


@patch("devrag.retrieve.reranker.CrossEncoder")
def test_remote_reranker_uses_the_configured_ca_bundle(mock_ce_class, tmp_path):
    bogus = tmp_path / "ca.pem"
    bogus.write_text("not a certificate")
    config = DevragConfig()
    config.network.ca_bundle = str(bogus)
    config.retrieval.remote_reranker_url = RERANK_URL
    with pytest.raises(ssl.SSLError):
        build_reranker(config)


@patch("devrag.retrieve.reranker.CrossEncoder")
def test_reranker_refuses_a_directory_shadowing_the_model_name(mock_ce_class, tmp_path, monkeypatch):
    (tmp_path / "cross-encoder" / "ms-marco-MiniLM-L-6-v2").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(RuntimeError, match="matches a path in the current directory"):
        Reranker(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2")
    assert mock_ce_class.call_count == 0


@patch("devrag.retrieve.reranker.CrossEncoder")
def test_reranker_loads_a_model_from_an_absolute_path(mock_ce_class, tmp_path):
    Reranker(model_name=str(tmp_path))
    assert mock_ce_class.call_args.args == (str(tmp_path),)
