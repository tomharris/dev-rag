import json

import httpx
import pytest
import respx

from devrag.config import DevragConfig
from devrag.ingest.embedder import OllamaEmbedder, build_embedder


@respx.mock
def test_embed_single_text():
    respx.post("http://localhost:11434/api/embed").respond(json={
        "model": "nomic-embed-text",
        "embeddings": [[0.1, 0.2, 0.3]],
    })
    embedder = OllamaEmbedder(model="nomic-embed-text", ollama_url="http://localhost:11434")
    result = embedder.embed(["hello world"])
    assert len(result) == 1
    assert result[0] == [0.1, 0.2, 0.3]


@respx.mock
def test_embed_batch():
    respx.post("http://localhost:11434/api/embed").respond(json={
        "model": "nomic-embed-text",
        "embeddings": [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]],
    })
    embedder = OllamaEmbedder(model="nomic-embed-text", ollama_url="http://localhost:11434")
    result = embedder.embed(["a", "b", "c"])
    assert len(result) == 3


@respx.mock
def test_embed_large_batch_splits_requests():
    call_count = 0

    def handler(request):
        nonlocal call_count
        call_count += 1
        data = request.content.decode()
        import json
        body = json.loads(data)
        n = len(body["input"])
        return httpx.Response(200, json={
            "model": "nomic-embed-text",
            "embeddings": [[0.1, 0.2]] * n,
        })

    respx.post("http://localhost:11434/api/embed").mock(side_effect=handler)
    embedder = OllamaEmbedder(
        model="nomic-embed-text",
        ollama_url="http://localhost:11434",
        batch_size=2,
    )
    result = embedder.embed(["a", "b", "c", "d", "e"])
    assert len(result) == 5
    assert call_count == 3


@respx.mock
def test_embed_requests_server_side_truncation():
    """Each /api/embed request asks Ollama to truncate oversized inputs.

    Without truncate=True, Ollama returns a 400 ("input length exceeds the
    context length") when a chunk overflows the model context — which would
    otherwise abort the whole indexing run.
    """
    captured = {}

    def handler(request):
        import json
        captured["body"] = json.loads(request.content.decode())
        return httpx.Response(200, json={"model": "nomic-embed-text", "embeddings": [[0.1]]})

    respx.post("http://localhost:11434/api/embed").mock(side_effect=handler)
    embedder = OllamaEmbedder(model="nomic-embed-text", ollama_url="http://localhost:11434")
    embedder.embed(["some text"])
    assert captured["body"]["truncate"] is True


@respx.mock
def test_embed_query():
    respx.post("http://localhost:11434/api/embed").respond(json={
        "model": "nomic-embed-text",
        "embeddings": [[0.1, 0.2, 0.3]],
    })
    embedder = OllamaEmbedder(model="nomic-embed-text", ollama_url="http://localhost:11434")
    result = embedder.embed_query("search query")
    assert result == [0.1, 0.2, 0.3]


@respx.mock
def test_embed_empty_list():
    embedder = OllamaEmbedder(model="nomic-embed-text", ollama_url="http://localhost:11434")
    result = embedder.embed([])
    assert result == []


@respx.mock
def test_embed_filters_empty_texts():
    """Empty/whitespace texts get zero vectors without hitting the API."""
    respx.post("http://localhost:11434/api/embed").respond(json={
        "model": "nomic-embed-text",
        "embeddings": [[0.1, 0.2, 0.3]],
    })
    embedder = OllamaEmbedder(model="nomic-embed-text", ollama_url="http://localhost:11434")
    result = embedder.embed(["", "hello", "   "])
    assert len(result) == 3
    assert result[1] == [0.1, 0.2, 0.3]
    assert result[0] == [0.0, 0.0, 0.0]
    assert result[2] == [0.0, 0.0, 0.0]


@respx.mock
def test_embed_all_empty_texts():
    """All-empty input returns empty list without calling API."""
    embedder = OllamaEmbedder(model="nomic-embed-text", ollama_url="http://localhost:11434")
    result = embedder.embed(["", "  ", "\n"])
    assert result == []


@respx.mock
def test_embed_error_logs_response_body():
    """Non-2xx responses log the body before raising."""
    respx.post("http://localhost:11434/api/embed").respond(
        status_code=400,
        json={"error": "empty input"},
    )
    embedder = OllamaEmbedder(model="nomic-embed-text", ollama_url="http://localhost:11434")
    with pytest.raises(httpx.HTTPStatusError):
        embedder.embed(["valid text"])


def test_embed_query_rejects_empty_text():
    # embed() returns [] when every input is blank, so the [0] subscript used to
    # raise a bare IndexError with no hint about the cause.
    embedder = OllamaEmbedder(model="nomic-embed-text", ollama_url="http://localhost:11434")
    with pytest.raises(ValueError, match="non-empty"):
        embedder.embed_query("")


def test_embed_query_rejects_whitespace_only_text():
    embedder = OllamaEmbedder(model="nomic-embed-text", ollama_url="http://localhost:11434")
    with pytest.raises(ValueError, match="non-empty"):
        embedder.embed_query("   \n\t ")


@respx.mock
def test_embed_query_rejects_blank_without_calling_ollama():
    route = respx.post("http://localhost:11434/api/embed").respond(json={"embeddings": [[0.1]]})
    embedder = OllamaEmbedder(model="nomic-embed-text", ollama_url="http://localhost:11434")
    with pytest.raises(ValueError):
        embedder.embed_query("  ")
    assert route.call_count == 0  # rejected before any network round-trip


def _capture_inputs():
    sent: list[list[str]] = []

    def handler(request):
        import json
        body = json.loads(request.content.decode())
        sent.append(body["input"])
        return httpx.Response(200, json={"embeddings": [[0.1]] * len(body["input"])})

    respx.post("http://localhost:11434/api/embed").mock(side_effect=handler)
    return sent


@respx.mock
def test_nomic_documents_and_queries_get_task_prefixes():
    """nomic-embed-text requires search_document:/search_query: prefixes."""
    sent = _capture_inputs()
    embedder = OllamaEmbedder(model="nomic-embed-text:latest")
    embedder.embed(["def route(q): ...", "   "])
    embedder.embed_query("how are queries routed")
    assert sent[0] == ["search_document: def route(q): ..."]  # blank input stays skipped
    assert sent[1] == ["search_query: how are queries routed"]


@respx.mock
def test_task_prefixes_off_or_unknown_model_sends_text_unchanged():
    sent = _capture_inputs()
    OllamaEmbedder(model="nomic-embed-text", use_task_prefixes=False).embed_query("q")
    OllamaEmbedder(model="mxbai-embed-large").embed(["doc"])
    assert sent == [["q"], ["doc"]]


LLAMA = "http://gpu:8082"


def _fake_llama_server(n_ctx=2048):
    """Stand-in for llama-server: one token per word plus CLS (101) and SEP (102)."""
    sent = []

    def tokens(text):
        return [101, *range(1000, 1000 + len(text.split())), 102]

    def embeddings(request):
        inputs = json.loads(request.content)["input"]
        sent.append(inputs)
        if any(len(tokens(i) if isinstance(i, str) else i) > n_ctx for i in inputs):
            return httpx.Response(400, json={"error": {"type": "exceed_context_size_error"}})
        # Reverse order: callers must honour `index`.
        data = [{"index": i, "embedding": [float(i), 1.0]} for i in range(len(inputs))]
        return httpx.Response(200, json={"data": data[::-1]})

    respx.post(f"{LLAMA}/v1/embeddings").mock(side_effect=embeddings)
    respx.get(f"{LLAMA}/props").respond(
        json={"default_generation_settings": {"n_ctx": n_ctx}})
    respx.post(f"{LLAMA}/tokenize").mock(side_effect=lambda r: httpx.Response(
        200, json={"tokens": tokens(json.loads(r.content)["content"])}))
    return sent


def _llama_embedder():
    config = DevragConfig()
    config.embedding.provider = "llama-server"
    config.embedding.llama_server_url = LLAMA + "/"
    return build_embedder(config)


@respx.mock
def test_llama_server_returns_embeddings_in_input_order():
    sent = _fake_llama_server()
    assert _llama_embedder().embed(["a", " ", "b"]) == [[0.0, 1.0], [0.0, 0.0], [1.0, 1.0]]
    assert sent == [["search_document: a", "search_document: b"]]


@respx.mock
def test_llama_server_clips_only_inputs_over_the_context():
    sent = _fake_llama_server(n_ctx=5)
    assert len(_llama_embedder().embed(["short", "a b c d e f"])) == 2
    assert sent[-1] == ["search_document: short", [101, 1000, 1001, 1002, 102]]


@respx.mock
def test_llama_server_error_is_raised():
    respx.post(f"{LLAMA}/v1/embeddings").respond(503, json={"error": {"message": "Loading model"}})
    with pytest.raises(httpx.HTTPStatusError, match="503"):
        _llama_embedder().embed_query("q")


@respx.mock
def test_llama_server_rejects_response_missing_an_embedding():
    respx.post(f"{LLAMA}/v1/embeddings").respond(
        json={"data": [{"index": 0, "embedding": [0.1]}]})
    with pytest.raises(ValueError, match="1 embeddings for 2 inputs"):
        _llama_embedder().embed(["a", "b"])


def test_unknown_embedding_provider_is_rejected():
    config = DevragConfig()
    config.embedding.provider = "llama"
    with pytest.raises(ValueError, match="Unknown embedding.provider 'llama'"):
        build_embedder(config)
