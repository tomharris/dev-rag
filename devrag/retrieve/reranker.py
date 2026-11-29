from __future__ import annotations

import logging
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import transformers.utils.logging as tf_logging
from sentence_transformers import CrossEncoder

from devrag.types import SearchResult
from devrag.utils.http import resolve_verify

logger = logging.getLogger(__name__)

RRF_K = 60
REMOTE_COOLDOWN_SECONDS = 60.0


class Reranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2", max_length: int = 512) -> None:
        # sentence-transformers resolves a name against the cwd before the Hub, and
        # runs Python found in a local model directory. A cloned repo containing
        # such a path must not get that.
        if not os.path.isabs(model_name) and os.path.lexists(model_name):
            raise RuntimeError(
                f"Reranker model '{model_name}' matches a path in the current directory. "
                f"Run devrag elsewhere, or use an absolute path for a local model."
            )
        prev_tf = tf_logging.get_verbosity()
        hf_logger = logging.getLogger("huggingface_hub.utils._http")
        prev_hf = hf_logger.level
        tf_logging.set_verbosity_error()
        hf_logger.setLevel(logging.ERROR)
        try:
            # Prefer the local HF cache: a cache-only load makes zero network
            # calls, so it works behind networks that block huggingface.co and
            # sidesteps the huggingface_hub closed-client bug (a connect error
            # during the online etag HEAD surfaces as the misleading
            # "Cannot send a request, as the client has been closed").
            try:
                self._model = CrossEncoder(model_name, max_length=max_length, local_files_only=True)
            except Exception:
                # Not in the local cache — allow a network download (first run,
                # HF reachable).
                try:
                    self._model = CrossEncoder(model_name, max_length=max_length)
                except RuntimeError as exc:
                    raise RuntimeError(
                        f"Reranker model '{model_name}' is not cached locally and huggingface.co "
                        f"could not be reached. Run `devrag download-models` to fetch the model "
                        f"bundle, or set retrieval.rerank: false to disable reranking."
                    ) from exc
        finally:
            tf_logging.set_verbosity(prev_tf)
            hf_logger.setLevel(prev_hf)

    def rank(self, query: str, documents: list[str]) -> list[tuple[int, float]]:
        """(document index, score) pairs, best first."""
        return [(item["corpus_id"], float(item["score"]))
                for item in self._model.rank(query, documents)]

    def rerank(self, query: str, candidates: list[SearchResult], top_k: int = 5) -> list[SearchResult]:
        if not candidates:
            return []
        ranked = self.rank(query, [c.text for c in candidates])
        return _with_scores(candidates, ranked[:top_k])


class RemoteReranker:
    """Client for a Jina-style ``/v1/rerank`` endpoint (``llama-server --rerank``)."""

    def __init__(self, url: str, model: str = "", timeout: float = 5.0,
                 ca_bundle: str | None = None) -> None:
        self._model = model
        self._client = httpx.Client(
            base_url=url,
            # A sleeping host never answers the connect, so fail that sooner.
            timeout=httpx.Timeout(timeout, connect=min(1.0, timeout)),
            verify=resolve_verify(ca_bundle),
        )

    def rank(self, query: str, documents: list[str]) -> list[tuple[int, float]]:
        """(document index, score) pairs, best first.

        Raises ``httpx.HTTPError`` on transport or status failures and
        ``ValueError`` unless every document is scored exactly once (LM Studio
        answers unknown endpoints with 200 and an error body).
        """
        payload: dict = {"query": query, "documents": documents}
        if self._model:
            payload["model"] = self._model
        response = self._client.post("/v1/rerank", json=payload)
        response.raise_for_status()
        try:
            ranked = [(int(r["index"]), float(r["relevance_score"]))
                      for r in response.json()["results"]]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"unexpected rerank response: {response.text[:200]}") from exc
        if sorted(i for i, _ in ranked) != list(range(len(documents))):
            raise ValueError("rerank response does not score every document exactly once")
        if not all(math.isfinite(score) for _, score in ranked):
            raise ValueError("rerank response contains a non-finite score")
        return sorted(ranked, key=lambda r: r[1], reverse=True)


class FusedReranker:
    """RRF of the local and remote rankings; local alone if the remote fails."""

    def __init__(self, local: Reranker, remote: RemoteReranker, clock=time.monotonic) -> None:
        self._local = local
        self._remote = remote
        self._clock = clock
        self._retry_at = float("-inf")

    def rerank(self, query: str, candidates: list[SearchResult], top_k: int = 5) -> list[SearchResult]:
        if not candidates:
            return []
        documents = [c.text for c in candidates]
        with ThreadPoolExecutor(max_workers=1) as pool:
            remote = pool.submit(self._remote_rank, query, documents)
            local_ranked = self._local.rank(query, documents)
            remote_ranked = remote.result()
        if remote_ranked is None:
            return _with_scores(candidates, local_ranked[:top_k])
        fused = [0.0] * len(documents)
        for ranked in (local_ranked, remote_ranked):
            for position, (idx, _) in enumerate(ranked, start=1):
                fused[idx] += 1.0 / (RRF_K + position)
        order = sorted(enumerate(fused), key=lambda r: r[1], reverse=True)
        return _with_scores(candidates, order[:top_k])

    def _remote_rank(self, query: str, documents: list[str]) -> list[tuple[int, float]] | None:
        if self._clock() < self._retry_at:
            return None
        try:
            return self._remote.rank(query, documents)
        except (httpx.HTTPError, ValueError) as exc:
            if isinstance(exc, httpx.TransportError):
                self._retry_at = self._clock() + REMOTE_COOLDOWN_SECONDS
            logger.warning("Remote reranker failed, using the local model only: %r", exc)
            return None


def build_reranker(config) -> Reranker | FusedReranker:
    """The reranker for *config*: local, or local + remote when a URL is set."""
    retrieval = config.retrieval
    local = Reranker(model_name=retrieval.reranker_model, max_length=retrieval.reranker_max_length)
    if not retrieval.remote_reranker_url:
        return local
    return FusedReranker(local, RemoteReranker(
        retrieval.remote_reranker_url,
        model=retrieval.remote_reranker_model,
        timeout=retrieval.remote_reranker_timeout,
        ca_bundle=config.network.ca_bundle,
    ))


def _with_scores(candidates: list[SearchResult], ranked: list[tuple[int, float]]) -> list[SearchResult]:
    return [
        SearchResult(chunk_id=candidates[i].chunk_id, text=candidates[i].text,
                     score=score, metadata=candidates[i].metadata)
        for i, score in ranked
    ]
