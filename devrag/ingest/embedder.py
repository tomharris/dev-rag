from __future__ import annotations

import logging

import httpx

logger = logging.getLogger(__name__)

CHARS_PER_TOKEN = 4

# Task prefixes some embedding models are trained with. nomic-embed-text's model
# card says documents and queries *must* be prefixed; without them its query and
# document vectors land in different regions and retrieval quality drops.
# Changing this requires `devrag reindex --all`: stored vectors were embedded
# without the prefix, and mixing the two halves weakens every match.
_TASK_PREFIXES: dict[str, tuple[str, str]] = {
    "nomic-embed": ("search_document: ", "search_query: "),
}


def task_prefixes(model: str) -> tuple[str, str]:
    """Return (document_prefix, query_prefix) for *model*, or empty strings."""
    for key, prefixes in _TASK_PREFIXES.items():
        if key in model:
            return prefixes
    return "", ""


class OllamaEmbedder:
    def __init__(
        self,
        model: str = "nomic-embed-text",
        ollama_url: str = "http://localhost:11434",
        batch_size: int = 64,
        max_tokens: int = 8192,
        use_task_prefixes: bool = True,
    ) -> None:
        self.model = model
        self.ollama_url = ollama_url.rstrip("/")
        self.batch_size = batch_size
        self.max_chars = max_tokens * CHARS_PER_TOKEN
        self.document_prefix, self.query_prefix = (
            task_prefixes(model) if use_task_prefixes else ("", "")
        )

    def _truncate(self, text: str) -> str:
        if len(text) > self.max_chars:
            logger.warning(
                "Truncating text from %d to %d chars before embedding",
                len(text), self.max_chars,
            )
            return text[:self.max_chars]
        return text

    def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        response = httpx.post(
            f"{self.ollama_url}/api/embed",
            # truncate=True tells Ollama to clip each input to the model's
            # context window instead of returning a 400. Our char-based
            # _truncate is only a heuristic pre-trim (chars/token varies);
            # this is the authoritative, token-accurate safety net.
            json={"model": self.model, "input": batch, "truncate": True},
            timeout=120.0,
        )
        if not response.is_success:
            logger.error("Ollama embed failed (%s): %s", response.status_code, response.text)
            response.raise_for_status()
        return response.json()["embeddings"]

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed documents (chunks), with the model's document prefix if any."""
        if self.document_prefix:
            texts = [self.document_prefix + t if t.strip() else t for t in texts]
        return self._embed_raw(texts)

    def _embed_raw(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        # Filter out empty/whitespace-only texts, tracking their positions
        non_empty_indices = [i for i, t in enumerate(texts) if t.strip()]
        if len(non_empty_indices) < len(texts):
            empty_indices = [i for i in range(len(texts)) if i not in set(non_empty_indices)]
            logger.warning("Skipping empty texts at indices %s", empty_indices)

        if not non_empty_indices:
            logger.warning("All %d texts are empty; returning no embeddings", len(texts))
            return []

        non_empty_texts = [self._truncate(texts[i]) for i in non_empty_indices]

        all_embeddings: list[list[float]] = []
        for i in range(0, len(non_empty_texts), self.batch_size):
            batch = non_empty_texts[i : i + self.batch_size]
            all_embeddings.extend(self._embed_batch(batch))

        # Reconstruct full results with zero vectors for empty inputs
        if len(non_empty_indices) == len(texts):
            return all_embeddings

        dim = len(all_embeddings[0])
        result: list[list[float]] = [[] for _ in texts]
        for idx, emb in zip(non_empty_indices, all_embeddings):
            result[idx] = emb
        for i in range(len(texts)):
            if not result[i]:
                result[i] = [0.0] * dim
        return result

    def embed_query(self, text: str) -> list[float]:
        """Embed a single search query.

        Blank input is rejected rather than embedded. ``embed()`` deliberately
        substitutes a zero vector for a blank *chunk* — position must be kept so
        results line up with inputs, and one empty file shouldn't abort an index
        run. A blank *query* has no such excuse: a zero vector has undefined
        cosine similarity against every chunk, so it would return arbitrary
        results that look like genuine hits. Failing loudly is the safer
        contract for the one caller that can't tolerate silent nonsense.
        """
        if not text.strip():
            raise ValueError("embed_query() requires non-empty text")
        return self._embed_raw([self.query_prefix + text])[0]


class LlamaServerEmbedder(OllamaEmbedder):
    """llama.cpp's `llama-server --embedding`.

    Its vectors are not interchangeable with Ollama's for the same model: Ollama
    0.24 does not lowercase input for nomic-embed-text, so capitalised words
    tokenize differently. Switching provider requires re-embedding the index.
    """

    def __init__(self, model: str, server_url: str, **kwargs) -> None:
        super().__init__(model=model, **kwargs)
        self.server_url = server_url.rstrip("/")

    def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        response = self._post(batch)
        # llama-server has no truncate option; one oversized input fails the batch.
        if response.status_code == 400 and "exceed_context_size_error" in response.text:
            response = self._post(self._clip(batch))
        if not response.is_success:
            logger.error("llama-server embed failed (%s): %s", response.status_code, response.text)
            response.raise_for_status()
        data = sorted(response.json()["data"], key=lambda d: d["index"])
        if len(data) != len(batch):
            raise ValueError(f"llama-server returned {len(data)} embeddings for {len(batch)} inputs")
        return [d["embedding"] for d in data]

    def _post(self, inputs: list) -> httpx.Response:
        return httpx.post(
            f"{self.server_url}/v1/embeddings",
            json={"model": self.model, "input": inputs},
            timeout=120.0,
        )

    def _clip(self, batch: list[str]) -> list[str | list[int]]:
        """Replace inputs over the context with token ids, keeping the closing token."""
        props = httpx.get(f"{self.server_url}/props", timeout=30.0)
        props.raise_for_status()
        n_ctx = props.json()["default_generation_settings"]["n_ctx"]
        clipped: list[str | list[int]] = []
        for text in batch:
            response = httpx.post(
                f"{self.server_url}/tokenize",
                json={"content": text, "add_special": True},
                timeout=30.0,
            )
            response.raise_for_status()
            tokens = response.json()["tokens"]
            clipped.append(text if len(tokens) <= n_ctx else [*tokens[:n_ctx - 1], tokens[-1]])
        return clipped


def build_embedder(config) -> OllamaEmbedder:
    """Build the embedder selected by `embedding.provider`."""
    cfg = config.embedding
    options = {
        "batch_size": cfg.batch_size,
        "max_tokens": cfg.max_tokens,
        "use_task_prefixes": cfg.task_prefixes,
    }
    if cfg.provider == "ollama":
        return OllamaEmbedder(model=cfg.model, ollama_url=cfg.ollama_url, **options)
    if cfg.provider == "llama-server":
        return LlamaServerEmbedder(model=cfg.model, server_url=cfg.llama_server_url, **options)
    raise ValueError(
        f"Unknown embedding.provider {cfg.provider!r}; use 'ollama' or 'llama-server'")
