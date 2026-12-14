from __future__ import annotations

import logging
import re

from qdrant_client.models import SparseVector

logger = logging.getLogger(__name__)

_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*[A-Za-z0-9]")
_COMPOUND = re.compile(r"[A-Za-z0-9]_[A-Za-z0-9]|[a-z0-9][A-Z]|[A-Z]{2}[a-z]")
_WORD = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+")


def split_identifiers(text: str) -> str:
    """Append the words inside snake_case / camelCase identifiers to *text*.

    FastEmbed's BM25 tokenizer keeps `\\w+` runs whole, so
    `extract_chunks_from_file` and `findSymbol` are single opaque terms: a query
    for "extract chunks" or "find symbol" could not match them on the sparse
    leg. Each distinct word is appended once, after the original text, so the
    whole identifier still matches exactly too.
    """
    words: list[str] = []
    seen: set[str] = set()
    for ident in _IDENTIFIER.findall(text):
        if not _COMPOUND.search(ident):
            continue
        for piece in ident.split("_"):
            for word in _WORD.findall(piece):
                word = word.lower()
                if len(word) > 1 and word not in seen:
                    seen.add(word)
                    words.append(word)
    return f"{text}\n{' '.join(words)}" if words else text


class BM25SparseEncoder:
    def __init__(self, model_name: str = "Qdrant/bm25", batch_size: int = 64, cache_dir: str | None = None,
                 split_identifiers: bool = True) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.cache_dir = cache_dir
        self.split_identifiers = split_identifiers
        self._model = None

    def _prepare(self, text: str) -> str:
        return split_identifiers(text) if self.split_identifiers else text

    def _get_model(self):
        if self._model is None:
            from fastembed import SparseTextEmbedding
            # Prefer the local cache so a network that blocks huggingface.co
            # (or the huggingface_hub closed-client bug on a metadata refresh)
            # can't break loading an already-downloaded model.
            try:
                self._model = SparseTextEmbedding(
                    model_name=self.model_name, cache_dir=self.cache_dir, local_files_only=True
                )
            except Exception:
                # Not cached — allow a network download (first run, HF reachable).
                try:
                    self._model = SparseTextEmbedding(model_name=self.model_name, cache_dir=self.cache_dir)
                except Exception as exc:
                    raise RuntimeError(
                        f"BM25 model '{self.model_name}' is not cached locally and could not be "
                        f"downloaded. Run `devrag download-models` to fetch the model bundle."
                    ) from exc
        return self._model

    def encode(self, texts: list[str]) -> list[SparseVector]:
        if not texts:
            return []

        results: list[SparseVector | None] = [None] * len(texts)
        non_empty_indices = [i for i, t in enumerate(texts) if t.strip()]
        if not non_empty_indices:
            return [SparseVector(indices=[], values=[])] * len(texts)

        non_empty_texts = [self._prepare(texts[i]) for i in non_empty_indices]
        model = self._get_model()
        embeddings = list(model.embed(non_empty_texts, batch_size=self.batch_size))

        for idx, emb in zip(non_empty_indices, embeddings):
            results[idx] = SparseVector(
                indices=emb.indices.tolist(),
                values=emb.values.tolist(),
            )
        for i in range(len(texts)):
            if results[i] is None:
                results[i] = SparseVector(indices=[], values=[])
        return results  # type: ignore[return-value]

    def encode_query(self, text: str) -> SparseVector:
        if not text.strip():
            return SparseVector(indices=[], values=[])
        model = self._get_model()
        emb = next(model.query_embed(self._prepare(text)))
        return SparseVector(indices=emb.indices.tolist(), values=emb.values.tolist())
