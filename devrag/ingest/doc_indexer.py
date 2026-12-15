from __future__ import annotations
import hashlib
import logging
import re
from pathlib import Path
from devrag.types import Chunk, DocIndexStats
from devrag.utils.git import relative_to_repo

logger = logging.getLogger(__name__)

CHARS_PER_TOKEN = 4
_REPO_DOC_ID_VERSION = 1
DOC_EXTENSIONS: dict[str, str] = {
    ".md": "markdown", ".mdx": "markdown", ".txt": "text",
    ".rst": "rst", ".html": "html", ".adoc": "asciidoc",
}


_FENCE = re.compile(r"^\s{0,3}(`{3,}|~{3,})")


def split_markdown(text: str) -> list[dict]:
    lines = text.split("\n")
    sections: list[dict] = []
    heading_stack: list[str] = []
    current_content: list[str] = []
    current_level = 0

    def flush_section():
        content = "\n".join(current_content).strip()
        if content:
            path = " > ".join(heading_stack) if heading_stack else "Document"
            sections.append({"section_path": path, "content": content, "level": current_level})

    # A `# comment` inside a fenced code block (shell, Python, YAML) is not a
    # heading. Splitting on it cut code samples in half and filed the second
    # half under a bogus section named after the comment.
    fence: str | None = None
    for line in lines:
        fence_match = _FENCE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            if fence is None:
                fence = marker
            elif marker[0] == fence[0] and len(marker) >= len(fence) and not line.strip()[len(marker):].strip():
                fence = None
            current_content.append(line)
            continue
        heading_match = None if fence else re.match(r"^(#{1,4})\s+(.+)$", line)
        if heading_match:
            flush_section()
            level = len(heading_match.group(1))
            title = heading_match.group(2).strip()
            while len(heading_stack) >= level:
                heading_stack.pop()
            heading_stack.append(title)
            current_level = level
            current_content = []
        else:
            current_content.append(line)
    flush_section()
    return sections


def _split_plain_text(text: str) -> list[dict]:
    paragraphs = re.split(r"\n\s*\n", text)
    sections = []
    for i, para in enumerate(paragraphs):
        para = para.strip()
        if para:
            sections.append({"section_path": f"Paragraph {i + 1}", "content": para, "level": 0})
    return sections


def _make_doc_chunk_id(file_path: str, section_path: str, index: int, repo: str = "") -> str:
    raw = f"doc:{file_path}:{section_path}:{index}"
    if repo:
        # NUL separates the namespace from paths and headings containing colons.
        raw = f"repo-doc\0{repo}\0{raw}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def chunk_document(text: str, file_path: str, max_tokens: int = 512, overlap_tokens: int = 50,
                   *, repo: str = "") -> list[Chunk]:
    ext = Path(file_path).suffix.lower()
    language = DOC_EXTENSIONS.get(ext, "text")
    if language == "markdown":
        sections = split_markdown(text)
    else:
        sections = _split_plain_text(text)
    if not sections:
        return []

    max_chars = max_tokens * CHARS_PER_TOKEN
    overlap_chars = overlap_tokens * CHARS_PER_TOKEN
    chunks: list[Chunk] = []
    chunk_index = 0

    for section in sections:
        content = section["content"]
        section_path = section["section_path"]
        meta = {"file_path": file_path, "language": language, "section_path": section_path,
                "chunk_type": "document",
                "entity_name": section_path.split(" > ")[-1] if " > " in section_path else section_path}

        if repo:
            meta["repo"] = repo

        if len(content) <= max_chars:
            chunks.append(Chunk(id=_make_doc_chunk_id(file_path, section_path, chunk_index, repo),
                                text=content, metadata=meta))
            chunk_index += 1
        else:
            paragraphs = content.split("\n\n")
            current_text = ""
            for para in paragraphs:
                # If a single paragraph exceeds max_chars, split it by words
                if len(para) > max_chars:
                    # Flush current accumulated text first
                    if current_text.strip():
                        chunks.append(Chunk(id=_make_doc_chunk_id(file_path, section_path, chunk_index, repo),
                                            text=current_text.strip(), metadata=meta.copy()))
                        chunk_index += 1
                        current_text = ""
                    # Split oversized paragraph by words
                    words = para.split(" ")
                    word_buf = ""
                    for word in words:
                        if len(word_buf) + len(word) + 1 > max_chars and word_buf:
                            chunks.append(Chunk(id=_make_doc_chunk_id(file_path, section_path, chunk_index, repo),
                                                text=word_buf.strip(), metadata=meta.copy()))
                            chunk_index += 1
                            word_buf = word_buf[-overlap_chars:] + " " + word if overlap_chars else word
                        else:
                            word_buf = word_buf + " " + word if word_buf else word
                    if word_buf.strip():
                        current_text = word_buf
                elif len(current_text) + len(para) + 2 > max_chars and current_text:
                    chunks.append(Chunk(id=_make_doc_chunk_id(file_path, section_path, chunk_index, repo),
                                        text=current_text.strip(), metadata=meta.copy()))
                    chunk_index += 1
                    current_text = current_text[-overlap_chars:] + "\n\n" + para if overlap_chars else para
                else:
                    current_text = current_text + "\n\n" + para if current_text else para
            if current_text.strip():
                chunks.append(Chunk(id=_make_doc_chunk_id(file_path, section_path, chunk_index, repo),
                                    text=current_text.strip(), metadata=meta.copy()))
                chunk_index += 1
    return chunks


class DocIndexer:
    def __init__(self, vector_store, metadata_db, embedder, sparse_encoder, config=None) -> None:
        from devrag.config import DevragConfig
        self.vector_store = vector_store
        self.metadata_db = metadata_db
        self.embedder = embedder
        self.sparse_encoder = sparse_encoder
        if config is None:
            config = DevragConfig()
        self.doc_config = config.documents

    def index_docs(self, docs_path: Path, glob_patterns: list[str] | None = None, incremental: bool = True) -> DocIndexStats:
        """Index a standalone directory of documents (repo-agnostic, glob-discovered)."""
        stats = DocIndexStats()
        self.metadata_db.ensure_doc_id_version()
        if glob_patterns is None:
            glob_patterns = self.doc_config.glob_patterns
        files: list[Path] = []
        for pattern in glob_patterns:
            files.extend(docs_path.glob(pattern))
        seen: set[Path] = set()
        unique_files: list[Path] = []
        for f in files:
            resolved = f.resolve()
            if resolved not in seen and resolved.suffix.lower() in DOC_EXTENSIONS:
                seen.add(resolved)
                unique_files.append(f)
        stats.files_scanned = len(unique_files)

        for file_path in unique_files:
            self._safe_index_doc_file(file_path, repo="", incremental=incremental, stats=stats)
        return stats

    def index_repo_docs(
        self,
        repo_path: Path,
        repo_name: str,
        incremental: bool = True,
        exclude_patterns: list[str] | None = None,
    ) -> DocIndexStats:
        """Index a code repo's docs into the ``documents`` collection, tagged with *repo_name*.

        Uses the same gitignore/.devragignore-aware discovery as ``CodeIndexer`` and
        applies the full per-repo lifecycle: incremental skip, repo-scoped removal of
        deleted docs, and a ``repo`` tag on every chunk. Doc rows share the
        ``(repo, file_path)`` namespace in MetadataDB with code rows; removal here is
        scoped to ``DOC_EXTENSIONS`` so it never touches the repo's code files.
        """
        from devrag.ingest.code_indexer import _DEFAULT_EXCLUDE
        from devrag.utils.git import discover_files

        stats = DocIndexStats()
        if not repo_path.is_dir():
            logger.warning("Skipping unavailable document checkout %s", repo_path)
            return stats
        self.metadata_db.ensure_doc_id_version()
        exclude = list(exclude_patterns or []) + _DEFAULT_EXCLUDE
        files = discover_files(repo_path, exclude_patterns=exclude)
        doc_files = [f for f in files if f.suffix.lower() in DOC_EXTENSIONS]
        stats.files_scanned = len(doc_files)

        current_paths = {relative_to_repo(f, repo_path) for f in doc_files}

        # Detect removed docs — scoped to this repo and to doc extensions only, so the
        # repo's code files (sharing the same repo namespace) are never deleted here.
        previously_indexed = set(self.metadata_db.get_indexed_files_for_repo(repo_name))
        removed = {
            p for p in previously_indexed if Path(p).suffix.lower() in DOC_EXTENSIONS
        } - current_paths
        # Pre-relative-path indexes need a verified rebuild too. Keep their
        # absolute rows until the corresponding replacements are readable.
        legacy_paths = {relative_to_repo(Path(p), repo_path) for p in removed if Path(p).is_absolute()}
        for file_path in doc_files:
            self._safe_index_doc_file(
                file_path, repo=repo_name, incremental=incremental, stats=stats, base_path=repo_path,
                legacy_path=bool(legacy_paths) and relative_to_repo(file_path, repo_path) in legacy_paths,
            )

        for removed_path in removed:
            if stats.files_failed and Path(removed_path).is_absolute():
                continue
            old_chunk_ids = self.metadata_db.get_chunks_for_file(removed_path, repo=repo_name)
            if old_chunk_ids:
                self.vector_store.delete("documents", old_chunk_ids)
            self.metadata_db.remove_file(removed_path, repo=repo_name)
            stats.files_removed += 1

        return stats

    def _safe_index_doc_file(self, file_path: Path, repo: str, incremental: bool,
                             stats: DocIndexStats, base_path: Path | None = None,
                             legacy_path: bool = False) -> None:
        """Index one doc file, isolating failures so one bad file can't abort the run.

        A single oversized/unembeddable file (e.g. an embed 400) is logged and
        counted in ``stats.files_failed`` rather than propagating — important for
        ``index refresh``, where an exception would skip every later repo. Because
        ``_index_doc_file`` persists the file hash only after a successful upsert,
        a failed file is retried (not silently skipped) on the next run.
        """
        try:
            self._index_doc_file(file_path, repo=repo, incremental=incremental, stats=stats,
                                 base_path=base_path, legacy_path=legacy_path)
        except Exception as exc:
            stats.files_failed += 1
            logger.warning("Failed to index doc %s: %s", file_path, exc)

    def _index_doc_file(self, file_path: Path, repo: str, incremental: bool,
                        stats: DocIndexStats, base_path: Path | None = None,
                        legacy_path: bool = False) -> None:
        """Index a single doc file into ``documents``, updating *stats* in place.

        Shared by ``index_docs`` (repo="") and ``index_repo_docs`` (repo=<name>).
        Repo docs store a repo-relative path, matching code chunks and GitHub's
        PR-diff paths; a standalone doc directory has no repo root to be relative
        to (*base_path* is None), so those keep an absolute path.
        """
        rel_path = relative_to_repo(file_path, base_path)
        content = file_path.read_bytes()
        content_hash = hashlib.sha256(content).hexdigest()
        version = _REPO_DOC_ID_VERSION if repo else 0
        state = self.metadata_db.get_doc_state(rel_path, repo)
        if incremental and state == (content_hash, version):
            stats.files_skipped += 1
            return

        old_ids = self.metadata_db.get_chunks_for_file(rel_path, repo=repo)
        migrating = legacy_path or (repo and state is not None and state[1] != version)
        chunks = chunk_document(
            text=content.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n"),
            file_path=rel_path, repo=repo, max_tokens=self.doc_config.chunk_max_tokens,
            overlap_tokens=self.doc_config.chunk_overlap_tokens,
        )
        ids = [c.id for c in chunks]
        if chunks:
            texts = [c.text for c in chunks]
            self.vector_store.upsert(
                collection="documents", ids=ids, embeddings=self.embedder.embed(texts),
                documents=texts, metadatas=[c.metadata for c in chunks],
                sparse_embeddings=self.sparse_encoder.encode(texts), wait=True,
            )
            if migrating:
                # Keep the old mapping and version until the replacement is readable.
                result = self.vector_store.get_by_ids("documents", ids)
                stored = dict(zip(result.ids, result.documents, strict=True))
                if stored != dict(zip(ids, texts, strict=True)) or any(
                    md.get("repo") != repo or md.get("file_path") != rel_path
                    for md in result.metadatas
                ):
                    raise RuntimeError("Could not verify migrated document chunks")

        obsolete = set(old_ids).difference(ids)
        if obsolete:
            self.vector_store.delete("documents", sorted(obsolete))
        self.metadata_db.replace_doc_metadata(rel_path, repo, content_hash, ids, version)
        stats.files_indexed += 1
        stats.chunks_created += len(chunks)
