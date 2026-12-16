# DevRAG architecture audit

Reviewed commit `84c632e` on 2026-12-15.

**Keep the modular Python application. Fix index correctness first.** Search, evaluation and MCP already share a ranking pipeline. The biggest reliability problem is that each indexer independently decides what identifies a chunk, how to replace it in Qdrant, and when SQLite can record success. Four local experiments showed where these decisions disagree.

## What was verified

I used temporary SQLite and embedded Qdrant stores with deterministic stand-ins for dense and sparse encoding and a simulated GitHub client. These checks exercised real persistence and indexer code. They did not measure ranking quality, remote Qdrant latency or concurrent production traffic.

| Reproduction | Observed after the update | Required behavior |
| --- | --- | --- |
| Index two repos with different text under the same `# Setup` heading in `README.md` | Both reported success. Only one document point remained. The first repo had no chunk mapping. | Two independently retrievable documents |
| Sync an issue with two comments, then sync it with one | Qdrant retained two discussion points. SQLite tracked one comment and the description. | Exactly one discussion point |
| Replace a previously indexed Python function with an empty file and refresh | The run reported one empty file. The old function remained in Qdrant. | Zero results from the file |
| Edit an indexed README and make embedding raise an exception | The run reported one failure. The previous document had already been removed. | Previous version available and marked stale, with a retry pending |

## 1. Give each source a stable identity — high priority

[Document IDs](../devrag/ingest/doc_indexer.py#L74) use path, heading and ordinal. The repo is attached to the payload after chunking. [Qdrant](../devrag/stores/qdrant_store.py#L39) derives its point ID from the chunk ID alone, and [SQLite](../devrag/stores/metadata_db.py#L305) replaces the row with the same ID. An unchanged file hash can keep the overwritten repo from repairing itself on refresh.

Include the registered repo in the document ID before hashing, following [code chunk IDs](../devrag/ingest/code_indexer.py#L586). Preserve the standalone document namespace. Rebuild affected repo documents from disk even if their hashes match. Retire legacy repo document points and mappings after verifying replacements. A payload rewrite cannot recover overwritten text. Test updating and removing each repo independently, including an upgrade from old IDs.

For multiple GitHub organizations, retain the full slug as the canonical identity and explicitly map local repo names to it. [Expansion](../devrag/retrieve/expansion.py#L26) joins on bare repo and path, and [deduplication](../devrag/retrieve/hybrid_search.py#L26) groups PRs by bare repo and number. Two owners with a repo called `api` can therefore share unrelated history. Test these joins separately from the document fix.

## 2. Share one recoverable replacement operation — high priority

[Code](../devrag/ingest/code_indexer.py#L1343) and [docs](../devrag/ingest/doc_indexer.py#L258) delete old points before embedding. [Issues](../devrag/ingest/issue_indexer.py#L129), [PRs](../devrag/ingest/pr_indexer.py#L127) and [Jira](../devrag/ingest/jira_indexer.py#L152) drop SQLite mappings and upsert current points without removing obsolete vectors. [Qdrant writes](../devrag/stores/qdrant_store.py#L120) are batched, and these callers pass `wait=False`. The metadata can advance before the application has confirmed all writes.

Start with docs and issues as two contrasting cases. Keep fetching, chunking and cursor semantics in each adapter. Give one writer responsibility for the following sequence.

1. Fetch and encode all replacements before touching the existing version. Serialize concurrent replacements of the same source.
2. Persist a pending operation with the source key and old and desired IDs grouped by collection. Upsert and wait for completion, then delete only obsolete IDs in each collection.
3. Commit mappings, the file hash or item checkpoint, and completion of the pending operation in one SQLite transaction. Advance a batch cursor only after the covered items succeed.
4. Replay incomplete operations on restart. For existing orphans, compare Qdrant payloads against the authoritative source inventory. Old SQLite mappings alone cannot identify them.

This provides eventual repair. Readers can still see mixed versions during a multi-batch write. Use versioned points with a reader-visible active generation only if uninterrupted snapshot reads are required. Test failures after each batch, after deletion and before SQLite commit. A retry must converge to exactly the desired points and mappings.

## 3. Make freshness reflect completed work — high priority

[Extraction](../devrag/ingest/code_indexer.py#L664) returns an empty list for several outcomes, including unavailable parsers and read failures. [Indexing](../devrag/ingest/code_indexer.py#L1302) skips empty results and records the commit even after failures. [Refresh](../devrag/ingest/refresh.py#L81) ignores both indexers' statistics. The per-file warnings are useful, but a missing search result cannot carry a stale-file warning.

Distinguish successful extraction with zero chunks, intentional exclusion and failure. Replace with an empty set for a valid empty file. Preserve the previous version on transient failure. Track last attempt separately from last successful refresh and aggregate enabled code and docs stages before declaring success. Test a failed docs run after successful code indexing and verify that CLI, MCP and status agree on partial completion.

## 4. Version the index configuration — medium priority

[Incremental skipping](../devrag/ingest/code_indexer.py#L1285) checks file bytes. [Collection setup](../devrag/stores/qdrant_store.py#L85) accepts an existing collection by name. Switching to another embedding model of equal dimension can leave old and new vectors mixed without an obvious error.

Store a versioned manifest for each index. Check model identity, dimensions, task prefixes and sparse preprocessing at startup. Include chunker version and effective chunking options in per-source invalidation. Distinguish incompatible query encoders from changes that only require refreshing documents. Test a same-dimension model switch and a chunk-size change on unchanged files. Keep ranking-only options out of this fingerprint.

## 5. Consolidate application workflows — medium priority

[CLI](../devrag/cli.py#L327) and [MCP](../devrag/mcp_server.py#L385) duplicate refresh callbacks and issue SQL through `meta._conn`. Repo removal and [reindex](../devrag/cli.py#L889) also have independent paths around the usual repo lock. The MCP process shares a [SQLite connection](../devrag/stores/metadata_db.py#L18) with thread checks disabled. Concurrent operations could share a transaction boundary. This risk was identified by inspection.

Move repo operations and lock ownership into one application service. Expose public metadata queries and give each write transaction an isolated connection or serialize access. Coordinate full resets with writers. Keep Typer and FastMCP responsible for argument conversion, lifetime and formatting. Test a refresh racing a removal and verify the registry and both stores agree afterward.

## 6. Measure retrieval changes against trustworthy cases — medium priority

[Evaluation](../devrag/cli.py#L1020) keys results by query text. Two cases with identical wording and different scopes or filters reuse the last result in [metrics](../devrag/eval.py#L79). Use a unique case ID and support repo-qualified expected paths. Add two identical questions scoped to different repos and ensure one failed case scores as one miss.

[Hybrid search](../devrag/retrieve/hybrid_search.py#L255) sorts collection-local fusion scores together and truncates before reranking. A high rank within a small collection does not establish relevance across collections. Compare the existing merge with reserving a few candidates per collection at a fixed reranking budget. Record pre-rerank recall, final MRR and p95 latency by intent. Change the merge only if the measurements support it.

## Delivery order

Land the four regression cases with their respective fixes. Start with repo-scoped document IDs and migration, then implement replacement and freshness together. Apply the writer to the remaining adapters incrementally. Add manifest validation and consolidate workflow ownership before increasing write concurrency. Evaluation case identity can be fixed independently ahead of ranking experiments.
