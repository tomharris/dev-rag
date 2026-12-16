# Index correctness and retrieval implementation plan

[Architecture audit](../../architecture-audit.md) · [GitHub tracker](https://github.com/tomharris/dev-rag/issues/99)

**Goal** — Make incremental indexing recoverable, report freshness accurately and measure retrieval changes against reliable evaluation cases.

The audit of `84c632e` reproduced four failures with temporary SQLite and embedded Qdrant stores. Matching README headings collided across repos, removed issue comments remained searchable, empty code files retained stale functions and an embedding failure erased the previous document. Keep the existing Python application and shared ranking pipeline.

## Implementation order

Start tasks 1 and 2 together. Coordinate changes to DocIndexer and rebase the second change to land on the first. Tasks 8 and 11 can proceed independently. Prioritize tasks 1–6 for correctness. Tasks 7–11 extend coverage and improve maintainability. Task 12 is an experiment.

- [ ] #100 1. Scope document chunk IDs by repository and migrate existing indexes
- [ ] #101 2. Add recoverable per-source replacement and use it for documents
- [ ] #102 3. Remove stale GitHub issue comments on incremental sync (after [#101](https://github.com/tomharris/dev-rag/issues/101))
- [ ] #103 4. Distinguish empty code files from extraction failures and replace stale chunks (after [#101](https://github.com/tomharris/dev-rag/issues/101))
- [ ] #104 5. Report partial refreshes and retain the last successful repository commit (after [#103](https://github.com/tomharris/dev-rag/issues/103))
- [ ] #105 6. Reconcile PR and Jira chunks across source updates (after [#102](https://github.com/tomharris/dev-rag/issues/102))
- [ ] #106 7. Apply recoverable writes to Slite, Slack and session sync (after [#101](https://github.com/tomharris/dev-rag/issues/101))
- [ ] #107 8. Disambiguate GitHub repositories in expansion and deduplication
- [ ] #108 9. Detect incompatible embedding and chunking configurations (after [#100](https://github.com/tomharris/dev-rag/issues/100), [#103](https://github.com/tomharris/dev-rag/issues/103))
- [ ] #109 10. Centralize repository workflows and coordinate concurrent writers (after [#104](https://github.com/tomharris/dev-rag/issues/104))
- [ ] #110 11. Key evaluation results by case and support repo-qualified expectations
- [ ] #111 12. Benchmark candidate allocation across collections before changing ranking (after [#110](https://github.com/tomharris/dev-rag/issues/110))

## 1. Scope document chunk IDs by repository and migrate existing indexes

**Task 1** · High priority · Ready to start

Two repos with different README.md text under the same heading produced one point and one mapping. The unchanged hash prevented repair.

**Implementation**

Include the registered repo in IDs before hashing. Preserve standalone IDs. Force a one-time rebuild of affected repo docs even when file hashes match. Verify new points before retiring legacy ones.

**Relevant files** under the project root

- `devrag/ingest/doc_indexer.py`
- `devrag/stores/metadata_db.py`
- `devrag/ingest/migrations.py`

**Acceptance criteria**

- [ ] Index two matching README headings, edit one and delete the other. Verify independent retrieval and mappings.
- [ ] Upgrade a legacy collision fixture. Retry an interrupted migration and retain pending work for unavailable checkouts. Preserve standalone and code points.

## 2. Add recoverable per-source replacement and use it for documents

**Task 2** · High priority · Ready to start

An embedding failure after editing a README removed the last good document. Qdrant and SQLite can also disagree after an interrupted batch.

**Implementation**

Encode before mutating live data. Serialize writes by source. Persist a pending operation with collection-specific old and desired IDs and a way to reconstruct input. Wait for upserts, remove obsolete IDs, then commit mappings, hash and completion in one SQLite transaction. Resume pending operations before skipping unchanged files.

**Relevant files** under the project root

- `devrag/ingest/doc_indexer.py`
- `devrag/stores/qdrant_store.py`
- `devrag/stores/metadata_db.py`
- Create `devrag/ingest/replacement.py`

**Acceptance criteria**

- [ ] A failed embedding preserves the previous points and hash.
- [ ] Inject failures between batches, after obsolete deletion and before SQLite commit. Reopen stores and retry. Assert exact ID sets and no pending operation.
- [ ] Handle zero desired chunks and overlapping generations without deleting reused IDs. Document temporary mixed reads.

## 3. Remove stale GitHub issue comments on incremental sync

**Task 3** · High priority · Depends on [#101](https://github.com/tomharris/dev-rag/issues/101)

Syncing an issue with two comments and then one left two discussion points but only one comment mapping.

**Implementation**

Replace each issue as a complete set across issue_descriptions and issue_discussions. Fetch comments before changing mappings. Provide a scoped repair for previously orphaned points using full repo slug and issue number.

**Relevant files** under the project root

- `devrag/ingest/issue_indexer.py`
- `devrag/stores/metadata_db.py`
- `devrag/ingest/replacement.py`

**Acceptance criteria**

- [ ] Exercise two comments to one to zero and verify both collections against SQLite.
- [ ] Simulate fetch and second-collection failures. Retry without advancing the cursor past incomplete work.
- [ ] Repair an untracked stale comment without touching the same issue number in another repo.

## 4. Distinguish empty code files from extraction failures and replace stale chunks

**Task 4** · High priority · Depends on [#101](https://github.com/tomharris/dev-rag/issues/101)

Emptying a Python file left its old function searchable. Extraction currently returns an empty list for parser and read failures too.

**Implementation**

Introduce explicit extraction outcomes. Replace successfully empty files with zero chunks and record their hash. Preserve prior data on transient errors and define the treatment of excluded and oversized files. Use the shared writer for changed and removed files.

**Relevant files** under the project root

- `devrag/ingest/code_indexer.py`
- `devrag/ingest/replacement.py`

**Acceptance criteria**

- [ ] Empty a populated file. Its symbols and points disappear and the next incremental scan skips it.
- [ ] Simulate read, parser and embedding failures. Preserve previous mappings and hash, count failures and retry successfully.
- [ ] Cover deletion, same relative path in another repo and changes to size limits.

## 5. Report partial refreshes and retain the last successful repository commit

**Task 5** · High priority · Depends on [#103](https://github.com/tomharris/dev-rag/issues/103)

Code records the commit even when files fail, before enabled docs finish. Refresh counts callbacks as success regardless of file failures.

**Implementation**

Record last attempt separately from success. Aggregate code and enabled doc results at the repo boundary for direct indexing, refresh and reindex. Expose complete, partial and skipped states consistently.

**Relevant files** under the project root

- `devrag/ingest/refresh.py`
- `devrag/ingest/code_indexer.py`
- `devrag/stores/metadata_db.py`
- `devrag/retrieve/freshness.py`
- `devrag/cli.py`
- `devrag/mcp_server.py`

**Acceptance criteria**

- [ ] Fail docs after code succeeds and fail one code file. Neither run advances the successful commit. A clean retry does.
- [ ] CLI and MCP report failure counts, status and freshness agree, and later repos still run.
- [ ] Cover first run, disabled docs and missing directories.

## 6. Reconcile PR and Jira chunks across source updates

**Task 6** · High priority · Depends on [#102](https://github.com/tomharris/dev-rag/issues/102)

PR and Jira sync delete SQLite mappings before rebuilding. A smaller replacement can leave obsolete points searchable.

**Implementation**

Adapt the issue replacement pattern to PR files, review comments and Jira ticket chunks. Preserve adapter-specific cursor and lookback rules. Reconcile existing orphans by authoritative source identity.

**Relevant files** under the project root

- `devrag/ingest/pr_indexer.py`
- `devrag/ingest/jira_indexer.py`
- `devrag/ingest/replacement.py`

**Acceptance criteria**

- [ ] Remove a PR file and review comment and shrink a Jira ticket. Assert exact remaining IDs by collection.
- [ ] Fail midway and retry. Verify checkpoints and unrelated repos and Jira instances remain intact.
- [ ] Document and test a bounded repair run for legacy orphan points.

## 7. Apply recoverable writes to Slite, Slack and session sync

**Task 7** · Medium priority · Depends on [#101](https://github.com/tomharris/dev-rag/issues/101)

These adapters manage their own write ordering and checkpoints. A partial fetch must never be treated as a complete source inventory.

**Implementation**

Define replacement boundaries per page, session and complete Slack window or thread. Preserve cursor tie handling and historical chunks outside incremental windows. Migrate one adapter per reviewable change.

**Relevant files** under the project root

- `devrag/ingest/slite_indexer.py`
- `devrag/ingest/slack_indexer.py`
- `devrag/ingest/session_indexer.py`

**Acceptance criteria**

- [ ] Test shrinking a page and session, tied timestamps, partial fetches and overlapping Slack windows.
- [ ] Verify restart after a failed batch converges without duplicates, skipped work or deletion outside the fetched range.

## 8. Disambiguate GitHub repositories in expansion and deduplication

**Task 8** · Medium priority · Ready to start

Bare repo names can join history from different owners when path or PR number also matches.

**Implementation**

Use repo_full for GitHub identity and support explicit mapping from registered checkouts to slugs. Keep display names separate. Define fallback for legacy and ambiguous records.

**Relevant files** under the project root

- `devrag/ingest/migrations.py`
- `devrag/retrieve/expansion.py`
- `devrag/retrieve/hybrid_search.py`
- `devrag/config.py`

**Acceptance criteria**

- [ ] Use two owners with the same repo, path and PR number. Expansion returns only mapped history and dedupe treats both owners separately.
- [ ] Preserve unambiguous legacy lookups and document mapping configuration and migration.

## 9. Detect incompatible embedding and chunking configurations

**Task 9** · Medium priority · Depends on [#100](https://github.com/tomharris/dev-rag/issues/100), [#103](https://github.com/tomharris/dev-rag/issues/103)

A same-dimension model switch or a chunker change can silently reuse incompatible vectors because incremental skips check only source bytes.

**Implementation**

Persist a versioned manifest bound to the vector index. Validate model identity, dimensions, prefixes and sparse preprocessing in both entry points. Invalidate affected sources for chunker or ID changes. Provide a documented legacy index upgrade path.

**Relevant files** under the project root

- `devrag/config.py`
- `devrag/stores/qdrant_store.py`
- `devrag/stores/metadata_db.py`
- `devrag/ingest/code_indexer.py`
- `devrag/ingest/doc_indexer.py`

**Acceptance criteria**

- [ ] Detect same-dimension model switches and provide actionable rebuild guidance before incompatible reads or writes.
- [ ] Changing chunk sizes refreshes unchanged files. Ranking-only changes require no re-embedding.
- [ ] Test missing manifests, a switched store and interrupted upgrades.

## 10. Centralize repository workflows and coordinate concurrent writers

**Task 10** · Medium priority · Depends on [#104](https://github.com/tomharris/dev-rag/issues/104)

CLI and MCP duplicate refresh and removal logic, access private SQL connections and take different locks across entry points.

**Implementation**

Move repo operations behind a shared service with public metadata methods. Define lock ordering for reset, repo and source operations. Serialize SQLite writes or isolate transactions per connection. Preserve queued hook behavior.

**Relevant files** under the project root

- `devrag/cli.py`
- `devrag/mcp_server.py`
- `devrag/ingest/refresh.py`
- `devrag/utils/locks.py`
- `devrag/stores/metadata_db.py`

**Acceptance criteria**

- [ ] Exercise direct index, refresh, remove and reindex through both adapters with matching outcomes and no private SQL access.
- [ ] Race refresh with removal and a writer with reset using controlled barriers. Assert no deadlock, orphan points or lost registry updates.
- [ ] Preserve missing-directory behavior and queued hook coalescing.

## 11. Key evaluation results by case and support repo-qualified expectations

**Task 11** · Medium priority · Ready to start

The evaluation runner uses query text as a dictionary key. Identical questions with different filters overwrite each other and distort metrics.

**Implementation**

Carry a unique case ID through loading, execution, saved results, grouped metrics and comparison. Generate deterministic fallback IDs for existing datasets. Support repo-qualified paths while preserving existing bare expectations.

**Relevant files** under the project root

- `devrag/cli.py`
- `devrag/eval.py`
- `tests/test_eval.py`
- `tests/test_cli.py`

**Acceptance criteria**

- [ ] Run identical questions with different repo filters and one correct answer. Score one hit and one miss in aggregate and by group.
- [ ] Reject duplicate explicit IDs. Verify legacy datasets and saved comparisons still work.

## 12. Benchmark candidate allocation across collections before changing ranking

**Task 12** · Medium priority · Depends on [#110](https://github.com/tomharris/dev-rag/issues/110)

Collection-local fusion scores are merged and truncated before reranking. The effect on cross-source recall is unmeasured.

**Implementation**

Compare the current merge with reserving a small candidate quota per collection at the same total reranking budget. Freeze corpus, model, query cases and settings. Include code, docs and history intents.

**Relevant files** under the project root

- `devrag/retrieve/hybrid_search.py`
- `devrag/eval.py`
- `evals/`

**Acceptance criteria**

- [ ] Publish a reproducible command, sample counts, pre-rerank recall, final MRR and p95 latency by intent.
- [ ] Document tradeoffs and a ship or retain decision. Keep defaults unchanged unless results justify a separate change.

## Verification and rollout

- Add each regression test before changing behavior. Use real temporary SQLite and embedded Qdrant with deterministic encoders and stubbed clients. Run targeted tests followed by `.venv/bin/python -m pytest -q`.
- Before rollout, exercise interrupted multi-batch writes and concurrent readers against a disposable HTTP Qdrant instance. Verify that retries converge. Readers may see mixed versions during a write.
- Trial migrations on a copy of an existing index. Compare IDs and counts by source across both stores, verify search and chunk lookup, then rerun to prove idempotence. Keep unavailable sources pending.
- Back up both stores together while writers are paused. On migration failure, stop writers and retry pending operations or restore the matching pair with the prior application version. Avoid a global reset for a source-specific repair.
