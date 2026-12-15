# Retrieval eval sets

Ground truth for `devrag eval run <file> --output <results>`.

## Why this exists

Stage 0 of the graph-search investigation. The published evidence on graph
retrieval is consistent about *where* it helps — roughly +10 points on
multi-hop and architectural questions, and a wash on single-hop lookups — so
the only way to decide whether DevRAG should grow a graph layer is to know
which of those two shapes it is currently failing at. That needs a labeled
baseline. Before this, `devrag eval` had nothing to run.

## Case format

One JSON object per line:

| field | meaning |
|---|---|
| `query` | the query text, phrased the way a user would actually type it |
| `expected_files` | repo-relative paths a correct answer must surface |
| `expected_prs` | PR numbers a correct answer must surface |
| `hop_type` | `single` (answer lives in one file) or `multi` (needs 2+ files connected) |
| `filters` | metadata filters passed through to search, as `devrag search --repo` would |
| `note` | free text; not used by the harness |

Paths are written **repo-relative** even though `code_indexer` currently stores
absolute paths. `devrag/eval.py:match_expected_file` matches on whole path
segments in either direction, so these cases keep working both today and after
paths are normalized in the index.

## devrag.jsonl

40 cases against this repo, 20 `single` and 20 `multi`, each filtered to
`repo: dev-rag`. The filter is deliberate: it holds index composition constant
so a score change is attributable to ranking rather than to which other repos
happen to be indexed that week. Measuring cross-repo noise is a separate
experiment — drop the filters to run it.

One case ("what do I need to change to add a new language…") is kept in its
natural phrasing even though the router's `change to` pattern sends it to PR
collections only. It is a routing failure, not a ranking one, and the
`classification` field in the results file is what distinguishes the two.

## Running

Query sets are committed; run outputs go to `evals/runs/`, which is gitignored
(they embed absolute local paths).

```bash
devrag eval run evals/devrag.jsonl --output evals/runs/baseline.jsonl
devrag eval compare evals/runs/baseline.jsonl evals/runs/after-change.jsonl
```

Reranking, `top_k` and `final_k` come from config, so record what they were
when comparing runs. The active-repo boost is **off** by default here
(`--prefer-repo` enables it) because it depends on the cwd and would make runs
non-reproducible.

## Baseline — 2026-09-05

`devrag/` reindexed (939 code + 431 doc chunks), reranking on, `top_k: 20`,
`final_k: 5`, `max_per_source: 2`, repo boost off.

```
Precision@5: 0.270   Recall@5: 0.581   MRR: 0.456

By hop_type:
  multi   n=20  P@5=0.330  R@5=0.512  MRR=0.471
  single  n=20  P@5=0.210  R@5=0.650  MRR=0.442
```

Precision is capped by construction: with a single-file expectation and
`max_per_source: 2`, P@5 cannot exceed 0.4. Track recall and MRR.

**Multi-hop and single-hop score about the same (MRR 0.471 vs 0.442).** That is
the opposite of the profile that justifies a graph layer — the literature's case
for graphs rests on multi-hop being the weak half. On this evidence the current
ranking is not failing specifically at multi-hop, so the Stage 3 graph work has
no measured deficit to close yet.

What is failing is **routing**, not ranking. Mean MRR by intent label:

| intent | n | MRR |
|---|---|---|
| slack | 4 | 0.750 |
| code | 15 | 0.633 |
| unrouted | 12 | 0.396 |
| doc | 1 | 0.333 |
| usage | 3 | 0.222 |
| issue / jira / slite / pr | 5 | 0.000 |

Five of the thirteen zero-MRR queries never had a chance, because the router
sent them somewhere the answer could not be:

1. **`\bfiled?\b` in `_ISSUE_PATTERNS` matches the word "file".** "how does
   incremental indexing decide to skip a file" and "how are per-file failures
   isolated…" both route to issue collections only and return **zero results**.
   "file" is among the most common words in a code question.
2. **The `slite` intent routes to `slite_pages` + `documents` with no code**,
   unlike the `slack` and `jira` intents which were deliberately widened to
   include `code_chunks`. "how is a Slite page fetched as markdown" cannot reach
   `slite_client.py`.
3. **The `pr` intent routes to PR collections only**, with no code fallback —
   "what do I need to change to add a new language" matches on `change to`.
4. **`unrouted` (12 of 40 cases) fans out to all 11 collections** and scores
   0.396, well under the 0.633 of queries that reach `code_chunks` directly.

The `usage` intent — "where is X defined / used", exactly the shape an
AST call graph would serve — scores 0.222 over 3 cases. That is the one signal
pointing toward Stage 3, but 3 cases is too thin to act on; widen that slice
before drawing a conclusion.

Reranking is **~87% of query latency** (850ms of 976ms on a warm run,
`query_metrics`), which is the cost baseline any added retrieval stage has to
be measured against.

## After the router fixes — 2026-09-05

Same index, same config; only `query_router.py` changed.

```
              baseline   router-fix
Precision@5      0.270      0.305
Recall@5         0.581      0.644
MRR              0.456      0.521

multi   MRR      0.471      0.588    R@5  0.512 -> 0.613
single  MRR      0.442      0.454    R@5  0.650 -> 0.675
```

Exactly four queries moved, all of them previously-broken ones, and nothing
regressed. **Queries returning zero results: 4 → 0.**

| query | baseline → fix | MRR |
|---|---|---|
| "what do I need to change to add a new language…" | `pr` → `pr`+code | 0.00 → 1.00 |
| "how are per-file failures isolated…" | `issue` → `unrouted` | 0.00 → 1.00 |
| "how does incremental indexing decide to skip a file" | `issue` → `code` | 0.00 → 0.33 |
| "how is a Slite page fetched as markdown" | `slite` → `slite`+code | 0.00 → 0.25 |

The multi-hop gain (+0.117 MRR) is larger than the single-hop one (+0.012), but
it is **not** evidence about multi-hop reasoning: three of the four repaired
queries happen to be tagged `multi`. It is a routing repair showing up in a
20-case bucket, not a retrieval-quality change.

### Still open

- **`unrouted` is now the largest bucket** (13 of 40) at MRR 0.442, against
  0.615 for queries that reach `code_chunks` directly. Fanning out to all 11
  collections shares one `top_k: 20` candidate pool across all of them, so code
  competes with Slack and session noise. This is a *ranking* question, not a
  routing one — the honest fix is a per-collection candidate budget or a larger
  `top_k` on the fan-out path, and it needs its own measurement.
- **`usage` remains the weakest real intent** (MRR 0.222, n=3) — "where is X
  defined / used" is exactly the shape an AST call graph serves, and it is the
  one signal still pointing at Stage 3. Widen that slice before acting on it.
- `_DOC_PATTERNS` matches bare `\bprocess\b`, `\bstandard\b` and
  `\bconvention\b`, which are ordinary code words. It is not a zero-result bug
  (the doc intent includes code), so it was left alone.

## After path normalization (Stage 1) — 2026-09-06

```
              router-fix   stage1
Precision@5        0.305    0.295
Recall@5           0.644    0.625
MRR                0.521    0.492
```

**This is corpus drift, not a regression from the change.** Path normalization
cannot affect ranking: a chunk's embedded text is `# In class X` + doc comment +
raw code, and contains no path (verified against the live index). What moved is
the corpus. The router-fix run scored a 939-chunk index built *before* Stage 0's
own new code existed; the stage1 run scores a 968-chunk index that includes
`metrics.py`, `migrations.py`, the new tests, and the edits to `query_router.py`,
`config.py` and `git.py`. Six queries moved — three down, three up — and every
file that entered a top-5 is one this session created or edited.

**Methodological caveat: this eval set indexes the repo it measures.** Editing
dev-rag moves the baseline under you. Two runs are only comparable if the index
was built from the same commit. When comparing a retrieval change, reindex once
and run both configurations against that same index — don't compare across a
reindex that pulled in new source.

What Stage 1 actually delivers is not a score:

- **PR-to-code join: 0/760 → 612/760** chunks on the live index (the remaining
  148 are files deleted or renamed since those PRs — correctly unjoinable).
- `search --file-path internal/ingest/roster.go` now returns the code *and* the
  three PRs that touched it, from one filter.
- PR/issue chunks can finally receive the active-repo boost, which compares
  against `infer_repo()`'s bare name.

## Related-chunk expansion (Stage 2) — 2026-09-06

Four configurations, one fixed index (968 dev-rag code chunks + 1249 PR chunks
from 71 synced PRs), reranking on. `devrag.jsonl` is 40 code questions;
`devrag-join.jsonl` is 16 "why did X change" questions keyed on `expected_prs`.

|                         | code P@5 | code R@5 | code MRR | join P@5 | join R@5 | join MRR |
|-------------------------|---------:|---------:|---------:|---------:|---------:|---------:|
| off (baseline)          |    0.315 |    0.669 |    0.524 |    0.288 |    0.688 |    0.688 |
| on, 5/2/10              |    0.340 |    0.665 |    0.542 |    0.338 |    0.875 |    0.740 |
| on, tightened 3/1/3     |    0.325 |    0.660 |    0.518 |    0.300 |    0.750 |    0.703 |
| on, gated to routed     |    0.315 |    0.669 |    0.524 |    0.300 |    0.688 |    0.688 |
| **on, re-seated (ship)**|**0.395** |**0.544** |**0.457** |**0.338** |**0.953** |**0.776** |

**No configuration won both sets, so expansion ships off by default** with a
per-query `--expand` opt-in. What each row taught:

- **Tightening the budget was worse on both axes.** Fewer, shallower expansions
  gave back most of the join win without protecting the code set. Rejected.
- **Gating expansion to the collections the router already chose was inert** —
  byte-identical to the baseline. The three join queries it was supposed to help
  are worded around Slack, so the router labels them `slack` and routes away
  from PR collections entirely. The router's intent labels do not track which
  queries want history, so they cannot govern expansion. Rejected.
- **Re-seating** (an expanded chunk is placed under the result that pulled it in,
  after ranking, and dropped if that anchor didn't survive) is the shipped rule.
  It fixes a real failure the unrestricted version had: for "how does the Jira
  client authenticate" the reranker put two historical diffs of
  `jira_client.py` *above* the implementation — the query asked what the code
  does and got what it used to do.

### Read the code-set numbers carefully

The apparent gain in the 5/2/10 row is largely a **metric artifact**: 8 of its 21
expansion-added results are PR *diff* chunks whose `file_path` matches an
`expected_files` entry, so `compute_metrics` credits them as if the code had been
found. Per query the same row is 1 improved / 5 regressed. Precision rising while
recall falls (0.395 vs 0.544 in the shipped row) is the same effect: expanded
chunks match the expected file but consume `final_k` slots that other expected
files needed.

The join set has no such artifact — its hits are `expected_prs`, which only a PR
chunk can satisfy — and there the result is unambiguous: **R@5 0.688 → 0.953,
MRR 0.688 → 0.776, and no query regressed.**

### What this means for the graph question

This is the file-path edge, the only edge the corpus actually has (issue and Jira
chunks carry no `file_path`). One hop over it is a decisive win on history
questions and a real cost on "how does this work" questions, and the cost is
slot competition, not bad retrieval. A richer graph would face the same
constraint: the binding limit is `final_k`, not the edges.

### Budgeting slots by query shape (the follow-up)

The Stage 2 conclusion was that the cost is *slot competition, not bad
retrieval*. That predicts a fix: spend slots on history only when the query asks
about history. Tested, same fixed index:

|                          | code P@5 | code R@5 | code MRR | join P@5 | join R@5 | join MRR |
|--------------------------|---------:|---------:|---------:|---------:|---------:|---------:|
| off                      |    0.315 |    0.669 |    0.524 |    0.288 |    0.688 |    0.688 |
| always (re-seated)       |    0.395 |    0.544 |    0.457 |    0.338 |    0.953 |    0.776 |
| **auto (shipped)**       |**0.315** |**0.669** |**0.524** |**0.338** |**0.953** |**0.776** |

**The trade-off dissolves.** `auto` is identical to `off` on the code set and
identical to `always` on the history set — the full win, at zero cost.

The signal is `QueryRouter.wants_history()`: `_PR_PATTERNS` plus a bare
`\bwhy\b`, checked **order-independently**. That last part is the whole trick.
`classify()` is first-match-wins, so "why did we throttle Slack web API calls"
is labelled `slack` and never reaches the `pr` rule — which is exactly why
gating on routed collections was inert. A separate, unordered test sees it.

Scoring the rule against the two sets: **16/16** history questions, **1/40**
false positives on code questions. The bare `\bwhy\b` is what lifts recall from
11/16 — `_PR_PATTERNS` had `why did we` / `why was` / `why were` but not
`why is` / `why are` / `why do`.

Per query, on the history set: 5 improved (4 of them from zero), 1 regressed
(MRR 0.50 → 0.25 on "why did we move BM25 into Qdrant", recall still 1.00 — the
right PR is present, just ranked lower). On the code set the gate fired once, on
"what do I need to change to add a new language" — and expansion reached **zero**
results, so nothing changed. That query already routes as `pr` anyway.

**Caveat worth keeping in view.** These two eval sets are cleanly separated by
exactly the property the gate tests, and `devrag-join.jsonl` was written as "why
did X change" questions — so this partly measures that the detector agrees with
how the set was built. What is *not* circular: the rule is a generic `\bwhy\b`
rather than anything tuned per query, and the 1/40 false-positive rate is
measured against 40 code questions written before the rule existed. Real traffic
will be messier than a clean split. `expand_max_results` exists for that case: it
caps how many expanded chunks may outrank real results, so a misfire costs at
most a couple of slots rather than the answer. `query_metrics` records how often
the gate fires in practice.

### Where this leaves the graph question

The Stage 2 note said a richer graph would hit the same `final_k` wall. It
would — but the wall is now known to be passable by *asking what the query
wants* before spending slots. Any future edge type (an AST call graph, Stage 3)
should ship with its own shape gate rather than expanding unconditionally; the
measured lesson is that edges are cheap and slots are not.

## Session-mined cases (local only)

`devrag.jsonl` is hand-written against this repo. A second set can be mined
from what Claude actually did in your own indexed repos. It describes private
code, so it lives in `evals/local/` (gitignored) and is never committed.

### Building one

1. `devrag eval mine-sessions` pairs every user prompt in the Claude Code logs
   with the files Claude then `Edit`ed before the next prompt. `Write` is
   excluded, since a file created in that turn wasn't retrievable when the
   question was asked. Sidechains, slash commands, files deleted since, and
   `CLAUDE.md`/`README.md`-style churn are dropped.
2. **Rewrite and review, by hand.** Most raw prompts are not queries: "yes",
   "go ahead with 1 to 3", "pickup the next task". Each candidate carries the
   assistant text before (`prev_assistant`) and after (`plan_text`) the prompt.
   Rewrite it into a standalone question that names the behavior, not the file,
   and prune expected files to the ones that answer it. Drop git/ticket admin,
   notes-only edits, test-only fixes and duplicates. Expect to keep about half.
3. Write the kept cases to `evals/local/sessions.jsonl`, each with
   `filters: {"repo": <name>}`, and run it like any other set.

Why not mine search → Read pairs instead: in the first run there were only 25
real `devrag search` calls across 335 session files, and 7 with any follow-up
Read/Edit. Too few. Claude Code also prunes logs after 30 days
(`cleanupPeriodDays`), so re-run the miner periodically to accumulate cases.

### First result — 2026-11-28

31 cases across five repos, live multi-repo index, same config as above:
MRR 0.496, R@5 0.530. By intent, `code` scored 0.875 (n=4) and `unrouted`
0.437 (n=18). On independent, real queries this confirms the `devrag.jsonl`
finding that **routing is the main loss**: most real queries match no intent
pattern and fan out to all 11 collections. Two failure shapes recur:

- **Docs crowd out code.** In a script-heavy repo, plan docs, READMEs and
  architecture notes took every slot, and the implementing script ranked 5th
  or was absent.
- **PR descriptions outrank the component.** A UI question returned three PR
  descriptions before any code.

## Unrouted queries search code only — 2026-11-28

A query matching no intent rule used to fan out to all 11 collections. It now
searches `code_chunks` only. Fallback A/B, unrouted-query MRR:

| fallback | devrag.jsonl (n=13) | session set (n=18) |
|---|---|---|
| all 11 (before) | 0.526 | 0.437 |
| **code** | **0.573** | **0.616** |
| code + docs | 0.442 | 0.491 |
| code + PRs | 0.590 | 0.546 |
| code + docs + PRs | 0.526 | 0.437 |

Whole-set MRR: `devrag.jsonl` 0.506 → 0.522 (R@5 0.635 → 0.708), session set
0.496 → 0.599 (R@5 0.530 → 0.659). Per query, 11 improved and 2 dropped, and
both of those still found the file at a lower rank. Code + PRs edges code on
`devrag.jsonl` but loses clearly on the larger real-query set.

Adding `documents` is what hurts. Docs restate the code in prose and outrank it,
which is the "docs crowd out code" failure seen in the session set.

**Caveat:** neither set labels doc or PR answers, so neither can register one
being lost. The history set can, and did; see the correction below.

### Correction: history-worded queries need PRs — 2026-11-28

The table above was measured while dev-rag PRs #33–#63 were missing from the
index, so `devrag-join.jsonl` scored 0.156 under every fallback and hid a
regression. After `devrag index prs tomharris/dev-rag --since 365d` (75 PRs),
re-measured, MRR (R@5), whole set:

| unrouted fallback | devrag.jsonl | devrag-join.jsonl | session set |
|---|---|---|---|
| all 11 | 0.528 (0.669) | 0.629 (0.891) | 0.496 (0.530) |
| code | 0.518 (0.708) | **0.471 (0.641)** | 0.599 (0.659) |
| code + PRs | 0.553 (0.694) | 0.632 (0.891) | 0.559 (0.583) |
| **code, + PRs if `wants_history`** | 0.518 (0.708) | 0.632 (0.891) | 0.599 (0.659) |

Code-only zeroed the four unrouted history queries ("why is python pinned…"):
they match no `pr` rule. Only those four exercise the gate; no unrouted query in
the other sets is history-worded.

With the PRs present, code-only no longer beats all-11 on `devrag.jsonl` MRR
(0.518 vs 0.528; R@5 still favors it). The case for code-only rests on the
session set. Always adding PRs is better on `devrag.jsonl` and worse on the
session set, where the queries are real.

## Stronger rerankers: not worth it on CPU — 2026-11-29

Pool of 20, `max_length` 512 and `final_k` 5 unless noted. Candidates were
retrieved once and reused, so only reranking varies. CPU only (Ryzen 5 5600G).
"+ path" prepends `repo/file_path entity` to each text at rerank time (no
re-index). MRR (R@5); ΔMRR is over all 87 queries against the current default,
with a paired-bootstrap 95% interval.

| reranker | devrag | join | sessions | all | ΔMRR | p50 |
|---|---|---|---|---|---|---|
| none | 0.532 (0.604) | 0.637 (0.875) | 0.450 (0.637) | 0.522 (0.666) | -0.053 [-0.133, +0.028] | 0 s |
| **MiniLM-L-6 (default)** | 0.510 (0.679) | 0.627 (0.891) | 0.632 (0.707) | 0.575 (0.728) | | 0.8 s |
| MiniLM-L-6, `max_length` 256 | 0.488 (0.654) | 0.690 (0.891) | 0.543 (0.675) | 0.545 (0.705) | -0.030 [-0.063, +0.005] | 0.4 s |
| MiniLM-L-6, pool 50 | 0.518 (0.681) | 0.632 (0.875) | 0.632 (0.707) | 0.580 (0.726) | +0.005 [-0.001, +0.012] | 1.6 s |
| MiniLM-L-6 + path | 0.550 (0.725) | 0.703 (0.891) | 0.597 (0.696) | 0.595 (0.745) | +0.020 [-0.021, +0.064] | 0.8 s |
| MiniLM-L-6 + path, pool 50 | 0.565 (0.740) | 0.703 (0.891) | 0.597 (0.696) | 0.602 (0.752) | +0.027 [-0.018, +0.073] | 1.6 s |
| MiniLM-L-12 | 0.496 (0.700) | 0.594 (0.891) | 0.575 (0.707) | 0.542 (0.738) | -0.033 [-0.077, +0.009] | 1.6 s |
| MiniLM-L-12 + path | 0.547 (0.729) | 0.703 (0.891) | 0.640 (0.685) | 0.609 (0.743) | +0.034 [-0.011, +0.080] | 1.6 s |
| bge-reranker-base | 0.537 (0.690) | 0.703 (0.875) | 0.582 (0.675) | 0.583 (0.718) | +0.008 [-0.055, +0.070] | 4.7 s |
| bge-reranker-base + path | 0.542 (0.706) | 0.682 (0.875) | 0.567 (0.685) | 0.577 (0.730) | +0.002 [-0.061, +0.064] | 4.8 s |
| gte-reranker-modernbert-base | 0.690 (0.719) | 0.620 (0.734) | 0.645 (0.667) | 0.661 (0.703) | +0.086 [+0.015, +0.157] | 7.5 s |
| gte-reranker-modernbert-base + path | 0.625 (0.725) | 0.630 (0.734) | 0.605 (0.642) | 0.619 (0.697) | +0.044 [-0.027, +0.112] | 7.5 s |
| bge-reranker-v2-m3 | 0.555 (0.671) | 0.760 (0.875) | 0.576 (0.699) | 0.600 (0.718) | +0.025 [-0.036, +0.089] | 16.7 s |
| bge-reranker-v2-m3 + path | 0.599 (0.721) | 0.760 (0.875) | 0.558 (0.675) | 0.614 (0.733) | +0.039 [-0.028, +0.105] | 16.7 s |
| mxbai-rerank-xsmall-v1 | 0.569 (0.696) | 0.771 (0.844) | 0.624 (0.707) | 0.625 (0.727) | +0.051 [-0.007, +0.110] | 28.8 s |
| mxbai-rerank-xsmall-v1 + path | 0.552 (0.729) | 0.792 (0.906) | 0.624 (0.707) | 0.622 (0.754) | +0.047 [-0.009, +0.105] | 28.9 s |

mxbai-rerank-base-v1 did not finish within 90 minutes per run; no result.

The default stays. Only gte's MRR interval excludes zero, with 15 alternatives
tried and no correction for that; the gain is almost all on `devrag.jsonl`,
recall drops overall and on both other sets, and it is 9x slower.

"+ path" on MiniLM is free but unproven: 10 queries better, 7 worse, and worse
on the session set (2 better, 4 worse), whose queries are real. Contextual
headers embedded at index time are a different change and remain untested.
A GPU would change the latency column; the quality columns should hold.

### Same model on a Mac's GPU, and blends — 2026-11-29

`gte-reranker-modernbert-base` (f16 GGUF) on `llama-server --rerank` over the
LAN. Over six queries its logits matched the local model's to about 0.003.
Texts are sent whole unless "512". "A + B" fuses the two rankings with RRF
(k=60). Columns as above; latencies are sequential, so "+ MiniLM" pays for both.

| reranker | devrag | join | sessions | ΔMRR | ΔR@5 | p50 |
|---|---|---|---|---|---|---|
| gte 512 | 0.690 (0.719) | 0.620 (0.750) | 0.645 (0.667) | +0.086 [+0.017, +0.154] | -0.022 [-0.083, +0.039] | 0.4 s |
| gte | 0.674 (0.715) | 0.557 (0.734) | 0.664 (0.667) | +0.074 [+0.004, +0.144] | -0.027 [-0.086, +0.033] | 0.5 s |
| gte + path | 0.647 (0.725) | 0.568 (0.734) | 0.640 (0.653) | +0.055 [-0.014, +0.121] | -0.027 [-0.090, +0.036] | 0.5 s |
| gte + retrieval rank | 0.608 (0.733) | 0.630 (0.797) | 0.583 (0.680) | +0.028 [-0.042, +0.094] | -0.002 [-0.052, +0.052] | 0.5 s |
| MiniLM + retrieval rank | 0.565 (0.679) | 0.688 (0.828) | 0.634 (0.680) | +0.037 [-0.023, +0.099] | -0.021 [-0.057, +0.011] | 0.9 s |
| gte + MiniLM | 0.637 (0.713) | 0.640 (0.797) | 0.672 (0.707) | +0.075 [+0.031, +0.121] | -0.002 [-0.042, +0.038] | 1.3 s |
| gte, pool 50 | 0.694 (0.752) | 0.547 (0.734) | 0.696 (0.691) | +0.093 [+0.019, +0.165] | -0.001 [-0.070, +0.070] | 1.1 s |
| **gte + MiniLM, pool 50** | 0.657 (0.790) | 0.640 (0.797) | 0.683 (0.739) | +0.088 [+0.045, +0.134] | +0.045 [-0.011, +0.106] | 2.5 s |

No request errors in any run. gte alone gains MRR but loses R@5 on the join and
session sets. Fusing it with MiniLM keeps the MRR gain with few losses (MRR 22
better, 3 worse at pool 50) and R@5 no worse overall. The exception is R@5 on
the history set, 0.891 to 0.797 (n=16). Best of 8 variants here and 15 above, picked
on the same queries it is scored on, so expect a smaller gain in use. Run
sequentially it is 3x slower than the default.

As shipped (`FusedReranker`, both models in parallel) the quality numbers are
identical and reranking takes p50 / p95 0.84 / 1.10 s at pool 20 and
1.58 / 2.68 s at pool 50, against 0.84 / 1.08 s for the default.

`repo_boost` on fused scores, with each case's `repo` filter replaced by the
boost: MRR (R@5), share of results from the preferred repo.

| reranker | boost 0 | 0.15 (default) | 0.3 |
|---|---|---|---|
| MiniLM, pool 20 | 0.520 (0.621), 0.76 | 0.555 (0.655), 0.82 | 0.574 (0.670), 0.84 |
| fused, pool 20 | 0.618 (0.649), 0.79 | 0.634 (0.661), 0.83 | 0.642 (0.683), 0.87 |
| fused, pool 50 | 0.610 (0.696), 0.82 | 0.628 (0.704), 0.89 | 0.644 (0.719), 0.92 |

It stays a moderate preference, so the default is unchanged.

## Contextual headers and another embedder: no gain — 2026-11-29

Six repos' code chunks (32,692) re-embedded into a scratch collection; other
collections unchanged. "Headers" prepends `# repo/path` plus the module doc's
first line (435 files have one) to the embedded and BM25 text, but not to what
the reranker reads. "Prefixes" adds nomic's `search_query:`/`search_document:`,
which the live embedder omits. gte is `gte-modernbert-base` (Q8_0). MRR (R@5)
and ΔMRR against the first row, 87 queries, with the `repo` filter.

| embedding | retrieval only | MiniLM, pool 20 | fused, pool 50 | fused ΔMRR |
|---|---|---|---|---|
| **nomic (default)** | 0.549 (0.671) | 0.574 (0.725) | 0.667 (0.773) | |
| nomic + headers | 0.555 (0.718) | 0.579 (0.739) | 0.673 (0.765) | +0.007 [-0.005, +0.025] |
| nomic + prefixes | 0.592 (0.666) | 0.576 (0.737) | 0.667 (0.770) | +0.000 [+0.000, +0.000] |
| nomic + prefixes + headers | 0.572 (0.675) | 0.570 (0.722) | 0.674 (0.758) | +0.007 [-0.005, +0.025] |
| gte | 0.573 (0.708) | 0.570 (0.722) | 0.660 (0.776) | -0.006 [-0.026, +0.011] |
| gte + headers | 0.606 (0.704) | 0.576 (0.732) | 0.659 (0.776) | -0.008 [-0.028, +0.008] |

Rows with prefixes but no headers, and gte without headers, use plain BM25.
Nothing is adopted. Replacing the filter with `repo_boost` gives the same
answer: fused ΔMRR is between -0.006 and +0.012, all intervals including zero.
Across every combination run (also header-only-dense, header-only-BM25 and
vendored chunks dropped), a handful of intervals exclude zero, mostly in
retrieval only and none on MRR or R@5 after the fused reranker; none is
corrected for the number tried. Reranking hides most embedding differences.
Dropping vendored chunks (36% of these) changed fused MRR by under 0.01.

### Case identity

Give each JSONL row a unique string `case_id` for stable comparisons across
edits. Without one, the runner uses query, scope, filters and occurrence.
Comparisons with legacy output pair repeated questions in occurrence order
because those files omit filters.

```json
{"case_id":"app-auth","query":"where is auth?","filters":{"repo":"app"},"expected_files":["app:src/auth.py"]}
```

Bare paths still match any repository. Use `repo:path` or `owner/repo:path`
to require a matching checkout name or GitHub slug.
