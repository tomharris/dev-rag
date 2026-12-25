# DevRAG

A local RAG system for developer teams that ingests **code**, **GitHub PRs**, **GitHub issues**, **Jira Cloud tickets**, **Slite pages**, **Slack conversations**, **documents**, and **Claude Code session logs** — surfaced through Claude Code slash commands and a standalone CLI. Designed for zero-friction adoption: index your repo, search immediately.

## Why DevRAG?

Most code search tools treat source files as plain text. DevRAG uses **tree-sitter AST parsing** to chunk code along semantic boundaries (functions, classes, methods), so searches return meaningful units instead of fragments split mid-function.

It combines **vector search** (semantic) with **BM25** (keyword) via Qdrant's server-side Reciprocal Rank Fusion, which is critical for code where exact identifiers like `refreshToken` matter as much as the concept of "token refresh." Both signals live in Qdrant as named vectors on the same points (`dense` + `bm25`), so search is a single round trip per collection and metadata filters apply equally to both legs.

PR history, issues, Jira tickets, and Slite wiki pages are first-class data sources — encoding *why* code changed, what bugs and features are tracked, what project management context exists, and what internal knowledge base content says.

## Quick Start

### Install

Install directly from GitHub (no clone required):

```bash
# As a global CLI tool (recommended)
uv tool install git+https://github.com/tomharris/dev-rag.git

# Or run without installing
uvx --from git+https://github.com/tomharris/dev-rag.git devrag --help

# Or add as a project dependency
uv add git+https://github.com/tomharris/dev-rag.git
# pip install git+https://github.com/tomharris/dev-rag.git
```

For development (from source):

```bash
git clone https://github.com/tomharris/dev-rag.git
cd dev-rag
uv sync
uv run devrag --help
```

### Index and Search

```bash
# Index the current repository
devrag index repo .

# Search across code, PRs, issues, and docs
devrag search "how does authentication work"

# Check what's indexed
devrag status
```

### Requirements

- Python 3.12+
- [Ollama](https://ollama.com/) running locally with `nomic-embed-text` pulled:
  ```bash
  ollama pull nomic-embed-text
  ```
  Or a `llama-server`, local or remote (see [Embedding with llama-server](#embedding-with-llama-server)).

### Models on a network that blocks Hugging Face

DevRAG's reranker and BM25 models come from Hugging Face. On first use it
auto-downloads a self-hosted bundle of both models from a dev-rag GitHub release
(reachable even when huggingface.co is blocked) and caches them locally; later
runs load offline. To fetch them explicitly:

```bash
devrag download-models          # fetch/refresh the model bundle
devrag download-models --force  # re-download even if cached
```

Overrides (in `~/.config/devrag/devrag.yaml`):

```yaml
network:
  auto_download_models: true            # set false to disable auto-fetch (CI/air-gapped)
  model_bundle_url: ""                  # internal/air-gapped mirror of the bundle
  model_bundle_sha256: ""               # expected checksum for a custom model_bundle_url
sparse_embedding:
  cache_dir: ""                         # FastEmbed cache; "" = ~/.cache/devrag/fastembed
```

Note: the bundle carries the **default** model names. If you override
`retrieval.reranker_model` or `sparse_embedding.model`, you need Hugging Face (or
a faithful mirror) access for your chosen model.

## CLI Reference

### Search

```bash
devrag search "query"                      # Search all sources
devrag search "query" --scope code         # Code only
devrag search "query" --scope prs          # PR history only
devrag search "query" --scope issues       # Issues only
devrag search "query" --scope slite        # Slite pages only
devrag search "query" --scope slack        # Slack conversations only
devrag search "query" --scope docs         # Documents only
devrag search "query" --scope sessions     # Claude Code session logs only
devrag search "query" --top-k 10           # More results
devrag symbol Client.connect               # Where a symbol is defined (exact name)
devrag map                                 # Outline of the current repo (or --repo NAME)
devrag map src/net                         # Zoom in on a directory or file
devrag search "query" --max-tokens 1000    # Cap output; lower results become snippets
devrag chunk 1a2b3c4d5e6f7a8b              # One result in full, by its id

# Narrow with metadata filters (all optional, AND-combined)
devrag search "auth" --repo myrepo --chunk-type diff
devrag search "bug" --pr-number 1234
devrag search "refund flow" --ticket-key PROJ-123
devrag search "deploy" --session-id <uuid>
devrag search "incident" --channel C0123ABCD   # Slack channel id
```

The query router automatically classifies intent and targets relevant collections. "Why did we switch to Redis?" routes to PR history; "is there a bug with login?" routes to issues and Jira tickets; "what sprint is auth in?" routes to Jira; "what does our wiki say about deploys?" routes to Slite pages and documents; "how does the auth middleware work?" routes to code.

### Paths and repo names in results

Code and repo-doc chunks store a **repo-relative** path (`devrag/eval.py`), the
same form GitHub uses in a PR diff — so `--file-path internal/ingest/roster.go`
matches the code *and* the PRs that touched it, and results render as
`repo/path`. Docs indexed from a standalone directory with `index docs` keep an
absolute path, since there is no repo root to be relative to.

GitHub chunks store the bare repo name in `repo` (with the `owner/name` slug
kept as `repo_full`), so `--repo dev-rag` matches code, docs, PRs and issues
alike.

**Use a distinct registered name for each repo.** Document chunk IDs include
that name, so two repos can each have a `README.md` with a `Setup` heading
without overwriting each other. If two checkouts share a directory name,
give each a different `--name` when running `devrag index repo`.

#### Upgrading an existing index

Run `devrag index refresh` with `code.index_docs` enabled (the default).
The first refresh re-embeds each repo's documents once, even when the files
are unchanged. This recovers previously overwritten sections from disk.
A normal incremental refresh is enough. Standalone documents indexed with
`devrag index docs` keep their existing IDs.

DevRAG verifies replacement chunks before removing the old ones. If a file
fails or a checkout is unavailable, fix the error or restore the checkout
and run the same refresh again. Successfully migrated files are skipped
unless their contents change.

The refresh also converts older absolute paths for code and repo docs to
repo-relative paths. GitHub PR and issue payloads are updated in place on
the next `devrag index prs` or `devrag index issues` run.

### Recovering interrupted indexing

If code or document indexing stops mid-write, rerun the same indexing command. For
repo files, a normal `devrag index refresh` also works. DevRAG rereads the file
even if its contents reverted to the previous hash. Searches may temporarily
show a mix of old and new chunks until the retry completes.

To repair stale PR diffs, review comments or Jira discussions, run
`devrag index prs owner/repo --repair --since 180d` or
`devrag index jira --repair --since 180d`. Choose a window covering the
affected updates. Repair preserves the sync cursor and reconciles only items
returned by the repo query or configured JQL. Jira sync fetches remaining
comment pages before retiring stale points.

### Freshness

Code and repo-doc results whose file changed or disappeared since it was indexed
are marked, and output ends with the indexed commit and age per repo:

```
*Index: dev-rag @ 10506ca, 2h ago, HEAD is now abc1234*
```

The commit and age show the last successful run of all enabled stages.
A partial run reports failed files and leaves that commit unchanged.
`devrag status` and search results flag partial, failed, skipped or unfinished
attempts. A missing registered checkout counts as skipped, including during
`reindex --name` and MCP `index_repo`. Refresh continues to later repos. The CLI exits with status 1
after partial or failed runs. Fix the error and rerun `devrag index refresh`.

`devrag status` also breaks down each synced source: PRs and issues per GitHub
repo (with registered code repos that have never been synced), Jira per
instance, Slack per channel (including allowlisted channels not yet synced) and
sessions per Claude project directory (indexed vs. on-disk session files, with
worktree directories grouped under their project and `sessions.exclude_patterns`
left out). Each
line shows the item and chunk counts and the time the sync cursor has reached.

`devrag index refresh` also syncs PRs and issues for each GitHub repo already
synced with `devrag index prs` or `devrag index issues`; run those once to add a
repo. PRs and issues are tracked separately. Without a GitHub token they are
skipped with a warning. A failed sync doesn't stop the others. Either case exits
with status 1; pass `--no-github` if you don't want GitHub synced. Cron doesn't
read your shell profile, so load the token in the entry:

```
0 23 * * * . $HOME/.profile; $HOME/.local/bin/devrag index refresh
```

`devrag hooks install` keeps code and docs current. Hook output goes to
`~/.local/share/devrag/refresh-hook.log`. Existing shell hooks keep working;
repos using `core.hooksPath` outside `.git` (husky) are skipped. Hooks need a
Qdrant server: embedded Qdrant (`qdrant_path`) allows one process at a time.

### Indexing

```bash
# Code (AST-aware, incremental by default; also indexes the repo's docs)
devrag index repo .                        # Current directory (code + docs)
devrag index repo /path/to/repo            # Specific path
devrag index repo . --full                 # Force full re-index
devrag index repo . --name my-repo         # Name for multi-repo support
devrag index repo . --no-docs              # Code only, skip the repo's docs
devrag index remove-repo my-repo           # Remove a repo from the index (code + docs)
devrag index refresh                       # Re-index ALL registered repos (incremental; code + docs), then sync known GitHub PRs/issues
devrag index refresh --full                # Full rebuild of code + docs (PRs/issues stay incremental)
devrag index refresh --path .              # Refresh only the registered repo containing this path (no GitHub sync)
devrag index refresh --no-github           # Code + docs only

# Refresh a repo in the background after each commit, merge and rebase
devrag hooks install                       # Current repo (--all for every registered repo)
devrag hooks uninstall                     # Remove them; other hook code is kept

# `index repo` also indexes the repo's own docs (md/mdx/txt/rst/html/adoc) into
# the documents collection, tagged with the repo name (so `search --repo <name>`
# narrows to them). Use `index docs` below only for a standalone docs tree.

# Documents (section-aware splitting; standalone directory, not tied to a repo)
devrag index docs ./specs                  # Default: **/*.md
devrag index docs ./docs --glob "**/*.txt,**/*.rst"

# GitHub PRs (incremental with cursor tracking)
export GITHUB_TOKEN=ghp_xxx
devrag index prs owner/repo                # Incremental from cursor (90d on first run)
devrag index prs owner/repo --since 180d   # Override cursor for backfill

# GitHub Issues (incremental, skips PRs)
devrag index issues owner/repo             # Last 90 days
devrag index issues owner/repo --since 30d # Initial lookback
devrag index issues owner/repo --repair --since 180d  # Reconcile issues updated in this window, preserving the cursor

# Jira Cloud tickets (incremental via JQL)
export JIRA_EMAIL=you@company.com
export JIRA_TOKEN=your-api-token
devrag index jira                          # Uses jira.jql; instance_url is user config
devrag index jira --since 180d             # Custom lookback

# Slite pages (incremental, section-aware chunking)
export SLITE_TOKEN=your-api-token
devrag index slite                         # Last 90 days, all channels
devrag index slite --since 30d             # Custom lookback

# Slack conversations — NO Slack App required (uses your browser session)
export SLACK_XOXC_TOKEN=xoxc-...           # web-client token (see "Slack without an app")
export SLACK_XOXD_COOKIE=xoxd-...          # the `d` cookie value
devrag index slack                         # Public channels you're in, last 90 days
devrag index slack --since 30d             # Custom first-sync lookback

# Claude Code session logs (local JSONL, incremental via file mtime)
devrag index sessions                      # Incremental from cursor (60d first run)
devrag index sessions --since 30d          # Override cursor
devrag index sessions --logs-dir /custom/path
```

CLI and MCP writers sharing a data directory run one at a time, including
remote syncs and full resets. Writers take the index lock before any repository
or source lock. Hooks reserve one pending slot per repository before waiting.
MCP exposes `reindex_repo` and `remove_repo` in write mode only.


`--since` takes a day count only — `90d`, `30d`, `180d`. Anything else (`90days`, `3w`, `6m`)
is rejected with a usage error before any indexing work starts.

#### Rate limits and network failures

Every outbound sync (GitHub, Jira, Slite, Slack) retries transient failures automatically:
HTTP 429, 5xx, and connection-level errors (DNS failure, connection refused, reset, timeout).
Backoff honors the server's `Retry-After` when present — in both the seconds and HTTP-date
forms — otherwise it backs off exponentially with jitter, capped at 60s per wait, for up to
5 attempts.

GitHub's primary rate limit (`403` with the quota exhausted) is waited out until the reset
timestamp, and its secondary/abuse limit (`429`) is honored via `Retry-After`. A `403` that is
*not* a rate limit — a token missing a scope, say — fails immediately rather than being retried,
so the real problem surfaces straight away.

#### Slack without an app

Most Slack integrations require creating a Slack App and having a workspace admin
install it with OAuth scopes. DevRAG skips that entirely: it authenticates as **you**,
the logged-in user, using the same credentials your browser already holds — so no app,
no admin approval, and it indexes exactly what you can already see.

**Get the credentials automatically** (recommended; you just need to be logged in to
the Slack desktop app or a browser):

```bash
eval "$(devrag auth slack --workspace mycorp)"      # mycorp = the <x> in https://<x>.slack.com
devrag index slack
```

`devrag auth slack` reads both credentials from the **Slack desktop app by default** —
the `d` cookie from its cookie store and the `xoxc` token from its localStorage (where
Slack now keeps the token; it's no longer in any web page) — validates the pair, and
prints the two `export` lines, so `eval "$(…)"` sets `SLACK_XOXC_TOKEN` /
`SLACK_XOXD_COOKIE` in your shell. The desktop app is a Chromium app, so its cookie store
decrypts with the same machinery used for browsers (no extra setup) and its localStorage
is read with a bundled pure-python LevelDB reader — both work even while Slack is running
(the stores are copied first; nothing is written to disk by devrag). Both the direct
download from slack.com and the **Mac App Store** build are found automatically (the
latter is sandboxed, so it keeps its profile — and its cookie-encryption key — somewhere
else entirely). Set `slack.workspace` in `.devrag.yaml` to skip `--workspace` on re-runs.

`--workspace` is the **subdomain**, not the workspace's display name: for a workspace
shown as "Futures Inc" at `https://pipeline.slack.com/`, pass `--workspace pipeline`. Get
it wrong and devrag lists the subdomains you're signed in to.

`--browser` selects the source explicitly: `slack` (the desktop app) or
`chrome`/`firefox`/`brave`/`edge`/`chromium`. With no `--browser`, devrag tries the Slack
desktop app first, then sweeps every supported browser, skipping any whose profile it
can't read — so an unsupported/missing app or browser doesn't abort the search. The cookie
must live **on the machine running the command** — if you're logged in only on a different
machine, or your app/browser stores its profile in a non-standard location, use `--browser`
or the manual fallback below.

<details>
<summary><b>Manual fallback</b> — if cookie decryption fails (locked keyring / Chrome
app-bound encryption)</summary>

Extract the two credentials from your browser (while logged in to Slack on the web):

1. Open Slack in your browser → DevTools (F12) → **Console**.
2. Token (`xoxc-…`): run
   `JSON.parse(localStorage.localConfig_v2).teams[Object.keys(JSON.parse(localStorage.localConfig_v2).teams)[0]].token`
   (or find `xoxc-` under Application → Local Storage).
3. Cookie (`xoxd-…`): DevTools → **Application → Cookies → `https://app.slack.com`** → copy
   the value of the cookie named **`d`** (URL-decode `%2F`→`/` etc. if needed).
4. `export SLACK_XOXC_TOKEN=xoxc-…` and `export SLACK_XOXD_COOKIE=xoxd-…`, then
   `devrag index slack`.
</details>

**Scope:** public channels you belong to by default. To index only specific channels
(of any type), set an allowlist in `.devrag.yaml` under `slack.channel_ids`. Threads are
indexed as single chunks; loose channel chatter is grouped into time-window chunks.

> ⚠️ **Caveats.** These are personal session credentials, not an official API token, and
> using Slack's internal web API is against a strict reading of Slack's Terms of Service —
> use at your own risk on workspaces where you have permission to read the content. The
> token/cookie **expire** when your browser session rotates or you log out; when that
> happens `devrag index slack` fails with a clear "re-extract from browser" error rather
> than silently indexing nothing. Credentials are read from env vars only and never stored
> in config files.

Code and document indexing are **incremental** by default. DevRAG checks file
hashes in SQLite and, for repo docs, the [document ID version](#upgrading-an-existing-index).

### Other Commands

```bash
devrag status                              # Show index stats
devrag serve                               # Start MCP server for Claude Code (stdio)
devrag serve --transport http --read-only  # Serve the index to other machines over HTTP
devrag reindex --all                       # Clear all indexes and re-embed code repos + their docs (re-sync PRs/issues/Jira/Slite/Slack manually)
devrag reindex --name my_project           # Re-index a single repo's code + docs (preserves other repos and external sources)
devrag config set embedding.model nomic-embed-text
devrag config get vector_store.backend
```

### Evaluation

Test retrieval quality with a JSONL file of queries and expected results:

```bash
devrag eval run evals/devrag.jsonl --output results.jsonl --top-k 5
devrag eval compare results_v1.jsonl results_v2.jsonl
```

`eval run` drives the same `search_rank_dedupe` pipeline as `devrag search` and
the MCP `search()` tool, so scores reflect what users actually get.

Query file format:

```jsonl
{"query": "How does rate limiting work?", "expected_files": ["src/middleware/rate_limit.ts"], "hop_type": "single"}
{"query": "Why did we migrate to Redis?", "expected_prs": [1234, 1301], "hop_type": "multi"}
{"query": "How do the CLI and MCP server share retrieval?", "expected_files": ["devrag/cli.py", "devrag/mcp_server.py"], "hop_type": "multi", "filters": {"repo": "dev-rag"}}
```

`expected_files` are matched on whole path segments in either direction, so
repo-relative expectations match regardless of how a chunk's path is stored.
`filters` are passed straight through to search (same keys as `devrag search`'s
filter flags). Any label — `hop_type` above — can be broken out with
`--group-by`:

```
By hop_type:
  multi          n=20  P@5=0.330  R@5=0.512  MRR=0.471
  single         n=20  P@5=0.210  R@5=0.650  MRR=0.442
```

Metrics: precision@k, recall@k, and MRR (Mean Reciprocal Rank). A bundled set
for this repo lives in [`evals/`](evals/README.md).

To build cases from real usage, mine your Claude Code session logs:

```bash
devrag eval mine-sessions --output evals/runs/session-candidates.json
```

Each candidate pairs a user prompt with the files Claude then edited. Raw
prompts are usually context-dependent ("yes, do it"), so candidates include the
surrounding assistant text. Rewrite each into a standalone query and prune the
files before adding it to an eval set; see `evals/README.md`.

### Related-chunk expansion

`--expand` follows the file-path edge one hop: a top code hit pulls in the PRs
that touched that file, and a top PR hit pulls in the current code.

```bash
devrag search "why did we throttle Slack web API calls" --expand
### 1. _call (dev-rag/devrag/utils/slack_client.py:72-95)
### 2. SlackClient (dev-rag/devrag/utils/slack_client.py:29-141)
### 3. [PR #61] fix: throttle and back off Slack web-API calls to avoid 429s — …/slack_client.py
```

By default (`retrieval.expand_related: auto`) this happens **automatically for
questions that ask about history** — "why did we…", "when did we…", "why is X
like this" — and not for "how does X work", where pulled-in chunks would crowd
out the implementation. Measured, that is the full benefit at no cost: identical
to off on code questions, and R@5 0.688 → 0.953 on history ones. `--expand`
forces it on for a single query; `expand_related: always` / `off` set it
globally. Full matrix in [`evals/README.md`](evals/README.md).

Expanded chunks are always shown *below* the result that pulled them in, and an
explicit `--scope` or a source-pinning filter (`--pr-number`, `--chunk-type`)
suppresses expansion entirely.

### Query metrics

Every search from the CLI and the MCP server is recorded locally in the
`query_metrics` SQLite table — stage timings, the collections it was routed to,
and the intent label that routed it. Set `retrieval.log_queries: false` to turn
it off. Nothing leaves the machine.

## Claude Code Integration

DevRAG ships as a [FastMCP](https://github.com/jlowin/fastmcp) server that integrates directly with Claude Code.

### Setup

```bash
# If installed globally via `uv tool install`:
claude mcp add devrag -- devrag serve

# Or run on demand without installing:
claude mcp add devrag -- uvx --from git+https://github.com/tomharris/dev-rag.git devrag serve
```

### Sharing one index across machines

`devrag serve` speaks stdio by default (one process per client, started by Claude
Code). `--transport http` instead runs a long-lived server that other machines
can query, so a second laptop or an iPad reuses the corpus you already indexed
rather than indexing it again.

```bash
# On the machine that holds the index. Bind the Tailscale IP, not 0.0.0.0,
# so the server is reachable from the tailnet and nowhere else.
export DEVRAG_MCP_TOKEN=$(openssl rand -hex 32)
devrag serve --transport http --host "$(tailscale ip -4)" --port 8765 --read-only
```

`--read-only` drops the `index_*`/`sync_*` tools from `tools/list`. Keep it on
for anything reachable off-box: `index_repo` reads arbitrary paths on the host
and the `sync_*` tools spend the host's GitHub, Jira and Slack tokens.

Two more flags matter for networked serving:

- `--auth` picks the scheme: `token` (default, shared bearer secret from
  `$DEVRAG_MCP_TOKEN`), `none`, or `github` (see below).
- `--prefer-repo` sets the repo that gets the soft `repo_boost`. Over HTTP it
  defaults to *no* preference, because the server's working directory says
  nothing about what a remote client is working on. Over stdio the cwd is the
  caller's repo, so inference stays on.

On a client machine, point Claude Code at it:

```bash
claude mcp add --transport http devrag http://100.x.y.z:8765/mcp \
  --header "Authorization: Bearer $DEVRAG_MCP_TOKEN"
```

Claude Desktop reads `claude_desktop_config.json`, which only speaks stdio, so
bridge it:

```json
{
  "mcpServers": {
    "devrag": {
      "command": "npx",
      "args": ["-y", "mcp-remote", "http://100.x.y.z:8765/mcp",
               "--header", "Authorization: Bearer YOUR_TOKEN"]
    }
  }
}
```

#### Why a tailnet is not enough for iPad

Claude's **custom connectors** are brokered through your Claude account:
[Anthropic's cloud infrastructure opens the connection, not your
device](https://support.claude.com/en/articles/11175166-get-started-with-custom-connectors-using-remote-mcp)
— and that is true of Claude Desktop and Cowork too, not just the mobile apps.
A Tailscale-only URL is therefore unreachable for *every* connector, however
well it works from your own machines.

Mac and Linux escape this because Claude Code and `claude_desktop_config.json`
run the MCP client locally. iPad has no local process, so the only route is a
connector, and a connector needs a publicly reachable HTTPS endpoint. Public
means real auth — hence `--auth github`:

```bash
# A GitHub OAuth app with callback https://<host>.<tailnet>.ts.net/auth/callback
export DEVRAG_GITHUB_CLIENT_ID=Ov23li...
export DEVRAG_GITHUB_CLIENT_SECRET=...

tailscale funnel --bg 8765        # public HTTPS on https://<host>.<tailnet>.ts.net

devrag serve --transport http --host 127.0.0.1 --port 8765 --read-only \
  --auth github \
  --public-url https://<host>.<tailnet>.ts.net \
  --allow-user your-github-login
```

FastMCP proxies the OAuth flow to GitHub, including the dynamic client
registration Claude requires, and advertises PKCE (S256) and the
`authorization_code` + `refresh_token` grants at
`/.well-known/oauth-authorization-server`. Registered clients persist under
`~/.local/share/devrag/oauth-clients`, so restarting the server doesn't force
every connector to re-authorize.

Two guards make this safe to expose:

- **`--allow-user` is mandatory.** GitHub OAuth proves *who* the caller is, not
  that they may read your index. Without an allowlist, any GitHub account on
  earth could pull your private code, Slack and Jira history out of the corpus.
  Repeat the flag for more than one login.
- **Redirects are pinned** to `https://claude.ai/api/mcp/auth_callback`. A
  client that registers its own callback is refused at `/authorize`.

`--public-url` must be the URL clients actually reach, not the bind address —
it is baked into the OAuth metadata and the GitHub redirect. Its hostname is also
allowed through FastMCP's Host check, which otherwise answers proxied requests
with `421 Misdirected Request`. Pass it with any `--auth` mode behind a proxy. Bind `127.0.0.1`
and let Funnel terminate TLS in front of it.

**The public port must be 443.** Funnel also permits 8443 and 10000, but
Anthropic's connector infrastructure never opens a connection to those — the
server logs stay completely empty and claude.ai reports only "Couldn't start
signin", with no request to diagnose. If something else on the host already
binds `0.0.0.0:443`, tailscaled can't claim the Tailscale interface either
(`localListener failed to listen on <tailscale-ip>:443`) and Funnel silently
reports "on" while publishing nothing — the node's public DNS record never
appears. Rebind the conflicting service to loopback and your LAN address
rather than moving Funnel to another port.

Add the connector once at **claude.ai → Settings → Connectors → Add custom
connector** using `https://<host>.<tailnet>.ts.net/mcp`; it then appears on iPad
and in Claude Desktop. (New connectors can't be added from the mobile apps.)

### Skills

The repo includes Claude Code skills in `.claude/skills/`:

| Skill | Description |
|-------|-------------|
| `/rag-search <query>` | Search code, PRs, and docs with results grouped by source type |
| `/rag-index [path]` | Index a repo, docs directory, or sync PRs |
| `/rag-pr <query>` | Search PR history for why code changed |
| `rag-first` (auto) | Auto-triggers on codebase questions to search DevRAG before Grep/Glob/Explore |

The `rag-first` skill fires automatically when Claude detects a codebase question — no slash command needed.

To use them in every project, run `scripts/install-claude.sh`. It symlinks the skills and commands into `~/.claude` and registers the `rag_first_nudge.py` `UserPromptSubmit` hook in `~/.claude/settings.json`. It is safe to re-run. Real files already at those paths are moved to `~/.claude/backups/`, and the previous settings file is kept as `settings.json.bak`.

RAG search is guidance, not enforcement — see the Search Strategy section of `CLAUDE.md` for when DevRAG beats keyword search and when Grep is the right tool.

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                     DEVELOPER INTERFACES                            │
│  CLI (Typer)                          MCP Server (FastMCP)         │
│  devrag search|index|status           Claude Code slash commands    │
└────────────┬──────────────────────────────────┬─────────────────────┘
             │                                  │
             ▼                                  ▼
┌─────────────────────────────────────────────────────────────────────┐
│                     RETRIEVAL LAYER                                 │
│  Query Router ──→ Hybrid Search (server-side dense+BM25 RRF) ──→ Reranker│
│  (intent → collections)                          (cross-encoder)   │
│       └─→ repo-preference boost ──→ dedup per source ──→ final_k    │
└────────────┬────────────────────────────────────────────────────────┘
             │
             ▼
┌─────────────────────────────────────────────────────────────────────┐
│                     STORAGE LAYER                                   │
│  QdrantStore (HTTP or embedded local path)                          │
│    points carry named vectors: {dense, bm25 sparse}                 │
│  SQLite: file hashes, chunk mappings, sync cursors, metrics         │
└────────────┬────────────────────────────────────────────────────────┘
             │
             ▼
┌─────────────────────────────────────────────────────────────────────┐
│                     INGESTION LAYER                                 │
│  Code     PR       Issue    Jira     Slite     Doc                   │
│  Indexer  Indexer  Indexer  Indexer  Indexer   Indexer                │
│  (AST)   (GitHub) (GitHub) (Cloud)  (REST)   (sections)             │
│                                                                     │
│  Ollama Embedder (nomic-embed-text, 768d)                          │
└─────────────────────────────────────────────────────────────────────┘
```

### Collections

| Collection | Source | Contents |
|-----------|--------|----------|
| `code_chunks` | Code indexer | AST-extracted functions, classes, methods |
| `pr_diffs` | PR indexer | PR descriptions and file-level diff hunks |
| `pr_discussions` | PR indexer | Review comments and threads |
| `issue_descriptions` | Issue indexer | Issue titles and bodies |
| `issue_discussions` | Issue indexer | Issue comments |
| `jira_descriptions` | Jira indexer | Jira ticket summaries and descriptions |
| `jira_discussions` | Jira indexer | Jira ticket comments |
| `slite_pages` | Slite indexer | Slite page sections (markdown) |
| `slack_messages` | Slack indexer | Slack threads and time-window conversations |
| `documents` | Doc indexer | Markdown/text sections |
| `session_logs` | Sessions indexer | Claude Code user↔assistant exchanges from local JSONL |

## Configuration

DevRAG uses YAML configuration with two layers (project overrides user):

- **User config:** `~/.config/devrag/devrag.yaml`
- **Project config:** `.devrag.yaml` (commit this to share with your team)

Project config comes with the repo, so it can only set project-level options. These
are ignored there, with a warning, and must go in user config: everything under
`embedding`, `sparse_embedding`, `vector_store` and `network`;
`retrieval.reranker_model` and `retrieval.remote_reranker_*`; `jira.instance_url`; `sessions.logs_dir`; and the Jira,
Slite and Slack `*_env` options. The GitHub `github_token_env` options are allowed.

```yaml
embedding:
  model: nomic-embed-text        # Embedding model name
  provider: ollama               # ollama or llama-server
  ollama_url: http://localhost:11434
  llama_server_url: http://localhost:8080  # used when provider: llama-server
  batch_size: 64
  max_tokens: 8192                   # Truncation limit for embedding context

vector_store:
  qdrant_url: http://localhost:6333  # Qdrant HTTP endpoint
  qdrant_path: ""                    # optional: local filesystem path for embedded mode (no server needed)
  embedding_dim: 768                 # Vector dimensionality

retrieval:
  top_k: 20                     # Candidates before reranking
  final_k: 5                    # Results after reranking (dedup runs on the full pool first)
  max_result_tokens: 0          # Approximate output size; 0 = unlimited
  rerank: true
  reranker_model: cross-encoder/ms-marco-MiniLM-L-6-v2  # Hub name, or an absolute path
  reranker_max_length: 512      # Cross-encoder token limit; raise for longer chunks
  remote_reranker_url: ""       # Optional second reranker (see below); user config only
  remote_reranker_model: ""     # Sent as `model`, for servers hosting several
  remote_reranker_timeout: 5.0  # Seconds
  max_per_source: 2             # Max results kept per file/PR/issue/etc.
  repo_boost: 0.15              # Soft preference for the cwd repo (fraction of score spread; 0 = off)
  log_queries: true             # Record searches (timings, routed collections, intent) in query_metrics
  expand_related: auto          # auto (history questions only) | always | off
  expand_top_n: 5               # How many top candidates to expand from
  expand_per_anchor: 2          # Max related chunks pulled in per candidate
  expand_max_total: 10          # Hard cap on added candidates per query
  expand_max_results: 2         # Max expanded chunks ranking ahead of real results

code:
  chunk_max_tokens: 512
  respect_gitignore: true
  exclude_patterns:
    - "*.min.js"
    - "**/vendor/**"            # at any depth; "vendor/**" would match only at the repo root
    - "**/node_modules/**"
    - "*.lock"
    - "*.generated.*"

prs:
  github_token_env: GITHUB_TOKEN  # Env var name (token never stored in config)
  backfill_days: 90
  include_draft: false
  chunk_max_tokens: 512              # Max tokens per PR chunk

issues:
  github_token_env: GITHUB_TOKEN  # Reuses same token as PRs
  backfill_days: 90
  chunk_max_tokens: 512
  include_labels: []              # Only index issues with these labels (empty = all)
  exclude_labels: ["wontfix"]     # Skip issues with these labels

jira:
  jira_token_env: JIRA_TOKEN      # Env var for API token
  jira_email_env: JIRA_EMAIL      # Env var for email (basic auth)
  instance_url: https://yoursite.atlassian.net
  jql: "project = DEV"            # JQL filter for scoping tickets
  backfill_days: 90
  chunk_max_tokens: 512

slite:
  slite_token_env: SLITE_TOKEN    # Env var for API token
  channel_ids: []                 # Filter to specific channels (empty = all)
  backfill_days: 90
  chunk_max_tokens: 512
  chunk_overlap_tokens: 50

slack:
  slack_token_env: SLACK_XOXC_TOKEN   # Env var for the xoxc web-client token
  slack_cookie_env: SLACK_XOXD_COOKIE # Env var for the xoxd `d` cookie
  channel_ids: []                     # Allowlist of channel ids (empty = all public channels you're in)
  gap_minutes: 30                     # Quiet gap that starts a new conversation window
  backfill_days: 90
  chunk_max_tokens: 512
  chunk_overlap_tokens: 50

sessions:
  logs_dir: ~/.claude/projects    # Claude Code JSONL log directory
  backfill_days: 60
  chunk_max_tokens: 512
  exclude_patterns: ["-tmp-*"]    # Project dirs to skip (fnmatch); "-tmp-*" is scratchpad smoke tests

documents:
  glob_patterns: ["**/*.md", "**/*.mdx", "**/*.txt", "**/*.rst", "**/*.html", "**/*.adoc"]
  chunk_max_tokens: 512
  chunk_overlap_tokens: 50

network:
  ca_bundle: ""                   # PEM CA bundle for all outbound HTTPS (Slack/Jira/Slite/GitHub)
```

#### Remote reranker

Set `retrieval.remote_reranker_url` to a server with a `/v1/rerank` endpoint and
its ranking is fused with the local model's. With `top_k: 50` this was the best
setup measured (see `evals/README.md`). For example, on a machine with a GPU:

```bash
llama-server --hf-repo jolleyboy/gte-reranker-modernbert-base-GGUF \
  --hf-file gte-reranker-modernbert-base-f16.gguf \
  --rerank --host 0.0.0.0 --port 8081 -c 8192 -b 8192 -ub 8192 -ngl 99
```

LM Studio has no rerank endpoint. If the server is down, slow or answers with
anything unexpected, devrag warns and uses the local model alone; after a
connection failure or timeout it waits 60 seconds before trying again. Text of
search results is sent to the server, so use one you trust over a private network.
A project's `.devrag.yaml` can't set these options.

### Corporate proxies (TLS interception)

If you're behind a TLS-intercepting corporate proxy, `devrag auth slack`, `index prs/issues/jira/slite/slack`, and their MCP equivalents may fail with:

```
[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: self-signed certificate in certificate chain
```

`httpx` verifies against the bundled `certifi` CA list and does **not** consult the macOS keychain or honor `SSL_CERT_FILE` on its own, so the proxy's injected root CA is unknown to it. Point DevRAG at a PEM bundle containing that root CA, either via config:

```yaml
network:
  ca_bundle: ~/corp-ca.pem
```

or via the standard env vars (honored as a fallback when `ca_bundle` is empty):

```bash
export REQUESTS_CA_BUNDLE=~/corp-ca.pem   # or SSL_CERT_FILE
```

To export your proxy's root CA from the macOS keychain to a PEM:

```bash
security find-certificate -a -p -c "<your proxy CA name>" \
  /Library/Keychains/System.keychain > ~/corp-ca.pem
```

(or in Keychain Access → select the root CA → File → Export Items → `.pem`). The embedder is unaffected.

### Embedding with llama-server

```bash
llama-server --embedding --pooling mean \
  --hf-repo nomic-ai/nomic-embed-text-v1.5-GGUF --hf-file nomic-embed-text-v1.5.f16.gguf \
  --alias nomic-embed-text --host 0.0.0.0 --port 8082 -c 8192 -np 4 -b 8192 -ub 8192
```

Set `embedding.provider: llama-server` and `embedding.llama_server_url`. `-c` is
split across the `-np` slots; keep 2048 tokens per slot, the model's limit.

Vectors from the two providers are not interchangeable, even for the same model,
so DevRAG refuses an index built with the other one. After switching, run
`devrag reindex --all` and re-sync external sources.

### File Exclusion

Emptying a source file removes its searchable chunks. Excluded files and files
above `code.max_file_bytes` also lose their old results. Raising the limit
makes them eligible on the next incremental scan. A read, parser or embedding
failure preserves the previous version for retry.


DevRAG respects `.gitignore` by default. For additional exclusions specific to the index, create a `.devragignore` file. It uses full `.gitignore` syntax — directory patterns (`docs/internal/`), anchoring, `**`, and `!` negation all work — and applies to both code and docs indexing. Unlike `.gitignore`, it can also exclude files that are tracked by git.

### Index compatibility

The CLI and MCP pair SQLite with a generation in the Qdrant
`devrag_index_manifest` collection. Back up and restore both stores together.
For a legacy index, changed embedding settings, changed remote chunk settings
or an interrupted reset, stop writers and verify the configured Qdrant target.
Back up both stores before running `devrag reindex --all`. This clears indexed
data and cursors, then rebuilds registered checkouts. Repeat standalone docs
and external sync commands with the required history ranges. Restart MCP.

Code and document chunk settings apply on the next incremental scan.
Ranking changes need no rebuild.

## Deployment Modes

DevRAG uses Qdrant as its vector store. You can run it either embedded (local filesystem, no server needed) or against a Qdrant server.

**Embedded mode** (single-user, no server):

```yaml
vector_store:
  qdrant_path: ~/.local/share/devrag/qdrant
```

**Server mode** (shared, scales horizontally):

```bash
docker run -d -p 6333:6333 -v qdrant_data:/qdrant/storage qdrant/qdrant
```

```yaml
vector_store:
  qdrant_url: http://localhost:6333
```

Switching modes is a config change; re-index with `devrag reindex --all` after switching.

## Development

```bash
git clone https://github.com/tomharris/dev-rag.git
cd dev-rag
uv sync --extra dev

# Run tests
uv run pytest tests/

# Run a single test
uv run pytest tests/test_config.py::test_load_config -v

# Integration tests (requires Ollama running with nomic-embed-text)
SKIP_INTEGRATION=0 uv run pytest tests/test_integration.py -v
```

## License

MIT

### GitHub checkout mapping

In `~/.config/devrag/devrag.yaml`, map registered checkout names to GitHub slugs.

```yaml
retrieval:
  github_repos:
    app: one/app
    second-checkout: two/app
```

Expansion uses the mapping in both directions. Unmapped bare names still work
when only one owner is known. Ambiguous names skip expansion. Sync each slug
to migrate old slug-valued payloads. Reingest bare-only history from its
original GitHub repository to recover missing owner information.
