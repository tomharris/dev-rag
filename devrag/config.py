from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path

import yaml


@dataclass
class EmbeddingConfig:
    model: str = "nomic-embed-text"
    provider: str = "ollama"
    ollama_url: str = "http://localhost:11434"
    batch_size: int = 64
    max_tokens: int = 8192


@dataclass
class SparseEmbeddingConfig:
    model: str = "Qdrant/bm25"
    batch_size: int = 64
    # FastEmbed model cache dir. "" resolves to ~/.cache/devrag/fastembed.
    # FastEmbed defaults to a volatile temp dir that is wiped on reboot, so we
    # pin a persistent one (also the extraction target for `download-models`).
    cache_dir: str = ""


@dataclass
class VectorStoreConfig:
    qdrant_url: str = "http://localhost:6333"
    qdrant_path: str = ""
    embedding_dim: int = 768
    quantization: str = ""  # "", "scalar", or "binary"
    quantization_always_ram: bool = True


@dataclass
class RetrievalConfig:
    top_k: int = 20
    final_k: int = 5
    max_result_tokens: int = 0  # approximate reply size; 0 = unlimited
    rerank: bool = True
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    reranker_max_length: int = 512
    # Optional second reranker, fused with the local one ("" = off). Result text
    # is sent to this host. User config only: a project .devrag.yaml can't set it.
    remote_reranker_url: str = ""
    remote_reranker_model: str = ""  # sent as `model`, for servers hosting several
    remote_reranker_timeout: float = 5.0
    rrf_k: int = 60
    max_per_source: int = 2
    repo_boost: float = 0.15  # moderate preference for the cwd repo; fraction of score spread (0 = off)
    # Record every search into the local `query_metrics` table (timings, routed
    # collections, intent label). Local-only; feeds `devrag eval` triage.
    log_queries: bool = True
    # Related-chunk expansion (devrag/retrieve/expansion.py): pull the PRs that
    # touched a top code hit, and the current code for a top PR hit, into the
    # candidate pool before reranking. Joined on (repo, file_path).
    #
    # "auto" (default) spends result slots on PR history only for queries that
    # ask about history (`QueryRouter.wants_history`); "always" expands every
    # query; "off" disables it. Expanding unconditionally is a large win on
    # "why did X change" (R@5 0.688 -> 0.953) and a loss on "how does X work"
    # (R@5 0.669 -> 0.544), because expanded chunks consume final_k slots —
    # "auto" is what separates the two. See evals/README.md for the matrix.
    expand_related: str = "auto"
    expand_top_n: int = 5      # how many top candidates to expand from
    expand_per_anchor: int = 2  # max related chunks per anchor
    expand_max_total: int = 10  # hard cap on added candidates per query
    # Slot budget: at most this many expanded chunks may rank *ahead* of results
    # that were actually retrieved; the rest are demoted behind them (not
    # dropped — an unfilled slot is worse than related context). Bounds the
    # damage when the history signal misfires on an ambiguously-worded query;
    # the failure mode is always slot competition.
    expand_max_results: int = 2


@dataclass
class CodeConfig:
    chunk_max_tokens: int = 512
    max_file_bytes: int = 2_000_000  # skip larger files (generated DataSets, bundles); 0 = no cap
    respect_gitignore: bool = True
    index_docs: bool = True  # also index repo docs (md/txt/rst/…) into `documents` on `index repo`
    # Attach a declaration's preceding doc comment (JSDoc, Go/Rust ///, C#/VB
    # XML docs) to its chunk. tree-sitter parses these as siblings of the
    # declaration, so without this they are indexed nowhere.
    include_doc_comments: bool = True
    doc_comment_max_lines: int = 30
    # Emit one chunk per file for the leading comment block / module docstring.
    # Set false in repos with a per-file license header, which would otherwise
    # add a near-duplicate chunk per file.
    index_file_headers: bool = True
    exclude_patterns: list[str] = field(default_factory=lambda: [
        "*.min.js",
        "vendor/**",
        "node_modules/**",
        "*.lock",
        "*.generated.*",
    ])


@dataclass
class PrsConfig:
    github_token_env: str = "GITHUB_TOKEN"
    backfill_days: int = 90
    include_draft: bool = False
    chunk_max_tokens: int = 512


@dataclass
class IssuesConfig:
    github_token_env: str = "GITHUB_TOKEN"
    backfill_days: int = 90
    chunk_max_tokens: int = 512
    include_labels: list[str] = field(default_factory=list)
    exclude_labels: list[str] = field(default_factory=list)


@dataclass
class JiraConfig:
    jira_token_env: str = "JIRA_TOKEN"
    jira_email_env: str = "JIRA_EMAIL"
    instance_url: str = ""
    jql: str = ""
    backfill_days: int = 90
    chunk_max_tokens: int = 512


@dataclass
class SliteConfig:
    slite_token_env: str = "SLITE_TOKEN"
    channel_ids: list[str] = field(default_factory=list)
    backfill_days: int = 90
    chunk_max_tokens: int = 512
    chunk_overlap_tokens: int = 50
    max_retries: int = 5           # 429/5xx/transport-error retries (Retry-After-aware backoff)


@dataclass
class SlackConfig:
    slack_token_env: str = "SLACK_XOXC_TOKEN"   # browser session token (xoxc-…)
    slack_cookie_env: str = "SLACK_XOXD_COOKIE"  # browser `d` cookie (xoxd-…)
    workspace: str = ""            # workspace subdomain (the <x> in https://<x>.slack.com); used by `devrag auth slack`
    channel_ids: list[str] = field(default_factory=list)  # empty = all public; set = allowlist
    gap_minutes: int = 30          # time-gap threshold that splits non-threaded messages into windows
    backfill_days: int = 90
    chunk_max_tokens: int = 512
    chunk_overlap_tokens: int = 50
    max_reply_workers: int = 2     # concurrent conversations.replies fetches per channel
    requests_per_minute: int = 60  # global pace cap on Slack web-API calls; 0 = unthrottled
    max_retries: int = 5           # 429/5xx/transport-error retries (Retry-After-aware backoff)


@dataclass
class DocumentsConfig:
    glob_patterns: list[str] = field(default_factory=lambda: [
        "**/*.md", "**/*.mdx", "**/*.txt", "**/*.rst", "**/*.html", "**/*.adoc",
    ])
    chunk_max_tokens: int = 512
    chunk_overlap_tokens: int = 50


@dataclass
class SessionsConfig:
    logs_dir: str = "~/.claude/projects"
    backfill_days: int = 60
    chunk_max_tokens: int = 512


@dataclass
class NetworkConfig:
    # Path to a PEM CA bundle for httpx's `verify`; "" = certifi default.
    # Point this at your corporate proxy's root CA when behind a TLS-intercepting
    # proxy. Falls back to REQUESTS_CA_BUNDLE / SSL_CERT_FILE when left empty.
    ca_bundle: str = ""
    # Override the model-bundle download URL (e.g. an internal/air-gapped mirror).
    # "" uses the built-in dev-rag GitHub release asset.
    model_bundle_url: str = ""
    # Expected sha256 of the bundle at model_bundle_url. "" uses the built-in
    # checksum when model_bundle_url is also "", otherwise skips verification.
    model_bundle_sha256: str = ""
    # Auto-download the model bundle on first use when models aren't cached.
    # Set false (CI / air-gapped) to fail fast with the explicit-command hint.
    auto_download_models: bool = True


@dataclass
class DevragConfig:
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    sparse_embedding: SparseEmbeddingConfig = field(default_factory=SparseEmbeddingConfig)
    vector_store: VectorStoreConfig = field(default_factory=VectorStoreConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    code: CodeConfig = field(default_factory=CodeConfig)
    prs: PrsConfig = field(default_factory=PrsConfig)
    issues: IssuesConfig = field(default_factory=IssuesConfig)
    jira: JiraConfig = field(default_factory=JiraConfig)
    slite: SliteConfig = field(default_factory=SliteConfig)
    slack: SlackConfig = field(default_factory=SlackConfig)
    documents: DocumentsConfig = field(default_factory=DocumentsConfig)
    sessions: SessionsConfig = field(default_factory=SessionsConfig)
    network: NetworkConfig = field(default_factory=NetworkConfig)


def _merge_dict_into_dataclass(dc: object, overrides: dict) -> None:
    """Recursively merge a dict of overrides into a dataclass instance."""
    # Declared fields only: hasattr would also admit keys like `__dict__`.
    names = {f.name for f in fields(dc)}
    for key, value in overrides.items():
        if key not in names:
            continue
        current = getattr(dc, key)
        if isinstance(value, dict) and hasattr(current, "__dataclass_fields__"):
            _merge_dict_into_dataclass(current, value)
        else:
            setattr(dc, key, value)


def load_config(
    project_dir: Path | None = None,
    user_config_dir: Path | None = None,
) -> DevragConfig:
    """Load config with priority: project .devrag.yaml > user config > defaults."""
    config = DevragConfig()

    if user_config_dir is None:
        xdg = Path.home() / ".config" / "devrag"
        user_config_dir = xdg

    user_config_path = user_config_dir / "devrag.yaml"
    if user_config_path.exists():
        with open(user_config_path) as f:
            data = yaml.safe_load(f) or {}
        _merge_dict_into_dataclass(config, data)

    if project_dir is not None:
        project_config_path = project_dir / ".devrag.yaml"
        if project_config_path.exists():
            with open(project_config_path) as f:
                data = yaml.safe_load(f) or {}
            # A cloned repo must not be able to redirect result text, which
            # spans every indexed repo, to a host of its choosing.
            user_remote_url = config.retrieval.remote_reranker_url
            _merge_dict_into_dataclass(config, data)
            config.retrieval.remote_reranker_url = user_remote_url

    return config
