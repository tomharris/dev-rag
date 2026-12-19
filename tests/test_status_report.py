from devrag.config import DevragConfig
from devrag.ingest.jira_indexer import _make_cursor_key
from devrag.status_report import source_breakdown_lines
from devrag.stores.metadata_db import MetadataDB


def _report(meta, store, config, repos=()):
    return "\n".join(source_breakdown_lines(meta, store, config, list(repos)))


def _config(tmp_dir):
    config = DevragConfig()
    config.sessions.logs_dir = str(tmp_dir / "logs")
    return config


def _meta(tmp_dir):
    return MetadataDB(str(tmp_dir / "meta.db"))


def test_empty_index_reports_every_source_not_synced(tmp_dir, vector_store):
    report = _report(_meta(tmp_dir), vector_store, _config(tmp_dir))
    assert report.splitlines() == [
        "PRs: not synced",
        "Issues: not synced",
        "Jira: not synced",
        "Slack: not synced",
        "Sessions: not synced",
        f"  {tmp_dir / 'logs'}: not found",
    ]


def test_prs_break_down_by_repo_and_list_unsynced_code_repos(tmp_dir, vector_store):
    meta = _meta(tmp_dir)
    meta.set_pr_chunk_sources_batch([("a", "me/alpha", 1), ("b", "me/alpha", 1), ("c", "me/alpha", 2)])
    meta.set_pr_sync_cursor("me/alpha", "2026-12-17T18:07:58Z")
    meta.set_pr_sync_cursor("me/beta", "2026-12-01T00:00:00Z")

    lines = _report(meta, vector_store, _config(tmp_dir), ["alpha", "beta", "gamma"]).splitlines()

    assert lines[1:4] == [
        "  me/alpha: 2 PRs, 3 chunks, synced through 2026-12-17 18:07",
        "  me/beta: 0 PRs, 0 chunks, synced through 2026-12-01 00:00",
        "  Not synced: gamma",
    ]


def test_issue_repo_with_chunks_but_no_cursor_says_never_synced(tmp_dir, vector_store):
    meta = _meta(tmp_dir)
    meta.set_issue_chunk_sources_batch([("a", "me/alpha", 7)])

    lines = _report(meta, vector_store, _config(tmp_dir)).splitlines()

    issues = lines.index("Issues: 1 repo, 0 chunks (descriptions 0, discussions 0)")
    assert lines[issues + 1] == "  me/alpha: 1 issue, 1 chunks, never synced"


def test_jira_shows_configured_instance_with_its_jql_cursor(tmp_dir, vector_store):
    meta = _meta(tmp_dir)
    config = _config(tmp_dir)
    config.jira.instance_url = "https://x.atlassian.net"
    config.jira.jql = "project = X"
    meta.set_jira_chunk_sources_batch([("a", "https://x.atlassian.net", "X-1"),
                                       ("b", "https://x.atlassian.net", "X-2")])
    meta.set_jira_sync_cursor(_make_cursor_key(config.jira.instance_url, config.jira.jql),
                              "2026/12/18 09:30")

    lines = _report(meta, vector_store, config).splitlines()

    jira = next(i for i, line in enumerate(lines) if line.startswith("Jira:"))
    assert lines[jira + 1] == "  https://x.atlassian.net: 2 tickets, 2 chunks, synced through 2026-12-18 09:30"


def test_jira_configured_but_unsynced_instance_is_listed(tmp_dir, vector_store):
    config = _config(tmp_dir)
    config.jira.instance_url = "https://x.atlassian.net"

    lines = _report(_meta(tmp_dir), vector_store, config).splitlines()

    jira = lines.index("Jira: not synced")
    assert lines[jira + 1] == "  https://x.atlassian.net: 0 tickets, 0 chunks, never synced"


def test_slack_names_channels_and_lists_allowlisted_unsynced_ones(tmp_dir, vector_store, sparse_encoder):
    meta = _meta(tmp_dir)
    config = _config(tmp_dir)
    config.slack.channel_ids = ["C2"]
    vector_store.upsert("slack_messages", ["a"], [[0.1] * 768], ["hi"],
                        [{"channel_id": "C1", "channel_name": "general"}],
                        sparse_embeddings=sparse_encoder.encode(["hi"]))
    meta.set_slack_chunk_sources_batch([("a", "C1")])
    meta.set_slack_sync_cursor("C1", "1797641738.5")

    lines = _report(meta, vector_store, config).splitlines()

    slack = lines.index("Slack: 1 channel, 1 chunks")
    assert lines[slack + 1:slack + 3] == [
        "  #general (C1): 1 chunks, synced through 2026-12-19 00:55",
        "  C2: 0 chunks, never synced",
    ]


def test_sessions_count_indexed_files_per_project(tmp_dir, vector_store):
    meta = _meta(tmp_dir)
    logs = tmp_dir / "logs"
    for rel in ("proj-a/s1.jsonl", "proj-a/s2.jsonl", "proj-a/s1/subagents/s3.jsonl", "proj-b/s4.jsonl"):
        (logs / rel).parent.mkdir(parents=True, exist_ok=True)
        (logs / rel).write_text("{}")
    meta.set_session_chunk_sources_batch([("a", "default", "s1"), ("b", "default", "s3")])
    meta.set_session_sync_cursor("default", "1797641738.5")

    lines = _report(meta, vector_store, _config(tmp_dir)).splitlines()

    sessions = next(i for i, line in enumerate(lines) if line.startswith("Sessions:"))
    assert lines[sessions:] == [
        "Sessions: 2 sessions, 0 chunks, synced through 2026-12-19 00:55",
        "  proj-a: 2 of 3 sessions indexed",
        "  proj-b: 0 of 1 sessions indexed",
    ]


def test_sessions_group_worktree_projects(tmp_dir, vector_store):
    meta = _meta(tmp_dir)
    for rel in ("-home-u-repo/s1.jsonl",
                "-home-u-repo--claude-worktrees-fix-a/s2.jsonl",
                "-home-u-repo--claude-worktrees-fix-b/s3.jsonl",
                "-home-u--local-share-agent-worktrees-20261121-ticket-1/s4.jsonl",
                "-home-u--local-share-agent-worktrees-20261122-ticket-2-pr/s5.jsonl"):
        (tmp_dir / "logs" / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_dir / "logs" / rel).write_text("{}")
    meta.set_session_chunk_sources_batch([("a", "default", "s2"), ("b", "default", "s5")])

    lines = _report(meta, vector_store, _config(tmp_dir)).splitlines()

    sessions = next(i for i, line in enumerate(lines) if line.startswith("Sessions:"))
    assert lines[sessions + 1:] == [
        "  -home-u-repo: 1 of 3 sessions indexed, 2 worktrees",
        "  -home-u--local-share-agent-worktrees: 1 of 2 sessions indexed, 2 worktrees",
    ]


def test_sessions_omit_excluded_projects(tmp_dir, vector_store):
    meta = _meta(tmp_dir)
    for rel in ("-home-u-repo/s1.jsonl", "-tmp-claude-1000-s-1-scratchpad/s2.jsonl"):
        (tmp_dir / "logs" / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_dir / "logs" / rel).write_text("{}")
    meta.set_session_chunk_sources_batch([("a", "default", "s1")])

    lines = _report(meta, vector_store, _config(tmp_dir)).splitlines()

    assert lines[-1:] == ["  -home-u-repo: 1 of 1 sessions indexed"]
    assert lines[-2].startswith("Sessions: 1 session,")


def test_sessions_roll_up_projects_past_the_cap(tmp_dir, vector_store, monkeypatch):
    monkeypatch.setattr("devrag.status_report.MAX_SESSION_PROJECTS", 1)
    meta = _meta(tmp_dir)
    for rel in ("big/s1.jsonl", "big/s2.jsonl", "small1/s3.jsonl", "small2/s4.jsonl"):
        (tmp_dir / "logs" / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_dir / "logs" / rel).write_text("{}")
    meta.set_session_chunk_sources_batch([("a", "default", "s3")])

    lines = _report(meta, vector_store, _config(tmp_dir)).splitlines()

    assert lines[-2:] == [
        "  big: 0 of 2 sessions indexed",
        "  ... 2 more projects: 1 of 2 sessions indexed",
    ]
