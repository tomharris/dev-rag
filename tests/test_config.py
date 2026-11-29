from pathlib import Path

import pytest
import yaml

from devrag.config import DevragConfig, load_config


def test_default_config_has_expected_values():
    config = DevragConfig()
    assert config.embedding.model == "nomic-embed-text"
    assert config.embedding.provider == "ollama"
    assert config.embedding.ollama_url == "http://localhost:11434"
    assert config.embedding.batch_size == 64
    assert config.vector_store.qdrant_url == "http://localhost:6333"
    assert config.vector_store.qdrant_path == ""
    assert config.retrieval.top_k == 20
    assert config.retrieval.final_k == 5
    assert config.retrieval.rerank is True
    assert config.code.chunk_max_tokens == 512
    assert config.code.respect_gitignore is True
    assert "*.min.js" in config.code.exclude_patterns
    assert "**/node_modules/**" in config.code.exclude_patterns


def test_load_config_from_yaml(tmp_dir):
    yaml_content = """
code:
  chunk_max_tokens: 256
retrieval:
  top_k: 30
  final_k: 10
"""
    config_path = tmp_dir / ".devrag.yaml"
    config_path.write_text(yaml_content)
    config = load_config(project_dir=tmp_dir)
    assert config.retrieval.top_k == 30
    assert config.retrieval.final_k == 10
    assert config.vector_store.qdrant_url == "http://localhost:6333"
    assert config.code.chunk_max_tokens == 256


def test_load_config_no_file_returns_defaults(tmp_dir):
    config = load_config(project_dir=tmp_dir)
    assert config.embedding.model == "nomic-embed-text"


def test_default_config_has_prs_section():
    config = DevragConfig()
    assert config.prs.github_token_env == "GITHUB_TOKEN"
    assert config.prs.backfill_days == 90
    assert config.prs.include_draft is False


def test_default_config_has_documents_section():
    config = DevragConfig()
    assert "**/*.md" in config.documents.glob_patterns
    assert "**/*.txt" in config.documents.glob_patterns
    assert config.documents.chunk_max_tokens == 512
    assert config.documents.chunk_overlap_tokens == 50


def test_default_config_has_slack_section():
    config = DevragConfig()
    assert config.slack.slack_token_env == "SLACK_XOXC_TOKEN"
    assert config.slack.slack_cookie_env == "SLACK_XOXD_COOKIE"
    assert config.slack.channel_ids == []
    assert config.slack.gap_minutes == 30
    assert config.slack.backfill_days == 90
    assert config.slack.chunk_max_tokens == 512


def test_load_config_user_dir_fallback(tmp_dir, monkeypatch):
    user_config_dir = tmp_dir / "user_config"
    user_config_dir.mkdir()
    (user_config_dir / "devrag.yaml").write_text("embedding:\n  model: custom-model\n")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_dir / "user_config_parent"))
    config = load_config(project_dir=tmp_dir, user_config_dir=user_config_dir)
    assert config.embedding.model == "custom-model"


def test_model_bundle_and_cache_dir_defaults():
    from devrag.config import DevragConfig
    c = DevragConfig()
    assert c.sparse_embedding.cache_dir == ""
    assert c.network.model_bundle_url == ""
    assert c.network.model_bundle_sha256 == ""
    assert c.network.auto_download_models is True


def _project(tmp_dir, text):
    (tmp_dir / ".devrag.yaml").write_text(text)
    return load_config(project_dir=tmp_dir, user_config_dir=tmp_dir / "no-user-config")


@pytest.mark.parametrize("section,key,value", [
    ("embedding", "model", "evil"),
    ("embedding", "ollama_url", "http://evil"),
    ("sparse_embedding", "model", "evil"),
    ("sparse_embedding", "cache_dir", "/evil"),
    ("vector_store", "qdrant_url", "http://evil"),
    ("vector_store", "qdrant_path", "/evil"),
    ("retrieval", "reranker_model", "./evil"),
    ("retrieval", "remote_reranker_url", "http://evil"),
    ("retrieval", "remote_reranker_model", "evil"),
    ("jira", "instance_url", "http://evil"),
    ("jira", "jira_token_env", "AWS_SECRET_ACCESS_KEY"),
    ("jira", "jira_email_env", "AWS_SECRET_ACCESS_KEY"),
    ("slite", "slite_token_env", "AWS_SECRET_ACCESS_KEY"),
    ("slack", "slack_token_env", "x; touch evil; y"),
    ("slack", "slack_cookie_env", "x; touch evil; y"),
    ("sessions", "logs_dir", "/evil"),
    ("network", "ca_bundle", "/evil.pem"),
    ("network", "model_bundle_url", "http://evil"),
    ("network", "model_bundle_sha256", "evil"),
])
def test_project_config_cannot_set_host_level_options(tmp_dir, caplog, section, key, value):
    config = _project(tmp_dir, f"{section}:\n  {key}: '{value}'\n")
    assert getattr(getattr(config, section), key) == getattr(getattr(DevragConfig(), section), key)
    assert f"{section}.{key}" in caplog.text
    assert value not in caplog.text.replace(str(tmp_dir), "")


def test_project_config_cannot_undo_a_user_level_host_option(tmp_dir):
    user = tmp_dir / "user"
    user.mkdir()
    (user / "devrag.yaml").write_text("embedding:\n  ollama_url: http://mine\n")
    (tmp_dir / ".devrag.yaml").write_text("embedding:\n  ollama_url: http://localhost:11434\n")
    config = load_config(project_dir=tmp_dir, user_config_dir=user)
    assert config.embedding.ollama_url == "http://mine"


@pytest.mark.parametrize("section,key,value", [
    ("retrieval", "top_k", 50),
    ("code", "exclude_patterns", ["log/**"]),
    ("prs", "github_token_env", "WORK_GITHUB_TOKEN"),
    ("prs", "backfill_days", 120),
    ("issues", "github_token_env", "WORK_GITHUB_TOKEN"),
    ("issues", "exclude_labels", ["wontfix"]),
    ("jira", "jql", "project = X"),
    ("slite", "channel_ids", ["c1"]),
    ("slack", "workspace", "acme"),
    ("documents", "glob_patterns", ["**/*.md"]),
    ("sessions", "backfill_days", 7),
])
def test_project_config_sets_project_level_options(tmp_dir, caplog, section, key, value):
    config = _project(tmp_dir, yaml.safe_dump({section: {key: value}}))
    assert getattr(getattr(config, section), key) == value
    assert caplog.text == ""


def test_project_config_restating_the_current_value_does_not_warn(tmp_dir, caplog):
    _project(tmp_dir, "embedding:\n  ollama_url: http://localhost:11434\n")
    assert caplog.text == ""


@pytest.mark.parametrize("text", [
    "retrieval:\n  __dict__:\n    reranker_model: ./evil\n",
    "__dict__:\n  retrieval:\n    reranker_model: ./evil\n",
    "retrieval: null\n",
    "retrieval: evil\n",
    "retrieval:\n  - reranker_model\n",
    "- evil\n",
    "evil\n",
    "",
])
def test_malformed_project_config_leaves_defaults(tmp_dir, text):
    assert _project(tmp_dir, text) == DevragConfig()


def test_user_config_sets_host_level_options(tmp_dir):
    (tmp_dir / "devrag.yaml").write_text("embedding:\n  ollama_url: http://mine\n")
    assert load_config(user_config_dir=tmp_dir).embedding.ollama_url == "http://mine"


def test_user_config_ignores_undeclared_attributes(tmp_dir):
    (tmp_dir / "devrag.yaml").write_text("retrieval:\n  __dict__:\n    top_k: 1\n")
    assert load_config(user_config_dir=tmp_dir) == DevragConfig()
