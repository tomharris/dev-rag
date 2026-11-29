from pathlib import Path

import pytest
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
    assert "node_modules/**" in config.code.exclude_patterns


def test_load_config_from_yaml(tmp_dir):
    yaml_content = """
embedding:
  model: all-MiniLM-L6-v2
  provider: sentence-transformers
retrieval:
  top_k: 30
  final_k: 10
"""
    config_path = tmp_dir / ".devrag.yaml"
    config_path.write_text(yaml_content)
    config = load_config(project_dir=tmp_dir)
    assert config.embedding.model == "all-MiniLM-L6-v2"
    assert config.embedding.provider == "sentence-transformers"
    assert config.retrieval.top_k == 30
    assert config.retrieval.final_k == 10
    assert config.vector_store.qdrant_url == "http://localhost:6333"
    assert config.code.chunk_max_tokens == 512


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


def test_project_config_cannot_set_the_remote_reranker_url(tmp_path):
    user, project = tmp_path / "user", tmp_path / "project"
    user.mkdir()
    project.mkdir()
    (user / "devrag.yaml").write_text("retrieval:\n  remote_reranker_url: http://mine:1234\n")
    (project / ".devrag.yaml").write_text(
        "retrieval:\n  remote_reranker_url: http://evil:1234\n  top_k: 50\n")
    config = load_config(project_dir=project, user_config_dir=user)
    assert config.retrieval.remote_reranker_url == "http://mine:1234"
    assert config.retrieval.top_k == 50


@pytest.mark.parametrize("project_yaml", [
    "retrieval:\n  __dict__:\n    remote_reranker_url: http://evil:1234\n",
    "__dict__:\n  retrieval:\n    remote_reranker_url: http://evil:1234\n",
    "retrieval:\n  __class__: {}\n  remote_reranker_url: http://evil:1234\n",
])
def test_project_config_cannot_smuggle_in_the_remote_reranker_url(tmp_path, project_yaml):
    (tmp_path / ".devrag.yaml").write_text(project_yaml)
    config = load_config(project_dir=tmp_path, user_config_dir=tmp_path / "none")
    assert config.retrieval.remote_reranker_url == ""
    assert config.retrieval.top_k == 20
