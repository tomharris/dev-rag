import json

import pytest

from devrag.eval_mining import mine_edit_cases


def _write_jsonl(path, entries):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for e in entries:
            f.write(json.dumps(e) + "\n")


def _user(content, cwd, **extra):
    return {"type": "user", "cwd": cwd, "timestamp": "2026-11-01T10:00:00Z",
            "message": {"role": "user", "content": content}, **extra}


def _assistant(blocks, cwd):
    return {"type": "assistant", "cwd": cwd, "timestamp": "2026-11-01T10:00:01Z",
            "message": {"role": "assistant", "content": blocks}}


def _text(t):
    return {"type": "text", "text": t}


def _edit(path, tool="Edit"):
    return {"type": "tool_use", "id": "toolu_x", "name": tool, "input": {"file_path": str(path)}}


def _tool_result():
    return {"type": "user", "message": {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "toolu_x", "content": "ok"}]}}


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repos" / "app"
    for rel in ("src/auth.py", "src/billing.py", "CLAUDE.md"):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text("x")
    return root


@pytest.fixture
def logs(tmp_path):
    return tmp_path / "logs"


def _mine(logs, repo, **kw):
    return mine_edit_cases(logs, {"app": str(repo)}, **kw)


def test_pairs_each_prompt_with_the_files_edited_before_the_next_prompt(logs, repo):
    cwd = str(repo)
    _write_jsonl(logs / "proj" / "s1.jsonl", [
        _user("fix the login bug", cwd),
        _assistant([_text("Fixing auth."), _edit(repo / "src/auth.py")], cwd),
        _tool_result(),
        _assistant([_edit(repo / "src/auth.py")], cwd),
        _user("now the invoice rounding", cwd),
        _assistant([_edit(repo / "src/billing.py")], cwd),
    ])
    cases = _mine(logs, repo)
    assert [(c["query"], c["repo"], c["expected_files"]) for c in cases] == [
        ("fix the login bug", "app", ["src/auth.py"]),
        ("now the invoice rounding", "app", ["src/billing.py"]),
    ]


def test_captures_surrounding_assistant_text_as_rewrite_context(logs, repo):
    cwd = str(repo)
    _write_jsonl(logs / "proj" / "s1.jsonl", [
        _user("look at auth", cwd),
        _assistant([_text("Tokens expire after an hour. Should I fix it?")], cwd),
        _user("yes", cwd),
        _assistant([_text("Adding a refresh flow."), _edit(repo / "src/auth.py"), _text("Done.")], cwd),
    ])
    [case] = _mine(logs, repo)
    assert case["query"] == "yes"
    assert case["prev_assistant"] == "Tokens expire after an hour. Should I fix it?"
    assert case["plan_text"] == "Adding a refresh flow."


def test_edits_after_a_skipped_prompt_are_not_credited_to_the_previous_prompt(logs, repo):
    cwd = str(repo)
    _write_jsonl(logs / "proj" / "s1.jsonl", [
        _user("fix the login bug", cwd),
        _assistant([_edit(repo / "src/auth.py")], cwd),
        _user("<command-name>/commit</command-name>", cwd),
        _assistant([_edit(repo / "src/billing.py")], cwd),
        _user("/review", cwd),
        _assistant([_edit(repo / "src/billing.py")], cwd),
    ])
    assert [c["expected_files"] for c in _mine(logs, repo)] == [["src/auth.py"]]


def test_ignores_sidechain_turns(logs, repo):
    cwd = str(repo)
    _write_jsonl(logs / "proj" / "s1.jsonl", [
        _user("subagent brief", cwd, isSidechain=True),
        _assistant([_edit(repo / "src/auth.py")], cwd),
    ])
    assert _mine(logs, repo) == []


def test_drops_edits_outside_registered_repos_missing_files_and_doc_noise(logs, repo, tmp_path):
    cwd = str(repo)
    _write_jsonl(logs / "proj" / "s1.jsonl", [
        _user("tidy things", cwd),
        _assistant([
            _edit(tmp_path / "elsewhere" / "notes.py"),
            _edit(repo / "src/deleted_since.py"),
            _edit(repo / "CLAUDE.md"),
        ], cwd),
    ])
    assert _mine(logs, repo) == []


def test_ignores_write_since_a_file_created_that_turn_was_not_retrievable_when_asked(logs, repo):
    cwd = str(repo)
    _write_jsonl(logs / "proj" / "s1.jsonl", [
        _user("add billing", cwd),
        _assistant([_edit(repo / "src/billing.py", tool="Write")], cwd),
    ])
    assert _mine(logs, repo) == []


def test_maps_worktree_paths_to_the_registered_repo(logs, repo, tmp_path):
    worktree = tmp_path / "worktrees" / "ticket-1"
    cwd = str(worktree)
    _write_jsonl(logs / "proj" / "s1.jsonl", [
        _user("fix the login bug", cwd),
        _assistant([_edit(worktree / "src/auth.py")], cwd),
    ])
    [case] = _mine(logs, repo)
    assert (case["repo"], case["expected_files"]) == ("app", ["src/auth.py"])


def test_drops_prompts_whose_edits_span_repos(logs, repo, tmp_path):
    other = tmp_path / "repos" / "lib"
    (other / "core.py").parent.mkdir(parents=True)
    (other / "core.py").write_text("x")
    cwd = str(repo)
    _write_jsonl(logs / "proj" / "s1.jsonl", [
        _user("rename the helper everywhere", cwd),
        _assistant([_edit(repo / "src/auth.py"), _edit(other / "core.py")], cwd),
    ])
    assert mine_edit_cases(logs, {"app": str(repo), "lib": str(other)}) == []


def test_drops_prompts_that_edit_more_files_than_the_cap(logs, repo):
    cwd = str(repo)
    _write_jsonl(logs / "proj" / "s1.jsonl", [
        _user("refactor", cwd),
        _assistant([_edit(repo / "src/auth.py"), _edit(repo / "src/billing.py")], cwd),
    ])
    assert _mine(logs, repo, max_files=1) == []
    assert len(_mine(logs, repo, max_files=2)) == 1


def test_missing_logs_dir_yields_no_cases(tmp_path, repo):
    assert mine_edit_cases(tmp_path / "nope", {"app": str(repo)}) == []
