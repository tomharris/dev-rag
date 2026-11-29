import os
import subprocess
import time

import pytest
from typer.testing import CliRunner

from devrag.cli import app
from devrag.stores.metadata_db import MetadataDB
from devrag.utils import locks
from devrag.utils.git_hooks import HOOK_NAMES, install_hooks, uninstall_hooks

runner = CliRunner()


@pytest.fixture
def home(tmp_dir, monkeypatch):
    path = tmp_dir / "home"
    path.mkdir()
    monkeypatch.setenv("HOME", str(path))
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", os.devnull)
    return path


@pytest.fixture
def repo(tmp_dir, home):
    path = tmp_dir / "my repo"
    path.mkdir()
    _git(path, "init", "-q")
    return path


@pytest.fixture
def devrag(tmp_dir):
    """A stand-in executable that records how the hook called it."""
    path = tmp_dir / "bin dir" / "devrag"
    path.parent.mkdir()
    log = tmp_dir / "calls"
    path.write_text(f'#!/bin/sh\nprintf "%s|%s|%s\\n" "$*" "$PWD" "$GIT_INDEX_FILE$GIT_DIR" > "{log}.tmp"\n'
                    f'mv "{log}.tmp" "{log}"\n')
    path.chmod(0o755)
    return path, log


def _git(repo, *args):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
                   cwd=repo, check=True, capture_output=True)


def _wait_for(path):
    deadline = time.monotonic() + 10
    while not path.exists():
        assert time.monotonic() < deadline, f"{path} never appeared"
        time.sleep(0.02)
    text = path.read_text()
    path.unlink()
    return text


def _commit_file(repo, name):
    (repo / name).write_text(name)
    _git(repo, "add", name)
    # Committing a path makes git export a temporary GIT_INDEX_FILE.
    _git(repo, "commit", "-q", "-m", name, "--", name)


def test_commit_merge_and_amend_refresh_the_repo(repo, home, devrag):
    exe, log = devrag
    install_hooks(repo, str(exe))
    expected = f"index refresh --path {repo.resolve()}|{home}|\n"
    _commit_file(repo, "a")
    assert _wait_for(log) == expected
    _git(repo, "checkout", "-q", "-b", "side")
    _commit_file(repo, "b")
    _wait_for(log)
    _git(repo, "checkout", "-q", "-")
    _git(repo, "merge", "-q", "side")
    assert _wait_for(log) == expected


def test_rewrite_hook_alone_refreshes_the_repo(repo, home, devrag):
    exe, log = devrag
    _commit_file(repo, "a")
    install_hooks(repo, str(exe))
    (repo / ".git/hooks/post-commit").unlink()
    _git(repo, "commit", "-q", "--amend", "-m", "new")
    assert _wait_for(log) == f"index refresh --path {repo.resolve()}|{home}|\n"


def test_existing_hook_still_runs_and_cannot_bypass_the_refresh(repo, devrag):
    exe, log = devrag
    hook = repo / ".git/hooks/post-commit"
    hook.parent.mkdir(exist_ok=True)
    hook.write_text("#!/usr/bin/env bash\nset -e\ntouch ran\nexit 0\n")
    hook.chmod(0o755)
    install_hooks(repo, str(exe))
    _commit_file(repo, "a")
    assert _wait_for(log).startswith("index refresh")
    assert (repo / "ran").exists()


def test_reinstall_replaces_the_block(repo):
    install_hooks(repo, "/old/devrag")
    install_hooks(repo, "/new/devrag")
    text = (repo / ".git/hooks/post-commit").read_text()
    assert text.count("index refresh") == 1
    assert "/new/devrag" in text and "/old/devrag" not in text


@pytest.mark.parametrize("body,mode,outcome", [
    ("#!/usr/bin/python3\nprint()\n", 0o755, "skipped: existing hook is not a shell script"),
    ("#!/bin/sh\necho hi\n", 0o644, "skipped: existing hook is disabled (not executable)"),
])
def test_unsupported_existing_hook_is_left_alone(repo, body, mode, outcome):
    hook = repo / ".git/hooks/post-commit"
    hook.parent.mkdir(exist_ok=True)
    hook.write_text(body)
    hook.chmod(mode)
    assert dict(install_hooks(repo, "devrag"))["post-commit"] == outcome
    assert hook.read_text() == body


def test_symlinked_hook_is_left_alone(repo, tmp_dir):
    target = tmp_dir / "shared"
    target.write_text("#!/bin/sh\n")
    target.chmod(0o755)
    (repo / ".git/hooks").mkdir(exist_ok=True)
    (repo / ".git/hooks/post-commit").symlink_to(target)
    assert dict(install_hooks(repo, "devrag"))["post-commit"] == "skipped: existing hook is a symlink"
    assert target.read_text() == "#!/bin/sh\n"


def test_shared_hooks_path_is_refused(repo):
    _git(repo, "config", "core.hooksPath", ".husky")
    with pytest.raises(ValueError, match="core.hooksPath"):
        install_hooks(repo, "devrag")
    assert not (repo / ".husky").exists()


def test_non_git_directory_is_refused(home, tmp_dir):
    (tmp_dir / "plain").mkdir()
    with pytest.raises(ValueError, match="not a git repository"):
        install_hooks(tmp_dir / "plain", "devrag")


def test_uninstall_restores_existing_hooks_and_deletes_its_own(repo):
    hook = repo / ".git/hooks/post-commit"
    hook.parent.mkdir(exist_ok=True)
    hook.write_text("#!/bin/sh\necho hi\n")
    hook.chmod(0o755)
    install_hooks(repo, "devrag")
    assert uninstall_hooks(repo) == [(name, "removed") for name in HOOK_NAMES]
    assert hook.read_text() == "#!/bin/sh\necho hi\n"
    assert not (repo / ".git/hooks/post-merge").exists()
    assert uninstall_hooks(repo) == []


def _register(home, repo):
    MetadataDB(str(home / ".local/share/devrag/metadata.db")).register_repo("api", str(repo))


def test_cli_installs_into_the_registered_repo(repo, home):
    _register(home, repo)
    result = runner.invoke(app, ["hooks", "install", str(repo)])
    assert (result.exit_code, result.stdout.splitlines()[0]) == (0, "api: post-commit: installed")
    assert (repo / ".git/hooks/post-commit").stat().st_mode & 0o100


@pytest.mark.parametrize("args", [["hooks", "install"], ["index", "refresh", "--path"]])
def test_cli_rejects_an_unregistered_path(repo, home, tmp_dir, args):
    _register(home, repo)
    result = runner.invoke(app, [*args, str(tmp_dir)])
    assert result.exit_code == 1
    assert "No registered repo contains" in result.output


def test_refresh_is_dropped_while_another_is_waiting(home):
    import fcntl
    with locks._open("a/b", "pending") as waiting:
        fcntl.flock(waiting, fcntl.LOCK_EX)
        with locks.queued_repo_lock("a/b") as acquired:
            assert acquired is False
        with locks.queued_repo_lock("other") as acquired:
            assert acquired is True


def test_running_refresh_leaves_room_for_one_to_queue(home):
    with locks.queued_repo_lock("a") as acquired:
        assert acquired is True
        assert (_is_locked("a", "run"), _is_locked("a", "pending")) == (True, False)
    assert _is_locked("a", "run") is False


def test_repo_lock_excludes_other_runs_of_that_repo(home):
    with locks.repo_lock("a"):
        assert (_is_locked("a", "run"), _is_locked("b", "run")) == (True, False)


def test_cli_drops_a_refresh_that_is_already_queued(repo, home):
    import fcntl
    _register(home, repo)
    with locks._open("api", "pending") as waiting:
        fcntl.flock(waiting, fcntl.LOCK_EX)
        result = runner.invoke(app, ["index", "refresh", "--path", str(repo)])
    assert (result.exit_code, result.stdout) == (0, "A refresh of api is already queued.\n")


def _is_locked(repo, kind):
    import fcntl
    with locks._open(repo, kind) as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False
