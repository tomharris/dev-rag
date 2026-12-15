from __future__ import annotations

from contextlib import contextmanager, ExitStack
from pathlib import Path
from urllib.parse import quote

try:
    import fcntl
except ImportError:  # Windows: no locking
    fcntl = None

LOCK_DIR = Path("~/.local/share/devrag/locks")


def _open(repo: str, kind: str):
    lock_dir = LOCK_DIR.expanduser()
    lock_dir.mkdir(parents=True, exist_ok=True)
    return open(lock_dir / f"{quote(repo, safe='')}.{kind}", "w")


@contextmanager
def repo_lock(repo: str):
    """Hold *repo*'s indexing lock, waiting for any other indexing run."""
    with _open(repo, "run") as run:
        if fcntl:
            fcntl.flock(run, fcntl.LOCK_EX)
        yield


@contextmanager
def queued_repo_lock(repo: str):
    """Like `repo_lock`, but yield False at once if another caller is already waiting.

    The waiter starts after the current run ends, so it also covers whatever
    triggered this call.
    """
    with ExitStack() as stack, _open(repo, "pending") as pending, _open(repo, "run") as run:
        if fcntl:
            try:
                fcntl.flock(pending, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                yield False
                return
        stack.enter_context(writer_lock())
        if fcntl:
            fcntl.flock(run, fcntl.LOCK_EX)
            fcntl.flock(pending, fcntl.LOCK_UN)
        yield True


def writer_lock():
    """Acquire before repo and source locks. Queue admission alone may precede it."""
    from filelock import FileLock

    directory = LOCK_DIR.expanduser()
    directory.mkdir(parents=True, exist_ok=True)
    return FileLock(directory / "index.writer")


def serialized_write(operation):
    from functools import wraps

    @wraps(operation)
    def run(*args, **kwargs):
        with writer_lock():
            return operation(*args, **kwargs)

    return run
