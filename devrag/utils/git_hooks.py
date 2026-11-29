from __future__ import annotations

import re
import shlex
import subprocess
from pathlib import Path

HOOK_NAMES = ("post-commit", "post-merge", "post-rewrite")

_BEGIN = "# >>> devrag >>>"
_END = "# <<< devrag <<<"
_BLOCK = re.compile(rf"{re.escape(_BEGIN)}\n.*?{re.escape(_END)}\n", re.DOTALL)
_SHELL_SHEBANG = re.compile(r"#!\s*(/usr/bin/env\s+)?\S*\b(sh|bash|dash|zsh|ksh)\b")
_NEW_HOOK = "#!/bin/sh\n"


def _block(devrag: str) -> str:
    # Git exports GIT_DIR/GIT_INDEX_FILE to hooks, which would point the
    # refresh's own git calls at a temporary index. It runs from $HOME so the
    # config matches a cron `index refresh`, not the repo's .devrag.yaml.
    return f"""{_BEGIN}
(
  unset $(git rev-parse --local-env-vars)
  top=$(git rev-parse --show-toplevel) || exit 0
  mkdir -p "$HOME/.local/share/devrag" && cd "$HOME" || exit 0
  nohup {shlex.quote(devrag)} index refresh --path "$top" \\
    >>"$HOME/.local/share/devrag/refresh-hook.log" 2>&1 </dev/null &
) || true
{_END}
"""


def _git(repo: Path, *args: str) -> Path:
    out = subprocess.run(["git", "-C", str(repo), "rev-parse", *args],
                         capture_output=True, text=True, check=True).stdout.strip()
    return (repo / out).resolve()


def _hooks_dir(repo: Path) -> Path:
    """The repo's own hooks directory, or ValueError if hooks live elsewhere."""
    try:
        hooks = _git(repo, "--git-path", "hooks")
        git_dir = _git(repo, "--git-common-dir")
    except (subprocess.CalledProcessError, OSError):
        raise ValueError(f"{repo} is not a git repository") from None
    if not hooks.is_relative_to(git_dir):
        raise ValueError(f"core.hooksPath points to {hooks}, which other checkouts may share; "
                         "add the hook there yourself")
    return hooks


def install_hooks(repo: Path, devrag: str) -> list[tuple[str, str]]:
    """Install the refresh hooks, returning ``(hook name, outcome)`` pairs."""
    hooks = _hooks_dir(repo)
    hooks.mkdir(exist_ok=True)
    return [(name, _install(hooks / name, _block(devrag))) for name in HOOK_NAMES]


def _install(path: Path, block: str) -> str:
    if path.is_symlink():
        return "skipped: existing hook is a symlink"
    if not path.exists():
        path.write_text(_NEW_HOOK + block)
        path.chmod(0o755)
        return "installed"
    text = path.read_text(errors="surrogateescape")
    if _BLOCK.search(text):
        new = _BLOCK.sub(lambda _: block, text)
    else:
        if not path.stat().st_mode & 0o100:
            return "skipped: existing hook is disabled (not executable)"
        shebang, _, rest = text.partition("\n")
        if not _SHELL_SHEBANG.match(shebang):
            return "skipped: existing hook is not a shell script"
        # At the top, so an early `exit` or `exec` can't bypass it.
        new = f"{shebang}\n{block}{rest}"
    path.write_text(new, errors="surrogateescape")
    return "installed"


def uninstall_hooks(repo: Path) -> list[tuple[str, str]]:
    """Remove the refresh hooks, leaving any other hook code in place."""
    hooks = _hooks_dir(repo)
    removed = []
    for name in HOOK_NAMES:
        path = hooks / name
        if path.is_symlink() or not path.is_file():
            continue
        text = path.read_text(errors="surrogateescape")
        rest = _BLOCK.sub("", text)
        if rest == text:
            continue
        if rest == _NEW_HOOK:
            path.unlink()
        else:
            path.write_text(rest, errors="surrogateescape")
        removed.append((name, "removed"))
    return removed
