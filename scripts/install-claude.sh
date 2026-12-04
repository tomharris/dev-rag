#!/usr/bin/env bash
# Install this repo's Claude Code skills, commands and rag-first hook at the user level.
# Skills and commands are symlinked, so later repo changes need no reinstall. Idempotent.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CLAUDE_DIR="${CLAUDE_CONFIG_DIR:-$HOME/.claude}"
SETTINGS="$CLAUDE_DIR/settings.json"
HOOK="$REPO/.claude/hooks/rag_first_nudge.py"

command -v jq >/dev/null || { echo "jq is required" >&2; exit 1; }

link() {
  local src="$1" dest="$2"
  # Keep a real copy, outside skills/ where Claude Code would still load it.
  if [[ -e "$dest" && ! -L "$dest" ]]; then
    local backup="$CLAUDE_DIR/backups/devrag-install-$(date +%s)"
    mkdir -p "$backup"
    mv "$dest" "$backup/"
    echo "moved $dest to $backup/"
  fi
  ln -sfn "$src" "$dest"
  echo "linked $dest"
}

mkdir -p "$CLAUDE_DIR/skills" "$CLAUDE_DIR/commands"
for skill in "$REPO"/.claude/skills/*/; do
  skill="${skill%/}"
  link "$skill" "$CLAUDE_DIR/skills/$(basename "$skill")"
done
for cmd in "$REPO"/.claude/commands/*.md; do
  link "$cmd" "$CLAUDE_DIR/commands/$(basename "$cmd")"
done

# The hook runs a 20s devrag search, so its timeout must exceed that.
[[ -f "$SETTINGS" ]] || echo '{}' > "$SETTINGS"
tmp="$(mktemp)"
jq --arg cmd "python3 $HOOK" '
  .hooks.UserPromptSubmit = (
    [(.hooks.UserPromptSubmit // [])[]
      | .hooks |= map(select(.command | test("rag_first_nudge\\.py") | not))
      | select(.hooks | length > 0)]
    + [{hooks: [{type: "command", command: $cmd, timeout: 30}]}]
  )' "$SETTINGS" > "$tmp"
if cmp -s "$tmp" "$SETTINGS"; then
  rm "$tmp"
  echo "hook already registered in $SETTINGS"
else
  cp "$SETTINGS" "$SETTINGS.bak"
  mv "$tmp" "$SETTINGS"
  echo "registered hook in $SETTINGS (previous copy: $SETTINGS.bak)"
fi

echo "Restart Claude Code to load the changes."
