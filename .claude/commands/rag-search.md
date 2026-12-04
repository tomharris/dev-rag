---
description: Use for a semantic search of code, PR history, issues, Jira, Slite, Slack, docs and past sessions via DevRAG - how something works, where a concept lives, how components connect. Prefer over Grep/Bash grep unless looking up a known literal string.
model: haiku
allowed-tools: mcp__devrag__search
---

Search DevRAG for: $ARGUMENTS

Present results grouped by source type (code, PR, doc).
For code results, show the file path and relevant snippet.
For PR results, show the PR title, number, and relevant excerpt.
For doc results, show the document title and section.
