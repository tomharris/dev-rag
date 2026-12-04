---
description: Use when asking why code changed or was written a certain way - searches PR descriptions, diffs and review comments via DevRAG, which git log and grep cannot reach.
model: haiku
allowed-tools: mcp__devrag__search
---

Search DevRAG for PR history related to: $ARGUMENTS

Use scope "prs" to focus on pull request history.
Show PR numbers, titles, and relevant excerpts.
Highlight review comments that explain the reasoning behind changes.
