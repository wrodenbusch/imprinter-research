#!/usr/bin/env bash
# List files changed since BASE outside the research agent's editable paths; exit 1 if any.
# Covers committed, staged, unstaged, untracked and ignored files, with renames shown as a
# deletion plus an addition (so moving a file out of a read-only path is caught).
# Usage (on the campaign branch): campaigns/protein-cath42-ft-codex/audit_writes.sh <BASE-commit>
set -euo pipefail
base="${1:?usage: audit_writes.sh BASE}"
cd "$(git rev-parse --show-toplevel)"
allowed='^campaigns/protein-cath42-ft-codex/(proposals/|components/|notes\.md$|results\.tsv$)'
bad=$( { git diff --no-renames --name-only "$base"            # working tree + index vs BASE
         git diff --no-renames --name-only --cached "$base"   # staged vs BASE
         git ls-files --others --exclude-standard              # untracked
         git ls-files --others --ignored --exclude-standard    # ignored (caches, logs)
       } | grep -Ev '(^|/)__pycache__/' | sort -u | grep -Ev "$allowed" || true)
if [ -n "$bad" ]; then
  echo "outside the agent's editable paths:"; echo "$bad"; exit 1
fi
echo "audit clean: every change since $base is under proposals/, components/ or notes.md"
