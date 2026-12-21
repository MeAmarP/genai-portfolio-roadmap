#!/usr/bin/env bash
# Sparse-clone FlyBot (private repo) into redteam-framework/.flybot/ (gitignored). Needs `gh auth login`.
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="$PROJECT_ROOT/.flybot/repo"
if [ -d "$DEST/.git" ]; then
  git -C "$DEST" pull --ff-only
else
  mkdir -p "$PROJECT_ROOT/.flybot"
  gh repo clone MeAmarP/meamarp-blogs "$DEST" -- --depth 1 --filter=blob:none --sparse
fi
git -C "$DEST" sparse-checkout set ai_security/agent
echo "FlyBot parent dir: $DEST/ai_security"
