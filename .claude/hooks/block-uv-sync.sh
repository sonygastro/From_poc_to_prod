#!/usr/bin/env bash
# PreToolUse (Bash): refuse `uv sync` without the dl extra. A bare `uv sync`
# uninstalls torch/transformers, and the API then drops BERT without any error.
set -euo pipefail

command=$(jq -r '.tool_input.command // ""')

# Check each sub-command separately, so `uv sync --extra dl && uv sync` is caught.
while IFS= read -r segment; do
  if grep -Eq '(^|[^[:alnum:]_-])uv[[:space:]]+sync([[:space:]]|$)' <<<"$segment" \
    && ! grep -Eq -- '--all-extras|--extra[[:space:]=]+dl([[:space:]]|$)' <<<"$segment"; then
    echo "Utilise make install : uv sync seul désinstalle torch, et l'API ignore alors BERT sans erreur." >&2
    exit 2
  fi
done < <(sed -E 's/(&&|\|\||;|\|)/\n/g' <<<"$command")

exit 0
