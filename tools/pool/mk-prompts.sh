#!/usr/bin/env bash
# Build the long prompt of the unified-expert-pool runs from documents at a pinned
# commit, so that editing the documents later does not change the prompt.
# Usage: tools/pool/mk-prompts.sh [out-file]   (run from the repository root)
set -euo pipefail
rev=4d0b3cdc
out=${1:-build/pool/prompts/long.txt}
mkdir -p "$(dirname "$out")"
{
  git show "$rev:docs/currentstate.md"
  git show "$rev:docs/plans/llama-server-integration.md"
  git show "$rev:docs/plans/llama-server-integration-results.md"
} > "$out"
wc -c "$out"
