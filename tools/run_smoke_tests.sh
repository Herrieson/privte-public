#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export PYTHONPATH="$ROOT/code:$ROOT/code/pipeline${PYTHONPATH:+:$PYTHONPATH}"

uv run python code/scripts/audit_privacy_evidence.py \
  data/examples/synthetic_evidence.jsonl \
  --strict-release

uv run python -m compileall -q code tools

for test_file in code/tests/test_*.py; do
  uv run python "$test_file"
done

uv run python tools/audit_release.py
