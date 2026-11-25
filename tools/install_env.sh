#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd "$(dirname "$0")/.." && pwd)"
: "${SOURCES_ROOT:=$repo_root/third_party}"
python3 -m pip install -r "$repo_root/requirements-training.txt"
for source_name in Megatron-LM MindSpeed MindSpeed-LLM; do
  python3 -m pip install --no-deps --no-build-isolation -e "$SOURCES_ROOT/$source_name"
done
