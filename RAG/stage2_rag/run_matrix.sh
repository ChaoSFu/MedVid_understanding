#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 || $# -gt 4 ]]; then
  printf 'Usage: bash %s PREFLIGHT_DIR OUTPUT_DIR CACHE_DIR [LIMIT]\n' "$0" >&2
  exit 2
fi

matrix_preflight=$1
matrix_output=$2
matrix_cache=$3
matrix_limit=()
if [[ $# == 4 ]]; then
  matrix_limit=(--limit "$4")
fi
matrix_repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
cd "$matrix_repo"
matrix_python=${STAGE2_RAG_PYTHON:-python}

for matrix_arm in 00 10 01 11; do
  common_args=(--preflight-dir "$matrix_preflight" --arm "$matrix_arm" --cache-dir "$matrix_cache")
  "$matrix_python" -u -m RAG.stage2_rag run "${common_args[@]}" ${matrix_limit[@]+"${matrix_limit[@]}"} \
    --output-dir "$matrix_output/run/$matrix_arm" --resume
  if [[ ! -f "$matrix_output/replay/$matrix_arm/cache_replay_audit.json" ]]; then
    "$matrix_python" -m RAG.stage2_rag replay "${common_args[@]}" ${matrix_limit[@]+"${matrix_limit[@]}"} \
      --run-dir "$matrix_output/run/$matrix_arm" --output-dir "$matrix_output/replay/$matrix_arm"
  fi
done

if [[ ! -f "$matrix_output/comparison/comparison.json" ]]; then
  "$matrix_python" -m RAG.stage2_rag compare --preflight-dir "$matrix_preflight" \
    --run-root "$matrix_output/run" --output-dir "$matrix_output/comparison"
fi
