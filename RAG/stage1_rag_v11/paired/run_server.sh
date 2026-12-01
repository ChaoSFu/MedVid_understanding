#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 3 ]]; then
  printf 'Usage: bash %s STUDY_DIR ORIGINAL_BATCH_DIR ORIGINAL_INDEX_DIR\n' "$0" >&2
  exit 2
fi

study_dir=$(cd "$1" && pwd -P)
source_batch=$(cd "$2" && pwd -P)
source_index=$(cd "$3" && pwd -P)
repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd -P)
cd "$repo_root"
export PYTHONPATH="$repo_root/relive/src${PYTHONPATH:+:$PYTHONPATH}"
paired_python=${PAIRED_PYTHON:-python}
module=RAG.stage1_rag_v11.paired

bindings=(
  --cohort-dir "$study_dir/cohort"
  --source-preflight "$source_batch/preflight"
  --source-run "$source_batch/run"
  --index-dir "$source_index"
  --cache-dir "$study_dir/baseline_cache"
)

"$paired_python" -m "$module" baseline "${bindings[@]}" --output-dir "$study_dir/baseline" --resume

if [[ ! -s "$study_dir/replay/cache_replay_audit.json" ]]; then
  "$paired_python" -m "$module" replay "${bindings[@]}" \
    --baseline-dir "$study_dir/baseline" --output-dir "$study_dir/replay"
fi

if [[ ! -s "$study_dir/review/manifest.json" ]]; then
  "$paired_python" -m "$module" prepare-review --cohort-dir "$study_dir/cohort" \
    --baseline-dir "$study_dir/baseline" --output-dir "$study_dir/review"
fi
