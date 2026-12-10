#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 2 || $# -gt 3 ]]; then
  echo "Usage: run_dense_event_planning.sh OUT PHYSICAL_GPU [smoke|dev|all]" >&2
  exit 2
fi
out=$(realpath "$1")
mode=${3:-all}
case "$mode" in smoke|dev|all) ;; *) exit 2 ;; esac
root=$(cd "$(dirname "$0")/.." && pwd)
export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"
config="$root/configs/qwen35_9b_hypothesis_graph_stage2_v3_1.yaml"
gpu=$(nvidia-smi -i "$2" --query-gpu=uuid --format=csv,noheader)
test -n "$gpu"
for scope in smoke dev; do
  if [[ "$mode" != all && "$mode" != "$scope" ]]; then
    continue
  fi
  test -f "$out/${scope}_inputs/manifest.json"
  folder="$out/$scope"
  mkdir -p "$folder"
  args=(--experiment-dir "$out/${scope}_inputs")
  smoke_gate=()
  if [[ "$scope" == dev ]]; then
    smoke_gate=(--smoke-evaluation "$out/smoke/evaluation")
  fi
  if [[ ! -f "$folder/run/manifest.json" ]]; then
    CUDA_VISIBLE_DEVICES="$gpu" python -u -m relive.dense_event_planning run "${args[@]}" \
      --config "$config" --cache-dir "$out/cache" "${smoke_gate[@]}" --progress --output-dir "$folder/run"
  fi
  if [[ ! -f "$folder/replay/manifest.json" ]]; then
    CUDA_VISIBLE_DEVICES="" python -u -m relive.dense_event_planning replay "${args[@]}" \
      --config "$config" --cache-dir "$out/cache" --run-dir "$folder/run" --output-dir "$folder/replay"
  fi
  if [[ ! -f "$folder/evaluation/manifest.json" ]]; then
    CUDA_VISIBLE_DEVICES="" python -u -m relive.dense_event_planning evaluate "${args[@]}" --run-dir "$folder/run" \
      --replay-dir "$folder/replay" --output-dir "$folder/evaluation"
  fi
  if [[ "$scope" == smoke ]]; then
    python - "$folder/evaluation/dense_stage2_metrics.json" <<'PY'
import json
import sys
with open(sys.argv[1], encoding="utf-8") as stream:
    report = json.load(stream)
if report["engineering_gate"] != "PASS" or report["synthetic_test"]:
    raise SystemExit("REAL_DENSE_STAGE2_SMOKE_GATE_FAILED")
PY
  fi
done
