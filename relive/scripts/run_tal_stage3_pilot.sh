#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 2 || $# -gt 3 ]]; then
  echo "Usage: run_tal_stage3_pilot.sh OUT PHYSICAL_GPU [smoke|pilot|all]" >&2
  exit 2
fi
out=$(realpath "$1")
mode=${3:-all}
case "$mode" in smoke|pilot|all) ;; *) exit 2 ;; esac
root=$(cd "$(dirname "$0")/.." && pwd)
export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"
frames=${TAL_FRAME_ROOT:-/mnt/hdd3/huihui/hh_datas/MedVidU/valdata}
config="$root/configs/qwen35_9b_hypothesis_graph_stage2_v3_1.yaml"
gpu=$(nvidia-smi -i "$2" --query-gpu=uuid --format=csv,noheader)
test -n "$gpu"
test -s "$out/stage2_frozen/manifest.json"
test -s "$out/public_runtime/runtime_manifest.jsonl"
timestamp_args=()
if [[ -n "${TAL_TIMESTAMP_MANIFEST:-}" ]]; then
  timestamp_args=(--timestamp-manifest "$TAL_TIMESTAMP_MANIFEST")
fi
for scope in smoke pilot; do
  if [[ "$mode" != all && "$mode" != "$scope" ]]; then
    continue
  fi
  folder="$out/$scope"
  mkdir -p "$folder"
  if [[ ! -f "$folder/media/manifest.json" ]]; then
    CUDA_VISIBLE_DEVICES="" python -u -m relive.tal_stage3 media \
      --freeze-dir "$out/stage2_frozen" --runtime "$out/public_runtime/runtime_manifest.jsonl" \
      --scope "$scope" --frame-root "$frames" "${timestamp_args[@]}" --output-dir "$folder/media"
  fi
  args=(--freeze-dir "$out/stage2_frozen" --media-dir "$folder/media")
  smoke_gate=()
  if [[ "$scope" == pilot ]]; then
    smoke_gate=(--smoke-evaluation "$out/smoke/evaluation")
  fi
  if [[ ! -f "$folder/run/manifest.json" ]]; then
    CUDA_VISIBLE_DEVICES="$gpu" python -u -m relive.tal_stage3 run "${args[@]}" \
      --config "$config" --cache-dir "$out/cache" "${smoke_gate[@]}" --progress --output-dir "$folder/run"
  fi
  if [[ ! -f "$folder/replay/manifest.json" ]]; then
    CUDA_VISIBLE_DEVICES="" python -u -m relive.tal_stage3 replay "${args[@]}" \
      --config "$config" --cache-dir "$out/cache" --run-dir "$folder/run" --output-dir "$folder/replay"
  fi
  if [[ ! -f "$folder/evaluation/manifest.json" ]]; then
    CUDA_VISIBLE_DEVICES="" python -u -m relive.tal_stage3 evaluate "${args[@]}" --run-dir "$folder/run" \
      --replay-dir "$folder/replay" --output-dir "$folder/evaluation"
  fi
  if [[ "$scope" == smoke ]]; then
    python - "$folder/evaluation/stage3_evaluation.json" <<'PY'
import json
import sys
with open(sys.argv[1], encoding="utf-8") as stream:
    report = json.load(stream)
if report["engineering_gate"] != "PASS" or report["synthetic_test"]:
    raise SystemExit("REAL_TAL_STAGE3_SMOKE_GATE_FAILED")
PY
  fi
done
