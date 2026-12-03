# ReliVE Stage 2 V4.2.4

V4.2.4 uses the V4.2.2 typed result schema and its semantic coverage gate. A token mask constrains generation to compact JSON with lexicographically ordered object members. The three required root keys are `claims`, `requirement_issues`, and `unresolved_targets`. The five claim-type keys and both metadata item shapes are enforced during decoding. EOS is available after the root closes. Strict parsing and schema validation independently check the returned text and stopping metadata.

The run consumes the existing frozen cohort and uses the same one-attempt, text-only model configuration. It records each raw response and its decoder evidence in `B_v424.jsonl`. `C_v424_gate.jsonl` records the same response under the existing coverage gate. Structural coverage describes candidate admissibility, and semantic quality is `NOT_REVIEWED`. `batch_summary.json` records coverage, failures, and usage. V4.2.4 has a dedicated cache identity. Replay verifies both JSONL files byte-for-byte and reports zero new model calls and zero cache writes.

## Server setup

Use Bash on the GPU server. Set `OLD_DEV` to the completed V4.2.3 dev90 experiment root. In a fresh terminal, the following lookup selects the frozen manifest reported by the original run.

```bash
source /home/huihui/miniconda3/etc/profile.d/conda.sh
conda activate MedVidU-cu124

RESULTS=/mnt/hdd3/huihui/MedVid_understanding/relive_output/real
OLD_DEV=$(python - "$RESULTS" <<'PY'
import json
import sys
from pathlib import Path

expected = "b413294226022e0813110f645e918d0b03b664d03f516c90ae2a38f0d90ef6f8"
for path in sorted(Path(sys.argv[1]).glob("stage2_v423_dev90_*/frozen/manifest.json")):
    if json.loads(path.read_bytes()).get("manifest_sha256") == expected:
        print(path.parent.parent)
        break
else:
    raise SystemExit("Set OLD_DEV to the original V4.2.3 dev90 experiment root.")
PY
) && source "$OLD_DEV/paths.sh"

REPO=/home/huihui/codes/MedVid_understanding
V424_CODE=/home/huihui/codes/MedVid_understanding_stage2_v424
git -C "$REPO" fetch origin codex/relive-stage2-v424 && {
  test -e "$V424_CODE/.git" || git -C "$REPO" worktree add --detach "$V424_CODE" FETCH_HEAD
}

export PYTHONPATH="$V424_CODE/relive/src"
export PYTHONDONTWRITEBYTECODE=1
V424_BATCH=relive.stage2_target_aware_v424.batch
V424_OUT=$(mktemp -d "$RESULTS/stage2_v424_dev90_XXXXXX")
V424_ARGS=(--cohort-dir "$OLD_DEV/frozen" --config "$V422_CONFIG" --cache-dir "$V424_OUT/cache")
declare -p PYTHONPATH V424_BATCH V424_OUT V424_ARGS OLD_DEV V422_CONFIG > "$V424_OUT/paths.sh"
printf 'V424_OUT=%s\n' "$V424_OUT"
nvidia-smi --query-gpu=index,name,memory.free,utilization.gpu --format=csv
```

## Eight-question regression and replay

Choose the physical GPU index. The eight fixed indices come from the previously exported failures. The plan and replay run on CPU. A fresh regression run admits eight new model calls.

```bash
V424_GPU=0
CUDA_VISIBLE_DEVICES="" python -m "$V424_BATCH" plan --cohort-dir "$OLD_DEV/frozen" --subset failure8

CUDA_VISIBLE_DEVICES="$V424_GPU" python -u -m "$V424_BATCH" run "${V424_ARGS[@]}" \
  --subset failure8 --output-dir "$V424_OUT/smoke8" &&
CUDA_VISIBLE_DEVICES="" python -m "$V424_BATCH" replay "${V424_ARGS[@]}" \
  --subset failure8 --run-dir "$V424_OUT/smoke8" --output-dir "$V424_OUT/smoke8_replay"
```

Inspect both `batch_summary.json` files. The engineering checks are `engineering_gate=PASS`, `technical_failure_samples=0`, and `constraint_failure_samples=0`. An exact replay reports `exact_replay=PASS`, `cache_hits=8`, `model_calls_made=0`, and `cache_writes=0`. Coverage and abstentions are reported separately.

## Dev90 and full batch

Use the same V4.2.4 cache for dev90. When the eight regression attempts are present, dev90 has 88 logical calls, 8 cache hits, and 80 new calls. The `nohup` job runs generation followed by CPU replay. Its destination is a fresh directory.

```bash
nohup env V424_GPU="$V424_GPU" bash -c '
  set -e
  out=$1
  module=$2
  shift 2
  CUDA_VISIBLE_DEVICES="$V424_GPU" python -u -m "$module" run "$@" --output-dir "$out/dev90"
  CUDA_VISIBLE_DEVICES="" python -u -m "$module" replay "$@" \
    --run-dir "$out/dev90" --output-dir "$out/dev90_replay"
' _ "$V424_OUT" "$V424_BATCH" "${V424_ARGS[@]}" > "$V424_OUT/dev90.log" 2>&1 < /dev/null &
echo "$!" > "$V424_OUT/dev90.pid"
tail -f "$V424_OUT/dev90.log"
```

Read `dev90/batch_summary.json` and `dev90_replay/batch_summary.json` after completion. For the full TAL and Dense population, use the same `run` and `replay` commands with a frozen `full` cohort and a separate output root. The V4.2.3 batch CLI supplies `freeze --cohort full`, and V4.2.4 `plan` reports its scope and call ceiling. After interruption, rerun with the original frozen cohort, backend config, and V4.2.4 cache in a fresh output directory.
