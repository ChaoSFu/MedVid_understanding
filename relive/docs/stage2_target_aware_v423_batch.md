# ReliVE Stage 2 V4.2.3 batch experiments

This batch entry point uses the same V4.2.2 prompt, backend configuration, and coverage gate as smoke6. V4.2.3 applies the same output-envelope repairs to the saved responses. Stage 1 requirements come from the frozen RAG bank, with the no-RAG bank as the fallback for the same question. Stage 1 gets zero new calls.

| Cohort | TAL | Dense GPT | Dense Gemini | Total |
|---|---:|---:|---:|---:|
| `dev90` | 30 | 30 | 30 | 90 |
| `full` | 1,700 | 750 | 730 | 3,180 |

The `dev90` selection is the original seeded development cohort. `full` includes the smoke and development records as part of the complete population. Every question remains in the outputs. Each eligible question gets one logical call. A question without usable requirements or a complete target extraction keeps its skip reason. The preflight report gives the exact call ceiling before GPU work. Both cohorts use the public question export and frozen requirements, with zero GT, image, or certificate activity. Outputs remain unverified planning hypotheses.

## Restore the server environment

Run the commands in Bash. Set `V422_OUT` to the original smoke experiment root if the terminal was restarted. The files under `run` stay in place.

```bash
conda activate MedVidU-cu124
BATCH_RESULTS=/mnt/hdd3/huihui/MedVid_understanding/relive_output/real
find "$BATCH_RESULTS" -type f -path '*/stage2_target_aware_v422_*/run/manifest.json' -print
# Set V422_OUT to the matching experiment directory above run.
source "$V422_OUT/paths.sh"
source "$V42_OUT/paths.sh"

BATCH_CODE=/home/huihui/codes/MedVid_understanding_stage2_v423_batch
REPO=/home/huihui/codes/MedVid_understanding
BRANCH=codex/relive-stage2-v423-batch
git -C "$REPO" fetch origin "$BRANCH" &&
git -C "$REPO" worktree add --detach "$BATCH_CODE" FETCH_HEAD

export PYTHONPATH="$BATCH_CODE/relive/src"
export PYTHONDONTWRITEBYTECODE=1
BATCH_CONFIG="$V422_CONFIG"
ls -l "$BATCH_CONFIG" "$V42_RAG_PLANS" "$V42_PLAIN_BANK" "$V42_OUT/target_extraction/manifest.json"
nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv
```

## Freeze and launch

The function writes `plan.json` before launching the GPU job. The second argument is the physical GPU index. Each launch gets its own frozen inputs and cache.

```bash
start_relive_batch() {
  local cohort="$1" gpu="$2"
  BATCH_EXP=$(mktemp -d "$BATCH_RESULTS/stage2_v423_${cohort}_XXXXXX") || return 1
  CUDA_VISIBLE_DEVICES="" python -m relive.stage2_target_aware_v423.batch freeze \
    --extraction-dir "$V42_OUT/target_extraction" \
    --plain-bank "$V42_PLAIN_BANK" --rag-plans "$V42_RAG_PLANS" \
    --cohort "$cohort" --output-dir "$BATCH_EXP/frozen" \
    > "$BATCH_EXP/plan.json" || { cat "$BATCH_EXP/plan.json"; return 1; }
  declare -p BATCH_EXP BATCH_CONFIG PYTHONPATH > "$BATCH_EXP/paths.sh"
  nohup env CUDA_VISIBLE_DEVICES="$gpu" PYTHONUNBUFFERED=1 \
    python -m relive.stage2_target_aware_v423.batch run \
    --cohort-dir "$BATCH_EXP/frozen" --config "$BATCH_CONFIG" \
    --cache-dir "$BATCH_EXP/cache" --output-dir "$BATCH_EXP/run" \
    > "$BATCH_EXP/run.log" 2>&1 < /dev/null &
  echo "$!" > "$BATCH_EXP/run.pid"
  printf 'BATCH_EXP=%s\n' "$BATCH_EXP"
  cat "$BATCH_EXP/plan.json"
}

# Set the GPU argument to the free card identified above.
start_relive_batch dev90 0
tail -f "$BATCH_EXP/run.log"
```

Inspect the dev90 summary and replay before starting the full run. The full run uses the same entry point.

```bash
start_relive_batch full 0
tail -f "$BATCH_EXP/run.log"
```

The log prints the eligibility summary at startup. While the run is active, the number of raw JSON files in the dedicated cache gives the number of persisted attempts so far. Attempts can include technical failures.

```bash
RAW_DIR="$BATCH_EXP/cache/relive-stage2-target-aware-v422/real/raw"
if [ -d "$RAW_DIR" ]; then find "$RAW_DIR" -type f -name '*.json' | wc -l; fi
```

## Read the result and replay

Use the directory printed for the cohort of interest. In a new terminal, activate the same Conda environment and source that experiment's `paths.sh`. After a completed run, the following commands verify exact replay for both the original responses and the two normalization artifacts.

```bash
cat "$BATCH_EXP/run/batch_summary.json"
CUDA_VISIBLE_DEVICES="" python -m relive.stage2_target_aware_v423.batch replay \
  --cohort-dir "$BATCH_EXP/frozen" --config "$BATCH_CONFIG" \
  --cache-dir "$BATCH_EXP/cache" --run-dir "$BATCH_EXP/run" \
  --output-dir "$BATCH_EXP/replay" &&
cat "$BATCH_EXP/replay/batch_summary.json"
```

The run summary reports technical failures and structural target coverage by task. `audit/C_v422_normalized.jsonl` gives the accepted and review-required hypotheses and target bindings for each question. `audit/normalization_audit.jsonl` records the edits and hashes. `raw_run` retains the original artifacts. Replay reports `exact_replay=PASS`, zero model calls and zero cache writes. `normalized_engineering_gate` and `semantic_quality` report separate checks. Semantic review remains human work.

To continue an interrupted job, repeat the `run` command with the same frozen directory, model config and cache, and a fresh output directory such as `run_resume_1`. The validated cache entries are reused. Use that completed directory with `replay`. An optional `--baseline-run-dir` accepts a sealed V4.2.1 run with the identical cohort and backend. Use the same optional argument for replay.
