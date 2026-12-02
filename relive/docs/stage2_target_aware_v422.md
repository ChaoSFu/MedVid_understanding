# ReliVE Stage 2 V4.2.2

V4.2.2 uses the same frozen TAL and Dense Captioning cohort and one generation call per eligible question. Hypotheses remain `UNVERIFIED` and `NOT_SEARCHED`.

The model puts each claim in one of the type arrays in `claims`. The array key supplies the canonical `type`. Candidate fields and the raw response are audited. Invalid fields stay in the diagnostics. The model can express an abstention using empty `claims` and a valid `unresolved_targets` entry. An empty plan with neither claims nor a valid abstention is recorded separately.

If all emitted candidates fail their claim schema, the run records `ALL_CLAIMS_SCHEMA_INVALID` for that question and fails its engineering gate. Candidate-level schema errors in a partially valid plan also appear in the report. Check `missing_claim_field_counts` in `ablation_metrics.json` and the per-claim fields in `audit/claim_schema.jsonl`.

Explicit sequences such as “followed immediately by” and the existing `MULTI_PREDICATE_REVIEW` flag hold a primary claim for review. It stays visible in the audit and contributes zero to structural target coverage until it is resolved. General connective warnings remain advisory.

## Server setup

Use the existing V4.2 result root as `V42_OUT` and the existing V4.2.1 result root as `V421_OUT`. If the variables were lost, locate the two manifests and set each variable to the prior experiment root.

```bash
V422_RESULTS=/mnt/hdd3/huihui/MedVid_understanding/relive_output/real
find "$V422_RESULTS" -type f \( \
  -path '*/stage2_target_aware_v42_*/smoke6/frozen/manifest.json' -o \
  -path '*/stage2_target_aware_v421_*/run/manifest.json' \
\) -print
```

Run the following in Bash with the original Conda environment and model configuration.

```bash
conda activate MedVidU-cu124
V422_REPO=/home/huihui/codes/MedVid_understanding
V422_CODE=/home/huihui/codes/MedVid_understanding_stage2_v422
git -C "$V422_REPO" fetch origin codex/relive-stage2-v422
git -C "$V422_REPO" worktree add --detach "$V422_CODE" FETCH_HEAD
cd "$V422_CODE"
export PYTHONPATH="$V422_CODE/relive/src"
export PYTHONDONTWRITEBYTECODE=1

V422_RESULTS=/mnt/hdd3/huihui/MedVid_understanding/relive_output/real
V422_CONFIG="${V421_CONFIG:-$V422_CODE/relive/configs/qwen35_9b_stage2_v41.yaml}"
V422_GPU=${V421_GPU:-0}
V422_OUT=$(mktemp -d "$V422_RESULTS/stage2_target_aware_v422_XXXXXX")
V422_ARGS=(--cohort-dir "$V42_OUT/smoke6/frozen" --baseline-run-dir "$V421_OUT/run" --config "$V422_CONFIG")
declare -p V42_OUT V421_OUT V422_CODE V422_CONFIG V422_GPU V422_OUT V422_ARGS > "$V422_OUT/paths.sh"
ls -l "$V42_OUT/smoke6/frozen/manifest.json" "$V421_OUT/run/manifest.json" "$V422_CONFIG"
printf 'V422_OUT=%s\n' "$V422_OUT"
```

## Audit the saved six responses

This uses sealed V4.2.1 outputs. It loads no model and opens no cache.

```bash
CUDA_VISIBLE_DEVICES="" python -m relive.stage2_target_aware_v422 audit \
  "${V422_ARGS[@]}" --output-dir "$V422_OUT/historical_audit"
```

For the shared smoke6, expect `status=COMPLETE`, historical `engineering_gate=FAIL`, one `ALL_CLAIMS_SCHEMA_INVALID` sample and `missing_claim_field_counts={"type":8}`. Question 2790 moves from 7/7 to 4/7 under the revised structural gate. The report records the old and revised columns separately.

## Generate on the same six questions and replay

Set `V422_GPU` to a free physical GPU before running. For a fresh cache, expect six new model calls and no additional calls for C or the old-response comparison.

```bash
nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv
CUDA_VISIBLE_DEVICES="$V422_GPU" python -m relive.stage2_target_aware_v422 run \
  "${V422_ARGS[@]}" --cache-dir "$V422_OUT/cache" --output-dir "$V422_OUT/run" && \
CUDA_VISIBLE_DEVICES="" python -m relive.stage2_target_aware_v422 replay \
  "${V422_ARGS[@]}" --cache-dir "$V422_OUT/cache" \
  --run-dir "$V422_OUT/run" --output-dir "$V422_OUT/replay"
```

Read `run/ablation_comparison.html` or `run/target_comparison.jsonl`. Compare `C_v421_under_v422` with `C_v422` using the revised gate for both. Check the top-level engineering gate as well as the claim-level schema audit. Exact replay records six cache hits, zero new calls and zero cache writes in `replay/audit/cache_replay.json`.
