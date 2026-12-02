# ReliVE Stage 2 V4.2

V4.2 plans text-only unverified hypotheses for TAL, Dense Captioning GPT and Dense Captioning Gemini. The task label is a question-derived `EventTarget`. A claim is a candidate visual proposition. An `UNBOUND` output slot names downstream result fields and can represent zero or more instances of its event class. Observation and event instance binding happen after this experiment.

## Inputs and experimental controls

`extract` consumes the full Stage 1 RAG public question manifest. Each input is aligned by dataset hash, global record index, stable sample key, question hash and task. Targets preserve exact labels, source offsets and declared order. Distinct labels stay distinct. Repeated spellings retain both positions. Open questions receive `OPEN_EVENT_DISCOVERY` and ambiguous explicit declarations receive `TARGET_EXTRACTION_REVIEW_REQUIRED`. The public question protection rejects extra fields.

`freeze` chooses legal RAG requirements first, then legal no-RAG requirements for the same question. It records the fallback and preserves the requirement text and order. Questions with neither source keep `REQUIREMENTS_UNAVAILABLE`. A and B always share the same frozen question and requirement hashes. A uses the unchanged V4.1 prompt and validator. B generates with the new EventTarget-aware prompt. C audits the same B response once, with zero LLM calls. Both generation arms share the same checkpoint, chat template and greedy decoding. The real runner records prompt tokens from the adapter's existing input encoding. No independent RAG stage or model repair is run.

The fixed smoke uses global indices `0, 1, 2790, 2791, 3540, 3541`. The dev sample is 30 per task using seeded round-robin sampling over public data source, excluding the smoke questions and normalised duplicates. Exact video groups are unavailable in these public exports, so dev90 is a development cohort. The code checks source artifact hashes again before publishing. If an upstream manifest accompanies a bank, its recorded hash for the input is verified. A detached export is identified in the freeze report and has its file hash and row bindings checked. Prefer the original server run directory with its manifest when available.

## Gate and metrics

B validates the result instance, IDs, types, dependencies and forbidden numeric evidence bindings. C checks target membership, rejects clear compound propositions and output templates, and checks alternative target scope. Grounding relevance and same-scope alternative exclusivity still need review. Missing targets distinguish insufficient input, exhausted claim budget and missing structural candidates. Claim count is capped at `min(12, max(6, 2 * target_count))`. Every valid declared target stays in the audit even when this cap is reached.

`PLANNED` in C means each frozen target has at least one structurally eligible linked proposition and the target audit is consistent. Mere object presence, high-level restatements, unbound arguments and output slots do not satisfy that gate. The report leaves executable coverage blank pending review. The common lexical proxy has known false negatives and positives. A has no native event IDs and its structured coverage metrics are null. B's retained links are reported separately from C's structural coverage. All retained claims remain `UNVERIFIED` and `NOT_SEARCHED`.

## GPU server

Run from the same Conda shell. The command uses a new worktree so it can start while the original checkout contains local changes. Correct the input paths if your server stores the previous runs elsewhere. No frame root is needed for V4.2.

```bash
conda activate MedVidU-cu124
V42_REPO=/home/huihui/codes/MedVid_understanding
V42_CODE=/home/huihui/codes/MedVid_understanding_stage2_v42
V42_BRANCH=codex/relive-stage2-v42
git -C "$V42_REPO" fetch origin "$V42_BRANCH"
git -C "$V42_REPO" worktree add --detach "$V42_CODE" FETCH_HEAD
cd "$V42_CODE"
export PYTHONPATH="$V42_CODE/relive/src"
export PYTHONDONTWRITEBYTECODE=1

V42_RAG=/home/huihui/codes/MedVid_understanding_rag_stage1/RAG/output
V42_QUESTIONS="$V42_RAG/stage1_rag_smoke_20261128_233005/questions/question_runtime_manifest.jsonl"
V42_RAG_PLANS="$V42_RAG/stage1_rag_tal_stg_dense_VCSLmS/run/plans.jsonl"
V42_OUTPUTS=/mnt/hdd3/huihui/MedVid_understanding/relive_output/real
V42_PLAIN_BANK="$V42_OUTPUTS/medvidu_claim_bank_v11_smoke_20261120_181359/stage1_all/claim_bank.jsonl"
V42_CONFIG="$V42_CODE/relive/configs/qwen35_9b_stage2_v41.yaml"
V42_OUT=$(mktemp -d "$V42_OUTPUTS/stage2_target_aware_v42_XXXXXX")
V42_CACHE="$V42_OUT/cache"
V42_GPU=0  # Set to a free physical GPU.
declare -p V42_CODE V42_QUESTIONS V42_RAG_PLANS V42_PLAIN_BANK V42_CONFIG V42_OUT V42_CACHE V42_GPU > "$V42_OUT/paths.sh"
printf '%s\n' "$V42_OUT"
ls -l "$V42_QUESTIONS" "$V42_RAG_PLANS" "$V42_PLAIN_BANK" "$V42_CONFIG"
nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv
```

If the RAG batch folder name differs, locate the original `run/plans.jsonl` and keep its manifest with it. The all-task legacy baseline uses `stage1_all/claim_bank.jsonl`.

```bash
find "$V42_RAG" -type f -path '*/stage1_rag_tal_stg_dense_*/run/plans.jsonl' -print

python -m relive.stage2_target_aware_v42 extract \
  --questions "$V42_QUESTIONS" --output-dir "$V42_OUT/target_extraction"

python -m relive.stage2_target_aware_v42 freeze \
  --extraction-dir "$V42_OUT/target_extraction" --plain-bank "$V42_PLAIN_BANK" \
  --rag-plans "$V42_RAG_PLANS" --cohort smoke6 --output-dir "$V42_OUT/smoke6/frozen"

CUDA_VISIBLE_DEVICES="$V42_GPU" python -m relive.stage2_target_aware_v42 run \
  --cohort-dir "$V42_OUT/smoke6/frozen" --config "$V42_CONFIG" \
  --cache-dir "$V42_CACHE" --output-dir "$V42_OUT/smoke6/run"

CUDA_VISIBLE_DEVICES="" python -m relive.stage2_target_aware_v42 replay \
  --cohort-dir "$V42_OUT/smoke6/frozen" --config "$V42_CONFIG" \
  --cache-dir "$V42_CACHE" --run-dir "$V42_OUT/smoke6/run" \
  --output-dir "$V42_OUT/smoke6/replay"

cat "$V42_OUT/smoke6/run/ablation_metrics.json"
cat "$V42_OUT/smoke6/replay/audit/cache_replay.json"
```

Open `smoke6/run/ablation_comparison.html` to inspect the extracted target order, hypotheses, gaps and response formats before running dev90.

```bash
python -m relive.stage2_target_aware_v42 freeze \
  --extraction-dir "$V42_OUT/target_extraction" --plain-bank "$V42_PLAIN_BANK" \
  --rag-plans "$V42_RAG_PLANS" --cohort dev90 --output-dir "$V42_OUT/dev90/frozen"

nohup env CUDA_VISIBLE_DEVICES="$V42_GPU" PYTHONUNBUFFERED=1 \
  python -m relive.stage2_target_aware_v42 run \
  --cohort-dir "$V42_OUT/dev90/frozen" --config "$V42_CONFIG" \
  --cache-dir "$V42_CACHE" --output-dir "$V42_OUT/dev90/run" \
  > "$V42_OUT/dev90/run.log" 2>&1 &
echo "$!" > "$V42_OUT/dev90/run.pid"
tail -f "$V42_OUT/dev90/run.log"
```

When the run creates its manifest, replay and inspect the audits.

```bash
CUDA_VISIBLE_DEVICES="" python -m relive.stage2_target_aware_v42 replay \
  --cohort-dir "$V42_OUT/dev90/frozen" --config "$V42_CONFIG" \
  --cache-dir "$V42_CACHE" --run-dir "$V42_OUT/dev90/run" \
  --output-dir "$V42_OUT/dev90/replay"

cat "$V42_OUT/dev90/replay/audit/cache_replay.json"
cat "$V42_OUT/dev90/run/audit/stage1_freeze.json"
```

A/B/C result JSONL is compared byte for byte. Cache files are read without invoking a backend and must stay byte identical. To recover from an interrupted run, use the same frozen input, config, revision and cache with a fresh output directory. Immutable raw attempts are reused.

For a CPU-only engineering smoke, set the config to `relive/configs/stage2_v41_mock.yaml` and choose a new output directory. The recorded model status is `REAL_MODEL_NOT_RUN`. Those fixtures demonstrate structure, failure routing and replay.

## Review

From a real run, give reviewers the two `review/blind_*.csv` files. Save their completed answers as separate files, outside the sealed run directory. Keep `unblind_key_keep_separate.jsonl` and the A/B/C HTML with the organiser. The target form presents the same public question and event to each arm and asks reviewers to identify useful retained claims. A claim row provides the complete target context. Reviewers can supply their own matching event IDs. The key retains the model's declared IDs for post-review comparison. Reviewers should judge whether the text describes a testable visual proposition, distinguishes the requested event and avoids unnecessary antecedents or exclusion assumptions. Pending rows stay `NOT_REVIEWED`.

Use `target_extraction/target_extraction_review.csv` separately to record expected label lists, misses and unintended background labels. Real Stage 2 responses and reviewer decisions are required before deciding whether V4.2 should replace V4.1.
