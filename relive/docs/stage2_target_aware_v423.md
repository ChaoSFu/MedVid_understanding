# ReliVE Stage 2 V4.2.3

V4.2.3 audits saved V4.2.2 responses against the same frozen questions, Stage 1 requirements, typed schema, and coverage gate. The original run and its exact replay remain independently reproducible.

The normalizer handles two unambiguous envelope errors. It inserts a single missing `}` before the root metadata when exactly one insertion yields a valid root. It also lifts both `requirement_issues` and `unresolved_targets` from `claims` to the root when the resulting envelope validates. All claim values retain their original text, type bucket, IDs, and bindings. Other malformed responses retain their normal schema diagnostics. The coverage gate continues to withhold compound primary claims for review.

## Run the audit on the server

Use the original V4.2.2 experiment root as `V422_OUT` and keep its V4.2 frozen cohort at the original path. In a fresh terminal, locate the run using the following command. Set `V422_OUT` to the matching directory above `run`. If the experiment has `paths.sh`, source it in Bash to restore `V42_OUT`.

```bash
V423_RESULTS=/mnt/hdd3/huihui/MedVid_understanding/relive_output/real
find "$V423_RESULTS" -type f -path '*/stage2_target_aware_v422_*/run/manifest.json' -print
source "$V422_OUT/paths.sh"
```

Create the code worktree once and run the audit in the existing Conda environment. Use a new output directory for each invocation.

```bash
conda activate MedVidU-cu124
V423_REPO=/home/huihui/codes/MedVid_understanding
V423_CODE=/home/huihui/codes/MedVid_understanding_stage2_v423
git -C "$V423_REPO" fetch origin codex/relive-stage2-v423
git -C "$V423_REPO" worktree add --detach "$V423_CODE" FETCH_HEAD

V423_OUT=$(mktemp -d "$V423_RESULTS/stage2_target_aware_v423_XXXXXX")
CUDA_VISIBLE_DEVICES="" PYTHONPATH="$V423_CODE/relive/src" python -m relive.stage2_target_aware_v423 \
  --source-run-dir "$V422_OUT/run" --cohort-dir "$V42_OUT/smoke6/frozen" \
  --output-dir "$V423_OUT/audit"
cat "$V423_OUT/audit/summary.json"
```

`summary.json` reports the original and normalized engineering gates, candidate errors, and per-question structural coverage. `normalization_audit.jsonl` binds each original response hash to its normalized hash and records the applied edit. `C_v422_normalized.jsonl` contains the recomputed coverage results. Claims retain `UNVERIFIED` and `NOT_SEARCHED` status. The audit uses zero model calls, image reads, cache writes, and certificate writes. Structural coverage measures compliance with the frozen gate. Claim semantics still require review.
