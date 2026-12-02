# ReliVE Stage 2 V4.2.1

V4.2.1 uses the frozen TAL and Dense Captioning question, targets and Stage 1 requirements. It generates one B response per eligible question. C gates that response without another model call.

## Primary claim and coverage

Each target should have an independently testable primary `TARGET` claim with exactly one event ID. Shared auxiliary observations can link to multiple event IDs. They can provide context for review and cannot satisfy primary coverage. The program sets `requires` and `alternative_to` to empty arrays before graph validation. Unexpected model edges remain in the raw response and in the `MODEL_EDGE_IGNORED` audit.

C excludes review-only claims from primary coverage. Review reasons include a sole absence or stasis cue for an action, an exclusion absent from the question, composite or sequential predicates, and a raw claim or cited requirement that explicitly signals intent for a different event. These are language diagnostics for review. They cannot establish semantic correctness. An affirmative visible state can count for a matching state target. Invalid event IDs and output-slot restatements still fail validation. All candidates remain `UNVERIFIED` and `NOT_SEARCHED`.

V4.2.1 can compare against the sealed previous run. `C_v42` shows the historical report under its original policy. `C_v42_under_v421` puts the original B response through the revised policy. Compare that column with `C_v421` for a same-policy structural comparison. Use the blind review to judge how well the claims distinguish the requested events.

## Run the original six questions on the server

Use the original V4.2 result root as `V42_OUT`. If the old variable was lost, locate `smoke6/run/manifest.json` and set `V42_OUT` to the directory above `smoke6`.

```bash
V42_RESULTS=/mnt/hdd3/huihui/MedVid_understanding/relive_output/real
find "$V42_RESULTS" -type f -path '*/stage2_target_aware_v42_*/smoke6/run/manifest.json' -print
# Set V42_OUT to the exact existing V4.2 experiment root if needed.
```

Use the same Conda environment and model config as the original run. Execute the following setup in Bash. The branch is fetched into a new worktree. Both output and cache are under a new experiment directory.

```bash
conda activate MedVidU-cu124
V421_REPO=/home/huihui/codes/MedVid_understanding
V421_CODE=/home/huihui/codes/MedVid_understanding_stage2_v421
git -C "$V421_REPO" fetch origin codex/relive-stage2-v421
git -C "$V421_REPO" worktree add --detach "$V421_CODE" FETCH_HEAD
cd "$V421_CODE"
export PYTHONPATH="$V421_CODE/relive/src"
export PYTHONDONTWRITEBYTECODE=1

V42_RESULTS=/mnt/hdd3/huihui/MedVid_understanding/relive_output/real
V421_CONFIG="${V42_CONFIG:-$V421_CODE/relive/configs/qwen35_9b_stage2_v41.yaml}"
V421_GPU=${V42_GPU:-0}
V421_OUT=$(mktemp -d "$V42_RESULTS/stage2_target_aware_v421_XXXXXX")
declare -p V42_OUT V421_CODE V421_OUT V421_CONFIG V421_GPU > "$V421_OUT/paths.sh"
ls -l "$V42_OUT/smoke6/frozen/manifest.json" "$V42_OUT/smoke6/run/manifest.json" "$V421_CONFIG"
nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv
```

Set `V421_GPU` to the available physical GPU before starting the run. The two input manifests must be from the same completed V4.2 smoke. Their cohort, config and model fingerprints are checked before generation.

```bash
CUDA_VISIBLE_DEVICES="$V421_GPU" python -m relive.stage2_target_aware_v421 run \
  --cohort-dir "$V42_OUT/smoke6/frozen" --baseline-run-dir "$V42_OUT/smoke6/run" \
  --config "$V421_CONFIG" --cache-dir "$V421_OUT/cache" --output-dir "$V421_OUT/run"

CUDA_VISIBLE_DEVICES="" python -m relive.stage2_target_aware_v421 replay \
  --cohort-dir "$V42_OUT/smoke6/frozen" --baseline-run-dir "$V42_OUT/smoke6/run" \
  --config "$V421_CONFIG" --cache-dir "$V421_OUT/cache" \
  --run-dir "$V421_OUT/run" --output-dir "$V421_OUT/replay"

python - "$V421_OUT" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
metric = json.loads((root / "run/ablation_metrics.json").read_text())
audit = json.loads((root / "replay/audit/cache_replay.json").read_text())
print("run", metric["engineering_gate"], metric["model_execution"], "new model calls", metric["new_model_calls"])
for arm in ("C_v42", "C_v42_under_v421", "C_v421"):
    print(arm, metric["arms"][arm]["structural_target_coverage"])
print("replay", audit)
PY
```

A fresh run of the six eligible questions takes six model calls. C and the comparison against old B each take zero calls. Replay should give six cache hits, zero new model calls and zero cache writes. An interrupted run can resume from the same cache using a fresh output directory with the same arguments. Replay needs the same baseline argument as the corresponding run.

Read `run/ablation_comparison.html` or `run/target_comparison.jsonl` for the individual targets and review reasons. The two `run/review/blind_*.csv` files are for reviewers. Keep the unblind key separate. Complete this six-question check before using dev90.
