# STG claim bank with question-derived query templates

The STG batch uses a dedicated prompt and validator with the V4.1 Qwen3.5-9B
backend and one Stage-2 attempt per eligible record. The generator version is
`relive-stage2-stg-query-templates-v3`.

- The original question supplies the exact target, time range, and stride.
  `query_scope` retains the question quote and the grid from start + n × stride
  through the requested end. An endpoint between grid points is omitted. Frame
  binding stays `UNBOUND`.
- `TARGET_VISIBLE` is one template for the queried target at symbolic time `t`.
  A tracking question with at least two query times can also produce one
  `SAME_TARGET_INSTANCE` template using `t_i` and `t_j`.
- The model selects templates and Stage-1 requirement references. The runtime
  renders the claim with the literal target from the question, including details
  such as "Own hands left". Claim and evidence statuses are `UNVERIFIED` and
  `NOT_SEARCHED`.
- A token grammar masks the model's logits to the compact JSON plan, with
  quoted field names, distinct frozen requirement IDs, and one claim per
  allowed predicate. It also supports an explicit `UNABLE_TO_PLAN` outcome.
  EOS is allowed only after the object closes. Each cached response retains the
  grammar identity and the decoder's stopping metadata.
- The runtime validates the returned bytes against the grammar independently.
  An incomplete response or a token-limit stop blocks claim retention and is
  reported in `constraint_failure_count` and `truncated_response_count`.
- Invalid slots are audited individually. An invalid JSON document or malformed
  graph container blocks the response. An unknown or ambiguous request produces
  `UNRESOLVED_QUERY_SCOPE` before inference.

The uploaded STG cohort contains 780 records from the 6270-record trainval
source. Its SHA-bound projection preserves the original dataset hash, sample
keys and indices. The prompt uses the question, task, frozen Stage-1 requirements,
and the target and tracking flag derived from the question. It does not open
images or use reference answers, boxes, or frame annotations. The V4.1 22-case
ablation runner, TAL and Dense Captioning entry points are outside the STG batch.

## Offline revalidation of a previous V4.1 run

Run this from the updated `relive/` checkout in your existing Python environment.
`OLD_ROOT` is the previous STG experiment directory containing
`server_variables.sh`, `run/` and `replay/`.

```bash
source "$OLD_ROOT/server_variables.sh"
export PYTHONPATH="$PWD/src"

NEW_ROOT="$(dirname -- "$STG_OUT")/stg_query_templates_v2_$(date +%Y%m%d_%H%M%S)"
mkdir "$NEW_ROOT"

python -m relive.stg_claim_bank_v41 --mode revalidate \
  --data-dir "$STG_DATA_DIR" \
  --run-dir "$STG_OUT/run" \
  --output-dir "$NEW_ROOT/offline"

cat "$NEW_ROOT/offline/revalidation_report.json"
```

Revalidation uses the sealed old bank and the uploaded runtime projection. It
records gains and losses in sample coverage and separate slot and candidate
errors. The original responses and requirement references remain traceable in
`revalidation_rows.jsonl`. A numeric visibility claim is recoverable only when
its exact target and cited time match the question. Multiple such claims can
share a template. Its eligible times stay limited to the cited subset. Legacy
free-text slots are kept in the audit for review. Offline output is diagnostic
and costs zero model or cache calls.

## Fresh 15-record smoke

The first 15 original STG records cover all five request patterns and all three
source datasets. Follow the published sample order and reuse the original
Stage-1 bank. From the updated checkout, source the old `server_variables.sh`,
then set `PYTHONPATH` to the updated `relive/src`. Use a new output root for this
constrained run and pick an available GPU.

```bash
V3_ROOT="$(dirname -- "$STG_OUT")/stg_query_templates_v3_$(date +%Y%m%d_%H%M%S)"
mkdir "$V3_ROOT"
STG_ARGS=(--data-dir "$STG_DATA_DIR" --stage1-bank "$STG_STAGE1"
  --config "$STG_CONFIG" --cache-dir "$V3_ROOT/cache")

python -m relive.stg_claim_bank_v41 --mode preflight --limit 15 \
  "${STG_ARGS[@]}" --output-dir "$V3_ROOT/preflight"

CUDA_VISIBLE_DEVICES=0 python -u -m relive.stg_claim_bank_v41 --mode run --limit 15 --max-new-calls 15 \
  "${STG_ARGS[@]}" --output-dir "$V3_ROOT/smoke15"

python -m relive.stg_claim_bank_v41 --mode replay --limit 15 --max-new-calls 0 \
  "${STG_ARGS[@]}" --run-dir "$V3_ROOT/smoke15" --output-dir "$V3_ROOT/smoke15_replay"

cat "$V3_ROOT/smoke15/generation_summary.json"
cat "$V3_ROOT/smoke15_replay/cache_replay_audit.json"
```

The smoke checks for zero parse failures, constraint failures, and token-limit
stops. Replay must be exact and use zero new model calls. The number of retained
templates is reported separately from these structural checks.

If the saved path to Stage 1 is unavailable, find a compatible sealed Stage-1
bank with `--mode find-stage1 --data-dir "$STG_DATA_DIR" --search-root DIR`, or
set `STG_STAGE1` to its known path. The batch binds existing requirements by
original sample key, question, dataset SHA and public record hash. Records
without usable Stage-1 requirements are marked
`QUESTION_ONLY_UPSTREAM_UNPLANNED`. Use
`--on-unplanned-stage1 skip` to keep these rows without sending a request.
Exact replay requires the same inputs, config, policy and selection. The new
generator uses a separate cache namespace.

`claim_bank.jsonl` includes the public query scope, the raw response and both
audits. `claims.jsonl` contains retained templates with their eligible query
times. Model or graph errors and responses with no admissible template have
distinct statuses. Reported structural coverage awaits semantic and visual
review.

The full batch accepts the same arguments without `--limit`. It can reuse the
15 cached smoke requests when using the same configuration and cache. An
interrupted fresh run accepts `--resume` on the same output directory.
`scripts/run_stg_claim_bank_v41.sh` is the unattended full-cohort wrapper and
includes its own smoke and replay.

```bash
PYTHONPATH=src python -m unittest discover -s tests -p 'test_stg_claim*.py' -v
```
