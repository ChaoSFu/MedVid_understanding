# ReliVE V4.3-TAL 服务器运行与独立审查

V4.3 用同一个英文 Action Identity prompt 做六臂配对。T1 以自然语言逐行输出。T2–T6 使用最简 JSON，六臂使用原 Qwen3.5-9B 和相同的普通贪心解码。一题每臂一次。程序从冻结题干绑定事件、claim ID 和 `UNVERIFIED`，并记录原始输出。结构检查与独立语义分数分别报告。

| 臂 | 输入 | 输出 |
|---|---|---|
| T0 | V4.2.5 E3 的原有输入 | 原有真实初次响应及门控 |
| T1 | 目标动作 | 自然语言 |
| T2 | 目标动作 | JSON |
| T3 | 目标动作、题干 | JSON |
| T4 | 目标动作、题干、Stage 1 requirements | JSON |
| T5 | 目标动作、题干、直接 Medical RAG | JSON |
| T6 | 目标动作、题干、Stage 1 requirements、直接 Medical RAG | JSON |

代码将 smoke6 中原来的两道 TAL 题作为 smoke2。dev90 中固定 30 道 TAL 题组成独立的 TAL30。缺 requirements 或合格知识卡的目标仍参加各臂，实际输入为空的因素会记录。T4、T6 可能通过已经冻结的 requirements 间接获取 RAG 知识。T5、T6 复用现有封存索引，并使用 V4.2.5 已用的完整目标词匹配策略。

## 服务器环境与已有输入

在 Bash 中执行。设置实际空闲卡号。保留历史目录原样。

```bash
conda activate MedVidU-cu124
RESULTS=/mnt/hdd3/huihui/MedVid_understanding/relive_output/real
TAL_REPO=/home/huihui/codes/MedVid_understanding_relive_talv43
RAG_REPO=/home/huihui/codes/MedVid_understanding_rag_stage1

git clone --single-branch --branch codex/relive-tal-v43 \
  git@github.com:ChaoSFu/MedVid_understanding.git "$TAL_REPO"
cd "$TAL_REPO/relive"
export PYTHONPATH="$PWD/src:$RAG_REPO"

CONFIG="$PWD/configs/qwen35_9b_hypothesis_graph_stage2_v3_1.yaml"
SMOKE6_FROZEN="$RESULTS/stage2_target_aware_v42_QDs6ni/smoke6/frozen"
DEV90_FROZEN="$RESULTS/stage2_v423_dev90_Nlivyq/frozen"
V423_RUN="$RESULTS/stage2_v423_dev90_Nlivyq/run"
V424_RUN="$RESULTS/stage2_v424_dev90_zCnfGi/dev90"
V425_SMOKE="$RESULTS/stage2_v425_Uxhzma/smoke6"

find "$RAG_REPO/RAG/output" -name index.sqlite -print
nvidia-smi --query-gpu=index,name,memory.free,utilization.gpu --format=csv
```

以 `index.sqlite` 所在的封存目录设置 `INDEX`。该目录含 `manifest.json`、`cards.jsonl` 和 `index.sqlite`。本地核验所用知识库 SHA 为 `1d71080a06ca8d6017ee700272411f73305ecc4ee70da23c959160fcb3a74594`。

```bash
INDEX=/替换为/服务器上已存在的RAG实验/index
GPU=0
OUT=$(mktemp -d "$RESULTS/tal_v43_XXXXXX")
declare -p RESULTS TAL_REPO RAG_REPO PYTHONPATH CONFIG INDEX GPU OUT \
  SMOKE6_FROZEN DEV90_FROZEN V423_RUN V424_RUN V425_SMOKE > "$OUT/paths.sh"
printf 'OUT=%s\n' "$OUT"
```

可先零调用复核服务器保存的真实 TAL30 历史原始响应和覆盖分母。

```bash
CUDA_VISIBLE_DEVICES="" python -m relive.tal_v43 audit-history \
  --cohort-dir "$DEV90_FROZEN" --v423-run "$V423_RUN" --v424-run "$V424_RUN" \
  --output-dir "$OUT/legacy_audit"
```

## 真实 smoke2 与零调用回放

```bash
python -m relive.tal_v43 prepare --cohort-dir "$SMOKE6_FROZEN" \
  --knowledge-index "$INDEX" --output-dir "$OUT/smoke2_experiment"

nohup bash -c '
  set -eo pipefail
  source "$1/paths.sh"
  cd "$TAL_REPO/relive"
  common=(--experiment-dir "$OUT/smoke2_experiment" --config "$CONFIG" --cache-dir "$OUT/cache")
  CUDA_VISIBLE_DEVICES="$GPU" python -u -m relive.tal_v43 run "${common[@]}" --output-dir "$OUT/smoke2_run"
  CUDA_VISIBLE_DEVICES="" python -u -m relive.tal_v43 replay "${common[@]}" \
    --run-dir "$OUT/smoke2_run" --output-dir "$OUT/smoke2_replay"
  CUDA_VISIBLE_DEVICES="" python -m relive.tal_v43 evaluate --experiment-dir "$OUT/smoke2_experiment" \
    --run-dir "$OUT/smoke2_run" --replay-dir "$OUT/smoke2_replay" \
    --historical-experiment "$V425_SMOKE/experiment" --historical-run "$V425_SMOKE/E3" \
    --output-dir "$OUT/smoke2_evaluation" > "$OUT/smoke2_evaluation.log"
' _ "$OUT" > "$OUT/smoke2.log" 2>&1 < /dev/null &
echo "$!" > "$OUT/smoke2.pid"
tail -f "$OUT/smoke2.log"
```

原始产物在 `smoke2_run/tal_v43_raw_outputs.jsonl`，逐目标产物在同目录的 `tal_v43_target_results.jsonl`。对比 HTML、盲审 CSV 和指标在 `smoke2_evaluation`。若缺少历史目录，单独执行同一条 `evaluate` 并省略两个历史参数，即可生成六臂报告和历史缺失说明。

## 盲审与 TAL30

复制 `smoke2_evaluation/tal_v43_claim_quality_review.csv` 为 `smoke2_reviewed.csv`。评审者使用匿名 ID、公共题干和整组候选填写以下字段。研究人员保留 unblind key 与 RAG 审核文件。

- `semantic_usability` 为 `USABLE`、`NEEDS_REVIEW` 或 `UNUSABLE`。至少一条可用且整组能帮助辨认动作时，本目标计为可用。空候选填 `UNUSABLE`，候选分数留空。
- 0/1/2 分分别表示不满足、部分满足和满足。逐项填写可观察性、动作相关性、原子性、整组判别性、知识一致性、具体细节的依据、非冗余。
- 有候选时，填写 `unsupported_specificity` 和 `observed_video_assertion` 的 YES/NO。模型给出弃答理由时，填写 `unnecessary_abstention` 的 YES/NO。`reviewer_id` 填独立审核者 ID。
- 可选 `case_types` 用逗号分隔 `SIMPLE_ACTION`、`COMPLEX_MEDICAL_ACTION`、`SUSTAINED_STATE`、`RELATIVE_MOTION`、`COMPOSITE_TEMPORAL`。用备注说明判断依据。RAG 审查可另用 `tal_v43_rag_review.jsonl` 中的卡号、页码、精确候选片段记录相关性、有无动作线索和使用迹象。

```bash
CUDA_VISIBLE_DEVICES="" python -m relive.tal_v43 evaluate \
  --experiment-dir "$OUT/smoke2_experiment" --run-dir "$OUT/smoke2_run" \
  --replay-dir "$OUT/smoke2_replay" --review-csv "$OUT/smoke2_reviewed.csv" \
  --historical-experiment "$V425_SMOKE/experiment" --historical-run "$V425_SMOKE/E3" \
  --output-dir "$OUT/smoke2_reviewed_evaluation"

python - "$OUT/smoke2_reviewed_evaluation/tal_v43_metrics.json" <<'PY'
import json, sys
with open(sys.argv[1], encoding="utf-8") as file:
    result = json.load(file)
print(result["smoke_decision"], result["arms"]["T1"]["semantic_usable_coverage"])
PY
```

真实 smoke2 需要完成精确回放，且两条 T1 记录均经过独立审核并至少保留一条有用的候选。若 T1 两题都无法生成有价值的线索，先查看原始响应和动作语义。只有 `smoke_decision=PASS` 的同配置真实报告可用于 TAL30。下列命令再运行独立冻结的 30 道开发题，新调用上限 180。

```bash
python -m relive.tal_v43 prepare --cohort-dir "$DEV90_FROZEN" \
  --knowledge-index "$INDEX" --output-dir "$OUT/tal30_experiment"

nohup bash -c '
  set -eo pipefail
  source "$1/paths.sh"
  cd "$TAL_REPO/relive"
  common=(--experiment-dir "$OUT/tal30_experiment" --config "$CONFIG" --cache-dir "$OUT/cache"
          --smoke-evaluation "$OUT/smoke2_reviewed_evaluation")
  CUDA_VISIBLE_DEVICES="$GPU" python -u -m relive.tal_v43 run "${common[@]}" --output-dir "$OUT/tal30_run"
  CUDA_VISIBLE_DEVICES="" python -u -m relive.tal_v43 replay "${common[@]}" \
    --run-dir "$OUT/tal30_run" --output-dir "$OUT/tal30_replay"
  CUDA_VISIBLE_DEVICES="" python -m relive.tal_v43 evaluate --experiment-dir "$OUT/tal30_experiment" \
    --run-dir "$OUT/tal30_run" --replay-dir "$OUT/tal30_replay" \
    --output-dir "$OUT/tal30_evaluation" > "$OUT/tal30_evaluation.log"
' _ "$OUT" > "$OUT/tal30.log" 2>&1 < /dev/null &
echo "$!" > "$OUT/tal30.pid"
tail -f "$OUT/tal30.log"
```

重连后使用 `source /本轮目录/paths.sh`。中断的运行可用相同配置和缓存重启，在新的输出目录保存完成结果。新实验按六臂同一分母统计。TAL30 在无真实 V4.2.5 TAL30 时只报告 T1–T6，历史 T0 的实际 smoke2 单列。

## 指标解释与发布

- Raw Generation Coverage 以全部冻结目标为分母，统计从原响应能识别到至少一个候选的目标。无法解析的原响应保留，另计候选数不可辨认的目标。Structural Coverage 统计至少一个结构有效候选的目标。
- JSON schema 失败率以可做 JSON 检查的响应为分母，T1 标记 N/A。模型执行失败、达到 token 上限和空声明等单独计数。历史门控拒绝或待审率按原候选计数，T1–T6 不应用原门控。
- 语义覆盖以每臂全部目标为分母，完整独立评审前保留空值。Unsupported Specificity 及人工 Evidence Independence 按已评分的候选组计数。自动观测声明检查按可读候选计数。不必要弃答以已独立审核的弃答为分母。
- 趋势比较核对同题增益与退化，直接 RAG 单列有合格检索上下文的子集。若 smoke2 的某目标没有卡片，T5/T3 或 T6/T4 的该题输入一致，该题无可测的直接知识差异。语义提升还需通过原句、知识卡和独立评分复核。
- 下游适配只记录设计。稳定目标、候选文本和 `UNVERIFIED` 可绑定到未来图节点，证据范围、时间边界、节点类型与图角色需要独立契约。本轮停在 TAL Action Identity。
