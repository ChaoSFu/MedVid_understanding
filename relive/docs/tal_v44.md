# ReliVE V4.4-TAL 诊断实验

V4.4 保留原 MC2 的 `question + target_action + optional plain requirements`、旧结构门控和最简 JSON。两个新增指令块在同一次生成中执行。

| 臂 | 输入和提示 |
|---|---|
| MC1 | 原始真实 Multi-claim，公共题干和目标动作 |
| MC2 | 原始真实 MC1 加无 RAG Stage 1 requirements |
| SG1 | MC2 加 Action Semantic Grounding |
| SG2 | MC2 加 Atomic Claim Refinement |
| SG3 | MC2 加两项指令 |

程序核验真实历史 TAL30 及其精确回放，从原结果复用 60 条 MC1/MC2 臂目标记录并重算提示哈希。新臂的输入白名单沿用 MC2，生成阶段的直接 RAG 查询、图像读取、GT、Retry、Critic、Repair 和 `VERIFIED` 创建均为 0。Qwen3.5-9B、BF16、贪心解码和 3072 的 token 上限与历史运行绑定。组长沿用 MC2 的建议，检查互补信息和可验证性。

从同一冻结 TAL30 通过 `sample_key` 的固定哈希选 3 道工程 smoke，随后复用全部 30 题及 smoke 缓存。新缓存预期 9 次 smoke 请求，完整 TAL30 为 90 个 SG 臂目标记录，完整运行预期复用 9 次并新调用 81 次。MC1/MC2 仅作历史对照。当前可用的开发封存均包含同一组 30 题。结论适用于 TAL30 开发诊断，独立泛化验证需要另有事先声明且未参与版本调整的队列。

## 服务器准备

在 Bash 的 `MedVidU-cu124` 环境执行。按审计中的旧 seal 查找真实 TAL30 结果目录。

```bash
conda activate MedVidU-cu124
RESULTS=/mnt/hdd3/huihui/MedVid_understanding/relive_output/real
REPO=/home/huihui/codes/MedVid_understanding_relive_talv44
git clone --single-branch --branch codex/relive-tal-v44 \
  git@github.com:ChaoSFu/MedVid_understanding.git "$REPO"
cd "$REPO/relive"
export PYTHONPATH="$PWD/src"
CONFIG="$PWD/configs/qwen35_9b_hypothesis_graph_stage2_v3_1.yaml"

MC_OUT=$(python - "$RESULTS" <<'PY'
import json
import sys
from pathlib import Path

seal = "87b893405e9d74aec2a42e779b03b072ee81f54b22c9a9fef664cc099f3c8bc0"
paths = [p.parent.parent for p in sorted(Path(sys.argv[1]).glob("tal_v43_mc_*/tal30_run/manifest.json"))
         if json.loads(p.read_text(encoding="utf-8"))["manifest_sha256"] == seal]
if len(paths) != 1:
    raise SystemExit("Set MC_OUT to the directory holding the original tal30_inputs, tal30_run and tal30_replay.")
print(paths[0])
PY
)
OUT=$(mktemp -d "$RESULTS/tal_v44_XXXXXX")
declare -p REPO OUT CONFIG MC_OUT > "$OUT/paths.sh"
printf 'OUT=%s\n' "$OUT"

python -m relive.tal_v44 prepare --historical-root "$MC_OUT" --output-dir "$OUT/inputs"
nvidia-smi --query-gpu=index,name,memory.free,memory.total,utilization.gpu --format=csv
```

如果旧运行保存在其他目录，`MC_OUT` 可直接指向原来包含 `tal30_inputs`、`tal30_run` 和 `tal30_replay` 的完整目录。`prepare` 以封存内容重新核验。

## 真实 smoke、TAL30 和回放

将 `GPU` 设为空闲物理卡号。在重连的终端先用 `source` 加载本次 `paths.sh`。脚本保存真实原始响应，工程 smoke 和零调用回放通过后进入全队列。已有完整封存的阶段可以复用。

```bash
GPU=1
LOG=$(mktemp "$OUT/tal44.XXXXXX")
nohup bash -c '
  set -euo pipefail
  source "$1/paths.sh"
  gpu_uuid=$(nvidia-smi -i "$2" --query-gpu=uuid --format=csv,noheader)
  test -n "$gpu_uuid"
  cd "$REPO/relive"
  export PYTHONPATH="$PWD/src"
  for scope in smoke3 tal30; do
    common=(--experiment-dir "$OUT/inputs" --scope "$scope" --config "$CONFIG" --cache-dir "$OUT/cache")
    if [[ ! -f "$OUT/${scope}_run/manifest.json" ]]; then
      CUDA_VISIBLE_DEVICES="$gpu_uuid" python -u -m relive.tal_v44 run "${common[@]}" \
        --progress --output-dir "$OUT/${scope}_run"
    fi
    if [[ ! -f "$OUT/${scope}_replay/manifest.json" ]]; then
      CUDA_VISIBLE_DEVICES="" python -u -m relive.tal_v44 replay "${common[@]}" \
        --run-dir "$OUT/${scope}_run" --output-dir "$OUT/${scope}_replay"
    fi
    if [[ ! -f "$OUT/${scope}_evaluation/manifest.json" ]]; then
      CUDA_VISIBLE_DEVICES="" python -u -m relive.tal_v44 evaluate --experiment-dir "$OUT/inputs" \
        --run-dir "$OUT/${scope}_run" --replay-dir "$OUT/${scope}_replay" \
        --output-dir "$OUT/${scope}_evaluation" > "$3.${scope}.evaluation"
    fi
    if [[ "$scope" == smoke3 ]]; then
      python - "$OUT/smoke3_evaluation/evaluation_summary.json" << "PY"
import json
import sys

with open(sys.argv[1], encoding="utf-8") as f:
    report = json.load(f)
if report["engineering_gate"] != "PASS":
    raise SystemExit("TAL44_SMOKE_ENGINEERING_GATE_FAILED")
print("TAL44 smoke engineering gate PASS")
PY
    fi
  done
' _ "$OUT" "$GPU" "$LOG" > "$LOG" 2>&1 < /dev/null &
echo "$!" > "$LOG.pid"
printf 'LOG=%s\n' "$LOG"
tail -f "$LOG"
```

`tal30_run/raw_claim_sets.jsonl` 记录新臂的完整真实响应。`inputs/historical_controls_raw.jsonl` 保留历史响应复制件及来源绑定。`tal30_replay/run_summary.json` 的回放新调用和 cache 写入均应为 0。

## 混排盲审

`tal30_evaluation` 中的 `tal44_claim_blind_review.csv` 与 `tal44_target_blind_review.csv` 将五臂真正的候选一起打乱。评审者按 V4.3 的同一评分口径填写。单条组的互补性留空。答复时保留 `review_id`、候选原文及顺序，并填写 `reviewer_id` 与 `reviewer_type`。

两项诊断列仅供审核，填写 `YES`、`NO` 或 `UNCERTAIN`。`action_semantic_misunderstanding` 检查候选组是否用错误的对象、交互或目的来理解目标。`neighboring_action_or_granularity_error` 检查是否将相邻步骤、过宽阶段或过窄的局部动作当作目标。题干不足以区分时填写 `UNCERTAIN` 并备注。把正确线索附加不必要条件的问题继续用原 claim-level 字段记录。

```bash
CUDA_VISIBLE_DEVICES="" python -m relive.tal_v44 evaluate \
  --experiment-dir "$OUT/inputs" --run-dir "$OUT/tal30_run" --replay-dir "$OUT/tal30_replay" \
  --claim-review-csv "$OUT/tal44_claim_reviewed.csv" --target-review-csv "$OUT/tal44_target_reviewed.csv" \
  --output-dir "$OUT/tal30_reviewed_evaluation"
```

报告逐层给出评分分母、候选级 micro/题目 macro、同题改善退化、按题重采样的 95% 区间和原响应开销，历史评分不回填到新表。MC2 对 SG1 和 SG2 检验单因素，SG3 对 SG1、SG2 检验加上另一因素的净变化。`SG3−SG1−SG2+MC2` 提供同题交互估计。判断视觉覆盖是否保留时检查区间内可能的下降及每题线索数量，组合假设须同时查看错误、证据价值和判别性。满足盲审条件的高质量组只进入候选清单，本轮止于 TAL Stage 2。

如需把真实实验交回本地复核，打包本次的封存结果。

```bash
BUNDLE="$OUT/tal_v44_analysis_$(date +%Y%m%d_%H%M%S).tar.gz"
tar -czf "$BUNDLE" -C "$OUT" inputs tal30_run tal30_replay tal30_evaluation && printf '%s\n' "$BUNDLE"
```
