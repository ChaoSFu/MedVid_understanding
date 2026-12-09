# TAL Stage 2 · 无 RAG Stage 1 requirements

`T4_PLAIN` 复用 V4.3 的 T4 提示语、JSON 契约和 Qwen3.5-9B 配置。模型只接收目标动作、原题和无 RAG Stage 1 的 requirements。生成阶段的 RAG 查询、GT 访问和图像读取均为 0。候选状态均为 `UNVERIFIED`，本轮只做动作假设规划。

输入检查沿用原来的题目 cohort，并核对无 RAG Stage 1 bank、上游 manifest 和 GT 隔离报告。smoke2 的索引 0 和 1 都有 requirements。固定 TAL30 中有 28 题可调用，索引 813 和 1297 的无 RAG Stage 1 弃答保留为 `PLAIN_REQUIREMENTS_UNAVAILABLE`。运行报告以全部冻结目标为结构覆盖的分母。

## 服务器准备

在 Bash 的 `MedVidU-cu124` 环境执行。设置本次使用的物理 GPU 卡号。

```bash
conda activate MedVidU-cu124
RESULTS=/mnt/hdd3/huihui/MedVid_understanding/relive_output/real
REPO=/home/huihui/codes/MedVid_understanding_relive_talv43_plain

git clone --single-branch --branch codex/relive-tal-v43-plain \
  git@github.com:ChaoSFu/MedVid_understanding.git "$REPO"
cd "$REPO/relive"
export PYTHONPATH="$PWD/src"
nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv

GPU=0
CONFIG="$PWD/configs/qwen35_9b_hypothesis_graph_stage2_v3_1.yaml"
PLAIN="$RESULTS/medvidu_claim_bank_v11_smoke_20261120_181359/stage1_all/claim_bank.jsonl"
SMOKE_FROZEN="$RESULTS/stage2_target_aware_v42_QDs6ni/smoke6/frozen"
TAL30_FROZEN="$RESULTS/stage2_v423_dev90_Nlivyq/frozen"
REFERENCE="$RESULTS/tal_v43_ELfmFC"
OUT=$(mktemp -d "$RESULTS/tal_v43_plain_XXXXXX")
declare -p REPO GPU CONFIG PLAIN SMOKE_FROZEN TAL30_FROZEN REFERENCE OUT > "$OUT/paths.sh"
printf 'OUT=%s\n' "$OUT"
```

## 原 smoke2 同题运行与回放

```bash
python -m relive.tal_v43_plain prepare \
  --cohort-dir "$SMOKE_FROZEN" --plain-bank "$PLAIN" --output-dir "$OUT/smoke2_inputs"

nohup bash -c '
  set -euo pipefail
  source "$1/paths.sh"
  cd "$REPO/relive"
  export PYTHONPATH="$PWD/src"
  common=(--experiment-dir "$OUT/smoke2_inputs" --config "$CONFIG" --cache-dir "$OUT/cache")
  CUDA_VISIBLE_DEVICES="$GPU" python -u -m relive.tal_v43_plain run "${common[@]}" \
    --progress --output-dir "$OUT/smoke2_run"
  CUDA_VISIBLE_DEVICES="" python -u -m relive.tal_v43_plain replay "${common[@]}" \
    --run-dir "$OUT/smoke2_run" --output-dir "$OUT/smoke2_replay"
' _ "$OUT" > "$OUT/smoke2.log" 2>&1 < /dev/null &
echo "$!" > "$OUT/smoke2.pid"
tail -f "$OUT/smoke2.log"
```

新缓存的 smoke2 有 2 次真实调用。回放使用同一个 cache，预期 `exact_replay=PASS`、`model_calls_made=0` 和 `cache_writes=0`。`smoke2_run/tal_v43_target_results.jsonl` 保存逐题结构有效候选及模型弃答。原始响应保存在同目录的 `tal_v43_raw_outputs.jsonl`。

## 与原 T4 对照

原 T4 的两条 smoke2 requirements 来自有 RAG 的 Stage 1。两臂在 Stage 2 的直接检索关闭。对照检查题目、目标、模型指纹、推理配置、原 V4.3 提示契约和新运行的精确回放。

```bash
CUDA_VISIBLE_DEVICES="" python -m relive.tal_v43_plain compare \
  --experiment-dir "$OUT/smoke2_inputs" --run-dir "$OUT/smoke2_run" \
  --replay-dir "$OUT/smoke2_replay" \
  --reference-experiment "$REFERENCE/smoke2_experiment" --reference-run "$REFERENCE/smoke2_run" \
  --output-dir "$OUT/smoke2_comparison"

cat "$OUT/smoke2_comparison/comparison_summary.json"
```

`paired_results.jsonl` 并排保留两臂结果。`tal_plain_blind_review.csv` 隐藏臂标签，供人工按原 V4.3 准则审查。两批 Stage 1 计划来自不同运行流程，因此这个对照衡量替换现有 requirements 后的变化。结构通过率由程序计算，候选的可用性由独立盲审判断。

## 固定 TAL30

```bash
python -m relive.tal_v43_plain prepare \
  --cohort-dir "$TAL30_FROZEN" --plain-bank "$PLAIN" --output-dir "$OUT/tal30_inputs"

nohup bash -c '
  set -euo pipefail
  source "$1/paths.sh"
  cd "$REPO/relive"
  export PYTHONPATH="$PWD/src"
  common=(--experiment-dir "$OUT/tal30_inputs" --config "$CONFIG" --cache-dir "$OUT/cache")
  CUDA_VISIBLE_DEVICES="$GPU" python -u -m relive.tal_v43_plain run "${common[@]}" \
    --progress --output-dir "$OUT/tal30_run"
  CUDA_VISIBLE_DEVICES="" python -u -m relive.tal_v43_plain replay "${common[@]}" \
    --run-dir "$OUT/tal30_run" --output-dir "$OUT/tal30_replay"
' _ "$OUT" > "$OUT/tal30.log" 2>&1 < /dev/null &
echo "$!" > "$OUT/tal30.pid"
tail -f "$OUT/tal30.log"
```

重连后可从输出目录加载 `paths.sh` 恢复参数。同题 RAG 对照需要同一冻结 TAL30 上的真实 T4 结果。原六臂 TAL30 的审核门槛适用于那项实验。
