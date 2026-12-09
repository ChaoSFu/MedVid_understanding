# ReliVE V4.3-TAL 多条原子假设规划

## 旧版本单条候选审计

| 环节 | 证据 |
|---|---|
| 原提示 | `tal_v43_action_identity.txt` 要求 “a small set” 并明确允许 “Use one hypothesis when it suffices.” 提示允许把多个判别条件放进一个命题，且没有要求逐一分开。 |
| JSON 契约 | `tal_v43.contract._parse` 按数组遍历 `claims`。有效元素为包含非空 `predicate` 的对象，数组没有固定长度上限。显式弃答允许空数组。 |
| Grammar | V4.3 的 `MeasuredLocalHF` 经 `GenerationEnvelope` 调用 `infer_with_generation_metadata`，使用常规 `model.generate` 路径。 |
| Parser 与 Gate | 旧解析器遍历候选，旧 Gate 逐条记录结构问题。六条不同候选的探针完整保留六条。结果侧 `claim_id` 依照候选出现顺序生成。 |
| Token | 固定配置允许 3072 个新 token。原 runner 将 `reached_max_new_tokens` 或 `MAX_NEW_TOKENS` 标为 `TRUNCATED`。已提供的两条 `T4_PLAIN` 均为 `STRUCTURALLY_VALID`，原始可解析候选和保留候选均为一条。 |

目前证据定位到模型响应本身的单条选择。提示中的单条偏好是首要可检验原因。MC0 对 MC1 固定公用输入和解码条件，测量修改整段规划提示后的差异。若需要核实其余真实历史响应是否达到 token 上限，可将其封存 run 目录交给 `audit --historical-run`。

两个历史例子呈现不同的复合问题。`Secure the base` 将可见下压和力度、粘附目的写在一起。`adjust camera` 将视野变化和器械接触缺失绑在一起。两条既有响应只用于说明待审问题。新提示不含这些参考候选。

## 实验臂

| 臂 | 规划提示 | 模型输入 |
|---|---|---|
| MC0 | 原 V4.3 T3 的逐字提示 | 目标动作、完整公共题干 |
| MC1 | Multi-claim | 同一目标和题干 |
| MC2 | Multi-claim | MC1 + 已封存的无 RAG Stage 1 requirements |
| MC3 | Multi-claim | MC1 + 已有索引按 V4.3 完整词匹配选取的 Medical Knowledge |

四臂共享最简 JSON、原 Qwen3.5-9B、贪心解码和无重试调用预算。旧解析器及统一的显式视频事实和事件次数检查处理四臂。原始响应和解析出的所有候选保留在审计产物。结构通过的 `claims` 带有目标 ID、候选 ID 和 `UNVERIFIED`。进入规划的内容只有封存的题干、requirements 和医学知识。图像读取、GT 访问、Retry、Critic、Repair、certificate 写入和 `VERIFIED` 创建均为 0。

当 MC2 未得到 requirements 或 MC3 无合格知识卡时，该臂的模型请求与 MC1 完全相同，复用同一响应。配对产物保留全体目标，并用 `exposed` 标出实际传入对应增量输入的题。统计 requirements 或直接 RAG 的效果时使用该因素的暴露子集。新缓存上 smoke2 的本地真实输入预检为 8 个臂目标记录、6 个不同请求。TAL30 的预检为 120 个臂目标记录、103 个不同请求。具体调用数以服务器索引、封存输入和缓存命中为准。

## 服务器运行

从 Bash 的 `MedVidU-cu124` 环境执行。`INDEX` 从原真实 smoke2 的实验绑定读取。`RAG_REPO` 是现有 RAG Stage 1 代码 checkout，`GPU` 设为空闲卡号。

```bash
conda activate MedVidU-cu124
RESULTS=/mnt/hdd3/huihui/MedVid_understanding/relive_output/real
REPO=/home/huihui/codes/MedVid_understanding_relive_talv43_mc
RAG_REPO=/home/huihui/codes/MedVid_understanding_rag_stage1
PREVIOUS="$RESULTS/tal_v43_ELfmFC"
PREVIOUS_PLAIN="$RESULTS/tal_v43_plain_XyQ4KQ/run"

git clone --single-branch --branch codex/relive-tal-v43-multi-claim \
  git@github.com:ChaoSFu/MedVid_understanding.git "$REPO"
cd "$REPO/relive"
export PYTHONPATH="$PWD/src:$RAG_REPO"
nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv

GPU=0
CONFIG="$PWD/configs/qwen35_9b_hypothesis_graph_stage2_v3_1.yaml"
PLAIN="$RESULTS/medvidu_claim_bank_v11_smoke_20261120_181359/stage1_all/claim_bank.jsonl"
SMOKE_FROZEN="$RESULTS/stage2_target_aware_v42_QDs6ni/smoke6/frozen"
TAL30_FROZEN="$RESULTS/stage2_v423_dev90_Nlivyq/frozen"
INDEX=$(python - "$PREVIOUS/smoke2_experiment/manifest.json" <<'PY'
import json
import sys
from pathlib import Path

manifest = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
print(manifest["binding"]["direct_knowledge_index"]["path"])
PY
)
OUT=$(mktemp -d "$RESULTS/tal_v43_mc_XXXXXX")
declare -p OUT REPO RAG_REPO GPU CONFIG PLAIN INDEX SMOKE_FROZEN TAL30_FROZEN > "$OUT/paths.sh"
printf 'OUT=%s\n' "$OUT"
```

根因审计使用零模型调用。若本次服务器保存的是其他旧 run 目录，替换相应 `--historical-run`。只做代码审计时可省略这些参数。

```bash
python -m relive.tal_v43_mc audit --config "$CONFIG" \
  --historical-run "$PREVIOUS/smoke2_run" --historical-run "$PREVIOUS_PLAIN" \
  --output-dir "$OUT/root_cause"
```

以下后台命令先完成 smoke2、零调用回放和结构检查，再运行固定 TAL30。弃答和候选组大小由结果记录，扩展检查只检查技术失败和精确回放。命令会复用已经封存的输入和已完成产物。进入新终端后先加载本轮 `paths.sh`，然后根据当前 `nvidia-smi` 选择 `GPU`。后台进程使用本次传入的物理卡号和对应 UUID。

```bash
LOG=$(mktemp "$OUT/multi_claim.XXXXXX")
nohup bash -c '
  set -euo pipefail
  source "$1/paths.sh"
  gpu_uuid=$(nvidia-smi -i "$2" --query-gpu=uuid --format=csv,noheader)
  test -n "$gpu_uuid"
  printf "GPU index=%s UUID=%s\n" "$2" "$gpu_uuid"
  cd "$REPO/relive"
  export PYTHONPATH="$PWD/src:$RAG_REPO"

  for group in smoke2 tal30; do
    frozen="$SMOKE_FROZEN"
    if [[ "$group" == tal30 ]]; then
      frozen="$TAL30_FROZEN"
    fi
    inputs="$OUT/${group}_inputs"
    run="$OUT/${group}_run"
    replay="$OUT/${group}_replay"
    review="$OUT/${group}_evaluation"
    if [[ ! -f "$inputs/manifest.json" ]]; then
      python -u -m relive.tal_v43_mc prepare --cohort-dir "$frozen" \
        --plain-bank "$PLAIN" --index-dir "$INDEX" --output-dir "$inputs"
    fi

    args=(--experiment-dir "$inputs" --config "$CONFIG" --cache-dir "$OUT/cache")
    if [[ ! -f "$run/manifest.json" ]]; then
      CUDA_VISIBLE_DEVICES="$gpu_uuid" python -u -m relive.tal_v43_mc run "${args[@]}" \
        --progress --output-dir "$run"
    fi
    if [[ ! -f "$replay/manifest.json" ]]; then
      CUDA_VISIBLE_DEVICES="" python -u -m relive.tal_v43_mc replay "${args[@]}" \
        --run-dir "$run" --output-dir "$replay"
    fi
    if [[ ! -f "$review/manifest.json" ]]; then
      CUDA_VISIBLE_DEVICES="" python -u -m relive.tal_v43_mc evaluate --experiment-dir "$inputs" \
        --run-dir "$run" --replay-dir "$replay" --output-dir "$review" > "$3.${group}.evaluation"
    fi
    if [[ "$group" == smoke2 ]]; then
      python - "$review/evaluation_summary.json" << "PY"
import json
import sys
from pathlib import Path

summary = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
if summary["engineering_gate"] != "PASS" or summary["synthetic_test"]:
    raise SystemExit("SMOKE2_ENGINEERING_GATE_FAILED")
print("smoke2 engineering gate PASS")
PY
    fi
  done
' _ "$OUT" "$GPU" "$LOG" > "$LOG" 2>&1 < /dev/null &
echo "$!" > "$LOG.pid"
printf 'LOG=%s\n' "$LOG"
tail -f "$LOG"
```

重连后加载本次输出目录的 `paths.sh`。`*_run/raw_claim_sets.jsonl` 保存逐臂原始响应、停止原因和 token 统计。`target_results.jsonl` 保留原始可解析候选、结构拒绝和结构通过的 `UNVERIFIED` 条目。`*_replay/run_summary.json` 记录精确回放状态、cache 命中、零新调用和零 cache 写入。中断后可复用同一封存输入和 cache，在新的 run 目录恢复已有请求结果。

`LOCAL_HF_MODEL_PLACEMENT_FAILURE` 发生在模型加载后迁移到逻辑 `cuda:0` 时。查看日志新增的 `placement_diagnostic` 和 `nvidia-smi` 的当前显存。启动失败时，原输入已封存，尚无生成调用。用空闲物理卡重启同一个 `OUT`，保留配置的 `cuda:0`，由 UUID 将本次物理卡映射为逻辑 `cuda:0`。

## 盲审与成对评估

将某一队列 `*_evaluation` 中的两份 CSV 复制到独立路径后交给评审者。两份表均隐藏实验臂。`review_unblind_key.jsonl` 由研究人员保管。评审依据是目标动作、公共题干以及候选文字，标注的是候选设计的质量。评审者填 `reviewer_id` 和 `reviewer_type`。人工填写 `HUMAN`，AI 辅助评审填写 `AI`。正式人工指标只汇总注明 `HUMAN` 的评分。

- `tal_mc_claim_blind_review.csv` 每行一条原始可解析候选。`candidate_position` 指向同组原始序号。八个标注字段填 `YES` 或 `NO`。`independently_testable` 判断能否以一个有意义的视觉命题单独检查。`independent_evidence_value` 判断其是否能提示一项有用的新观察，辅助线索允许缺少单条动作判别性。`redundant` 标记在组中未贡献独立视觉信息的重复项。`compound_claim` 标记把可独立验证的条件压在一起的情况，连贯运动或状态转换按一个命题检查。`unsupported_specificity`、`unnecessary_conjunction`、`unnecessary_exclusion` 和 `observed_video_assertion` 分别记录缺乏依据的细节、不必要的并列约束、无依据的排除条件和明确声称已观察到视频事实。
- `tal_mc_target_blind_review.csv` 每行一个结构通过候选组。`semantic_usability` 取 `USABLE`、`NEEDS_REVIEW` 或 `UNUSABLE`。原有七项维度沿用 0/1/2 分。`visual_semantic_coverage` 为 0 表示缺少有意义的视觉线索，1 表示覆盖部分相关线索，2 表示覆盖目标动作主要的可观察方面。`discriminability` 衡量相近动作之间的区分程度。`complementarity` 为 0 表示重复或堆叠，1 表示部分互补，2 表示同组提供清楚且不同的证据需求。组内有两条及以上候选时填写。空候选组填 `UNUSABLE`、`visual_semantic_coverage=0` 和 `discriminability=0`，其余分数留空。仅有显式模型弃答理由时填写 `unnecessary_abstention`。`case_types` 与 `notes` 可留空。

完成任一队列的表后可在新的输出目录离线评估。示例使用 TAL30。

```bash
CUDA_VISIBLE_DEVICES="" python -m relive.tal_v43_mc evaluate \
  --experiment-dir "$OUT/tal30_inputs" --run-dir "$OUT/tal30_run" --replay-dir "$OUT/tal30_replay" \
  --claim-review-csv "$OUT/tal30_claim_reviewed.csv" --target-review-csv "$OUT/tal30_target_reviewed.csv" \
  --output-dir "$OUT/tal30_reviewed_evaluation"
```

`evaluation_summary.json` 分别报告 claim-level 比率与 target-level 评分，并保留每个分母。`paired_results.jsonl` 给出 MC1–MC0、MC2–MC1、MC3–MC1 的同题变化。`representative_cases.jsonl` 从已有人工评分中选取覆盖或判别性有收益的病例以及退化病例。`evaluation_report.md` 汇总四臂。生成成本同时记录各臂输入条件下的响应开销和去重后的实际请求开销。空缺人工评分保持未完成状态，两个 smoke2 目标只作工程诊断。

选择策略时，优先看同题覆盖和动作判别性是否上升，再看增加的候选是否贡献独立视觉线索，以及复合、重复和无依据排除是否增加。只有人工检查表明剩余问题来自替代条件、互补条件或顺序关系的混用时，才适合另做 Claim Roles 或 Claim Relationship Planning 的受控实验。
