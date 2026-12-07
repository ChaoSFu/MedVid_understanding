# ReliVE V4.2.5 运行与盲审

V4.2.5 继承 V4.2.4 的语法约束和旧版基础门控。E2 只改写成前瞻性规划指令。E3 加入原子判别线索。E4 从封存的 E3 初次输出重算一项窄门控，模型调用和缓存写入均为零。E5 复用同一 E3 输出，只对符合条件的未覆盖目标追加一次请求。每道题的失败目标同批重试，每个目标最多一次。已有合格结果和具体的合理弃答保留。结构合法但仍待语义审核的主候选保留原样。单纯因为没有画面弃答的明确措辞可触发重试。

默认实验的有效知识输入与 E0/E1 一致，使用同一冻结 Stage 1 结果。若启用直接知识索引，E2–E5 组成一个额外的对照层。旧 E0/E1 的知识输入协议与该层有差异，报表会标出混杂。所有候选为 `UNVERIFIED`，所有 output slots 为 `UNBOUND`，并标记 `downstream_publication_allowed=false`。

## 服务器准备

在 Bash 运行。先激活以前生产该 cohort 的 Conda 环境，并使用原先的 Qwen3.5-9B 配置和模型目录。

```bash
conda activate MedVidU-cu124
RESULTS=/mnt/hdd3/huihui/MedVid_understanding/relive_output/real
V425_REPO=/home/huihui/codes/MedVid_understanding_relive_v425
git clone --single-branch --branch codex/relive-stage2-v425 \
  git@github.com:ChaoSFu/MedVid_understanding.git "$V425_REPO"

cd "$V425_REPO/relive" || exit 1
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
V425_CONFIG="$PWD/configs/qwen35_9b_hypothesis_graph_stage2_v3_1.yaml"
V425_OUT=$(mktemp -d "$RESULTS/stage2_v425_XXXXXX")
GPU=0
git rev-parse HEAD
python -m relive.stage2_target_aware_v425 --help
nvidia-smi --query-gpu=index,name,memory.free,utilization.gpu --format=csv
```

用以下命令定位历史运行。第一个查找 dev90 的原始 E0/E1，第二个查找原来冻结的 smoke6 和 dev90。选择相同的 dev90 cohort seal。E0 路径应含 `raw_run/` 和 `audit/`，E1 路径应含 `B_v424.jsonl`。

```bash
find "$RESULTS" -name batch_summary.json -print0 |
python -c 'import json,sys; from pathlib import Path
for p in filter(None, sys.stdin.buffer.read().decode().split("\0")):
    r=json.loads(Path(p).read_text())
    if r.get("cohort")=="dev90" and r.get("execution_mode")=="run" and r.get("synthetic_test") is False:
        print(r["format"], r["cohort_manifest_sha256"], Path(p).parent)'

find "$RESULTS" -name frozen_sample_manifest.json -print0 |
python -c 'import json,sys; from pathlib import Path
for p in filter(None, sys.stdin.buffer.read().decode().split("\0")):
    d=Path(p).parent
    r=json.loads(d.joinpath("manifest.json").read_text())
    if r.get("cohort") in {"smoke6","dev90"}:
        print(r["cohort"],r["manifest_sha256"],d)'
```

如果服务器只有 dev90 的冻结目录，可用同一个已封存的 `target_extraction` 和对应的 Stage 1 输入创建独立 smoke6。dev90 应继续使用历史封存目录，以便通过 E0/E1 的绑定检查。

```bash
python -m relive.stage2_target_aware_v42 freeze \
  --extraction-dir "$EXTRACTION_DIR" --plain-bank "$PLAIN_BANK" --rag-plans "$RAG_PLANS" \
  --cohort smoke6 --output-dir "$V425_OUT/frozen_smoke6"
```

用查到的绝对路径设置四个变量并保存本次环境。

```bash
SMOKE6_FROZEN=/替换为/原smoke6/frozen
DEV90_FROZEN=/替换为/原dev90/frozen
E0_RUN=/替换为/原V423/dev90/run
E1_RUN=/替换为/原V424/dev90
declare -p RESULTS V425_REPO V425_CONFIG V425_OUT GPU SMOKE6_FROZEN DEV90_FROZEN E0_RUN E1_RUN PYTHONPATH \
  > "$V425_OUT/paths.sh"
printf '%s\n' "$V425_OUT"
```

## 真实 smoke6 与精确回放

保存以下公共依赖脚本到本轮输出根。它运行指定 cohort 的各臂，然后零模型调用回放。模型只在 E2、E3 和有重试的 E5 加载。

```bash
cat > "$V425_OUT/run_arms.sh" <<'BASH'
#!/usr/bin/env bash
set -eo pipefail
run_root=$1
source "$run_root/paths.sh"
kind=$2
frozen=$3
cd "$V425_REPO/relive"
module=relive.stage2_target_aware_v425
destination="$run_root/$kind"
mkdir -p "$destination"
python -m "$module" prepare --cohort-dir "$frozen" --output-dir "$destination/experiment"
for arm in E2 E3 E4 E5; do
  parent=()
  gpu="$GPU"
  case "$arm" in
    E4) parent=(--parent-run "$destination/E3"); gpu="" ;;
    E5) parent=(--parent-run "$destination/E3") ;;
  esac
  common=(--experiment-dir "$destination/experiment" --arm "$arm"
          --config "$V425_CONFIG" --cache-dir "$run_root/cache" "${parent[@]}")
  CUDA_VISIBLE_DEVICES="$gpu" python -u -m "$module" run "${common[@]}" --output-dir "$destination/$arm"
  CUDA_VISIBLE_DEVICES="" python -u -m "$module" replay "${common[@]}" --run-dir "$destination/$arm" \
    --output-dir "$destination/replay_$arm"
  pairs+=(--run "$arm=$destination/$arm" --replay "$arm=$destination/replay_$arm")
done
if [ "$kind" = smoke6 ]; then
  CUDA_VISIBLE_DEVICES="" python -m "$module" smoke-check --experiment-dir "$destination/experiment" "${pairs[@]}" |
    tee "$destination/smoke_gate.json"
else
  pairs+=(--run "E0=$E0_RUN" --run "E1=$E1_RUN")
fi
CUDA_VISIBLE_DEVICES="" python -m "$module" evaluate --experiment-dir "$destination/experiment" "${pairs[@]}" \
  --output-dir "$destination/evaluation" > "$destination/evaluation.log"
BASH

nohup bash "$V425_OUT/run_arms.sh" "$V425_OUT" smoke6 "$SMOKE6_FROZEN" \
  > "$V425_OUT/smoke6.log" 2>&1 < /dev/null &
echo "$!" > "$V425_OUT/smoke6.pid"
tail -f "$V425_OUT/smoke6.log"
```

打开 `smoke6/evaluation/v4_2_5_case_comparison.html`，检查结构、事件 ID、无观测声明、同一事件单一谓词、Dense 所有事件仍独立。检查逐题 flags 和 `smoke6/smoke_gate.json`。门控为 PASS 且 `synthetic_test=false` 的真实烟测通过后，再运行 dev90。

```bash
python - "$V425_OUT/smoke6/smoke_gate.json" <<'PY'
import json, sys
with open(sys.argv[1], encoding="utf-8") as stream:
    gate = json.load(stream)
raise SystemExit(0 if gate["status"] == "PASS" and gate["synthetic_test"] is False else 2)
PY
if [ "$?" -eq 0 ]; then
  nohup bash "$V425_OUT/run_arms.sh" "$V425_OUT" dev90 "$DEV90_FROZEN" \
    > "$V425_OUT/dev90.log" 2>&1 < /dev/null &
  echo "$!" > "$V425_OUT/dev90.pid"
fi
```

重连终端后使用 `source /本轮输出目录/paths.sh` 恢复变量。每个完成的目录都有 manifest，检查 `dev90.log` 和 `dev90/evaluation/`。若某臂中断，原有原始缓存可保留，换一个输出目录并使用同样的输入、配置和 `--cache-dir` 重跑该臂。回放要求输出 JSONL 字节一致、缓存字节一致和零模型调用。两题缺 requirements 时不会调模型。

## 可选直接知识对照

使用服务器上的已封存索引。保留上面的默认历史对照另行输出，在另一个实验根运行同一 cohort 的 E2–E5。用 RAG 结局目录中的 `index`，其中应有 `manifest.json`、`cards.jsonl` 和只读 SQLite 索引。

```bash
RAG_REPO=/home/huihui/codes/MedVid_understanding_rag_stage1
INDEX=/替换为/已封存的RAG实验/index
export PYTHONPATH="$V425_REPO/relive/src:$RAG_REPO"
DIRECT_OUT=$(mktemp -d "$RESULTS/stage2_v425_direct_XXXXXX")
python -m relive.stage2_target_aware_v425 prepare \
  --cohort-dir "$DEV90_FROZEN" --knowledge-index "$INDEX" --output-dir "$DIRECT_OUT/experiment"
```

各臂使用相同的直接知识 preflight。分别运行 `run` 和 `replay`，与上面的参数一致，将 `--experiment-dir` 及输出根改成 `$DIRECT_OUT`。若先做直接知识 smoke，预冻结时使用 `$SMOKE6_FROZEN`。选中的每张卡片和事件匹配关系可在 `knowledge_contexts.jsonl` 中审查。Stage 1 引用、直接候选卡片以及 Stage 2 实际知识使用的判断单独记录。

## 计分与盲审

将 `v4_2_5_claim_quality_review.csv` 发给独立审查者，研究人员保留 `review_unblind_key.jsonl`。dev90 固定取有原始弃答诊断的 9 题、有原始格式失败的 8 题、各任务 4 个按固定 seed 抽取的题。审查这些题各个事件的候选，空行代表该臂没有可送审的候选。无需看源视频或标准答案。

| 维度 | 0 分 | 1 分 | 2 分 |
|---|---|---|---|
| 可观察性 | 无法从画面判断 | 需要补充才能操作 | 可说明未来应查看的现象 |
| 原子性 | 多个独立谓词 | 一个核心谓词但带额外条件 | 一个独立的关系、变化或状态 |
| 目标相关性 | 偏离事件 | 有关但仅为背景 | 直接服务题干指定事件 |
| 判别性 | 仅复述标签或多个事件均适用 | 能缩小范围 | 能指出与合理相邻解释的视觉差异 |
| 知识一致性 | 不符合所给知识或含无来源断言 | 有依据但表达过于绝对 | 与来源和不确定性一致 |
| 非冗余 | 重复同一线索 | 有较多重合 | 提供独立或必要的主线索 |

填整数分数、`reviewer_id` 和 `asserts_video_observation=YES/NO`。无候选的条目可填写 `failure_annotation`、审核人和备注，评分留空。审核者还可复制 `experiment/target_adjudication_template.jsonl` 后填写 `reviewer_id` 和 `expected_targets`，后者是若干 `{"label":"题干中的目标","planable":true}` 项，开放题允许填空数组。请在看到各臂的输出前完成这份题干审查，保持可规划分母固定。

再次执行 `evaluate`，附上 `--target-adjudication` 和/或 `--claim-review`，写入新的输出目录。无独立审核的指标显示为空。分母如下。

- 目标覆盖的分母为提取出的全部目标，覆盖需至少一条经主候选门控且符合输出协议的候选。独立审核后另报合法目标和可规划目标的覆盖，包含被解析漏掉的已审核目标。
- 结构通过率的分母为能从解析结果中逐条清点的候选，含拒收项。无法解析的整题单独计入技术失败。题目完整覆盖的分母为有合法事件列表的题。
- 主动弃答按实际送模型的题计数。不必要弃答按经过独立审核、可规划、实际进入模型的目标计数，保留初次和重试两次出口。
- 显式证据声明按可解析候选文本计数，覆盖一组保守的表达模式。独立语义审核单独复核其余表述。
- E5 的恢复分母为实际重试的目标。初次和重试分别计费，E4 的增量为零。日志中的响应耗时包含复用的原始记录，实际新调用另外报告。
