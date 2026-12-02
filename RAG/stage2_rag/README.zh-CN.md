# Stage 2 RAG 的 STG 同题对照

首版使用冻结队列里的 30 道 STG 题。四组共用 STG V4.1 的 Qwen 后端、原始模板、约束解码和结果校验。四组均有同样的知识使用说明和 `knowledge_cards` 输入字段。Stage 2 RAG 关闭时该字段为空。开启时，两组读取预检已冻结的同题卡片。检索只用原始 question 和 `qa_type`。公开目标和采样网格仍由题目编译。

| 组别 | 已保存的 Stage 1 计划 | Stage 2 知识卡片 |
|---|---|---|
| `00` | 无 RAG | 空 |
| `10` | 有 RAG | 空 |
| `01` | 无 RAG | 同题冻结卡片 |
| `11` | 有 RAG | 同题冻结卡片 |

Stage 1 的弃答和技术失败保留在所有组的分母中，对应样本记为 `UPSTREAM_NOT_PLANNED`。可生成的样本每组最多一次文本调用。保留的模板都是 `UNVERIFIED` 和 `NOT_SEARCHED`。V4.1 STG 的输出限于目标可见性、可选实例关联和需求引用。知识卡片可以影响这些选择。扩展为自由文本的器械辨别描述需要单独的输出协议。

如果 `--stage1-no-rag` 指向旧 `stage1_all`，`10−00` 和总效应包含 Stage 1 历史提示与校验差异。`01−00` 与 `11−10` 各自复用一模一样的 Stage 1 计划。若服务器已有配对实验生成的同模板空卡片 `baseline` 目录，传它即可得到匹配版 Stage 1 对照。

## 1. 在服务器通过 Git 获取代码

从运行过 Stage 1 RAG 的工作区获取两个代码版本。Stage 2 实验代码和 STG V4.1 各用一个 worktree，历史运行继续从原目录读取。V4.1 依赖固定在 `eb8edbf`，用带提交号的目录避免误用早期同名包。

```bash
conda activate MedVidU-cu124
RAG_RESULTS_REPO=/home/huihui/codes/MedVid_understanding_rag_stage1
RAG_REPO=/home/huihui/codes/MedVid_understanding_stage2_rag_stg
git -C "$RAG_RESULTS_REPO" fetch origin codex/relive-stage2-rag-stg
if [ ! -e "$RAG_REPO" ]; then
  GIT_LFS_SKIP_SMUDGE=1 git -C "$RAG_RESULTS_REPO" worktree add --detach "$RAG_REPO" FETCH_HEAD
fi

STG_V41_COMMIT=eb8edbf01db8fbec1cc48427e0244c799d59902c
STG_V41_REPO=/home/huihui/codes/MedVid_understanding_stg_v41_eb8edbf
if [ ! -e "$STG_V41_REPO" ]; then
  git -C "$RAG_RESULTS_REPO" fetch origin codex/relive-stg-claim-bank-v41 &&
  GIT_LFS_SKIP_SMUDGE=1 git -C "$RAG_RESULTS_REPO" worktree add --detach \
    "$STG_V41_REPO" "$STG_V41_COMMIT"
fi
cd "$RAG_REPO"
export PYTHONPATH="$STG_V41_REPO/relive/src"
test "$(git -C "$STG_V41_REPO" rev-parse HEAD)" = "$STG_V41_COMMIT" &&
python - "$STG_V41_REPO" <<'PY'
import sys
from pathlib import Path
from relive.stg_claim_bank_v41 import scope

expected = Path(sys.argv[1], 'relive/src/relive/stg_claim_bank_v41/scope.py').resolve()
loaded = Path(scope.__file__).resolve()
if loaded != expected:
    raise SystemExit(f'Wrong V4.1 import: {loaded}. Expected {expected}')
print('V4.1 scope loaded from', loaded)
PY
```

看到 `V4.1 scope loaded from` 后再执行预检。`STG_V41_CHECKOUT_REQUIRED` 如果指向 `relive.stg_claim_bank_v41.scope`，重新执行这一节以选中固定版本。已成功冻结的 `cohort/` 可继续使用，从预检开始即可。

## 2. 从服务器已有结果重建题集并预检

`STAGE1_RAG_RUN` 指向 `c2fbe929…` 批量结果的 `run/`，其中有 `plans.jsonl` 和 `execution_traces.jsonl`。`RAG_SOURCE_EXP` 指向当初提供完整 question-only manifest 和检索索引的目录。先按固定种子重建 120 道的冻结题集，再由 Stage 2 选出其中的 30 道 STG。两步都在 CPU 上执行。

```bash
RAG_SOURCE_EXP="$RAG_RESULTS_REPO/RAG/output/stage1_rag_smoke_20261128_233005"
STAGE1_RAG_RUN="$RAG_RESULTS_REPO/RAG/output/stage1_rag_tal_stg_dense_VCSLmS/run"
STAGE2_EXP=$(mktemp -d "$RAG_RESULTS_REPO/RAG/output/stage2_rag_stg_XXXXXX")
COHORT="$STAGE2_EXP/cohort"

python -m RAG.stage1_rag_v11.paired prepare \
  --runtime-manifest "$RAG_SOURCE_EXP/questions/question_runtime_manifest.jsonl" \
  --rag-plans "$STAGE1_RAG_RUN/plans.jsonl" \
  --rag-traces "$STAGE1_RAG_RUN/execution_traces.jsonl" \
  --output-dir "$COHORT"
sha256sum "$COHORT/manifest.json"
```

原 120 题的清单 SHA-256 是 `5b4f7afc6d40eee4675dbe2710bb62f16b89c9648201bd86ca09ac8493a9ba0c`。同一批原始输入应重建出这个哈希。

```bash
STAGE1_NO_RAG=/mnt/hdd3/huihui/MedVid_understanding/relive_output/real/medvidu_claim_bank_v11_smoke_20261120_181359/stage1_all
STAGE2_INDEX="$RAG_SOURCE_EXP/index"
STAGE2_CONFIG="$STG_V41_REPO/relive/configs/qwen35_9b_stg_claim_bank_v41.yaml"

python -m RAG.stage2_rag preflight \
  --cohort-dir "$COHORT" --stage1-no-rag "$STAGE1_NO_RAG" \
  --index-dir "$STAGE2_INDEX" --config "$STAGE2_CONFIG" \
  --output-dir "$STAGE2_EXP/preflight" &&
printf 'STAGE2_EXP=%s\n' "$STAGE2_EXP"
```

真实旧基线需要原 `stage1_all` 下的完整 `samples/` 与导出。已有空卡片匹配基线时把 `STAGE1_NO_RAG` 指向该次 `baseline/`。索引路径使用当时保存的 `index/`，其中有 `manifest.json` 和 `index.sqlite`。历史结果目录和新产物分别保存。预检应得到 `sample_count=30`、`status=READY` 和零模型调用。

## 3. 先跑固定的 5 题 smoke，再跑 30 题

从 `nvidia-smi` 选择空闲 GPU，替换下方的 `GPU=0`。脚本依次运行 `00`、`10`、`01`、`11`，并做只读缓存回放。两轮共用实验缓存。先看 smoke 的 `generation_summary.json` 和 `cache_replay_audit.json`，再启动 30 题对照。

```bash
GPU=0
nvidia-smi --query-gpu=index,name,memory.free,utilization.gpu --format=csv
CUDA_VISIBLE_DEVICES="$GPU" bash "$RAG_REPO/RAG/stage2_rag/run_matrix.sh" \
  "$STAGE2_EXP/preflight" "$STAGE2_EXP/smoke5" "$STAGE2_EXP/cache" 5

STAGE2_LOG="$STAGE2_EXP/stg30.log"
nohup env CUDA_VISIBLE_DEVICES="$GPU" PYTHONUNBUFFERED=1 \
  bash "$RAG_REPO/RAG/stage2_rag/run_matrix.sh" \
  "$STAGE2_EXP/preflight" "$STAGE2_EXP/stg30" "$STAGE2_EXP/cache" \
  > "$STAGE2_LOG" 2>&1 &
echo "$!" > "$STAGE2_EXP/stg30.pid"
tail -f "$STAGE2_LOG"
```

### 逐个执行 `10`、`01`、`11`

也可以逐臂运行。与已启动的矩阵脚本共享输出目录时，请等它退出再单独运行。`00` 用相同入口生成，参加四组合并统计。

```bash
ARM=10  # 依次改为 01、11 和 00
CUDA_VISIBLE_DEVICES="$GPU" python -u -m RAG.stage2_rag run \
  --arm "$ARM" --preflight-dir "$STAGE2_EXP/preflight" --cache-dir "$STAGE2_EXP/cache" \
  --output-dir "$STAGE2_EXP/stg30/run/$ARM" --resume

python -m RAG.stage2_rag replay \
  --arm "$ARM" --preflight-dir "$STAGE2_EXP/preflight" --cache-dir "$STAGE2_EXP/cache" \
  --run-dir "$STAGE2_EXP/stg30/run/$ARM" --output-dir "$STAGE2_EXP/stg30/replay/$ARM"
```

四组齐全后汇总。若已使用脚本，可直接查看它生成的同一份 `comparison.json`。

```bash
python -m RAG.stage2_rag compare --preflight-dir "$STAGE2_EXP/preflight" \
  --run-root "$STAGE2_EXP/stg30/run" --output-dir "$STAGE2_EXP/stg30/comparison"
cat "$STAGE2_EXP/stg30/comparison/comparison.json"
```

`run/<arm>/claim_bank.jsonl` 每题一条，包含 Stage 1 状态、冻结需求、原题编译的时间范围、卡片 ID 和生成校验记录。`run/<arm>/claims.jsonl` 是可供后续审查的模板。`comparison.json` 统计同一分母上的结构可用率、弃答或失效状态和交互差。需求引用是否相关以及假设是否有帮助仍需语义审查。全程不读视频或 GT，无 Stage 1 重跑。Replay 用原路径的缓存与同一题数，逐行验证并检查缓存字节未变化。

## 4. 用 RAG Stage 1 跑全部 780 道 STG 题

`arm10` 预检按源记录索引保留 question manifest 中的每一道 STG 题，包括问题文本重复的记录。它核对两份封存输入和每道题的身份，只取既有 RAG Stage 1 计划的 requirements 和状态。全量运行沿用 `10` 组的 V4.1 模板及跳过策略，Stage 2 `knowledge_cards` 为空。用新实验目录和缓存即可保留 30 题实验。

先按第 1 节进入含有 `RAG.stage2_rag.arm10` 的工作树，并设置固定的 V4.1 `PYTHONPATH`。下方预检可以在 CPU 上执行。`OLD_STAGE2` 使用已完成 30 题实验的实际路径，复用其中的模型配置。

```bash
QUESTIONS_DIR="$RAG_RESULTS_REPO/RAG/output/stage1_rag_smoke_20261128_233005/questions"
STAGE1_RAG_RUN="$RAG_RESULTS_REPO/RAG/output/stage1_rag_tal_stg_dense_VCSLmS/run"
OLD_STAGE2="$RAG_RESULTS_REPO/RAG/output/stage2_rag_stg_EJctEg"
STG780=$(mktemp -d "$RAG_RESULTS_REPO/RAG/output/stage2_stg780_arm10_XXXXXX")

python -m RAG.stage2_rag.arm10 \
  --questions-dir "$QUESTIONS_DIR" \
  --stage1-rag-run "$STAGE1_RAG_RUN" \
  --config "$OLD_STAGE2/preflight/config.json" \
  --output-dir "$STG780/preflight" &&
printf 'STG780=%s\n' "$STG780"
```

预检应得到 `status=READY`、`sample_count=780` 和 `arms=["10"]`。检查 `stage2_eligible_count` 了解会送入 Stage 2 推理的题数。已完成的 Stage 1 批次中有 572 题具备可用 requirements，另有 200 题弃答、8 题技术失败。这 208 题在 Claim Bank 里保留为 `UPSTREAM_NOT_PLANNED`，有效模板的最终数量取决于 Stage 2 的输出校验。

```bash
nvidia-smi --query-gpu=index,name,memory.free,utilization.gpu --format=csv
GPU=0  # 选择一张空闲卡
LOG="$STG780/run_$(date +%Y%m%d_%H%M%S).log"

nohup env CUDA_VISIBLE_DEVICES="$GPU" PYTHONUNBUFFERED=1 \
  python -m RAG.stage2_rag run --arm 10 \
  --preflight-dir "$STG780/preflight" --cache-dir "$STG780/cache" \
  --output-dir "$STG780/run" --resume > "$LOG" 2>&1 &
printf 'PID=%s\nLOG=%s\n' "$!" "$LOG"
tail -f "$LOG"
```

中断后恢复原 `STG780` 路径和 Python 环境，再执行同一段后台命令。完成后检查 `claim_bank.jsonl` 有 780 行，`stage2_retrieval_status_counts` 为 `{"DISABLED":780}`。`claims.jsonl` 是展开后的待验证模板，行数根据每题保留的模板数变化。

```bash
wc -l "$STG780/run/claim_bank.jsonl" "$STG780/run/claims.jsonl"
cat "$STG780/run/generation_summary.json"

python -m RAG.stage2_rag replay --arm 10 \
  --preflight-dir "$STG780/preflight" --cache-dir "$STG780/cache" \
  --run-dir "$STG780/run" --output-dir "$STG780/replay"
cat "$STG780/replay/cache_replay_audit.json"
```

全量模板通过回放后，可以接入[与 `00` 同帧的 Stage 3 证据搜索和 Adapt](arm10/README.zh-CN.md)。
