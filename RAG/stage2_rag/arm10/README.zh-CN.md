# STG `10` 组的 Stage 3 证据搜索和 Adapt

接入沿用你之前 `00` 的封存 `prepared` 作为查询时刻和帧的来源。每个 `TARGET_VISIBLE` 模板走现有 `relive.stg_spatial_evidence` 单帧定位。R0 提议区域并验证 ORIGINAL、KEEP、DROP 和可用的匹配对照。KEEP 不足时按旧控制器执行一次 R1 修复，DROP 后仍获支持时搜索 R2 残余区域。`SAME_TARGET_INSTANCE` 继续留在 Stage 2。

当前 `10` 的 Stage 2 已生成 570 道题的目标模板，对应 2,720 个候选时点。`bridge/coverage.jsonl` 保留全量 780 题、3,682 个时点，其中 962 个由 `NO_STAGE2_TEMPLATE` 记录。`bridge/prepared` 的实际 `READY` 数以旧帧绑定为准。

做 `00` 与 `10` 下游对照时，保留以前 `00` 的独立 Stage 3 结果，按第 4 节用 `10` 自己的 claims 独立运行 Stage 3，再按第 5 节配对执行 Stage 4。第 3 节的离线复用用于核对相同输入下可共享的证据覆盖。

## 1. 恢复环境并定位旧 `00` 根目录

服务器上的 Stage 2 780 题工作树应包含本目录。V4.1 使用此前固定的 `eb8edbf`。找到旧 `00` 中同时包含 `prepared/manifest.json` 和 `full/manifest.json` 的实验根目录；前者用于绑定，后者用于按相同配置复用完整结果。

```bash
source /home/huihui/miniconda3/etc/profile.d/conda.sh
conda activate MedVidU-cu124
CODE=/home/huihui/codes/MedVid_understanding_stage2_rag_stg_780
STG_V41=/home/huihui/codes/MedVid_understanding_stg_v41_eb8edbf
cd "$CODE"
export PYTHONPATH="$STG_V41/relive/src"

STG780=/home/huihui/codes/MedVid_understanding_rag_stage1/RAG/output/stage2_stg780_arm10_jNmAtE
OUT_PARENT=/mnt/hdd3/huihui/MedVid_understanding/relive_output/real
find "$OUT_PARENT" -maxdepth 4 -type f -path '*/prepared/manifest.json' -print
```

将 `STG00` 设置成实际旧实验根目录。若当时用了不同配置，`CONFIG` 指向那份配置。旧实验的 `server_variables.sh` 中记录了配置路径。

```bash
STG00=/填写旧00的Stage3根目录
CONFIG="$STG_V41/relive/configs/qwen35_9b_relive_spatial_proposal_v3.yaml"
STG3=$(mktemp -d "$OUT_PARENT/stg_stage3_arm10_XXXXXX")
printf '%s\n' "$STG3"
```

## 2. 绑定 Stage 3

把 `STAGE2_REPLAY` 设成通过验收的既有 `10` 全量回放目录。手头没有回放时，用以下两条命令从旧 Stage 2 缓存生成新审计。

```bash
STAGE2_REPLAY="$STG3/stage2_replay"
CUDA_VISIBLE_DEVICES= python -m RAG.stage2_rag replay --arm 10 \
  --preflight-dir "$STG780/preflight" --cache-dir "$STG780/cache" \
  --run-dir "$STG780/run" --output-dir "$STAGE2_REPLAY"
```

```bash
python -m RAG.stage2_rag.arm10.stage3 prepare \
  --stage2-preflight-dir "$STG780/preflight" --stage2-run-dir "$STG780/run" \
  --stage2-replay-dir "$STAGE2_REPLAY" --baseline-prepared-dir "$STG00/prepared" \
  --output-dir "$STG3/bridge"
```

## 3. 可选的同输入复用审计

`baseline_input_equal_query_count` 与 `query_count` 一致时，可以尝试复用 `00` 的完整结果。复用会核对旧运行的代码、配置、查询身份、原图哈希和证据输出。成功时写出新的 `evidence.jsonl`、完整 `query_results.jsonl` 以及包含 3,682 个时点的 `coverage_results.jsonl`。产物记录 `execution_mode=reuse_baseline_00`、零模型调用及零缓存写入，保留历史 R0/R1/R2 轨迹及引用。单帧定位使用目标和帧，因此完全相同的输入可直接共享结果。

```bash
CUDA_VISIBLE_DEVICES= python -m RAG.stage2_rag.arm10.stage3 reuse \
  --bridge-dir "$STG3/bridge" --baseline-run-dir "$STG00/full" \
  --config "$CONFIG" --output-dir "$STG3/reuse00"
```

## 4. 独立执行证据搜索和 Adapt

独立对照使用已封存的 `bridge/prepared`。先每个数据源选一题做 smoke。设置 `GPU` 为一张空闲卡。smoke 和全量共用 `10` 自己的 Stage 3 缓存。

在提交 GPU 任务前，校验当前 Stage 3 代码和配置与旧运行的指纹一致。

```bash
python - "$STG00/full/protocol.json" "$CONFIG" <<'PY'
import json
import sys
from pathlib import Path
from relive.config import load_config
from relive.stg_spatial_evidence.runner import _implementation_hash
from relive.storage.artifacts import stable_hash

old = json.loads(Path(sys.argv[1]).read_text())
if old["implementation_sha256"] != _implementation_hash() or old["config_sha256"] != stable_hash(load_config(sys.argv[2])):
    raise SystemExit("Stage 3 代码或配置与旧 00 结果不一致")
print("Stage 3 code and config match 00")
PY
```

```bash
GPU=0
nohup env CUDA_VISIBLE_DEVICES="$GPU" PYTHONUNBUFFERED=1 \
  python -m relive.stg_spatial_evidence run \
  --prepared-dir "$STG3/bridge/prepared" --config "$CONFIG" --cache-dir "$STG3/cache" \
  --questions-per-dataset 1 --progress-every 1 --resume --output-dir "$STG3/smoke" \
  >> "$STG3/smoke.log" 2>&1 &
tail -f "$STG3/smoke.log"
```

smoke 完成后核对 `TECHNICAL_FAILURE` 数量和 R0/R1/R2 轨迹。全量使用同配置并去掉抽样参数。`bridge/prepare_summary.json` 的 `fresh_call_upper_bound` 给出全量理论调用上限。运行中断后使用同一输出目录和 `--resume` 继续。

```bash
nohup env CUDA_VISIBLE_DEVICES="$GPU" PYTHONUNBUFFERED=1 \
  python -m relive.stg_spatial_evidence run \
  --prepared-dir "$STG3/bridge/prepared" --config "$CONFIG" --cache-dir "$STG3/cache" \
  --resume --output-dir "$STG3/full" >> "$STG3/full.log" 2>&1 &
tail -f "$STG3/full.log"
```

```bash
CUDA_VISIBLE_DEVICES= python -m relive.stg_spatial_evidence replay \
  --prepared-dir "$STG3/bridge/prepared" --config "$CONFIG" --cache-dir "$STG3/cache" \
  --run-dir "$STG3/full" --output-dir "$STG3/full_replay"
cat "$STG3/full/runtime_summary.json" "$STG3/full_replay/cache_replay_audit.json"
```

查阅 `evidence.jsonl` 获取证据框，查阅 `query_results.jsonl` 获取干预与 Adapt 轨迹。全量覆盖率使用 `bridge/coverage.jsonl` 维护完整分母。使用过去 `00` 结果进行对照时按 `sample_key` 和 `query_time_seconds` 对齐。STG 标注 IoU 属于单独的离线评估。

## 5. 比较独立 Stage 3 并运行配对 Stage 4

`prepare` 校验 `00/full` 与 `10/full` 的独立运行、代码、模型、配置和帧绑定。`stage3_comparison.json` 给出全量查询和共同可绑定查询上的证据覆盖、证据等级、R1/R2 次数。第 3 节生成的 `reuse00` 产物会被拒绝为正式对照的输入。

Stage 4 使用原有紧框答题模型与解码器。每组读取自己的证据提示，两组共享问题、原图、时间表、模型和解码设置。缺少提示的时点允许从同一原图作答，Stage 3 缺证据情况仍记录在制备和评分文件中。两组的答题缓存分别保存。

Stage 4 依赖加入配对答题模块的 V4.1 提交 `3d8c6e3`。这个提交的 Stage 3 实现与此前固定的 `eb8edbf` 一致。

```bash
QA_CODE=/home/huihui/codes/MedVid_understanding_stg_qa_3d8c6e3
QA_COMMIT=3d8c6e3fbb405429510a7ad3b0c08045479e5efb
if [ ! -e "$QA_CODE" ]; then
  git -C "$CODE" fetch origin codex/relive-stg-claim-bank-v41 &&
  GIT_LFS_SKIP_SMUDGE=1 git -C "$CODE" worktree add --detach "$QA_CODE" "$QA_COMMIT"
fi
test "$(git -C "$QA_CODE" rev-parse HEAD)" = "$QA_COMMIT" &&
cd "$CODE" && export PYTHONPATH="$QA_CODE/relive/src"

DATA="$QA_CODE/data_json/medvidu_task_subsets_trainval_v1"
PAIR="$STG3/pair_00_vs_10"
python -m RAG.stage2_rag.arm10.stage4 prepare \
  --stage3-00-root "$STG00" --bridge-dir "$STG3/bridge" \
  --stage3-10-run-dir "$STG3/full" --public-dir "$DATA/stg_v41_inputs" \
  --output-dir "$PAIR/prepared"
```

`prepare` 只读取公开清单和 Stage 3 结果。可先在 `run` 与 `replay` 中添加 `--questions-per-dataset 1` 并使用 `/smoke` 和 `/smoke_replay` 输出目录。全量使用下面的命令。每道有原图可用的题在两组分别调用一次。若进程中断，用新的 `--output-dir` 和同一个 `--cache-dir` 继续，命中当前组已保存的请求。

```bash
nohup env CUDA_VISIBLE_DEVICES="$GPU" PYTHONUNBUFFERED=1 \
  python -m RAG.stage2_rag.arm10.stage4 run \
  --prepared-dir "$PAIR/prepared" --config "$CONFIG" --cache-dir "$PAIR/cache" \
  --output-dir "$PAIR/full" > "$PAIR/stage4.log" 2>&1 &
tail -f "$PAIR/stage4.log"
```

```bash
CUDA_VISIBLE_DEVICES="" python -m RAG.stage2_rag.arm10.stage4 replay \
  --prepared-dir "$PAIR/prepared" --config "$CONFIG" --cache-dir "$PAIR/cache" \
  --run-dir "$PAIR/full" --output-dir "$PAIR/replay" &&
python -m RAG.stage2_rag.arm10.stage4 evaluate \
  --run-dir "$PAIR/full" --data-dir "$DATA" --output-dir "$PAIR/eval"
```

`evaluate` 在模型输出封存后读取 GT。`eval/summary.json` 给出相同可评分时点上的 Recall@0.5 和平均 IoU，以及 `10−00` 的差值。未出框计零。报告也包含共同 Stage 3 输入与 `10` 缺上游模板的子集。旧 `00` 与现有 `10` 的 Stage 1 规划合同和未规划处理可能不同，配对结果比较两套完整方案。
