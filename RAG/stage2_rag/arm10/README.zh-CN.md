# STG `10` 组的 Stage 3 证据搜索和 Adapt

接入沿用你之前 `00` 的封存 `prepared` 作为查询时刻和帧的来源。每个 `TARGET_VISIBLE` 模板走现有 `relive.stg_spatial_evidence` 单帧定位。R0 提议区域并验证 ORIGINAL、KEEP、DROP 和可用的匹配对照。KEEP 不足时按旧控制器执行一次 R1 修复，DROP 后仍获支持时搜索 R2 残余区域。`SAME_TARGET_INSTANCE` 继续留在 Stage 2。

当前 `10` 的 Stage 2 已生成 570 道题的目标模板，对应 2,720 个候选时点。`bridge/coverage.jsonl` 保留全量 780 题、3,682 个时点，其中 962 个由 `NO_STAGE2_TEMPLATE` 记录。`bridge/prepared` 的实际 `READY` 数以旧帧绑定为准。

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

## 3. 复用 `00` 的证据和 Adapt

`baseline_input_equal_query_count` 与 `query_count` 一致时，可以尝试复用 `00` 的完整结果。复用会核对旧运行的代码、配置、查询身份、原图哈希和证据输出。成功时写出新的 `evidence.jsonl`、完整 `query_results.jsonl` 以及包含 3,682 个时点的 `coverage_results.jsonl`。产物记录 `execution_mode=reuse_baseline_00`、零模型调用及零缓存写入，保留历史 R0/R1/R2 轨迹及引用。单帧定位使用目标和帧，因此完全相同的输入可直接共享结果。

```bash
CUDA_VISIBLE_DEVICES= python -m RAG.stage2_rag.arm10.stage3 reuse \
  --bridge-dir "$STG3/bridge" --baseline-run-dir "$STG00/full" \
  --config "$CONFIG" --output-dir "$STG3/reuse00"
```

## 4. 独立执行证据搜索和 Adapt

复用条件不成立或实验需要一次独立运行时，使用已封存的 `bridge/prepared`。先每个数据源选一题做 smoke。设置 `GPU` 为一张空闲卡。smoke 和全量共用本次新缓存，`00` 缓存独立保存。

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
