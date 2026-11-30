# STG 单帧空间证据定位与 Adapt

输入是 V3 全量 STG Claim Bank 的 fresh 和 exact replay，以及已封存的 STG 公开运行清单。每题的 `OBJECT / TARGET_VISIBLE` 按问题要求的每个查询时刻展开。`TEMPORAL_EVENT / SAME_TARGET_INSTANCE` 留在原 Claim Bank。79 个 question-only 模板随其他模板一起运行，输出保留 `source_conditioning` 和 `source_template_gate_state`。

片段时间沿用仓库的 E-VQA/TimeLens 映射，由 `(当前 sampled_video_frames 值 − 首帧值) / 数据集 source-reference Hz` 计算。CholecTrack20 为 25，CoPESD 为 1，EgoSurgery 为 0.5。公开清单的 780 题共有 3,682 个查询时刻。两条 CoPESD 查询距最近帧 1 秒，固定报告为 `QUERY_TIME_NOT_EXACT`。其余 3,680 个时刻仍须核对服务器上的实际图像和 SHA-256。

定位和 Adapt 复用 ReliVE-Spatial 的单帧提示、遮挡、匹配对照和控制器。

- R0 提议一个区域。`KEEP_TARGET` 保留该区域，`DROP_TARGET` 遮挡该区域。若能构造尺寸相同且与目标区域不重叠的对照，运行 `DROP_MATCHED_CONTROL`。所有遮挡使用同样的灰色算子。
- 原图支持、可用对照稳定且 KEEP 不足时，R1 只允许一次修复。修复区域执行相同干预。
- KEEP 和 DROP 均支持时，R2 从已经遮住主区域的画面找一次剩余区域。剩余区域单独通过 KEEP 后，再检查两块区域的 KEEP 和 DROP。两块证据始终按独立矩形输出。
- `MATCHED_CONTROL_DEPENDENCY`、`DEPENDENCY_SUPPORTED_NO_CONTROL`、`PRIMARY_SUFFICIENT_ONLY` 和 `UNION_SUPPORTED_WITHOUT_MATCHED_CONTROL` 表示不同的干预测试结果。框表示支持区域。跨时刻实例关联、STG 标注 IoU、正式证书和最终 QA 答案属于后续实验。

## 服务器准备

在已有 V3 代码的独立 checkout 应用 STG 空间代码后，使用下面的 Bash 命令。整段放在同一个终端执行。如果已经设置了 `$FULL_ROOT`，使用该目录。否则自动查找且仅接受一个覆盖 780 条并已通过零调用 replay 的 V3 结果。

```bash
source /home/huihui/miniconda3/etc/profile.d/conda.sh
conda activate MedVidU-cu124

CODE=/home/huihui/codes/MedVid_understanding_stg_v3
cd "$CODE/relive"
RUN_PYTHON="$(command -v python)"
export PYTHONPATH="$PWD/src"
OUT_PARENT=/mnt/hdd3/huihui/MedVid_understanding/relive_output/real
FRAME_ROOT=/mnt/hdd3/huihui/hh_datas/MedVidU/valdata
DATA_DIR="$CODE/data_json/medvidu_task_subsets_trainval_v1/stg_v41_inputs"
CONFIG="$PWD/configs/qwen35_9b_relive_spatial_proposal_v3.yaml"

if [[ -z "${FULL_ROOT:-}" ]]; then
  FULL_ROOT="$("$RUN_PYTHON" - "$OUT_PARENT" <<'PY'
import json
import sys
from pathlib import Path

parent = Path(sys.argv[1])
paths = set(parent.glob('stg_query_templates_v3_*/replay/cache_replay_audit.json'))
paths.update(parent.glob('stg_query_templates_v3_*/*/replay/cache_replay_audit.json'))
matches = []
for path in sorted(paths):
    run = path.parent.parent
    summary = run / 'run/generation_summary.json'
    if not summary.is_file():
        continue
    audit = json.loads(path.read_text())
    stats = json.loads(summary.read_text())
    if (stats.get('complete_source_coverage') is True and stats.get('sample_count') == 780
        and stats.get('synthetic_test') is False and audit.get('cache_hits') == 780
        and audit.get('status') == 'PASS' and audit.get('new_model_calls') == 0):
        matches.append(run)
if len(matches) != 1:
    sys.exit('请将 FULL_ROOT 设为实际的 V3 全量结果目录。匹配结果：' + str(list(map(str, matches))))
print(matches[0])
PY
)"
fi

EVIDENCE_ROOT="$OUT_PARENT/stg_spatial_evidence_v1_$(date +%Y%m%d_%H%M%S)"
PREPARED="$EVIDENCE_ROOT/prepared"
SPATIAL_CACHE="$EVIDENCE_ROOT/cache"

test -f "${FULL_ROOT:?}/run/manifest.json" &&
test -f "$FULL_ROOT/replay/manifest.json" &&
test -f "$DATA_DIR/manifest.json" &&
test -f "$CONFIG" &&
test -d "$FRAME_ROOT" &&
"$RUN_PYTHON" -m relive.stg_spatial_evidence --help &&
mkdir "$EVIDENCE_ROOT" &&
(for name in RUN_PYTHON PYTHONPATH EVIDENCE_ROOT PREPARED SPATIAL_CACHE CONFIG; do
  printf 'export %s=%q\n' "$name" "${!name}"
done) > "$EVIDENCE_ROOT/server_variables.sh" &&
"$RUN_PYTHON" -m relive.stg_spatial_evidence prepare \
  --data-dir "$DATA_DIR" --claim-run-dir "$FULL_ROOT/run" \
  --claim-replay-dir "$FULL_ROOT/replay" --frame-root "$FRAME_ROOT" \
  --output-dir "$PREPARED" &&
cat "$PREPARED/prepare_summary.json"
```

`prepare` 只打开公开 STG 清单和结构化 V3 产物，再读取精确帧验证文件与哈希。期望 `question_count=780`、`query_count=3682`，其中 `READY=3680`、`QUERY_TIME_NOT_EXACT=2`。如果出现 `MISSING_FRAME` 或 `INVALID_FRAME`，先检查数据挂载和清单记录。终端重开后可以 `source` 新目录中的 `server_variables.sh` 恢复运行参数。

## 三数据源 smoke 和零调用回放

每个数据源选源顺序中的第一题，合计三题、十四个查询时刻。根据服务器显卡占用选择 `CUDA_VISIBLE_DEVICES`。

```bash
nohup env CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$PYTHONPATH" \
  "$RUN_PYTHON" -u -m relive.stg_spatial_evidence run \
  --prepared-dir "$PREPARED" --config "$CONFIG" --cache-dir "$SPATIAL_CACHE" \
  --questions-per-dataset 1 --progress-every 1 --output-dir "$EVIDENCE_ROOT/smoke" \
  > "$EVIDENCE_ROOT/smoke.log" 2>&1 &

tail -f "$EVIDENCE_ROOT/smoke.log"
```

出现最终汇总后停止 `tail`，执行回放。`query_results.jsonl` 和 `evidence.jsonl` 要逐字节一致。

```bash
test -f "$EVIDENCE_ROOT/smoke/manifest.json" &&
CUDA_VISIBLE_DEVICES= "$RUN_PYTHON" -m relive.stg_spatial_evidence replay \
  --prepared-dir "$PREPARED" --config "$CONFIG" --cache-dir "$SPATIAL_CACHE" \
  --questions-per-dataset 1 --run-dir "$EVIDENCE_ROOT/smoke" --output-dir "$EVIDENCE_ROOT/smoke_replay" &&
cat "$EVIDENCE_ROOT/smoke/runtime_summary.json" "$EVIDENCE_ROOT/smoke_replay/cache_replay_audit.json"
```

全量前核对 smoke 有 14 个 READY 查询、零 `TECHNICAL_FAILURE`，回放 `exact_result_comparison=PASS`、`new_model_calls=0`、`cache_writes=0`。空间状态可以包含 `PROPOSAL_UNRESOLVED`、`BASE_UNSUPPORTED` 或可审计的 Adapt 失败。

## 全量定位、Adapt 和回放

沿用同一份 `prepared`、配置和空间缓存。全量包括 smoke 查询的缓存命中。每个 READY 查询至多 14 次模型调用，这个上限覆盖 R0、R1 和 R2。`--max-new-calls` 可以降低单次执行的模型预算。

```bash
nohup env CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$PYTHONPATH" \
  "$RUN_PYTHON" -u -m relive.stg_spatial_evidence run \
  --prepared-dir "$PREPARED" --config "$CONFIG" --cache-dir "$SPATIAL_CACHE" \
  --output-dir "$EVIDENCE_ROOT/full" \
  > "$EVIDENCE_ROOT/full.log" 2>&1 &

tail -f "$EVIDENCE_ROOT/full.log"
```

如果中断，用同一条 `run` 命令加 `--resume`，继续使用同一个 `full` 目录和缓存。把日志重定向改为 `>>` 可保留第一次执行日志。`usage_this_invocation` 只统计当前进程，之前已封存的查询计入 `resumed_checkpoints`。

```bash
test -f "$EVIDENCE_ROOT/full/manifest.json" &&
CUDA_VISIBLE_DEVICES= "$RUN_PYTHON" -m relive.stg_spatial_evidence replay \
  --prepared-dir "$PREPARED" --config "$CONFIG" --cache-dir "$SPATIAL_CACHE" \
  --run-dir "$EVIDENCE_ROOT/full" --output-dir "$EVIDENCE_ROOT/full_replay" &&
cat "$EVIDENCE_ROOT/full/runtime_summary.json" "$EVIDENCE_ROOT/full_replay/cache_replay_audit.json"
```

`full/evidence.jsonl` 每行对应一个查询时刻，含证据等级、R0/R1/R2 来源、归一化和原帧像素坐标以及空证据原因。`full/query_results.jsonl` 含候选框、控制器路径、干预像素审计和原始模型响应引用。`full/runtime_summary.json` 汇总定位结果、修复次数和残余搜索次数。
