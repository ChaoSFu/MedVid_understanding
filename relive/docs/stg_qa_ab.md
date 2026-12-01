# STG 答题 A/B

每道题每组执行一次 VLM 推理。A 组读取原题和按问题时间排序的原始帧。B 组读取相同问题和相同原始帧，并获得 ReliVE 已采纳区域的文本坐标提示。两组使用同一模型、解码设置和逐帧输出格式。提示坐标来自冻结的空间证据产物，按图像序号给出，原图供模型核对目标实例并输出紧框。

冻结的原图时间表最多包含 8 帧。未精确对帧的时刻留在结果的时间表里。两组都允许模型对模糊实例返回 null。一个问题在所有时刻都没有区域提示时，两组共享完全相同的一次请求。默认测试每个数据源按原始记录索引的第一题，也可以用重复的 --source-record-index 固定题目清单。

评分前校验本轮产物和来源数据的哈希。GT 只通过 evaluate 读取，同一批有 GT 的精确对帧查询用于两组评分。漏框在 Recall@0.5 和整体平均 IoU 中计为零。评估同时输出 B 组原样复用提示坐标的比例。在这个 smoke 中，三题已经用于看图和误差分析。正式比较用另外预先固定的一批题。

## 服务器 smoke

在已有的 STG V3 checkout 拉取本功能所在分支后，用 Bash 执行。EVIDENCE_ROOT 指向上次通过回放的空间实验目录，其中有 full/ 和 prepared/。

```bash
CODE=/home/huihui/codes/MedVid_understanding_stg_v3
source /home/huihui/miniconda3/etc/profile.d/conda.sh
conda activate MedVidU-cu124
cd "$CODE/relive"
export PYTHONPATH="$PWD/src"
RUN_PYTHON="$(command -v python)"
DATA="$CODE/data_json/medvidu_task_subsets_trainval_v1"
CONFIG="$PWD/configs/qwen35_9b_relive_spatial_proposal_v3.yaml"

test -f "${EVIDENCE_ROOT:?请先指定已完成的 STG 空间实验目录}/full/manifest.json"
test -f "$EVIDENCE_ROOT/prepared/manifest.json"
AB_ROOT="$EVIDENCE_ROOT/stg_qa_ab_smoke_$(date +%Y%m%d_%H%M%S)"
mkdir "$AB_ROOT"
```

从三个数据源各选已经查看过的那题。下面用 GPU 0，GPU 编号可以换成当前空闲的卡。

```bash
nohup env CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$PYTHONPATH" \
  "$RUN_PYTHON" -u -m relive.stg_qa_ab run \
  --evidence-root "$EVIDENCE_ROOT" --public-dir "$DATA/stg_v41_inputs" \
  --source-record-index 1700 --source-record-index 1701 --source-record-index 1709 \
  --config "$CONFIG" --cache-dir "$AB_ROOT/cache" --output-dir "$AB_ROOT/run" \
  > "$AB_ROOT/smoke.log" 2>&1 &
tail -f "$AB_ROOT/smoke.log"
```

三题合计 14 个精确查询时刻。第一次运行的上限是 6 次模型调用，后续同参数运行可复用自己的 A/B 缓存。运行中断后可以用新的 output-dir 重跑同一命令，保持 cache-dir 和输入固定。两组逐题的答案、原帧哈希、提示哈希和模型 token 计数保存在 run/answers.jsonl，确切的选题和提示保存在 run/questions.jsonl。

## 回放和离线评分

生成 run/manifest.json 后，执行下列命令。回放重建完全相同的答案文件，并记录新模型调用数和缓存写入数。评分输出逐时刻的 IoU、预测面积比、命中变化和提示复用率。

```bash
test -f "$AB_ROOT/run/manifest.json" &&
CUDA_VISIBLE_DEVICES="" "$RUN_PYTHON" -m relive.stg_qa_ab replay \
  --run-dir "$AB_ROOT/run" --config "$CONFIG" --cache-dir "$AB_ROOT/cache" \
  --output-dir "$AB_ROOT/replay" &&
"$RUN_PYTHON" -m relive.stg_qa_ab evaluate \
  --run-dir "$AB_ROOT/run" --data-dir "$DATA" --output-dir "$AB_ROOT/eval" &&
cat "$AB_ROOT/replay/cache_replay_audit.json" &&
"$RUN_PYTHON" -m json.tool "$AB_ROOT/eval/summary.json"
```

先核对 planned_calls 和两组的 arm_answer_status_counts。随后看 overall.b_minus_a_recall_at_0_5、overall.b_minus_a_mean_iou 和 threshold_transitions_a_to_b。结合 per_dataset、预测面积比及 b_exact_hint_copy_rate 回看错误与改进的查询。逐时刻比较记录在 eval/query_scores.jsonl。
