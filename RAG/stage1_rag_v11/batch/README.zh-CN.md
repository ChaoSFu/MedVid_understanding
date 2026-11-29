# 用 RAG 批量生成 Stage 1 requirements

本入口使用 Stage 1 RAG v1.1 的原模型配置、BM25 知识索引、四字段合同和至多一次格式修复。实验每条问题生成一份 RAG 计划，输入来自原 question-only manifest。原 `sample_key` 和 `source_record_index` 可用于与历史 Stage 1 结果关联。

| 任务 | `qa_type` | Trainval 条数 |
|---|---|---:|
| TAL | `tal` | 1,700 |
| STG | `stg` | 780 |
| Dense Captioning | `dense_captioning_gpt`、`dense_captioning_gemini` | 750 + 730 |
| 合计 | 4 个数据标签 | 3,960 |

`--qa-type dense_captioning` 包含两个 Dense Captioning 标签。重复指定 `--qa-type` 合并任务，选样按原记录索引排序。

## 在服务器准备

在同一个 Bash 终端执行。以下路径来自原 v1 实验目录。预检需要原 `preflight22`、`index` 和完整的 `questions/question_runtime_manifest.jsonl`。

```bash
conda activate MedVidU-cu124
cd /home/huihui/codes/MedVid_understanding_rag_stage1
git fetch origin codex/relive-stage1-rag-v11-batch
git switch --detach FETCH_HEAD
export PYTHONPATH="$PWD/relive/src${PYTHONPATH:+:$PYTHONPATH}"

REPO="$PWD"
OLD_EXP="$REPO/RAG/output/stage1_rag_smoke_20261128_233005"
OUT=$(mktemp -d "$REPO/RAG/output/stage1_rag_tal_stg_dense_XXXXXX")
GPU=1  # 改成 nvidia-smi 确认可用的物理卡号
declare -p REPO OLD_EXP OUT GPU > "$OUT/paths.sh"

python -m RAG.stage1_rag_v11.batch preflight \
  --source-preflight "$OLD_EXP/preflight22" \
  --runtime-manifest "$OLD_EXP/questions/question_runtime_manifest.jsonl" \
  --index-dir "$OLD_EXP/index" \
  --qa-type tal --qa-type stg --qa-type dense_captioning \
  --output-dir "$OUT/preflight"
```

确认预检输出中 `sample_count=3960`、`arms=["rag"]`、`model_calls_made=0`。配置无技术重试时，预算为 3,960 次初始生成，计入格式修复上限为 7,920 次。

## 后台生成和续跑

```bash
nvidia-smi

LOG="$OUT/run_$(date +%Y%m%d_%H%M%S).log"
nohup env CUDA_VISIBLE_DEVICES="$GPU" PYTHONUNBUFFERED=1 \
  python -m RAG.stage1_rag_v11.batch run \
  --preflight-dir "$OUT/preflight" --index-dir "$OLD_EXP/index" \
  --cache-dir "$OUT/cache" --output-dir "$OUT/run" \
  > "$LOG" 2>&1 &
echo $! > "${LOG%.log}.pid"
printf '实验目录 %s\n日志 %s\n' "$OUT" "$LOG"
tail -f "$LOG"
```

日志以 `progress / total_plans` 显示已保存的计划。终端重启后激活原环境、`source /本轮实验目录/paths.sh`、`cd "$REPO"` 并重新设置 `PYTHONPATH`。确认旧进程已经退出后，使用相同的 `run` 参数加 `--resume`，并写入新日志。

## 查看输出

`run/manifest.json` 存在后，读取 `run/generation_summary.json` 的 `by_qa_type`、`planning_status_counts` 和 `total_logical_attempts`。中断续跑后的 `model_calls_made` 统计的是最终调用中的新请求，整轮应看 `total_logical_attempts`。合法的 `UNABLE_TO_PLAN` 和技术失败会保存在 `plans.jsonl`。有技术失败时，`run` 退出码为 2，并保留已生成的结果供诊断。

- `run/requirements.jsonl` 是逐条 requirement。
- `run/plans.jsonl` 是逐问题计划，包含任务标签和原记录索引。
- `run/requirement_provenance.jsonl` 是模型声明的知识引用和来源页码。

静态验收和只读 replay 均可在 CPU 上执行。

```bash
python -m RAG.stage1_rag_v11.batch validate \
  --preflight-dir "$OUT/preflight" --index-dir "$OLD_EXP/index" \
  --run-dir "$OUT/run" --output-dir "$OUT/validation"

python -m RAG.stage1_rag_v11.batch replay \
  --preflight-dir "$OUT/preflight" --index-dir "$OLD_EXP/index" \
  --run-dir "$OUT/run" --cache-dir "$OUT/cache" --output-dir "$OUT/replay"

cat "$OUT/run/generation_summary.json"
cat "$OUT/replay/cache_replay_audit.json"
```

新批次沿用 v1.1 的检索与规划策略，医学及任务适用性仍需通过内容审查判断。单卡按此前 22 对 smoke 的实测平均生成速度估算约 18 小时，实际时间取决于题型、输出长度和格式修复次数。
