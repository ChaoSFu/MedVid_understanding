# Stage 1 RAG 120 题同题对照

TAL、STG、Dense Captioning GPT 和 Dense Captioning Gemini 各 30 道。对题目做空白字符归一化后去重，排除先前 22 道探索题及其重复文本。按固定种子的 SHA-256 排序抽样，保留命中题目的全部原 RAG 状态。样本单位为独立问题，四类等权汇总。

基线使用原实验的冻结配置和 v1.1 提示模板，给同一道题传入空的 `knowledge_cards`。恢复时复用已完成的无 RAG 请求。静态验收校验原批次 manifest、题目、模型指纹、提示和输出哈希。比较分两部分，先报告生成、弃答和技术失败，再按盲审表汇总语义胜负。研究计划质量与下游问答正确率分别评价。

## 在服务器完成生成、replay 和审查材料

通过 [Stage 2 的 Git 部署步骤](../../stage2_rag/README.zh-CN.md) 检出本分支，并按其中的 `paired prepare` 从服务器保存的 Stage 1 运行重建题集。以下路径对应生成原 3,960 条计划的工作区。`STUDY` 是包含已重建 `cohort/` 的实验目录。Stage 1 基线应使用当前 RAG 工作区的 `relive/src`。`GPU` 使用 `nvidia-smi` 查到的可用卡号。

```bash
conda activate MedVidU-cu124
REPO=/home/huihui/codes/MedVid_understanding_stage2_rag_stg
RAG_RESULTS_REPO=/home/huihui/codes/MedVid_understanding_rag_stage1
cd "$REPO"
export PYTHONPATH="$REPO/relive/src"
STUDY="$STAGE2_EXP"
SOURCE_BATCH="$RAG_RESULTS_REPO/RAG/output/stage1_rag_tal_stg_dense_VCSLmS"
SOURCE_INDEX="$RAG_RESULTS_REPO/RAG/output/stage1_rag_smoke_20261128_233005/index"
GPU=1
nvidia-smi --query-gpu=index,name,memory.used,memory.free,utilization.gpu --format=csv

LOG="$STUDY/run_$(date +%Y%m%d_%H%M%S).log"
nohup env CUDA_VISIBLE_DEVICES="$GPU" PYTHONUNBUFFERED=1 \
  bash "$REPO/RAG/stage1_rag_v11/paired/run_server.sh" "$STUDY" "$SOURCE_BATCH" "$SOURCE_INDEX" \
  > "$LOG" 2>&1 &
echo "$!" > "${LOG%.log}.pid"
tail -f "$LOG"
```

原实验目录不同的情况下，把 `SOURCE_BATCH` 和 `SOURCE_INDEX` 指向其实际位置。续跑前确认原进程已退出，保留原 `STUDY`，重新执行后台命令。`baseline/generation_summary.json` 保留所有基线状态。有技术失败时仍可出盲审材料，相关题单独计数。`replay/cache_replay_audit.json` 报告基线的零新模型调用和逐题一致性。`review/paired_status_report.json` 按题型报告两组状态分布。

## 盲评和解码

评审者只收 `review/blind/`。打开 `review.html`，在 `review_template.jsonl` 的外部副本中填写 A、B 或 TIE 和理由。技术失败题预先标为 `NOT_COMPARABLE`。评价题目要求的覆盖、证据的可观察性和额外假设。`arm_key.jsonl` 由实验组织者保管。

```bash
PYTHONPATH="$REPO/relive/src${PYTHONPATH:+:$PYTHONPATH}" \
  python -m RAG.stage1_rag_v11.paired score-review \
  --review-dir "$STUDY/review" --decisions "$STUDY/reviewer_decisions.jsonl" \
  --output-dir "$STUDY/scored"
```

`scored/paired_quality_report.json` 报告各维度和总体的胜、平、负，单列待评和技术失败题。未填写的评审项保留待评状态。

## 重现选样

```bash
PYTHONPATH="$REPO/relive/src${PYTHONPATH:+:$PYTHONPATH}" \
  python -m RAG.stage1_rag_v11.paired prepare \
  --runtime-manifest "$RAG_RESULTS_REPO/RAG/output/stage1_rag_smoke_20261128_233005/questions/question_runtime_manifest.jsonl" \
  --rag-plans "$SOURCE_BATCH/run/plans.jsonl" \
  --rag-traces "$SOURCE_BATCH/run/execution_traces.jsonl" \
  --output-dir "$STUDY/cohort_reproduced"
```
