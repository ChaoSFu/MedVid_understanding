# Stage 1 RAG v1.1：扁平合同与有边界的格式修复

本版针对 v1 smoke 中的 JSON 外层缺失、引用放错层级、类型枚举错误、修复改写描述和重复引用问题。它是独立包 `RAG.stage1_rag_v11`，不编辑 `RAG.stage1_rag`、共享 backend/cache、原协议哈希或任何历史 artifact。也不修改知识卡片、检索排序、模型权重或原 generation config。

## 修订范围

输出只有四个顶层字段：

```json
{
  "planning_status": "PLANNED",
  "planning_reason": null,
  "requirements": [
    {
      "requirement_id": "R1",
      "description": "Determine which visible interaction would distinguish the question alternatives.",
      "type": "RELATION",
      "evidence_type": "SPATIAL_MULTI_REGION",
      "importance": "REQUIRED"
    }
  ],
  "knowledge_citations": []
}
```

- 最多 6 条 requirement，ID 只能为 R1–R6，原五字段及类型兼容规则保持不变。
- 引用最多 6 条，每个现有 requirement 最多一条，只能引用本次提供的 card ID；无知识上下文时必须为 `[]`。
- 使用闭合 JSON Schema 校验，错误反馈包含字段路径、实际值和允许值。
- 这是 **严格校验**，不是声称已实现 JSON grammar constrained decoding。模型仍可能输出非法 JSON。
- 不剥 Markdown、不补括号、不自动迁移旧输出字段、不根据医学常识改写描述。

格式修复最多一次。修复前锁定 requirement 数量、顺序、ID、描述、重要性、合法类型/证据类型和已有合法引用；只有缺失或非法的 type/evidence_type 等合同字段可以由模型修正。引用不能在修复中新增，非法引用只可移除。改写已锁定的描述或其他字段会失败。

为避免把格式修复变成重新生成计划，若无法安全读出完整 requirements，或存在重复 JSON key、缺失描述/ID/重要性等歧义，则直接保留失败，不再次调用模型。对缺少外层括号但完整 requirements 数组仍可读取的情况，只将该数组用于保护原描述，**不据此接纳原响应**。

本地 HF 后端已有的原生接口可提供生成 token 数、停止原因和是否到达 max_new_tokens。本版将这些保存为独立缓存 sidecar，不改原始模型文本、不自动增加生成预算。后端不支持时明确记录 UNAVAILABLE，不猜测 finish_reason。sidecar 也纳入 replay 检查。

原生 HF 审计接口用 `return_dict_in_generate=True` 读取生成序列与停止信息，不更改采样参数或生成长度；独立 adapter fingerprint 会记录本版调用方式，不冒充与旧 adapter 相同的请求。

## 测试与无模型 smoke

在仓库根目录、原冻结 Python 环境中运行：

```bash
export PYTHONPATH="$PWD/relive/src${PYTHONPATH:+:$PYTHONPATH}"
python -m unittest discover -s RAG/stage1_rag_v11/tests -v
python -m unittest discover -s RAG/stage1_rag/tests
python -m unittest discover -s RAG/tests

python -m RAG.stage1_rag_v11 --mode mock-smoke \
  --output-dir "RAG/output/stage1_rag_v11_mock_$(date +%Y%m%d_%H%M%S)"
```

`tests/fixtures/failed_v1_responses.jsonl` 保存 18 份失败 plan 的 36 次真实响应。它们只用于回归测试，不进入 prompt、知识库或正式运行。单元测试中的手工扁平投影仅用于定位旧样例中的深层枚举错误，不是生产修复逻辑。模型修复成功的模拟测试仍是 synthetic，不代表真实模型 smoke 已通过。

## 服务器：更新代码

在之前的独立服务器目录执行，不对旧分支做 merge/rebase/reset：

```bash
conda activate MedVidU-cu124
cd /home/huihui/codes/MedVid_understanding_rag_stage1
git status --short
git fetch origin codex/relive-stage1-rag-v11
git switch -c rag-stage1-v11-server --track origin/codex/relive-stage1-rag-v11
export PYTHONPATH="$PWD/relive/src${PYTHONPATH:+:$PYTHONPATH}"
python -m unittest discover -s RAG/stage1_rag_v11/tests -v
```

如果这个本地分支已存在，直接切换到它并核对 commit，不要重复创建。原 `RAG/output` 下的实验目录保持原样。不要升级原模型环境的 torch/transformers 或修改模型/chat-template 配置。

## 继承原 22 条实验输入

只读取旧 preflight 和 index，v1.1 自动继承其固定 22 条问题、检索结果及配置，不需要重新设置模型或重建知识库。前提是旧 preflight 的完整性及 v1 代码绑定检查通过。

```bash
REPO="$PWD"
OLD_EXP=/home/huihui/codes/MedVid_understanding_rag_stage1/RAG/output/stage1_rag_smoke_20261128_233005
EXP11="$REPO/RAG/output/stage1_rag_smoke_v11_$(date +%Y%m%d_%H%M%S)"
GPU=1  # 选择本次要用的物理 GPU；冻结配置中的 cuda:0 保持不变。

mkdir -p "$EXP11"
declare -p REPO OLD_EXP EXP11 GPU > "$EXP11/paths.sh"
printf 'v1.1 输出目录：%s\n' "$EXP11"

python -m RAG.stage1_rag_v11 --mode preflight \
  --source-preflight "$OLD_EXP/preflight22" \
  --index-dir "$OLD_EXP/index" \
  --output-dir "$EXP11/preflight22"
```

检查 manifest：`sample_count=22`，`inherited_generation_config_unchanged=true`，`inherited_retrieval_unchanged=true`。知识仍为 pending medical review；RC 的目标引用仍未解决，不能利用知识猜目标。

## 后台运行 fresh smoke

v1.1 强制使用属于本轮实验的新缓存，误传旧 v1 cache 会在加载模型前报错。不要复用旧 `run22` 或 `inference_cache`。

```bash
nohup env CUDA_VISIBLE_DEVICES="$GPU" PYTHONUNBUFFERED=1 \
  python -m RAG.stage1_rag_v11 --mode run \
  --preflight-dir "$EXP11/preflight22" \
  --index-dir "$OLD_EXP/index" \
  --cache-dir "$EXP11/inference_cache" \
  --output-dir "$EXP11/run22" \
  > "$EXP11/run22.log" 2>&1 &
echo $! > "$EXP11/run22.pid"
tail -f "$EXP11/run22.log"
```

现在每份 plan 完成都会打印进度，分母为 44。Ctrl+C 退出日志查看不会停止后台任务。中断续跑只在旧进程退出后进行：使用相同命令增加 `--resume`，并换一个新的日志文件；不修改 preflight/config/index/code。终端重启后激活原环境，`source /本轮目录/paths.sh`，`cd "$REPO"` 并恢复 PYTHONPATH。

## 后台 replay、静态验收与对照

fresh 完成后再执行：

```bash
POST_LOG="$EXP11/postprocess_$(date +%Y%m%d_%H%M%S).log"
nohup env OLD_EXP="$OLD_EXP" EXP11="$EXP11" PYTHONUNBUFFERED=1 \
  bash -c '
set -euo pipefail
test -f "$EXP11/run22/manifest.json"
python -m RAG.stage1_rag_v11 --mode replay \
  --preflight-dir "$EXP11/preflight22" --index-dir "$OLD_EXP/index" \
  --cache-dir "$EXP11/inference_cache" --run-dir "$EXP11/run22" \
  --output-dir "$EXP11/replay22"
python -m RAG.stage1_rag_v11 --mode validate \
  --preflight-dir "$EXP11/preflight22" --index-dir "$OLD_EXP/index" \
  --run-dir "$EXP11/run22" --output-dir "$EXP11/validation22"
python -m RAG.stage1_rag_v11 --mode compare \
  --preflight-dir "$EXP11/preflight22" --index-dir "$OLD_EXP/index" \
  --run-dir "$EXP11/run22" --output-dir "$EXP11/comparison22"
echo POSTPROCESS_COMPLETE
' > "$POST_LOG" 2>&1 &
echo $! > "${POST_LOG%.log}.pid"
tail -f "$POST_LOG"
```

v1.1 区分工程结果和审计结果：`run` 发现工程失败时退出码为 2；`replay` 若精确复现失败结果，仍可审计通过并退出 0，保留 `engineering_gate=FAIL`，从而继续生成失败诊断对照。`validate` 和 `compare` 的 PASS 只表示数据完整性，不将失败 plan 改为成功。

## 查看结果

```bash
cat "$EXP11/run22/generation_summary.json"
cat "$EXP11/replay22/cache_replay_audit.json"
cat "$EXP11/validation22/validation_report.json"
cat "$EXP11/comparison22/comparison_report.json"
```

`execution_traces.jsonl` 包含逐字段诊断、修复保护清单、原始响应引用和可用的生成停止信息。`comparison22/comparison.html` 用于人工并排查看两组 plan；`human_review_queue.jsonl` 全部 PENDING。填写前复制队列到冻结目录外，不直接编辑原报告。

工程门控和 exact replay 通过后，还需人工确认相关性、覆盖、动作/临床语义和知识适用性，才决定后续实验。本版不自动启动全量，不用 GT 改写需求，不生成 calibration、certificate、VERIFIED 或最终 QA 答案。
