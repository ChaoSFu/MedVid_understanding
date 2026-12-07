# ReliVE V4.2.5 现状与失败审计

## 代码路径与历史运行

V4.2.3 复用 V4.2.2 的单次生成。它按已冻结的题干、Stage 1 requirements 和公开 event targets 构造 prompt，随后离线修复可无歧义的结构错误，保留原始模型结果。V4.2.4 保留语义门控，在令牌层约束同一 typed JSON，并检查 EOS、输出哈希和 schema。V4.2.4 的 dev90 中，88 次逻辑生成均到达 EOS，约束失败和技术失败均为零。

V4.2.4 沿用 V4.2.2 提示语中的 “You have not seen the video” 及空计划弃答分支。约束解码不要求确认画面事实，Quality Gate 也没有以缺帧为由拒收候选。抽查的 9 道题在原始模型 JSON 中已经填了 `unresolved_targets`，所以这些弃答发生在生成阶段。这 9 题来自有目的的差异抽样，覆盖 3 道 TAL、3 道 Dense GPT、3 道 Dense Gemini，共有 51 个带原因的目标条目。题 96、266 和 283 分别要求先看闭合、雾化器撤离和装袋画面。题 3106 将没有视野运动记录当作无法规划相机调整的依据。提示语角色误读是可检验假设。V4.2.3 和 V4.2.4 还改变了解码器，不能从历史差异单独归因给 prompt。

| 真实 dev90 日志 | V4.2.3 E0 离线规范化后 | V4.2.4 E1 |
|---|---:|---:|
| 已覆盖目标 | 194/434（44.7%） | 30/434（6.9%） |
| TAL | 14/30 | 4/30 |
| Dense GPT | 103/196 | 11/196 |
| Dense Gemini | 77/208 | 15/208 |
| 题级主动弃答／实际送模 | 8/88 | 72/88 |
| 技术失败题 | 8 | 0 |
| 当轮新模型调用 | 88 | 80 |
| 当轮缓存命中 | 0 | 8 |
| 记录的推理耗时 | 797.72 s | 1052.35 s |
| 精确回放 | 88 命中，0 新调用 | 88 命中，0 新调用 |

E0 原始未规范化结果为 17/434。离线规范化后，45 题只需要补齐 `claims` 的闭合花括号，35 题无需修复，8 题保留失败，2 题无上游 requirements。剩余的 8 题中，题 1370 使用了未知类型键，2923 等 5 题有顶层字段或层级问题，3433 和 3608 仍无法解析 JSON。这 8 题都记录了 EOS。

两个服务器日志报告相同的 cohort seal `b413294226022e0813110f645e918d0b03b664d03f516c90ae2a38f0d90ef6f8`。本地重新冻结的输入含本机路径，seal 不同。只有核验服务器上的原始 manifest、模型指纹、配置和目标绑定后才能归因比较。报告工具会拒绝不同 cohort 的逐目标对齐。

## E0 的 240 个未覆盖目标

| 原始审计原因 | TAL | Dense GPT | Dense Gemini | 合计 | 占 240 |
|---|---:|---:|---:|---:|---:|
| PRIMARY_CLAIM_REVIEW_REQUIRED | 12 | 33 | 44 | 89 | 37.1% |
| INSUFFICIENT_INPUT | 1 | 11 | 42 | 54 | 22.5% |
| SCHEMA_FAILURE | 1 | 28 | 20 | 49 | 20.4% |
| NO_STRUCTURALLY_ELIGIBLE_CLAIM | 0 | 20 | 7 | 27 | 11.2% |
| UNRESOLVED_TARGET | 1 | 1 | 11 | 13 | 5.4% |
| REQUIREMENTS_UNAVAILABLE | 1 | 0 | 7 | 8 | 3.3% |

这些是日志里的互斥主原因。8 道技术失败题对应的 49 个目标归入 `INVALID_SCHEMA`。67 个 `INSUFFICIENT_INPUT` 或 `UNRESOLVED_TARGET` 是模型记录的目标级缺口，仍需判断其是否构成合理弃答。89 个语义待审目标需要读原候选，27 个缺少合格候选的目标也需要区分缺少主假设、对象存在弱线索和候选无效。例子包括历史相机题中视野稳定与器械持续接触的反向假设。其范围和区分能力须分别审核，不能从该例外推到 240 个目标。另有 2 道题的 8 个目标因 requirements 缺失跳过。

E1 的 404 个未覆盖目标中，307 个标为 `INSUFFICIENT_INPUT`、51 个为 `UNRESOLVED_TARGET`、24 个为 `PRIMARY_CLAIM_REVIEW_REQUIRED`、11 个缺合格候选、8 个缺 requirements，3 个标为预算耗尽。判断 358 个模型缺口中哪些属于不必要弃答需要独立审核。

自动分类保留 `INVALID_SCHEMA`、`MODEL_ABSTENTION`、`MISSING_CLAIM`、`MISSING_PRIMARY_CLAIM`、`REDUNDANT_CLAIM`、`PRIMARY_CUE_REVIEW_REQUIRED` 和上游缺失等可复核原因。提取失败与开放式 Dense 按题另计。非可观察、无区分度、知识不足和过严门控的总体数量等待盲审。逐目标审计列出分母、候选错误、显式弃答和待审原因，代表例按数据来源保留。完整 E0/E1 目标明细留在服务器。

## 已确认的一处过严门控

真实 smoke 题 2791 的 E8 要求 `stabilize flap with forceps`。原始 H8 为 “The forceps hold the flap in a fixed position relative to the underlying tissue without significant displacement.” 对同一原始响应离线补齐闭合花括号后，H8 通过 schema 和事件绑定，唯一的覆盖阻断是 `UNREQUESTED_EXCLUSION_REVIEW`。固定相对位置是可后验检查的稳定状态，末尾短语限定同一物体的相对运动。E4 仅修正这一类肯定式持续保持线索。多动作、错误目标、排除其他器械和实际观测声明的门控继续生效。测试复用原句并验证反例。该条证据说明门控存在一个假阴性，仍需估计 dev90 中的实际数量。

## 目标提取与知识

现有题干解析为 1,700 道 TAL、750 道 Dense GPT 和 730 道 Dense Gemini 提取了 11,098 个显式目标。冻结 dev90 的 90 道题均标为 COMPLETE，总计 434 个目标。题干目标 recall 仍需独立枚举。旧生成逻辑已经共用一套 runner，V4.2.5 沿用同一目标绑定、TAL/Dense output slots 和开放题状态。开放 Dense 只有论题本身提供事件才进入本轮规划，开放式事件发现独立计数。

冻结 dev90 中 74 题使用 RAG requirements，14 题回退到 plain requirements，2 题无 requirements。本地导出的 RAG 计划中，49/74 题有知识引用，涉及 201 条 requirement。旧 TAL/Dense Stage 2 只接收 requirements 文本，知识经 Stage 1 间接进入。没有证据表明旧 Stage 2 使用过某张知识卡或已从知识中获得判别性收益。本轮默认保留同一知识输入协议。可选直接知识臂复用只读索引，按题干 event label 取相关卡片，对每个输出保留引用候选与检索来源。知识卡为待医学审核的研究资料，来源绑定和模型实际使用分别记录。

本地对 1,121 张知识卡的封存索引做了零调用检索检查。按目标标签直接使用原有 OR 检索时，430/434 个目标有命中，但题 266 的撤离雾化器会召回器械退出和抽取药液，题 283 的胆囊装袋会召回针具包装。可选直接对照要求候选覆盖目标查询的有效词，预算约束前为 217/434 个目标，最终为 156/434 个目标、63/90 道题提供卡片。相机导航和视野变化的返回可以作为人工验证相关性的例子。这是保守的字面筛选，可能漏掉同义词和词形不同的有用证据，且仍需检查术语重合造成的误配。默认历史对照没有增加任何直接知识卡。

## 原始输入审计锚点

| 历史用户提供的输入 | SHA-256 |
|---|---|
| V4.2.3 dev90 run/replay 日志 | `5561cae83fe43f32fdaa2abd8455b5eabc7c232788c90e2964c2a960c85679f9` |
| V4.2.4 dev90 run/replay 日志 | `47fc22615485377d2d54085a9e867ad409e2d9d56cf246c57955ccd8c1437a1f` |
| 9 道 V4.2.4 弃答诊断 | `81d2f8e1d7ec38e6f3d73c02576c4adbf6c3236a0203b5c50f65fe9c0c3415e6` |
| V4.2.3 的 8 个原始 schema 失败 | `129101e305b5e07b2ef0cdf5f08ac985968f1ebfb20da61fe8f9948427cde7bb` |
| 含原始 H8 的 V4.2.2 比较导出 | `de3e29fc779800f8cf5087610f7efedab27579ee188e29d287835d31a6f583cb` |
