# BiasAdd-Conv 融合迁移第三方审阅说明

## 1. 文档目的

本文档用于向第三方说明本次审阅任务、资料优先级和验收标准。
审阅目标是判断以下内容是否一致、完整且可实现：

1. 哪些输入图必须融合；
2. 哪些输入图必须不融合；
3. 融合后目标图的外部可观察结构；
4. 新框架设计和 UT 计划能否安全实现上述行为。

本次为第二次规范审阅，先判断更新后的需求、设计和证据是否解决 R-001～R-005，不要求第三方立即修改生产代码或 UT。
如果发现问题，请先报告问题及证据，不要直接扩大融合范围或修改冻结结论。

## 2. 审阅对象和资料优先级

### 2.1 功能和设计基线

| 优先级 | 文档 | 用途 |
|---|---|---|
| 1 | [behavior contract v2.5](biasadd_conv_fusion_behavior_contract.md) | 唯一的功能判定基线：融合、不融合和融合后的目标图 |
| 2 | [SD v1.2](biasadd_conv_fusion_sd.md) | Pattern、MeetRequirements、Replacement、T/C/R/P、端口映射、属性/描述和原子性设计 |
| 3 | [第三方问题处置表 v1.0](biasadd_conv_fusion_third_party_issue_disposition.md) | 本轮 R-001～R-005 的冻结处置；用于检查规范是否准确落实，不替代功能合同 |
| 4 | [旧行为证据 v1.2](biasadd_conv_fusion_old_behavior_evidence.md) | 旧生产代码事实、可观察结果和新安全边界；不要求复制旧 API |

### 2.2 验证和背景材料

| 材料 | 本轮是否提交 | 用途和限制 |
|---|---|---|
| [framework feasibility](biasadd_conv_fusion_framework_feasibility.md) | 是 | 已按 v2.5 增量复核的新框架能力证据；不得反过来修改功能需求 |
| F-01、F-05、F-06、F-07 探针源码、README 和可复现脚本 | 是 | 新框架能力和边界的实验性证据；F-05 只证明描述恢复机制，不单独证明其输入图是 v2.5 融合正例 |
| [UT 缺口表](biasadd_conv_fusion_ut_gap_matrix.md) | 否 | 当前版本仍须按 v2.5 重新基线；重基线前只能用于仓内历史参考，不能证明最终覆盖 |
| [需求追踪表](biasadd_conv_fusion_traceability_matrix.md) | 否 | 当前版本仍须按 v2.5 重新基线；重基线前只能用于仓内历史参考 |
| `biasadd_conv_fusion_current_implementation_diff.md` | 否 | 该文件基于 v2.3，已经过时；不得作为本次规范审阅的当前实现证据，须在 v2.5 代码实现后重新生成 |
| `biasadd_conv_fusion_conversation_handoff.md` | 否 | 会话交接记录，不是审阅证据，也不覆盖冻结需求 |

旧生产代码位于同级 `canndev` 仓库。由于旧环境缺少未公开的 OpenSDK，不能以旧代码重新编译作为本次审阅的必要条件；可进行静态代码和旧 UT 构图核对。

### 2.3 第二次送审包和审阅层次

第二次**规范审阅**必须提供：behavior contract v2.5、SD v1.2、旧行为证据 v1.2、第三方问题处置表 v1.0、
按 v2.5 增量复核的 framework feasibility、F-01/F-05/F-06/F-07 探针，以及本说明。

旧生产 Pass 和旧 UT 仍是历史事实的原始证据，应保证第三方可以只读访问；若审阅环境没有同级 `canndev` 仓库，应另行提供：

- `canndev/ops/built-in/fusion_pass/graph_fusion/ai_core/biasadd_conv_fusion_pass.cc`；
- `canndev/ops/built-in/fusion_pass/graph_fusion/ai_core/biasadd_conv_fusion_pass.h`；
- `canndev/ops/built-in/tests/ut/graph_fusion/ai_core/biasadd_conv_fusion_test.cpp`。

这些旧文件不需要修改，也不需要复制进 `ops-nn`；它们只用于核验 old behavior evidence，不作为新框架实现模板。

探针与仓内目录的对应关系如下；没有独立 README 或脚本的探针，以可行性报告中的实验记录和保存的源码为证据：

| 编号 | 提交目录或文件 |
|---|---|
| F-01 | `conv/conv2d_v2/docs/feasibility_experiments/parent_const_probe/parent_const_probe.cpp` |
| F-05 | `conv/conv2d_v2/docs/feasibility_experiments/f05_high_rank_bias_probe/` |
| F-06 | `conv/conv2d_v2/docs/feasibility_experiments/f06_r_mode_multi_consumer_probe/` |
| F-07 | `conv/conv2d_v2/docs/feasibility_experiments/conv_semantic_probe/semantic_replacement_probe.cpp` |
| 总说明 | `conv/conv2d_v2/docs/feasibility_experiments/README.md` |

本轮明确**不提交**旧版当前实现差异表、UT 缺口表和需求追踪表作为当前结论。原因不是这些材料永久不需要，而是它们尚未
按 v2.5 重新基线；提交会把历史结论误当成当前结论。规范复审通过并完成 v2.5 实现后，应重新生成当前实现差异/关闭报告，
并重基线 UT 缺口表和需求追踪表，供最终代码交付审阅使用。

UT 缺口表和需求追踪表将在规范候选冻结后按 v2.5 重新基线。若第二次审阅发生在重基线完成前，第三方应把
“实际 UT 覆盖是否完成”标为**当前审阅范围外**，而不是再次把“未提供最终覆盖表”判成功能规范不通过；但仍可按
SD 第9节审查 UT 设计要求是否完整。最终代码交付审阅时必须提供重基线后的两张表和实际测试结果。

## 3. 版本和已明确的变更

本次规范版本变化是有证据的安全收紧，不是功能范围扩大：

- behavior contract：v2.4 → v2.5；
- SD：v1.1 → v1.2；
- old behavior evidence：v1.1 → v1.2；
- third-party issue disposition：新增 v1.0 Frozen。

v2.4/v1.1 已增加或明确：

1. 平台信息成功获取是 T/C/R/P 的公共前置条件；只有 P 模式额外要求 FixPipe，T/C/R 不要求 FixPipe；
2. Tail 图输出和 R 的 Reshape 旁路只有在外部连接、图输出和描述能够安全保持时才融合，否则拒绝。

R 模式的 shape 来源收紧仍然保留，不在本次审阅中扩大；`Const bias + Const reshape shape` 仍是不融合场景。

v2.5/v1.2 只增加以下冻结处置：

1. C/P/R 中所有 `Tail=Add` 的候选必须证明实际广播只沿 Conv 输出通道轴；BiasAdd 必须证明 data-format 通道语义一致；
2. C 的非一维 Const 只允许全1或恰好一个非1维，逻辑元素数和 payload 必须完整一致；
3. Conv 属性采用目标分支真实 IR 的封闭语义清单；不能分类其语义影响时拒绝，不静默丢弃；
4. 旧行为证据显式区分旧代码明确检查、旧代码可观察结果和新迁移安全边界。

## 4. 功能行为审阅清单

请逐项给出“通过 / 不通过 / 证据不足”，并引用文档章节或代码位置。

### 4.1 公共条件

- [ ] 只处理静态图，动态或运行时才能确定的条件不融合；
- [ ] 平台信息获取失败时，T/C/R/P 全部不融合；
- [ ] 只有 P 模式额外检查 FixPipe；T/C/R 不因缺少 FixPipe 被拒绝；
- [ ] Conv 类型仅为 Conv2D、DepthwiseConv2D、Conv3D；
- [ ] Tail 类型仅为 BiasAdd、Add；
- [ ] Tail 的固定输入顺序为 `input[0]=Conv`、`input[1]=bias`，交换顺序不融合；
- [ ] Conv 已有 bias、Conv 缺少必要输入或 Conv 有多个直接数据消费者时不融合；
- [ ] 必要拓扑、shape、dtype、format、属性或连接信息无法安全确认时不融合；
- [ ] BiasAdd bias 必须是一维 `[C]`，且通道/data-format 语义与 Conv 输出通道轴一致；
- [ ] Add 按实际广播规则对齐后只能在 Conv 输出通道轴为 Cout，其他轴均为1；只比较长度不充分；
- [ ] Tail 的 dtype 提升/转换、输出 dtype 和数值语义与目标 Conv 带 bias 后一致；
- [ ] 拒绝融合时原图不发生部分修改。

### 4.2 T/C/R/P 分类

- [ ] T：Variable bias 仅允许 BiasAdd，不允许 Add；
- [ ] C：直接 Const 或能明确解析为父图 Const 映射的 Data 进入 Const 路径；
- [ ] C：Const bias 的 shape、Cout、dtype、format 和规范化规则符合合同；非一维只允许全1或一个非1维；
- [ ] C：逻辑元素数等于规范化 C，payload 字节数与 dtype/逻辑元素数完整一致；
- [ ] R：只接受 Conv3D + Add + Reshape 的精确拓扑；
- [ ] R：bias 必须是 Reshape 数据输入、静态一维、fp16/fp32，shape 来源符合当前收紧边界，Reshape 输出只沿 Conv3D 通道轴广播；
- [ ] R：四种 Const/Const-backed bias 与 shape 来源组合均不融合；
- [ ] P：只接受直接 Data、非父图 Const 映射、FixPipe、Conv2D/DepthwiseConv2D、一维静态无负数 shape，并满足 Tail 通道语义；
- [ ] P：非 FixPipe、Conv3D、动态 shape、非一维 shape 或来源不确定时不融合；
- [ ] T/C/R/P 分类互斥，父图 Const 读取失败不能从 C 降级为 P；
- [ ] 未列入白名单的图默认不融合。

### 4.3 融合后目标图

- [ ] bias 连接到目标 Conv 的逻辑 input2；
- [ ] Conv 的 `has_bias` 语义为 true；
- [ ] 原 Conv 的 x、filter、offset_w（若有）和卷积属性保持；
- [ ] 相关 TensorDesc 的 shape、origin shape、dtype、format、origin format 保持语义等价；
- [ ] Tail 删除后，所有下游和图输出只有在能完整、无重复、无悬空迁移时才重连；
- [ ] R 的 Reshape 旁路、共享 bias/shape 来源的其他消费者只有在能安全保持时才融合；
- [ ] 无法安全保持图输出、旁路、控制边或描述时拒绝，而不是尝试部分替换；
- [ ] 融合前后外部可观察输出等价。

## 5. 新框架设计可行性审阅清单

请确认 SD 没有把功能需求错误绑定到旧 API，也没有超出新框架能力：

- [ ] Pattern 能表达固定 Tail 输入顺序、offset_w 和 R 的单/双输出边界；
- [ ] Pattern 的数量或内部节点编号不是功能要求；
- [ ] MeetRequirements 只做只读检查和 T/C/R/P 分类；
- [ ] 正常拒绝在 MeetRequirements 返回 false，不依赖 Replacement 返回空图；
- [ ] Replacement 只处理已经确认的 FusionPlan 和语义端口映射；
- [ ] Replacement 按实际节点和 input index 映射 x、filter、bias、offset_w、shape；
- [ ] 没有 ES API 的目标节点可用 CompliantNodeBuilder 构造；
- [ ] Replacement 调用 InferShape，并在必要时恢复权威 TensorDesc；
- [ ] Add 广播、BiasAdd 通道、Const 元素数/payload 检查全部在 Meet/FusionPlan 完成，不留到 Replacement；
- [ ] 属性迁移使用当前真实 IR 的封闭语义清单；必选/默认/兼容/非语义/未分类属性的处理无歧义；
- [ ] 替换过程具备原子性，失败不会留下半修改图；
- [ ] 图输出、控制边、多消费者和 R 旁路均有明确安全处理；
- [ ] 不会为了适应当前实现而放宽冻结需求。

## 6. UT 审阅清单

重点不是测试数量，而是每个独立安全分支是否有证据。

### 6.1 必须有的反例

- [ ] 平台信息获取失败；
- [ ] P 模式 FixPipe 不支持；
- [ ] Variable + Add；
- [ ] Tail 输入交换；
- [ ] Conv 已有 bias；
- [ ] Conv 多消费者或缺少必要输入；
- [ ] Const/父图 Const 分类错误或 payload 读取失败降级为 P；
- [ ] Const payload 为空、截断、多余、与 dtype/逻辑元素数不一致；
- [ ] 高维 Const 含多个非1维；
- [ ] Add rank1 在 channel-first 输出上右对齐到尾轴、非通道维碰巧等于 Cout、通道轴无法确认；
- [ ] BiasAdd bias 非一维，或 data format 与 Conv 通道语义不一致；
- [ ] Const bias + Const reshape shape；
- [ ] R bias 直接 Data、非一维、动态 shape、非 fp16/fp32；
- [ ] R 的 Reshape 输出沿非通道轴广播或广播轴无法确认；
- [ ] R shape 来源缺失、动态、直接 Const 或父图 Const 映射；
- [ ] 图输出、旁路、控制边或 TensorDesc 无法安全保持；
- [ ] 每个拒绝用例都检查节点、数据边、控制边、属性、描述、payload 和图输出未改变。

### 6.2 必须有的正例

- [ ] 三种 Conv × Add/BiasAdd 的可证明通道语义等价固定顺序正例；
- [ ] T/C/R/P 四种模式；
- [ ] offset_w 有/无；
- [ ] C 的一维、全1或恰好一个非1维的合法 shape，且 payload 完整；
- [ ] R 单消费者和可安全保持的多消费者；
- [ ] 目标 input2、input3、`has_bias`、属性和 TensorDesc 断言；
- [ ] Tail 下游和可安全保持的图输出断言。

## 7. 审阅结论格式

请按以下格式反馈每个问题：

```text
问题编号：R-001
结论级别：阻塞 / 严重 / 一般 / 建议
涉及文件和章节：
事实或复现条件：
与冻结需求的关系：
是否会导致误融合、漏融合或潜在崩溃：
建议：
```

最终请给出总体结论之一：

- **通过**：未发现需求矛盾、未定义融合白名单或不可实现的设计；
- **条件通过**：只有文档表述或测试断言缺口，不改变功能边界即可修正；
- **不通过**：发现会导致误融合、潜在崩溃、目标图不等价，或新框架无法实现冻结正例的问题。

本次还必须对原 R-001～R-005 分别给出：**已解决 / 未解决 / 引入新冲突 / 证据不足**。若认为处置仍有问题，
必须提供新的最小输入图、融合前后外部可观察差异和代码/IR 证据，不能只重复原报告文字。

## 8. 审阅边界

第三方审阅时请遵守以下原则：

1. 不把前期设计说明重新当作最终标准；
2. 不要求新框架逐行复制旧框架 API；
3. 不因实现方便新增融合场景；
4. 不把“当前 UT 通过”直接等同于“需求全部覆盖”；
5. 对不能证明安全的图，优先指出应拒绝，而不是建议放宽条件；
6. 如果认为某个当前不融合场景应改为融合，必须同时给出需求版本、目标图、正反 UT 和安全性证据，不能直接修改实现。
