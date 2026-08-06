# BiasAdd-Conv 下一阶段行动方案

## 1. 方案状态

| 项目 | 内容 |
|---|---|
| 文档状态 | 下一阶段执行方案，尚未进入代码修改 |
| 资料目录 | `conv/conv2d_v2/docs/docs_v2/` |
| 旧行为基线 | `canndev/.../biasadd_conv_fusion_pass.cc` 及旧分支账本 |
| 当前新实现 | `conv/conv2d_v2/op_graph/fusion_pass/biasadd_conv_fusion_pass.cpp` |
| 当前新 UT | `conv/conv2d_v2/tests/ut/op_graph/test_biasadd_conv_fusion_pass.cpp` |
| 本次新事实 | 无 `offset_w` 输入图；R Reshape 为 `bias + shape` 两输入，唯一 bias weight 候选，single/double 输出拓扑保留 |

本方案只关注：

1. 哪些输入图进入融合；
2. 哪些输入图拒绝融合；
3. 融合后外部图结构；
4. 新框架 PatternFusionPass 能否表达上述结构。

不复刻旧 API，也不把新框架 API 细节写成功能要求。

## 2. 当前资料的时效性和使用方式

### 2.1 直接作为功能基线

#### `biasadd_conv_fusion_old_pass_branch_ledger.md`

旧 `.cc` 的封闭行为账本。它决定旧代码已经明确检查过的融合和拒绝边界。

使用方式：

- 检查旧代码是否明确支持或拒绝某个图；
- 不照搬旧 API；
- 不因为旧 UT 没覆盖就推断旧代码不支持。

#### `biasadd_conv_fusion_behavior_contract.md`

功能验收标准。当前版本仍是候选基线，必须先完成本方案第 3 节的两处同步：

1. 目标 Conv 输入图不声明 `offset_w` 为本规则需要处理的场景；
2. R 模式明确 Reshape 有 `input0=bias`、`input1=shape` 两个必选输入，并明确只有一个 bias weight 候选。

如果同步造成融合白名单变化，必须提升合同版本；不能只修改实现而不追踪版本。

### 2.2 直接作为设计基线，但需同步后使用

#### `biasadd_conv_fusion_sd.md`

它规定 Pattern、MeetRequirements、Replacement 的职责，不决定业务白名单。当前 SD 仍有 offset 相关 Pattern、边界输入和 Replacement 描述，因此在合同同步后做一次对应删减：

- 保留普通三种 Conv × 两种 Tail 的无 offset Pattern；
- 保留 R single/double 两种输出拓扑；
- 保留 R 的两个输入：bias 和 shape；
- 删除 offset 变体和 offset 端口映射。

### 2.3 只作为证据或实现审计

| 文件 | 不能承担的职责 |
|---|---|
| `biasadd_conv_fusion_old_behavior_evidence.md` | 不能替代旧 `.cc` 作为行为基线 |
| `biasadd_conv_fusion_contract_old_pass_comparison.md` | 不能自行创造新规则 |
| `biasadd_conv_fusion_framework_feasibility.md` | 不能反向改变旧白名单 |
| `biasadd_conv_fusion_current_implementation_three_way_audit.md` | 只能提供当前代码问题线索 |
| `biasadd_conv_fusion_target_structure_review.md` | 只用于结构验收 |
| `biasadd_conv_fusion_ut_gap_matrix.md` | UT 用于证明需求，不能创造需求 |
| `biasadd_conv_fusion_traceability_matrix.md` | 合同同步后需要重新标记受影响条目 |

### 2.4 仅作历史或学习材料

第三方审阅、修改执行报告、会话交接、旧差异表和一致性审计没有复制到 `docs_v2`，本阶段不直接使用。两个 Latex 文件只用于理解 PatternFusionPass 和图结构。

## 3. 当前实现与新事实的差异

### DIFF-V2-001：当前实现支持不存在的 `offset_w`

当前代码包含：

- `FusionPlan.hasOffsetW`；
- `kOffsetWInputIndex = 3`；
- 普通 Pattern 的无 offset/有 offset 两组；
- R Pattern 的无 offset/有 offset 两组；
- Replacement 对 input3 的连接；
- UT 中的 `offset_w` 正例。

新事实确认目标输入图不可能出现 `offset_w`。因此，当前 offset 支持是实现范围扩大，不应继续保留在本规则的 Pattern、Replacement 或 UT 验收中。

处置：

- 功能基线同步后，删除 offset Pattern 变体；
- 删除 offset 相关 FusionPlan、边界映射、描述和 Replacement 连接；
- 删除或改写仅证明 offset 支持的 UT；
- 不修改相邻 Pass、CMake 或旧代码。

### DIFF-V2-002：R 的 single/double Pattern

当前 single/double 设计与已确认拓扑一致：

- Reshape 只有 Add 一个消费者：single，只返回融合后 Conv 输出；
- Reshape 还有其他消费者或图输出：double，返回 Conv 输出和等价 Reshape 输出。

处置：保留，不因旧代码没有显式 single/double 分支而删除。它是新框架表达旧目标外部结构所需的实现分流，不是新增业务白名单。

### DIFF-V2-003：R Reshape 输入定义

R 模式不能写成“Reshape 只有一个输入”。两仓 Reshape 原型和旧 UT 都明确要求：

```text
Reshape.input0 = bias 数据
Reshape.input1 = shape Tensor
```

因此，下一阶段的唯一性规则应写成：

```text
Reshape 的两个输入都必须存在；
在全部上游输入中，只有一个输入能被旧框架解析为 bias weight；
shape 输入不能形成第二个 weight 候选。
```

这不是“上游节点数量等于一”，而是“bias weight 候选数量等于一”。

## 4. 下一步执行顺序

### 阶段 A：同步功能基线，不改生产代码

1. 在 `behavior_contract` 中补充无 offset 输入图事实；
2. 在 R 条款中固定两个 Reshape 输入和唯一 bias weight 候选；
3. 检查合同是否因此改变已有融合/拒绝结论；如改变，提升版本号；
4. 同步 `sd` 的 Pattern 和 Replacement 描述；
5. 在 `ut_gap_matrix` 和 `traceability_matrix` 中标记 offset 条目和 R 输入条目；
6. 对每一处修改保留旧 `.cc` 证据引用。

这一阶段只改文档，不改生产代码、UT 构图和 CMake。

### 阶段 B：建立新的实现差异清单

只对当前两个新实现文件重新核对：

- `biasadd_conv_fusion_pass.h`；
- `biasadd_conv_fusion_pass.cpp`。

检查重点：

1. 是否还生成 offset Pattern；
2. R 是否始终使用 bias + shape 两个输入；
3. bias 和 shape 是否按固定端口识别；
4. 是否只允许一个可解析 bias weight 候选；
5. single/double 是否仍按 Reshape 外部消费者选择；
6. Replacement 输出数量和顺序是否与 Pattern 一致。

报告只记录与新事实或旧行为有关的差异，不顺便重构其他路径。

### 阶段 C：逐项修改生产代码

每次只处理一个差异：

1. 先引用旧账本或已批准的新事实；
2. 写出最小输入图、旧结果、当前结果和目标图；
3. 修改一条代码路径；
4. 运行对应定向 UT；
5. 用旧行为基线复核没有改变 T/C/R/P 其他路径；
6. 记录并关闭该差异，再处理下一项。

预定顺序：

1. 删除不存在的 offset Pattern 和 Replacement 分支；
2. 删除对应 offset UT 或将其改成不属于本规则的构图说明；
3. 核对 R bias/shape 端口和唯一 weight 候选；
4. 保留并验证 R single；
5. 保留并验证 R double；
6. 完成普通 T/C/P 路径回归。

### 阶段 D：验证和冻结

1. 运行 BiasAdd-Conv 定向 UT；
2. 检查正例目标图和反例原图快照；
3. 独立干净构建；
4. 更新追踪表；
5. 如需全仓 UT，单独记录无关 Pass 失败；
6. 复核合同、SD、代码和 UT 是否只有一个版本结论。

## 5. 当前不做的事情

- 不把 Reshape 改成单输入算子；
- 不删除 R 的 shape 输入；
- 不把 shape 输入当成 bias；
- 不因 shape 是普通 Data 就把它从 Pattern 删除；
- 不保留确认不存在的 offset_w 场景；
- 不因当前实现方便而扩大或收紧其他融合条件；
- 不修改旧 canndev 代码；
- 不修改相邻 Pass、CMake 或无关 UT。

## 6. 执行前置条件

在进入阶段 A 的文档同步前，必须确认：

1. “无 offset_w”是本规则的正式输入图约束；
2. R 的“唯一 bias”指唯一可解析 bias weight 候选，而不是 Reshape 只有一个输入；
3. shape 输入仍是标准 Reshape 的必选 input1；
4. R single/double 的外部输出分流继续保留。

本次用户确认已满足第 2～4 项；“无 offset_w”按本次新事实记录，阶段 A 只做文档同步，代码修改另行开始。
