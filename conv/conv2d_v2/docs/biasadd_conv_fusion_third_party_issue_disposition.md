# BiasAdd-Conv 第三方问题处置表

## 1. 文档信息

| 项目 | 内容 |
|---|---|
| 状态 | **已冻结（Disposition v1.0）** |
| 冻结日期 | 2026-07-27 |
| 输入报告 | 《BiasAdd-Conv 融合迁移第三方审阅报告》R-001～R-005 |
| 适用规范 | behavior contract v2.5、SD v1.2、old behavior evidence v1.2 |
| 处置范围 | 只决定第三方问题是否成立、如何进入规范；不修改 Pass、UT 或构建配置 |

本表冻结本轮第三方问题的最终处置。后续不得在实现或 UT 中重新解释这些结论；如有新的反证，必须提交新的问题编号、输入图、外部可观察差异和证据，经版本变更后处理。

## 2. 判定原则

1. 旧生产代码是历史行为的最高优先级证据，但不能要求新框架复现旧代码可能产生的错误结果或崩溃。
2. 只有能够证明原 Tail 语义与目标 Conv bias 语义等价的图才进入融合白名单。
3. 对旧代码明确尝试融合、但存在可构造的外部输出不等价反例的场景，采用安全收紧，并在需求版本中明确记录。
4. 新框架实现能力只能决定设计路径，不能反向扩大融合范围。
5. 第三方没有收到某份材料，只构成该次送审的证据缺口，不自动构成功能或实现缺陷。

### 2.1 关键证据位置

| 结论 | 证据位置 |
|---|---|
| 旧 Pattern 同时接受 Add/BiasAdd，且 Tail 固定输入顺序 | `../canndev/ops/built-in/fusion_pass/graph_fusion/ai_core/biasadd_conv_fusion_pass.cc` 的 `DefinePatterns()` |
| C/P/R/Variable 分类和高维 shape 处理 | 同文件的 `GetWeightNode()`、`AdjustShapeOfBiasWeight()` |
| 平台公共查询和旧改图顺序 | 同文件的 `CheckPlatform()`、`Fusion()` |
| Add 使用通用右对齐广播 | `../canndev/ops/built-in/op_proto/elewise_calculation_ops.cc` 的 Add 注册及 `op_proto/util/util.cc` 的 `InferBroadcastshapeForStatic()` |
| BiasAdd 的 data_format 通道语义 | `../canndev/ops/built-in/op_proto/inc/elewise_calculation_ops.h` 和对应 `BiasAddVerify()` |
| 三种 Conv 的目标分支真实 IR 属性 | `/home/developer/Ascend/cann-9.0.0/opp/built-in/op_graph/inc/nn_calculation_ops.h` 的 Conv2D、DepthwiseConv2D、Conv3D 注册 |
| 高维错误正例的 payload 构图 | `conv/conv2d_v2/tests/ut/op_graph/test_biasadd_conv_fusion_pass.cpp` 的 `BuildConstNodeWithForcedPayload()` 和 `p0ConstMultipleNonOneDimensionsMustNormalize` |

## 3. 问题处置总表

| 问题 | 第三方结论 | 最终处置 | 级别 | 进入规范的结论 |
|---|---|---|---|---|
| R-001 | Add 广播轴未证明等价 | **接受** | 阻塞 | C/P/R 中所有 `Tail=Add` 的候选必须证明 Add 的实际广播只作用于 Conv 输出通道轴；T 的 Variable+Add 仍无条件拒绝 |
| R-002 | 多个非 1 维的高维 Const 压缩不安全 | **接受** | 阻塞 | C 模式非一维 Const 只允许全 1，或恰好一个非 1 维；还必须验证逻辑元素数、dtype 和 payload 完整一致 |
| R-003 | 重建 Conv 可能丢失属性 | **部分接受** | 一般 | 接受“属性策略需改成封闭语义清单和无法分类则拒绝”；不接受“当前清单已被证明缺失真实 IR 标准计算属性”及“必须复制全部未知属性” |
| R-004 | 旧行为证据混入新增安全要求 | **接受** | 一般 | 旧行为证据明确区分旧代码事实、旧代码可观察结果和新迁移安全边界 |
| R-005 | 缺少可行性、探针、缺口和追踪材料 | **限定接受** | 送审材料缺口 | 仓内材料存在；第二次规范审阅提供可行性和探针，实际 UT 覆盖暂不作结论；最终交付审阅必须提供 v2.5 重基线后的缺口表、追踪表和测试结果 |

## 4. R-001：Add 广播语义

### 4.1 成立证据

旧 Pattern 同时接受 `Add` 和 `BiasAdd`，普通 Const 与 FixPipe Data 分支也没有为 `Add` 证明广播轴。旧 Add 的静态广播按尾维右对齐，而 Conv bias 固定按输出通道生效。

可构造明确反例：Conv2D 输出逻辑 shape 为 `NCHW [1, 64, 5, 64]`，Add 的 bias shape 为 `[64]`。Add 将 `[64]` 对齐到 W 轴，Conv bias `[64]` 则作用于 C 轴。虽然长度都等于 64，融合前后数值语义不同。

因此，旧代码“会进入融合路径”不能证明该图是安全的迁移正例。

### 4.2 冻结处置

该检查适用于所有 `Tail=Add` 的候选，包括：

- C 模式普通 Const/Const-backed bias；
- P 模式直接 Data bias；
- R 模式 Reshape 输出作为 Add bias 的场景。

设 Conv 输出逻辑 shape 为 `O`，Add 实际 bias 输入逻辑 shape 为 `A`。只有同时满足以下条件才允许融合：

1. 能无歧义确定 Conv 输出的逻辑通道轴和 Cout；
2. 按 Add 的实际广播规则将 `A` 对齐到 `O` 后，广播结果 shape 与 `O` 相同；
3. 除通道轴外的每个有效 bias 维度均为 1；
4. 通道轴的有效 bias 维度等于 Cout；
5. 原 Add 图合法，目标 Conv 也能合法接受等价值的一维 `[Cout]` bias；
6. Add 的 dtype 提升/转换、输出 dtype、舍入和数值语义能证明与目标 Conv 带 bias 后一致；
7. 任一 shape、format、origin format、data format、dtype 或广播规则存在歧义时不融合。

当 Cout 为 1 且 Add bias 是可证明的标量广播时，可按等价 `[1]` bias 处理；仍须满足目标 Conv 合法性。

`BiasAdd` 不按普通 Add 的尾维广播推断；其 bias 必须是算子规格要求的一维 `[C]`，并按明确的 data-format 通道语义
检查。`C != Cout`、data format 与 Conv 输出通道语义无法一致确认或 bias 非一维时不融合。

### 4.3 不接受的扩大解释

- 不能因为 Add 数学上可交换而支持 Tail 输入交换；固定输入顺序不变。
- 不能仅凭 `bias[0] == Cout` 判定 Add 等价。
- 不能把本次安全收紧解释为删除全部 Add 正例；能够完整证明通道广播等价的 Add 仍应融合。

## 5. R-002：高维 Const 规范化

### 5.1 成立证据

旧代码允许“至少四个维度为 1”，并把最后一个非 1 维作为 C；它没有排除多个非 1 维，也没有证明原 Tensor 的全部元素能一一对应到 `[C]`。当前已有测试还使用了 shape 与强制 payload 元素数不一致的构图，不能作为数值等价证据。

### 5.2 冻结处置

C 模式 rank 非 1 的 Const/Const-backed bias 必须同时满足：

1. shape 静态、所有维度为正，不含未知或非法维度；
2. 维度值为 1 的数量至少为 4；
3. 全部维度均为 1，或恰好只有一个维度不为 1；多个非 1 维一律不融合；
4. 全 1 时 `C=1`；恰好一个非 1 维时，该维度值为 `C`；
5. 原逻辑元素总数恰好为 C，且规范化为 `[C]` 不改变元素顺序和值；
6. Const payload 的字节数与 dtype 和逻辑元素数完整一致；无法验证、为空、截断或多余数据均不融合；
7. 目标 Conv 能合法接受 `[C]`，并继续满足 Tail 类型对应的通道语义检查。

该处置只把 rank4 全1和 `[1,1,1,1,C]` 等“恰好一个非1维”的 Tensor 保留为 shape 规范化候选；实际正例仍须
满足 Cout、Add 实际输出 rank/通道广播或 BiasAdd 一维规格等全部条件。例如 rank4 全1仅能在 Cout=1 的等价标量
场景成为正例，高维 BiasAdd 不是合法正例。删除“多个非1维取最后一个”的正例。

## 6. R-003：Conv 属性保持

### 6.1 核验结果

当前目标分支真实 IR 中：

- Conv2D 的标准属性为 strides、pads、dilations、groups、data_format、offset_x；
- DepthwiseConv2D 的标准属性为 strides、pads、dilations、data_format、offset_x；
- Conv3D 的标准属性为 strides、pads、dilations、groups、data_format、offset_x。

现有 SD 已覆盖这些标准属性，并列出 `_op_impl_mode_enum`、padding、auto_pad 兼容属性。因此，第三方报告没有证明当前表必然漏掉一个真实、已知的标准计算属性。

但“不能证明影响语义的未知属性不复制”这一表述会让实现者误以为可以静默丢弃属性，必须修正。

### 6.2 冻结处置

1. SD 固定目标分支的封闭语义属性清单；必选属性读取失败时拒绝，合法可选属性存在时按原值复制。
2. `_op_impl_mode_enum`、padding、auto_pad 按兼容属性处理，不用来改写标准属性。
3. 已确认无关的框架元数据不要求复制，也不因其存在拒绝融合。
4. 若发现清单外属性可能影响 Conv 数值、shape、精度、format、调度特性或目标图合法性，在完成分类和迁移策略前拒绝对应候选；不得静默丢弃。
5. 若目标分支 IR 新增语义属性，应先更新 SD、UT 和版本，不要求运行时枚举并盲目复制所有未知属性。

## 7. R-004：证据来源分层

旧行为证据 v1.2 统一使用以下三类标签：

- **旧代码明确检查**：旧控制流直接执行的融合或拒绝条件；
- **旧代码可观察结果**：旧改图过程意图产生的外部结构，但不代表旧代码具备完整预检查或回滚；
- **新迁移安全边界**：为避免错误融合、悬空边、描述破坏或崩溃而增加的安全拒绝条件。

图输出、控制边、R 旁路和原子性属于新迁移安全边界，不能写成旧代码已经统一证明的公共预检查。

## 8. R-005：第二次送审材料

> 送审范围勘误（2026-07-27）：本节原列出的“当前实现差异表”仍基于 behavior contract v2.3，不能作为 v2.5
> 规范审阅的当前证据，现从第二次规范送审包中移除。本勘误不改变 R-001～R-005 的任何功能处置结论。

第二次**规范审阅**必须一起提供：

1. behavior contract v2.5；
2. SD v1.2；
3. old behavior evidence v1.2；
4. 本问题处置表 v1.0；
5. framework feasibility 报告；
6. F-01、F-05、F-06、F-07 探针目录或结果；
7. 第三方审阅说明。

其中 1～4 是本次规范更新的冻结输入；5～6 是可行性证据。现有当前实现差异表、UT 缺口表和追踪表在完成 v2.5 重基线前
只能作为历史参考，第二次规范审阅不得据其宣称实际覆盖通过，也不把实际 UT 覆盖作为本阶段结论。

旧生产 Pass 和旧 UT 是 old behavior evidence 的原始只读证据。若审阅者无法访问同级 `canndev` 仓库，应另行提供
`biasadd_conv_fusion_pass.cc/.h` 和 `biasadd_conv_fusion_test.cpp`；这些文件无需修改或复制进 `ops-nn`。

最终**代码交付审阅**还必须补充：重新生成的 v2.5 当前实现差异/关闭报告、v2.5 重基线后的 UT 缺口表、需求追踪表和
实际测试结果。旧版 `biasadd_conv_fusion_current_implementation_diff.md` 不得直接复用为该报告。

## 9. 一次性规范更新范围

本轮只允许以下规范变化：

| 文档 | 新版本 | 允许变化 |
|---|---:|---|
| behavior contract | 2.5 | 增加 Add 广播等价规则；收紧高维 Const；同步反例、目标图和 UT 要求 |
| SD | 1.2 | 在 Meet/FusionPlan 中落实广播和 payload 检查；澄清属性封闭清单 |
| old behavior evidence | 1.2 | 保留旧事实，同时显式记录 R-001/R-002 的旧风险和新安全边界；重分证据标签 |
| third-party review guide | 第二次审阅版 | 更新版本、问题处置基线、送审材料和新增清单 |

本轮不修改：生产 Pass、UT、CMake、相邻 Pass、可行性实验结果、旧版当前实现差异表、UT 缺口表和追踪表。

## 10. 冻结与复审闸门

1. 本表 v1.0 自 2026-07-27 起冻结。
2. behavior contract v2.5、SD v1.2 和 old behavior evidence v1.2 在第二次审阅期间进入“评审候选冻结”：功能内容不得随意修改。
3. 第三方必须逐项复核 R-001～R-005 的处置是否准确进入规范。
4. 若复审只发现措辞、编号或链接问题，可在不改变行为的前提下做编辑性修订并记录勘误。
5. 若复审提出新的功能冲突，必须给出新的问题编号、最小输入图、融合前后外部差异和代码/IR 证据；不得重新打开已无新证据的争论。
6. 复审通过后，只把规范状态改为“已冻结”，不再改变功能内容；然后重新基线 UT 缺口表和追踪表，再进入代码修改。
