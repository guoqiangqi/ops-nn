# BiasAdd-Conv UT 缺口表（behavior contract 2.7 Candidate）

## 1. 用途和基线

| 项目 | 内容 |
|---|---|
| 冻结需求 | `biasadd_conv_fusion_behavior_contract.md` 2.7 Candidate |
| 旧行为证据 | `biasadd_conv_fusion_old_behavior_evidence.md` 1.1 Frozen |
| 当前实现差异 | `biasadd_conv_fusion_current_implementation_diff.md` |
| 当前正式 UT | `conv/conv2d_v2/tests/ut/op_graph/test_biasadd_conv_fusion_pass.cpp`，52 个 BiasAdd-Conv 用例 |
| 本文状态 | 只读缺口与决策矩阵；不修改生产代码和 UT |
| 审查日期 | 2026-07-27 |

标签：已覆盖=有基本同图同结果断言；部分=缺关键条件或目标图断言；缺失=没有对应测试；期望冲突=测试期望与冻结需求相反；集成=需要外部调度或真实平台。

不融合用例必须检查原图快照（节点、数据边、控制边、描述、属性、图输出）未改变；不能只检查 Pass 返回值或 Tail 节点数量。融合用例必须检查 input2、`has_bias`、属性/描述、Tail 全部下游和图输出。

平台信息获取成功是 T/C/R/P 的公共前置条件；只有 P 额外要求 FixPipe。Tail 图输出和 R Reshape 旁路只有在外部连接、图输出和描述能够安全保持时才融合，否则按反例验证原图不变。

## 2. 当前 UT 中必须先处理的期望冲突

| 当前 UT | 当前写法 | 2.7 Candidate 结果 | 处理建议 |
|---|---|---|---|
| `p0TailInputOrderBiasAddConstMustFuse` | BiasAdd 输入为 bias/Conv，期望融合 | 交换顺序不融合 | 改成拒绝并检查原图不变 |
| `p0TailInputOrderAddConstMustFuse` | Add 输入为 bias/Conv，期望融合 | 交换顺序不融合 | 改成拒绝并检查原图不变 |
| `p0RModeReshapeTailInputOrderMustFuse` | R 的 Add 输入交换，期望融合 | 交换顺序不融合 | 改成拒绝并检查原图不变 |
| `p0ConstRank4AllOnesMustNotFuse` | rank4 全1期望不融合 | 旧代码按 dim1Count>=4 可融合，2.7 Candidate 为正例 | 改成融合并检查目标 bias `[1]` |
| `conv3dAddReshapeDataFail` / `p0Conv3dAddReshapeDataBiasMustNotFuse` | Data bias 反例 | 与 2.7 Candidate 一致 | 保留，补充原图快照 |
| `p0Conv3dAddReshapeBothConstMustNotFuse` | Const bias + Const shape 不融合 | 与 2.7 Candidate 一致 | 保留，补充原图快照 |

以上是测试基线问题，不应通过修改生产代码去迎合过时的测试期望。

## 3. P0 融合决策矩阵

### 3.1 T：Variable

| ID | 输入图 | 需求 | 当前状态 | 缺口 |
|---|---|---|---|---|
| T-01 | Conv2D + BiasAdd + Variable，固定顺序 | 融合 | 部分（`conv2dBiasAddVariableSuccess`） | input2/属性/描述/下游完整断言 |
| T-02 | DepthwiseConv2D + BiasAdd + Variable | 融合 | 缺失 | 类型特定 IR 和目标图 |
| T-03 | Conv3D + BiasAdd + Variable | 融合 | 缺失 | 类型、描述、输出 |
| T-04 | 三种 Conv + Add + Variable | 不融合 | 仅 Conv2D 已覆盖 | 其他类型和原图快照 |
| T-05 | Variable shape/Conv 必要描述动态或缺失 | 不融合（安全边界） | 部分探针 | 全部必要描述和无修改断言 |
| T-06 | Variable/Conv Tail 输入交换 | 不融合 | 期望冲突测试 | 改为反例 |

### 3.2 C：直接 Const

| ID | 输入图 | 需求 | 当前状态 | 缺口 |
|---|---|---|---|---|
| C-01 | Conv2D + BiasAdd/Add + Const `[C]`，C==Cout | 融合 | 有代表性覆盖 | 目标图完整断言 |
| C-02 | DepthwiseConv2D + BiasAdd + Const `[C]` | 融合 | 有代表性覆盖 | 类型特定属性 |
| C-03 | Conv3D + BiasAdd/Add + Const `[C]` | 融合 | 有代表性覆盖 | 静态/描述完整性 |
| C-04 | 一维 C!=Cout（含 FixPipe） | 不融合 | 缺失 | 防止 Data 分类绕过 Cout |
| C-05 | rank0、rank2、rank3；rank4 全1 | rank0/2/3 不融合（dim1 少于4）；rank4 全1按旧算法可融合 | rank4 测试期望冲突，rank0/2/3缺失 | 分别补齐并改正期望 |
| C-06 | 非一维 dim1<4 | 不融合 | 仅一例 | rank5 和更高各一例 |
| C-07 | 非一维含 -1/-2/其他负数 | 不融合 | 缺失 | 每类至少一例 |
| C-08 | rank>=5 至少4个1，单/多非1维 | 融合，规范化最后非1维 | 有一例 | InferShape 后 `[C]`、全1 `[1]`、多非1维 |
| C-09 | Const payload 或 TensorDesc 缺失 | 不融合 | 有 payload 探针，描述缺失缺失 | 原图逐字段不变 |
| C-10 | Conv2D/DW 一维 Cout 的 NCHW/NHWC/HWCN | 合法时融合 | 缺失完整 format 矩阵 | 其他无法映射 format 不融合 |
| C-11 | Tail 输入交换 | 不融合 | 当前测试期望冲突 | 改成拒绝 |

### 3.3 C/P：Data 来源分类

| ID | Data 来源 | 需求 | 当前状态 | 缺口 |
|---|---|---|---|---|
| CP-01 | 无父图输入，FixPipe，Conv2D/DW，rank1 | P 融合 | Conv2D 有代表性覆盖 | Depthwise、Add、完整目标图 |
| CP-02 | 父节点非 Const，FixPipe，rank1 | P 融合 | 缺失 | 父图状态和目标边 |
| CP-03 | 父图 Const，合法一维/高维 C | 按 C 融合 | 有 parent high-rank 探针 | 三种 Conv、Cout、规范化 |
| CP-04 | 父图 Const，C!=Cout | 不融合 | 有一例 | FixPipe 和原图快照 |
| CP-05 | 父图 Const，动态/非法 shape | 不融合 | 缺失 | 安全拒绝 |
| CP-06 | 非 FixPipe direct Data | 不融合 | 有代表性覆盖 | 原图完整快照 |
| CP-07 | Conv3D direct Data | 不融合（除非合法 R，R 也不接受 Data bias） | 有一例 | R/P 边界矩阵 |
| CP-08 | Data rank0/2/3/4/负数 | P 不融合 | 仅部分覆盖 | 全部 rank 和负数 |

### 3.4 R：Conv3D + Add + Reshape

| ID | 输入图 | 需求 | 当前状态 | 缺口 |
|---|---|---|---|---|
| R-01 | Const/Const-backed bias rank1 fp16 + 已存在且不形成第二 bias weight 候选的 shape 输入 | 融合 | 有直接正例 | 正式固定 input0/input1 顺序和目标描述 |
| R-02 | Const/Const-backed bias rank1 fp32 + 已存在且不形成第二 bias weight 候选的 shape 输入 | 融合 | 缺失 | dtype 正例和两个输入断言 |
| R-03 | Reshape 数据输入 Data | 不融合 | 有反例 | 补原图快照 |
| R-04a | 直接 Const bias + 直接 Const shape | 不融合 | 有直接 Const 反例 | 原图快照，确认不进入 C/P |
| R-04b | 直接 Const bias + 父图 Const 映射 Data shape | 不融合 | 有 parent shape 探针 | 原图快照，确认不进入 C/P |
| R-04c | 父图 Const 映射 Data bias + 直接 Const shape | 不融合 | 缺失 | bias/shape 来源分类和原图快照 |
| R-04d | 父图 Const 映射 Data bias + 父图 Const 映射 Data shape | 不融合 | 缺失 | 两个来源分类和原图快照 |
| R-05 | bias rank0/2/3/4/>=5 | 不融合 | rank4 有一例 | 完整 rank 矩阵 |
| R-06 | bias rank1 含 -1/-2/其他负数 | 不融合 | 有 -1 一例 | -2/其他负数 |
| R-07 | Add 输入交换 | 不融合 | 期望冲突测试 | 改为拒绝 |
| R-08 | Reshape 有 Add 外其他消费者 | 融合，旁路保留 | 有多消费者探针 | 正式双输出 Pattern/Replacement 断言 |
| R-09 | Conv/Tail 中间节点、Reshape.input0/input1 缺失、bias weight 候选不是恰好一个或必要描述缺失 | 不融合 | 缺失 | 原图快照、唯一候选和两个输入断言 |

R 条目的旧 `.cc` 证据：`OLD-D-025`、`OLD-D-026`（R 的 Reshape 数据输入和 bias 来源）、
`OLD-D-031`、`OLD-D-034`（唯一 weight 候选），`OLD-D-050`（R 描述缺失）。Reshape 的两个
必选输入另由旧算子原型 `array_ops.h` 的 `REG_OP(Reshape)` 确认；不能将其错误表述为旧 `.cc`
单独读取了 `input1`。

## 4. P0 目标图缺口

| ID | 目标行为 | 当前状态 |
|---|---|---|
| G-01 | Conv input0/input1 及当前输入域内合法输入的语义保持 | 仅代表性成功，缺少端口矩阵；历史 offset 用例不属于当前输入域（旧证据 `OLD-D-002`、`OLD-D-047`） |
| G-02 | 确认 bias 接 Conv input2，源端口正确 | 部分覆盖；Replacement 按 boundary 下标猜测 |
| G-03 | Conv `has_bias=true` | 有单一属性测试，需覆盖三种 Conv |
| G-04 | 所有 Tail 下游改接 Conv，顺序/端口保持 | 多消费者只有部分覆盖 |
| G-05 | Tail 为图输出且可安全迁移时输出语义保持；无法安全迁移时拒绝 | 缺失 |
| G-06 | R Reshape 旁路和图输出在可安全保持时维持等价 | 只有隔离探针，正式 UT 缺失 |
| G-07 | 高维 C 在 InferShape 后仍为 `[C]` | 有探针，须作为正式验收 |
| G-08 | Conv 属性全部保留，含 `_op_impl_mode_enum` 和类型差异 | 只有单属性探针，缺失完整矩阵 |
| G-09 | 输入/输出/bias TensorDesc 保持 | 缺失逐字段断言；不验收输入域外 offset TensorDesc（旧目标仅新增 bias input2 并移除 Tail，证据 `OLD-D-042/043/047`） |
| G-10 | 失败路径原图逐字段不变 | 多数反例只查节点数量 |
| G-11 | 共享 bias/Reshape 来源的其他消费者保持 | 缺失或仅探针 |

## 5. P1/集成测试缺口

以下不改变 T/C/R/P 拓扑判定，但用于证明冻结目标的属性泛化：group>1、Cin/Cout 因子不等、fp16/int8 级联、输入/输出 dtype、format 组合、C04/enable_small_channel、split_w、inner batch、conv1d W 切分、load2d、DMA、strideh_opti、外部融合开关关闭。需要真实平台的项目标为集成测试，不能因环境缺失而宣称需求不适用。

## 6. P0 决策建议

在 UT 期望冲突修正前，当前测试结果不能用于决定实现是否正确。修正后，先执行 3.1–3.4 和第4节 P0 矩阵：

- 若仅剩少量独立属性复制缺口，才适合局部修补；
- 若来源分类、R 多输出、边界输入映射和目标图断言仍同时失败，应按当前实现差异表的建议重写主要路径；
- 无论选择哪条路，必须先保证“白名单融合、未知安全拒绝、失败原图不变”。

当前基于 P0 差异的专业建议是：**倾向重写主要判定/Replacement 路径，保留已验证的 Pattern 接入和基础辅助函数；最终决定由用户在修正并运行 P0 后作出。**
