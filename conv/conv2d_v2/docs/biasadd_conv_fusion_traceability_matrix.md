# BiasAdd-Conv 最终需求追踪表

## 1. 文档信息

| 项目 | 内容 |
|---|---|
| 追踪对象 | `BiasaddConvFusionPass` |
| 行为基线 | `biasadd_conv_fusion_behavior_contract.md` v2.7，Candidate，待审定 |
| 设计基线 | `biasadd_conv_fusion_sd.md` v1.3，Candidate |
| UT 缺口基线 | `biasadd_conv_fusion_ut_gap_matrix.md`，behavior contract v2.7 增量基线，2026-07-27 |
| 旧行为证据 | `biasadd_conv_fusion_old_behavior_evidence.md` v1.1 |
| 当前实现 | `op_graph/fusion_pass/biasadd_conv_fusion_pass.cpp` |
| 当前正式 UT | `tests/ut/op_graph/test_biasadd_conv_fusion_pass.cpp`，69 个 BiasAdd-Conv 用例 |
| 本次范围 | 同步 v2.7/v1.3 的当前输入域、R 两输入/唯一 bias weight 候选、Pattern/Replacement 及对应 UT 追踪；不修改生产代码和 UT |
| 记录日期 | 2026-07-27 |

## 2. 验收结果和状态定义

执行命令：

```text
CCACHE_DISABLE=1 cmake --build build --target nn_op_graph_ut -j2
LD_LIBRARY_PATH="$PWD/build/tests/ut/op_host:${LD_LIBRARY_PATH}" \
  ./build/tests/ut/op_graph/nn_op_graph_ut --gtest_color=no
```

结果：

```text
[==========] 73 tests from 2 test suites ran.
[  PASSED  ] 73 tests.
```

其中：

- `BiasaddConvFusionPassTest`：69 项，全部通过；
- `Conv2dToConv2dV2FusionPassTest`：4 项，全部通过，属于相邻 Pass 回归，不计入 BiasAdd-Conv 行为覆盖数量。

本表中的“UT 结果”表示测试执行通过；“覆盖状态”还要判断测试是否完整检查了冻结要求。状态定义如下：

| 状态 | 含义 |
|---|---|
| 已覆盖 | 有对应 UT，且当前断言覆盖该行的主要行为要求 |
| 部分覆盖 | 有对应 UT 且通过，但只覆盖代表性输入，或缺少目标图/原图快照/逐字段断言 |
| 缺失 | 当前 73 项 UT 中没有对应场景 |
| 集成缺失 | 需要外部调度、真实 SoC 或编译选项，当前单元测试没有覆盖 |

由于 `ut_gap_matrix.md` 明确要求不融合用例检查完整原图快照，测试通过仍需结合覆盖状态判断，不能把“73 项全部通过”直接等同于“所有需求已完整覆盖”。

## 3. 需求、SD、实现和 UT 追踪

实现职责锚点：

- Pattern：`BiasaddConvFusionPass::Patterns()`；
- 公共拓扑和安全检查：`BuildPlan()`；
- T/C/R/P 分类：`AnalyzeBias()`；
- 目标图构造：`BiasaddConvFusionPass::Replacement()`；
- 属性、描述和 InferShape 后恢复：`CopyConvAttrs()`、`RestoreConvDescs()`、`Replacement()`。

### 3.1 T：Variable

| ID | 冻结行为 | SD | 当前 UT | UT 结果 | 覆盖状态及说明 |
|---|---|---|---|---|---|
| T-01 | Conv2D + BiasAdd + Variable 必须融合 | 5.3 | `conv2dBiasAddVariableSuccess` | PASS | 部分覆盖：检查 Tail、Conv 和 `has_bias`，未完整检查 Variable 描述和所有下游 |
| T-02 | DepthwiseConv2D + BiasAdd + Variable 必须融合 | 5.3 | `p0VariableSupportedConvTypesMustFuse` | PASS | 部分覆盖：类型正例已覆盖，仍缺少完整属性/描述矩阵 |
| T-03 | Conv3D + BiasAdd + Variable 必须融合 | 5.3 | `p0VariableSupportedConvTypesMustFuse` | PASS | 部分覆盖：类型正例已覆盖，仍缺少完整属性/描述矩阵 |
| T-04 | 三种 Conv + Add + Variable 必须拒绝 | 5.3 | `conv2dAddVariableFail`；R 变体另有 `conv3dAddReshapeVariableFail` | PASS | 部分覆盖：普通 Add + Variable 只验证 Conv2D，缺少 DepthwiseConv2D/Conv3D |
| T-05 | Variable 或 Conv 必要描述动态/缺失时拒绝 | 5.3 | `p0VariableDynamicShapeMustNotFuse`、`p0ConvDynamicInputShapeMustNotFuse` | PASS | 部分覆盖：有代表性动态场景，但没有所有必要描述缺失组合；拒绝用例已有统一原图快照 |
| T-06 | Variable 场景 Tail 输入交换必须拒绝 | 5.1/5.3 | `p0VariableTailInputOrderMustNotFuse` | PASS | 已覆盖：固定顺序反例带统一原图快照 |

### 3.2 C：直接 Const

| ID | 冻结行为 | SD | 当前 UT | UT 结果 | 覆盖状态及说明 |
|---|---|---|---|---|---|
| C-01 | Conv2D + Add/BiasAdd + 一维 Const `[C]` 且 C=Cout 必须融合 | 5.4 | `conv2dBiasAddConstSuccess`、`conv2dAddConstSuccess`、`conv2dBiasAddConstSuccessNoFixpipe` | PASS | 部分覆盖：Add/BiasAdd 和平台代表性已覆盖，目标描述与输出连接断言不完整 |
| C-02 | DepthwiseConv2D + Add/BiasAdd + 一维 Const 必须融合 | 5.4 | `depthwiseConv2dBiasAddConstSuccess` | PASS | 部分覆盖：只覆盖 BiasAdd，缺少 Add 和类型特定属性断言 |
| C-03 | Conv3D + Add/BiasAdd + 一维 Const 必须融合 | 5.4 | `conv3dBiasAddConstSuccess` | PASS | 部分覆盖：只覆盖 BiasAdd，缺少 Conv3D + Add 正例和完整描述断言 |
| C-04 | 一维 Const C!=Cout 必须拒绝 | 5.4 | `p0ParentConstDataCoutMismatchMustNotFuse`、`p0DirectConstCoutMismatchWithPayloadMustNotFuse` | PASS | 部分覆盖：父图映射和直接 Const 的完整 payload 已分别验证，仍保留其他 format/Conv 类型参数组合 |
| C-05 | rank0/2/3 不满足四个 1 时拒绝；rank4 全1融合 | 5.4 | `p0ConstRankMatrixMustNotFuse`、`p0ConstRank4AllOnesMustFuse` | PASS | 已覆盖：完整 payload 的 rank0/2/3 反例和 rank4 全1正例 |
| C-06 | 非一维 bias 的 dim==1 少于4时拒绝 | 5.4 | `conv2dMultiDimBiasInsufficientOnesFail`、`p0ConstRankMatrixMustNotFuse` | PASS | 部分覆盖：代表性 rank3 和 rank2 已覆盖，仍可扩展更多高维反例 |
| C-07 | 非一维 bias 含 -1/-2/其他负数时拒绝 | 5.4 | `p0ConstNegativeShapeMustNotFuse` | PASS | 已覆盖：完整 payload 下的 -1/-2/其他负数 |
| C-08 | rank>=5 且至少4个1时融合，并规范化为最后非1维 `[C]`；全1为 `[1]` | 5.4 | `conv2dMultiDimBiasSuccess`、`p0ConstHighRankBiasShapeMustBeNormalized`、`p0ConstRank4AllOnesMustFuse`、`p0ConstMultipleNonOneDimensionsMustNormalize` | PASS | 已覆盖主要 shape 规则；origin shape 仍由通用描述断言覆盖 |
| C-09 | Const payload/描述缺失、为空或不能唯一读取时拒绝 | 5.4 | `p0ConstMissingPayloadMustNotFuse`、`p0BiasOutputDescMissingMustNotFuse` | PASS | 部分覆盖：payload 和 bias 描述缺失有例，但没有完整 Const 数据、候选不唯一等参数组合；拒绝用例已有统一原图快照 |
| C-10 | Conv2D/DepthwiseConv2D 一维 Cout 的 NCHW/NHWC/HWCN 矩阵 | 5.4 | `p0ConstCoutFormatMatrix` | PASS | 部分覆盖：Conv2D 已覆盖三种合法 format 和不可映射 format，DepthwiseConv2D 尚未覆盖 |
| C-11 | Tail 输入交换必须拒绝 | 4/5.1 | `p0TailInputOrderBiasAddConstMustNotFuse`、`p0TailInputOrderAddConstMustNotFuse` | PASS | 已覆盖：两个 Tail 类型均带统一原图快照 |

### 3.3 C/P：Data 来源分类

| ID | 冻结行为 | SD | 当前 UT | UT 结果 | 覆盖状态及说明 |
|---|---|---|---|---|---|
| CP-01 | FixPipe + Conv2D/DepthwiseConv2D + Add/BiasAdd + direct Data 一维静态时进入 P 并融合 | 5.6 | `conv2dBiasAddDataFixpipeSuccess`、`p0FixpipeAddDataMustFuse` | PASS | 部分覆盖：Conv2D 的两个 Tail 已覆盖，DepthwiseConv2D 缺失 |
| CP-02 | FixPipe + Data 有非 Const 父节点时进入 P 并融合 | 5.6 | `p0DataNonConstParentMustFuseAsPlaceholder` | PASS | 已覆盖代表性 Identity 父节点；其他父节点类型未扩展 |
| CP-03 | 父图 Const 映射 Data 必须进入 C | 5.4/5.6 | `p0ParentConstDataHighRankMustFuse` | PASS | 部分覆盖：仅 Conv2D Add 高维代表例，缺少一维、其他 Conv 和两种 Tail |
| CP-04 | 父图 Const 映射 Data 且 C!=Cout 时拒绝 | 5.4/5.6 | `p0ParentConstDataCoutMismatchMustNotFuse` | PASS | 部分覆盖：有 FixPipe 代表例，其他 Conv/format 组合未扩展；拒绝用例已有统一原图快照 |
| CP-05 | 父图 Const 映射 Data 动态/非法 shape 时拒绝 | 5.4/5.6 | `p0ParentConstInvalidShapeMustNotFuse`、`p0ParentConstPayloadMissingMustNotFallbackToPlaceholder` | PASS | 部分覆盖：非法 shape 和 Const payload 读取失败不得降级 P 已覆盖，其他非法组合未扩展 |
| CP-06 | 非 FixPipe direct Data 必须拒绝 | 5.6 | `conv2dBiasAddDataNoFixpipeFail`、`platformQueryFailureFail` | PASS | 部分覆盖：有非 FixPipe 和平台查询失败代表例，但未覆盖 Add/Depthwise 参数组合；拒绝用例已有统一原图快照 |
| CP-07 | Conv3D direct Data 不进入普通 P；R 也不接受 Data bias | 5.6/5.5 | `p0Conv3dDirectDataMustNotFuse`、`p0Conv3dAddReshapeDataBiasMustNotFuse` | PASS | 部分覆盖：普通 P 和 R Data bias 均有例，缺少更多 shape/dtype边界 |
| CP-08 | P 的 rank0/2/3/4 或任意负数 shape 必须拒绝 | 5.6 | `p0DirectDataRankOrDynamicMustNotFuse` | PASS | 部分覆盖：只覆盖 rank2 和 -1，缺少 rank0/3/4、-2 和其他负数 |

### 3.4 R：Conv3D + Add + Reshape

| ID | 冻结行为 | SD | 当前 UT | UT 结果 | 覆盖状态及说明 |
|---|---|---|---|---|---|
| R-01 | Const/Const-backed bias rank1 fp16 + 已存在且不形成第二 bias weight 候选的 shape 输入必须融合 | 5.5 | `p0RModeReshapeMultiConsumerMustFuse` | PASS | 部分覆盖：fp16 和多消费者已覆盖，缺少单消费者目标结构和完整描述断言；旧证据 `OLD-D-025/026/031/034` |
| R-02 | Const/Const-backed bias rank1 fp32 + 已存在且不形成第二 bias weight 候选的 shape 输入必须融合 | 5.5 | `p0RModeDirectConstBiasDataShapeMustFuse` | PASS | 部分覆盖：fp32正例已覆盖，未逐项检查 output/shape/旁路语义；旧证据 `OLD-D-025/026/031/034` |
| R-03 | R 的 bias 直接来自 Data 时拒绝 | 5.5 | `conv3dAddReshapeDataFail`、`p0Conv3dAddReshapeDataBiasMustNotFuse` | PASS | 部分覆盖：代表性 Data 来源已覆盖，仍缺少更多 shape/dtype 参数组合 |
| R-04a | Const bias + 直接 Const shape 拒绝 | 5.5 | `p0Conv3dAddReshapeBothConstMustNotFuse` | PASS | 部分覆盖：拒绝和快照已覆盖，仍缺少其他拓扑参数组合 |
| R-04b | Const bias + 父图 Const 映射 Data shape 拒绝 | 5.5 | `p0RModeParentConstShapeMustNotFuse` | PASS | 部分覆盖：代表来源和快照已覆盖，仍缺少其他拓扑参数组合 |
| R-04c | 父图 Const 映射 Data bias + 直接 Const shape 拒绝 | 5.5 | `p0RParentConstSourceCombinationsMustNotFuse` | PASS | 已覆盖 |
| R-04d | 父图 Const 映射 Data bias + 父图 Const 映射 Data shape 拒绝 | 5.5 | `p0RParentConstSourceCombinationsMustNotFuse` | PASS | 已覆盖 |
| R-05 | R bias rank0/2/3/4/>=5 必须拒绝 | 5.5 | `p0RModeRank4BiasMustNotFuse`、`p0RRankAndNegativeShapeMatrixMustNotFuse` | PASS | 已覆盖主要 rank 矩阵 |
| R-06 | R bias rank1 含 -1/-2/其他负数必须拒绝 | 5.5 | `p0RModeDynamicBiasMustNotFuse`、`p0RRankAndNegativeShapeMatrixMustNotFuse` | PASS | 已覆盖 -1/-2/其他负数 |
| R-07 | R 的 Add 输入交换必须拒绝 | 5.5 | `p0RModeReshapeTailInputOrderMustNotFuse` | PASS | 已覆盖：输入顺序和原图快照 |
| R-08 | Reshape 有 Add 外其他消费者时融合，旁路保留 | 5.5/6.1 | `p0RModeReshapeMultiConsumerMustFuse` | PASS | 部分覆盖：Identity 旁路已验证，未验证 Reshape 直接图输出和逐字段描述 |
| R-09 | R 拓扑、Reshape.input0/input1 缺失、bias weight 候选不是恰好一个或必要描述不完整时拒绝 | 5.5 | `p0ConvOutputDescMissingMustNotFuse`、`p0BiasOutputDescMissingMustNotFuse`、`p0TailMissingInputMustNotFuse`、`p0RShapeInputMissingMustNotFuse` | PASS | 部分覆盖：必要描述、Tail 输入和 Reshape shape 缺失已覆盖，仍保留中间节点/候选不唯一组合；旧证据 `OLD-D-025/031/050` |

### 3.5 G：融合后目标图

| ID | 目标要求 | SD | 当前 UT | UT 结果 | 覆盖状态及说明 |
|---|---|---|---|---|---|
| G-01 | x、filter 及当前输入域内合法输入的语义端口保持 | 6.2/7 | 多个 Const 正例 | PASS | 部分覆盖：缺少三种 Conv 的完整端口矩阵；历史 `conv2dWithOffsetWBiasAddSuccess` 不属于当前输入域 |
| G-02 | bias 必须接 target Conv input2，来源端口语义正确 | 6.2/7 | `conv2dBiasAddConstSuccess`、`conv2dMultiDimBiasSuccess`、`p0FixpipeAddDataMustFuse`、`p0RModeDirectConstBiasDataShapeMustFuse` | PASS | 部分覆盖：多个模式检查 input2，但没有所有模式和源 output index 的完整断言 |
| G-03 | `matmul_has_bias=true` | 6.3/7 | `conv2dBiasAddConstSuccess`、`conv2dAddConstSuccess`、`conv3dBiasAddConstSuccess`、`conv2dBiasAddVariableSuccess`、`matmulHasBiasAndNamePreservation` | PASS | 部分覆盖：Conv2D/Conv3D/T 模式有例，Depthwise/P 完整属性断言缺失 |
| G-04 | Tail 全部下游改接 Conv | 8.1/10.1 | `conv2dBiasAddMultiConsumersSuccess` | PASS | 部分覆盖：两个下游和图输出有代表例，未覆盖 Add、Tail 图输出和所有端口 |
| G-05 | Tail 为图输出且可安全迁移时 Conv 成为对应图输出；否则拒绝 | 8.1 | `p0TailGraphOutputMustFuse` | PASS | 已覆盖可迁移代表例；无法安全迁移的拒绝边界仍需专门 UT |
| G-06 | R Reshape 旁路和图输出在可安全保持时等价 | 8.2 | `p0RModeReshapeMultiConsumerMustFuse` | PASS | 部分覆盖：旁路 Identity 已验证，R Reshape 直接图输出及不安全边界缺失 |
| G-07 | C 高维 bias 经 InferShape 后仍为 `[C]` | 6.4/7 | `p0ConstHighRankBiasShapeMustBeNormalized` | PASS | 部分覆盖：目标 shape `[64]` 已断言，origin shape/format/dtype 未逐字段断言 |
| G-08 | Conv 属性和类型差异保持 | 6.3 | `matmulHasBiasAndNamePreservation`、`p0ConvImplModeAttrMustBePreserved`、基础成功用例 | PASS | 部分覆盖：主要属性和 `_op_impl_mode_enum` 有例，dilations/groups/offset_x/padding/auto_pad 矩阵缺失 |
| G-09 | 输入、输出、bias TensorDesc 逐字段保持 | 6.4 | `p0TensorDescFieldsMustBePreserved` | PASS | 已覆盖：shape、origin shape、dtype、format、origin format；不验收输入域外 offset TensorDesc |
| G-10 | 失败路径原图逐字段不变 | 6.5/10.2 | `RunPass()` 对全部拒绝用例统一调用快照比较 | PASS | 已覆盖当前 UT 范围：节点、边、控制边、相关属性、描述、payload、叶输出 |
| G-11 | 共享 bias/Reshape/shape 来源的其他消费者保持 | 8.2 | `p0RModeReshapeMultiConsumerMustFuse` | PASS | 已覆盖：Reshape、bias、shape 三类共享来源消费者均保留 |

### 3.7 “部分覆盖”逐项风险分级

本节将表中仍为“部分覆盖”的 P0 条目逐项归类。判断标准是：

- “新代码分支”指当前实现中存在独立的分类、拒绝或替换控制流；
- “误融合/崩溃风险”指该条目未验证可能使本应拒绝的图被融合，或在空指针/不完整描述下进入 Replacement；
- “参数组合”指已经由同一代码路径验证，只是 Conv/Tail、dtype、format、rank 或平台组合尚未穷举。

| ID | 新代码分支 | 误融合/崩溃风险 | 归类 | 决定和依据 |
|---|---|---|---|---|
| T-01 | 否 | 低 | 参数组合 | T 分类和目标 Conv 检查已由 Conv2D 正例覆盖；Variable 描述字段差异不产生新分类分支，保留代表例。 |
| T-02 | 否 | 低 | 参数组合 | 仅把 T 的 Conv 类型换为 DepthwiseConv2D，已有三种 Conv 类型代表测试；不新增 UT。 |
| T-03 | 否 | 低 | 参数组合 | 仅把 T 的 Conv 类型换为 Conv3D，已有三种 Conv 类型代表测试；不新增 UT。 |
| T-04 | 否 | 中 | 参数组合 | Add+Variable 的拒绝由 `tailType != BiasAdd` 统一判断；Depthwise/Conv3D 只是同一拒绝条件的类型参数。 |
| T-05 | 否 | 中 | 参数组合 | 动态/缺失描述由公共 `ReadDesc`/`IsStaticDesc` 安全拒绝，已有 Variable 和 Conv 缺失代表例及快照。 |
| C-01 | 否 | 中 | 参数组合 | Conv2D 的 Add/BiasAdd、FixPipe/非 FixPipe 已覆盖；目标图公共断言已存在，其他属性不扩展为无限矩阵。 |
| C-02 | 否 | 中 | 参数组合 | Depthwise 的 C 规范化路径与普通 Const 路径相同，Add 仅是 Tail 参数；保留 BiasAdd 代表例。 |
| C-03 | 否 | 中 | 参数组合 | Conv3D 的一维 C 规则与 Add/BiasAdd 组合不产生新判定；保留 BiasAdd 代表例。 |
| C-04 | 是 | 高 | 定向 UT | 直接 Const 与 Const-backed Data 分属两个来源分支，完整 payload 的直接 Cout 不匹配用例已新增，避免 payload 缺失混淆。 |
| C-06 | 否 | 中 | 参数组合 | `dim1Count < 4` 是统一 shape 分支；rank2/rank3 代表例足以验证拒绝，不再穷举每个高维 rank。 |
| C-09 | 否 | 高 | 参数组合 | payload 缺失和 bias 描述缺失已覆盖同一安全读取门；候选不唯一无法由当前白名单图结构产生，不扩展伪场景。 |
| C-10 | 否 | 中 | 参数组合 | format 到 Cout 的映射逻辑与 Conv2D/DepthwiseConv2D 共用；当前仅验证 Conv2D，Depthwise 属于有限参数补充，不作为新分支。 |
| CP-01 | 否 | 中 | 参数组合 | P 的 Conv2D 两种 Tail 已覆盖；Depthwise 仅是同一 P 分支的 Conv 类型参数。 |
| CP-03 | 否 | 中 | 参数组合 | 父图 Const Data 已进入 C，已有 Conv2D+Add 高维代表例；一维/其他 Conv/Tail 不产生新分类分支。 |
| CP-04 | 否 | 高 | 参数组合 | Cout 失败仍走 C 的统一规范化和拒绝路径，已有完整 parent Data 反例及失败快照。 |
| CP-05 | 是 | 高 | 定向 UT | Const 读取成功进入 C、读取失败不得降级 P 是独立安全边界；已新增 payload 缺失反例并修正生产分类。 |
| CP-06 | 否 | 中 | 参数组合 | FixPipe 查询失败与非 FixPipe 均由公共平台能力判断拒绝，Add/Depthwise 只是参数组合。 |
| CP-07 | 否 | 中 | 参数组合 | Conv3D 的 P 排除和 R 的 Data bias 排除均为现有类型守卫；shape/dtype 变体不扩展。 |
| CP-08 | 否 | 中 | 参数组合 | P 的 rank/负数均由同一 `IsPositiveRankOne` 及负数检查处理，已有 rank2/-1 代表例。 |
| R-01 | 否 | 中 | 参数组合 | R 的 fp16 正例和多消费者已覆盖；单消费者是同一 R replacement 的拓扑参数。 |
| R-02 | 否 | 中 | 参数组合 | fp32 仅是 R dtype 白名单的另一合法值，已有直接正例。 |
| R-03 | 否 | 高 | 参数组合 | R bias Data 统一拒绝，已有直接 Data 反例和失败快照；不再扩展 Data rank/dtype 矩阵。 |
| R-04a | 否 | 中 | 参数组合 | 直接 Const/Const 来源组合已覆盖；拒绝来自 R 专用来源条件，不依赖更多 API 变体。 |
| R-04b | 否 | 中 | 参数组合 | 父图 Const shape 与直接 Const shape 同属 R 的 shape 来源拒绝条件，已有代表例。 |
| R-08 | 否 | 中 | 参数组合 | 双输出 Pattern 已通过 Reshape 外部消费者验证；Reshape 直接图输出只是同一边界变体。 |
| R-09 | 是 | 高 | 定向 UT | shape 输入缺失会影响 Pattern/Meet 的空指针安全，已新增 `p0RShapeInputMissingMustNotFuse`；其他缺失组合沿用公共拒绝路径。 |
| G-01 | 否 | 中 | 参数组合 | 当前输入域只验收 x/filter 及实际存在的合法输入；历史 offset 用例不构成本规则正例。旧证据为 `OLD-D-002`、`OLD-D-047`。 |
| G-02 | 否 | 高 | 参数组合 | input2 由 boundary port 按真实节点/端口映射，多个模式已有正例；缺少的源 output index 不是新分支。 |
| G-03 | 否 | 中 | 参数组合 | `matmul_has_bias` 在 C、T、Conv3D 已验证；Depthwise/P 只改变节点类型或来源模式。 |
| G-04 | 否 | 高 | 参数组合 | Tail 下游改接由统一边界替换完成，已有多消费者和图输出正例；Add/BiasAdd 组合不改变替换算法。 |
| G-06 | 否 | 高 | 参数组合 | R 双输出映射已由 Identity 旁路覆盖，Reshape 直接图输出是边界参数，不是新替换分支。 |
| G-07 | 否 | 中 | 参数组合 | 高维 bias `[C]` 恢复已由 F-05、正式正例验证；origin/dtype/format 只需代表性字段断言。 |
| G-08 | 否 | 中 | 参数组合 | `CopyConvAttrs` 的已知属性复制路径已有代表属性测试；未列举属性的全组合属于 P1/集成矩阵。 |

结论：本表中只有 C-04、CP-05、R-09 对应需要额外确认的独立分支，已分别补充定向 UT；R 共享来源拓扑（G-11）通过增强既有测试完成。其余“部分覆盖”均为已验证代码路径的参数组合或断言粒度差异，不再追加无穷组合 UT。

### 3.8 P1 和集成维度

| 维度 | 冻结要求 | 当前 73 项 UT | 状态 |
|---|---|---|---|
| group>1、Cin/Cout 因子不等 | 属性泛化 | 无 | 集成缺失 |
| fp16/int8 级联 | dtype 泛化 | 无 | 集成缺失 |
| 输入/输出 dtype、format 组合 | 合法组合保持 | 仅少量 FLOAT/NHWC/ND | 部分覆盖 |
| C04、enable_small_channel | 外部编译/平台条件 | 无 | 集成缺失 |
| split_w | 特性保持 | 无 | 集成缺失 |
| inner batch | 特性保持 | 无 | 集成缺失 |
| conv1d W 切分 | 特性保持 | 无 | 集成缺失 |
| load2d | 特性保持 | 无 | 集成缺失 |
| DMA | 特性保持 | 无 | 集成缺失 |
| strideh_opti | 特性保持 | 无 | 集成缺失 |
| 融合开关关闭 | 外部调度行为 | 无 | 集成缺失；本 Pass 不新增业务开关 |

### 3.9 NF 拒绝条件映射

行为契约中的 NF 条件是拒绝白名单的补充。下表把每个已定义 NF 条件映射到行为条目和 UT；NF-015 在行为契约中未定义，因此没有该编号。

| NF | 拒绝条件 | 追踪映射 | 当前证据状态 |
|---|---|---|---|
| NF-001 | 外部融合开关关闭 | 3.8 融合开关关闭 | 集成缺失，属于外部调度责任 |
| NF-002 | shape 无法在图阶段确定或需要运行时推导 | T-05、R-09；`p0VariableDynamicShapeMustNotFuse`、`p0ConvDynamicInputShapeMustNotFuse` | 部分覆盖，代表性动态/缺失描述已验证 |
| NF-003 | Conv 类型不支持 | `p0UnsupportedConvTypeMustNotFuse` | 已覆盖 |
| NF-004 | Tail 类型不支持 | `p0UnsupportedTailTypeMustNotFuse` | 已覆盖 |
| NF-005 | Conv 与 Tail 不是直接数据边 | Pattern 直接连边约束；`p0NonDirectConvTailMustNotFuse` | 已覆盖：非直接 `Conv2D -> Identity -> Add` 代表例，且检查原图不变 |
| NF-006 | Tail 不是恰好两个有效数据输入 | `p0TailMissingInputMustNotFuse`、`p0TailExtraInputMustNotFuse` | 已覆盖代表性缺失/额外输入 |
| NF-007 | Conv 输入和 bias 候选无法唯一识别 | `p0TailAmbiguousConvInputsMustNotFuse` | 已覆盖 |
| NF-008 | Conv 没有必要数据输入或必要描述不完整 | `p0ConvMissingFilterMustNotFuse`、`p0ConvRequiredAttrMissingMustNotFuse` | 已覆盖代表性缺失 |
| NF-009 | Conv 已有 bias | `conv2dWithBiasFail` | 已覆盖 |
| NF-010 | Conv 有 Tail 之外的直接数据消费者 | `conv2dMultiConsumersFail` | 已覆盖 |
| NF-011 | Add + Variable | T-04；`conv2dAddVariableFail`、`conv3dAddReshapeVariableFail` | 已覆盖代表性场景 |
| NF-012 | bias 来源无法归入 T/C/R/P | R-03、R-09；`conv3dAddReshapeVariableFail`、`p0UnsupportedBiasIntermediateMustNotFuse` | 部分覆盖，已覆盖直接 Data、Variable 和代表性未列出 bias 中间节点，仍不枚举所有未知来源 |
| NF-013 | C/R 无法取得唯一完整非空 bias Tensor 或描述；R 的 shape 不得形成第二 bias weight 候选 | C-09、R-09；`OLD-D-031`、`OLD-D-034` | 部分覆盖，payload/描述缺失已验证，R 候选不唯一未单独构造 |
| NF-014 | 一维 Const 的 format 无法映射或 C!=Cout | C-04、C-10 | 部分覆盖，Conv2D 已有 format 矩阵，Depthwise format 矩阵未单独覆盖 |
| NF-016 | 非一维 Const 含未知或非法维度 | C-07；`p0ConstNegativeShapeMustNotFuse` | 已覆盖 -1/-2/其他负数 |
| NF-017 | 非一维 Const 的 1 维数量小于4 | C-06；`p0ConstRankMatrixMustNotFuse` | 已覆盖代表性 rank |
| NF-018 | R bias rank 不是1 | R-05；`p0RModeRank4BiasMustNotFuse`、`p0RRankAndNegativeShapeMatrixMustNotFuse` | 已覆盖主要 rank |
| NF-019 | R bias dtype 不是 fp16/fp32 | R-09；`conv3dAddReshapeWrongDtypeFail` | 已覆盖 |
| NF-020 | R shape 输入缺失，或形成第二 bias weight 候选 | R-04、R-09；`OLD-D-025`、`OLD-D-031`、`p0RShapeInputMissingMustNotFuse` | 已覆盖主要来源和缺失场景；不再把 shape 来源机械限定为 Data |
| NF-021 | Const/Const-backed bias 与 shape 的四种组合 | R-04a～R-04d | 已覆盖四种组合 |
| NF-022 | 非 FixPipe Data Placeholder | CP-06；`conv2dBiasAddDataNoFixpipeFail`、`platformQueryFailureFail` | 已覆盖代表性平台失败 |
| NF-023 | Conv3D + Data Placeholder | CP-07；`p0Conv3dDirectDataMustNotFuse` | 已覆盖 |
| NF-024 | Data Placeholder rank 非1或 shape 未知 | CP-08；`p0DirectDataRankOrDynamicMustNotFuse` | 部分覆盖，rank2/-1 已验证，其他 rank/负数未穷举 |
| NF-025 | 必要平台、拓扑、TensorDesc 或属性缺失 | T-05、R-09、CP-06、G-10 | 已覆盖代表性缺失路径 |
| NF-026 | 未支持中间节点/跨子图间接匹配或控制边无法安全迁移 | `p0ConvControlEdgeMustNotFuse`、`p0UnsupportedBiasIntermediateMustNotFuse`、Pattern 白名单 | 部分覆盖，控制边和代表性未支持 bias 中间节点已有测试，跨子图变体未单独构造 |
| NF-027 | Conv2DV2 或其他未列出的 Conv 类型 | `p0UnsupportedConvTypeMustNotFuse` | 已覆盖代表性未列出类型 |
| NF-028 | 未列入白名单的其他输入图默认拒绝 | NF-003/004/012/026/027 的白名单拒绝路径；`p0UnsupportedBiasIntermediateMustNotFuse` | 已覆盖代表性未知 bias 中间节点，并检查原图不变；仍不枚举所有未知图 |

本节的 NF-005 和 NF-028 代表性证据已补齐；NF-012、NF-026 仍保留“部分覆盖”标记，因为未知来源和跨子图变体不适合通过无限枚举单元测试证明。它们不改变冻结需求，仅限定当前单元测试证据的边界。

## 4. 73 项 UT 执行记录

以下记录的是本次实际运行结果；拒绝用例由 `RunPass()` 自动比较快照，成功用例由 `RunPass()` 自动检查目标 Conv 的 input0/input1/input2 和 `has_bias`，另有专门测试检查更完整结构。

### 4.1 BiasaddConvFusionPassTest（69 项）

| # | 测试 | 预期 | 实际 | 主要追踪 |
|---:|---|---|---|---|
| 1 | `conv2dBiasAddConstSuccess` | SUCCESS | PASS | C-01/G-02/G-03/G-08 |
| 2 | `conv2dBiasAddConstSuccessNoFixpipe` | SUCCESS | PASS | C-01 |
| 3 | `conv2dAddVariableFail` | GRAPH_NOT_CHANGED | PASS | T-04 |
| 4 | `conv2dWithBiasFail` | GRAPH_NOT_CHANGED | PASS | NF-009 |
| 5 | `conv2dBiasAddDataNoFixpipeFail` | GRAPH_NOT_CHANGED | PASS | CP-06 |
| 6 | `conv2dBiasAddDataFixpipeSuccess` | SUCCESS | PASS | CP-01 |
| 7 | `conv2dAddWrongShapeFail` | GRAPH_NOT_CHANGED | PASS | C-04（历史反例，独立完整 payload 由 #62 覆盖） |
| 8 | `conv3dAddReshapeDataFail` | GRAPH_NOT_CHANGED | PASS | R-03 |
| 9 | `conv2dAddConstSuccess` | SUCCESS | PASS | C-01/G-03 |
| 10 | `depthwiseConv2dBiasAddConstSuccess` | SUCCESS | PASS | C-02 |
| 11 | `conv3dBiasAddConstSuccess` | SUCCESS | PASS | C-03/G-03 |
| 12 | `conv2dMultiDimBiasSuccess` | SUCCESS | PASS | C-08/G-02/G-07 |
| 13 | `conv2dMultiDimBiasInsufficientOnesFail` | GRAPH_NOT_CHANGED | PASS | C-06 |
| 14 | `conv2dWithOffsetWBiasAddSuccess` | SUCCESS | PASS | 历史输入域外用例；不计入当前 G-01 验收 |
| 15 | `p0Conv3dAddReshapeDataBiasMustNotFuse` | GRAPH_NOT_CHANGED | PASS | R-03/CP-07 |
| 16 | `p0Conv3dAddReshapeBothConstMustNotFuse` | GRAPH_NOT_CHANGED | PASS | R-04a |
| 17 | `conv3dAddReshapeVariableFail` | GRAPH_NOT_CHANGED | PASS | R-09/NF-012 |
| 18 | `conv3dAddReshapeWrongDtypeFail` | GRAPH_NOT_CHANGED | PASS | R-09/NF-019 |
| 19 | `platformQueryFailureFail` | GRAPH_NOT_CHANGED | PASS | CP-06/NF-025 |
| 20 | `conv2dBiasAddVariableSuccess` | SUCCESS | PASS | T-01/G-03 |
| 21 | `matmulHasBiasAndNamePreservation` | SUCCESS | PASS | G-03/G-08 |
| 22 | `conv2dBiasAddMultiConsumersSuccess` | SUCCESS | PASS | G-04 |
| 23 | `conv2dMultiConsumersFail` | GRAPH_NOT_CHANGED | PASS | NF-010 |
| 24 | `p0TailInputOrderBiasAddConstMustNotFuse` | GRAPH_NOT_CHANGED | PASS | C-11 |
| 25 | `p0TailInputOrderAddConstMustNotFuse` | GRAPH_NOT_CHANGED | PASS | C-11 |
| 26 | `p0ConstRank4AllOnesMustFuse` | SUCCESS | PASS | C-05/C-08/G-07 |
| 27 | `p0ConstMissingPayloadMustNotFuse` | GRAPH_NOT_CHANGED | PASS | C-09 |
| 28 | `p0VariableDynamicShapeMustNotFuse` | GRAPH_NOT_CHANGED | PASS | T-05 |
| 29 | `p0ConvDynamicInputShapeMustNotFuse` | GRAPH_NOT_CHANGED | PASS | T-05/NF-002 |
| 30 | `p0ParentConstDataHighRankMustFuse` | SUCCESS | PASS | CP-03/C-08 |
| 31 | `p0ParentConstDataCoutMismatchMustNotFuse` | GRAPH_NOT_CHANGED | PASS | C-04/CP-04 |
| 32 | `p0RModeReshapeMultiConsumerMustFuse` | SUCCESS | PASS | R-01/R-08/G-06/G-11 |
| 33 | `p0ConvControlEdgeMustNotFuse` | GRAPH_NOT_CHANGED | PASS | G-10/NF-026 |
| 34 | `p0ConvOutputDescMissingMustNotFuse` | GRAPH_NOT_CHANGED | PASS | R-09/NF-025 |
| 35 | `p0BiasOutputDescMissingMustNotFuse` | GRAPH_NOT_CHANGED | PASS | C-09/NF-025 |
| 36 | `p0UnsupportedConvTypeMustNotFuse` | GRAPH_NOT_CHANGED | PASS | NF-003/NF-027 |
| 37 | `p0UnsupportedTailTypeMustNotFuse` | GRAPH_NOT_CHANGED | PASS | NF-004 |
| 38 | `p0ConvMissingFilterMustNotFuse` | GRAPH_NOT_CHANGED | PASS | NF-008 |
| 39 | `p0TailMissingInputMustNotFuse` | GRAPH_NOT_CHANGED | PASS | NF-006 |
| 40 | `p0ConvRequiredAttrMissingMustNotFuse` | GRAPH_NOT_CHANGED | PASS | NF-025 |
| 41 | `p0DirectDataRankOrDynamicMustNotFuse` | GRAPH_NOT_CHANGED | PASS | CP-08 |
| 42 | `p0Conv3dDirectDataMustNotFuse` | GRAPH_NOT_CHANGED | PASS | CP-07 |
| 43 | `p0FixpipeAddDataMustFuse` | SUCCESS | PASS | CP-01/G-02 |
| 44 | `p0TailExtraInputMustNotFuse` | GRAPH_NOT_CHANGED | PASS | NF-006 |
| 45 | `p0TailAmbiguousConvInputsMustNotFuse` | GRAPH_NOT_CHANGED | PASS | NF-007 |
| 46 | `p0RModeDirectConstBiasDataShapeMustFuse` | SUCCESS | PASS | R-02/G-02 |
| 47 | `p0RModeReshapeTailInputOrderMustNotFuse` | GRAPH_NOT_CHANGED | PASS | R-07 |
| 48 | `p0RModeParentConstShapeMustNotFuse` | GRAPH_NOT_CHANGED | PASS | R-04b |
| 49 | `p0RModeRank4BiasMustNotFuse` | GRAPH_NOT_CHANGED | PASS | R-05 |
| 50 | `p0RModeDynamicBiasMustNotFuse` | GRAPH_NOT_CHANGED | PASS | R-06 |
| 51 | `p0ConstHighRankBiasShapeMustBeNormalized` | SUCCESS | PASS | C-08/G-07 |
| 52 | `p0ConvImplModeAttrMustBePreserved` | SUCCESS | PASS | G-08 |
| 53 | `p0VariableSupportedConvTypesMustFuse` | SUCCESS | PASS | T-02/T-03 |
| 54 | `p0VariableTailInputOrderMustNotFuse` | GRAPH_NOT_CHANGED | PASS | T-06 |
| 55 | `p0ConstRankMatrixMustNotFuse` | GRAPH_NOT_CHANGED | PASS | C-05/C-06 |
| 56 | `p0ConstNegativeShapeMustNotFuse` | GRAPH_NOT_CHANGED | PASS | C-07 |
| 57 | `p0ConstMultipleNonOneDimensionsMustNormalize` | SUCCESS | PASS | C-08/G-07 |
| 58 | `p0ConstCoutFormatMatrix` | SUCCESS/GRAPH_NOT_CHANGED | PASS | C-10 |
| 59 | `p0DataNonConstParentMustFuseAsPlaceholder` | SUCCESS | PASS | CP-02 |
| 60 | `p0ParentConstInvalidShapeMustNotFuse` | GRAPH_NOT_CHANGED | PASS | CP-05 |
| 61 | `p0ParentConstPayloadMissingMustNotFallbackToPlaceholder` | GRAPH_NOT_CHANGED | PASS | CP-05/G-10 |
| 62 | `p0DirectConstCoutMismatchWithPayloadMustNotFuse` | GRAPH_NOT_CHANGED | PASS | C-04/G-10 |
| 63 | `p0RParentConstSourceCombinationsMustNotFuse` | GRAPH_NOT_CHANGED | PASS | R-04c/R-04d |
| 64 | `p0RRankAndNegativeShapeMatrixMustNotFuse` | GRAPH_NOT_CHANGED | PASS | R-05/R-06 |
| 65 | `p0RShapeInputMissingMustNotFuse` | GRAPH_NOT_CHANGED | PASS | R-09/G-10 |
| 66 | `p0TailGraphOutputMustFuse` | SUCCESS | PASS | G-05 |
| 67 | `p0TensorDescFieldsMustBePreserved` | SUCCESS | PASS | G-09 |
| 68 | `p0NonDirectConvTailMustNotFuse` | GRAPH_NOT_CHANGED | PASS | NF-005/G-10 |
| 69 | `p0UnsupportedBiasIntermediateMustNotFuse` | GRAPH_NOT_CHANGED | PASS | NF-028/NF-026/G-10 |

### 4.2 相邻 Pass 回归（4 项）

| # | 测试 | 预期 | 实际 | 说明 |
|---:|---|---|---|---|
| 70 | `conv2d_to_conv2dv2_fusion_success` | SUCCESS | PASS | 相邻 Pass 回归 |
| 71 | `conv2d_to_conv2dv2_no_fusion` | GRAPH_NOT_CHANGED | PASS | 相邻 Pass 回归 |
| 72 | `conv2d_to_conv2dv2_replacement_attr_and_desc` | SUCCESS | PASS | 相邻 Pass 回归 |
| 73 | `conv2d_to_conv2dv2_graph_topology` | SUCCESS | PASS | 相邻 Pass 回归 |

## 5. 当前结论

1. 当前代码和 UT 的执行结果已记录：构建成功，73 项全部通过。
2. T/C/R/P 的主要代表性正例、P0 安全反例和 NF 拒绝条件映射已经进入追踪表。
3. 经过本轮补充，P0 的独立分支风险已经有对应定向 UT；仍保留的部分覆盖主要是：
   - C/P/R 的更大参数矩阵和极端描述缺失组合；
   - R 中间拓扑和 shape 语义缺失的更多变体；
   - P1 属性特性和外部融合开关集成测试。
4. 当前 73 项通过证明的是“当前实现通过已登记的单元测试和结构断言”，不等同于已经完成 P1 真实平台特性验证。
5. 本轮只对生产代码增加了一个 P0 安全修复：父图 Const payload 读取失败时不得降级为 P；本次文档增量同步 v2.7/v1.3 的当前输入域及 R 两输入/唯一 bias weight 候选说明，未修改代码与 UT 基线。

## 6. P0 代码和 UT 基线冻结

| 项目 | 冻结记录 |
|---|---|
| 状态 | P0 通过，代码和 UT 基线已冻结 |
| 冻结日期 | 2026-07-26 |
| 生产代码文件 | `conv/conv2d_v2/op_graph/fusion_pass/biasadd_conv_fusion_pass.cpp` |
| 生产代码 SHA-256 | `e5f668265da93fc40d3201e326bbbd7b451b72ee955eb4c08ef4fac22787e471` |
| UT 文件 | `conv/conv2d_v2/tests/ut/op_graph/test_biasadd_conv_fusion_pass.cpp` |
| UT 文件 SHA-256 | `7f625715751c3958e4135d8902dbdf18bb8801b5f5fb8486577f9094f3965312` |
| 验收命令 | `CCACHE_DISABLE=1 cmake --build build --target nn_op_graph_ut -j2` |
| 验收结果 | 73/73 PASS（69 个 BiasAdd-Conv + 4 个相邻 Pass 回归） |

独立干净构建记录：

- 构建目录：`/tmp/ops-nn-biasadd-clean-20260726`，与仓库内 `build` 完全分离；未删除或覆盖仓库原有构建产物。
- 配置：`ENABLE_TEST=ON`、`OP_GRAPH_UT=ON`、`BUILD_WITH_INSTALLED_DEPENDENCY_CANN_PKG=ON`、`ENABLE_CCACHE=OFF`；因环境无网络，临时构建目录仅在生成的 `Makefile2` 中跳过 Python wheel 目标，不改仓库 CMake 或源文件。
- 编译：`CCACHE_DISABLE=1 cmake --build /tmp/ops-nn-biasadd-clean-20260726 --target nn_op_graph_ut -j2`，成功完成。
- 独立相关 UT：在该构建目录手动运行 `BiasaddConvFusionPassTest.*:Conv2dToConv2dV2FusionPassTest.*`，73/73 PASS。
- 首次全量自动执行共 433 项，425 项通过；失败的 8 项均为既有 `QuantBatchMatmulV3TransposeFusionPass` 用例，与本次 BiasAdd-Conv 改动无关。该结果不作为 BiasAdd-Conv 的失败依据，但保留为仓库全量回归环境问题记录。

冻结后，普通参数组合不再继续扩展 UT；若发现必须改变融合/拒绝行为，先提升 `behavior_contract` 和 SD 版本，再修改生产代码及对应追踪记录。当前冻结表示代码和 UT 基线稳定，不等同于交付证据全部闭环；P1 真实 SoC、调度开关和编译特性仍属于后续验证，不纳入本 P0 基线。
