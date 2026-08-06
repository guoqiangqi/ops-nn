# BiasAdd-Conv `EXTRA-001～EXTRA-006` 逐项新旧行为审查

## 1. 范围和结论口径

本文只审查当前新 Pass 中已经编号的六类 `EXTRA-*` 判断：

```text
EXTRA-001  统一 TensorDesc / shape / format / 正负维门槛
EXTRA-002  R shape 来源、Const-backed、dtype 和 Const 读取限制
EXTRA-003  Add 广播 rank 不能高于 Conv 输出 rank
EXTRA-004  Data 父节点、Const payload、Const 状态和零维限制
EXTRA-005  原 Conv output0 同时作为图输出时拒绝
EXTRA-006  平台查询失败返回 false，而旧代码返回 FAILED
```

本轮只生成审查报告，不修改生产代码、UT、behavior contract、旧账本或 SD。

判断标准固定为：

1. 当前代码是否拒绝了某张旧 Pass 会继续融合的图；
2. 如果拒绝结论不同，是否有旧代码依据；
3. 如果没有旧代码依据，是否有新框架无法构造目标图，或具体图证明融合前后不等价；
4. 如果旧 `GetWeights()` 的内部语义、当前 IR 合法性或输入 payload 不能从现有材料确定，则标记为 `UNRESOLVED`，不猜测。

本文区分两种“确认”：

- `CONFIRMED_CONTROL_FLOW`：只确认新旧源码在其余前置条件成立时会走向不同结果，但尚未证明该输入是合法图或目标 IR 可构造；
- `CONFIRMED_FUNCTIONAL`：除控制流差异外，还有合法输入图、框架探针或明确计算语义证明实际融合结果/目标输出不同。

只有第二种才能直接认定为已证实的产品功能差异。

## 2. 固定证据

### 旧 Pass

- 文件：`/mnt/workspace/gitCode/yan_sui/canndev/ops/built-in/fusion_pass/graph_fusion/ai_core/biasadd_conv_fusion_pass.cc`
- 提交：`f2bab1800e1e50381fdf84ec9b120483687d1382`
- SHA-256：`b043712a77956c89ed199648397691ed8ee60e72648bdce59e7543086b7dd26d`
- 旧行为账本：`biasadd_conv_fusion_old_pass_branch_ledger.md`
- 18 项 `NOT_CHANGED` 清单：`03_old_pass_not_changed_paths.md`

### 新 Pass

- 文件：`conv/conv2d_v2/op_graph/fusion_pass/biasadd_conv_fusion_pass.cpp`
- 六项编号初始登记：`04_old_not_changed_mapping_and_requirement_audit.md`
- 数量和层次说明：`05_old_new_not_changed_comparison_report.md`

### 仅用于输入合法性/计算语义的算子定义

- 旧 `elewise_calculation_ops.h:1268-1292`：Add 支持 broadcasting；
- 旧 `array_ops.h:783-808`：Reshape.input1 `shape` 的 dtype 只能为 int32/int64；
- 当前 `common/stub/inc/framework/stub_ops.h:321-328`：同样把 Reshape.shape 声明为 int32/int64 必选输入。

这些定义只用于确认输入图是否合法以及 Add/Reshape 的计算语义，不反向增加旧 Pass 的业务拒绝条件。

## 3. 总览

| 编号 | 当前是否可能拒绝旧 Pass 会融合的图 | 是否能从当前材料确认 | 原因类别 | 本轮结论 |
|---|---|---|---|---|
| `EXTRA-001` | 是，但只对其中部分子条件能够确认 | 控制流部分确认 | 旧代码对某些维度没有检查；描述字段合法性还涉及未证明的旧 API/IR 行为 | `PARTIAL_EXTRA` |
| `EXTRA-002` | 可能，但不能把整项判为收紧 | 未决 | R 的 Const shape 结果依赖旧 `GetWeights()` 的内部语义；shape dtype 属于 Reshape 输入合法性 | `UNRESOLVED / LEGALITY_SPLIT` |
| `EXTRA-003` | 是 | 是 | 具体 rank5 Add 图的融合前后输出 rank 不等价 | `CONFIRMED_EXTRA_WITH_EQUIVALENCE_REASON` |
| `EXTRA-004` | 是，但只对 P 维度子条件能直接确认 | 控制流部分确认 | P 的 `0`/其他负数旧代码未拒绝；payload 结果依赖旧 weight 解析实现 | `PARTIAL_EXTRA` |
| `EXTRA-005` | 标准图表示下不会额外减少融合集合 | 是 | 旧 `Conv` 多消费者检查已覆盖 `Tail + NetOutput` | `REDUNDANT_GUARD` |
| `EXTRA-006` | 不会改变融合/不融合结论 | 是 | 仅把旧 `FAILED` 状态映射成新框架的 `false` | `STATUS_ONLY` |

因此，不能把六项整体都称为“新代码过度收紧”。真正需要后续决策的是 `EXTRA-001` 和 `EXTRA-004` 中已确认的维度子条件，以及具有明确等价性依据的 `EXTRA-003`；`EXTRA-002` 的旧权重计数部分必须保持未决。

## 4. EXTRA-001：统一 TensorDesc、shape、format 和正负维门槛

### 4.1 当前新代码行为

相关位置：`biasadd_conv_fusion_pass.cpp:124-377`，主要包括：

- `IsStaticDesc()` 拒绝未定义 dtype、保留/空 format、要求使用点的 shape 非空；
- `NormalizeConstShape()` 拒绝空 origin shape；
- 对 Const bias 的所有负维度统一拒绝；
- rank1 Const bias 的 `<= 0` 统一拒绝；
- 高维 Const bias 的非 1 维 `<= 0` 拒绝；
- R bias 最终要求完整、正的 rank1 Tensor；
- 多个 boundary/Conv/Reshape 描述在使用点被要求可读取。

### 4.2 旧代码行为

相关位置：旧 `biasadd_conv_fusion_pass.cc:113-160、228-245`。

- Const 高维 bias 只调用 `PatternFusionUtil::IsUnknownShape(dim)`；直接调用链
  `common/pattern_fusion_util.cc:951-960` 已确认它只识别 `-1` 和 `-2`；
- 高维 bias 只要求值为 1 的维度不少于4，随后取最后一个非 1 维；
- Const rank1 分支不先检查未知维度或正数，只在 Conv2D/DepthwiseConv2D 下比较 bias 长度和 Cout；
- P Data 只要求 rank1，并拒绝 `-1/-2`；没有显式拒绝零维或其他负数；
- Variable 路径直接使用 Variable 输出 shape，没有套用 Const 的 shape 规范化。

### 4.3 对融合集合的影响

以下子条件可以直接证明新旧源码控制流不同；它们都以候选图能够构造并进入对应 Pass 分支为前提：

1. **高维 Const 中的其他负数**：例如高维 shape `[1, 1, 1, 1, -3]`。旧 `IsUnknownShape(-3)` 不成立，且值为1的维度达到4，旧代码会继续把最后非1维规范化为 `[-3]`；新代码在 `dim < 0` 处拒绝。
2. **Conv3D rank1 Const 的零维或负维**：旧 Conv3D 不执行 2D/DW 的 Cout 比较，rank1 也不执行未知维度检查；新代码统一拒绝 `<=0` 或负数。
3. **P 以外路径的未定义描述字段**：新代码显式检查 dtype/format，但旧 `.cc` 没有对应的统一前置判断。这里只能确认新增了源码谓词；旧 `GetWeights()` 和图合法性是否保证这些异常描述无法进入旧成功路径，当前材料不能证明。

以下内容不能直接算成已确认收紧：

- 空的高维 shape：旧代码的 `dim1Count < 4` 已会拒绝 rank0/空维向量；
- Reshape shape 的 int32/int64：这是 Reshape 输入本身的算子合法性，不是 BiasAdd-Conv 业务新增白名单；
- 缺失描述：旧代码确实在实际使用的 OpDesc 为空时失败，但新框架边界描述门槛是否完全等价要按使用点拆分。

### 4.4 原因判定

已确认的负数/非正数子条件没有旧代码依据，当前也没有本报告范围内的合法输入图或独立 IR 构图证据证明必须拒绝。因此它们是 **`CONFIRMED_CONTROL_FLOW` 级候选收紧**，还不能升级为已证实的产品功能差异，也不能仅以“更安全”作为旧行为依据。

`EXTRA-001` 的统一描述字段部分只能标为 `UNRESOLVED` 或 `FRAMEWORK_USE_SITE`，不能整体归入旧需求。

## 5. EXTRA-002：R shape 来源、Const-backed、dtype 和 Const 读取

### 5.1 当前新代码行为

相关位置：`biasadd_conv_fusion_pass.cpp:545-577`。

当前代码：

- 要求 R 的 Reshape.input1 存在；
- 直接读取 shape 来源类型；
- 直接 Const、父图 Const-backed Data 或可读 Const shape 会触发拒绝；
- shape 描述要求可读，dtype 为 int32/int64；
- 读取到 Const shape payload 时拒绝。

### 5.2 旧代码行为

相关位置：旧 `biasadd_conv_fusion_pass.cc:191-226、247-257`。

旧 R 路径：

1. 先对 Reshape 上游收集 Const 和父图 Const 映射 Data 候选；
2. 使用候选的第一个输出 dtype 检查 fp16/fp32；
3. 调用 `GetWeights(Reshape)`；
4. 要求解析出的 weight 数量为1；
5. 使用唯一 weight 作为 bias。

因此，若 shape 来源也被旧 `GetWeights()` 识别为第二个 weight，Const bias + Const shape 等组合的“不融合”与当前拒绝结论一致。

### 5.3 能否确认是收紧

不能把 `EXTRA-002` 整体判为收紧，原因如下：

- 直接 Const/父图 Const-backed shape 的拒绝，已有 behavior contract 和 `R-WEIGHT-001` 记录作为旧单一 weight 规则的外部结论，但旧 `GetWeights()` 实现源码不可用，无法证明每种 shape 来源都一定计为第二个 weight；这部分应标记 `UNRESOLVED-OLD-WEIGHT-COUNT`，不能自行恢复或删除。
- shape dtype 为 int32/int64 是 Reshape 算子定义的合法输入条件。对于合法 Reshape 图，这不是额外业务收紧；它不能被解释成“BiasAdd-Conv 新增 dtype 白名单”。
- 当前代码并未把所有非 Data shape 统一拒绝，而是只在具体 Const/父图 Const/可读 Const 情况触发；不能将其概括为“R shape 必须是 Data”。
- shape 描述缺失、来源类型读取失败属于新框架判断信息不可用，是否能在旧图中形成成功融合不能从旧 `.cc` 单独确定。

### 5.4 本项结论

`EXTRA-002 = UNRESOLVED / LEGALITY_SPLIT`。

本项没有形成已证实的“新代码比旧代码少融合”结论。只有取得旧 `GetWeights()` 的实现、旧生产二进制探针，或一个隔离其他条件的旧最小图，才能把某个具体 shape 来源升级为确认的收紧或确认的等价行为。

## 6. EXTRA-003：Add 广播 rank 证明

### 6.1 当前新代码行为

相关位置：`biasadd_conv_fusion_pass.cpp:864-866`。

```cpp
if (tailType == "Add" && !AddBroadcastCanPreserveOutputRank(convOutputDesc, addBiasDesc)) {
    return false;
}
```

当前实现要求 Add 的 bias origin rank 不高于 Conv output origin rank。

### 6.2 旧代码行为

旧 `GetWeightNode()` 只检查：

- weight 数量；
- Const bias shape 的旧规范化规则；
- Const/Const-backed Data 来源。

旧代码没有 Add rank 检查，也没有将 Add 输出 rank 与 Conv 输出 rank 作比较。

### 6.3 最小差异图

```text
Conv2D output shape = [1, 8, 8, 4]       (rank 4)
Add bias shape      = [1, 1, 1, 1, 4]    (rank 5)
Conv2D + Add -> graph output
```

该 bias 满足旧高维 Const 的“至少四个维度为1”条件，旧代码会将其规范化为 `[4]` 并继续融合。原 Add 按右对齐广播产生 rank5 输出；新目标 Conv 只有 rank4 输出。若没有额外 reshape/输出适配，融合前后外部输出 rank 不一致。

旧 Add 算子定义明确声明支持 broadcasting，因此该例不是根据 Pass 代码臆造的 Add 能力；这里使用标准右对齐广播计算输出 rank。

### 6.4 本项结论

`EXTRA-003 = CONFIRMED_EXTRA_WITH_EQUIVALENCE_REASON`。

它确实缩小了旧 Pass 的源码接受集合，但不是凭空的静态防御：存在具体图证明不加检查会改变融合前后的可观察输出结构。因此该项属于“新增但有功能等价性依据”的保护，不应伪装成旧代码已有的 `NOT_CHANGED` 条件。

本报告不决定是否保留该检查；若要保持严格旧白名单，必须先提升/修订行为需求，而不能在代码中静默删除。

## 7. EXTRA-004：Data 父节点、Const payload、状态和正维度

### 7.1 当前新代码行为

相关位置：`biasadd_conv_fusion_pass.cpp:601-700`。

当前代码包含四类不同判断：

1. R Data bias 的父节点是否可解析、是否为 Const；
2. `ReadConstTensor()` 要求 Tensor 数据指针非空且 size 非零；
3. Data 的 Const 读取状态如果不是预期状态则拒绝，避免 C/P 降级；
4. P rank1 Data 的维度为0时拒绝，且其他负维在 `<0` 处拒绝。

这些不能作为一个整体判断。

### 7.2 父节点分类和 C/P 排他

旧 `GetConstOrDataInputs()` 只把以下来源加入常量候选：

- 直接 Const；
- 父节点为 Const 的 Data。

普通 Data 不进入常量候选；P 分支还要求 FixPipe、非 Conv3D、rank1 和不是 `-1/-2`。

因此：

- R Data bias 有非 Const 父节点时，旧代码不会把它作为 Const 候选，随后通常因 weight/候选条件失败；当前直接拒绝的最终融合结论通常一致；
- 父图 Const Data 不应降级为 P，当前和旧代码的分类方向一致；
- 父节点无法读取时，旧 helper 的最终结果取决于旧图 API 返回方式，当前 `.cc` 不能单独证明。

这部分不是已确认的额外融合收紧，属于 `EQUIVALENT_OR_UNRESOLVED`。

### 7.3 Const payload 完整性

旧代码明确检查的是：

- `weights[0] == nullptr`；
- weight 数量；
- shape 规则。

旧 `.cc` 没有明确检查 `GetData() != nullptr` 或 `GetSize() != 0`。新 `ReadConstTensor()` 增加了这两个条件。

因此可以确认：**源码谓词比旧代码更窄**。但旧 `GetWeights()` 是否只返回有有效 payload 的 Tensor、异常 Tensor 是否根本不会进入旧成功路径，目前没有旧实现源码或隔离探针证明。

本子项结论：`CONFIRMED_SOURCE_EXTRA / OLD_RESULT_UNRESOLVED`。不能据此直接断言存在已证实的旧正例漏融合。

### 7.4 P 维度为0和其他负数

旧 P 路径只拒绝 `IsUnknownShape(dim)`，当前有限源码检查已确认该函数只识别 `-1` 和 `-2`。所以：

- P Data `[0]`：旧代码 rank1 且不是 `-1/-2`，会继续到成功返回；新代码在 `placeholderDims[0] == 0` 处拒绝；
- P Data `[-3]`：旧代码同样不命中 `IsUnknownShape`，会继续；新代码在 `placeholderDims[0] < 0` 处拒绝。

这两项是 **`CONFIRMED_CONTROL_FLOW` 级收紧**。当前没有合法输入图或独立证据证明新 IR 必须拒绝零维或 `-3`，因此尚不能认定为实际产品图的漏融合；其原因目前只能记为“新代码的防御性假设”，不能回写成旧行为要求。

### 7.5 本项结论

`EXTRA-004 = PARTIAL_EXTRA`：

- P `[0]`、P `[-3]`：确认源码控制流收紧，实际合法图差异和原因未证实；
- payload 完整性：新增谓词确认，旧最终结果未决；
- 父节点/Const 状态：旧最终结果通常一致，但旧 API 边界未完全可证，标记等价或未决。

## 8. EXTRA-005：原 Conv output0 同时作为图输出

### 8.1 当前新代码行为

相关位置：`biasadd_conv_fusion_pass.cpp:779-793`。

当匹配边界输出中直接包含原 Conv output0 时，当前 `BuildPlan()` 返回拒绝。

### 8.2 旧代码行为

旧 `CheckParam()` 在 `biasadd_conv_fusion_pass.cc:271-275` 检查 Conv 的直接数据消费者数量是否大于1。

在当前图 IR 中，图输出通过 `NetOutput` 数据消费者表示。若 Conv output0 同时连接 Tail 和图输出 `NetOutput`，旧代码看到至少两个直接数据消费者，已经返回 `NOT_CHANGED`。

该关系已有现有审计和 F-06 旁路探针记录：图输出会体现为 `NetOutput` 消费者。

### 8.3 本项结论

`EXTRA-005 = REDUNDANT_GUARD`。

在当前 IR 的标准图输出表示下，它不会额外缩小旧融合集合，只是把旧多消费者拒绝在边界输出层再次表达。它不是需要删除的“已证实误拒绝”。

只有未来发现图输出不产生数据消费者、且存在旧 Pass 明确融合而新 Pass 因此拒绝的具体图，才需要重新打开本项。

## 9. EXTRA-006：平台查询失败的返回状态

### 9.1 当前新代码行为

相关位置：`biasadd_conv_fusion_pass.cpp:853-855`：平台信息查询失败时，`MeetRequirements()` 返回 `false`。

### 9.2 旧代码行为

旧 `CheckPlatform()` 在 `biasadd_conv_fusion_pass.cc:73-82` 查询失败时返回 `FAILED`；`Fusion()` 在后续直接透传该状态，不执行融合。

### 9.3 本项结论

`EXTRA-006 = STATUS_ONLY`。

旧、新两者的外部融合结论都是“不融合/不继续处理”。区别只是旧框架保留 `FAILED` 状态，新 `PatternFusionPass` 的判断接口使用布尔 `false`。这不是融合白名单收紧，也不能作为新增业务拒绝条件。

## 10. 六项最终分类和后续边界

| 分类 | 编号 | 含义 |
|---|---|---|
| `CONFIRMED_FUNCTIONAL`：已确认收紧且有具体等价性依据 | `EXTRA-003` | rank5 Add 图若融合，输出 rank 不等价 |
| `CONFIRMED_CONTROL_FLOW`：源码收紧但合法图/原因未证明 | `EXTRA-001` 的负数/非正数子项、`EXTRA-004` 的 P `[0]`/`[-3]` 子项 | 不能以“更安全”自动保留为旧需求，也不能直接宣称产品漏融合 |
| 源码新增但旧最终结果未决 | `EXTRA-001` 的 dtype/format 描述门槛、`EXTRA-004` payload 完整性 | 需要旧 `GetWeights` 证据或隔离最小图 |
| 可能与旧结果等价或仍需旧 API 证据 | `EXTRA-002`、`EXTRA-004` 父节点/Const 状态 | 不应直接判断为漏融合 |
| 不构成融合集合收紧 | `EXTRA-005`、`EXTRA-006` | 分别是重复保护、状态码映射 |

本报告不执行代码修改。后续若要改动，只能针对表中已确认的具体子项逐一提出最小输入图、旧结果、新结果和目标图；未决子项先补证据，不得批量删除或批量保留。
