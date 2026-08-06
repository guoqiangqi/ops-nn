# BiasAdd-Conv 新实现差异清单（阶段 B）

## 1. 核对目的和范围

本报告只核对当前新 Pass 的两个实现文件：

- `conv/conv2d_v2/op_graph/fusion_pass/biasadd_conv_fusion_pass.h`
- `conv/conv2d_v2/op_graph/fusion_pass/biasadd_conv_fusion_pass.cpp`

核对重点为：

1. 是否仍生成 `offset_w` Pattern；
2. R 是否始终表达 `Reshape.input0=bias` 和 `Reshape.input1=shape`；
3. 普通 Pattern 的固定端口是否为 `Conv.output0 -> Tail.input0`、`Tail.input1 -> bias`；
4. bias 和 shape 是否按实际节点及固定 input index 识别；
5. R 是否只接受一个可解析的 bias weight 候选；
6. single/double 是否按 Reshape 外部数据消费者和图输出选择；
7. Replacement 的输出数量和顺序是否与 Pattern 一致。

本报告不检查：

- 旧 API 的调用方式；
- 新框架代码风格或重构方式；
- 与上述行为无因果关系的属性、性能和防御性问题；
- 未经旧代码或新事实支持的新融合场景或新拒绝条件。

## 2. 证据边界

旧行为只引用与本次检查直接相关的旧 `.cc` 路径：

| 证据 | 旧代码行为 |
|---|---|
| `OLD-D-002`，旧 `DefinePatterns` 57–67 | 支持三种 Conv、两种 Tail，Conv 输出连接 Tail 的 input0，Tail 的另一数据输入作为 bias 候选；旧 Pattern 未建立显式 `offset_w` 变体 |
| `OLD-D-025`、`OLD-D-026`，旧 `GetWeightNode` 204–226 | R 识别 Conv3D + Add + Reshape，读取 Reshape 数据输入 rank 和 bias dtype |
| `OLD-D-031`、`OLD-D-034`，旧 `GetWeightNode` 248–259 | 普通权重候选数量必须为1，恰有一个可用候选时选定 bias |
| `OLD-D-042`、`OLD-D-043`、`OLD-D-047`，旧 `Fusion` 334–389 | 选定 bias 连接 Conv input2，设置带 bias 语义，删除 Tail，完成融合 |
| 旧 `Reshape` 原型 `array_ops.h` | Reshape 的 `input0=x` 和 `input1=shape` 都是必选输入；这是两个端口存在性的补充依据，不冒充旧 `.cc` 直接读取了 `input1` |

特别说明：旧 `.cc` 没有显式写出“存在 offset 时拒绝”。因此关于 `offset_w` 的结论分为两层：旧 `.cc` 没有证明它是旧 Pass 的拒绝条件；但当前新事实明确规定本规则输入域不包含 `offset_w`，新实现不应继续把它作为本规则的 Pattern/Replacement 场景。

## 3. 差异核对结果

### B-001：仍生成并处理 `offset_w` Pattern

**结论：发现与当前新输入事实不一致。**

当前代码：

- `BuildConvNode` 387–392 声明了可选 `offset_w` 输入；
- `BuildPatternConv` 428–440 可以把 offset 连接到 Conv input3；
- `MakeOrdinaryPattern` 446–458 通过 `hasOffsetW` 生成有/无 offset 两套普通 Pattern；
- `MakeReshapePattern` 494–507 通过 `hasOffsetW` 生成有/无 offset 两套 R Pattern；
- `Patterns` 922–934 实际生成：普通 12 个变体，R 4 个变体，共 16 个具体 Pattern；
- `BuildPlan` 738–740 检查实际 offset 是否与 Pattern 一致；
- `Replacement` 980–984、`RestoreConvDescs` 913–917 会把 offset 连接/描述复制到目标 Conv input3。

当前新事实要求：

```text
当前目标输入图不包含 offset_w；本规则不为 offset_w 生成 Pattern、FusionPlan 或 Replacement 场景。
```

影响：当前实现仍可能匹配并融合带 `offset_w` 的输入图，并在目标 Conv 中保留 input3。这属于当前输入域扩张。它不是由旧 `.cc` 明确证明的旧拒绝分支，因此应标记为“新事实冲突”，不能改写成“旧代码明确拒绝 offset”。

状态：`DIFF-NEW-FACT-001 / 待处置`。

### B-002：普通 Pattern 的固定数据端口

**结论：当前实现与旧行为一致，未发现差异。**

Pattern 构造在 478–480 明确建立：

```text
Conv.output0 -> Tail.input0
bias         -> Tail.input1
```

`BuildPlan` 在 724–732 再次检查：

- Conv output0 只有一个直接数据消费者；
- 消费者是 Tail，且位于 Tail input0；
- Tail input0 的来源就是 Conv；
- Tail input1 存在来源。

普通模式在 815–818 通过 `FindBoundaryPort(tail, 1, bias)` 按实际 Tail input1 识别 bias，而不是按边界数组位置猜测。

这与 `OLD-D-002` 及旧 `GetWeightNode` 从 Tail 的 input1 查找 bias 的行为相符。当前代码没有把交换后的 Tail 输入当作普通正例。

### B-003：R 的两个必选输入及固定端口

**结论：Pattern、MeetRequirements 和 double Replacement 均按固定端口处理，未发现差异。**

Pattern 构造在 499–517 明确建立：

```text
Reshape.input0 = biasData
Reshape.input1 = shape
Reshape.output0 -> Add.input1
Conv.output0    -> Add.input0
```

MeetRequirements 在 777–780 通过实际节点和 input index 检查：

- Add input1 必须直接来自 Reshape；
- Reshape input0 必须成为 bias 边界输入；
- Reshape input1 必须成为 shape 边界输入。

`AnalyzeBias` 544–550 分别使用 Reshape input0 和 input1；double Replacement 993–998 也分别连接到新 Reshape 的 input0 和 input1。

这与 `OLD-D-025/026` 以及 Reshape 原型的两个必选输入一致。

single Replacement 不重建外部 Reshape，只返回融合后的 Conv 输出；这对应 Reshape 没有 Add 外部消费者的 single 拓扑，不属于端口识别错误。

### B-004：bias 和 shape 是否按固定端口识别

**结论：已按固定端口识别，未发现差异。**

- 普通模式：Tail input1 作为 bias；
- R 模式：Reshape input0 作为 bias，Reshape input1 作为 shape；
- `FindBoundaryPort` 253–269 根据实际节点和 input index 查找边界输入；
- Replacement 982–984 使用 bias 的实际 boundary index 连接 Conv input2；
- R double Replacement 993–994 使用 bias/shape 各自的 boundary index 连接 Reshape input0/input1。

因此当前代码没有依赖“第几个边界输入必然是 bias/shape”的固定数组位置假设。

### B-005：R 是否只允许一个可解析 bias weight 候选

**结论：未发现已证实的功能差异；当前实现采用固定端口加来源限制实现等价行为，但没有显式复刻旧代码的候选遍历。**

当前 R 路径：

- 只从 Reshape input0 读取 bias；
- bias 来源只接受 Const 或 Const-backed Data，见 597–609；
- bias 必须可读取且为正的一维 fp16/fp32，见 610–621；
- shape 输入若为 Const 或父图 Const-backed Data 会被拒绝，见 550–576；
- 因此已知旧 helper 会识别为常量候选的 shape 来源不会与 bias 同时被接受。

旧代码 `GetConstOrDataInputs` 85–110 扫描 Reshape 的上游，R 路径随后使用 `GetWeights` 和候选数量检查；`OLD-D-031/034` 表示唯一候选条件。

当前实现没有一个名称明确的“遍历全部候选并判断数量”的函数，但在当前 Reshape 固定两个输入、已知候选来源集合下，尚未构造出一个能证明当前代码误接受两个旧可解析候选的具体图。因此本项不能仅因实现形式不同就标记为功能问题。

状态：`NO_CONFIRMED_FUNCTIONAL_DIFF`；若后续出现第三种旧 helper 可解析的来源，应单独提供最小输入图后再重新打开。

### B-006：single/double 是否按 Reshape 外部消费者选择

**结论：当前实现按 Reshape 直接数据消费者和图输出选择，未发现差异。**

Pattern 通过 `exposeReshape` 建立 single/double 变体：

- 494–497 生成 single/double 名称；
- 522–525 single 只输出 Add，double 输出 Add 和 Reshape。

MeetRequirements 794–812 检查：

- single：Reshape 只有 Add 一个直接数据消费者，且不能是图输出；
- double：Reshape 有额外消费者，或 Reshape 本身是图输出；
- double 且无图输出时要求至少两个直接数据消费者（Add 加其他消费者）。

这与“只有 Add 消费者使用 single，有其他消费者或图输出使用 double”的新事实一致。

### B-007：Replacement 输出数量和顺序

**结论：当前实现与 Pattern 输出顺序一致，未发现差异。**

Pattern 输出顺序：

```text
single: [Add.output]
double: [Add.output, Reshape.output]
```

见 522–525。

Replacement 输出顺序：

```text
single: [targetConv.output]
double: [targetConv.output, targetReshape.output]
```

见 1004–1008。`targetReshape` 在 double 模式使用同一 bias/shape 两个 boundary index，见 991–998。

## 4. 当前结论

本次检查只确认出一项与当前新输入事实直接冲突的问题：

| 编号 | 结论 | 是否改变融合范围 |
|---|---|---|
| `DIFF-NEW-FACT-001` | 当前仍生成/处理 `offset_w` Pattern；当前输入域要求不包含 offset | 是，当前实现扩张了输入域 |

普通固定端口、R 两输入、按实际端口识别、single/double 选择以及 Replacement 输出顺序均有代码依据，暂未发现与旧行为或新事实不一致的功能问题。

## 5. C-001 执行记录

### 5.1 修改前预审

| 项目 | 结论 |
|---|---|
| 旧代码证据 | 旧 `.cc` 的唯一 Pattern（`DefinePatterns` 57–70）没有建立 `offset_w` 专用变体；`CheckParam` 271–287 只检查已有 bias、Conv 输入/输出拓扑，没有 offset 专项分支；`Fusion` 292–389 只把选定 bias 接到逻辑 input2，并没有 offset 连接或 offset 的业务判定。 |
| 旧代码对最小 offset 图的结果 | 旧 `.cc` 没有“带 offset 正式场景”的专门白名单或 UT 证据；由于旧 Pattern 不声明 offset 端口，不能把它表述为旧代码明确支持该场景。该假设图不作为本轮输入域依据。 |
| 当前新代码结果（修改前） | 通过 16 个具体 Pattern 中的 8 个 offset 变体，可能把 offset 连接到目标 Conv input3。 |
| 当前新事实 | 本规则输入域明确不包含 `offset_w`；`offset_w` 不属于本次融合的边界输入或目标结构。 |
| 目标图 | 仅保留 `x -> Conv.input0`、`filter -> Conv.input1`、`bias -> Conv.input2`；无 `Conv.input3=offset_w`。Tail 删除及 T/C/R/P 原有下游转接规则不变。 |
| 是否属于旧代码明确行为 | 否。旧 `.cc` 未明确建立或验证带 offset 的正式成功场景；本次是按已批准的新输入域事实移除超出范围的变体，不宣称旧代码明确拒绝 offset。 |
| 是否只是输入域补充 | 是。该结论只收窄当前规则的输入域，不改变无 offset 图的旧融合决策。 |

预审未触发“旧代码明确融合带 offset 正式场景”的暂停闸门，因此继续执行 C-001。

### 5.2 本次实际修改

只修改 `biasadd_conv_fusion_pass.cpp` 的 offset Pattern/Replacement 路径：

- 删除 Conv IR Pattern 中的可选 `offset_w` 输入声明；
- 删除普通 Pattern 和 R Pattern 的 offset 变体及其辅助输入；
- 删除 offset 模式名解析、offset 边界端口、offset 描述和 offset 实际输入匹配；
- 删除 Replacement 对 target Conv input3 的连接和描述恢复；
- 普通三种 Conv × 两种 Tail 保留 6 个 Pattern；R single/double 保留 2 个 Pattern；总数由 16 个变为 8 个。

没有修改：普通 bias 的 T/C/P 分类、R 的 bias/shape 端口、single/double 消费者选择、Tail 下游转接、属性复制、其他输入描述或 UT 文件。

### 5.3 C-001 复核结果

- 源码中不再存在 `offset_w` Pattern、FusionPlan offset 字段或 Replacement input3 连接；`offset_x` 属性仍保留，它不是 `offset_w` 输入场景。
- 无 offset 的普通和 R Pattern 构造逻辑仍使用原有固定端口；代码路径未改动其 bias、shape、single/double 判定。
- 8 个 Pattern 的静态构造数量与 C-001 关闭条件一致。
- 未修改当前 UT；带 offset 的旧新 UT 期望将在后续 C-002 单独处置，本阶段不把 UT 变更混入生产代码修改。

状态：`C-001 生产代码修改完成，待 C-002 单独处理 offset UT`。

### 5.4 定向验证

- `CCACHE_DISABLE=1 cmake --build build --target graph_plugin_nn_obj -j2`：通过，生产 Pass 编译成功。
- `CCACHE_DISABLE=1 cmake --build build --target nn_op_graph_ut -j2`：目标构建阶段完成并执行 80 项相关 UT；78 项通过。
- `conv2dWithOffsetWBiasAddSuccess` 失败：这是预期的 C-001 行为变化，现有 UT 仍把已排除的 offset 图写成融合正例，属于后续 C-002 的 UT 处置范围。
- `p0TensorDescFieldsMustBePreserved` 在 C-001 首次验证时也因其构图包含 offset 而失败；该问题随后在 C-002 中按当前输入域改为无 offset 描述验收，已通过。

因此，C-001 的首次验证只确认生产代码构建通过和 offset 路径已移除；C-002 完成后再确认相关 UT 全部通过。

## 6. C-002 执行记录

### 6.1 UT 归类

`conv2dWithOffsetWBiasAddSuccess` 构造的是 `Conv2D(input3=offset_w) + BiasAdd`，并断言 offset 仍连接到融合后 Conv 的 input3。该图明确属于当前输入域外的历史测试，不是当前 T/C/R/P 功能验收用例。

普通测试辅助函数仍保留 `offset_w` 的可选构图能力，未删除共享构图代码；只对这个历史测试本身增加输入域外标记。

### 6.2 实际修改

在该测试入口加入：

```cpp
GTEST_SKIP() << "Historical offset_w graph is outside the current BiasAdd-Conv input domain";
```

同时把测试注释改为“历史输入域外测试，不参与当前 Pass 验收”。没有把它改写成新的融合正例或拒绝反例，也没有修改其他 UT。

### 6.3 C-002 验证

- UT 用例成功显示为 `SKIPPED`，原因明确为当前输入域外；
- 其余 BiasAdd-Conv 用例未因本次 skip 产生新的失败；
- C-002 完成后的 80 项相关 UT 中：79 项通过、1 项跳过（本历史 offset 用例）、0 项失败；
- `p0TensorDescFieldsMustBePreserved` 已改为无 offset 的当前输入域图，继续验证 x/filter/bias input2 和 Conv 输出 TensorDesc；该用例通过。

该测试的具体调整为：删除其自身的 `offsetDesc`、`offset_w` Const 和 input3 连边，删除目标 Conv input3 描述断言；保留 x、filter、bias input2 和 Conv output 的 TensorDesc 断言。共享构图辅助函数未删除。

关闭条件中“无 offset UT 不受影响”和“当前 T/C/R/P 验收集合没有减少”已满足。当前相关 UT 结果为 79 项通过、1 项跳过，未有失败。

状态：`C-002 已完成`。

## 7. C-003 执行记录：R bias/shape 端口和唯一候选

### 7.1 旧代码对照

| 检查项 | 旧 `.cc` 行为 | 当前新实现行为 | 结论 |
|---|---|---|---|
| bias 端口 | R 路径从 Add 的 input1 找到 Reshape，再从 Reshape 的数据输入（input0）取得 bias 候选，见 `GetWeightNode` 163–218 | `AnalyzeBias` 将 Reshape input0 固定作为 bias 来源，见 520–528、557–599 | 一致 |
| shape 端口 | 旧 Reshape 原型要求 input0=x、input1=shape；旧候选扫描包含两个实际输入，但没有把 shape 单独连接到目标 bias | Pattern 和 `BuildPlan` 固定要求 Reshape input1 存在并作为 shape 边界输入，见 499–517、777–780 | 一致 |
| Const/Const-backed shape | 旧 helper 会把 Const 或父图 Const-backed Data 计入可解析候选；与 bias 同时存在时，候选/weight 数量不再唯一，旧公共检查在 248–250 拒绝 | 新实现直接拒绝 Const 或父图 Const-backed Data shape，见 532–541 | 对已验证图的融合结论一致；没有新增已证实的行为差异 |
| 非 Const-backed shape | 旧 helper 不把普通 Data（无 Const 父）或其他非 Const 来源计为 bias 候选；只要 bias 是唯一可解析候选，旧公共路径可继续 | 新实现不把 shape 来源赋给 bias；要求 shape 描述为 int32/int64 且不可读取为 Const，见 543–554 | 一致 |
| bias 来源 | 旧 R 路径最终要求唯一可解析 weight，且 bias shape rank1、dtype fp16/fp32；见 217–257 | 新实现只从 Reshape input0 读取 Const/Const-backed Data，并要求可读、rank1、fp16/fp32，见 575–599 | 一致 |

### 7.2 最小图差异检查

已对以下最小来源组合进行行为对照：

1. `bias=Const, shape=Data（非 Const-backed）`：进入 R 正例；
2. `bias=Const, shape=Const`：不融合；
3. `bias=Const-backed Data, shape=Const-backed Data`：不融合；
4. `bias=Data（不可解析）, shape=Const`：不融合；旧代码可能将 shape 作为唯一候选继续检查，但该 shape 不满足 bias 形状时仍不融合；新实现直接拒绝，最终融合结论相同；
5. shape 来自普通 Data 或其他非 Const 来源：不被当作 bias 候选，且没有发现新实现把 shape 误连到 Conv input2 的路径。

当前 UT 中相关组合也已通过既有用例验证，包括：

- `p0RModeDirectConstBiasDataShapeMustFuse`；
- `p0RModeConstBiasVariableShapeMustFuse`；
- `p0Conv3dAddReshapeBothConstMustNotFuse`；
- `p0RParentConstSourceCombinationsMustNotFuse`；
- `p0RShapeInputMissingMustNotFuse`。

### 7.3 处置结论

- 未发现旧代码明确融合而新代码拒绝的 R bias/shape 图；
- 未发现新代码把 shape 误当作 bias 的图；
- 未发现新代码接受旧代码应拒绝的第二个可解析候选；
- 未新增候选拒绝条件；
- 仅因旧 helper 是候选遍历而新代码是固定端口读取，不构成功能差异。

本项不修改生产代码或 UT，按“不存在已证实功能差异时不修改代码”关闭。

状态：`C-003 已完成，无代码修改`。

## 8. C-004 执行记录：R single

### 8.1 最小输入图和旧行为

本项只核对以下最小图，不扩大到 Reshape 为图输出或存在其他消费者的场景：

```text
x ───────► Conv3D ───────► Add ───────► 下游/图输出
filter ──► Conv3D           ▲
bias ────► Reshape ─────────┘
shape ───► Reshape
```

其中 Reshape 的 output0 只有 Add 一个直接数据消费者，且 Reshape output0 不是图输出。

旧 `.cc` 在 R 路径从 Add 的 Reshape 数据输入取得 bias 候选，完成 shape、weight 数量和 bias 形状/类型检查后，在 Fusion 中把 bias 连接到原 Conv 的逻辑 input2，并删除 Add，见 `GetWeightNode` 191–257、`Fusion` 324–384。旧代码没有单独命名 single Pattern，也没有显式删除 Reshape；但在本最小图中 Reshape 没有其他外部数据消费者，因此删除 Add 后 Reshape 只剩无用内部节点，不产生可观察的额外输出。

旧代码对该最小图的外部结果：融合；Conv 接收 bias，Add 不再存在；原 Reshape 不再参与任何外部数据路径。

### 8.2 当前实现核对

| 检查项 | 当前实现证据 | 结论 |
|---|---|---|
| single Pattern 输出数量 | `MakeReshapePattern(false)` 在 500–503 只把 `Add.output` 放入 Pattern 输出；只有 `exposeReshape=true` 才追加 Reshape.output | 通过，single 只有一个输出 |
| single 的消费者选择 | `BuildPlan` 在 766–783 读取 Reshape 直接数据消费者；single 要求消费者数量恰为 1，且 Reshape 不是图输出 | 通过，只有 Add 一个直接消费者才进入 single |
| bias 目标端口 | `BuildPlan` 在 750–752 固定 Reshape input0 为 `plan.bias`；Replacement 在 945–948 将其连接到 target Conv input2 | 通过，bias 连接 Conv 逻辑 input2 |
| Replacement 输出数量和顺序 | Replacement 在 968–971 先输出 target Conv；只有 `plan.exposeReshape` 时才追加 target Reshape | 通过，single 只有 Conv 输出 |
| 其他 Reshape 消费者保护 | single 在存在额外直接消费者或 Reshape 图输出时被拒绝，不能用 single 删除这些外部路径；此类图由 double 变体处理 | 通过，未发现误删其他外部消费者 |

### 8.3 目标外部结构

single 融合后的可观察结构为：

```text
x ───────► Conv3D(with bias) ───────► 原 Add 下游/图输出
filter ──► Conv3D
bias ────► Conv3D.input2
shape 和 Reshape 不再出现在该替换子图的外部输出中
```

这与旧代码在最小图上的外部行为一致。新实现直接不构造无用 Reshape，是替换子图内部节点生命周期和清理方式的差异，不改变边界输入、边界输出或最终可观察数据路径。

### 8.4 已有 UT 证据

以下现有用例均覆盖 single 成功路径并检查 Add 消失、Conv3D 保留或 bias input2：

- `p0RModeDirectConstBiasDataShapeMustFuse`（3166–3197）；
- `p0RModeConstBiasVariableShapeMustFuse`（3204–3237）；
- `p0RModeDynamicShapeDescMustFuse`（3243–3267）；
- `p0RModeMissingReshapeOutputDescMustFuse`（3271–3295）。

C-002 完成后的相关 UT 结果仍为 79 项通过、1 项跳过、0 项失败；本项没有生产代码或 UT 修改，因此不重复运行构建，仅保留该验证结果作为当前基线。

### 8.5 处置结论

- single Pattern 确实只有一个输出；
- single Replacement 确实只有 target Conv 输出；
- bias 确实连接 target Conv input2；
- single 对额外 Reshape 消费者和 Reshape 图输出不匹配，不会误删除这些外部路径；
- 旧代码与当前实现只在无用 Reshape 的清理方式、节点对象和新框架 API 上不同，未发现外部可观察功能差异。

状态：`C-004 已完成，无代码修改`。

## 9. C-005 执行记录：R double

### 9.1 最小输入图和旧行为

本项核对两种 double 拓扑：

```text
情况 A：Reshape 还有其他消费者

x ───────► Conv3D ───────► Add ───────► 下游/图输出
filter ──► Conv3D           ▲
bias ────► Reshape ─────────┘
shape ───► Reshape ────────► 其他消费者

情况 B：Reshape 是图输出

x ───────► Conv3D ───────► Add ───────► 下游/图输出
filter ──► Conv3D           ▲
bias ────► Reshape ─────────┘
shape ───► Reshape ────────► 图输出
```

旧 `.cc` 的 R 路径只把 Add 作为融合 Tail：`GetWeightNode` 从 Add 的 Reshape 数据输入取得 bias，`Fusion` 将 bias 接到 Conv input2，并删除 Add，见 `GetWeightNode` 191–257、`Fusion` 324–384。旧代码没有“Reshape 有其他消费者”或“Reshape 是图输出”的专门拒绝分支，也没有删除 Reshape 的操作。因此，按旧代码的外部操作，Add 路径被 Conv 接替，Reshape 的其他数据路径和图输出仍应保留；这两类拓扑不是旧代码明确拒绝的场景。

旧仓已有的普通 BiasAdd 多消费者 UT（`biasadd_conv_fusion_test_v100_1`，约 90–107）也表明旧融合不会因为 Tail 具有多个下游而把所有外部路径删除。该 UT 不能单独证明 R double 的全部边界，但与旧 `.cc` 只删除 Add、未删除 Reshape 的控制流相符。

### 9.2 当前 Pattern 与 Replacement 核对

| 检查项 | 当前实现证据 | 结论 |
|---|---|---|
| double Pattern 输出 | `MakeReshapePattern(true)` 在 500–503 先输出 Add.output，再追加 Reshape.output | 通过，输出为 `[Add.output, Reshape.output]` |
| double 选择条件 | `BuildPlan` 在 766–783 检查 Reshape 直接消费者和图输出；有额外消费者或 Reshape 图输出时允许 double；无图输出时要求至少两个直接消费者 | 通过，single 不会吞掉旁路 |
| Replacement 输出 | Replacement 在 968–971 先输出 targetConv，再追加 targetReshape | 通过，输出为 `[targetConv.output, targetReshape.output]` |
| targetReshape 输入 | Replacement 在 955–965 将 boundary bias 连接 targetReshape input0，将 boundary shape 连接 targetReshape input1，并复制 Reshape 描述 | 通过，bias 和 shape 同时保留 |
| Add 路径 | targetConv 连接原 Conv 的 x/filter 和 bias input2；Replacement 的第一个输出承接原 Add 输出边界 | 通过，Add 路径由带 bias Conv 接替 |
| Reshape 旁路/图输出 | double 的第二个输出是 targetReshape，且使用同一 bias/shape boundary；匹配输出边界由该第二个输出承接 | 通过，旁路消费者和 Reshape 图输出均保持 |

### 9.3 目标外部结构

融合后，外部可观察结构为：

```text
x ───────► targetConv(with bias) ───────► 原 Add 下游/图输出
filter ──► targetConv
bias ────► targetConv.input2

bias ────► targetReshape ───────► 原 Reshape 旁路消费者/图输出
shape ───► targetReshape
```

其中 Add 被移除；原 Reshape 的旁路数据路径不被删除，而由等价的 targetReshape 输出承接。对于 Reshape 本身是图输出的情况，第二个替换输出维持该图输出；对于存在其他消费者的情况，第二个替换输出维持这些消费者的输入来源。

### 9.4 已有 UT 证据

`p0RModeReshapeMultiConsumerMustFuse`（2538–2625）构造了 Reshape→Add 之外还有 Identity 消费者的图，执行后断言：

- Add 已删除；
- Conv3D 保留；
- Reshape 保留；
- Identity 的输入来源仍为 Reshape；
- bias 和 shape 的其他消费者来源保持为 Const/Data。

这覆盖了 double 的多消费者旁路。当前测试文件暂未提供 R 中“Reshape 同时为图输出”的专门用例；但当前 Pattern 输出和 Replacement 输出顺序、`BuildPlan` 的 `reshapeIsExternalOutput` 分支均已直接核对，未发现该拓扑会被误归入 single 或丢失第二个输出。按照本轮规则，缺少专门 UT 不单独创造新的拒绝条件，也不据此修改生产代码。

### 9.5 处置结论

- double Pattern 输出确实为 `[Add.output, Reshape.output]`；
- double Replacement 输出确实为 `[targetConv.output, targetReshape.output]`；
- targetReshape 同时连接 bias 和 shape；
- Reshape 额外消费者和图输出路径均通过第二个替换输出保持；
- 旧代码没有明确拒绝这两类拓扑，且只删除 Add、不删除 Reshape；当前实现的外部结构未发现与旧代码明确支持范围冲突。

本项只存在新框架 Pattern/Replacement 表达方式与旧节点处理方式的差异，没有已证实的功能差异，不修改生产代码或 UT。

状态：`C-005 已完成，无代码修改`。

## 10. C-006 执行记录：普通 T/C/P/R 回归

### 10.1 回归范围

本项只验证 offset_w 移除后仍在当前输入域内的旧路径，不把历史 offset 图作为正例，也不重新引入 offset input3：

| 路径 | 当前域最小行为 | 旧 `.cc` 依据 |
|---|---|---|
| T | Variable + BiasAdd 融合；Variable + Add 不融合 | `GetWeightNode` 163–185 明确拒绝训练态 Add；Variable 作为 bias 接入 |
| C | Const 或 Const-backed bias 按已有 weight/shape 条件融合 | `GetWeightNode` 187–257 的 weight 数量、shape 和候选检查 |
| P | FixPipe、非 Conv3D、直接 Data 且无父图 Const 映射时融合；非 FixPipe、Conv3D 或不满足 Data 条件时不融合 | `GetWeightNode` 192–245 的 `casePlaceholderFusion` 分支 |
| R | Conv3D + Add + Reshape，Reshape 数据输入作为 bias、shape 输入保留 | `GetWeightNode` 191–226 及公共候选检查 |
| 拓扑 | Conv 只能有一个直接消费者；已有 bias、缺少必要输入时拒绝；Tail 多消费者可保持 | `CheckParam` 264–285；旧 Pattern 57–70 和 Fusion 329–384 |

### 10.2 当前代码路径核对

当前 `Patterns()` 只保留 6 个普通 Pattern（3 种 Conv × Add/BiasAdd）和 2 个 R Pattern（single/double），见 890–901；普通路径不再声明 offset_w。`BuildPlan` 仍固定要求 Conv input0/input1、Tail 的 Conv 输入顺序、无已有 Conv bias，以及 Conv→Tail 的单一直接数据边，见 687–718。Replacement 仍将 bias 连接 target Conv input2，并由第一个输出承接 Tail 外部路径，见 944–973。

### 10.3 路径结果与目标结构

| 场景 | 代表性当前 UT | 结果 | 目标/拒绝结构核对 |
|---|---|---|---|
| T：Variable + BiasAdd | `conv2dBiasAddVariableSuccess`、`p0VariableSupportedConvTypesFuse` | 融合 | Variable bias → Conv input2，Tail 删除 |
| T 反例：Variable + Add | `conv2dAddVariableFail` | 不融合 | 原图保持，Add 不删除 |
| C：Const bias | `conv2dBiasAddConstSuccess`、`conv2dAddConstSuccess`、`depthwiseConv2dBiasAddConstSuccess`、`conv3dBiasAddConstSuccess` | 融合 | Const bias → Conv input2，Tail 删除 |
| C：Const-backed Data bias | `p0ParentConstDataRankOneMustFuseAsConst` | 融合 | 父图 Const 映射 Data 进入 C，不降级为 P |
| P：FixPipe Data | `conv2dBiasAddDataFixpipeSuccess`、`p0FixpipeAddDataMustFuse`、`p0DataNonConstParentMustFuseAsPlaceholder` | 融合 | Data bias → Conv input2，Tail 删除；无 offset input3 |
| P 反例：非 FixPipe/Conv3D/动态或非一维 Data | `conv2dBiasAddDataNoFixpipeFail`、`p0Conv3dDirectDataMustNotFuse`、`p0DirectDataRankOrDynamicMustNotFuse` | 不融合 | 原图保持 |
| R：Conv3D + Add + Reshape | `p0RModeDirectConstBiasDataShapeMustFuse`、`p0RModeReshapeMultiConsumerMustFuse` | 融合 | R single/double 分别保持 Conv 输出和 Reshape 旁路 |
| 固定 Tail 输入顺序反例 | `p0TailInputOrderBiasAddConstMustNotFuse`、`p0TailInputOrderAddConstMustNotFuse`、`p0VariableTailInputOrderMustNotFuse`、`p0RModeReshapeTailInputOrderMustNotFuse` | 不融合 | 原图保持 |
| Conv 已有 bias | `conv2dWithBiasFail` | 不融合 | 原图保持，已有 Conv bias 不被覆盖 |
| Conv 多消费者 | `conv2dMultiConsumersFail` | 不融合 | 原图保持 |
| 缺少必要输入 | `p0ConvMissingFilterMustNotFuse`、`p0TailMissingInputMustNotFuse`、`p0RShapeInputMissingMustNotFuse` | 不融合 | 原图保持 |
| Tail 多消费者 | `conv2dBiasAddMultiConsumersSuccess` | 融合 | Tail 的多个外部下游由 target Conv 承接 |

### 10.4 定向验证结果

使用已构建的 `nn_op_graph_ut`，运行：

```text
--gtest_filter=BiasaddConvFusionPassTest.*
```

结果：

- 76 项测试运行；
- 75 项通过；
- 1 项跳过：`conv2dWithOffsetWBiasAddSuccess`，明确标记为当前输入域外历史 offset_w 图；
- 0 项失败。

本次没有修改生产代码或 UT，因此不需要因 C-006 重新构建；`git diff --check` 通过。

### 10.5 关闭条件核对

- T/C/P/R 当前输入域路径的代表性融合与拒绝结果均通过；
- 成功路径均保持 bias → Conv input2、Tail 删除和外部下游转接；R double 的旁路规则已在 C-005 验证；
- 拒绝路径的现有 UT 保持原图，未见部分修改；
- offset_w 删除后普通 bias、R、T/C/P 代码路径未被额外改动，也未出现新的输入域内拒绝；
- 唯一跳过项是已批准的输入域外 offset_w 历史测试，不属于当前验收集合；
- 本项引用的行为均可回溯到旧 `.cc` 的 Pattern、`CheckParam`、`GetWeightNode`、Fusion 分支或已批准的无 offset 输入域事实。

状态：`C-006 已完成，回归通过，无代码修改`。
