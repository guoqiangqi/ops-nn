# BiasAdd-Conv 融合 Pass 软件设计（SD）

## 1. 文档信息

| 项目 | 内容 |
|---|---|
| 状态 | **评审候选冻结（SD v1.3）** |
| 需求基线 | biasadd_conv_fusion_behavior_contract.md，v2.7 Candidate，待审定 |
| 可行性基线 | biasadd_conv_fusion_framework_feasibility.md，2026-07-25 增量复核版，结论 Go（框架可行；当前实现待验收） |
| 问题处置基线 | biasadd_conv_fusion_third_party_issue_disposition.md，v1.0 Frozen；第二次审阅最小处置表 v1.0 |
| 候选冻结日期 | 2026-07-27 |

本文档只规定如何把冻结的 T/C/R/P 行为落到 PatternFusionPass 的三个职责中，不改变冻结需求。该规则只处理静态图；运行时才可确定的动态拓扑或 shape 不进入融合白名单。

### 1.1 v1.3 修订范围

本版只落实第二次审阅问题最小处置表中已经冻结的结论，不重新打开 v1.2 已处理内容：

1. 融合开关明确由外部调度负责，不作为 Pass 的输入图判定；
2. R 以完整静态的 `Reshape.output0` 描述确认输出元素数和 Add 通道语义，不读取 shape Data 的运行时 payload；
3. T/C/P 不新增 dtype 白名单或“所有 dtype 必须相同”规则；R 保留 fp16/fp32 bias 边界；
4. 当前 TensorDesc 只按五项可观察字段处理，不增加 `OriginDataType`；target output 和 input2 描述来源确定；
5. 固定 Conv2D/DepthwiseConv2D/Conv3D 的语义 data_format、通道轴和 IR 默认值，HWCN 只作为历史 OriginFormat 证据；
6. 补充控制边目标映射、`matmul_has_bias` 命名和旧证据版本锚点，不改变业务白名单。

七类逻辑 Pattern、T/C/R/P 分类、固定 Tail 输入顺序、R shape 来源、目标端口、图输出/旁路边界均不扩大。

## 2. 总体决定

基础接入保留：PatternFusionPass 继承、当前目录、注册方式、kCompatibleInherited 阶段、CMake 自动收集、相邻 Pass 独立共存、CompliantNodeBuilder 构造旧类型 Conv 和 Reshape，以及已验证的 FixPipe 查询和父图 Const 读取能力。

当前实现的 Pattern 变体、候选分析、语义端口映射、属性/描述保持和 Replacement 属于 P0 差异，主要路径重写；不改相邻 Pass、CMake 或其他规则。

七类逻辑 Pattern 为：

| 逻辑类 | Conv | Tail/中间节点 |
|---|---|---|
| 1 | Conv2D | Add + Bias |
| 2 | Conv2D | BiasAdd + Bias |
| 3 | DepthwiseConv2D | Add + Bias |
| 4 | DepthwiseConv2D | BiasAdd + Bias |
| 5 | Conv3D | Add + Bias |
| 6 | Conv3D | BiasAdd + Bias |
| 7 | Conv3D | Add + Reshape + Bias |

当前输入域不包含 `offset_w`。普通六类各生成一个 Pattern；R 因旁路需要单/双输出两个边界变体，
共预计 8 个具体 Pattern。使用循环生成普通六类和 R 输出变体，不生成交换 Tail 输入顺序的 Pattern。
候选 Conv 的 bias input2 必须保持为空，不能把其他输入压缩到 input2。本条是输入域说明，不新增
“检测到 `offset_w` 就拒绝”的业务分支。

P 模式必须单独分类、单独判断。C 只处理 Const 或父图 Const 映射 Data；P 只处理能够确认不是父图 Const 映射的
直接 Data、FixPipe、2D/DW、一维静态 shape。父图映射为 Const 但 Tensor 读取失败时拒绝，不能降级为 P。
P 逻辑不散落到 C 或 Replacement。未来收紧 Data 来源时只改 P 分类、其 UT 和需求版本。

### 2.1 可行性核验结论

本设计不是只依据接口名称推测，已与仓库和隔离实验对照：

- norm/add_layer_norm 的生产 Pattern 使用多个布尔变体表达输入顺序和输出边界；这支撑普通族和 R 单/双输出变体；
- quant_batch_matmul_v4_to_v3 的生产实现按实际节点类型和 input index 映射边界输入；这支撑本规则按语义端口映射 x、filter、bias 和 R shape；
- 当前安装环境真实 IR 表明三种旧 Conv 没有直接 ES API，必须使用 CompliantNodeBuilder；Conv2D/Conv3D 与 DepthwiseConv2D 的 groups 声明不同；
- F-01 已验证父图 Const 映射 Data 的常量读取边界；F-05 已验证 InferShape 后恢复高维 bias [C] 的框架机制，
  不证明多个非1维或 payload 不一致场景可以融合；F-06 已验证 R 双输出边界和旁路；F-07 已验证目标分支已知
  Conv 属性及完整 TensorDesc 保持，不证明任意未来未知语义属性都可忽略；
- 因此本 SD 的主要风险属于实现和 UT 验收风险，不是 PatternFusionPass 表达能力阻塞。

## 3. 三个职责和统一数据流

| 入口 | 固定职责 |
|---|---|
| Patterns | 表达封闭候选拓扑、固定端口、R 的两个必选输入和输出边界，并声明语义捕获 |
| MeetRequirements | 做公共检查、T/C/R/P 分类和安全验证，生成只读 FusionPlan；所有正常拒绝在此返回 false |
| Replacement | 只按有效 FusionPlan 构造目标图；不首次发现正常拒绝，不按边界数组下标猜语义 |

FusionPlan 至少携带模式、实际节点/端口、Conv 类型、R 输出变体、来源节点、完整属性/描述、bias Tensor、
原 bias/Reshape 输出逻辑 shape、Conv 输出逻辑 shape、通道轴、Cout、Tail 语义验证结果、规范化 shape、payload
一致性结果和外部输出映射。Meet 和 Replacement 可调用同一无副作用分析函数，不用 Pass 成员缓存计划。

~~~mermaid
flowchart LR
  Pattern --> Match --> Meet --> Classify
  Classify --> T
  Classify --> C
  Classify --> R
  Classify --> P
  T --> Plan
  C --> Plan
  R --> Plan
  P --> Plan
  Plan --> Replacement --> Target
~~~

## 4. Pattern 端口

普通族固定为：

~~~text
Conv.input[0] = x
Conv.input[1] = filter
Conv.input[2] = 空 bias
Tail.input[0] = Conv.output[0]
Tail.input[1] = bias 候选
Tail.output[0] = 外部输出
~~~

Conv 类型是 Conv2D、DepthwiseConv2D、Conv3D；Tail 类型是 Add、BiasAdd。所有来源都作为边界输入，来源类型在 Meet 判断。

真实 IR 必须按类型建模：

| Conv | 必选输入 | 可选输入 | 关键属性 |
|---|---|---|---|
| Conv2D | x、filter | bias | strides、pads、dilations、groups、data_format、offset_x |
| DepthwiseConv2D | x、filter | bias | strides、pads、dilations、data_format、offset_x；无 groups |
| Conv3D | x、filter | bias | strides、pads、dilations、groups、data_format、offset_x |

R 固定为：

~~~text
Conv3D.input[0] = x
Conv3D.input[1] = filter
Conv3D.input[2] = 空 bias
Conv3D.output[0] -> Add.input[0]
Reshape.input[0] = biasData
Reshape.input[1] = reshapeShape
Reshape.output[0] -> Add.input[1]
Add.output[0] = 第一边界输出
~~~

R 的两个变体都必须包含 Reshape 的两个必选输入：input0 为 bias 数据，input1 为 shape Tensor。
Reshape 的全部上游中必须恰有一个可解析的 bias weight 候选，shape 输入不得形成第二个候选。
单输出变体只暴露 Add 输出，要求 Reshape 没有其他数据消费者；双输出变体按 Add、Reshape 顺序
暴露两个输出，保留旁路。两个变体均可能匹配时由 Meet 按消费者数量和变体标记选择正确者。

建议循环：

~~~text
for convType in {Conv2D, DepthwiseConv2D, Conv3D}:
  for tailType in {Add, BiasAdd}:
    create ordinary pattern
for exposeReshapeOutput in {false, true}:
  create R pattern
~~~

## 5. MeetRequirements

### 5.1 公共检查

任意失败均返回 false，且不修改主图：

融合开关由外部调度层负责：开关关闭时调度层不调用本 Pass；本 Pass 不新增或读取另一套业务开关，也不在
MeetRequirements 中把开关关闭作为输入图拒绝原因。以下检查从候选图本身开始：

1. 取得 Conv、Tail，R 额外取得 Reshape 和 Pattern 变体；
2. 检查节点类型与 Pattern 族一致；
3. Tail 恰好有两个有效数据输入，input0 直接来自 Conv，input1 是 bias 候选；
4. Conv 必需输入和描述完整，逻辑 bias input2 未连接；
5. 当前输入域不包含 `offset_w`，不为其生成 Pattern 或 FusionPlan 分支；
6. Conv.output0 只有当前 Tail 一个直接数据消费者；Tail 可多消费者或为图输出，但只有在所有下游边和图输出能够安全迁移时才允许融合；
7. 固定输入顺序，交换顺序拒绝；
8. Conv.output0、Tail.input0 和 Tail.output0 的 shape、dtype、format、origin 信息必须完整；原 Tail 输出语义是否与
   目标 Conv 等价由第5.2.1节验证，不能只比较同一条 Conv→Tail 输入边的描述；
9. 平台信息必须成功获取；P 模式还必须确认 FixPipe 能力，T/C/R 不要求支持 FixPipe；目标所需 shape、dtype、format、属性和 Const 数据也必须可安全读取；
10. 被删除或重建节点的控制边必须能够由已验证机制完整迁移；不能证明时拒绝该候选，不得把所有控制边图静默当作正例；
11. 再进入 T/C/R/P 分类。

所有可预期拒绝必须在 Replacement 前发生，不能用空 Replacement 表示正常不融合。

### 5.2 排他分类顺序

1. 匹配 R 族时执行 R 专用判断，不进入 C/P；
2. 普通 Tail bias 直接来自 Variable 时执行 T；
3. 直接 Const，或消费节点输入可读取到父图 Const Tensor 的 Data，执行 C；
4. 直接 Data 且已确认没有父图映射或父图映射节点不是 Const、不能解析为常量时执行独立 P；
5. 其他来源或多重分类拒绝。

Data 能读取父图 Const 时必须归 C，不因 FixPipe 支持归 P。

### 5.2.1 Tail 语义等价分析

分类完成后、生成 FusionPlan 前，统一执行只读的 Tail 语义分析。该分析不能留到 Replacement。

公共步骤：

1. 从 Conv 的语义 `data_format`、逻辑/origin shape 和描述唯一确定输出通道轴和 Cout；Conv2D/DepthwiseConv2D 的
   `NCHW`/`NHWC` 通道轴为 1/3，属性缺失时使用 IR 默认 `NHWC`；Conv3D 的 `NCDHW`/`NDHWC` 通道轴为 1/4，
   属性缺失时使用 IR 默认 `NDHWC`；BiasAdd 缺失属性时使用 IR 默认 `NHWC`；HWCN 只作为历史 OriginFormat 证据，
   不能单独决定 Conv 的语义通道轴；信息冲突或不支持时拒绝；
2. 检查原 Tail 输入/输出在 shape、dtype 和 format 上是合法、完整的静态图；
3. 检查目标 Conv 能合法接受数值等价的一维 `[Cout]` bias；
4. 保留原 bias dtype，目标 Conv IR 必须接受该 bias，且目标 Conv 输出 dtype 必须与原 Tail 输出 dtype 一致；T/C/P
   不新增 dtype 白名单，也不要求所有输入 dtype 相同，不要求实现者提供无法执行的逐内核舍入证明；IR 不接受或输出描述
   不能确认时拒绝。

Tail 为 BiasAdd 时：bias 必须是算子规格要求的合法一维 `[C]`；读取其明确的通道/data-format 语义，确认该通道轴
与 Conv 输出通道轴一致且 `C == Cout`。

Tail 为 Add 时：

1. 取得 Add 实际 bias 输入逻辑 shape `A`；C/P 为 Tail.input1，R 为 Reshape.output0；
2. 按目标分支 Add 的实际右对齐广播规则把 `A` 与 Conv 输出逻辑 shape `O` 对齐；
3. 广播输出必须恰好为 `O`；除通道轴外的有效 bias 维度必须全为1，通道轴有效维度必须等于 Cout；
4. Cout=1 的标量广播只有在原 Add 与目标 `[1]` bias 都合法时允许；
5. 不能仅比较 `A` 的某一维与 Cout，不能从 Tail 的交换性推导新的 Pattern。

分析结果写入 FusionPlan，包括 `O`、`A`、通道轴、Cout、对齐后的有效 bias 维度及证明结论。任一信息无法确认时
MeetRequirements 返回 false。

### 5.3 T：Variable

必须是 bias 直接来自 Variable 且 Tail 为 BiasAdd；Add + Variable 一律拒绝。Variable 描述必须完整，并能证明目标
Conv 合法接受 bias。T 不套用 Const 的 rank 规范化、payload、dtype 白名单和负数 shape 规则，但仍必须执行
第5.2.1节的 BiasAdd 通道/Cout 语义等价检查；只做不改变数值和 shape 语义的目标描述适配。

### 5.4 C：Const

来源只能是直接 Const 或父图 Const 映射 Data，且必须取得恰好一个完整、非空 Tensor 及完整描述。

- rank1 必须是静态正的 [C]；
- rank 非1时所有维度为正、值为1的维度至少四个，并且只能全1或恰好一个非1维；全1时 C=1，恰好一个非1维时该维度为 C；多个非1维拒绝；
- 使用溢出安全的方式计算逻辑元素数，必须恰好等于 C；规范化为 [C] 后元素和值的顺序一一对应；
- 根据 dtype 计算期望 payload 字节数，并与实际完整 payload 严格一致；dtype 大小无法可靠确定、payload 为空、截断或多余均拒绝；
- C 必须为正，且第5.2.1节必须证明原 Tail 语义等价于目标 Conv 的 [Cout] bias；
- 不增加冻结契约没有的 dtype 白名单。

规范化只写入新 Conv input2 描述，不改共享 Const/Data 源。

### 5.5 R：Conv3D + Add + Reshape

只接受 Conv3D -> Add，Add.input1 直接为 Reshape 输出；Reshape 必须同时存在两个输入，
其中 input0 为 bias 数据，input1 为 shape Tensor。全部上游中必须恰有一个输入能解析为
Const/父图 Const 映射 Data bias weight，shape 输入不能形成第二个 bias weight 候选。

必须检查：

- bias 恰好一个、完整、非空、静态正的一维 shape `[C]`、dtype fp16/fp32，且 payload 与 dtype/逻辑元素数完整一致；包含未知或其他负数维度时拒绝；
- shape 输入必须存在；其来源不因本条额外限定为 Data，但不能被旧权重解析识别为第二个 bias 候选；
- Reshape.output0 的 shape 和 origin shape 必须完整、静态且不含未知维度；其逻辑元素数必须等于 bias 的 C；
- Reshape.output0 的逻辑 shape 必须由第5.2.1节证明 Add 只沿 Conv3D 输出通道轴广播；
- 不要求读取 shape Data 的运行时 payload；如果运行时 shape 可能改变上述静态输出语义，或输出描述不具权威性，则拒绝；
- Reshape 消费者数量与 Pattern 输出变体一致；
- Conv、Add、Reshape 的必要描述和属性完整；
- 以下四种 `Const`/`Const-backed` 来源组合均拒绝：直接 Const bias + 直接 Const shape、直接 Const bias + 父图 Const 映射 Data shape、父图 Const 映射 Data bias + 直接 Const shape、父图 Const 映射 Data bias + 父图 Const 映射 Data shape；
- 不使用普通 C 的高维规范化。

### 5.6 P：FixPipe Data Placeholder

仅当 bias 直接来自 Data、能够确认该 Data 没有父图映射或父图映射节点不是 Const、且不能解析为常量时才进入。
若父图映射节点是 Const，即使常量 Tensor 读取失败也必须拒绝，不能降级为 P。P 必须同时满足 FixPipe 能力
`Intrinsic_fix_pipe_l0c2out` 存在、Conv 是 Conv2D 或 DepthwiseConv2D、Data shape 是无负数的一维静态 [C]，
且第5.2.1节证明原 Tail 通道语义与目标 Conv bias 等价。Conv3D、非 FixPipe、未知平台、rank 不为1、含 -1/-2
或其他负数、来源不确定均拒绝。P 不调用 C 的 payload 和高维规范化分支，但必须执行公共的 Cout/通道轴语义检查。

### 5.7 P 模式未来收紧的变更隔离

当前 P 模式的行为冻结为：直接 Data、非父图 Const 映射、FixPipe、Conv2D/DepthwiseConv2D、一维静态 shape 且没有负数时，满足其他公共条件即可融合。

如果未来要求收紧 Data 来源（例如改为“Data 必须有父图 Const 输入”），必须遵守以下边界：

1. 先提升冻结需求版本，明确新的 P 正例和反例；
2. 代码逻辑只修改 P 的来源分类/判定，不修改 C、T、R、Pattern 拓扑或 Replacement 的目标结构；
3. 只调整 P 相关 UT 及 C/P 分类边界 UT；C、T、R 的既有 UT 必须保持不变并继续通过；
4. SD 只需更新版本、P 模式条款和追溯记录，不重写其他模式的设计；
5. 新增或删除 P 正例后，必须保留一个 C 模式父图 Const 映射 Data 回归用例，防止收紧 P 时误伤 C；
6. 若实现 diff 触及 C/T/R、Pattern 端口、Replacement 或公共目标图逻辑，视为超出局部变更范围，必须暂停并重新评估，而不能继续作为 P 模式小改动合入。

## 6. Replacement

### 6.1 统一目标

~~~text
targetConv.input[0] = 原 Conv.x
targetConv.input[1] = 原 Conv.filter
targetConv.input[2] = FusionPlan.bias
targetConv.matmul_has_bias = true
~~~

Tail 从计算路径删除，框架按 Pattern 边界重连全部下游和图输出；只有能够证明迁移完整、无重复、无悬空时才允许融合。

R 双输出时另外构造等价 Reshape，使用原 biasData 和 shape，按 Conv 输出、Reshape 输出顺序返回。R 单输出只返回 Conv；Reshape 没有外部旁路时不改变外部语义，也不要求本 Pass 主动删除该死节点，后续清理可处理。无法安全保持 R 旁路或图输出时拒绝融合。

控制边映射必须在 MeetRequirements 中可证明：target Conv 承接原 Conv 和被删除 Tail 的全部外部控制依赖；R 中仍保留的等价 Reshape 承接原 Reshape 的对外控制依赖。产生重复边、自环、悬空边或无法唯一映射时返回 false，Replacement 不首次作出该拒绝决定。

### 6.2 语义端口映射

| 语义 | 原节点/端口 | 目标 |
|---|---|---|
| x | Conv input0 | Conv input0 |
| filter | Conv input1 | Conv input1 |
| bias（T/C/P） | Tail input1 实际来源 | Conv input2 |
| bias（R） | Reshape input0 实际来源 | Conv input2 |
| shape（R） | Reshape input1 | 等价 Reshape input1 |

每条映射必须验证实际节点和输出端口唯一；R 的 Conv bias 是 Reshape 前 Tensor，不是 Reshape 输出。
R 的等价 Reshape 必须同时接回 input0 bias 数据和 input1 shape Tensor。Replacement 建立边界输入时，
必须从每个 SubgraphInput 的实际匹配节点类型和 input index 反查 x、filter、bias、shape；不能假定
第 0/1/2/最后一个边界输入具有固定语义。

### 6.3 属性

目标 Conv 按当前目标分支真实 IR 构造，不给 DepthwiseConv2D 写 groups。当前封闭语义属性清单为：

| Conv 类型 | 标准语义属性 |
|---|---|
| Conv2D | strides、pads、dilations、groups、data_format、offset_x |
| DepthwiseConv2D | strides、pads、dilations、data_format、offset_x |
| Conv3D | strides、pads、dilations、groups、data_format、offset_x |

处理规则：

1. 当前 IR 规定的必选属性必须按原值、原类型复制；读取失败或类型错误在 Meet 拒绝。
2. 当前 IR 规定有默认值的属性，源节点存在时按原值复制，源节点不存在时使用同一 IR 默认值，不能另造不同默认值。
3. 存在的 `_op_impl_mode_enum`、padding、auto_pad 作为已确认兼容属性按原值复制，不用来改写 pads。
4. C04、split_w、inner batch、conv1d W 切分、load2d、DMA、strideh_opti 可能依赖 TensorDesc、标准属性、平台和后续 tiling；这些已确认语义必须随对应输入和描述完整保持。
5. 已确认只属于框架调试、命名或其他非语义元数据的属性不要求复制，也不因其存在拒绝融合。
6. 若仓库、IR 版本或框架可见信息表明清单外属性可能影响 Conv 数值、shape、精度、format、调度特性或目标图合法性，在完成分类和迁移策略前 Meet 拒绝对应候选；不得在 Replacement 静默丢弃。
7. 当前 GNode 路径不以“运行时枚举并盲目复制所有未知属性”为前提。若目标分支 IR 新增语义属性，应先提升 SD/UT 版本并更新本清单，再接受对应候选。

最后设置当前 IR 约定的 `matmul_has_bias=true`；只连 input2 不算成功。

### 6.4 Tensor 描述和时序

逐项保持 shape、origin shape、dtype、format、origin format：

- x、filter 复制原 Conv；target Conv 的外部输出五项描述以原 Tail output 为权威；若原 Conv output 与其不兼容，无法构造合法等价目标图时拒绝；
- T bias 保留 Variable 合法语义；
- C bias 使用规范化 [C]，不改源；目标 input2 的 shape/origin shape 为有效 [C]，dtype 保持原 bias dtype，format/origin format 使用目标 Conv bias 的 ND 约定；不得改变数值、元素顺序或源节点描述；payload 必须已在 Meet 证明与逻辑元素数完整一致；
- P 使用确认的一维 [C]，dtype 保持原 bias dtype，format/origin format 使用目标 Conv bias 的 ND 约定，不改源；
- R bias 使用 Reshape.input0 的一维 fp16/fp32；等价 Reshape 的输入/输出描述复制原 Reshape；
- R targetReshape 的输出五项描述对应原 Reshape output；当前新框架不新增独立 `OriginDataType` 功能要求。

构造顺序固定为：创建节点和输入，按语义端口连接，写属性和 bias 标识，写完整描述；调用 InferShape 验证并推导 Replacement 图；推导后恢复权威描述，特别是 C 的 [C]；构造 R 等价 Reshape 和输出列表，最后一次性返回。InferShape 的边界输入 shape 必须按 SubgraphInput 中记录的实际目标节点和 input index 建立，不能猜测数组顺序。F-05 已证明只在 InferShape 前写 [C] 不可靠；F-07 和技能参考已证明“推导后恢复完整描述”是可行路径。

### 6.5 原子性

所有预期不融合在 Meet 返回 false。Replacement 在独立图中构造，完成前不改主图。API 读写失败属于实现错误或未通过 Meet 的缺陷，不能静默当作正常拒绝；异常退出也必须保证主图没有半融合状态。

## 7. 目标图验收

T/C/P 变为 targetConv -> Tail 的全部下游/图输出；R 删除 Add，Conv 接收 Reshape 前 bias，Reshape 多消费者时旁路保持。共同要求：

1. Conv 类型和卷积语义不变；
2. x、filter 以及当前输入域内存在的其他非 bias 输入保持；
3. input2 bias 和 matmul_has_bias=true 同时存在；
4. bias 数值、dtype、模式规定 shape 正确；
5. Tail 不在计算路径；
6. Tail 下游和图输出保持；
7. R 旁路、共享来源和描述保持；
8. 无关节点未误删改；
9. 外部输出等价。

## 8. 实现顺序和验收闸门

1. 保留头文件、注册、CMake，只重写 cpp 主路径；
2. 实现语义端口读取和只读 FusionPlan 分析；
3. 循环生成六个普通族 Pattern；
4. 生成 R 单/双输出边界变体；
5. 实现公共检查及 T/C/R/P 独立分类；
6. 实现逐类型 Conv Replacement、属性/描述恢复和 R 等价 Reshape；
7. 先完成 P0 安全反例，再完成模式正例，最后补属性和特性矩阵；
8. 运行相关 UT、构建和静态检查；真实 CMake 变化先报告，不直接修改。

P0 至少包含：固定顺序/交换反例、已有 bias、多消费者、Add+Variable、所有 Add 路径的广播轴等价、C/P 来源分类、
P 平台和 shape 边界、高维 Const 单非1维正例/多非1维反例/payload 完整性、R shape Const 拒绝及通道广播和
多消费者旁路、语义属性封闭清单、五类 TensorDesc 逐字段保持、反例原图不变。

## 9. UT 映射

以 [UT 缺口表](biasadd_conv_fusion_ut_gap_matrix.md) 为执行矩阵，以 [旧行为证据表](biasadd_conv_fusion_old_behavior_evidence.md)
为回归来源。现有 UT 缺口表仍须按 behavior contract v2.7 重新基线，完成前不能用旧统计宣称覆盖通过。正例检查
Tail、input2、bias 标识、属性、五类 TensorDesc、所有下游和图输出；反例检查节点、边、属性、描述、payload、
控制边和图输出未改变。

必须覆盖：

- 三种 Conv × 两种 Tail；
- T/C/R/P 四种模式；
- R 单消费者和多消费者；
- Const rank、format、父图 Const 和普通 Data 边界；
- P FixPipe、Conv3D、未知 shape 反例；
- C shape 边界：rank0 反例、rank2/3/4 中 `dim==1` 少于4的反例、Cout=1 且 Add 语义等价的 rank4 全1正例、
  rank≥5 且至少4个1并恰好一个非1维且 Add 通道广播等价的正例、多个非1维反例、少于4个1的反例、
  任意非正/未知维度反例；BiasAdd 的非一维 bias 作为非法原图拒绝；
- C payload 与 dtype/逻辑元素数完整一致的正例，以及空、截断、多余或元素数不一致反例；
- C 一维 bias 的三种 Conv 通道/Cout 等价正例与不等反例；
- Add 在 C/P/R 中只沿通道轴广播的正例，以及 rank1 对齐尾轴、非通道维碰巧等于 Cout、format/axis 不明的反例；
- group>1、Cin/Cout 不等、混合精度；
- _op_impl_mode_enum、标准属性和当前输入域内的输入/输出描述；
- C04、split_w、inner batch、conv1d W 切分、load2d、DMA、strideh_opti。

交换输入只作为拒绝反例。rank4 全1 Const bias 只有在 Cout=1、payload 完整且 Tail 通道语义等价时才是正例；多个
非1维取最后一个的旧路径不作为当前正例，安全规范化条件见第5.4节。

### 9.1 必须执行的安全反例

以下反例不是“可选补充”，每个都必须验证 Pass 返回不变结果，并比较融合前后原图快照：节点集合、数据边、控制边、节点属性、所有相关 TensorDesc、Const 数据和图输出。

- Conv/Tail 类型不支持、Conv 与 Tail 非直接连接、Tail 缺少输入或输入顺序交换；
- 平台信息获取失败的公共拒绝反例，以及 P 模式 FixPipe 不支持反例；
- Conv input2 已连接、Conv 没有合法必需输入、Conv 有 Tail 之外的直接数据消费者；
- Variable + Add；Variable/Conv/Tail 必要描述缺失或动态信息无法确认；
- 直接 Constant、任意中间 bias 算子、bias 来源不存在、Const payload 为空或无法唯一读取；
- 父图 Const 映射 Data：合法 C、Cout 不匹配、shape 非法，以及父图 Const 但 Tensor 读取失败；最后一种不得降级为 P；
- C Const payload 为空、dtype 大小无法确认、字节数截断/多余或与逻辑元素数不一致；高维存在多个非1维；
- P 的非 FixPipe、Conv3D、Data rank 非 1、-1/-2/其他负数、父图 Const 映射；
- C/P 的 Add 右对齐后落在非通道轴、非通道维长度碰巧等于 Cout、通道轴/format 无法确认；BiasAdd bias 非一维或通道语义与 Conv 不一致；
- R 的 bias 为 Data、bias 非静态正的一维 shape、bias dtype 非 fp16/fp32、shape 输入直接 Const、shape 输入父图 Const 映射、shape/描述缺失；其中四种 Const/Const-backed bias 与 shape 组合均必须拒绝；
- R 的 Reshape 输出沿非通道轴广播，或其 Add 广播结果/通道轴无法确认；
- R 的 Reshape 旁路不能安全表达、Conv/Tail/Reshape 控制边不能安全迁移、Conv/Tail 输出描述不兼容；
- 共享 bias/shape/Reshape 源导致其他消费者或图输出无法保持。

### 9.2 正例的结构断言

正例不能只断言 Tail 消失，还必须尽量断言目标代码结构和端口语义：

- 三种 Conv、Add/BiasAdd 两种 Tail 均至少有一个能够证明通道语义等价的固定顺序正例；目标 Conv 类型与源一致；
- 当前输入域不包含 `offset_w`，不把历史 offset 用例作为本规则的正例验收依据；
- T/C/P/R 分别检查 bias 的实际源节点和源输出端口；不能只检查 input2 非空；
- 三种 Conv 分别检查真实 IR 属性，DepthwiseConv2D 不出现 groups；
- 逐字段检查 x、filter、bias、Conv output，R 还检查等价 Reshape 的两项输入和输出描述；
- Tail 一个下游、多个下游、直接图输出分别检查下游端口和图输出；只有能安全保持的图输出/旁路作为融合正例，无法保持的作为拒绝反例；
- R 多消费者检查 Add 输出对应 Conv、旁路消费者仍对应 Reshape，且共享 bias/shape 源的消费者数量和来源不变；
- 高维 C 只使用全1或恰好一个非1维且 payload 完整的输入，检查 InferShape 后目标 input2 仍是规范化 [C]，而共享 Const 的原始描述和数据不变；
- 正例可增加 Pattern 名称/族和具体变体的结构探针：验证七个逻辑族均有匹配入口，并验证 R 双输出边界变体实际被命中；若框架不公开 Pattern 图，则用上述输入图和目标结构断言等价覆盖，不依赖内部节点编号。

### 9.3 可选输入和 InferShape 的 UT 约束

UT 构图必须保持完整 IR 输入语义：候选 Conv 的 bias input2 为空；不能把其他输入压缩到 input2，
也不能用边界数组位置猜测语义。Replacement 运行后要检查 InferShape 没有覆盖规范化 bias、
format/origin 描述和 R 双输出描述。

### 9.4 本次输入域与 R 端口同步的旧代码证据

| 同步内容 | 旧 `.cc` 证据 | 补充依据 | 行为影响 |
|---|---|---|---|
| 普通 Pattern 不生成 `offset_w` 变体 | `OLD-D-002`，对应 `DefinePatterns` 57–67 的固定 Conv/Tail 候选 | 当前输入域事实：目标图不产生 `offset_w` | 不新增拒绝分支；仅删除输入域外 Pattern 描述 |
| Replacement 不建立 `offset_w` 目标端口映射 | `OLD-D-042`、`OLD-D-043`、`OLD-D-047`，旧融合目标只新增 bias input2 并移除 Tail | 当前输入域事实 | 不改变当前输入域内目标图 |
| R 的 bias 来自 Reshape.input0 | `OLD-D-025`、`OLD-D-026`，旧 Pass 读取 Reshape 数据输入 rank 并选取其 weight | 旧 Reshape 原型 | 保持 bias 连接到 Conv input2 |
| R 的 shape 是 Reshape.input1，且两个输入都存在 | 旧 `.cc` 的 `GetConstOrDataInputs` 85–110 扫描 Reshape 全部上游，`OLD-D-031` 检查候选数量 | 旧 Reshape 原型 `array_ops.h` 的 `x`/`shape` 两个必选输入 | 仅澄清端口和候选语义，不新增白名单 |
| R 必须恰有一个 bias weight 候选 | `OLD-D-031`、`OLD-D-034`，权重数量为1并选定唯一候选 | — | 保持旧单一权重条件 |

## 10. 追溯和变更边界

依据包括：

- [冻结行为契约](biasadd_conv_fusion_behavior_contract.md)；
- [旧行为证据](biasadd_conv_fusion_old_behavior_evidence.md)；
- [当前实现差异](biasadd_conv_fusion_current_implementation_diff.md)；
- [UT 缺口表](biasadd_conv_fusion_ut_gap_matrix.md)；
- [框架可行性和探针](biasadd_conv_fusion_framework_feasibility.md)及 feasibility_experiments；
- norm/add_layer_norm 的多 Pattern/多输出生产实现；
- common/inc/op_graph/op_nn_proto_extend.h 的真实 Conv IR；
- conv/common/op_graph/fusion_pass/conv_fusion_utils_pass.h 的兼容属性证据。

本 SD 不扩大功能：不支持交换输入，不改变 Const bias + Const reshape shape 的冻结拒绝，不把未知 Data/中间节点
自动归入 C/P，不增加 Pass 内部开关，不盲目复制任意未知属性，不修改相邻 Pass 或 CMake。v1.3 仅按第二次审阅
最小处置表同步职责边界、R 静态输出描述、dtype/目标描述、通道轴和控制边要求，不改变其他业务白名单。

后续若改变 P 来源、R shape Const 决策、输入顺序、dtype/format 白名单或目标结构，必须先提升冻结需求版本并同步修改 SD、UT 和实现，不能静默改变行为。

第二次第三方审阅期间，本 SD 的功能内容保持候选冻结。复审通过后只更新状态元数据；若提出新的功能冲突，必须
提供新的问题编号、最小输入图、外部可观察差异及代码/IR 证据，再按版本流程处理。
