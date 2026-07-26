# BiasAdd-Conv 融合 Pass 软件设计（SD）

## 1. 文档信息

| 项目 | 内容 |
|---|---|
| 状态 | **已冻结（SD v1.0）** |
| 需求基线 | biasadd_conv_fusion_behavior_contract.md，v2.3 Frozen，冻结日期 2026-07-25 |
| 可行性基线 | biasadd_conv_fusion_framework_feasibility.md，2026-07-25 增量复核版，结论 Go（框架可行；当前实现待验收） |
| 冻结日期 | 2026-07-26 |

本文档只规定如何把冻结的 T/C/R/P 行为落到 PatternFusionPass 的三个职责中，不改变冻结需求。该规则只处理静态图；运行时才可确定的动态拓扑或 shape 不进入融合白名单。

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

实际 Pattern 对象可因可选 offset_w 和 R 旁路而增加，不能为追求七个对象而漏掉冻结正例。

普通六类需要无 offset_w/有 offset_w 两种端口变体；R 需要无/有 offset_w 和单/双输出边界变体，预计 16 个具体 Pattern。使用循环生成这些变体，不生成交换 Tail 输入顺序的 Pattern。可选输入必须按真实 IR 位置建模：bias 缺失时保留 input2 的空位，offset_w 仍连接到 input3，不能把 offset_w 压缩到 input2。

P 模式必须单独分类、单独判断。C 只处理 Const 或父图 Const 映射 Data；P 只处理直接 Data、常量读取失败、FixPipe、2D/DW、一维静态 shape。P 逻辑不散落到 C 或 Replacement。未来收紧 Data 来源时只改 P 分类、其 UT 和需求版本。

### 2.1 可行性核验结论

本设计不是只依据接口名称推测，已与仓库和隔离实验对照：

- norm/add_layer_norm 的生产 Pattern 使用多个布尔变体表达输入顺序和输出边界；这支撑普通族和 R 单/双输出变体；
- quant_batch_matmul_v4_to_v3 的生产实现按实际节点类型和 input index 映射边界输入，并按 optional input 的真实位置重建；这支撑本规则的语义端口映射和 offset_w 空位；
- 当前安装环境真实 IR 表明三种旧 Conv 没有直接 ES API，必须使用 CompliantNodeBuilder；Conv2D/Conv3D 与 DepthwiseConv2D 的 groups 声明不同；
- F-01 已验证父图 Const 映射 Data 的常量读取边界；F-05 已验证 InferShape 后恢复高维 bias [C]；F-06 已验证 R 双输出边界和旁路；F-07 已验证三种 Conv 的属性及完整 TensorDesc 保持；
- 因此本 SD 的主要风险属于实现和 UT 验收风险，不是 PatternFusionPass 表达能力阻塞。

## 3. 三个职责和统一数据流

| 入口 | 固定职责 |
|---|---|
| Patterns | 表达封闭候选拓扑、固定端口、可选 offset_w、R 输出边界并声明语义捕获 |
| MeetRequirements | 做公共检查、T/C/R/P 分类和安全验证，生成只读 FusionPlan；所有正常拒绝在此返回 false |
| Replacement | 只按有效 FusionPlan 构造目标图；不首次发现正常拒绝，不按边界数组下标猜语义 |

FusionPlan 至少携带模式、实际节点/端口、Conv 类型、offset_w 和 R 输出变体、来源节点、完整属性/描述、bias Tensor、规范化 shape、外部输出映射。Meet 和 Replacement 可调用同一无副作用分析函数，不用 Pass 成员缓存计划。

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
Conv.input[3] = 可选 offset_w
Tail.input[0] = Conv.output[0]
Tail.input[1] = bias 候选
Tail.output[0] = 外部输出
~~~

Conv 类型是 Conv2D、DepthwiseConv2D、Conv3D；Tail 类型是 Add、BiasAdd。所有来源都作为边界输入，来源类型在 Meet 判断。

真实 IR 必须按类型建模：

| Conv | 必选输入 | 可选输入 | 关键属性 |
|---|---|---|---|
| Conv2D | x、filter | bias、offset_w | strides、pads、dilations、groups、data_format、offset_x |
| DepthwiseConv2D | x、filter | bias、offset_w | strides、pads、dilations、data_format、offset_x；无 groups |
| Conv3D | x、filter | bias、offset_w | strides、pads、dilations、groups、data_format、offset_x |

R 固定为：

~~~text
Conv3D.input[0] = x
Conv3D.input[1] = filter
Conv3D.input[2] = 空 bias
Conv3D.input[3] = 可选 offset_w
Conv3D.output[0] -> Add.input[0]
Reshape.input[0] = biasData
Reshape.input[1] = reshapeShape
Reshape.output[0] -> Add.input[1]
Add.output[0] = 第一边界输出
~~~

R 单输出变体只暴露 Add 输出，要求 Reshape 没有其他数据消费者；双输出变体按 Add、Reshape 顺序暴露两个输出，保留旁路。两个变体均可能匹配时由 Meet 按消费者数量和变体标记选择正确者。

建议循环：

~~~text
for convType in {Conv2D, DepthwiseConv2D, Conv3D}:
  for tailType in {Add, BiasAdd}:
    for hasOffsetW in {false, true}:
      create ordinary pattern
for hasOffsetW in {false, true}:
  for exposeReshapeOutput in {false, true}:
    create R pattern
~~~

## 5. MeetRequirements

### 5.1 公共检查

任意失败均返回 false，且不修改主图：

1. 外部融合开关已开启；开关关闭由调度层阻止本 Pass 运行，本 Pass 不新增另一套业务开关；
2. 取得 Conv、Tail，R 额外取得 Reshape 和 Pattern 变体；
3. 检查节点类型与 Pattern 族一致；
4. Tail 恰好有两个有效数据输入，input0 直接来自 Conv，input1 是 bias 候选；
5. Conv 必需输入和描述完整，逻辑 bias input2 未连接；
6. offset_w 存在性与具体变体一致，未知额外输入拒绝；
7. Conv.output0 只有当前 Tail 一个直接数据消费者；Tail 可多消费者或为图输出；
8. 固定输入顺序，交换顺序拒绝；
9. Conv.output0 与 Tail.output0 的 shape、dtype、format、origin 信息必须语义兼容；无法确认兼容时拒绝；
10. 目标所需 shape、dtype、format、属性、Const 数据和平台信息可安全读取；
11. 被删除或重建节点的控制边必须能够由已验证机制完整迁移；不能证明时拒绝该候选，不得把所有控制边图静默当作正例；
12. 再进入 T/C/R/P 分类。

所有可预期拒绝必须在 Replacement 前发生，不能用空 Replacement 表示正常不融合。

### 5.2 排他分类顺序

1. 匹配 R 族时执行 R 专用判断，不进入 C/P；
2. 普通 Tail bias 直接来自 Variable 时执行 T；
3. 直接 Const，或消费节点输入可读取到父图 Const Tensor 的 Data，执行 C；
4. 直接 Data 且常量读取失败时执行独立 P；
5. 其他来源或多重分类拒绝。

Data 能读取父图 Const 时必须归 C，不因 FixPipe 支持归 P。

### 5.3 T：Variable

必须是 bias 直接来自 Variable 且 Tail 为 BiasAdd；Add + Variable 一律拒绝。Variable 描述必须完整，并能证明目标 Conv 合法接受 bias。T 不套用 Const 的 rank、Cout、dtype 和负数 shape 规则，只做不改变数值和 shape 语义的目标描述适配。

### 5.4 C：Const

来源只能是直接 Const 或父图 Const 映射 Data，且必须取得恰好一个完整、非空 Tensor 及完整描述。

- rank1 必须是静态 [C]；Conv2D/DepthwiseConv2D 只允许输出 origin format 为 NCHW、NHWC、HWCN，且 C 等于 Cout；Conv3D 不做该 2D 映射；
- rank 非1时无负数，值为1的维度至少四个；最后一个非1维为 C，全1时 C 为1；目标 shape 为 [C]；
- C 必须为正且为目标 Conv 合法 bias shape；
- 不增加冻结契约没有的 dtype 白名单。

规范化只写入新 Conv input2 描述，不改共享 Const/Data 源。

### 5.5 R：Conv3D + Add + Reshape

只接受 Conv3D -> Add，Add.input1 直接为 Reshape 输出；Reshape.input0 唯一解析为 Const/父图 Const 映射 Data，input1 直接为 Data。

必须检查：

- bias 恰好一个、完整、非空、静态正的一维 shape `[C]`、dtype fp16/fp32；包含未知或其他负数维度时拒绝；
- shape Data 不是直接 Const，也不是父图 Const 映射 Data，描述和必要静态语义可确认；
- Reshape 消费者数量与 Pattern 输出变体一致；
- Conv、Add、Reshape 的必要描述和属性完整；
- 以下四种 `Const`/`Const-backed` 来源组合均拒绝：直接 Const bias + 直接 Const shape、直接 Const bias + 父图 Const 映射 Data shape、父图 Const 映射 Data bias + 直接 Const shape、父图 Const 映射 Data bias + 父图 Const 映射 Data shape；
- 不使用普通 C 的高维规范化。

### 5.6 P：FixPipe Data Placeholder

仅当 bias 直接来自 Data、能够确认该 Data 没有父图映射或父图映射节点不是 Const、且常量读取失败时才进入。若父图映射节点是 Const，即使常量 Tensor 读取失败也必须拒绝，不能降级为 P。P 必须同时满足 FixPipe 能力 `Intrinsic_fix_pipe_l0c2out` 存在、Conv 是 Conv2D 或 DepthwiseConv2D、Data shape 是无负数的一维静态 [C]，且目标 Conv 合法接受 bias。Conv3D、非 FixPipe、未知平台、rank 不为1、含 -1/-2 或其他负数、来源不确定均拒绝。P 不调用 C 的 payload、Cout format 和高维规范化分支。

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
targetConv.input[3] = 原 Conv.offset_w（若存在）
targetConv.matmul_has_bias = true
~~~

Tail 从计算路径删除，框架按 Pattern 边界重连全部下游和图输出。

R 双输出时另外构造等价 Reshape，使用原 biasData 和 shape，按 Conv 输出、Reshape 输出顺序返回。R 单输出只返回 Conv；Reshape 没有外部旁路时不改变外部语义，也不要求本 Pass 主动删除该死节点，后续清理可处理。

### 6.2 语义端口映射

| 语义 | 原节点/端口 | 目标 |
|---|---|---|
| x | Conv input0 | Conv input0 |
| filter | Conv input1 | Conv input1 |
| bias（T/C/P） | Tail input1 实际来源 | Conv input2 |
| bias（R） | Reshape input0 实际来源 | Conv input2 |
| offset_w | Conv input3 | Conv input3 |
| shape（R） | Reshape input1 | 等价 Reshape input1 |

每条映射必须验证实际节点和输出端口唯一；R 的 Conv bias 是 Reshape 前 Tensor，不是 Reshape 输出。Replacement 建立边界输入时，必须从每个 SubgraphInput 的实际匹配节点类型和 input index 反查 x、filter、bias、offset_w、shape；不能假定第 0/1/2/最后一个边界输入具有固定语义。

### 6.3 属性

目标 Conv 按真实 IR 构造，不给 DepthwiseConv2D 写 groups。必须保持：

- Conv2D：strides、pads、dilations、groups、data_format、offset_x；
- DepthwiseConv2D：strides、pads、dilations、data_format、offset_x；
- Conv3D：strides、pads、dilations、groups、data_format、offset_x。

strides/pads 缺失或类型错误在 Meet 拒绝。存在的 _op_impl_mode_enum、padding、auto_pad 作为兼容属性按原值复制，不用来改写 pads。不能证明影响本 Conv 计算语义的未知属性不复制。C04、split_w、inner batch、conv1d W 切分、load2d、DMA、strideh_opti 依赖合法 Tensor 描述、标准属性、平台和后续 tiling 语义保持。

最后设置当前 IR 约定的 matmul_has_bias=true；只连 input2 不算成功。

### 6.4 Tensor 描述和时序

逐项保持 shape、origin shape、dtype、format、origin format：

- x、filter、offset_w、Conv 输出复制原 Conv；
- T bias 保留 Variable 合法语义；
- C bias 使用规范化 [C]，不改源；目标 input2 的 format/origin format 可按目标 Conv 的合法 bias 约定从原 bias 和 Conv/Tail 输出描述等价适配，但不得改变数值、dtype 或源节点描述；
- P 使用确认的一维 [C]，不改源；
- R bias 使用 Reshape.input0 的一维 fp16/fp32；等价 Reshape 的输入/输出描述复制原 Reshape；
- targetConv 和 R targetReshape 输出描述对应原边界。

构造顺序固定为：创建节点和输入，按语义端口连接，写属性和 bias 标识，写完整描述；调用 InferShape 验证并推导 Replacement 图；推导后恢复权威描述，特别是 C 的 [C]；构造 R 等价 Reshape 和输出列表，最后一次性返回。InferShape 的边界输入 shape 必须按 SubgraphInput 中记录的实际目标节点和 input index 建立，不能猜测数组顺序。F-05 已证明只在 InferShape 前写 [C] 不可靠；F-07 和技能参考已证明“推导后恢复完整描述”是可行路径。

### 6.5 原子性

所有预期不融合在 Meet 返回 false。Replacement 在独立图中构造，完成前不改主图。API 读写失败属于实现错误或未通过 Meet 的缺陷，不能静默当作正常拒绝；异常退出也必须保证主图没有半融合状态。

## 7. 目标图验收

T/C/P 变为 targetConv -> Tail 的全部下游/图输出；R 删除 Add，Conv 接收 Reshape 前 bias，Reshape 多消费者时旁路保持。共同要求：

1. Conv 类型和卷积语义不变；
2. x、filter、offset_w 等非 bias 输入保持；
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
3. 循环生成六族及 offset_w 变体；
4. 生成 R 单/双输出边界变体；
5. 实现公共检查及 T/C/R/P 独立分类；
6. 实现逐类型 Conv Replacement、属性/描述恢复和 R 等价 Reshape；
7. 先完成 P0 安全反例，再完成模式正例，最后补属性和特性矩阵；
8. 运行相关 UT、构建和静态检查；真实 CMake 变化先报告，不直接修改。

P0 至少包含：固定顺序/交换反例、已有 bias、多消费者、Add+Variable、C/P 来源分类、P 平台和 shape 边界、高维 [C] 恢复、R shape Const 拒绝及多消费者旁路、五类 TensorDesc 逐字段保持、反例原图不变。

## 9. UT 映射

以 [UT 缺口表](biasadd_conv_fusion_ut_gap_matrix.md) 为执行矩阵，以 [旧行为证据表](biasadd_conv_fusion_old_behavior_evidence.md) 为回归来源。正例检查 Tail、input2、bias 标识、属性、五类 TensorDesc、所有下游和图输出；反例检查节点、边、属性、描述、控制边和图输出未改变。

必须覆盖：

- 三种 Conv × 两种 Tail、offset_w；
- T/C/R/P 四种模式；
- R 单消费者和多消费者；
- Const rank、format、父图 Const 和普通 Data 边界；
- P FixPipe、Conv3D、未知 shape 反例；
- C shape 边界：rank0 反例、rank2/3/4 中 `dim==1` 少于 4 的反例、rank4 全 1 正例、rank≥5 且至少 4 个 1 的正例、rank≥5 少于 4 个 1 的反例、含任意负数维度的反例，以及多个非 1 维度时最后一个非 1 维度被规范化为 C 的正例；
- C 一维 bias 的 Conv2D/DepthwiseConv2D Cout 相等正例与不等反例，Conv3D 一维 bias 正例；
- group>1、Cin/Cout 不等、混合精度；
- _op_impl_mode_enum、标准属性和输入/输出/offset_w 描述；
- C04、split_w、inner batch、conv1d W 切分、load2d、DMA、strideh_opti。

当前把交换输入写成“必须融合”的 UT 要改为拒绝，rank4 全1 Const bias 要改为融合正例。

### 9.1 必须执行的安全反例

以下反例不是“可选补充”，每个都必须验证 Pass 返回不变结果，并比较融合前后原图快照：节点集合、数据边、控制边、节点属性、所有相关 TensorDesc、Const 数据和图输出。

- Conv/Tail 类型不支持、Conv 与 Tail 非直接连接、Tail 缺少输入或输入顺序交换；
- Conv input2 已连接、Conv 没有合法必需输入、Conv 有 Tail 之外的直接数据消费者；
- Variable + Add；Variable/Conv/Tail 必要描述缺失或动态信息无法确认；
- 直接 Constant、任意中间 bias 算子、bias 来源不存在、Const payload 为空或无法唯一读取；
- 父图 Const 映射 Data：合法 C、Cout 不匹配、shape 非法，以及父图 Const 但 Tensor 读取失败；最后一种不得降级为 P；
- P 的非 FixPipe、Conv3D、Data rank 非 1、-1/-2/其他负数、父图 Const 映射；
- R 的 bias 为 Data、bias 非静态正的一维 shape、bias dtype 非 fp16/fp32、shape 输入直接 Const、shape 输入父图 Const 映射、shape/描述缺失；其中四种 Const/Const-backed bias 与 shape 组合均必须拒绝；
- R 的 Reshape 旁路不能安全表达、Conv/Tail/Reshape 控制边不能安全迁移、Conv/Tail 输出描述不兼容；
- 共享 bias/shape/Reshape 源导致其他消费者或图输出无法保持。

### 9.2 正例的结构断言

正例不能只断言 Tail 消失，还必须尽量断言目标代码结构和端口语义：

- 三种 Conv、Add/BiasAdd 两种 Tail 均至少有固定顺序正例；目标 Conv 类型与源一致；
- 无 offset_w 和有 offset_w 均覆盖；有 offset_w 时明确检查源仍连接目标 input3，bias 仍连接 input2；
- T/C/P/R 分别检查 bias 的实际源节点和源输出端口；不能只检查 input2 非空；
- 三种 Conv 分别检查真实 IR 属性，DepthwiseConv2D 不出现 groups；
- 逐字段检查 x、filter、bias、offset_w、Conv output，R 还检查等价 Reshape 的两项输入和输出描述；
- Tail 一个下游、多个下游、直接图输出分别检查下游端口和图输出；
- R 多消费者检查 Add 输出对应 Conv、旁路消费者仍对应 Reshape，且共享 bias/shape 源的消费者数量和来源不变；
- 高维 C 检查 InferShape 后目标 input2 仍是规范化 [C]，而共享 Const 的原始描述和数据不变；
- 正例可增加 Pattern 名称/族和具体变体的结构探针：验证七个逻辑族均有匹配入口，并验证 offset_w、R 双输出边界变体实际被命中；若框架不公开 Pattern 图，则用上述输入图和目标结构断言等价覆盖，不依赖内部节点编号。

### 9.3 可选输入和 InferShape 的 UT 约束

UT 构图也必须使用完整 IR 输入位置：bias 缺失时置空 input2，offset_w 仍放在 input3；不能把可选输入压缩后再用边界数组位置作断言。Replacement 运行后要检查 InferShape 没有覆盖规范化 bias、format/origin 描述和 R 双输出描述。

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

本 SD 不扩大功能：不支持交换输入，不改变 Const bias + Const reshape shape 的冻结拒绝，不把未知 Data/中间节点自动归入 C/P，不增加 Pass 内部开关，不复制任意未知属性，不修改相邻 Pass 或 CMake。

后续若改变 P 来源、R shape Const 决策、输入顺序、dtype/format 白名单或目标结构，必须先提升冻结需求版本并同步修改 SD、UT 和实现，不能静默改变行为。
