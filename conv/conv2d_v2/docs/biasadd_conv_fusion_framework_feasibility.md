# BiasAdd-Conv 融合规则新框架可行性调查

## 1. 文档信息

| 项目 | 内容 |
|---|---|
| 调查对象 | BiasAdd-Conv 融合规则迁移到 `PatternFusionPass` 新框架的可行性 |
| 需求基线 | `biasadd_conv_fusion_behavior_contract.md` v2.5（评审候选冻结） |
| 设计基线 | `biasadd_conv_fusion_sd.md` v1.2（评审候选冻结） |
| 旧行为证据 | `biasadd_conv_fusion_old_behavior_evidence.md` v1.2（评审候选冻结） |
| 最后增量核验日期 | 2026-07-27 |
| CANN 环境 | `/home/developer/Ascend/cann-9.0.0` |
| 仓库 | `ops-nn` 当前工作区 |
| 文档性质 | 可行性调查，不是 SD，不是实现方案，不改变冻结需求 |
| 总体结论 | **Go（框架可行；当前实现尚未验收）** |

本版本是在原调查和既有隔离实验基础上，针对 behavior contract v2.5、SD v1.2 和旧行为证据 v1.2 做的增量可行性复核；
不重跑已经关闭的框架能力实验，也不把旧版实现差异表、UT 缺口表或需求追踪表当作 v2.5 当前结论。

本文档只回答以下问题：

1. 新框架是否能够表达冻结需求规定的输入图；
2. 新框架是否能够执行冻结需求规定的判定；
3. 新框架是否能够生成冻结需求规定的目标图；
4. 当前环境是否具备实现和 UT 验证这些行为的基础条件；
5. 既有最小实验是否仍足以支撑 v2.5 和 SD v1.2 的框架能力结论。

本文档不做以下工作：

- 不修改冻结需求；
- 不规定最终 Pattern 数量、类或函数划分；
- 不制作“当前实现与冻结需求差异表”；
- 不制作完整 UT 缺口表；
- 不判定当前迁移代码已经满足冻结需求；
- 不修改生产 C++、正式 UT、CMake 或相邻融合规则。

### 1.1 v2.5 增量可行性结论

v2.5 新增的 Add/BiasAdd 语义等价、高维 Const 安全收紧、payload 完整性和属性封闭清单均可在现有新框架中实现，
总体结论继续为 **Go**：

1. `MeetRequirements` 能读取 Conv/Tail/bias 的 shape、origin shape、dtype、format、origin format 和属性，能够用纯只读逻辑
   计算 Conv 通道轴、Add 的实际右对齐广播结果，以及 BiasAdd 的 data-format 通道语义；这些检查不要求扩展 Replacement。
2. `GNode::GetInputConstData()` 已由父图 Const 探针验证；返回的 Tensor 可读取 TensorDesc、`GetData()` 和 `GetSize()`。
   因此能够以溢出安全的本地计算核对 shape 逻辑元素数、dtype 单元素字节数和 payload 精确字节数，并拒绝空、截断或多余数据。
3. F-07 和当前安装环境的真实 IR 已证明三种 Conv 的标准属性可按类型建立封闭语义清单。对当前 IR 已确认无关的框架元数据
   不复制也不拒绝；若仓库或 IR 版本证据表明清单外属性可能影响语义，则在完成分类和迁移策略前拒绝对应候选，不需要运行时
   枚举并盲目复制所有未知元数据。
4. F-05 只证明“执行 InferShape 后恢复新 Conv bias `[C]` 描述，同时保持共享 Const、消费者和图输出”的**框架机制**。
   其历史探针输入图不是 v2.5 的数值等价正例，不能用于放宽 Add 广播或高维 bias 白名单；这不影响其对描述恢复能力的证明。
5. 上述变化只增加 `MeetRequirements`/FusionPlan 的只读判定和已有 Replacement 路径的验收条件，不引入新的 Pattern 表达、
   多输出替换或构图 API 能力缺口，因此无需为 v2.5 另开框架能力探针。

本报告只确认“框架能够实现 v2.5”，不判断当前 Pass 是否已经实现 v2.5。当前实现差异、UT 缺口和需求追踪必须在规范复审
通过后重新基线，旧版 v2.3 差异表不能作为本次规范审阅的当前证据。

---

## 2. 调查结论

### 2.1 总结

新框架具备完成该迁移的主要表达能力：

- `PatternFusionPass` 能够表达 `Conv -> BiasAdd/Add` 和 `Conv3D -> Add <- Reshape` 拓扑；
- `MeetRequirements` 能够读取匹配节点、输入来源、消费者、Tensor 描述、常量数据、属性和平台能力，并据此执行大部分冻结判定；
- `Replacement` 能够重建原类型 Conv、连接 bias、保留多个原输入、生成一个或多个边界输出，并由框架完成外部消费者改接；
- `CompliantNodeBuilder` 能够补足旧类型 Conv 和 Reshape 没有直接 ES API 的问题；
- 当前 BiasAdd-Conv Pass 的注册声明、目录自动收集、编译和 op-graph UT 链路已经实际跑通。

因此，**不需要因为框架表达能力不足而推翻冻结需求，也没有证据表明必须放弃 `PatternFusionPass`**。

F-06 隔离实验已经补齐最后一项框架能力证据：R 模式中 Reshape 还有其他消费者时，把 Add 和 Reshape 按顺序声明为两个 Pattern 边界输出，并让 Replacement 按同一顺序返回融合后 Conv3D 和等价 Reshape，可以稳定保持两条外部路径、完整描述和共享来源。因此本报告的框架可行性结论升级为 **Go**。

该 `Go` 只表示新框架有能力实现评审候选冻结需求，不表示当前迁移代码已经正确，也不等于 v2.5 规范已经通过第三方复审。
现有当前实现差异表、UT 缺口表和需求追踪表均早于 v2.5，不能用于当前实现验收；复审通过后必须按 v2.5 重新生成或重基线。

融合开关已确认不是本 Pass 的内部判定职责：旧实现没有读取开关的业务代码，开关策略位于旧框架注册/调度层。该要求继续作为系统级前置条件保留，但不作为 SD v1.2 或本 Pass 实现的代码阻塞项，详见第8.3节和第10.4节。

父图 Const 映射识别也已通过独立最小实验关闭：`GNode::GetInputConstData()` 能从子图消费者输入自动穿越“子图 Data 映射父图输入”的关系；父图来源为 Const 时返回正确 Tensor，父图来源为非 Const 或没有父图时均返回失败。详见第9.3节和第10.1节。

相邻 Pass 调度风险已通过只读调查按当前分支条件关闭：BiasAdd-Conv 已注册到 `kCompatibleInherited`，但相邻 `Conv2D -> Conv2DV2` 的 `DecomposePass` 没有注册器，当前不会进入自动调度，因而不存在两个 Pass 的实际先后顺序。若相邻 Pass 后续增加注册或被外部显式调度，必须重新打开该风险，详见第9.4节和第10.3节。

Conv 属性和特性保持已完成两轮隔离验证。首轮探针确认实验时点的实现只会保留显式处理的属性，并发现当时
`_op_impl_mode_enum` 未被复制；第二轮按真实 IR 分别重建 Conv2D、DepthwiseConv2D、Conv3D，既验证 replacement graph 的
构造和 InferShape，也用临时最小 `PatternFusionPass` 实际完成匹配、替换和外部图改接。已知语义属性以及 4 个输入和输出的
完整 Tensor 描述均可稳定保持。结合真实 IR、Conv 公共工具和同仓成熟 Pass，可行路径是“按算子真实 IR 声明属性，复制对
计算有影响的兼容属性，完整更新输入/输出描述”，不要求枚举和复制任意未知元数据。F-02、F-07 的**框架可行性风险已关闭**，
当前实现是否采用该路径须在规范复审后按 v2.5 重新差异分析和 UT 验收。详见第9.5、9.6、10.2和10.7节。

F-05 高维 Const bias 首轮实验也已完成。实际 Pattern 替换证明：InferShape 会覆盖此前写入的新 Conv bias `[C]` 描述；在 InferShape 后恢复 `[C]`，可以同时保持共享 Const、另一消费者、bias 数值、连接和两个图输出。F-05 的**描述恢复机制风险已关闭**。该探针不证明其历史输入图满足 v2.5 的 Add 广播和高维 Const 融合条件；正式实现仍须先通过 v2.5 的只读语义判定，再使用该恢复机制，详见第9.7和10.5节。

F-06 R 模式多消费者实验已完成。单输出 Pattern 因目标匹配片段非自包含，未进入 `MeetRequirements` 并正常返回 `GRAPH_NOT_CHANGED`，原图不变；双输出 Pattern/Replacement 连续两次完成融合，Add 删除，Conv3D 使用 Reshape 前 Const，另一消费者继续连接等价 Reshape，bias 数据、完整 Tensor 描述、共享来源和两条图输出路径保持。F-06 的**框架可行性风险已关闭**，详见第9.8和10.6节。

### 2.2 分层结论

| 层面 | 结论 | 说明 |
|---|---|---|
| 核心拓扑表达 | Go | T/C/P 结构可直接表达；R 结构可通过单输出或多输出边界表达 |
| 大部分融合条件判定 | Go | 类型、输入、消费者、shape、dtype、format、常量数据和平台能力均有公开接口 |
| 父图 Const 映射判定 | Go，已验证 | 独立最小实验确认 `GetInputConstData()` 能可靠区分父图 Const、父图非 Const 和无父图 Data |
| 目标图重建 | Go | 可用 `CompliantNodeBuilder` 重建旧类型 Conv；支持多个输入和输出 |
| 计算语义属性保持 | Go，框架能力已验证 | 真实 IR 属性可按类型声明和复制；兼容属性可按已知名称通用复制；不要求复制任意未知、无关元数据 |
| 完整 Tensor 描述保持 | Go，框架能力已验证 | 三种 Conv 的 x/filter/bias/offset_w/output 可逐字段设置并跨构图、InferShape 保持；当前实现仍需按该路径验收 |
| R 模式其他消费者保持 | Go，已验证 | 实际双输出 Pattern/Replacement 连续两次保持输出顺序、等价 Reshape 分支、消费者连接、描述和数据 |
| 注册和构建 | Go | 当前 BiasAdd-Conv Pass 的注册声明、CMake 自动收集、编译和 UT 链路已实际跑通 |
| 与相邻 Pass 共存 | Go，当前分支条件关闭 | 文件可独立编译；相邻 DecomposePass 当前未注册，不进入自动调度，因此没有实际顺序冲突 |
| 融合开关归属 | 已确认，外部责任 | 旧 Pass 无内部开关判断；旧注册层使用 `FORBIDDEN_CLOSE`，系统级开关由外部框架负责 |
| v2.5 需求整体落地 | Go，框架能力已验证 | 新增广播、payload 和属性分类均可用现有只读接口完成；F-01～F-07 的框架风险均已关闭或按当前分支条件关闭；当前实现仍须按 v2.5 重新差异分析和正式 UT 验收 |

### 2.3 是否应整体推翻重来

本调查不评价当前代码需要“局部修补”还是“重新实现”，因为这属于规范复审通过后的 v2.5 实现差异分析和实现决策。

仅从框架可行性看：

- 不需要推翻冻结需求；
- 不需要改用旧式融合框架；
- 不需要修改同目录的 `conv2d_to_conv2dv2_fusion_pass.*`；
- 是否重写当前 BiasAdd-Conv Pass，应在重新生成 v2.5 当前实现差异表后，根据偏差范围决定。

---

## 3. 调查原则与证据等级

### 3.1 需求优先级

本调查只以评审候选冻结需求 v2.5 规定的可观察行为为目标：

- 哪些输入图必须融合；
- 哪些输入图必须不融合；
- 融合后的外部可观察图必须是什么。

旧框架 API、旧代码执行步骤和当前迁移代码的既有写法，均不能改变冻结结果；旧代码行为证据用于核对冻结需求边界，不作为新框架 API 的实现约束。

### 3.2 证据等级

调查按以下优先级使用证据：

1. 当前安装环境中的新框架公开头文件和实际算子 IR；
2. `fusion-pass-rebuild` 技能引用的新框架知识手册；
3. 当前 `ops-nn` 仓库中已经使用新框架的融合规则和 UT；
4. 当前 BiasAdd-Conv 迁移代码，仅作为“某项接口能否被调用”的探针；
5. 旧代码，仅作为历史行为证据，不作为新框架实现约束。

当前迁移代码能够编译或其现有 UT 通过，不等于满足冻结需求。两者在本调查中只证明框架接入链路可运行。

### 3.3 结论标记

| 标记 | 含义 |
|---|---|
| Go | 已有公开接口、仓库实例或运行结果支持，不存在已知框架阻塞 |
| Conditional Go | 有明确可行方向，但仍有影响冻结正例/反例的关键事实未证实 |
| No-Go | 已证实新框架无法表达冻结要求，且没有等价替代路径 |
| 待验证 | 不能仅凭文档或现有代码安全下结论，需要最小实验或框架方确认 |

### 3.4 安全拒绝边界

本规则采用“白名单融合、信息不明时安全拒绝”的原则。该原则是冻结需求中“未规定场景默认不融合”的实现安全边界，不改变已经冻结的正例和反例：

- 影响融合正确性的必需事实无法取得或存在歧义时，不融合。例如拓扑端口、静态 shape、dtype/format、必需 IR 属性、Const 数据、平台能力、Cout 或目标节点合法性无法可靠判断；
- 平台查询、常量读取、必要描述读取或目标构造前置校验失败时，不融合，不能带着不完整信息进入图替换；
- 所有可预期的拒绝条件必须在进入 `Replacement` 前验证；`Replacement` 不得用空图表示正常“不融合”。若发生不可预期的构造错误，应让 Pass 失败并确保原图没有部分修改；
- 可选属性不存在且算子 IR 已定义明确默认值时，按该默认语义处理，不因“属性没有显式写在节点上”而拒绝合法正例；
- 已经确认与计算和冻结行为无关的框架元数据，不作为拒绝融合的理由，也不要求复制；清单外属性若可能影响数值、shape、
  精度、format、调度特性或目标图合法性，在完成分类前拒绝对应候选；
- 冻结需求明确规定的 T、C、R、P 正例，在全部必要条件可确认且目标图可安全构造时必须融合，不能以“更保守”为由全部拒绝。

因此，“不能确定就不融合”只针对**会影响正确性或稳定性的必要信息**，并不等于把所有可选信息都升级为融合门槛。

---

## 4. 新框架能力边界

### 4.1 `PatternFusionPass` 的职责边界

新框架将一次融合分成三个逻辑阶段：

| 阶段 | 适合承担的目标 | 本调查中的使用边界 |
|---|---|---|
| `Patterns()` | 描述候选拓扑、输入端口关系和子图边界 | 只表达图形结构，不把全部业务条件硬塞进 Pattern |
| `MeetRequirements()` | 判断候选图是否属于冻结白名单 | 承担类型细分、来源分类、shape/dtype、Cout、FixPipe 等判定 |
| `Replacement()` | 生成满足冻结第8章的目标图 | 重建等价 Conv、连接 bias、保持输出和必要旁路 |

这只是职责层面的可行性划分。SD v1.2 已在不改变冻结行为的前提下固定后续实现职责。

### 4.2 Pattern 是端口敏感的

新框架按输入端口连接进行匹配。Tail 两个输入交换后，不应假设一个 Pattern 会自动把它们视为相同图。

仓库中的新框架实例已经采用多个 Pattern 覆盖不同端口关系和内部输出边界。对本规则而言，冻结需求只允许
`Tail.input[0]=Conv、Tail.input[1]=bias`；端口敏感匹配能够表达该固定顺序，也能够把交换顺序安全拒绝，不能因为数学交换性而新增交换正例。

### 4.3 Pattern 的自包含要求

匹配子图的内部输出不能有未纳入边界的外部消费者。该规则对本 Pass 有两种影响：

1. Conv 除 Tail 外还有其他直接消费者时，候选子图不能按普通单输出模式完整匹配，能够帮助落实“不融合”；
2. R 模式中 Reshape 还有 Add 之外的消费者时，Reshape 输出必须作为子图边界输出处理，否则合法正例会被错误拒绝。

框架支持一个匹配子图有多个边界输出，也支持 Replacement 返回多个对应输出。第9.8节实际验证：未暴露 Reshape 输出时，目标匹配片段因非自包含而不匹配，Pass 正常返回 `GRAPH_NOT_CHANGED`；按同一顺序声明并返回 Add/Reshape 两个边界输出，可以保持两条外部路径。

### 4.4 Data 和 Variable 应作为边界来源分类

按照框架手册，图输入类节点不适合作为普通内部 Pattern 节点。更稳妥的表达是：

- Pattern 将 bias、shape 等建模为边界输入；
- 匹配后从 Tail 或 Reshape 的真实输入来源节点读取其类型；
- 在 `MeetRequirements()` 中区分 `Variable`、`Const`、`Data` 和其他来源。

这能覆盖 T、直接 Const 的 C、R 和直接 Data 的 P。对于父图 Const 映射 Data，可在消费该输入的匹配节点上使用常量输入读取能力完成分类；第9.3节的独立实验已验证正反边界。

### 4.5 Replacement 的边界输入和输出

公开接口支持：

- 从 `MatchResult` 取得匹配节点和捕获 Tensor；
- 将匹配结果转换为 `SubgraphBoundary`；
- 取得全部边界输入和边界输出；
- 在 ES 图中构造一个或多个新节点；
- 返回一个或多个 Replacement 输出。

需要特别注意：边界输入和输出的数组顺序不能凭经验猜测。SD v1.2 已定义语义映射，后续必须由 UT 验证每个端口，避免 x、filter、bias、offset_w 或多个输出错位。

---

## 5. ES API 与旧类型算子构建能力

### 5.1 当前安装环境的直接 ES API

在 CANN 9.0.0 实际安装目录中检查得到：

| 算子 | 直接 ES API | 调查结论 |
|---|---|---|
| `Add` | 有 | 可以直接使用，也可以使用兼容构建器 |
| `BiasAdd` | 有 | 可以直接使用，也可以使用兼容构建器 |
| `Conv2D` | 无 | 必须使用 `CompliantNodeBuilder` 等兼容方式 |
| `DepthwiseConv2D` | 无 | 必须使用 `CompliantNodeBuilder` 等兼容方式 |
| `Conv3D` | 无 | 必须使用 `CompliantNodeBuilder` 等兼容方式 |
| `Reshape` | 无 | 必须使用 `CompliantNodeBuilder` 等兼容方式 |
| `Conv2DV2` | 有 | 不能用于替代冻结需求中的 `Conv2D` |
| `Conv3DV2` | 有 | 不能用于替代冻结需求中的 `Conv3D` |

没有直接 ES API 不构成阻塞。`CompliantNodeBuilder` 的公开接口支持指定：

- 算子类型和名称；
- 必选、可选和动态输入；
- 必选和动态输出；
- 属性；
- 输出 shape、dtype、format、origin shape 和 origin format。

当前迁移代码和仓库其他 Pass 已经能够使用该构建方式通过编译，证明兼容构建路径可用。

### 5.2 旧类型 Conv 的真实 IR 差异

安装环境中的实际 IR 表明：

| 类型 | 必选输入 | 可选输入 | 主要属性差异 |
|---|---|---|---|
| `Conv2D` | `x`、`filter` | `bias`、`offset_w` | 包含 `groups` |
| `DepthwiseConv2D` | `x`、`filter` | `bias`、`offset_w` | 不声明 `groups` |
| `Conv3D` | `x`、`filter` | `bias`、`offset_w` | 包含 `groups`，相关列表为 5D 语义 |

因此，虽然三种 Conv 的目标行为相似，但不能把它们当成完全相同的 IR 盲目重建。例如为 `DepthwiseConv2D` 无条件声明 `groups` 属性，不是由实际 IR 支持的通用设计。

SD v1.2 已要求以每种算子的真实 IR 为准；共享辅助函数只能简化实现，不能抹平 IR 差异。

### 5.3 可选输入

冻结需求要求：

- Conv 的 bias 必须为空；
- x、filter 和其他已有非 bias 输入必须保留；
- `offset_w` 等合法可选输入不能丢失或错位。

Pattern 手册和兼容构建接口均支持可选输入，但可选输入是否存在会改变实际边界输入数量和端口关系。该问题可以通过 Pattern 变体或等价的端口建模方式覆盖，不属于框架阻塞。

正式设计不能只依据“边界输入数组的第几个元素”推断语义，必须把每个捕获 Tensor 与原算子端口建立明确关系。

---

## 6. 四种冻结模式的可行性

### 6.1 公共要求

| 冻结条件 | 新框架能力 | 结论 |
|---|---|---|
| 平台信息必须成功获取；只有 P 额外要求 FixPipe | `PlatformInfoManager` 可在 Meet 中只读查询；失败统一拒绝，能力位只参与 P 分类 | Go |
| Conv 类型限定为三种旧类型 | Pattern 类型或匹配后 `GNode` 类型可判断 | Go |
| Tail 限定为 `BiasAdd/Add` | Pattern 可表达 | Go |
| Conv 与 Tail 必须是直接数据边 | Pattern 按直接端口连接表达，中间存在其他节点时不会命中精确结构 | Go |
| Tail 恰好有两个有效数据输入 | 可从匹配节点读取输入来源并检查数量和有效性 | Go |
| Conv 输入和 bias 候选输入必须能唯一识别 | 可按 Tail 端口及来源节点检查；有歧义时由 `MeetRequirements()` 拒绝 | Go |
| Conv 已有 bias 时不融合 | 可检查对应输入来源是否存在 | Go |
| Conv 仅由当前 Tail 消费 | 可检查输出消费者；Pattern 自包含也能形成保护 | Go |
| Conv 必要输入存在 | 可读取各输入来源和 Tensor 描述 | Go |
| Tail 固定输入顺序，交换顺序不融合 | 可使用端口对应的 Pattern 表达固定顺序，并在匹配或判定阶段拒绝交换顺序 | Go |
| BiasAdd 必须是一维 `[Cout]` 且 data-format 通道语义一致 | 可读取 bias/Conv 输出描述和 `data_format`，按真实 IR 确定通道轴和 Cout | Go |
| Add 实际广播只能作用于 Conv 输出通道轴 | 可读取两输入/output 逻辑 shape 和 format，在 Meet 中执行右对齐广播及通道轴比较 | Go |
| Tail dtype 提升、输出 dtype 和数值语义必须等价 | 可读取输入/output dtype；无法证明目标 Conv 等价时拒绝 | Go |
| shape 或必要描述不完整时不融合 | 可检查 shape 和必要描述；未知信息返回不融合 | Go |
| 额外中间节点、控制边或未支持的跨子图间接匹配 | 可检查来源节点、数据/控制连接；不属于精确白名单时拒绝 | Go |
| 无法完整归入 T/C/R/P 的其他图 | 由 `MeetRequirements()` 按封闭白名单拒绝，原图不变 | Go |
| 融合开关关闭不融合 | 作为系统级前置条件由外部注册/调度框架保证，本 Pass 不新增开关读取或判断 | Go（外部责任） |

### 6.2 模式 T：Variable

目标图是 `Conv -> BiasAdd <- Variable`，Tail 必须为 `BiasAdd`。

可行路径：

1. Pattern 匹配 Conv 与 BiasAdd 的端口关系；
2. 从 BiasAdd 的 bias 候选输入读取真实来源节点；
3. `MeetRequirements()` 确认该来源恰好为 `Variable`；
4. 确认 BiasAdd bias 为合法一维 `[Cout]`，其 data-format 通道和 dtype 数值语义与目标 Conv bias 等价；
5. Replacement 将原 Variable Tensor 接到等价 Conv 的逻辑 bias 输入；
6. 框架将原 BiasAdd 的所有下游或图输出改接到新 Conv 输出。

`Conv + Add + Variable` 可以在 `MeetRequirements()` 中明确拒绝。

结论：**Go**。

### 6.3 模式 C：可读取常量

#### 6.3.1 直接 Const

`GNode` 提供常量输入数据读取和 Tensor 描述读取能力，可以验证：

- 常量数据是否存在；
- 是否能够唯一取得恰好一个完整、非空的 bias Tensor；
- rank 和各维度；
- 是否包含未知或非法负维度；
- shape 逻辑元素数、dtype 单元素大小和 payload 精确字节数是否一致；
- 非一维 bias 是否为全1或恰好一个非1维，并满足至少四个维度为1；
- 三种 Conv 的逻辑通道轴和 Cout；
- Add/BiasAdd 各自的通道和 dtype 数值语义是否与目标 Conv bias 等价。

对于 Conv2D/DepthwiseConv2D，可按 Conv 输出 OriginFormat `NCHW`、`NHWC`、`HWCN` 确定通道轴和 Cout；其他
OriginFormat 安全拒绝。Conv3D 同样必须根据其合法 data/origin format 和输出 shape 确定逻辑通道轴和 Cout，不能沿用旧代码
“不检查 Conv3D Cout”的历史缺口。所有 Tail 还必须通过 v2.5 第3.6节的实际语义等价检查。

直接 Const 的 C 模式结论：**Go**。

#### 6.3.2 父图 Const 映射 Data

冻结需求把“当前图为 Data、但映射到父图 Const”归入常量模式。公开文档没有明确说明常量输入读取是否会自动穿越父子图映射，因此本调查使用独立最小实验验证实际行为。

实验在已正确挂接父子图关系的图中，从子图消费者的输入调用 `GNode::GetInputConstData()`，结果为：

- 子图 Data 映射父图 Const：读取成功，并得到与父图 Const 完全一致的数据、shape、origin shape、dtype、format 和 origin format；
- 子图 Data 映射父图普通 Data：读取失败；
- 顶层普通 Data、没有父图：读取失败。

这正好覆盖冻结需求所需的分类边界，而且调用对象是 `MeetRequirements()` 可取得的匹配节点。实现不需要复刻旧框架的父图查询流程，也不能把所有 Data 一概视为普通 Placeholder。

父图 Const 映射 C 模式结论：**Go，已由独立最小实验验证**。

分类时不能只把“常量读取最终未得到可用 payload”统一解释成普通 Data：读取成功但 Tensor 为空/不完整时仍属于 C 候选失败，
必须拒绝；只有接口明确返回 `GRAPH_NODE_WITHOUT_CONST_INPUT`，并且来源检查确认是允许的普通 Data/父图非 Const 映射时，
才可继续判断 P。其他读取错误一律拒绝。这样可以表达 SD v1.2 的“父图 Const 读取失败不能降级为 P”。

#### 6.3.3 非一维 Const 的 shape 规范化

框架允许：

- 保持 Const 源节点输出描述不变；
- 重建 Conv 后更新其 bias 输入描述；
- 设置 Conv 输出描述；
- 运行 InferShape。

第9.7节的实际 Pattern 替换使用了 `[1,1,1,1,C]` 和共享 Const，验证的是以下描述恢复机制：

- 仅在 InferShape 前设置 `[C]` 会被推导覆盖；
- InferShape 后恢复新 Conv bias 输入的完整 `[C]` 描述可以保持；
- 原 Const、共享消费者、bias 数据、连接和两个图输出均不改变。

F-05 没有证明该历史源图本身满足 v2.5 的 Add 广播等价条件，因此它只能证明“推导后恢复描述且不改变共享源”的框架能力，
不能作为高维融合正例。v2.5 的正式判定必须先在 `MeetRequirements` 中确认：shape 全1或恰好一个非1维、逻辑元素数等于 C、
payload 字节数与 dtype/元素数精确一致、目标 `[C]` 合法，并满足 Add/BiasAdd 各自的通道语义；多个非1维明确拒绝。

这些检查只需要 TensorDesc、Const Tensor 数据/大小和本地溢出安全计算，现有接口与父图 Const/F-05 探针已经分别验证了数据读取和
描述恢复两端能力。结论：**Go；F-05 关闭描述恢复机制风险，v2.5 语义白名单由只读判定保证**。

### 6.4 模式 R：Conv3D + Add + Reshape

#### 6.4.1 基础结构

`Conv3D -> Add <- Reshape` 是普通 DAG，Pattern 可以表达。匹配后能够读取：

- Conv 和 Tail 类型；
- Reshape 两个输入的来源；
- bias Const 的数据、rank 和 dtype；
- shape Data 的描述；
- Reshape 输出及 Conv3D 输出的逻辑 shape、format 和 dtype；
- Reshape 的其他消费者。

Const bias 必须唯一解析为完整、非空的静态一维 Tensor，dtype 为 fp16/fp32；shape 输入必须直接来自非 Const-backed `Data`。
直接 Const shape、父图 Const 映射 Data shape、来源不唯一或 Tensor 不完整均能在 `MeetRequirements()` 中表达为安全拒绝；
Reshape 输出还必须按实际 Add 广播规则只作用于 Conv3D 输出通道轴，且 dtype 数值语义等价。

#### 6.4.2 Reshape 没有其他消费者

Replacement 可以把 Reshape 前的 Const bias 直接接到 Conv3D，并只返回融合后 Conv3D 输出。原 Reshape 是否作为不可观察死节点存在，不影响冻结需求判定。

结论：**Go**。

#### 6.4.3 Reshape 有其他消费者

这种情况不能使用只暴露 Add 输出的简单单输出 Pattern，否则自包含检查会拒绝该冻结正例。

新框架允许把 Reshape 输出作为额外子图边界输出，并让 Replacement 同时提供：

1. 融合后 Conv3D 的输出；
2. 原或等价 Reshape 的输出。

第9.8节实际 Pattern/Replacement 实验确认：原 Add 下游可以改接到 Conv3D，Reshape 的其他消费者继续得到等价输出；两个边界输出的顺序、完整描述、bias 数据、共享来源和两条图输出路径均可保持。

结论：**Go，已由 F-06 隔离实验验证**。

#### 6.4.4 shape Data 的父图来源

冻结需求要求：

- shape 输入必须直接来自 `Data`，且没有父图映射或父图映射节点不是 `Const` 时，满足其他条件即可融合；
- shape 输入是直接 `Const` 或父图 `Const` 映射 Data 时不融合。

直接 Const 可以判断；父图 Const 映射可通过消费 shape 输入的 Reshape 节点读取常量输入来识别，第9.3节已验证该能力的正反边界。

R 模式总体结论：**Go**。

### 6.5 模式 P：FixPipe Data Placeholder

仓库中已有通过平台信息管理接口查询 SoC 能力的实例，当前迁移代码也能编译查询冻结需求统一后的能力名 `Intrinsic_fix_pipe_l0c2out`。因此以下条件可表达：

- FixPipe 能力是否存在；
- 查询失败时不融合；
- Conv 是否为 Conv2D/DepthwiseConv2D；
- bias 是否直接来自 Data；
- Data 是否一维、维度可确认且不存在未知或非法负维度。

在上述来源和平台分类之后，框架还能读取 Conv 输出与 Tail 输入/output 描述，对 BiasAdd 执行一维 `[Cout]`/data-format
检查，对 Add 执行实际右对齐广播轴和 dtype 数值语义检查；这些都是 Meet 中的只读计算，不需要 P 专用 Replacement。

普通 Data 与父图 Const 映射 Data 可通过消费 bias 输入的 Tail 节点读取常量输入来区分，第9.3节已验证正常 Const、父图非 Const
和无父图 Data 的正反边界；读取成功但 Tensor 不完整以及非 `GRAPH_NODE_WITHOUT_CONST_INPUT` 的错误必须直接拒绝，不能进入 P。

P 模式总体结论：**Go**。

### 6.6 模式总表

| 模式 | 直接拓扑 | 冻结判定 | 目标图 | 总体结论 |
|---|---|---|---|---|
| T：Variable | 可表达 | 可判断 | 可生成 input2 bias 和 `has_bias=true` 目标语义 | Go |
| C：直接 Const | 可表达 | 可判断唯一完整 Tensor、shape、payload、三种 Conv 的 Cout/通道轴及 Tail 语义 | 可生成；高维描述恢复和共享源机制已验证 | Go |
| C：父图 Const 映射 Data | 可表达为边界输入 | 来源分类已由独立实验验证 | 可生成 | Go |
| R：基础结构 | 可表达 | 可判断唯一完整 Tensor、Data shape 来源、dtype 和 Reshape 输出的 Add 通道广播 | 可生成 | Go |
| R：Reshape 有其他消费者 | 双输出 Pattern 已验证 | 可判断消费者 | 等价旁路及完整描述已验证 | Go |
| P：普通 Data Placeholder | 可表达 | 可判断 FixPipe、来源、合法一维 shape 和 Tail 通道/dtype 语义 | 可生成 input2 bias 和 `has_bias=true` 目标语义 | Go |

---

## 7. 目标图生成可行性

### 7.1 保持 Conv 类型

冻结需求不允许把旧类型 Conv 静默改成 V2 类型。虽然当前安装环境有 `Conv2DV2` 和 `Conv3DV2` 的直接 ES API，但它们不是等价替代目标。

使用 `CompliantNodeBuilder` 按原类型名重建 `Conv2D`、`DepthwiseConv2D` 或 `Conv3D`，能够满足“不要求同一节点对象，但要求类型和语义等价”的冻结要求。

### 7.2 保持原输入

兼容构建器支持按端口接入必选和可选输入，因此可以保留：

- x；
- filter；
- offset_w 等原有非 bias 输入；
- 新增的合法 bias。

风险不在框架是否支持，而在最终设计是否建立了明确端口映射。该风险可由 SD 和逐端口 UT 控制。

### 7.3 保持属性

公开 `GNode` 支持按属性名读取通用 `AttrValue`，新节点支持写入该值。第9.5和9.6节实验均确认已知名称的不同类型属性可以通过同一路径保持。

本规则需要保持的是**会影响 Conv 计算语义或冻结特性的属性**，不是任意未知元数据。权威来源按以下顺序确定：

1. 当前安装环境中三种旧类型 Conv 的真实 IR；
2. 同仓 Conv 公共工具和已运行的成熟新框架 Pass 所使用的兼容语义属性；
3. 冻结需求明确依赖的特性信息。

当前证据得到的最小语义集合是：

| Conv 类型 | 真实 IR 属性 |
|---|---|
| Conv2D | `strides`、`pads`、`dilations`、`groups`、`data_format`、`offset_x` |
| DepthwiseConv2D | `strides`、`pads`、`dilations`、`data_format`、`offset_x`；不声明 `groups` |
| Conv3D | `strides`、`pads`、`dilations`、`groups`、`data_format`、`offset_x` |

此外，仓库 Conv 公共工具明确读取 `_op_impl_mode_enum`，它会影响实现精度选择，属于应“存在则复制”的兼容语义属性；
`padding`、`auto_pad` 作为同仓兼容读取项，其处理已在 SD v1.2 的封闭属性策略中固定。融合后还必须按目标环境设置合法的 bias 标识。

首轮实验中的 `fusion_op_list` 实际用于 FixPipe/PostCube，而没有证据表明它是这三种旧 Conv 的输入计算属性；实验自造的哨兵属性更不是产品语义。因此两者不能用来要求本 Pass 枚举并复制所有未知属性，也不能据此拒绝冻结正例。C04、split_w、inner batch、load2d、DMA 等特性在本仓主要由后续 tiling/kernel 根据 Tensor 描述、平台和编译选项决定，目前没有证据要求在 Conv 上复制同名私有属性。

结论：框架属性保持路径为 **Go**。正式实现必须逐类型使用真实 IR，保留上述语义属性并用 UT 验证；首轮探针所针对的
当时实现曾遗漏 `_op_impl_mode_enum`，该历史观察只证明框架不会自动复制未列属性，不作为当前 v2.5 实现结论。

### 7.4 保持 Tensor 描述

公开接口能够读取和更新完整 Tensor 描述，包括：

- shape；
- dtype；
- format；
- origin shape；
- origin format。

技能的通用模板要求 Replacement 调用 InferShape；其 Pattern 手册进一步限定“注册在 InferShape 后的 Pass 需要自行调用”，而同技能的 QuantBatchMatmul 示例在 `kCompatibleInherited` 阶段选择直接恢复完整输入/输出描述、不调用通用 InferShape。三者说明最终选择必须结合注册阶段和目标算子推导能力，不能只机械套用一个模板。F-05 等探针已覆盖 InferShape 路径；SD v1.2 已据此固定调用 InferShape 并在必要时恢复权威描述的方案。

无论采用哪条路径，替换完成后都必须保持冻结需求要求的输入/输出语义；InferShape 无法保证 format/origin 信息时，应在可靠时点显式恢复完整描述。

第9.6节用真实 IR 分别验证 Conv2D、DepthwiseConv2D、Conv3D，覆盖 x、filter、bias、`offset_w` 和 output。每个描述均逐项检查 shape、origin shape、dtype、format、origin format；在“仅构图”“构图后更新”“InferShape 不恢复”“InferShape 后恢复”和“实际 Pattern 匹配替换”五条路径上均保持，装置修正后连续两次结果一致。因此框架具备完整描述保持能力。

第9.5节曾观察到 `offset_w` origin shape 从 `[1,1,1,16]` 变为 `[16]`。该探针使用的是人为设置、且与当前正式 UT 和实际旧 Conv `offset_w` 约定不一致的描述，能够提示“UT 不应只检查连边”，但不足以证明产品合法输入存在框架缺陷。F-07 的框架风险据此关闭；当前实现仍需用合法 `offset_w` 描述逐字段验收。

### 7.5 保持 Tail 的所有下游和图输出

匹配子图边界记录原 Tail 的外部输出。Replacement 返回对应 Conv 输出后，框架负责改接外部消费者。

框架支持一个输出连接多个消费者，也支持图输出边界，所以以下冻结要求具有实现路径：

- Tail 有多个下游时全部改接；
- Tail 为图输出时改为 Conv 输出；
- Tail 被删除；
- 对外输出顺序保持。

仍需通过拓扑 UT 验证，不能只检查 Tail 节点数量。

### 7.6 `has_bias` 语义

冻结需求 v2.5 要求融合后同时建立合法 bias input2 连接和 `has_bias=true` 语义状态，不限定必须沿用旧实现的某个 API。
新框架可以用等价的属性接口表达该状态，但不能只建立输入边而省略 bias 标识。

当前仓库中已有设置相关 bias 标识属性的做法，说明框架允许表达。最终应以 Conv IR 和下游识别逻辑为准，并通过 UT 同时检查输入和必要属性。

---

## 8. 注册、执行阶段与 CMake

### 8.1 当前真实 CMake 配置

调查确认：

- `conv/conv2d_v2/op_graph/CMakeLists.txt` 通过目录级机制收集图插件源文件；
- `conv/conv2d_v2/tests/ut/op_graph/CMakeLists.txt` 自动收集该目录 UT；
- 实际构建日志已经显示 `biasadd_conv_fusion_pass.cpp`、`conv2d_to_conv2dv2_fusion_pass.cpp` 和两个 UT 文件同时被收集。

实际配置与用户说明一致。迁移该 Pass 和补充 UT 不需要修改 CMake。

### 8.2 与相邻 Pass 独立共存

两个源文件可以在同一图插件目标中独立编译，运行探针已经证明“代码实体可以共存”。

需要区分编译共存和运行时调度共存。只读调查确认：

- 当前 BiasAdd-Conv 源文件通过 `REG_FUSION_PASS` 注册在 `kCompatibleInherited`；
- 新框架的 `DecomposePass` 必须通过 `REG_DECOMPOSE_PASS` 产生注册器，才能进入自动调度；
- 相邻 `conv2d_to_conv2dv2_fusion_pass.h/.cpp` 没有 `REG_DECOMPOSE_PASS` 或其他注册声明；
- 仓库中除相邻实现和其 UT 外，没有代码构造或调度该转换 Pass；
- 相邻 UT 与 BiasAdd-Conv UT 都是直接实例化各自 Pass 并调用 `Run()`，不能代表正式调度顺序；
- 编译对象交叉检查显示，BiasAdd-Conv 和同类 Conv3D 转 V2 对象含 `PassRegistrar`，Conv2D 转 V2 对象不含；
- 同类 `Conv3D -> Conv3DV2` 实现明确使用 `REG_DECOMPOSE_PASS(...).Stage(kCompatibleInherited)`，进一步证明 CMake glob 只负责编译，不会自动注册 Pass。

因此，按当前分支和公开框架接入方式，相邻转换 Pass 不进入自动调度，两个 Pass 不存在实际执行顺序，不能通过手工依次调用制造一个并不存在的产品调度实验。该风险按当前分支条件关闭。

关闭边界：如果未来相邻 Pass 增加注册声明，或者产品外部代码明确手工调度该类，必须重新打开顺序风险，并使用正式 Stage 或外部调度机制保证顺序；仍不得依赖文件名、glob、链接顺序，也不得修改用户禁止修改的相邻文件。

### 8.3 融合开关

对旧 BiasAdd-Conv Pass 的定向检查得到：

- `DefinePatterns()`、`Fusion()`、参数检查和平台检查中均没有读取融合开关、Pass 配置或编译选项；
- 旧源码中出现的 `Switch` 是计算图中的同名算子类型，用于追溯常量来源，不是融合规则的启停开关；
- 旧 Pass 通过 `REG_PASS("AABiasaddConvFusion", ..., FORBIDDEN_CLOSE)` 注册；
- 旧框架的 `ForbiddenClosedPass` 集合中也明确包含 `AABiasaddConvFusion`。

这表明旧实现中的开关策略属于注册/调度层，而不是融合业务逻辑。`FORBIDDEN_CLOSE` 还说明该规则在旧框架中不能通过普通的单 Pass 开关关闭；冻结需求中的“关闭融合开关不融合”应理解为更上层的系统级前置条件，例如全局不调度融合规则。

本次迁移的处理结论：

1. 不在 `Patterns()`、`MeetRequirements()` 或 `Replacement()` 中增加自定义开关代码；
2. 不把开关状态加入本 Pass 的类级 UT；
3. 冻结需求中的开关条目继续保留，但责任归属为外部注册/调度框架；
4. 如果产品集成阶段要求验证全局关闭行为，应由集成测试验证，而不是由本 Pass 模拟外部开关；
5. 融合开关不作为 SD v1.2 或本 Pass 实现的前置阻塞项。

---

## 9. UT 框架可行性

### 9.1 可以验证的内容

当前 op-graph UT 基础设施能够：

- 使用 ES API 或 `CompliantNodeBuilder` 构造图；
- 构造旧类型 Conv、BiasAdd/Add、Variable、Const、Data 和 Reshape；
- 构造可选输入和多消费者拓扑；
- 注入平台能力查询结果；
- 运行 `PatternFusionPass`；
- 检查节点类型、节点数量、输入来源、属性和 Tensor 描述；
- 检查融合成功或图保持不变。

因此，冻结需求绝大多数 T/C/R/P 正反例可以在当前 UT 框架中实现。

### 9.2 运行探针结果

执行命令：

```bash
bash build.sh --opgraph -u --ops=conv2d_v2
```

实际结果：

- 配置和编译成功；
- 目标 Pass 与相邻 Pass 同时编译；
- `nn_op_graph_ut` 成功运行；
- 共运行 27 个测试，全部通过；
- 其中 BiasAdd-Conv 测试 23 个，相邻转换 Pass 测试 4 个。

该结果只证明：

- 当前环境、ES 构建、BiasAdd-Conv Pass 注册声明编译和 UT 运行链路可用；
- 当前代码能够被新框架接受；
- CMake 自动收集与用户说明一致。

上述 27 个现有 UT 的运行结果本身不证明：

- 23 个现有测试与冻结需求一致；
- 冻结需求已经完整覆盖；
- 当前实现不存在误融合或漏融合；
- 属性、format、父图 Const 映射和 Pass 顺序已经正确。

例如，现有测试中存在名为 `conv3dAddReshapeBothConstSuccess` 的成功用例，而冻结需求明确要求 `Const bias + Const reshape shape` 不融合。这再次说明现有 UT 通过不能替代下一阶段的行为差异审查。

### 9.3 独立实验一：父图 Const 映射识别

实验目的：只验证新框架公开接口能否区分以下三种输入，不验证融合规则本身：

1. 子图 Data 映射父图 Const；
2. 子图 Data 映射父图普通 Data；
3. 顶层普通 Data，没有父图映射。

隔离措施：

- 当时的探针源码、可执行文件和编译中间产物位于 `/tmp/biasadd_parent_const_probe.WW2ZDy/`；源码现已保存到第13.8节记录的仓库内非 CMake 收集目录；
- 只链接当前 CANN 环境的公开头文件和库；
- 运行时不加入仓库、不进入任何 CMake glob、不注册 Pass；保存后的源码仍不属于 CMake glob；
- 不调用或修改当前 BiasAdd-Conv 实现、UT 和相邻 Pass；
- 仓库内保存调查报告和可复核源码，不保存构建产物。

实验图包含已挂接到父节点的真实子图，子图 Data 使用父输入索引 `0`，消费者通过输入 `0` 读取常量。连续两次独立运行得到相同结果：

| 场景 | `GetInputConstData(0, tensor)` | Tensor 大小 | 判定 |
|---|---:|---:|---|
| 子图 Data 映射父图 Const | `GRAPH_SUCCESS`（0） | 8 字节；数据和完整关键描述与父 Const 一致 | 常量模式 |
| 子图 Data 映射父图普通 Data | `50331648`（失败） | 0 | 普通 Data |
| 顶层普通 Data、无父图 | `50331648`（失败） | 0 | 普通 Data |

实验进程退出码为 `0`，三项内部断言均为 `true`；成功场景还校验了数据、shape、origin shape、dtype、format 和 origin format。运行时出现的 `DrvMngGetConsoleLogLevel failed. (ret=4)` 是运行环境的驱动日志级别查询提示，不影响图接口返回值、Tensor 内容校验或进程退出结果。

实验结论：**能力验证通过**。在 `MeetRequirements()` 已取得消费节点的前提下，可直接读取对应输入的常量数据来区分父图 Const 映射与普通 Data，无需在实现中手工复刻旧框架的父图遍历 API。F-01 可以关闭。

实验边界：该结果只证明输入来源分类能力可行，不证明当前迁移代码已经正确调用此接口，也不替代后续 C/R/P 行为 UT。

### 9.4 只读调查二：相邻 Pass 调度接入与顺序

调查目的：先确认两个 Pass 是否真实进入同一自动调度链；只有确实共同调度时，运行顺序探针才有意义。

调查结果：

| 检查项 | BiasAdd-Conv | Conv2D 转 Conv2DV2 |
|---|---|---|
| Pass 基类 | `PatternFusionPass` | `DecomposePass` |
| 当前源码注册 | `REG_FUSION_PASS(...).Stage(kCompatibleInherited)` | 无 `REG_DECOMPOSE_PASS` 或其他注册 |
| 编译对象中的注册器 | 有 `PassRegistrar` | 无 `PassRegistrar` |
| 当前 UT 调用方式 | 直接实例化并调用 `Run()` | 直接实例化并调用 `Run()` |
| 自动调度状态 | 已接入 | 未接入 |

补充证据：

- `add_graph_plugin_sources()` 只通过 glob 收集并编译源文件，不会根据类名自动注册 Pass；
- 新框架公开的 `DecomposePass` 接入方式是 `REG_DECOMPOSE_PASS`；
- 同仓同类 `Conv3D -> Conv3DV2` 使用 `REG_DECOMPOSE_PASS(...).Stage(kCompatibleInherited)`；
- 仓库全量定向搜索未发现相邻转换类在实现和 UT 之外被构造或调度；
- 当前编译对象进一步确认：相邻对象只有类实现和 RTTI，没有注册器符号。

调查结论：**F-03 按当前分支条件关闭**。当前自动调度中只有 BiasAdd-Conv，不存在两个 Pass 的实际先后顺序；手工依次调用会制造产品调度中不存在的场景，因此不运行该探针。

重新打开条件：相邻 Pass 后续增加注册，或外部产品代码明确实例化并调度该类。届时必须重新验证正式调度顺序，不能依赖文件名、glob 或链接顺序。

### 9.5 独立实验三：Conv 属性和特性保持

实验目的：一次只验证以下两件事，不把少量样例误称为“全量属性已经证明”：

1. 当前 BiasAdd-Conv Replacement 实际会保持哪些已设置的输入、属性和 Tensor 描述；
2. 新框架能否在已知属性名称时，用同一条通用路径复制不同类型的属性值。

隔离措施：

- 当时的源码、目标文件和可执行文件位于 `/tmp/biasadd_conv_attr_probe.Jx6FPA/`；源码现已保存到第13.10节记录的仓库内非 CMake 收集目录；
- 运行时不加入仓库、不修改任何 CMake、不注册额外 Pass；保存后的源码仍不属于 CMake glob；
- 探针链接当前分支已构建的 BiasAdd-Conv Pass，并直接调用该 Pass；
- 不修改生产 C++、正式 UT 和相邻 Pass；
- 仓库内保存调查报告和可复核源码，不保存构建产物。

为了防止把构图器中间句柄的问题误判为 Pass 问题，探针在 `BuildAndReset()` 后重新取得最终图中的真实 Conv 节点，写入受检 Tensor 描述，并在运行 Pass 前逐字段自检。两组场景的融合前自检均为 `true`，标准属性和扩展属性也都确认存在。

实验场景：

| 场景 | Conv 配置 | 重点检查 |
|---|---|---|
| baselineConv2D | 普通 Conv2D，`groups=1`，无 `offset_w` | 标准属性、扩展属性、x/filter/output 完整描述、融合后输入来源 |
| groupOffsetFeatureConv2D | group Conv2D，`groups=2`，Cin 与 Cout 不同，带 `offset_w` | 上述项目，加 input 3 来源及完整描述 |
| genericKnownNameCopy | 两个独立 GNode，不运行融合 Pass | 用通用 `AttrValue` 按已知名称复制整数、布尔、字符串列表；故意遗漏未知哨兵属性 |

受检标准属性为 `strides`、`pads`、`dilations`、`groups`、`data_format`、`offset_x`。扩展探针包括 `_op_impl_mode_enum`、`fusion_op_list`，以及用于确认未知名称不会自动继承的实验哨兵属性。Tensor 描述逐项比较 shape、origin shape、dtype、format 和 origin format；输入连接还比较来源节点名称和来源输出端口。

完成装置自检修正后连续三次运行，关键结果一致：

| 检查项 | baselineConv2D | groupOffsetFeatureConv2D |
|---|---|---|
| 融合及 BiasAdd 删除 | 成功 | 成功 |
| x/filter/bias 来源及端口 | 保持 | 保持 |
| `offset_w` 来源及端口 | 不适用 | 保持 |
| 6 个标准属性 | 保持 | 保持 |
| `_op_impl_mode_enum` | 丢失 | 丢失 |
| `fusion_op_list` | 丢失 | 丢失 |
| x/filter/output 完整描述 | 保持 | 保持 |
| `offset_w` 完整描述 | 不适用 | **未保持**：origin shape 从 `[1,1,1,16]` 变为 `[16]` |

通用复制对照结果：已知名称的整数、布尔和字符串列表属性均保持；故意不在名称清单中的未知哨兵属性没有自动出现在目标节点。进程最终退出码为 `0`，`apparatusAndObservedResultsValid=true`。运行时的 `DrvMngGetConsoleLogLevel failed. (ret=4)` 仍只是当前环境的日志级别查询提示，不影响内部断言和退出结果。

经真实 IR 和仓库使用点复核后，本实验应按以下边界解释：

1. **框架支持按已知名称通用复制属性值**，因此不存在属性值类型层面的阻塞；
2. 探针所针对的当时实现不会自动继承未列名属性；其中 `_op_impl_mode_enum` 是 Conv 公共工具实际读取的实现精度属性，
   当时遗漏它是有效的历史观察，但不据此判断当前 v2.5 实现状态；
3. `fusion_op_list` 的仓库使用点属于 FixPipe/PostCube，没有证据表明它是三种旧 Conv 的输入计算属性；实验哨兵属性也不是产品语义。它们只证明“未知属性不会自动继承”，不能推出“必须复制任意未知属性”；
4. `offset_w` 的异常 origin shape 来自人为构造的非代表性描述，只能提示后续 UT 必须逐字段检查，不能单独认定合法产品图存在框架缺陷；
5. 本实验否定了“当前实现自动全量继承”这一假设，但不能单独确定正确的语义属性集合。该集合已经由真实 IR、同仓 Conv 工具和第二轮实验进一步收敛，见第7.3和9.6节。

### 9.6 独立实验四：真实 Conv 语义属性和完整描述保持

实验目的：在不运行或修改当前 BiasAdd-Conv Pass 的前提下，直接验证新框架能否按产品所需方式重建三种旧类型 Conv，并区分以下四条处理路径：

1. 构图前设置描述，不调用 InferShape；
2. `BuildAndReset()` 后设置描述，不调用 InferShape；
3. 调用 InferShape，不额外恢复描述；
4. 调用 InferShape 后显式恢复描述。

在上述构造路径之外，实验还定义了一个不参与生产构建的最小 `PatternFusionPass`：匹配“旧类型 Conv -> 实验 Tail”，Replacement 生成同类型 Conv，随后由框架真实执行匹配、子图替换、Tail 删除和图输出改接。这样可以避免只验证 `EsGraphBuilder`、却遗漏正式 Pattern 替换阶段。

隔离措施：

- 当时的源码、目标文件和可执行文件位于 `/tmp/biasadd_conv_semantic_probe.wc7wuU/`；源码现已保存到第13.11节记录的仓库内非 CMake 收集目录；
- 探针只链接当前环境的新框架、算子原型和 InferShape 注册库，不链接当前 BiasAdd-Conv Pass；
- 运行时不加入仓库、不修改 CMake、不注册额外 Pass；保存后的源码仍不属于 CMake glob；
- 不修改生产 C++、正式 UT 和相邻 Pass；仓库内保存调查报告和可复核源码，不保存构建产物。

实验严格按当前安装环境的真实 IR 区分三种 Conv：DepthwiseConv2D 不声明 `groups`；Conv2D 和 Conv3D 使用 `groups=2`；2D/3D 的 strides、pads、dilations 和数据格式分别采用相应维度。受检属性包括真实 IR 属性、`_op_impl_mode_enum`、`padding`、`auto_pad` 和融合目标所需 bias 标识。输入覆盖 x、filter、bias、合法的一维 `offset_w`，并检查 output。

每个 Tensor 描述逐字段比较 shape、origin shape、dtype、format、origin format。实验矩阵为 3 种 Conv × 5 条路径，共 15 个场景：

| Conv 类型 | 构图前设置、无推导 | 构图后设置、无推导 | 推导、不恢复 | 推导后恢复 | 实际 Pattern 替换 |
|---|---|---|---|---|---|
| Conv2D | 属性、5 个描述均保持 | 均保持 | 均保持 | 均保持 | Pass 成功，Tail 删除，属性和描述均保持 |
| DepthwiseConv2D | 属性、5 个描述均保持 | 均保持 | 均保持 | 均保持 | Pass 成功，Tail 删除，属性和描述均保持 |
| Conv3D | 属性、5 个描述均保持 | 均保持 | 均保持 | 均保持 | Pass 成功，Tail 删除，属性和描述均保持 |

实际 Pattern 路径第一次运行时，探针按固定名称 `replacementConv` 查找替换节点；框架实际将节点命名为 `replacementConv0/1/2`，因此装置误报属性和描述丢失。改为按 Conv 类型定位最终节点后，15 个场景连续两次总结果均为 `allRequiredPathsPassed=true`，进程退出码为 `0`。这是探针定位错误，不是框架失败。运行时 `DrvMngGetConsoleLogLevel failed. (ret=4)` 是当前环境的日志级别查询提示，不影响内部断言和退出结果。

实验结论：

1. 新框架能够按三种真实 IR 重建原类型 Conv；
2. 已知语义属性可保持，DepthwiseConv2D 的 IR 差异可正确表达；
3. x、filter、bias、`offset_w`、output 的完整 Tensor 描述可跨实际 Pattern 子图替换保持；
4. InferShape 不是本规则的框架阻塞项；SD v1.2 已要求调用并在必要时恢复权威描述；
5. F-02 和 F-07 的框架可行性风险关闭。当前迁移实现仍需核查 `_op_impl_mode_enum`、逐类型 IR 和完整描述更新，这属于实现差异与 UT 验收。

实验边界：该实验确认的是框架能力和一条可行构造路径，不等于当前 Pass 已经满足冻结行为，也不替代后续 dtype/format、group、特性和完整行为矩阵 UT。

### 9.7 独立实验五：F-05 高维 Const bias 描述恢复与共享源

实验目的：验证一个已经通过语义白名单判定的高维 Const 候选在 Replacement 中规范化时，新 Conv bias 输入看到 `[C]`，而共享
Const 的其他消费者仍看到原高维描述和数值。该实验验证新框架的描述恢复与共享源保持能力，不负责证明实验源图属于 v2.5 融合白名单。

实验图：

```text
Conv2D -> Add <- Const [1,1,1,1,C]
                   |
                   +-> Identity -> 第二个图输出
```

本轮历史探针选择 `Add`，令 `C == Cout == 8`，使用 fp32 和静态描述。按照 v2.5 复核后，该图不能仅凭这些条件证明 Add
实际广播只作用于 Conv 通道轴，因此**不是 v2.5 语义融合正例**。探针仍可作为机制实验：它定义临时 `PatternFusionPass`，真实执行
匹配、替换、Add 删除和两个图输出改接，两条路径除规范化时点外完全相同：

1. `preInferNormalizeOnly`：InferShape 前将新 Conv bias 输入设置为 `[C]`，推导后不恢复；
2. `postInferNormalizeRestore`：执行同样的 InferShape，并在推导后恢复新 Conv bias 输入的完整 `[C]` 描述。

逐项检查 Pass 状态、Tail 删除、Conv bias shape/origin shape、Const 输出完整描述、共享 Identity 输入/输出完整描述、bias 数据、两条来源连接和两个图输出。完整描述包括 shape、origin shape、dtype、format、origin format。

装置编译成功；连续两次运行结果一致：

| 检查项 | InferShape 前规范化、之后不恢复 | InferShape 后恢复 `[C]` |
|---|---|---|
| Pass 与 Add 删除 | 成功 | 成功 |
| 新 Conv bias 输入 | **不是 `[C]`** | `[C]` |
| 原 Const 输出 | 保持 `[1,1,1,1,C]` | 保持 `[1,1,1,1,C]` |
| 共享消费者描述 | 保持 | 保持 |
| bias 数值和连接 | 保持 | 保持 |
| 两个图输出 | 保持 | 保持 |
| 路径结果 | 失败对照 | 通过 |

两次进程总结果均为 `frameworkPathAvailable=true`，退出码为 `0`。这说明：

1. InferShape 会覆盖此前设置的新 Conv bias `[C]` 描述；
2. InferShape 后恢复 `[C]` 可以同时保持共享 Const、共享消费者、数据、连接和图输出，F-05 的描述恢复机制风险关闭；
3. 实验没有核验 Add 实际输出 shape、通道轴和 dtype 数值语义，不能证明该输入图应融合，也不能放宽 v2.5 的高维 Const 或 Add 白名单；
4. 正式 Pass 必须先在 `MeetRequirements` 中通过 v2.5 的广播、元素数、payload、dtype、format 和 Cout 检查，才可在 Replacement 中
   使用此恢复路径；当前实现是否满足该顺序，应由复审后的 v2.5 实现差异和正式 UT 判断；
5. 本轮只验证一个固定顺序的机制样本，不替代 rank、全1、多个非1维、父图 Const 映射、其他 dtype/format 和交换顺序反例的完整 UT。

实验源码、运行脚本、复现方法和原始关键输出已经保存到第13.12节列出的非 CMake 收集目录。运行时 `DrvMngGetConsoleLogLevel failed. (ret=4)` 仍只是环境日志提示，不影响断言和退出码。

### 9.8 独立实验六：F-06 R 模式多消费者与多输出边界

实验目的：验证冻结需求第6.2和8.2节要求的结果能否同时成立：`Conv3D + Add + Reshape` 完成融合，且 Reshape 的另一个消费者继续获得等价 Reshape 输出。

实验图：

```text
Const bias --\
              > Reshape --+--> Add <-- Conv3D
Data shape --/            |      |
                          |      +--> 图输出 0
                          +--> Identity --> 图输出 1
```

本轮使用合法静态 Conv3D 描述、一维 fp32 Const bias 和普通 Data shape。Reshape 同时连接 Add 和 Identity。探针比较两条实际 `PatternFusionPass` 路径：

1. `singleOutputControl`：Pattern 只暴露 Add 输出；
2. `multiOutputPattern`：Pattern 依次暴露 Add、Reshape 输出，Replacement 依次返回融合后 Conv3D、等价 Reshape 输出。

Replacement 从匹配边界读取每个输入实际进入的节点类型和端口，显式建立 x、filter、bias、shape 的语义映射，不依赖边界输入容器的偶然顺序。本探针只隔离多输出映射能力，不调用 InferShape；它从已经完成推导的匹配节点复制完整 TensorDesc。正式实现是否调用 InferShape，仍由 SD 根据注册阶段和完整行为决定。

装置编译成功；一键脚本连续两次运行结果一致：

| 检查项 | 单输出对照 | 双输出路径 |
|---|---|---|
| Pattern 自包含 | 不满足 | 满足 |
| 框架行为 | 未进入 MeetRequirements，返回 GRAPH_NOT_CHANGED，原图不变 | Pass 成功 |
| 边界输出数量 | 未进入 Replacement | 2 |
| Add | 保留 | 删除 |
| Conv3D bias 来源 | 原图无 bias | Reshape 前 Const |
| Identity 输入 | 原 Reshape | 等价 Reshape |
| bias 数据和共享来源 | 保持 | 保持 |
| Conv/Reshape/Identity 完整描述 | 保持 | 保持 |
| 两条图输出路径 | 保持 | 保持 |

两次进程总结果均为：

```text
singleOutputControlPassed=true
multiOutputProbePassed=true
frameworkPathAvailable=true
```

退出码均为 `0`。这说明：

1. 只暴露 Add 的单输出 Pattern 无法匹配 R 多消费者正例，Pass 正常返回 `GRAPH_NOT_CHANGED`；正式 Pass 若只有该 Pattern，会漏融合冻结正例，因此必须补充暴露 Reshape 输出的多输出 Pattern；
2. 把 Reshape 输出声明为第二个 Pattern 边界输出，并让 Replacement 以相同顺序提供等价 Reshape 输出，可以完成冻结目标；
3. 外部可观察语义不依赖替换节点名称。框架会给替换节点追加序号，验收必须检查类型、端口、来源、消费者和描述，不能按固定名称判断；
4. F-06 的框架可行性风险关闭；R 模式其余融合条件、固定 Tail 顺序正例及交换顺序反例、fp16/fp32、父图 Const shape
   拒绝等仍属于后续正式行为 UT，而不是本探针结论。

实验源码、运行脚本、复现方法和关键输出已经保存到第13.13节列出的非 CMake 收集目录。运行时 `DrvMngGetConsoleLogLevel failed. (ret=4)` 是当前环境日志级别查询提示，不影响断言或退出码。

---

## 10. 已识别的框架风险

### 10.1 F-01：父图 Const 映射识别（已关闭）

| 项目 | 内容 |
|---|---|
| 状态 | Closed，新框架公开接口能力已由独立实验确认 |
| 严重性 | Critical |
| 影响模式 | C、R、P |
| 影响行为 | 同一个 Data 可能被错误归类为常量、Placeholder 或 R 的 shape Data |
| 当前证据 | 第9.3节三组对照实验连续运行两次，父图 Const 成功且数据与关键描述一致，父图非 Const 与无父图 Data 均失败 |
| 不能接受的处理 | 无法判断时把所有 Data 当普通 Placeholder，或把冻结正例静默改为不融合 |
| 迁移结论 | 在消费节点上读取对应输入的常量数据；成功则按可读取常量分类，失败后再按普通 Data 等其他白名单模式判断 |
| 后续要求 | 在正式行为 UT 中覆盖 C、R、P 对该分类能力的使用；这属于实现验收，不再是框架可行性阻塞项 |

该风险已关闭，不再是 v2.5 规范复审的可行性阻塞项。

### 10.2 F-02：Conv 计算语义属性和特性保持（框架风险已关闭）

| 项目 | 内容 |
|---|---|
| 状态 | Closed as framework risk；当前实现须在复审后按 v2.5 重新核查 |
| 严重性 | Critical |
| 影响模式 | T、C、R、P 全部 |
| 影响行为 | 融合后卷积可能改变 group、切分、DMA、load2d、C04 或其他特性语义 |
| 当前证据 | 真实 IR 给出三种 Conv 的标准属性边界；Conv 公共工具给出 `_op_impl_mode_enum` 等兼容语义证据；第9.6节的 15 场景实验确认这些已知语义属性可跨构图、InferShape 和实际 Pattern 子图替换保持 |
| 安全边界 | 必需 IR 属性缺失、值读取失败或类型不合法时不融合；有 IR 默认值的可选属性按默认语义处理；未知无关元数据不作为拒绝条件 |
| v2.5 实现验收 | 按 Conv 类型核查真实 IR、封闭语义属性、bias 标识和完整描述；用代表性 group/dtype/format/特性 UT 验收 |

这里的“关闭”只表示新框架有可行路径，不表示当前迁移代码已正确。也不使用“全量复制未知属性”作为目标；真正目标是完整保持可观察计算语义。

### 10.3 F-03：与 Conv2D 转 V2 Pass 的顺序（当前分支条件关闭）

| 项目 | 内容 |
|---|---|
| 状态 | Closed for current branch；重新打开条件见第9.4节 |
| 严重性 | Critical |
| 影响模式 | Conv2D 的 T/C/P 正例 |
| 影响行为 | 转换 Pass 先运行后，本 Pass 无法匹配旧类型 Conv2D |
| 当前证据 | 相邻源码无注册宏，仓库无外部调度引用，编译对象无 `PassRegistrar`；CMake 只编译不注册；同类 Conv3D Pass 使用显式注册 |
| 不能接受的处理 | 依赖源文件名、glob 顺序或链接顺序作为稳定保证 |
| 当前结论 | 相邻 Pass 不进入当前自动调度，因此不存在实际顺序冲突，也不应制造手工顺序实验 |
| 重新打开条件 | 相邻 Pass 增加注册，或外部产品代码明确实例化并调度该类 |

### 10.4 F-04：融合开关归属（已关闭）

| 项目 | 内容 |
|---|---|
| 状态 | Closed，不是本 Pass 代码阻塞项 |
| 严重性 | 不适用；归属外部注册/调度框架 |
| 影响模式 | 全部 |
| 当前证据 | 旧 Pass 业务代码无开关判断；注册标记为 `FORBIDDEN_CLOSE`；旧框架禁止关闭集合包含 `AABiasaddConvFusion` |
| 迁移结论 | 本 Pass 不读取或模拟开关；系统级关闭行为由外部框架和集成测试负责 |
| 需求处理 | “开关关闭不融合”继续保留为系统级前置条件，不改变 T/C/R/P 行为 |

### 10.5 F-05：高维 bias 描述恢复与共享源（机制风险已关闭）

| 项目 | 内容 |
|---|---|
| 状态 | Closed as description-restoration framework risk；不判定历史输入图为 v2.5 正例 |
| 严重性 | High |
| 影响模式 | C 的非一维 Const |
| 影响行为 | Conv 看不到 `[C]`，或共享 Const 的其他消费者被错误改变 |
| 当前证据 | 第9.7节实际 Pattern 实验确认：InferShape 前规范化会被覆盖；推导后恢复 `[C]` 可保持原 Const、共享消费者、数据、连接和两个图输出，连续两次通过；实验未证明 Add 广播语义等价 |
| 框架可行路径 | 构建并推导 replacement graph 后，在可靠时点恢复新 Conv bias 输入的完整 `[C]` 描述；不修改共享 Const 输出描述 |
| v2.5 实现验收 | Meet/FusionPlan 先完成 Add/BiasAdd 通道语义、shape、逻辑元素数和 payload 精确检查；Replacement 再使用恢复机制；复审后重新生成实现差异并用正式 UT 验收 |

### 10.6 F-06：R 模式多输出边界映射（框架风险已关闭）

| 项目 | 内容 |
|---|---|
| 状态 | Closed as framework risk；当前实现路径待正式 UT 验收 |
| 严重性 | Medium |
| 影响模式 | R 中 Reshape 有其他消费者 |
| 影响行为 | 其他消费者丢失、错接到 Conv，或输出描述改变 |
| 当前证据 | 第9.8节实际 Pattern/Replacement 实验连续两次证明两个输出与两类外部路径一一对应；完整描述、bias 数据、共享来源和图输出路径保持 |
| 框架可行路径 | Pattern 依次暴露 Add、Reshape 输出；Replacement 依次返回 Conv3D、等价 Reshape 输出；边界输入按实际目标节点类型和端口建立语义映射 |
| 安全边界 | 只暴露 Add 的 Pattern 无法匹配 R 多消费者正例；正式 Pass 不能只有该 Pattern，否则会把冻结正例漏判为不融合 |
| 当前实现待办 | 用正式 R 模式 UT 覆盖多消费者、固定 Tail 顺序正例、交换顺序反例、fp16/fp32、父图 Const shape 拒绝和完整描述 |

### 10.7 F-07：可选输入完整 Tensor 描述保持（框架风险已关闭）

| 项目 | 内容 |
|---|---|
| 状态 | Closed as framework risk；当前实现路径待专项 UT 验收 |
| 严重性 | High |
| 影响模式 | 任何带合法 `offset_w` 的 T、C、R、P 图 |
| 当前证据 | 第9.6节对三种 Conv 的合法一维 `offset_w` 在四条构造/推导路径和实际 Pattern 替换中逐字段验证，shape、origin shape、dtype、format、origin format 均保持，装置修正后连续两次通过 |
| 首轮异常的解释 | 第9.5节使用的 `[1,1,1,16]` origin shape 是人为非代表性输入；可作为 UT 检查完整性的提醒，不能证明合法产品输入存在框架缺陷 |
| 当前实现待办 | 使用合法 `offset_w` 图验证来源端口和五项描述；不能只检查输入边存在 |

---

## 11. 已完成的最小框架验证与后续验收边界

本次可行性调查采用“小规模、一次只验证一个能力”的方式，并始终遵守第3.4节的安全边界。

### 11.1 已完成

1. **当前实现属性保持探针**
   - 选择普通 Conv2D、group Conv、带 `offset_w` 和至少一个特性属性的图；
   - 融合前后逐项比较所有可观察输入、属性和完整 Tensor 描述；
   - 状态：已完成，结果见第9.5节；当时实现遗漏 `_op_impl_mode_enum`，同时暴露首轮探针属性边界过宽和 `offset_w` 描述不具代表性的问题；不据此判断当前 v2.5 实现状态。

2. **真实 Conv 语义属性和描述探针**
   - 以安装环境真实 IR 分别重建 Conv2D、DepthwiseConv2D、Conv3D；
   - 覆盖已知语义属性、x/filter/bias/`offset_w`/output 完整描述；
   - 对比不推导、推导不恢复、推导后恢复等路径；
   - 状态：已完成，15 个场景在装置修正后连续两次通过，F-02、F-07 的框架风险关闭，见第9.6节。

3. **高维 bias 与共享 Const 探针**
   - 使用 `[1, 1, 1, 1, C]` 和共享 Const；
   - 比较 InferShape 前规范化与推导后恢复两条实际 Pattern 替换路径；
   - 状态：已完成，推导后恢复路径连续两次通过，F-05 的描述恢复机制风险关闭；该历史图不作为 v2.5 语义正例，见第9.7节。

4. **R 多消费者探针**
   - Reshape 同时连接 Add 和另一个消费者；
   - 融合后 Add 被删除；
   - Conv3D 使用 Reshape 前 Const；
   - 另一消费者仍连接原或等价 Reshape 输出。
   - 状态：已完成，双输出路径连续两次通过，F-06 的框架风险关闭；已确认单输出 Pattern 对该图只会返回 `GRAPH_NOT_CHANGED`，见第9.8节。

### 11.2 后续正式设计和 UT 应覆盖

5. **剩余图输出行为**
   - Tail 作为图输出；
   - Tail 同时有多个数据消费者；
   - 验证所有边界输出顺序和描述。
   - F-05、F-06 已覆盖 Tail 图输出和两个图输出路径；F-06 还确认融合后 Conv 与 Identity 分别保持为 NetOutput input 0 和 input 1。Tail 多数据消费者应在规范复审后纳入 v2.5 UT 缺口表。

6. **安全拒绝最小验证**
   - 分别制造平台能力查询失败、必需描述读取失败、必需属性缺失和非法端口映射；
   - 确认 `MeetRequirements` 拒绝，原图不发生部分修改；
   - 同时保留至少一个相邻合法正例，确认安全检查没有把白名单正例全部挡掉。

这些项目不是完整 UT 缺口表。已完成实验只用于关闭框架可行性风险；正式覆盖项必须在规范复审通过后按 v2.5 重新基线，
不以旧版 UT 缺口表为当前结论，也不再无边界追加框架探针。

---

## 12. 后续阶段建议

建议按以下顺序继续：

1. 将本报告连同 behavior contract v2.5、SD v1.2、旧行为证据 v1.2 和问题处置表提交第二次规范审阅；
2. 规范复审通过后，只更新规范状态，不再改变功能内容；
3. 重新生成 v2.5 当前实现差异表，并重基线 UT 缺口表和需求追踪表；
4. 由 v2.5 P0 缺口规模确认现有重写路径需要保留或调整的范围；
5. 按冻结规范完成实现和 UT；
6. 运行完整冻结行为矩阵和回归测试，再提交代码交付审阅。

F-01、F-02、F-04、F-05、F-06、F-07 已由调查或独立实验关闭，F-03 已按当前分支条件关闭，因此框架可行性不阻塞
v2.5 规范复审。F-05 只关闭描述恢复机制风险。这些结论不能替代复审后的 v2.5 实现差异分析，也不能证明当前 Pass 正确。

规范复审通过后不得跳过 v2.5 实现差异表、UT 缺口表和追踪表直接验收代码；否则会把“框架能够做到”误写成“当前实现已经做到”。

---

## 13. 证据索引

### 13.1 冻结需求

- `conv/conv2d_v2/docs/biasadd_conv_fusion_behavior_contract.md`

### 13.2 技能与框架手册

- `.opencode/skills/fusion-pass-rebuild/SKILL.md`
- `.opencode/knowledge/reference.md`
- `.opencode/knowledge/common/pass_framework_relate/fusion_pass_notebook_pattern.md`
- `.opencode/knowledge/common/pass_framework_relate/fusion_pass_utils.md`
- `.opencode/knowledge/common/pass_framework_relate/fusion_pass_ut_guide.md`
- `.opencode/knowledge/common/es_api_relate/es_notebook.md`
- `.opencode/knowledge/common/es_api_relate/es_api.md`
- `.opencode/knowledge/mistake_correction/fusion_pass_common_errors.md`

### 13.3 新框架公开头文件

- `/home/developer/Ascend/cann-9.0.0/aarch64-linux/include/ge/fusion/pass/pattern_fusion_pass.h`
- `/home/developer/Ascend/cann-9.0.0/aarch64-linux/include/ge/fusion/pattern.h`
- `/home/developer/Ascend/cann-9.0.0/aarch64-linux/include/ge/fusion/match_result.h`
- `/home/developer/Ascend/cann-9.0.0/aarch64-linux/include/ge/fusion/subgraph_boundary.h`
- `/home/developer/Ascend/cann-9.0.0/aarch64-linux/include/ge/compliant_node_builder.h`
- `/home/developer/Ascend/cann-9.0.0/aarch64-linux/include/ge/es_graph_builder.h`
- `/home/developer/Ascend/cann-9.0.0/aarch64-linux/include/ge/es_tensor_holder.h`
- `/home/developer/Ascend/cann-9.0.0/aarch64-linux/include/graph/gnode.h`
- `/home/developer/Ascend/cann-9.0.0/aarch64-linux/include/graph/graph.h`
- `/home/developer/Ascend/cann-9.0.0/aarch64-linux/include/register/register_custom_pass.h`

### 13.4 实际算子 IR

- `/home/developer/Ascend/cann-9.0.0/opp/built-in/op_graph/inc/nn_calculation_ops.h`
- `/home/developer/Ascend/cann-9.0.0/opp/built-in/op_graph/inc/array_ops.h`
- `/home/developer/Ascend/cann-9.0.0/opp/built-in/op_graph/inc/ops_proto_math.h`

### 13.5 仓库参考实现

- `norm/add_layer_norm/op_graph/fusion_pass/`
- `matmul/quant_batch_matmul_v4/op_graph/fusion_pass/`
- `conv/common/op_graph/fusion_pass/conv_fusion_utils_pass.*`
- `conv/conv2d_v2/op_graph/fusion_pass/conv2d_to_conv2dv2_fusion_pass.*`
- `conv/conv3d_v2/op_graph/fusion_pass/conv3d_to_conv3dv2_fusion_pass.cpp`

### 13.6 当前迁移代码和运行探针

- `conv/conv2d_v2/op_graph/fusion_pass/biasadd_conv_fusion_pass.*`
- `conv/conv2d_v2/tests/ut/op_graph/test_biasadd_conv_fusion_pass.cpp`
- 运行命令：`bash build.sh --opgraph -u --ops=conv2d_v2`
- 运行结果：27/27 通过；只作为框架接入证据，不作为冻结行为验收结果。

### 13.7 旧框架融合开关证据

- `../canndev/ops/built-in/fusion_pass/graph_fusion/ai_core/biasadd_conv_fusion_pass.cc`
  - Pass 业务逻辑中没有开关读取或判断；
  - 注册行为为 `REG_PASS("AABiasaddConvFusion", BUILT_IN_GRAPH_PASS, BiasaddConvFusionPass, FORBIDDEN_CLOSE)`。
- `../canndev/third_party/air/compiler/graphcompiler/engines/nneng/inc/common/fusion_pass_util.h`
  - `ForbiddenClosedPass` 集合包含 `AABiasaddConvFusion`。

### 13.8 父图 Const 映射独立实验

- 当时运行目录：`/tmp/biasadd_parent_const_probe.WW2ZDy/`；
- 已保存源码：`conv/conv2d_v2/docs/feasibility_experiments/parent_const_probe/parent_const_probe.cpp`；
- 编译环境：`g++`、C++17、当前 CANN 9.0.0 公开头文件和动态库；
- 验证对象：已挂接父节点的子图、父输入索引映射、`GNode::GetInputConstData()`；
- 对照场景：父图 Const、父图普通 Data、无父图普通 Data；
- 成功场景断言：数据、shape、origin shape、dtype、format 和 origin format 均与父图 Const 一致；
- 运行次数：连续两次，输出和退出码一致；
- 结论：F-01 关闭，详细结果见第9.3节。

### 13.9 相邻 Pass 调度接入只读调查

- BiasAdd-Conv 注册：`conv/conv2d_v2/op_graph/fusion_pass/biasadd_conv_fusion_pass.cpp`；
- 相邻未注册实现：`conv/conv2d_v2/op_graph/fusion_pass/conv2d_to_conv2dv2_fusion_pass.cpp`；
- 新框架注册宏：`/home/developer/Ascend/cann-9.0.0/aarch64-linux/include/ge/fusion/pass/decompose_pass.h`；
- 同类注册对照：`conv/conv3d_v2/op_graph/fusion_pass/conv3d_to_conv3dv2_fusion_pass.cpp`；
- CMake 收集逻辑：`cmake/func.cmake` 的 `add_graph_plugin_sources()`；
- 二进制交叉检查：BiasAdd-Conv、Conv3D 转 V2 对象有 `PassRegistrar`，Conv2D 转 V2 对象没有；
- 结论：F-03 按当前分支条件关闭；重新打开条件见第9.4节。

### 13.10 Conv 属性和特性保持独立实验

- 当时运行目录：`/tmp/biasadd_conv_attr_probe.Jx6FPA/`；
- 已保存源码：`conv/conv2d_v2/docs/feasibility_experiments/conv_attr_probe/conv_attr_probe.cpp`；
- 编译环境：`g++`、C++17、当前 CANN 9.0.0 公开头文件和当前分支已构建的 BiasAdd-Conv Pass；
- 实际实现证据：`conv/conv2d_v2/op_graph/fusion_pass/biasadd_conv_fusion_pass.cpp` 的 Replacement 仅显式读取并设置 6 个标准属性；
- 场景：普通 Conv2D、group + `offset_w` Conv2D、已知名称通用属性复制对照；
- 融合前装置自检：两组图的标准属性、扩展属性和完整 Tensor 描述均有效；
- 运行结果：6 个标准属性和输入来源保持；当前实现未复制 `_op_impl_mode_enum`；`fusion_op_list` 和实验哨兵未自动继承；人为 `offset_w` 描述出现 origin shape 变化；已知名称的通用 `AttrValue` 复制成功；
- 复现次数：装置自检修正后连续三次，关键结果和退出码一致；
- 修正解释：该实验能证明当前实现不会自动继承未列名属性，但不能把任意未知属性都定义为 Conv 计算语义，也不能用非代表性 `offset_w` 描述认定框架缺陷；详细边界见第9.5节。

### 13.11 真实 Conv 语义属性与描述保持独立实验

- 当时运行目录：`/tmp/biasadd_conv_semantic_probe.wc7wuU/`；
- 已保存源码：`conv/conv2d_v2/docs/feasibility_experiments/conv_semantic_probe/semantic_replacement_probe.cpp`；
- 编译环境：`g++`、C++17、当前 CANN 9.0.0 新框架、真实算子原型和 InferShape 注册库；
- 与生产实现隔离：不链接和不运行当前 BiasAdd-Conv Pass，不修改生产 C++、正式 UT、CMake 或相邻 Pass；
- 场景：Conv2D、DepthwiseConv2D、Conv3D × 构图前设置/构图后设置/InferShape 不恢复/InferShape 后恢复/实际 Pattern 子图替换；
- 受检内容：真实 IR 属性，`_op_impl_mode_enum`、`padding`、`auto_pad`、bias 标识，以及 x/filter/bias/`offset_w`/output 的 shape、origin shape、dtype、format、origin format；
- 运行结果：15 个场景属性和描述全部保持；实际 Pattern 路径还确认 Pass 成功、实验 Tail 删除和外部图输出完成改接；
- 装置修正：首次按固定名称查找替换节点，未考虑框架追加名称序号，造成误报；改为按 Conv 类型定位最终节点后通过；
- 复现次数：装置修正后连续两次 `allRequiredPathsPassed=true`，退出码均为 `0`；
- 结论：F-02、F-07 作为框架可行性风险关闭；当前实现是否完整采用该路径留到差异分析和正式 UT。

### 13.12 F-05 高维 Const bias 与共享源实验

- 持久化目录：`conv/conv2d_v2/docs/feasibility_experiments/f05_high_rank_bias_probe/`；
- 源码：`f05_high_rank_bias_probe.cpp`；
- 一键复现：`build_and_run.sh`，只在 `/tmp` 创建目标文件和可执行文件，连续运行两次；
- CMake 隔离：目录位于 `docs/`，不属于图插件或 UT 的 glob 范围；
- 图：Conv2D + Add + `[1,1,1,1,C]` fp32 Const，Const 同时连接 Identity，两个分支均为图输出；
- 对照：InferShape 前规范化且推导后不恢复，与 InferShape 后恢复 `[C]`；
- 运行结果：前者 Conv bias 不是 `[C]`；后者全部验收项通过；两条路径的 Const、共享分支、数值、连接和输出均保持；
- 复现次数：一键脚本连续两次输出一致，`frameworkPathAvailable=true`，退出码为 `0`；
- 证据边界：该历史 Conv2D + Add 图未证明 Add 按 v2.5 只沿 Conv 通道轴广播，不能作为 v2.5 融合正例；
- 结论：F-05 只关闭 InferShape 后恢复 `[C]` 且保持共享源、消费者和图输出的框架机制风险；当前实现需在规范复审后按 v2.5 重新差异分析和正式 UT 验收。

### 13.13 F-06 R 模式多消费者与多输出边界实验

- 持久化目录：`conv/conv2d_v2/docs/feasibility_experiments/f06_r_mode_multi_consumer_probe/`；
- 源码：`f06_r_mode_multi_consumer_probe.cpp`；
- 一键复现：`build_and_run.sh`，只在 `/tmp` 创建目标文件和可执行文件，连续运行两次；
- CMake 隔离：目录位于 `docs/`，不属于图插件或 UT 的 glob 范围；
- 图：Conv3D + Add + Reshape；一维 fp32 Const bias 和 Data shape 输入 Reshape；Reshape 同时连接 Add 和 Identity；两个分支均为图输出；
- 对照：只暴露 Add 的单输出 Pattern，与依次暴露 Add、Reshape 的双输出 Pattern/Replacement；
- 运行结果：单输出 Pattern 未进入 MeetRequirements，返回 `GRAPH_NOT_CHANGED` 且原图不变；双输出路径成功删除 Add，Conv 使用 Reshape 前 Const，Identity 保持连接等价 Reshape，数据、共享来源和完整描述保持；Conv 与 Identity 分别保持为 NetOutput input 0 和 input 1；
- 输入映射：探针从匹配边界读取每个输入实际进入的节点类型和端口，显式映射 x、filter、bias、shape，不依赖容器顺序猜测语义；
- 复现次数：一键脚本连续两次输出一致，`singleOutputControlPassed=true`、`multiOutputProbePassed=true`、`frameworkPathAvailable=true`，退出码为 `0`；
- 结论：F-06 作为框架可行性风险关闭；正式实现必须为 R 多消费者正例提供多输出 Pattern，完整 R 行为矩阵进入差异分析和正式 UT。

---

## 14. 核验记录

本文档完成后按以下项目进行了核验：

- [x] 结论以评审候选冻结需求 v2.5 为基线，没有用当前实现或旧版差异表改变需求；
- [x] 没有要求逐行复刻旧代码或旧框架 API；
- [x] 只在职责层面说明 Pattern、MeetRequirements、Replacement，没有冻结具体实现；
- [x] T、C、R、P 四种正例模式均有可行性结论；
- [x] 已按 v2.5 核对固定 Tail 顺序正例和交换顺序反例，没有把端口交换扩大为融合正例；
- [x] 已按 v2.5 核对 Add 实际通道广播、BiasAdd 一维/data-format 通道语义、唯一完整 bias Tensor、input2 和 `has_bias=true` 目标语义；
- [x] 已按 v2.5 核对 R shape Data 来源、Const shape 拒绝和规范化 shape 合法性安全边界；
- [x] 已确认 shape 逻辑元素数、dtype 字节数和 Const payload 精确大小可由现有 TensorDesc、`GetData()`、`GetSize()` 和本地溢出安全计算完成；
- [x] 公共不融合条件和默认不融合原则已纳入调查；
- [x] 已明确“必要信息不确定则拒绝”与“不能用无关未知元数据过度拒绝”的安全边界；
- [x] R 模式的 Const shape 仍按冻结需求判定为不融合；
- [x] R 模式 Reshape 其他消费者保持已通过实际双输出 Pattern/Replacement 连续两次验证；
- [x] 高维 Const bias 的 `[C]` 规范化及共享源保持已单独分析；
- [x] 父图 Const 映射结论来自隔离的三场景对照实验，并连续两次复现；
- [x] 没有把现有 UT 全通过等同于行为正确；
- [x] 已核对真实 CMake 自动收集情况，没有建议修改 CMake；
- [x] 已保持相邻 Pass 独立，不建议修改其文件；
- [x] 已区分相邻 Pass“被编译”和“被注册调度”，未用 CMake glob 推断执行顺序；
- [x] F-03 只按当前分支条件关闭，并明确记录了重新打开条件；
- [x] 已确认融合开关属于外部注册/调度责任，没有要求本 Pass 模拟外部开关；
- [x] 实验运行和编译产物位于 `/tmp`；源码保存到仓库内非 CMake 收集目录，没有修改生产 C++、正式 UT、CMake 或相邻 Pass；
- [x] 属性实验在运行 Pass 前验证了真实图节点的源属性和 Tensor 描述，未把构图器问题当成 Pass 结论；
- [x] 没有把“任意未知属性自动继承”误写为功能目标；语义属性边界来自真实 IR、Conv 公共工具和冻结需求；
- [x] 已由真实 IR/F-07 验证封闭属性清单路径，并把 `fusion_op_list`、实验哨兵与 Conv 计算语义区分开；
- [x] 第二轮隔离实验覆盖三种 Conv、四条构造/推导路径、实际 Pattern 子图替换和五类完整 Tensor 描述，并在装置修正后连续两次复现；
- [x] 已修正首轮非代表性 `offset_w` 描述的证据等级，没有将其继续表述为框架缺陷；
- [x] F-05 实际 Pattern 实验检查 `[C]`、共享 Const、另一消费者、数值、连接和两个图输出，并已明确它只证明恢复机制、不证明历史源图是 v2.5 正例；
- [x] 已证明 InferShape 前规范化会被覆盖，并找到推导后恢复 `[C]` 的可行路径；
- [x] F-06 实验同时检查单输出 Pattern 的 `GRAPH_NOT_CHANGED`、双输出顺序、Conv/Reshape 两条路径、共享来源、数据和完整描述；
- [x] 已确认替换节点名称可能由框架追加序号，功能验收不依赖固定节点名；
- [x] 所有实验源码已保存到 `docs/feasibility_experiments/`，该目录不会被当前 CMake 自动收集；
- [x] 已区分“框架能力已验证”和“当前实现尚待差异分析及正式 UT 验收”；
- [x] F-01～F-07 的框架风险均已关闭或按当前分支条件关闭，总体结论升级为 Go；
- [x] Markdown 标题、表格、列表和代码块结构完整。

最终核验结论：**按 behavior contract v2.5、SD v1.2 和旧行为证据 v1.2 增量复核后，新框架具备实现评审候选冻结需求的必要能力，框架可行性结论继续为 Go。新增 Add/BiasAdd 语义检查、高维 Const/payload 安全检查和属性封闭清单没有引入新的框架阻塞；F-05 只关闭描述恢复机制风险。F-01、F-02、F-04、F-05、F-06、F-07 已关闭，F-03 按当前分支条件关闭。该结论不表示当前迁移代码正确；规范复审通过后必须重新生成 v2.5 实现差异表，并重基线 UT 缺口表和需求追踪表。**
