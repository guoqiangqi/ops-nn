# BiasAdd-Conv 旧代码行为证据表（行为版）

## 1. 文档目的和判定原则

| 项目 | 内容 |
|---|---|
| 旧 Pass | `../canndev/ops/built-in/fusion_pass/graph_fusion/ai_core/biasadd_conv_fusion_pass.cc` |
| 旧 UT | `../canndev/ops/built-in/tests/ut/graph_fusion/ai_core/biasadd_conv_fusion_test.cpp` |
| 旧仓库版本 | `f2bab1800e1e50381fdf84ec9b120483687d1382` |
| 旧 Pass SHA-256 | `b043712a77956c89ed199648397691ed8ee60e72648bdce59e7543086b7dd26d` |
| 旧头文件 SHA-256 | `a23424be3f15437d1b06d57afa047cc1e49abcc8c5ec83314e29a33919ec5d58` |
| 旧 UT SHA-256 | `3a4ff8d0b266f504791a7ca82bb4b10419f53b085bfb404fcc3f5995b0999e6d` |
| 函数锚点 | `DefinePatterns`、`CheckPlatform`、`GetConstOrDataInputs`、`AdjustShapeOfBiasWeight`、`GetWeightNode`、`CheckParam`、`Fusion`；行号仅作辅助 |
| 本表目标 | 只冻结“哪些输入图融合、哪些输入图不融合、融合后的外部可观察图结构” |
| 不冻结内容 | 不冻结旧框架 API 的内部实现方式，不要求新框架逐行复刻旧代码 |
| 安全原则 | 不能准确判断满足融合条件，或不能保证融合后图结构安全时，不融合 |
| 兼容原则 | 未经旧代码或明确图行为证据确认的场景，不扩展为新的融合正例 |
| 当前状态 | v1.2，评审候选冻结（2026-07-27）；区分旧事实与新安全边界，并记录 Add 广播和高维 Const 风险；已补充旧仓库 commit、文件哈希和函数锚点；未修改生产 Pass 和 UT |

### 1.1 证据优先级

1. 旧 Pass 的实际控制流；
2. 旧 UT 的实际构图和断言；
3. 旧仓同类行为的旁证；
4. 前期设计文档只作为历史背景，不能覆盖旧生产代码行为。

本表不把 `GetWeights`、`GetParentInput`、`RemoveNode` 等旧接口内部实现写成新框架要求。只记录它们在旧
Pass 中造成的可观察图行为；无法确认的接口结果按安全原则归入“不融合”。

### 1.2 证据标签

本表统一使用三类标签，防止把迁移要求误写成旧代码已经具备的能力：

- **旧代码明确检查**：旧控制流直接执行的融合或拒绝条件；
- **旧代码可观察结果**：旧改图过程意图产生的外部结构，但不代表旧代码已做完整预检查或原子回滚；
- **新迁移安全边界**：为防止错误融合、悬空边、描述破坏或崩溃而增加的安全拒绝条件。

旧代码明确检查与新安全边界发生冲突时，行为合同可以通过版本变更作安全收紧，但必须明确记录，不能把收紧后的
结论倒写成“旧代码原本就一定拒绝”。

## 2. 融合 Pattern 和拓扑条件

旧 Pattern 位于旧 Pass 第 57-70 行。

| 条件 | 融合要求 | 不满足时 |
|---|---|---|
| Conv 类型 | `Conv2D`、`DepthwiseConv2D`、`Conv3D` | 不融合 |
| Tail 类型 | `BiasAdd` 或 `Add` | 不融合 |
| Conv/Tail 连接 | Conv 必须是 Tail 的直接输入 | 不融合 |
| 输入位置 | `Tail.input0 = Conv`，`Tail.input1 = bias` | 交换顺序不融合 |
| Tail 输出 | Pattern 暴露 Tail 输出，旧改图意图把 Tail 下游迁移到 Conv | 能否安全迁移属于新迁移安全边界，见第3.3、6节 |
| bias 源 | 不在 Pattern 中固定类型，进入后续 bias 分类和 shape 检查 | 无法分类或无法安全读取时不融合 |

旧 Pass 只有一条 Pattern。旧仓其他 Pass 为支持两个输入顺序，会显式建立两条 Pattern，因此不能把
`Tail.input0 = bias`、`Tail.input1 = Conv` 当作旧 BiasAdd-Conv 的正例。

## 3. 公共条件、旧改图风险和新安全边界

### 3.1 旧代码明确检查

旧 Pass 的 `CheckParam()` 位于第 262-288 行，Fusion 前还会检查平台信息和部分必要描述。

| 前置条件 | 结果 |
|---|---|
| Conv、Tail 及其 OpDesc 在旧代码显式检查位置存在 | 显式检查失败时返回错误或不融合 |
| Conv 的直接数据消费者数量不超过 1 | 大于 1 时不融合 |
| Conv 至少有一个直接数据输入 | 小于等于 0 时不融合 |
| Conv 的 bias 输入位置未连接 | 已经有 bias 时不融合 |
| 平台信息能够获取 | 不能获取时不融合 |

平台信息获取是 T/C/R/P 所有路径的公共前置条件；只有 P 路径额外要求 FixPipe 能力，T/C/R 不要求支持 FixPipe。

### 3.2 旧代码可观察改图和风险

旧 Fusion 会依次处理控制边、修改 bias 描述、连接 Conv input2、设置 bias 状态并删除 Tail。部分必要 anchor、
候选列表和 descriptor 只在局部检查，另一些位置会直接访问。旧代码没有统一的
只读预检查证明所有图输出、控制边、旁路和描述都可迁移，也没有证明任一步失败时能够完整回滚。

因此，不能把“所有外部边都能安全保持”写成旧代码已经明确执行的公共前置检查；它是新实现必须补齐的安全条件。

### 3.3 新迁移安全边界

Tail 直接作为图输出，或 Reshape 存在 Add 之外的消费者时，只有能够安全迁移对应输出/旁路和描述才融合，
无法证明时不融合。需要迁移的控制边、共享来源和图输出同样适用。

旧 Pass 对部分非法图会直接访问空 anchor、空 descriptor 或空候选列表。新实现不能复制这种潜在崩溃；
遇到同类结构时应返回“不融合”，而不是让 Pass 继续修改图。

融合开关不属于本 Pass 的业务 Pattern。旧代码没有内部开关判断，注册标记为 `FORBIDDEN_CLOSE`；新
实现不应额外设计一套业务开关。系统级调度是否执行该 Pass，属于 Pass 外部职责。

## 4. bias 源和 Tail 类型的行为分类

### 4.1 训练态：bias 直接来自 Variable

旧代码通过 Tail 的 input1 直接节点类型判断训练态。

| bias 源 | Tail | 行为 |
|---|---|---|
| `Variable` | `BiasAdd` | 可以融合；Variable 作为 Conv 的 bias 输入 |
| `Variable` | `Add` | 不融合，Add 保留 |

Variable 路径不执行普通 Const weight 的 shape 规范化，也没有统一执行 `-1/-2` 拒绝。因此不能额外
增加“Variable 只要存在动态维度就必然不融合”的规则。但如果新框架无法安全读取 Variable 的输出描述、
无法安全建立 Conv input2，仍必须不融合。

**新迁移安全边界**：behavior contract v2.6 要求证明原 BiasAdd 的 data-format 通道语义与目标 Conv bias 一致；
BiasAdd bias 还必须满足算子规格的一维 `[C]` 要求。这不等于把 Variable 套入 Const 的高维规范化或 payload 规则。

### 4.2 推理态：直接 Const

直接 `Const` 是普通权重路径的主要正例，必须同时满足第 5 节的 weight 数量、shape 和 Cout 条件。

**旧代码明确检查**：该路径没有区分 `Add` 与 `BiasAdd`，也没有证明普通 Add 的实际广播轴就是 Conv 输出通道轴。
因此“旧代码会尝试融合”不等于“任意 Add + Const 都是数值等价正例”。behavior contract v2.6 将不能证明
通道广播等价的 Add 改为安全不融合，详见第5.3节。

以下情况不属于已确认的直接 Const 正例：

- 直接节点类型为 `Constant`；旧 Pass 的常量候选识别只明确接受 `Const`；
- 直接节点为任意其他算子，即使该算子内部可能带有 Const 输入；
- bias weight 无法唯一确定或候选 bias 节点为空。

### 4.3 推理态：Data

Data 有两条不同的行为路径。

#### A. FixPipe 直接 Data 特殊路径

满足以下全部条件时，Data 可以直接作为 Conv bias：

| 条件 | 要求 |
|---|---|
| 平台 | 支持 `Intrinsic_fix_pipe_l0c2out` |
| Conv | 不是 `Conv3D` |
| Tail input1 | 直接节点类型为 `Data` |
| Data 映射 | 该 Data 未被识别为父图 Const 映射 |
| Data shape | rank 必须为 1 |
| Data shape 值 | 唯一维度不能是 `-1` 或 `-2` |
| Data 描述 | shape、dtype、连接均可安全读取 |

此路径的旧代码判断不区分 `BiasAdd` 和 `Add`，所以从源码行为看两种 Tail 都可能进入该路径；旧 UT
只覆盖了 `BiasAdd`。

**新迁移安全边界**：P 模式的 `Add` 仍必须证明一维 Data 按实际广播规则作用于 Conv 输出通道轴；不能证明时
不融合。该条件不是旧代码已有判断，而是 behavior contract v2.6 的安全收紧。

FixPipe 直接 Data 路径不执行普通 Const 路径的 weight 数量检查和 Conv2D/DepthwiseConv2D Cout 检查。

#### B. Const 映射 Data

如果 Data 可以明确解析为父图 Const 映射，则进入普通权重路径；它不能同时被当作 FixPipe 直接 Data
正例。只有在 bias weight 唯一、shape 合法且所有连接安全时才融合。

#### C. 其他 Data

以下情况不融合：

- 非 FixPipe 平台上的直接 Data；
- Conv3D 上的直接 Data；
- Data shape 不是一维；
- Data shape 含 `-1` 或 `-2`；
- Data 的 Const 映射无法准确判断；
- Data 来源、描述或连接不完整。

### 4.4 推理态：Conv3D + Add + Reshape

该特殊路径只适用于：

```text
Conv3D -> Add
           ↑
        Reshape
```

必须满足：

1. Add 的 input1 直接来自 Reshape；
2. Reshape 的数据输入描述 rank 为 1；
3. 能唯一确定 Reshape 数据输入对应的 bias 来源；
4. 该 bias 来源的输出 dtype 为 `fp16` 或 `fp32`；
5. 后续普通 weight 数量、bias shape 和连接检查均通过。

旧代码没有把 shape Data 的运行时 payload 与 Reshape.output0 的静态结果做完整一致性验证。v2.6 的新迁移安全边界
要求：shape 输入仍为合规的非 Const 映射 Data；只有在 Reshape.output0 的 shape/origin shape 完整、静态、无未知维度，
逻辑元素数等于一维 bias 的 C，且 Add 广播能够证明只沿 Conv3D 通道轴生效时才融合。无需读取 shape Data 的运行时
payload；输出描述不具权威性或运行时 shape 可能改变该结果时不融合。

**旧代码明确检查**中没有证明 Reshape 输出作为 Add input1 时只沿 Conv3D 输出通道轴广播。behavior contract v2.6
要求新实现额外证明该等价性；沿非通道轴广播或通道轴不明时安全不融合。

如果 Reshape 的两个输入都可能被识别为 bias，无法唯一判断哪个是 bias，或候选 bias 为空，则不融合。
因此 `Const bias + Const reshape shape` 不融合；即使新框架能够识别两个 Const，也不能据此扩展为融合正例。

Reshape 本身不由本 Pass 删除。融合成功后，Reshape 可能成为无用节点，交给后续死节点清理。

### 4.5 其他 bias 源

以下结构没有被旧 Pass 的行为证据确认，不融合：

- `Conv + BiasAdd/Add + 任意中间算子`，但不属于 Conv3D + Add + Reshape；
- `Switch`、`Constant` 或其他非 `Const`/`Variable`/合规 `Data` 源；
- 多级父图映射无法准确解析的 Data；
- bias 源存在多个候选 weight，不能唯一确定真实 bias。

## 5. 普通权重路径的 bias shape 条件

普通路径要求 bias weight 唯一且非空，然后执行旧 Pass 的 shape 规则。

### 5.1 一维 bias

| Conv 类型 | 条件 |
|---|---|
| `Conv2D`、`DepthwiseConv2D` | bias 长度必须等于 Conv 输出 Cout；Conv 输出 OriginFormat 必须能按旧规则确定 C 位置 |
| `Conv3D` | 旧代码不执行同样的 Cout 长度比较，但 bias 描述仍必须可安全读取 |

旧代码明确支持的 Conv 输出 OriginFormat 映射为 `NCHW`、`NHWC`、`HWCN`。这不能把 `HWCN` 解释为 Conv 的语义
`data_format`：v2.6 按真实 IR 使用 Conv2D/DepthwiseConv2D 的 `NCHW`/`NHWC`（通道轴 1/3，默认 `NHWC`），
Conv3D 的 `NCDHW`/`NDHWC`（通道轴 1/4，默认 `NDHWC`），BiasAdd 缺失属性时默认 `NHWC`。OriginFormat、语义
data_format 或 shape 冲突、无法唯一确定 Cout 时不融合。

### 5.2 非一维 bias

旧代码逐维处理：

```text
遇到 -1 或 -2        -> 不融合
dim == 1             -> dim1Count 加一
其他维度             -> newDim 更新为该维度
dim1Count < 4        -> 不融合
最终 biasShape       -> [最后一个非 1 维度]
```

因此：

- 不存在源码层面的“rank 必须大于等于 5”直接判断；
- 实际能通过的低 rank shape 必须仍满足至少 4 个 `dim == 1`；
- 多个非 1 维度时使用最后一个；
- 全部维度为 1 时，旧逻辑得到 `[1]`；
- shape 值、descriptor 或结果 shape 若不能被新框架安全解释，则不融合。

普通非一维 bias 融合后，bias descriptor 的 shape 规范化为 `[newDim]`。该规则不适用于 Variable 路径，
也不适用于已经是一维的 FixPipe Data 路径。

以上是**旧代码明确检查/可观察行为**，不是安全等价证明。旧代码没有检查多个非1维的 Tensor 是否能一一对应到
`[newDim]`，也没有把 dtype、逻辑元素数与 payload 字节数做完整一致性验证。因此 behavior contract v2.6 作如下
**新迁移安全收紧**：只允许全1或恰好一个非1维；多个非1维拒绝；逻辑元素数必须等于 C，payload 必须与 dtype
和逻辑元素数完整一致。该收紧不能倒写成旧代码原本就拒绝多个非1维。

### 5.3 Add 广播等价风险

旧 Add 使用通用广播语义，一维 bias 通常按尾维右对齐；Conv 内置 bias 则按输出通道轴生效。旧代码的一维
Conv2D/DepthwiseConv2D 检查只比较长度 C 与 Cout，不能证明二者作用在同一轴。

明确反例：Conv2D 输出逻辑 shape 为 `NCHW [1,64,5,64]`，Add bias 为 `[64]`。Add 将 bias 对齐到 W 轴，
Conv bias `[64]` 作用于 C 轴；两者长度相同但数值语义不同。

因此，behavior contract v2.6 对 C/P/R 的所有 Add 候选增加实际广播轴证明，对 BiasAdd 增加一维 `[C]` 和
data-format 通道一致性证明。这是**新迁移安全边界**，不是旧代码已有的判断。

## 6. 融合后的外部可观察结构

### 6.1 旧代码可观察改图

旧 Fusion 的可观察操作是：

| 项目 | 旧代码事实 |
|---|---|
| Conv 节点 | 原地保留原 Conv，因此已有输入和属性不会因“重建”被主动丢弃 |
| Conv input2 | 连接旧代码选定的 weightNode |
| Conv bias 状态 | 设置 `has_bias`/`MATMUL_HAS_BIAS` 为 true |
| bias descriptor | 把选定 bias 源的 shape/origin shape 改为计算出的 biasShape，并适配 format/origin format |
| 控制边 | 删除 Tail 前调用控制边迁移工具；源码没有统一原子预检查 |
| Tail | 调用图删除接口删除 BiasAdd/Add |
| Reshape | R 场景没有显式删除 Reshape |

这些事实不证明旧代码已对所有失败步骤、控制边、图输出、共享描述或 Reshape 旁路实现完整预检查和回滚。

### 6.2 新迁移的目标结构和安全要求

新迁移只有在能安全完成全部目标时才允许融合。目标图必须等价于：

```text
X -------------> Conv -----------------> 原 Tail 的所有下游消费者
W -------------> Conv
Bias ----------> Conv.input2

Conv.has_bias = true
BiasAdd/Add 被删除
```

具体安全要求：

| 项目 | 融合后要求 |
|---|---|
| Conv 节点 | 保留原 Conv 的节点语义和原有卷积属性；可原地保留或重建等价节点 |
| Conv input0/input1 | 保持原连接和含义 |
| Conv input2 | 连接被确认的 bias 源 |
| Conv bias 属性 | `has_bias` 为 true |
| bias descriptor | 按路径使用原始或规范化后的 shape；dtype、format 和必要 origin 描述不能错误丢失 |
| Tail | 原 BiasAdd/Add 节点从图中删除 |
| Tail 下游 | 只有能够安全迁移时，Tail 的所有外部数据消费者才改为接收 Conv 输出；不能保证不丢失、不重复或不悬空时不融合 |
| 图输出 | 如果 Tail 连接到图输出且能够安全迁移，图输出语义必须保持；无法安全迁移时不融合 |
| 控制边 | 原有控制依赖必须保持；如果新框架不能证明控制边可安全迁移，则不融合 |
| Reshape | Conv3D + Add + Reshape 场景只删除 Add，不主动删除 Reshape；旁路无法安全保持时不融合 |
| Tail 属性 | 不把 BiasAdd/Add 的无关属性错误复制到 Conv |
| 节点身份 | 不以节点对象身份作为功能要求 |

旧代码会原地更新 bias 节点 descriptor。作为**新迁移安全边界**，如果 bias 节点被其他消费者共享，新实现只有在能够保证其他
消费者语义不受破坏时才允许融合；否则安全不融合。

如果新框架无法保证上述所有外部连接和描述更新是完整、无重复、无悬空的，则不融合。

## 7. 明确不融合矩阵

本节的“不融合”有两种来源，后续实现时必须区分：

- **历史明确反例**：旧 Pass 的控制流或旧 UT 已明确显示不融合；这是兼容旧行为的要求。
- **安全拒绝边界**：旧证据没有证明可以安全融合，或融合后可能造成悬空边、错误 descriptor、图输出丢失、控制依赖断裂等风险；这是新实现必须遵守的安全要求，但不能表述为“旧代码对所有同类输入都一定不融合”。

第 9 节列出的场景主要属于“尚未被旧 UT 充分确认”的缺口。缺口在新框架中验证为安全正例后，才可以从保守拒绝边界中移出；在此之前不得擅自扩展为融合正例。

| 输入图情况 | 结果 |
|---|---|
| Conv 类型不支持 | 不融合 |
| Tail 类型不支持 | 不融合 |
| Conv 与 Tail 非直接连接 | 不融合 |
| Tail 输入顺序交换 | 不融合 |
| Conv 已有 bias | 不融合 |
| Conv 直接数据消费者超过 1 | 不融合 |
| Conv 没有直接数据输入 | 不融合 |
| bias 来源不存在或无法唯一确定 | 不融合 |
| `Variable + Add` | 不融合 |
| 非 FixPipe 的直接 Data | 不融合 |
| Conv3D 的直接 Data 特殊场景 | 不融合 |
| FixPipe Data 非一维或含 `-1/-2` | 不融合 |
| 普通 bias weight 数量不是 1 | 不融合 |
| 普通 bias weight 为空 | 不融合 |
| 普通非一维 bias 含 `-1/-2` | 不融合 |
| 普通非一维 bias 的 `dim == 1` 数量小于 4 | 不融合 |
| 普通非一维 Const bias 含多个非1维，或逻辑元素无法一一对应到 `[C]`（v2.6 新迁移安全边界） | 不融合 |
| Const payload 与 dtype/逻辑元素数不完整一致（v2.6 新迁移安全边界） | 不融合 |
| Conv2D/DepthwiseConv2D 一维 bias 与 Cout 不等 | 不融合 |
| Add 实际广播不能证明只沿 Conv 输出通道轴生效（v2.6 新迁移安全边界） | 不融合 |
| BiasAdd bias 非一维，或 data format 与 Conv 通道语义无法证明一致（v2.6 新迁移安全边界） | 不融合 |
| Conv3D + Add + Reshape 的 Reshape 数据输入非一维 | 不融合 |
| Conv3D + Add + Reshape 的 bias dtype 非 fp16/fp32 | 不融合 |
| Conv3D + Add + Reshape 的 bias 来源不唯一 | 不融合 |
| 直接 `Constant`、任意中间算子或无法解析的父图映射 | 不融合 |
| 无法安全保持下游数据边、图输出或控制边 | 不融合 |
| 可能因共享 bias descriptor 更新破坏其他消费者 | 不融合 |
| 任何必要 descriptor、shape、dtype、format 无法准确读取 | 不融合 |

## 8. 旧 UT 已确认的行为

| UT | 图结构 | 旧期望 |
|---|---|---|
| `v100_1` | Conv2D + BiasAdd + Const，BiasAdd 有两个下游消费者 | 融合，BiasAdd 消失 |
| `v100_2` | Conv2D + Add + Variable | 不融合，Add 保留 |
| `v100_3` | Conv2D 已有 bias + BiasAdd | 不融合，BiasAdd 保留 |
| `v100_4` | Conv3D + Add + Reshape，Reshape 数据输入 rank4 | 不融合，Add 保留 |
| `v100_5` | V100 + Conv2D + BiasAdd + 高维 Data | 不融合，BiasAdd 保留 |
| `v220_1` | V220 + Conv2D + BiasAdd + Const | 融合，BiasAdd 消失 |
| `v220_2` | V220 + Conv2D + Add + Variable | 不融合，Add 保留 |
| `v220_3` | V220 + Conv2D 已有 bias + BiasAdd | 不融合，BiasAdd 保留 |
| `v220_4` | V220 + Conv3D + Add + Reshape，Reshape 数据输入 rank4 | 不融合，Add 保留 |
| `v220_5` | FixPipe + Conv2D + BiasAdd + 一维 Data | 融合，BiasAdd 消失 |
| `biasadd_conv_adjust_weight_shape_test` | Conv2D + Add + 一维 bias，bias 长度 1、Cout 64 | 不融合，Add 保留 |

旧 UT 主要检查 Tail 节点是否消失或保留，不足以证明融合后的所有 input2、属性、descriptor、下游边和
控制边都正确。

## 9. 旧 UT 未覆盖的行为

以下不是“旧代码一定不支持”，而是旧 UT 没有提供正向或反向证据，后续应由新框架安全 UT 覆盖：

- `Variable + BiasAdd` 正向融合；
- `Add + Const` 正向融合；
- `DepthwiseConv2D`；
- Conv3D 普通 Const bias 正向融合；
- Conv3D + Add + Reshape 的有效正向场景；
- FixPipe + Add + Data；
- Data 父图 Const 映射；
- 多级 Data 映射；
- `-1/-2` bias shape；
- 高维 bias 规范化边界；
- Add/BiasAdd 的实际通道广播等价；
- Const payload 与逻辑元素数完整一致；
- NCHW、HWCN 和不支持 format；
- Conv 直接多消费者拒绝；
- Tail 直接作为图输出；旧 UT 未覆盖，只有能够安全迁移时才允许融合，不能安全迁移时拒绝；
- StreamSwitch 和其他控制边；
- bias 节点被多个消费者共享；
- 输入顺序交换；
- `Constant` 或其他中间 bias 源；
- 缺失 descriptor、空 weight、空连接等安全拒绝场景；
- 融合后 Conv input2、has_bias、bias descriptor 和下游边的完整断言。

## 10. 复核结论和冻结边界

本版证据表已经将重点从旧 API 内部实现转为图行为，并明确区分旧事实和新安全边界：

1. Pattern 只负责确定 Conv、Tail 和固定端口拓扑；
2. 行为分类只说明 bias 来源、shape、dtype、平台和连接条件；
3. Replacement 的目标只说明融合后 Conv、bias、Tail 删除和外部连接；
4. 无法确认的 API 结果不扩展为正例，而是安全不融合；
5. 对旧代码可能崩溃的非法图，新实现采用安全拒绝，不复现崩溃；
6. 对已明确满足条件、且能保证融合后结构完整和数值等价的图，不应因为没有旧 API 逐行证据而一律拒绝；不能证明图输出、旁路、Add 广播、payload 或属性安全时必须拒绝；
7. 旧代码会尝试融合但已存在明确外部不等价反例的图，不再作为 behavior contract v2.6 正例；这属于有版本记录的安全收紧。

因此，本版可以作为后续行为合同修订的基础，但仍需在合同定稿前将第 9 节缺口转成新框架 UT，重点验证：

- 正确融合后的 input2、has_bias、bias shape/format；
- Tail 多消费者和图输出连接；
- Variable、FixPipe Data、Conv3D Reshape 三条特殊路径；
- 共享 bias 和非法图的安全拒绝。
