# BiasAdd-Conv 融合规则冻结需求

## 1. 文档信息

| 项目 | 内容 |
|---|---|
| 文档状态 | **已冻结（Frozen）** |
| 需求版本 | **2.3** |
| 冻结日期 | 2026-07-25 |
| 目标融合规则 | `BiasaddConvFusionPass` |
| 融合规则位置 | `conv/conv2d_v2/op_graph/fusion_pass/biasadd_conv_fusion_pass.{h,cpp}` |
| UT 位置 | `conv/conv2d_v2/tests/ut/op_graph/test_biasadd_conv_fusion_pass.cpp` |

本文档只冻结以下三类功能要求：

1. 什么输入图必须融合；
2. 什么输入图必须不融合；
3. 融合后对外可观察的目标图必须是什么。

本文档不冻结旧框架 API、旧代码步骤、新框架内部写法、Pattern 数量、节点捕获顺序或节点对象身份。

### 1.1 需求判定原则

1. 旧 Pass 的实际可观察行为是最高优先级依据。
2. 旧 UT 的实际构图和断言用于确认旧 Pass 的行为边界。
3. 用户提供的原始设计说明和旧仓同类代码只作为补充背景，不能覆盖旧生产代码行为。
4. 本文档列入融合白名单的输入图必须融合。
5. 本文档明确列为不融合或无法完整归入融合白名单的输入图，必须不融合。
6. 拒绝融合时，该 pass 不得对图产生部分修改。
7. 所有融合所需的拓扑、shape、dtype、format 和属性信息必须能在图阶段安全确认；无法确认或需要不受控的运行时推导时不融合。

### 1.2 版本变更规则

本版本冻结后，任何新增、删除或改变融合行为的修改，都必须同时：

1. 提升本文档版本；
2. 说明变更的输入图和融合结果；
3. 同步修改正向或反向 UT；
4. 重新运行全部相关 UT。

### 1.3 2.3 版本修订说明

本版本不改变四种融合模式的范围，只补齐三项安全边界：

1. 一维 `Conv2D`/`DepthwiseConv2D` Const bias 的 Cout 判断明确限定为 `NCHW`、`NHWC`、`HWCN`；
2. 融合后的 Conv 必须同时具有 input 2 bias 连接和 `has_bias=true` 语义状态；
3. R 模式和普通 Const 模式都必须唯一取得恰好一个完整、非空的 bias Tensor。

---

## 2. 名词和纠错约定

### 2.1 受支持的算子类型

受支持的 Conv 类型仅限：

- `Conv2D`
- `DepthwiseConv2D`
- `Conv3D`

受支持的尾节点类型仅限：

- `BiasAdd`
- `Add`

文档中的 `Depthwise2D` 是笔误，统一指 `DepthwiseConv2D`。

### 2.2 输入名称

- **Conv**：候选的 `Conv2D`、`DepthwiseConv2D` 或 `Conv3D`。
- **Tail**：直接消费 Conv 输出、成功融合后被移除的 `BiasAdd` 或 `Add`。
- **bias 候选输入**：Tail 的固定 `input[1]` 输入；Tail 的 `input[0]` 必须是 Conv 输出。
- **Cout**：Conv 输出的通道数。
- **rank**：shape 的维度数量，例如 `[64]` 的 rank 为1。

### 2.3 Conv bias 输入

原始说明中的“Conv 的第二位输入（bias）”按逻辑语义解释为 **Conv 的 bias 输入**。

在当前 Conv IR 中：

| 逻辑输入 | IR input index |
|---|---:|
| `x` | 0 |
| `filter` | 1 |
| `bias` | 2 |

因此，“Conv 已有 bias”是指逻辑 bias 输入已连接，不是指 `filter`。

### 2.4 静态和动态 shape

本需求中：

- shape 中的 `-1` 或 `-2` 表示动态或未知维度；
- 普通 Const bias 和 FixPipe 直接 Data bias 含有未知维度时不融合；
- Conv3D + Add + Reshape 的必要 bias、Reshape 数据输入描述无法确认时不融合；
- Variable 路径不额外复制普通 Const 的 `-1/-2` shape 拒绝规则，但 Variable 描述无法读取、无法连接到合法 Conv bias 输入或可能导致目标图不安全时不融合；
- 其他非法负数维度或无法解释的 shape 不属于融合白名单。

### 2.5 FixPipe 能力名称

`fixpile`、`fixpipe` 均指 FixPipe 能力。能力标识中的 `Intrinsic_fix_pipe_l0c2ouut` 是笔误，统一更正为：

```text
Intrinsic_fix_pipe_l0c2out
```

本需求只要求能够判定该平台能力，不限定具体查询方法。

---

## 3. 公共输入图要求

任何融合白名单都必须同时满足本章。

### 3.1 融合开关

- 融合开关开启：继续判定。
- 融合开关关闭：不融合，原图保持不变。

开关由 Pass 外部调度控制，本 Pass 不新增另一套业务开关。

### 3.2 基本拓扑

融合候选必须是一个合法的计算图片段，且融合所需信息能够在图阶段安全确认，并满足：

1. Conv 类型属于第2.1节的支持列表；
2. Tail 类型属于第2.1节的支持列表；
3. Tail 恰好有两个有效数据输入；
4. Tail 的 `input[0]` 直接来自 Conv 的输出，中间没有其他算子；
5. Tail 的 `input[1]` 是能够唯一识别的 bias 候选输入；
6. Conv 至少有一个数据输入，并且是算子规格允许、必要描述完整的合法 Conv；
7. Conv 的逻辑 bias 输入尚未连接；
8. Conv 只有 Tail 这一个直接数据消费者。

Conv 同时被 Tail 和其他节点消费时，不融合。Tail 可以有一个或多个下游数据消费者，也可以直接作为图输出。

### 3.3 Tail 输入顺序

旧 Pass 的行为只确认以下固定顺序：

```text
tail.input[0] = Conv
tail.input[1] = bias 候选输入
```

`tail.input[0] = bias`、`tail.input[1] = Conv` 的交换顺序不是本规则的融合正例，必须不融合。新框架不得因为
`Add` 或 `BiasAdd` 的数学交换性而自动扩展该输入顺序。

### 3.4 信息完整性

判定融合和生成第8章目标图所必需的拓扑、shape、dtype、format、属性或连接信息缺失、无法读取或存在歧义时，不融合。
shape 即使可以读取，但不是目标 Conv bias 输入能够接受的合法静态 shape 时，也不融合。

### 3.5 未列出的图结构

除第6.1.1节明确支持的“父图 Const 映射 Data”常量来源识别外，本需求未明确支持的中间节点、其他 bias 来源或跨子图间接匹配不融合；控制边只有在无法证明能够安全迁移时不融合。

---

## 4. 融合决策总表

在满足第3章公共要求的前提下，bias 候选输入必须能够唯一归入以下四种模式之一。

| 模式 | 输入图关键结构 | 关键条件 | 结果 |
|---|---|---|---|
| T：Variable 训练态 | `Conv -> BiasAdd`，`BiasAdd.input[1]` 直接来自 `Variable` | 必要描述可读取，且目标 Conv 能合法接受该 bias | 融合 |
| T 反例 | `Conv -> Add`，`Add.input[1]` 直接来自 `Variable` | 任意 | 不融合 |
| C：常量 bias | `Conv -> BiasAdd/Add`，Tail.input[1] 是唯一解析的完整、非空 Const 或 Const 映射 Data bias Tensor | 满足第6.1节 shape 规则 | 融合 |
| R：Conv3D Reshape | `Conv3D -> Add`，`Add.input[1]` 为 `Reshape`，其数据输入唯一解析为完整、非空的 Const/Const 映射 bias Tensor | bias 为一维、dtype 为 fp16/fp32；shape 输入为合规 Data 且非 Const 映射，必要语义可安全确认 | 融合 |
| P：Data Placeholder | `Conv2D/DepthwiseConv2D -> BiasAdd/Add`，Tail.input[1] 直接来自 `Data` | 平台支持 FixPipe，Data 非父图 Const 映射，shape 为一维且可确认 | 融合 |
| 默认 | 无法完整归入 T/C/R/P 之一 | 任意 | 不融合 |

---

## 5. Variable 训练态（模式 T）

### 5.1 必须融合

以下输入图必须融合：

```mermaid
flowchart LR
    X --> Conv["Conv2D / DepthwiseConv2D / Conv3D"]
    W --> Conv
    Conv --> BiasAdd
    V["Variable bias"] --> BiasAdd
```

条件：

1. Tail 必须是 `BiasAdd`；
2. bias 候选输入必须直接来自 `Variable`；
3. Variable 的必要输出描述可读取，且目标 Conv 能合法接受该 bias；
4. 满足第3章公共要求。

本模式不额外增加普通 Const 路径的 Variable rank、Cout、dtype 或 `-1/-2` shape 白名单。Variable 必须能够作为原
`BiasAdd` 的合法 bias，并在融合后作为 Conv 的合法 bias；不得套用 Const 路径把其 shape 错误规范化为其他 shape，
但为满足 Conv 输入要求而进行的等价 format/origin 描述适配不能改变数值和 shape 语义。

### 5.2 必须不融合

```mermaid
flowchart LR
    X --> Conv
    W --> Conv
    Conv --> Add
    V["Variable bias"] --> Add
```

`Conv + Add + Variable` 必须不融合。

---

## 6. 非训练态

### 6.1 常量 bias（模式 C）

#### 6.1.1 常量来源

bias 候选输入必须是能够取得完整 Tensor 数据和描述的常量 bias，包括：

- 直接 `Const`；
- 在当前图表现为 `Data`，但能够明确映射到父图 `Const` 的等价常量输入。

必须能够唯一解析出恰好一个完整、非空的 bias Tensor。常量数据或必要 Tensor 描述不存在、为空或存在多个
候选时，不融合。

#### 6.1.2 一维 bias

原 bias shape 的 rank 为1时：

1. shape 必须为静态 `[C]`；
2. `Conv2D` 和 `DepthwiseConv2D` 要求 `C == Cout`；
3. `Conv3D` 不额外执行上述 Cout 比较，但原图必须是合法图。

满足上述条件时融合，否则不融合。

#### 6.1.3 非一维 bias

原 bias shape 的 rank 不为1时，必须同时满足：

1. shape 维度列表可读取，不含 `-1`、`-2` 或其他非法负数维度；
2. shape 中值为1的维度数量大于等于4。

规范化后的 bias shape 为：

- 存在非1维度时，`C` 取原 shape 中最后一个非1维度的值，规范化为 `[C]`；
- 所有维度均为1时，`C = 1`，规范化为 `[1]`。

规范化后的 `[C]` 必须是目标 Conv 能够接受的合法静态 bias shape，否则不融合。

对这类原 bias rank 不为1的场景，本需求不额外增加 Cout 比较。rank 为2、3或4时，只要满足上述维度规则，
不因 rank 数值本身拒绝；例如四维全为1的 shape 可按旧逻辑规范化为 `[1]`。rank 为0时无法满足至少4个
`dim == 1`，因此不融合。

#### 6.1.4 dtype 和 format

常量模式不额外设置新的 dtype 白名单。对于 `Conv2D`/`DepthwiseConv2D` 一维 bias，Conv 输出的 origin format
只支持 `NCHW`、`NHWC`、`HWCN`；必须根据这三种 format 安全确定 Cout，其他 format 或无法确定 C 位置时不融合。

`Conv3D` 一维 bias 以及所有 Conv 类型的非一维 bias 不执行上述 Cout format 映射，但必要的 format、shape 和
descriptor 信息仍必须能够安全读取。

除此之外，只要原图的 dtype/format 组合合法且不违反上述一维 Conv2D/DepthwiseConv2D format 范围，融合后
Conv 也支持同等 bias 语义，不得仅因为使用了其他合法 dtype 或 format 而拒绝融合。

### 6.2 Conv3D + Add + Reshape（模式 R）

#### 6.2.1 必须融合的精确输入图

```mermaid
flowchart LR
    X --> Conv3D["Conv3D"]
    W --> Conv3D
    Conv3D --> Add["Add"]
    B["Const/Const-backed bias"] --> R["Reshape"]
    S["Data shape（非 Const-backed）"] --> R
    R --> Add
    Add --> Y["下游"]
```

必须同时满足：

1. Conv 类型恰好是 `Conv3D`；
2. Tail 类型恰好是 `Add`；
3. bias 候选输入直接来自 `Reshape`；
4. `Reshape.input[0]` 能唯一解析为恰好一个完整、非空的 bias Tensor；该 Tensor 的来源必须是 `Const` 或当前图
   `Data` 映射到父图 `Const`，且数据和必要描述均可读取；
5. 该 bias 的 shape 为可确认的一维 shape；
6. 该 bias 的 dtype 为 `float16` 或 `float32`；
7. `Reshape` 的 shape 输入必须直接来自 `Data`，该 Data 没有父图输入映射，或者父图映射节点不是 `Const`；其必要 shape 语义能够安全确认；
8. `Reshape` 和整个匹配片段的必要描述为可确认且有效；
9. 满足第3章公共要求。

#### 6.2.2 必须不融合的相似图

以下任一情况必须不融合：

- Conv 不是 `Conv3D`；
- Tail 不是 `Add`；
- `Conv3D` 和 `Add` 之间存在其他节点；
- Add 的 bias 候选输入不是直接 `Reshape` 输出；
- Reshape 的数据输入不是唯一、可读取的 Const 或 Const 映射 bias；
- bias 候选无法唯一解析为恰好一个完整、非空 Tensor，或其数据、描述缺失；
- 唯一 bias 来源的 rank 不为1；
- 上述唯一 bias 来源的 dtype 不是 fp16/fp32；
- Reshape 的 shape 输入来自直接 `Const` 或父图 `Const` 映射；
- Reshape 的 shape 输入不是合规的非 Const 映射 `Data`；
- Reshape 的 shape 输入缺失、无效或其必要语义无法安全确认；
- 图中存在影响融合判定或目标图安全性的未知 shape。

`Const bias + Const reshape shape` 的当前冻结结果是 **不融合**。这里的 Const shape 包括直接 `Const`，也包括在当前图表现为 `Data`、但映射到父图 `Const` 的等价常量 shape。该问题只在第13章作为后续评估项记录，不改变当前决策。

### 6.3 FixPipe Data Placeholder（模式 P）

#### 6.3.1 必须融合

```mermaid
flowchart LR
    X --> Conv["Conv2D / DepthwiseConv2D"]
    W --> Conv
    Conv --> Tail["BiasAdd / Add"]
    D["Data Placeholder bias"] --> Tail
```

必须同时满足：

1. 当前平台支持 FixPipe 能力；
2. Conv 是 `Conv2D` 或 `DepthwiseConv2D`；
3. Tail 是 `BiasAdd` 或 `Add`；
4. bias 候选输入直接来自 `Data`；
5. 该 Data 没有父图输入映射，或者父图映射节点不是 `Const`；
6. Data 输出 shape 为一维，且唯一维度可确认；
7. Data shape 不包含 `-1`、`-2` 或其他非法负数维度；
8. 满足第3章公共要求。

本模式不额外增加 Cout、dtype 或 format 白名单，但原图和目标 Conv bias 必须是合法的。

#### 6.3.2 必须不融合

以下任一情况必须不融合：

- 平台不支持 FixPipe；
- 无法取得 FixPipe 能力信息；
- Conv 是 `Conv3D`；
- bias 候选输入不是直接 `Data`；
- Data 映射到父图 `Const`，但又不满足第6.1节的常量模式；
- Data rank 不为1；
- Data shape 包含未知维度。

---

## 7. 明确不融合清单

以下任一条件成立时，必须不融合，且原图保持不变：

| ID | 不融合条件 |
|---|---|
| NF-001 | 融合开关关闭 |
| NF-002 | 融合所需的 shape 无法在图阶段确定，或需要不受控的运行时推导 |
| NF-003 | Conv 类型不是 `Conv2D`、`DepthwiseConv2D`、`Conv3D` |
| NF-004 | Tail 类型不是 `BiasAdd` 或 `Add` |
| NF-005 | Conv 与 Tail 之间不是直接数据边 |
| NF-006 | Tail 不是恰好两个有效数据输入 |
| NF-007 | 无法唯一识别 Conv 输入和 bias 候选输入 |
| NF-008 | Conv 没有任何数据输入，或 Conv 本身不是必要描述完整的合法节点 |
| NF-009 | Conv 的逻辑 bias 输入已连接 |
| NF-010 | Conv 还有 Tail 之外的直接数据消费者 |
| NF-011 | `Add + Variable` |
| NF-012 | bias 来源无法归入 T/C/R/P 模式 |
| NF-013 | C 或 R 常量 bias 路径无法取得恰好一个完整、非空的 bias Tensor，或其数据、描述缺失 |
| NF-014 | 一维 Const bias 使用 `Conv2D`/`DepthwiseConv2D`，且 Conv 输出 OriginFormat 不是 `NCHW`、`NHWC`、`HWCN`，或 `C != Cout` |
| NF-016 | 非一维 Const bias 含有未知或非法维度 |
| NF-017 | 普通非一维 Const bias 中值为1的维度数量小于4 |
| NF-018 | `Conv3D + Add + Reshape` 模式的唯一 bias 来源 rank 不为1 |
| NF-019 | 上述 Reshape 模式的唯一 bias 来源 dtype 不是 fp16/fp32 |
| NF-020 | 上述 Reshape 模式的 shape 输入不是合规的非 Const 映射 `Data`，或缺失、无效、必要语义无法安全确认 |
| NF-021 | `Const bias + Const reshape shape`，包括直接 Const shape 和父图 Const 映射 Data shape |
| NF-022 | 非 FixPipe 平台的 Data Placeholder |
| NF-023 | `Conv3D + Data Placeholder` |
| NF-024 | Data Placeholder rank 不为1或 shape 未知 |
| NF-025 | 必要的平台、拓扑、Tensor 描述或属性信息缺失 |
| NF-026 | 除第6.1.1节已明确的常量来源识别外，存在本文档未支持的额外中间节点或跨子图间接匹配，或控制边无法安全迁移 |
| NF-027 | `Conv2DV2` 或其他未列出的 Conv 类型 |
| NF-028 | 本文档未明确列入融合白名单的其他输入图 |

---

## 8. 融合后的强制目标图

### 8.1 通用目标结构（模式 T/C/P）

融合前：

```mermaid
flowchart LR
    X["特征 X"] --> Conv["受支持 Conv"]
    W["卷积权重 W"] --> Conv
    O["原有其他 Conv 输入"] --> Conv
    Conv --> Tail["BiasAdd / Add"]
    B["合法 bias 来源"] --> Tail
    Tail --> Y1["下游 1"]
    Tail --> YN["下游 N / 图输出"]
```

融合后必须与以下结构对外等价：

```mermaid
flowchart LR
    X["原特征 X"] --> Conv["等价 Conv<br/>存在有效 bias"]
    W["原卷积权重 W"] --> Conv
    O["原有其他 Conv 输入"] --> Conv
    B["合法 bias 来源"] -->|"逻辑 bias 输入看到所属模式规定的有效 shape"| Conv
    Conv --> Y1["原 Tail 下游 1"]
    Conv --> YN["原 Tail 下游 N / 图输出"]
```

当前匹配的 Tail 必须从融合后目标图中删除。

### 8.2 Conv3D + Add + Reshape 目标结构（模式 R）

融合后必须与以下结构对外等价：

```mermaid
flowchart LR
    X --> Conv3D["等价 Conv3D<br/>存在有效 bias"]
    W --> Conv3D
    B["Reshape 前的 Const/Const-backed bias"] -->|"逻辑 bias 输入看到的有效 shape = [C]"| Conv3D
    Conv3D --> Y["原 Add 的全部下游 / 图输出"]

    B -.-> R["原或等价 Reshape（如仍有其他消费者）"]
    S["Reshape shape"] -.-> R
    R -.-> Other["原其他消费者"]
```

连接给 Conv3D bias 的是 `Reshape.input[0]` 的唯一 Const/Const-backed bias，不是 Reshape 输出。

Reshape 还有 Add 之外的消费者时，这些消费者必须继续获得与融合前等价的 Reshape 输出。本 Pass 只删除 Add，
不主动删除 Reshape；Reshape 只被当前 Add 消费时，后续死节点清理可以再删除它。

### 8.3 所有融合模式的共同后置条件

融合成功后必须满足：

1. Conv 的类型和卷积计算语义不变；
2. Conv 的 `x`、`filter` 和所有原有非 bias 输入不得丢失、错位或替换为其他语义输入；
3. Conv 原有的计算属性、shape、dtype、format 和 origin 信息必须保持语义等价；
4. 合法 bias 连接到 Conv 的逻辑 bias 输入（IR input 2）；
5. Conv 的 `has_bias` 语义状态必须为 true，不能仅以 bias 输入边代替；具体属性名或新框架 API 可以采用等价表达；
6. bias 的数值和 dtype 不得改变；
7. Conv 逻辑 bias 输入所观察到的有效 shape 必须是所属模式规定的 shape；Const、FixPipe Data 和 R 模式为规范化后的 `[C]`，Variable 模式不套用 Const 规范化，保留可被 Conv 合法接受的 shape/dtype 数值语义；
8. 当前 Tail 从目标图中删除；
9. Tail 的全部原下游数据消费者改为消费融合后 Conv 的对应输出；
10. Tail 为图输出时，融合后 Conv 输出成为对应图输出；
11. bias 来源或 Reshape 还有其他消费者时，这些消费者观察到的数值、shape、dtype 和 format 语义不得改变；
12. 对相同输入，融合后整图的可观察输出必须与融合前等价。

不要求融合后仍使用同一个 Conv 节点对象或同一节点名称，只要上述可观察功能等价。

已列入第4～6章融合白名单的输入图必须生成本章目标图。如果当前新框架能力无法表达某个已冻结的正例，应报告为实现阻塞，不得将该正例静默改成“正常不融合”。

---

## 9. 属性、dtype、format 和特性要求

以下项目是融合白名单内必须考虑的泛化和验收维度，不是新的融合拓扑：

- group 卷积，`group > 1`，group 是 Cin 和 Cout 的因子，且 Cin 与 Cout 可以不相等；
- 级联 Conv 的 fp16/int8 混合精度场景；
- 合法输入、输出 format 组合；
- 不带 AIPP 的 C04 且非 DMA 场景；
- `split_w`；
- 调优 inner batch；
- conv1d W 切分；
- `load2d`；
- DMA；
- `strideh_opti`；
- Conv2D 属性泛化；
- 合法输入、输出 dtype 组合。

只要输入图属于第4～6章的融合白名单，不得仅因为出现上述某一合法特性而拒绝融合。融合后必须保留这些特性所依赖的输入、属性和 Tensor 语义。

不带 AIPP 的 C04 且非 DMA 场景的测试需要外部开启：

```text
atc --enable_small_channel=1
```

此选项是测试和编译前置条件，不是该 pass 对输入图的改图行为。

SoC 1982 不要求覆盖上述 fp16/int8 混合精度测试。

---

## 10. UT 功能验收要求

UT 是本文档的行为验收，不得以当前实现已有行为反向修改期望。

### 10.1 融合成功用例

每个融合成功用例至少验证：

1. 对应 Tail 已从计算路径移除；
2. Conv 的逻辑 bias 输入连接正确；
3. Conv 的 `has_bias` 语义状态为 true；
4. bias 来源和所属模式规定的 shape 语义正确；
5. Conv 原有非 bias 输入和计算属性保持；
6. Tail 的全部下游消费者和图输出重连正确；
7. 输出 shape、dtype、format 和计算语义等价；
8. 其他不相关节点未被误删或误改。

### 10.2 不融合用例

每个不融合用例至少验证：

1. Tail 仍存在；
2. Conv bias 输入保持原状态；
3. 原数据边、属性、Tensor 描述和图输出未被该 pass 改变。

### 10.3 最低决策覆盖

UT 至少覆盖：

#### 公共拓扑

- 常量模式下三种 Conv 与两种 Tail 的合法正例组合；
- 不受支持的 Conv 和 Tail 类型；
- Conv 已有 bias；
- Conv 有 Tail 之外的数据消费者；
- Conv 只有必需输入，以及存在合法非 bias 可选输入的场景；
- Tail 有一个、多个下游消费者及 Tail 为图输出；
- 固定顺序 `Tail.input[0]=Conv、Tail.input[1]=bias` 的正例，以及交换顺序反例；
- 各模式规定的 shape 正例和必要信息无法确定时的反例；
- 融合开关关闭反例。

#### Variable

- `BiasAdd + Variable` 正例；
- `Add + Variable` 反例；
- `BiasAdd` 固定输入顺序正例，以及交换输入顺序反例。

#### 常量 bias

- 一维 `C == Cout` 正例和 `C != Cout` 反例；
- Conv3D 一维常量正例；
- rank 0、2、3 以及 rank4 中值为1的维度少于4的反例；
- rank4 全部维度为1、其他描述合法的正例；
- rank 大于等于5、至少4个维度值为1的正例；
- 值为1的维度少于4的反例；
- rank 大于等于5的高维正例，并验证规范化后的 `[C]`；
- 含 `-1`、`-2` 的反例；
- 直接 Const 和父图 Const 映射 Data；
- 常量数据缺失反例；
- `NCHW`、`NHWC`、`HWCN` 三种一维 Cout 正例及其他 format 反例；
- 代表性合法 dtype 和非一维 format 组合。

#### Conv3D + Add + Reshape

- Const/Const-backed bias + 合规非 Const 映射 Data shape，rank1，fp16 正例；
- Const/Const-backed bias + 合规非 Const 映射 Data shape，rank1，fp32 正例；
- Const/Const-backed bias + Const shape 反例；
- Const/Const-backed bias + 父图 Const 映射 Data shape 反例；
- bias rank 不为1反例；
- bias dtype 不是 fp16/fp32 反例；
- bias Tensor 缺失、为空或候选不唯一反例；
- Conv、Tail 或 Reshape 拓扑不符合精确模式的反例；
- Reshape 的 shape 输入为其他非 Data 中间节点的反例；
- `Add` 交换输入顺序反例；
- Reshape 存在其他消费者时，验证该路径保持。

#### Data Placeholder

- FixPipe + Conv2D/DepthwiseConv2D + BiasAdd/Add 正例；
- 非 FixPipe 反例；
- Conv3D 反例；
- rank 不为1反例；
- `[-1]`、`[-2]` 反例；
- Data 没有父节点和父节点非 Const 两种正例；
- Data 映射父图 Const 的分类用例；
- Tail 交换输入顺序反例。

#### 属性和特性泛化

- group > 1 且 Cin 与 Cout 不相等；
- fp16/int8 混合精度级联图；
- 代表性输入/输出 dtype 和 format 组合；
- C04、split_w、inner batch、conv1d W 切分、load2d、DMA、strideh_opti；
- Conv 原有输入和属性在融合后完整保留。

### 10.4 旧 UT 场景行为覆盖

旧版11个 UT 的输入图场景必须在新 UT 中获得对应覆盖，冻结结果如下：

| 旧 UT 场景 | 冻结结果 |
|---|---|
| 非 FixPipe，Conv2D + BiasAdd + 一维 Const，Tail 有两个下游消费者 | 融合 |
| Conv2D + Add + Variable | 不融合 |
| 已带 bias 的 Conv2D + BiasAdd | 不融合 |
| Conv3D + Add + Reshape，Reshape 数据输入 rank 为4 | 不融合 |
| 非 FixPipe，Conv2D + BiasAdd + Data Placeholder | 不融合 |
| FixPipe，Conv2D + BiasAdd + 一维 Const，Tail 有两个下游消费者 | 融合 |
| FixPipe，Conv2D + Add + Variable | 不融合 |
| FixPipe，已带 bias 的 Conv2D + BiasAdd | 不融合 |
| FixPipe，Conv3D + Add + Reshape，Reshape 数据输入 rank 为4 | 不融合 |
| FixPipe，Conv2D + BiasAdd + 一维 Data Placeholder | 融合 |
| Conv2D Cout=64，Const bias shape=`[1]` | 不融合 |

---

## 11. 新框架职责参考（非功能需求）

新实现使用 `PatternFusionPass`。为便于后续设计，可大致按以下职责理解：

- `Patterns()`：表达可能进入融合判定的候选拓扑；
- `MeetRequirements()`：判定候选输入图是否属于本文档的融合白名单；
- `Replacement()`：对已确定需要融合的候选生成第8章目标图。

上述只是职责边界参考，不限定：

- Pattern 的数量和具体形式；
- 哪个条件必须写在某个特定函数；
- 使用哪种新框架构图工具；
- 保留原 Conv 还是构造等价 Conv；
- 不可观察死节点的清理时机。

实现验收仍只以本文档的输入图决策和目标图为准。

---

## 12. 项目边界约束

1. 本规则与 `conv2d_to_conv2dv2_fusion_pass` 必须独立共存。
2. 不得修改：
   - `conv2d_to_conv2dv2_fusion_pass.h`
   - `conv2d_to_conv2dv2_fusion_pass.cpp`
3. 当前真实 CMake 配置已核对：融合规则和 UT 由现有配置自动收集，本迁移不需要修改 CMake。
4. 如后续真实 CMake 配置发生变化，必须先报告差异，不得未经确认直接修改 CMake。

---

## 13. 后续评估项（不改变当前冻结需求）

### ISSUE-001：是否支持 `Const bias + Const reshape shape`

当前冻结结果：**不融合**。

该输入图从计算语义上可能具备融合条件，但本次迁移为稳妥保持旧行为，不扩大该融合范围。

本节只记录后续可评估问题，不是当前融合白名单，不得作为当前实现或 UT 期望融合的依据。如后续决定改为融合，必须先提升需求版本，再同步修改决策表、实现和正反 UT。

### ISSUE-002：R 模式 Reshape shape 来源范围收紧

需求 2.3 将 R 模式的 Reshape shape 来源收紧为：

- shape 输入必须直接来自 `Data`；
- 该 Data 没有父图输入映射，或者父图映射节点不是 `Const`；
- shape 描述和必要 shape 语义必须能够在图阶段安全确认。

其他非 Const 中间节点不能仅因为“看起来可以提供 shape”就进入融合。旧代码没有提供足够的正向证据证明所有这类来源都安全，
而错误融合可能造成错误 bias 或 Reshape 语义，因此当前统一不融合。若后续确认某类额外 shape 来源安全，必须提升需求版本并补充正反 UT。

---

## 14. 定稿自查结论

需求 2.3 已按以下项目自查：

- [x] 只定义输入图融合/不融合决策和融合后目标图；
- [x] 没有把旧框架 API、旧改图步骤或旧节点操作方法写成功能需求；
- [x] 新框架部分只保留非约束性的大致职责说明；
- [x] 融合白名单按 Variable、Const、Conv3D Reshape、Data Placeholder 四种模式封闭；
- [x] 文档未明确支持的输入图默认不融合；
- [x] 已要求融合所需信息在图阶段可安全确认；普通 Const/Data 的未知 shape 不融合，Variable 不额外复制 Const 的 shape 拒绝规则；
- [x] 已覆盖融合开关、算子类型、已有 bias、Conv 消费者、Conv 输入数量和 Tail 输入顺序；
- [x] 已覆盖 Variable 训练态的融合和 `Add + Variable` 不融合；
- [x] 已覆盖 Const bias 的 rank、可确认 shape、高维规范化和一维 Cout 检查，并明确一维 Conv2D/DepthwiseConv2D 仅支持 `NCHW`、`NHWC`、`HWCN`，同时保留旧逻辑允许的 rank4 全1边界；
- [x] 已明确融合后 bias 必须连接到 Conv input2，且 Conv 的 `has_bias` 语义状态必须为 true；
- [x] 已明确 R 模式必须唯一解析出恰好一个完整、非空的 bias Tensor；
- [x] 已覆盖 `Conv3D + Add + Reshape` 的精确输入图、合规 Data shape 来源和 fp16/fp32 限制；
- [x] 已将 `Const bias + Const reshape shape` 冻结为不融合，并只在文末记录后续评估项；
- [x] 已覆盖 FixPipe Data Placeholder 的平台、Conv 类型、父图来源和 shape 限制；
- [x] 已明确融合后 bias 连接、Tail 移除、全部下游重连和输出等价；
- [x] 已将 group、混合精度、format、dtype、C04、split_w、inner batch、conv1d W 切分、load2d、DMA 和 strideh_opti 纳入验收范围；
- [x] 已明确与相邻融合规则独立共存，且不修改 CMake。

后续实现和审查必须以本文档为功能边界。如发现需求本身必须改变，应通过版本变更流程处理，不得在修改实现或 UT 时静默改变本文档的融合白名单。
