# BiasAdd-Conv 旧代码行为证据表（行为版）

## 1. 文档目的和判定原则

| 项目 | 内容 |
|---|---|
| 旧 Pass | `../canndev/ops/built-in/fusion_pass/graph_fusion/ai_core/biasadd_conv_fusion_pass.cc` |
| 旧 UT | `../canndev/ops/built-in/tests/ut/graph_fusion/ai_core/biasadd_conv_fusion_test.cpp` |
| 本表目标 | 只冻结“哪些输入图融合、哪些输入图不融合、融合后的外部可观察图结构” |
| 不冻结内容 | 不冻结旧框架 API 的内部实现方式，不要求新框架逐行复刻旧代码 |
| 安全原则 | 不能准确判断满足融合条件，或不能保证融合后图结构安全时，不融合 |
| 兼容原则 | 未经旧代码或明确图行为证据确认的场景，不扩展为新的融合正例 |
| 当前状态 | v1.0，已冻结（2026-07-25）；未修改生产 Pass、UT 和 `biasadd_conv_fusion_behavior_contract.md`；除事实性错误或安全漏洞外不改，新增行为另建版本 |

### 1.1 证据优先级

1. 旧 Pass 的实际控制流；
2. 旧 UT 的实际构图和断言；
3. 旧仓同类行为的旁证；
4. 前期设计文档只作为历史背景，不能覆盖旧生产代码行为。

本表不把 `GetWeights`、`GetParentInput`、`RemoveNode` 等旧接口内部实现写成新框架要求。只记录它们在旧
Pass 中造成的可观察图行为；无法确认的接口结果按安全原则归入“不融合”。

## 2. 融合 Pattern 和拓扑条件

旧 Pattern 位于旧 Pass 第 57-70 行。

| 条件 | 融合要求 | 不满足时 |
|---|---|---|
| Conv 类型 | `Conv2D`、`DepthwiseConv2D`、`Conv3D` | 不融合 |
| Tail 类型 | `BiasAdd` 或 `Add` | 不融合 |
| Conv/Tail 连接 | Conv 必须是 Tail 的直接输入 | 不融合 |
| 输入位置 | `Tail.input0 = Conv`，`Tail.input1 = bias` | 交换顺序不融合 |
| Tail 输出 | Tail 可以有下游数据消费者；输出连接必须能够安全迁移到 Conv | 不能安全迁移时不融合 |
| bias 源 | 不在 Pattern 中固定类型，进入后续 bias 分类和 shape 检查 | 无法分类或无法安全读取时不融合 |

旧 Pass 只有一条 Pattern。旧仓其他 Pass 为支持两个输入顺序，会显式建立两条 Pattern，因此不能把
`Tail.input0 = bias`、`Tail.input1 = Conv` 当作旧 BiasAdd-Conv 的正例。

## 3. 所有场景都必须满足的前置条件

旧 Pass 的 `CheckParam()` 位于第 262-288 行，Fusion 前还会检查平台信息和必要描述。

| 前置条件 | 结果 |
|---|---|
| Conv 和 Tail 节点存在，必要的输入/输出连接和描述可读取 | 否则不融合 |
| Conv 的直接数据消费者数量不超过 1 | 大于 1 时不融合 |
| Conv 至少有一个直接数据输入 | 小于等于 0 时不融合 |
| Conv 的 bias 输入位置未连接 | 已经有 bias 时不融合 |
| 平台信息能够获取 | 不能获取时不融合 |
| Fusion 需要迁移的所有数据边、控制边、图输出边都能安全保持 | 不能保证时不融合 |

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

### 4.2 推理态：直接 Const

直接 `Const` 是普通权重路径的主要正例，必须同时满足第 5 节的 weight 数量、shape 和 Cout 条件。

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

旧代码明确支持的 Conv 输出格式映射为 `NCHW`、`NHWC`、`HWCN`。其他格式不能准确确定 Cout 时不融合。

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

## 6. 融合后的外部可观察结构

融合成功后，目标图必须等价于：

```text
X -------------> Conv -----------------> 原 Tail 的所有下游消费者
W -------------> Conv
Bias ----------> Conv.input2

Conv.has_bias = true
BiasAdd/Add 被删除
```

具体要求：

| 项目 | 融合后要求 |
|---|---|
| Conv 节点 | 保留原 Conv 的节点语义和原有卷积属性 |
| Conv input0/input1 | 保持原连接和含义 |
| Conv input2 | 连接被确认的 bias 源 |
| Conv bias 属性 | `has_bias` 为 true |
| bias descriptor | 按路径使用原始或规范化后的 shape；dtype、format 和必要 origin 描述不能错误丢失 |
| Tail | 原 BiasAdd/Add 节点从图中删除 |
| Tail 下游 | Tail 的所有外部数据消费者改为接收 Conv 输出，不得丢失或重复连接 |
| 图输出 | 如果 Tail 连接到图输出，图输出语义必须保持 |
| 控制边 | 原有控制依赖必须保持；如果新框架不能证明控制边可安全迁移，则不融合 |
| Reshape | Conv3D + Add + Reshape 场景只删除 Add，不主动删除 Reshape |
| Tail 属性 | 不把 BiasAdd/Add 的无关属性错误复制到 Conv |
| 新节点 | 本融合不需要创建额外计算节点 |

旧代码会原地更新 bias 节点 descriptor，因此如果 bias 节点被其他消费者共享，新实现只有在能够保证其他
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
| Conv2D/DepthwiseConv2D 一维 bias 与 Cout 不等 | 不融合 |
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
- NCHW、HWCN 和不支持 format；
- Conv 直接多消费者拒绝；
- Tail 直接作为图输出；
- StreamSwitch 和其他控制边；
- bias 节点被多个消费者共享；
- 输入顺序交换；
- `Constant` 或其他中间 bias 源；
- 缺失 descriptor、空 weight、空连接等安全拒绝场景；
- 融合后 Conv input2、has_bias、bias descriptor 和下游边的完整断言。

## 10. 复核结论和冻结边界

本版证据表已经将重点从旧 API 内部实现转为图行为：

1. Pattern 只负责确定 Conv、Tail 和固定端口拓扑；
2. 行为分类只说明 bias 来源、shape、dtype、平台和连接条件；
3. Replacement 的目标只说明融合后 Conv、bias、Tail 删除和外部连接；
4. 无法确认的 API 结果不扩展为正例，而是安全不融合；
5. 对旧代码可能崩溃的非法图，新实现采用安全拒绝，不复现崩溃；
6. 对已明确满足条件、且能保证融合后结构完整的图，不应因为没有旧 API 逐行证据而一律拒绝。

因此，本版可以作为后续行为合同修订的基础，但仍需在合同定稿前将第 9 节缺口转成新框架 UT，重点验证：

- 正确融合后的 input2、has_bias、bias shape/format；
- Tail 多消费者和图输出连接；
- Variable、FixPipe Data、Conv3D Reshape 三条特殊路径；
- 共享 bias 和非法图的安全拒绝。
