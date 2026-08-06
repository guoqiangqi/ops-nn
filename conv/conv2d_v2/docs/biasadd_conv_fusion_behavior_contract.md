# BiasAdd-Conv 融合行为合同

## 1. 文档状态和基线

| 项目 | 内容 |
|---|---|
| 文档状态 | **待审定，不是最终冻结版本** |
| 需求版本 | **2.7** |
| 规则 | `BiasaddConvFusionPass` |
| 旧行为基线 | `canndev` 旧 Pass `.cc`，commit `f2bab1800e1e50381fdf84ec9b120483687d1382` |
| 旧 Pass | `canndev/ops/built-in/fusion_pass/graph_fusion/ai_core/biasadd_conv_fusion_pass.cc` |
| 旧头文件 | `canndev/ops/built-in/fusion_pass/graph_fusion/ai_core/biasadd_conv_fusion_pass.h` |
| 旧 UT | `canndev/ops/built-in/tests/ut/graph_fusion/ai_core/biasadd_conv_fusion_test.cpp` |

本合同只规定三类内容：

1. 哪些输入图执行融合并成功融合；
2. 哪些输入图不执行融合或融合不成功；
3. 成功融合后对外可观察的目标图结构。

本合同不规定旧框架 API、旧代码的改图顺序、节点对象复用方式、新框架的 Pattern 数量、
`MeetRequirements`/`Replacement` 的具体实现，或 UT 的编写方式。

## 2. 使用资料和判定顺序

功能行为以旧 Pass `.cc` 为唯一基线。

- 旧 Pass `.h` 只用于确认接口和成员状态；
- 旧 UT 只用于确认实际构图和已经执行过的结果，未覆盖不等于旧代码不支持；
- 旧仓算子定义只用于确认输入图是否合法及算子计算语义；
- 当前 CANN 9.0.0 IR 只用于确认目标图能否合法构造，不得反向缩小旧 Pass 的融合范围。

核查旧 Pass 时采用“封闭基线、受控发现”：可以继续跟踪旧 `.cc` 中影响融合决策的辅助分支，
但不得因此新增旧代码没有的融合场景或拒绝条件。

## 3. 术语和固定拓扑

### 3.1 支持的算子

Conv 仅包括：

- `Conv2D`；
- `DepthwiseConv2D`；
- `Conv3D`。

Tail 仅包括：

- `BiasAdd`；
- `Add`。

### 3.2 Tail 输入顺序

候选拓扑必须满足：

```text
Tail.input[0] = Conv 输出
Tail.input[1] = bias 候选输入
```

交换为 `Tail.input[0] = bias`、`Tail.input[1] = Conv` 的图不属于旧 Pass 的融合正例，
不得因 Add 的数学交换性而扩展支持。

### 3.3 Conv 的 bias 输入

当前 Conv 逻辑输入中，bias 是 input2。候选 Conv 的 bias input2 必须尚未连接。

### 3.4 当前输入域说明

当前规则的目标输入图不包含 Conv 的 `offset_w` 输入节点。本条是输入域说明，
不是新增“检测到 `offset_w` 就拒绝融合”的 Pass 分支；本合同只对当前输入域内的图给出融合行为结论。

## 4. 所有模式的公共融合条件

以下条件同时满足时，输入图才进入模式判断：

1. Conv 和 Tail 的类型在第3.1节支持范围内；
2. Conv 与 Tail 之间是直接数据边，且输入顺序符合第3.2节；
3. Tail 的 bias 候选输入存在；
4. Conv 的直接数据消费者数量不大于1；
5. Conv 至少存在一个直接数据输入；
6. Conv 的逻辑 bias input2 未连接；
7. 平台信息能够成功取得；
8. 旧 Pass 成功路径所需的节点、输入边、输出描述和 bias 来源能够取得。

融合开关属于外部调度条件：

- 外部开关关闭时，调度器不调用本 Pass，图保持不变；
- 本 Pass 不新增或读取另一套业务开关。

Tail 可以有一个或多个下游消费者，也可以是图输出。成功融合后，这些外部数据连接由目标 Conv
输出承接，具体实现方式不属于本合同。

## 5. 模式 T：Variable 训练态

### 5.1 融合条件

输入图满足以下条件时融合：

```text
Conv2D/DepthwiseConv2D/Conv3D
        │
        ▼
BiasAdd.input[0]

Variable ─────────────► BiasAdd.input[1]
```

附加条件：

1. Tail 必须是 `BiasAdd`；
2. bias 候选输入必须直接来自 `Variable`；
3. Variable 的输出描述和节点连接能够作为目标 Conv 的 bias 输入。

Variable 路径不套用普通 Const 路径的 shape 规范化、`dim == 1` 数量、`-1/-2` 或 Cout 检查。

### 5.2 不融合条件

以下图不融合：

```text
Conv -> Add
Variable -> Add.input[1]
```

也就是说，`Conv + Add + Variable` 必须拒绝；`Conv + BiasAdd + Variable` 才属于训练态正例。

## 6. 模式 C：Const 或父图 Const 映射 Data

### 6.1 常量来源

常量 bias 来源包括：

- Tail.input[1] 直接来自 `Const`；
- Tail.input[1] 直接来自 `Data`，且该 Data 能映射到父图 `Const`。

旧 Pass 必须能够取得一个 bias 权重对象，并且该权重对象不能为空；无法取得权重、权重数量不为1或常量来源不属于上述范围时，
不融合。

父图 Const 映射 Data 属于 C 模式，不属于 P 模式。

### 6.2 一维 bias

当 bias shape rank 为1时：

1. bias shape 保持为原一维 shape；
2. 对 `Conv2D` 和 `DepthwiseConv2D`，根据 Conv 输出的 `OriginFormat` 确定 Cout：
   - `NCHW` 使用轴1；
   - `NHWC` 使用轴3；
   - `HWCN` 使用轴2；
3. 对 `Conv2D` 和 `DepthwiseConv2D`，bias 的唯一维度必须等于按上述规则得到的 Cout；
4. `Conv3D` 的一维 bias 不执行该 Cout 比较。

如果 `Conv2D`/`DepthwiseConv2D` 的输出 `OriginFormat` 无法按上述布局解释，不融合。

本规则不另行增加 Add 广播轴、dtype 提升、舍入或 payload 字节数检查；合法输入图仍须满足原 Add/BiasAdd 算子自身的输入约束。

### 6.3 非一维 bias

当 bias shape rank 不为1时：

1. 遍历 shape 的每个维度；出现 `-1` 或 `-2` 时不融合；
2. shape 中值为1的维度数量必须不少于4；
3. 不限制非1维的数量；
4. 取遍历过程中最后一个非1维作为 C；
5. 规范化后的 bias shape 为 `[C]`；如果所有维度都是1，则 C 为1，规范化为 `[1]`。

除上述旧 Pass 已执行的条件外，不增加正数、元素数量、payload 字节数或广播轴检查。

### 6.4 C 模式不融合条件

- bias 不是直接 Const 或父图 Const 映射 Data；
- 无法取得恰好一个 bias 权重；
- bias 权重对象为空；
- 非一维 shape 含 `-1` 或 `-2`；
- 非一维 shape 中值为1的维度少于4；
- `Conv2D`/`DepthwiseConv2D` 一维 bias 的长度不等于按 OriginFormat 得到的 Cout；
- 其他公共条件不满足。

特别地，旧 Pass 的常量权重数量规则使以下 R 图不进入 C 模式：

```text
Reshape.input[0] = Const bias
Reshape.input[1] = Const shape
```

这类 `Const bias + Const reshape shape` 图当前不融合。

## 7. 模式 R：Conv3D + Add + Reshape

### 7.1 融合条件

输入图必须是：

```text
Conv3D ───────────────► Add.input[0]

Const/父图 Const 映射 Data bias ─► Reshape.input[0]
任意合法 shape 输入 ────────────► Reshape.input[1]
Reshape ───────────────────────► Add.input[1]
```

同时满足：

1. Conv 类型是 `Conv3D`；
2. Tail 类型是 `Add`；
3. Add.input[1] 直接来自 Reshape；
4. Reshape 必须同时存在两个必选输入：`input[0]` 为 bias 数据，`input[1]` 为 shape Tensor；
5. Reshape 的数据输入 rank 为1；
6. 在 Reshape 的全部上游输入中，恰有一个输入能够解析出 bias 权重；
7. bias 来源为 Const 或父图 Const 映射 Data；
8. bias 来源的输出 dtype 为 `float16` 或 `float32`；
9. shape 输入必须存在，但不能形成第二个 bias weight 候选；
10. Reshape 的权重数量满足旧 Pass 的单一 bias 权重条件；
11. 其他公共条件满足。

Reshape 的 shape 输入不限定必须是 `Data`。只要该输入存在、没有造成旧 Pass 识别出的第二个
bias weight 候选，且满足旧 Pass 成功路径，即可按 R 模式判断。直接 Const 或父图 Const 映射 Data
作为 Reshape shape 时，由于常量权重数量不再满足旧 Pass 条件，不融合。

### 7.2 R 模式不融合条件

- Conv 不是 `Conv3D`；
- Tail 不是 `Add`；
- Add.input[1] 不是直接 Reshape 输出；
- Reshape 缺少 `input[0]` bias 数据输入或 `input[1]` shape 输入；
- Reshape 数据输入 rank 不是1；
- bias 来源无法解析为 Const 或父图 Const 映射 Data；
- bias dtype 不是 `float16` 或 `float32`；
- Reshape 的全部上游中不存在恰好一个 bias weight 候选，或 shape 输入形成第二个 bias weight 候选；
- Reshape 的常量权重数量不满足旧 Pass 的单一 bias 权重条件；
- 其他公共条件不满足。

## 8. 模式 P：FixPipe 直接 Data Placeholder

### 8.1 融合条件

输入图必须是：

```text
Conv2D/DepthwiseConv2D ─► BiasAdd/Add.input[0]
Data Placeholder ───────► BiasAdd/Add.input[1]
```

同时满足：

1. 平台支持 FixPipe；
2. Conv 不是 `Conv3D`；
3. Tail 是 `BiasAdd` 或 `Add`；
4. bias 候选输入直接来自 Data；
5. 该 Data 不被识别为父图 Const 映射 Data；
6. Data 输出 shape rank 为1；
7. Data 的唯一维度不是 `-1` 或 `-2`；
8. 其他公共条件满足。

P 模式不增加 Cout、广播轴、dtype、format 或 payload 检查。

### 8.2 P 模式不融合条件

- 平台不支持 FixPipe或平台信息无法取得；
- Conv 是 `Conv3D`；
- bias 候选输入不是直接 Data；
- Data 被识别为父图 Const 映射 Data；
- Data shape rank 不是1；
- Data 唯一维度为 `-1` 或 `-2`；
- 其他公共条件不满足。

父图 Const 映射 Data 如果未满足 C 模式条件，不得降级为 P 模式。

## 9. 默认不融合范围

除第5～8章明确成功路径外，以下情况不融合：

- Conv 或 Tail 类型不支持；
- Conv 与 Tail 不是直接连接；
- Tail 输入顺序交换；
- Conv 直接数据消费者数量大于1；
- Conv 没有数据输入；
- Conv bias input2 已连接；
- 平台信息获取失败；
- bias 来源无法进入 T、C、R、P 中任一旧成功路径；
- 旧 Pass 对应分支返回非成功结果。

“默认不融合”只用于封闭旧 Pass 已有的候选范围，不得解释为可以新增任意安全检查。

## 10. 成功融合后的目标图

### 10.1 T/C/P 通用结构

融合前：

```text
X ─────────────► Conv ─────────► Tail ─────────► Y1/Y2/.../图输出
W ─────────────► Conv             ▲
原有其他 Conv 输入 ─► Conv        │
B ────────────────────────────────┘
```

融合后：

```text
X ─────────────► Conv' ─────────► Y1/Y2/.../图输出
W ─────────────► Conv'
原有其他 Conv 输入 ─► Conv'
B ─────────────► Conv'.bias（逻辑 input2）
```

目标图必须满足：

1. Conv 的卷积类型和原有卷积语义保持；
2. 原有 x、filter 以及当前输入域内存在的其他合法 Conv 输入保持；当前输入域不包含 `offset_w`；
3. bias 源连接到 Conv 的逻辑 bias input2；
4. Conv 具有带 bias 的语义状态；
5. Tail 从计算路径中移除；
6. Tail 原有数据下游和图输出改由 Conv' 输出承接；
7. 外部可观察的计算图结构与融合前等价。

T/C/P 的 bias 源分别为：

- T：Variable；
- C：Const 或父图 Const 映射 Data；
- P：直接 Data Placeholder。

### 10.2 R 目标结构

融合前：

```text
B ─► Reshape ─► Add ─► Y
S ─► Reshape      ▲
                  │
X ─► Conv3D ──────┘
W ─► Conv3D
```

融合后：

```text
B ─────────────► Conv3D'.bias（逻辑 input2）
X ─────────────► Conv3D' ─────► Y
W ─────────────► Conv3D'
```

同时：

1. 连接给 Conv3D bias 的是 Reshape 数据输入的 bias 来源，不是 Reshape 输出；
2. Add 从计算路径中移除；
3. Add 的原下游和图输出改由 Conv3D' 输出承接；
4. Reshape 及其 shape 输入不因本规则被强制删除；如果仍有其他消费者，其原有数据路径保留；
5. Reshape 没有其他消费者时，是否清理由后续死节点清理处理，不属于本 Pass 行为合同。

## 11. 明确不属于本合同的内容

以下内容不能在后续实现中被当作新增融合或拒绝条件：

- Add 广播轴与 Conv 通道轴的额外等价检查；
- 常量 payload 字节数、元素数和 dtype 的额外一致性检查；
- 非一维 bias 必须恰好只有一个非1维；
- 所有维度必须为正；
- Conv3D 一维 bias 的额外 Cout 检查；
- P 模式额外的 Cout、dtype、format 检查；
- R shape 输入必须直接来自 Data；
- Reshape.output0 元素数和运行时 shape 一致性检查；
- 未知 Conv 属性的封闭复制清单或因此产生的拒绝；
- 旧 API、旧改图顺序、节点身份或节点名称要求；
- 通过当前 CANN IR 不方便实现而新增的业务拒绝条件。

如果新框架无法构造第10章规定的目标图，应报告为实现问题；不能未经需求版本变更直接把旧成功路径改成不融合。

## 12. 版本变更规则

以后只有在以下情况之一发生时，才提升需求版本：

- 新增或删除融合场景；
- 改变已有输入图的融合/不融合结论；
- 改变融合后的外部目标图结构。

新框架接口变化、Pattern 数量变化、Replacement 的实现变化和 UT 组织变化，不改变本合同版本。
