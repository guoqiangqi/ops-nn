# 需求背景（required）

## 需求来源

本需求来源于 CANN 算子任务 `InplaceSigmoid`，任务书地址：

<https://gitcode.com/cann/cann-ops-competitions/blob/master/04_tasks/01_community-task-2026/docs/202605/InplaceSigmoid_task_doc.md>

设计文档模板参考：

<https://gitcode.com/cann/cann-ops-competitions/blob/master/04_tasks/01_community-task-2026/resources/design_template.md>

代码结构参考 `ops-nn` 仓库已有 `Sigmoid` 样例：

<https://gitcode.com/cann/ops-nn/tree/master/activation/sigmoid>

本次算子开发目录为：

```text
experimental/activation/inplace_sigmoid
```

## 背景介绍

### InplaceSigmoid 算子实现优化

`InplaceSigmoid` 是 Sigmoid 激活函数的原地版本，对输入 Tensor 中每个元素执行 Sigmoid 计算，并将结果直接写回输入 Tensor 对应的设备内存。

计算公式：

```text
selfRef = 1 / (1 + exp(-selfRef))
```

原地算子无需额外输出 Tensor 对象，可减少内存占用和输出管理开销，适用于训练、推理和模型后处理等需要就地更新激活值的场景。

本任务基于现有 `activation/sigmoid` 样例进行结构参考，使用 Ascend C 编程语言实现 `InplaceSigmoid` 算子，并补齐任务书要求的数据类型和测试覆盖。

### InplaceSigmoid 算子 TBE 实现现状分析

根据任务书要求，`InplaceSigmoid` 需要对标内置 TBE 版本行为，尤其关注 `INT16`、`INT8`、`UINT8` 等整型输入的结果一致性。

现有 `activation/sigmoid` 样例中，`aclnnInplaceSigmoid` 接口采用两段式 ACLNN 调用方式，第一段接口构建执行器并计算 workspace，第二段接口通过 `CommonOpExecutorRun` 执行。其原地路径通过将 `selfRef` 同时作为输入和输出，配合 `Contiguous`、`Cast`、`Sigmoid`、`ViewCopy` 完成计算和写回。

对标 TBE 能力分析如下：

| 参数 | 参数含义 | 数据类型 | 支持数据类型 | 约束 | 形状 |
| --- | --- | --- | --- | --- | --- |
| `selfRef` | 输入/输出 Tensor | tensor | `float16`、`float32`、`bfloat16`、`int16`、`int8`、`uint8` | 原地写回，输入输出 dtype 和 shape 不变 | `0-8` 维 |

计算公式：

```text
selfRef = 1 / (1 + exp(-selfRef))
```

### InplaceSigmoid 算子功能分析

`InplaceSigmoid` 算子功能：对 `selfRef` 逐元素执行 Sigmoid 运算，并将结果原地写回。

输入：`selfRef`

输出：`selfRef`

支持数据类型：`float16`、`float32`、`bfloat16`、`int16`、`int8`、`uint8`

支持广播：不支持广播

支持空 Tensor：支持

支持非连续 Tensor：支持

# 需求分析（required）

## 需求描述

使用 Ascend C 编程语言实现 `InplaceSigmoid` 算子。算子需要放在 `experimental/activation/inplace_sigmoid` 目录下，目录结构参考 `activation/sigmoid` 样例代码，仅提供原地 ACLNN 接口：

```cpp
aclnnStatus aclnnInplaceSigmoidGetWorkspaceSize(
    aclTensor *selfRef,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

aclnnStatus aclnnInplaceSigmoid(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    const aclrtStream stream);
```

算子需支持 `float16`、`float32`、`bfloat16`、`int16`、`int8`、`uint8` 数据类型，结果精度不低于 TBE 版本，对整型类型需重点对标内置 TBE 行为。

## 需求拆解

1. 支持原地接口 `aclnnInplaceSigmoidGetWorkspaceSize` 和 `aclnnInplaceSigmoid`。
2. 支持 `float16`、`float32`、`bfloat16`、`int16`、`int8`、`uint8` 数据类型。
3. 支持 `0-8` 维 Tensor。
4. 支持空 Tensor。
5. 支持非连续 Tensor。
6. 不支持广播，输入输出均为同一个 Tensor。
7. Host 侧完成参数校验、InferShape、Tiling 和 workspace 计算。
8. Kernel 侧完成 `CopyIn -> Compute -> CopyOut`，并保证原地读写正确。
9. 精度不低于 TBE 版本。
10. 目录结构参考 `activation/sigmoid`，文档、样例、UT、ST 配套齐全。

# 详细设计（required）

## 算子分析

### 数学公式

```text
selfRef = 1 / (1 + exp(-selfRef))
```

公式说明：

- `selfRef` 调用前作为输入 Tensor。
- `selfRef` 调用后作为输出 Tensor。
- 每个元素独立计算，不依赖其他元素。

### 支持数据类型

| 数据类型 | Kernel 计算类型 | 写回类型 | 说明 |
| --- | --- | --- | --- |
| `float16` | `float32` | `float16` | 升精度计算后写回 |
| `float32` | `float32` | `float32` | 直接计算 |
| `bfloat16` | `float32` | `bfloat16` | 升精度计算后写回 |
| `int16` | `float32` | `int16` | Cast 到 `float32` 计算后写回 |
| `int8` | `float32` | `int8` | Cast 到 `float32` 计算后写回 |
| `uint8` | `float32` | `uint8` | Cast 到 `float32` 计算后写回 |

整型路径的最终 Cast 规则以 CANN 对标 TBE 结果为准。

### 支持形状

- 支持 `0-8` 维 Tensor。
- 支持标量 Tensor，即 rank 为 0。
- 支持空 Tensor。
- 支持非连续 Tensor。
- 不支持广播。

## 算子实现

### 实现方案

本算子整体分为 ACLNN 接口层、Host 侧算子信息与 Tiling、Kernel 侧计算三个部分。

接口层采用两段式调用。第一段接口中，`selfRef` 既作为输入又作为输出参与执行图构建；第二段接口直接执行第一段接口返回的 executor。

总体流程如下：

```mermaid
flowchart TD
    A["用户调用 aclnnInplaceSigmoidGetWorkspaceSize"] --> B["检查 selfRef / workspaceSize / executor"]
    B --> C["检查 dtype / rank / format"]
    C --> D{"是否为空 Tensor"}
    D -- 是 --> E["返回 workspaceSize 和 executor"]
    D -- 否 --> F["创建 aclOpExecutor"]
    F --> G["selfRef 执行 Contiguous"]
    G --> H{"是否需要 Cast 到 float32"}
    H -- 是 --> I["Cast(selfRef, float32)"]
    H -- 否 --> J["调用 L0 InplaceSigmoid"]
    I --> J
    J --> K{"结果 dtype 是否等于 selfRef dtype"}
    K -- 否 --> L["Cast 回 selfRef dtype"]
    K -- 是 --> M["ViewCopy 写回 selfRef"]
    L --> M
    M --> N["返回 workspaceSize 和 executor"]
    N --> O["用户申请 workspace"]
    O --> P["用户调用 aclnnInplaceSigmoid"]
    P --> Q["CommonOpExecutorRun 执行"]
```

目录结构参考 `activation/sigmoid`，规划如下：

```text
experimental/activation/inplace_sigmoid
├── CMakeLists.txt
├── README.md
├── docs
│   ├── DESIGN.md
│   └── aclnnInplaceSigmoid.md
├── examples
│   └── test_aclnn_inplace_sigmoid.cpp
├── op_api
│   ├── aclnn_inplace_sigmoid.cpp
│   ├── aclnn_inplace_sigmoid.h
│   ├── inplace_sigmoid.cpp
│   └── inplace_sigmoid.h
├── op_graph
│   ├── CMakeLists.txt
│   └── inplace_sigmoid_proto.h
├── op_host
│   ├── inplace_sigmoid_def.cpp
│   ├── inplace_sigmoid_infershape.cpp
│   └── arch35
│       ├── inplace_sigmoid_tiling_arch35.cpp
│       └── inplace_sigmoid_tiling_arch35.h
├── op_kernel
│   ├── inplace_sigmoid_apt.cpp
│   └── arch35
│       ├── inplace_sigmoid_bf16.h
│       ├── inplace_sigmoid_f16.h
│       ├── inplace_sigmoid_f32.h
│       ├── inplace_sigmoid_int16.h
│       ├── inplace_sigmoid_int8.h
│       └── inplace_sigmoid_uint8.h
└── tests
    ├── assets
    │   └── golden.py
    ├── st
    │   └── aclnnInplaceSigmoid
    └── ut
        ├── op_api
        ├── op_host
        └── op_kernel
```

#### 3.2.1 host 侧设计：

host 侧包含算子定义、InferShape、参数校验、Tiling 和 workspace 计算。

算子定义：

```cpp
this->Input("x")
    .ParamType(REQUIRED)
    .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16,
               ge::DT_INT16, ge::DT_INT8, ge::DT_UINT8})
    .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
             ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
    .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                         ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
this->Output("y")
    .ParamType(REQUIRED)
    .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16,
               ge::DT_INT16, ge::DT_INT8, ge::DT_UINT8})
    .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
             ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
    .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND,
                         ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
```

InferShape：

```text
y.shape = x.shape
```

参数校验流程：

```mermaid
flowchart TD
    A["开始参数校验"] --> B{"selfRef 是否为空"}
    B -- 是 --> X1["ACLNN_ERR_PARAM_NULLPTR"]
    B -- 否 --> C{"workspaceSize / executor 是否为空"}
    C -- 是 --> X1
    C -- 否 --> D{"dtype 是否支持"}
    D -- 否 --> X2["ACLNN_ERR_PARAM_INVALID"]
    D -- 是 --> E{"rank 是否 <= 8"}
    E -- 否 --> X2
    E -- 是 --> F["校验通过"]
```

tiling 策略：

`InplaceSigmoid` 不支持广播，计算过程不依赖维度间关系。因此 host 侧将输入 Tensor 按 storage shape 展平成一维向量，仅根据元素总数、dtype 长度、UB 大小和 core 数进行切分。

需要传递到 Kernel 侧的关键参数包括：

```cpp
struct InplaceSigmoidTilingData {
    uint64_t smallCoreDataNum;
    uint64_t bigCoreDataNum;
    uint64_t finalBigTileNum;
    uint64_t finalSmallTileNum;
    uint64_t tileDataNum;
    uint64_t smallTailDataNum;
    uint64_t bigTailDataNum;
    uint64_t tailBlockNum;
};
```

##### 1. 分核策略：

优先使用满核原则，并按 32B block 对齐后的数据块数进行多核切分。

如果核间可以均分，各 core 处理相同数量的数据块；如果不能均分，则将余出的数据块分配给前若干 core，形成大核和小核：

```text
totalBlockNum = ceil(totalBytes / blockSize)
usedCoreNum = min(maxCoreNum, totalBlockNum)
blockPerCore = totalBlockNum / usedCoreNum
tailBlockNum = totalBlockNum % usedCoreNum
```

前 `tailBlockNum` 个 core 为大核，处理 `blockPerCore + 1` 个 block；剩余 core 为小核，处理 `blockPerCore` 个 block。

对于小 shape，可限制启用 core 数，避免调度开销大于计算收益。

##### 2. 数据分块和内存优化策略：

充分使用 UB 空间，同时保证不同 dtype 路径所需的输入、输出、Cast 和临时计算 buffer 均可容纳。

UB buffer 估算如下：

| dtype | 计算 dtype | UB 主要 buffer | 说明 |
| --- | --- | --- | --- |
| `float32` | `float32` | input、output、tmp、ones | 直接计算 |
| `float16` | `float32` | input、output、cast、tmp、ones | 升精度计算 |
| `bfloat16` | `float32` | input、output、cast、tmp、ones | 升精度计算 |
| `int16` | `float32` | input、output、cast、tmp、ones | Cast 到 float32 |
| `int8` | `float32` | input、output、cast、tmp、ones | Cast 到 float32 |
| `uint8` | `float32` | input、output、cast、tmp、ones | Cast 到 float32 |

单次 tile 元素数计算原则：

```text
tileDataNum = floor((ubSize / bufferFactor) / blockSize) * blockSize / typeSize
```

其中 `bufferFactor` 按 dtype 计算路径确定，`typeSize` 为输入 dtype 字节数。尾块通过 `smallTailDataNum` 和 `bigTailDataNum` 记录真实处理元素数，避免越界访问。

##### 3. tilingkey 规划策略：

需要 tilingkey 的情况：Kernel 侧需要根据 dtype 选择不同模板分支。

规划如下：

| TilingKey | dtype | 说明 |
| --- | --- | --- |
| `100000000000100` | `float16` | 升精度计算后写回 |
| `200000000000100` | `bfloat16` | 升精度计算后写回 |
| `300000000000100` | `float32` | 直接计算 |
| `400000000000100` | `int16` | Cast 到 float32 计算后写回 |
| `500000000000100` | `int8` | Cast 到 float32 计算后写回 |
| `600000000000100` | `uint8` | Cast 到 float32 计算后写回 |

#### 3.2.2 kernel 侧设计：

Kernel 侧分为 `Init` 和 `Process` 两个阶段。`Process` 阶段包括 `CopyIn`、`Compute`、`CopyOut`。

Kernel 总体流程：

```mermaid
flowchart TD
    A["Kernel 入口 inplace_sigmoid"] --> B["读取 TilingData"]
    B --> C["根据 TilingKey 选择 dtype 模板"]
    C --> D["Init: 设置 GM 地址、core 数据区间、UB 队列"]
    D --> E["Process: 遍历当前 core 的 tile"]
    E --> F["CopyIn: selfRef GM -> UB"]
    F --> G["Compute: Cast + Sigmoid + CastBack"]
    G --> H["CopyOut: UB -> selfRef GM"]
    H --> I{"是否还有 tile"}
    I -- 是 --> E
    I -- 否 --> J["Kernel 结束"]
```

Kernel 计算流程：

```text
tmp = -x
tmp = exp(tmp)
tmp = tmp + 1
y = 1 / tmp
```

伪代码：

```cpp
Muls(computeTensor, inputTensor, -1.0f, processDataNum);
Exp(computeTensor, computeTensor, processDataNum);
Adds(computeTensor, computeTensor, 1.0f, processDataNum);
Div(outputTensor, onesTensor, computeTensor, processDataNum);
```

原地读写策略：

1. 当前 tile 先从 `selfRef` GM 地址完整搬入 UB。
2. UB 中完成 Cast 和 Sigmoid 计算。
3. 当前 tile 结果写回原 GM 地址。

由于每个 tile 写回前已经完成输入搬入，同地址写回不会破坏当前 tile 的输入；不同 core 处理的数据区间不重叠，避免跨核写冲突。

Kernel dtype 分支：

| 输入 dtype | 计算路径 | 输出写回 |
| --- | --- | --- |
| `float32` | 直接使用 `float` 计算 | 写回 `float` |
| `float16` | Cast 到 `float` 计算 | Cast 回 `half` |
| `bfloat16` | Cast 到 `float` 计算 | Cast 回 `bfloat16_t` |
| `int16` | Cast 到 `float` 计算 | Cast 回 `int16_t` |
| `int8` | Cast 到 `float` 计算 | Cast 回 `int8_t` |
| `uint8` | Cast 到 `float` 计算 | Cast 回 `uint8_t` |

ACLNN 调用链如下：

```mermaid
sequenceDiagram
    participant User
    participant API1 as aclnnInplaceSigmoidGetWorkspaceSize
    participant Executor as aclOpExecutor
    participant L0 as l0op::InplaceSigmoid
    participant API2 as aclnnInplaceSigmoid
    participant Runtime as CommonOpExecutorRun

    User->>API1: selfRef, workspaceSize, executor
    API1->>API1: 参数校验
    API1->>Executor: CREATE_EXECUTOR
    API1->>Executor: Contiguous / Cast
    API1->>L0: InplaceSigmoid
    L0-->>Executor: result
    API1->>Executor: CastBack / ViewCopy(selfRef)
    API1-->>User: workspaceSize, executor
    User->>API2: workspace, workspaceSize, executor, stream
    API2->>Runtime: CommonOpExecutorRun
    Runtime-->>API2: aclnnStatus
    API2-->>User: aclnnStatus
```

## 支持硬件

| 支持的芯片版本 | 涉及勾选 |
| --- | --- |
| Atlas A2 训练系列产品/Atlas A2 推理系列产品 | √ |

## 算子约束限制

1. 不支持广播。
2. 仅支持 `ND` 格式。
3. 支持 `0-8` 维 Tensor，rank 大于 8 时返回参数错误。
4. 支持空 Tensor。
5. 支持非连续 Tensor，ACLNN 层通过 `Contiguous` 和 `ViewCopy` 处理。
6. 原地写回后 `selfRef` 的 shape、dtype 和视图语义保持不变。
7. 整型输出结果需要严格对标 TBE 和 CANN Cast 语义。

# 可维可测分析

## 精度标准/性能标准

| 验收标准 | 描述(不涉及说明原因) | 标准来源 |
| --- | --- | --- |
| 精度标准 | 不低于 TBE 版本；`float32`、`float16`、`bfloat16` 与 golden 误差满足阈值；`int16`、`int8`、`uint8` 与对标结果一致 | 任务书/TBE 对标 |
| 性能标准 | 不低于 TBE 版本；大 shape 场景多核并行，单 tile 仅一次 GM 读和一次 GM 写 | 任务书/TBE 对标 |

精度建议阈值：

| dtype | 精度标准 |
| --- | --- |
| `float32` | `rtol=1e-4, atol=1e-4` |
| `float16` | `rtol=1e-3, atol=1e-3` |
| `bfloat16` | `rtol=4e-3, atol=4e-3` |
| `int16` | 与 TBE/golden 完全一致 |
| `int8` | 与 TBE/golden 完全一致 |
| `uint8` | 与 TBE/golden 完全一致 |

Golden 生成方式：

```python
def inplace_sigmoid_golden(x):
    input_dtype = x.dtype
    compute = x.astype("float32")
    res = 1.0 / (1.0 + np.exp(-compute))
    return res.astype(input_dtype, copy=False)
```

测试覆盖：

| 测试项 | 用例说明 | 预期 |
| --- | --- | --- |
| 正常功能 | `float16`、`float32`、`bfloat16`、`int16`、`int8`、`uint8` | 返回成功，结果正确 |
| 空 Tensor | shape 为 `[0]` | 返回成功 |
| 标量 | shape 为 `[]` | 返回成功，结果正确 |
| 8 维 Tensor | rank 等于 8 | 返回成功 |
| 超 8 维 Tensor | rank 等于 9 | 返回参数错误 |
| 空指针 | `selfRef == nullptr` | 返回空指针错误 |
| 非法 dtype | 如 `int64`、`bool`、`double`、`complex64` | 返回参数错误 |
| 非连续 Tensor | stride 非连续视图 | 返回成功，按视图写回 |
| 大 shape | 如 `[1024, 1024]` | 返回成功，结果正确，性能达标 |

## 兼容性分析

本算子为 `experimental/activation/inplace_sigmoid` 下新增实验算子，不修改现有 `activation/sigmoid` 目录和已有 `aclnnSigmoid/aclnnInplaceSigmoid` 实现，不涉及对存量算子的兼容性破坏。

对外接口名称与任务书要求保持一致，后续若与内置 `aclnnInplaceSigmoid` 同名集成，需要通过构建系统、算子包安装路径和符号导出策略避免重复注册或符号冲突。
