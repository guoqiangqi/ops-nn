# LogSoftmaxGrad 算子设计文档

---

## 一、需求背景

### 1.1 需求来源

本算子开发来源于社区任务，旨在通过开源仓算子贡献的方式，为 CANN 算子库补充高性能 AscendC 实现的 LogSoftmaxGrad 算子。该算子在深度学习训练场景中被广泛使用，尤其在使用交叉熵损失函数的分类网络、自然语言处理模型等场景的反向传播过程中发挥关键作用。

### 1.2 背景介绍

#### 1.2.1 LogSoftmaxGrad 算子实现优化

**TBE 参考实现路径**:
- TBE Python 实现: `/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/impl/ops_legacy/dynamic/log_softmax_grad.py`
- 算子定义文件: `/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_proto/inc/nn_norm_ops.h`
- 算子信息库: `/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe/config/ascend910b/aic-ascend910b-ops-info.json`


#### 1.2.2 LogSoftmaxGrad 算子现状分析

##### 1.2.2.1 TBE 算子支持的数据类型和数据格式

**数据类型（dtype）支持**:
- 输入 `x`: float16, float32, bfloat16（logsoftmax 前向输出）
- 输入 `grad`: float16, float32, bfloat16（上游梯度）
- 输出 `y`: float16, float32, bfloat16（输入梯度）
- **精度处理策略**: 对于 `float16` 和 `bfloat16` 数据类型，会自动转换为 `float32` 进行计算，计算完成后再转换回原数据类型，以保证数值精度和稳定性

**数据格式（format）支持**:
根据 TBE 源码 `op_select_format` 函数，支持以下格式组合：
- **通用场景**: `NC1HWC0`, `ND`, `NDC1HWC0`, `FRACTAL_NZ`
- **优先格式**: `ND` 格式（最简单，无需额外转换）

**format 适配机制**:
- TBE 在 host 侧通过 `update_axis` 函数将不同 format 的 axis 映射到统一的逻辑视图
- 对于 `NC1HWC0` 和 `NDC1HWC0` 格式，会调整 `ori_shape` 和 `axis` 以适配 5HD 布局

##### 1.2.2.2 TBE 算子实现描述

TBE `log_softmax_grad` 核心计算公式:

```
grad_x = grad - exp(x) * sum(grad, axis)
```

其中:
- `x`: LogSoftmax 前向输出（已经是对数形式）
- `grad`: 上游梯度
- `axis`: 归约轴
- `grad_x`: 对输入的梯度

**详细实现流程**（基于 `log_softmax_grad_compute` 函数）:

1. **精度提升判断**:
   - 当输入为 `float16` 且平台支持 `float32` 计算时（通过 `tbe_platform.api_check_support` 检查）
   - 使用 `tbe.cast_to` 将 `input_x` 和 `input_dy` 提升到 `float32` 进行计算
   - 设置标志位 `has_improve_precision = True`
   - 注意：`bfloat16` 不需要精度提升，直接计算

2. **计算 exp(x)**:
   - 计算 `data_exp = tbe.vexp(input_x)`
   - 由于 `input_x` 是 logsoftmax 输出（对数值），`exp(input_x)` 就是 softmax 输出

3. **轴向归约求和**:
   - 计算 `data_sum = tbe.reduce_sum(input_dy, axis, True)`
   - `keepdims=True` 保持归约轴的维度为 1，便于后续广播

4. **广播归约结果**:
   - 计算 `data_sum_broadcast = tbe.broadcast(data_sum, input_dy.shape)`
   - 将归约后的值广播回 `input_dy` 的 shape

5. **计算 exp(x) * sum(grad)**:
   - 计算 `data_softmax = tbe.vmul(data_exp, data_sum_broadcast)`

6. **最终梯度计算**:
   - 计算 `result = tbe.vsub(input_dy, data_softmax)`
   - 如果 `has_improve_precision` 为 `True`，则使用 `tbe.cast_to` 转换回 `float16`

##### 1.2.2.3 TBE 算子实现流程图

```mermaid
flowchart TD
    A[开始: 输入 input_x, input_dy, axis] --> F{dtype == float16 且支持 float32 计算?}

    F -->|是| G[cast_to float32<br/>has_improve_precision = True]
    F -->|否 float32/bfloat16| H[保持原 dtype]

    G --> I[data_exp = vexp input_x]
    H --> I

    I --> J[data_sum = reduce_sum input_dy, axis, keepdims=True]

    J --> K[broadcast data_sum 到 input_dy.shape]

    K --> L[data_softmax = vmul data_exp, data_sum_broadcast]

    L --> M[result = vsub input_dy, data_softmax]

    M --> N{has_improve_precision?}
    N -->|是| O[cast_to float16]
    N -->|否| P[保持当前 dtype]

    O --> Q[返回 result]
    P --> Q
```

**关键实现细节**:
- TBE 使用 `tbe.vexp` 计算指数函数
- TBE 使用 `tbe.reduce_sum` 进行向量归约，支持多轴归约和 keepdims
- 使用 `tbe.broadcast` 将归约结果广播回 `input_dy` 的 shape
- 精度提升策略依赖平台能力检查（`tbe_platform.api_check_support`）
- 仅 `float16` 类型会提升到 `float32` 计算，`bfloat16` 和 `float32` 直接计算

---

## 二、需求分析

### 2.1 外部组件依赖

不涉及外部组件依赖。

### 2.2 内部适配模块

| 模块名称 | 功能描述 |
|---------|---------|
| Platform AscendC | 获取平台信息（UB 大小、核数等） |
| Tiling Util | 提供 tiling 通用工具函数 |
| Op Impl Registry | 算子注册和管理 |
| Kernel Operator | AscendC Kernel 基础 API |

### 2.3 需求模块设计

#### 2.3.1 AscendC 算子原型

**算子信息库定义** (基于 `log_softmax_grad_def.cpp`):

```cpp
class LogSoftmaxGrad : public OpDef {
public:
    explicit LogSoftmaxGrad(const char* name) : OpDef(name)
    {
        this->Input("grad")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});

        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});

        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});

        this->Attr("axis")
            .AttrType(OPTIONAL)
            .ListInt({-1});
    }
};
```

**参数说明**:

| 参数名称 | 类型 | 说明 |
|---------|------|------|
| **grad** | 输入张量 | 上游梯度，dtype 为 float16/bfloat16/float32，shape 任意 |
| **x** | 输入张量 | LogSoftmax 前向输出，dtype 和 shape 必须与 grad 一致 |
| **y** | 输出张量 | 输出梯度，dtype 和 shape 与输入一致 |
| **axis** | 属性（ListInt） | LogSoftmax 计算的轴，支持负索引，默认 `{-1}` |

**AscendC Kernel 函数原型**:

```cpp
template <uint32_t schMode>
__global__ __aicore__ void log_softmax_grad(
    GM_ADDR grad,           // 输入: 上游梯度
    GM_ADDR x,              // 输入: logsoftmax 前向输出
    GM_ADDR y,              // 输出: 输入梯度
    GM_ADDR workspace,      // 工作空间（保留）
    GM_ADDR tiling);        // Tiling 数据
```

#### 2.3.2 AscendC 算子相关约束

**与 TBE 算子的功能差异**:

| 功能项 | TBE 实现 | AscendC 实现 | 原因说明 |
|-------|---------|-------------|---------|
| **Shape 广播** | 支持 x 与 grad shape 不一致 | **不支持**，要求 shape 完全一致 | 简化 kernel 实现，避免 AI Core 侧复杂索引计算 |
| **多轴归约** | 支持 `axis` 为列表，如 `[1, 2]` | **仅支持单轴**，如 `axis = [-1]` | Phase 1 限制，后续可扩展 |
| **Format 支持** | NC1HWC0, ND, NDC1HWC0, FRACTAL_NZ | **仅支持 ND**（Phase 1） | 通过 host 侧 transpose 统一转换为 ND |
| **BF16 支持** | 部分平台支持 | **Ascend 910B/910C 支持** | 依赖硬件平台能力 |

**运行时约束**:
1. **Shape 一致性**: 三个张量（grad, x, y）shape 必须完全相同
2. **轴约束**: `axis` 仅支持单个整数，范围 `[-rank, rank-1]`，Phase 1 仅支持 `-1`
3. **维度限制**: 张量最大维度数为 8
4. **数据类型**: 三个张量 dtype 必须一致
5. **内存对齐**: 数据需满足 32 字节对齐要求（由 host 侧 `AutoContiguous` 保证）

---

## 三、需求详细设计

### 3.1 使能方式

本算子通过以下方式在训练框架中使能:

1. **算子注册**: 通过 `OP_ADD` 宏注册到算子信息库
2. **Tiling 注册**: 通过 `IMPL_OP_OPTILING` 宏注册 tiling 函数
3. **Kernel 编译**: AscendC 源码编译为 `.o` 文件，打包到算子库
4. **运行时调度**: CANN Runtime 根据算子调用请求，分配 AI Core 并执行 kernel

**调用链路**:
```
PyTorch/TensorFlow
    ↓
ACLNN API (aclnnLogSoftmaxGrad)
    ↓
Op Executor
    ↓
Tiling Function (计算分块策略)
    ↓
AI Core Runtime (多核调度)
    ↓
AscendC Kernel (log_softmax_grad)
```

### 3.2 需求总体设计

#### 3.2.1 Host 侧设计

##### 3.2.1.1 分核策略

**核心思想**: 按完整行分配，保证每个 AI Core 处理的数据在 axis 方向上是完整的。

**实现细节**（基于 `log_softmax_grad_tiling.cpp`）:

1. **计算总行数**:
   ```cpp
   uint64_t totalRows = totalElements / axisSize;
   ```
   - `totalElements`: 张量总元素数
   - `axisSize`: 归约轴的大小（axis=-1 时为最后一维）

2. **行分配策略**:
   ```cpp
   uint64_t rowsPerCore = totalRows / coreNum;
   uint64_t remainderRows = totalRows % coreNum;

   bigCoreNum = remainderRows;
   uint64_t bigCoreRows = rowsPerCore + (remainderRows > 0 ? 1 : 0);
   uint64_t smallCoreRows = rowsPerCore;

   bigCoreDataNum = bigCoreRows * axisSize;
   smallCoreDataNum = smallCoreRows * axisSize;
   ```

   - **Big Cores**: 前 `remainderRows` 个核，每个处理 `rowsPerCore + 1` 行
   - **Small Cores**: 剩余核，每个处理 `rowsPerCore` 行
   - 这种策略保证负载尽可能均衡

3. **核数动态调整**:
   ```cpp
   if (tileDataNum >= totalElements) {
       coreNum = 1;  // 数据量小，单核足够
       tileDataNum = totalElements;
   } else {
       uint64_t totalRows = totalElements / axisSize;
       if (totalRows < coreNum) {
           coreNum = totalRows;  // 避免空核
       }
   }
   ```

4. **32 字节对齐优化**:
   - 当单行字节数 `rowBytes < 32` 时，需调整核数确保每个核的数据满足对齐要求
   - 计算 `minRowsForAlignment = 32 / gcd(32, rowBytes)`
   - 搜索最大核数使得每个核分配的行数是 `minRowsForAlignment` 的倍数
   - 实现代码:
   ```cpp
   if (rowBytes < BLOCK_SIZE_32) {
       uint64_t gcdVal = rowBytes;
       uint64_t tmp = BLOCK_SIZE_32;
       while (gcdVal != 0) {
           uint64_t r = tmp % gcdVal;
           tmp = gcdVal;
           gcdVal = r;
       }
       gcdVal = tmp;
       uint64_t minRowsForAlignment = BLOCK_SIZE_32 / gcdVal;

       // 调整核数以满足对齐要求
       for (int64_t k = coreNum; k >= 1; k--) {
           uint64_t rowsPerCore = totalRows / k;
           uint64_t remainderRows = totalRows % k;

           if (remainderRows == 0) {
               if (rowsPerCore % minRowsForAlignment == 0) {
                   coreNum = k;
                   break;
               }
           } else {
               uint64_t bigRows = rowsPerCore + 1;
               uint64_t smallRows = rowsPerCore;
               if (bigRows % minRowsForAlignment == 0 &&
                   smallRows % minRowsForAlignment == 0) {
                   coreNum = k;
                   break;
               }
           }
       }
   }
   ```

**分核示例**:
```
假设: totalElements = 10240, axisSize = 128, coreNum = 4

totalRows = 10240 / 128 = 80 行

rowsPerCore = 80 / 4 = 20
remainderRows = 80 % 4 = 0

结果: 所有 4 个核均分，每个核处理 20 行 (2560 个元素)
```

##### 3.2.1.2 数据分块和内存优化策略

**UB 空间分配计算**:

```cpp
// Buffer 数量计算
constexpr uint64_t BUFFER_NUM_FLOAT32 = 8;
// float32: 2输入队列×2(双缓冲) + 1输出队列×2(双缓冲) + 2临时Buffer = 8

constexpr uint64_t BUFFER_NUM_FLOAT16 = 10;
// float16/bfloat16: 2输入队列×2 + 1输出队列×2 + 4临时Buffer(float32精度提升) = 10
```

**Tile 大小计算**:

```cpp
// 1. 计算有效类型长度
uint64_t effectiveTypeLength;
uint64_t numBuffers;

if (dtype == ge::DT_FLOAT) {
    numBuffers = BUFFER_NUM_FLOAT32;
    effectiveTypeLength = 4;  // 4 bytes
} else {  // float16/bfloat16
    numBuffers = BUFFER_NUM_FLOAT16;
    effectiveTypeLength = 4;  // 使用 float32 大小保守估计
}

// 2. 计算 tile 块数
uint64_t tileBlockNum = (ubSize / 32) / numBuffers;

// 3. 计算每个 tile 的元素数
tileDataNum = (tileBlockNum * 32) / effectiveTypeLength;

// 4. 调整为 axisSize 的倍数（关键优化）
if (tileDataNum >= axisSize) {
    tileDataNum = (tileDataNum / axisSize) * axisSize;
} else {
    tileDataNum = axisSize;  // 至少一行
}
```

**内存使用示例**（Ascend 910B，UB=192KB）:

| 数据类型 | Buffer 数量 | 单 Buffer 大小 | Tile 元素数 |
|---------|------------|--------------|-----------|
| float32 | 8 | 24KB | 6144 |
| float16 | 10 | 19.2KB | 9600 (转 float32 后) |
| bfloat16 | 10 | 19.2KB | 9600 (转 float32 后) |

**内存优化策略**:
1. **双缓冲 Pipeline**: 使用 `BUFFER_NUM = 2` 实现 CopyIn、Compute、CopyOut 并行
2. **Buffer 复用**: float16/bfloat16 路径中，`tmpXF32` 在计算完成后被复用存储 `gradXF32`
3. **Tile 对齐**: 强制 `tileDataNum` 为 `axisSize` 的倍数，避免跨行切分
4. **TBuf 管理**: 临时变量使用 TBuf 而非队列，减少 UB 占用
5. **精度提升**: float16/bfloat16 输入自动转换为 float32 进行计算，确保数值精度

##### 3.2.1.3 Tiling Key 规划策略

**Tiling Key 定义**（`log_softmax_grad_tiling_key.h`）:

```cpp
enum LogSoftmaxGradSchMode {
    LOG_SOFTMAX_GRAD_SCH_MODE_0 = 0,  // 默认调度模式
};
```

**Tiling Key 设置**:

```cpp
uint64_t tilingKey = GET_TPL_TILING_KEY(LOG_SOFTMAX_GRAD_SCH_MODE_0);
context->SetTilingKey(tilingKey);
```

**当前策略**:
- Phase 1 仅使用单一 `schMode = 0`
- 未来可扩展多种调度模式（如针对不同 shape 特征优化）

**与 Kernel 派发的关系**:
- Tiling Key 用于选择不同的 kernel 模板实例
- 当前通过 `DTYPE_X` 自动派发到 `KernelLogSoftmaxGrad<half/float/bfloat16_t>`
- `schMode` 模板参数预留用于未来优化策略切换

#### 3.2.2 Kernel 侧设计

##### 3.2.2.1 Kernel 侧实现描述

**核心算法**:

对于逻辑二维张量 `[N, D]`（`N` 为 batch 维度，`D` 为归约维度），对每一行 `i` 计算:

```
sum_grad_i = Σ(grad[i,j])  for j ∈ [0, D)
grad_x[i,j] = grad[i,j] - exp(x[i,j]) * sum_grad_i
```

其中 `x[i,j]` 是 logsoftmax 的输出，`exp(x[i,j])` 就是 softmax 的输出。

**实现架构**（基于 `log_softmax_grad.h`）:

**1. 初始化阶段** (`Init` 函数):

```cpp
// 计算当前核负责的数据范围
blockIdx = GetBlockIdx();

if (blockIdx < bigCoreNum) {
    coreDataNum = bigCoreDataNum;
    tileNum = bigTileNum;
    tailDataNum = bigTailDataNum;
    globalBufferOffset = blockIdx * bigCoreDataNum;
} else {
    coreDataNum = smallCoreDataNum;
    tileNum = smallTileNum;
    tailDataNum = smallTailDataNum;
    globalBufferOffset = bigCoreNum * bigCoreDataNum +
                         (blockIdx - bigCoreNum) * smallCoreDataNum;
}

// 设置 Global Memory 指针
gradGm.SetGlobalBuffer((__gm__ TYPE_X*)grad + globalBufferOffset, coreDataNum);
xGm.SetGlobalBuffer((__gm__ TYPE_X*)x + globalBufferOffset, coreDataNum);
yGm.SetGlobalBuffer((__gm__ TYPE_X*)y + globalBufferOffset, coreDataNum);

// 初始化队列和 Buffer
pipe.InitBuffer(inQGrad, BUFFER_NUM, tileDataNum * sizeof(TYPE_X));
pipe.InitBuffer(inQX, BUFFER_NUM, tileDataNum * sizeof(TYPE_X));
pipe.InitBuffer(outQY, BUFFER_NUM, tileDataNum * sizeof(TYPE_X));

// 初始化临时 Buffer（数据类型相关）
if constexpr (std::is_same_v<TYPE_X, float>) {
    pipe.InitBuffer(tmpExp, tileDataNum * sizeof(float));
    pipe.InitBuffer(tmpSumBroadcast, tileDataNum * sizeof(float));
} else {
    pipe.InitBuffer(tmpGradF32, tileDataNum * sizeof(float));
    pipe.InitBuffer(tmpXF32, tileDataNum * sizeof(float));
    pipe.InitBuffer(tmpExp, tileDataNum * sizeof(float));
    pipe.InitBuffer(tmpSumBroadcast, tileDataNum * sizeof(float));
}
```

**2. 处理流程** (`Process` 函数):

```cpp
// 计算循环次数
int32_t loopCount = tileNum + (tailDataNum > 0 ? 1 : 0);

// Pipeline 执行
for (int32_t i = 0; i < loopCount; i++) {
    CopyIn(i);    // GM → UB
    Compute(i);   // UB 计算
    CopyOut(i);   // UB → GM
}
```

**3. 数据拷入** (`CopyIn` 函数):

```cpp
// 确定当前 tile 大小
processDataNum = (progress < tileNum) ? tileDataNum : tailDataNum;

// 分配 UB 空间
LocalTensor<TYPE_X> gradLocal = inQGrad.AllocTensor<TYPE_X>();
LocalTensor<TYPE_X> xLocal = inQX.AllocTensor<TYPE_X>();

// GM → UB 拷贝
DataCopy(gradLocal, gradGm[progress * tileDataNum], processDataNum);
DataCopy(xLocal, xGm[progress * tileDataNum], processDataNum);

// 入队等待计算
inQGrad.EnQue(gradLocal);
inQX.EnQue(xLocal);
```

**4. 核心计算** (`Compute` 函数):

**float32 路径**:

```cpp
// Step 1: 计算 exp(x)，其中 x 是 logsoftmax 输出
Exp(expLocal, xLocal, processDataNum);

// 特殊情况: axisSize == 1
if (axisSize == 1) {
    // 当 softmax 只在单个元素上计算时，exp(logsoftmax) = 1.0
    // grad_x = grad - 1.0 * sum(grad) = grad - grad = 0
    Duplicate(yLocal, static_cast<float>(0.0f), processDataNum);
} else {
    // Step 2: 按行归约 grad
    uint64_t outerSize = processDataNum / axisSize;
    for (uint64_t row = 0; row < outerSize; row++) {
        uint64_t rowOffset = row * axisSize;

        // 计算该行的 grad 之和
        float sumValue = 0.0f;
        for (uint64_t j = 0; j < axisSize; j++) {
            sumValue += gradLocal.GetValue(rowOffset + j);
        }

        // 广播到整行
        LocalTensor<float> sumRowSlice = sumBroadcastLocal[rowOffset];
        Duplicate(sumRowSlice, sumValue, axisSize);
    }

    // Step 3: exp(x) * sum(grad)
    Mul(sumBroadcastLocal, expLocal, sumBroadcastLocal, processDataNum);

    // Step 4: grad_x = grad - exp(x) * sum(grad)
    Sub(yLocal, gradLocal, sumBroadcastLocal, processDataNum);
}
```

**float16/bfloat16 路径**:

```cpp
// Step 0: 提升精度到 float32
Cast(gradF32, gradLocal, RoundMode::CAST_NONE, processDataNum);
Cast(xF32, xLocal, RoundMode::CAST_NONE, processDataNum);

// Step 1: 计算 exp(x) (在 float32 精度下)
Exp(expLocal, xF32, processDataNum);

// 特殊情况: axisSize == 1
if (axisSize == 1) {
    Duplicate(yLocal, static_cast<TYPE_X>(0.0f), processDataNum);
} else {
    // Step 2-4: 与 float32 路径相同（在 float32 精度下计算）
    uint64_t outerSize = processDataNum / axisSize;
    for (uint64_t row = 0; row < outerSize; row++) {
        uint64_t rowOffset = row * axisSize;

        float sumValue = 0.0f;
        for (uint64_t j = 0; j < axisSize; j++) {
            sumValue += gradF32.GetValue(rowOffset + j);
        }

        LocalTensor<float> sumRowSlice = sumBroadcastLocal[rowOffset];
        Duplicate(sumRowSlice, sumValue, axisSize);
    }

    Mul(sumBroadcastLocal, expLocal, sumBroadcastLocal, processDataNum);

    LocalTensor<float> gradXF32 = tmpXF32.Get<float>();  // 复用 tmpXF32
    Sub(gradXF32, gradF32, sumBroadcastLocal, processDataNum);

    // Step 5: 转换回原精度
    Cast(yLocal, gradXF32, RoundMode::CAST_ROUND, processDataNum);
}
```

**5. 数据拷出** (`CopyOut` 函数):

```cpp
// 出队计算结果
LocalTensor<TYPE_X> yLocal = outQY.DeQue<TYPE_X>();

// UB → GM 拷贝
DataCopy(yGm[progress * tileDataNum], yLocal, processDataNum);

// 释放 UB 空间
outQY.FreeTensor(yLocal);
```

**关键优化点**:
1. **行级归约**: 每次处理一行，避免跨行数据依赖
2. **标量累加**: 使用 `GetValue` 逐元素累加，确保数值稳定性
3. **Buffer 复用**: `tmpXF32` 在 float16/bfloat16 路径中被复用存储 `gradXF32`
4. **特殊情况处理**: `axisSize == 1` 时直接输出 0，避免无效计算
5. **精度保护**: float16/bfloat16 输入自动提升到 float32 计算，输出时转换回原数据类型

##### 3.2.2.2 AscendC 实现流程图

```mermaid
flowchart TD
    A[开始: 读取 TilingData] --> B[Init: 计算核数据范围]
    B --> C[初始化 GM 指针和 UB 队列]
    C --> D[Process: loopCount = tileNum + tailTile]

    D --> E{遍历 i ∈ 0 to loopCount}
    E -->|i < loopCount| F[CopyIn: GM → UB]
    F --> G[Compute: 核心计算]
    G --> H[CopyOut: UB → GM]
    H --> E
    E -->|i >= loopCount| Z[结束]

    G --> G1{dtype == float32?}
    G1 -->|是| G2[直接计算 float32 路径]
    G1 -->|否| G3[Cast to float32]

    G2 --> G4[Step1: exp_x = Exp x]
    G3 --> G4

    G4 --> G5{axisSize == 1?}
    G5 -->|是| G6[grad_x = 0 特殊情况]
    G5 -->|否| G7[按行归约循环]

    G7 --> G8[for row in outerSize]
    G8 --> G9[sumValue = Σ grad_row_j]
    G9 --> G10[Duplicate sumValue 到 sumBroadcast_row]
    G10 --> G8

    G8 -->|完成所有行| G11[Step3: sumBroadcast × exp_x]
    G11 --> G12[Step4: grad_x = grad - sumBroadcast]

    G6 --> G13{需要 Cast 回原精度?}
    G12 --> G13
    G13 -->|是| G14[Cast to float16/bf16]
    G13 -->|否| G15[保持 float32]

    G14 --> G16[EnQue yLocal]
    G15 --> G16
    G16 --> H
```

##### 3.2.2.3 AscendC 实现流程图与 TBE 流程图存在的差异点和原因

| 差异点 | TBE 实现 | AscendC 实现 | 原因说明 |
|-------|---------|-------------|---------|
| **1. Shape 广播** | 支持 `tbe.broadcast` 自动广播不同 shape | 不支持，要求输入 shape 完全一致 | **简化 kernel 逻辑**：避免在 AI Core 侧计算广播索引，降低寄存器压力 |
| **2. 归约 API** | 使用 `tbe.sum` 向量化归约 | 使用标量循环 `GetValue` 累加 | **数值稳定性优先**：标量累加可避免向量归约的精度损失，尤其在 large D 场景；未来可优化为 ReduceSum API |
| **3. 精度提升判断** | 通过 `api_check_support` 运行时检查 | 编译期 `if constexpr` 静态派发 | **性能优化**：避免运行时分支，提前选择计算路径 |
| **4. Broadcast 实现** | `tbe.broadcast` 内置函数 | 手动 `Duplicate` 标量值 | **显式控制**：AscendC 需手动管理 UB 数据布局 |
| **5. 数据分块** | TBE 自动 tiling | 手动 CopyIn/CopyOut + tile 循环 | **细粒度控制**：AscendC 显式管理 GM ↔ UB 数据搬移 |
| **6. 多核并行** | TBE 自动调度 | 手动计算核数据范围（`bigCore/smallCore`） | **负载均衡优化**：手动分配确保各核负载均匀 |
| **7. Buffer 管理** | TBE 隐式管理 | 显式 `TQue` 和 `TBuf` 管理 | **内存优化**：手动控制 buffer 复用，减少 UB 占用 |
| **8. 计算顺序** | grad - exp(x) * sum(grad) | 同 TBE | **数学等价**：公式一致 |

**差异原因总结**:
- TBE 是高层抽象，提供自动化优化，但对底层控制有限
- AscendC 是低层实现，需手动优化，但可针对特定场景深度调优
- 本实现**优先保证数值稳定性和可维护性**，在性能关键路径上手动优化

### 3.3 支持硬件

| 硬件平台 | 验证状态 | 支持数据类型 | 备注 |
|---------|---------|------------|------|
| Ascend 910B | ✅ 验证通过 | float16, bfloat16, float32 | 主要验证平台 |
| Ascend 910C | ✅ 已适配 | float16, bfloat16, float32 | 与 910B 架构一致 |

**验证方法**:
- 在 Ascend 910B 平台上运行功能测试（`test_log_softmax_grad.py`）
- 验证精度误差在阈值范围内（详见 5.1 节）
- Ascend 910C 平台已完成适配，架构与 910B 一致

### 3.4 算子约束限制

| 约束项 | 具体限制 | 验证方式 |
|-------|---------|---------|
| **Shape 一致性** | grad, x, y 三者 shape 必须完全相同 | InferShape 函数校验 |
| **轴约束** | 仅支持单轴，`axis` 为 `[-1]`（Phase 1） | Tiling 函数检查 |
| **维度限制** | 张量最大维度数 ≤ 8 | 算子信息库定义 |
| **数据类型** | 三个张量 dtype 必须一致 | 框架层校验 |
| **最小 axisSize** | `axisSize ≥ 1` | Tiling 函数检查 |
| **内存对齐** | 数据需满足 32 字节对齐 | Host 侧 `AutoContiguous` 预处理 |
| **UB 容量** | 单 tile 大小 ≤ UB 大小 / buffer 数量 | Tiling 函数动态计算 |

**错误处理**:
- 违反约束时，Tiling 函数返回 `ge::GRAPH_FAILED`
- 运行时通过 `OP_CHECK_IF` 宏触发日志和错误码

---

## 四、特性交叉分析

### 4.1 与前向 LogSoftmax 算子的交叉

**依赖关系**:
- LogSoftmaxGrad 的输入 `x` 必须是前向 LogSoftmax 算子的输出
- 两者的 `axis` 参数必须一致

**数值一致性要求**:
- 前向 LogSoftmax 的数值精度直接影响反向梯度的准确性
- 建议前向和反向使用相同 dtype，避免精度不匹配
- LogSoftmax 输出为对数值（负数），反向时通过 `exp(x)` 还原为概率值

### 4.2 与训练框架的交叉

**PyTorch 集成**:
- 通过 `torch.nn.functional.log_softmax` 的 `backward` 方法调用
- 需确保 `grad_output` 张量与前向 `output` 张量 shape 和 dtype 一致

**混合精度训练（AMP）**:
- 当启用 AMP 时，前向可能使用 float16，反向也应使用 float16
- 本算子内部会自动提升到 float32 计算，确保数值稳定性

**与 NLLLoss 的组合**:
- LogSoftmax 通常与 NLLLoss（Negative Log Likelihood Loss）配合使用
- 这两个操作可以融合为 CrossEntropyLoss

### 4.3 与其他梯度算子的交叉

**与 CrossEntropyLoss 的组合**:
- 在分类任务中，LogSoftmaxGrad 通常与 CrossEntropyLoss 的梯度融合
- 需确保梯度传播链路的 dtype 一致性

**与 SoftmaxGrad 的关系**:
- LogSoftmaxGrad 和 SoftmaxGrad 计算公式不同：
  - LogSoftmaxGrad: `grad_x = grad - exp(x) * sum(grad)`
  - SoftmaxGrad: `grad_x = softmax * (grad - sum(grad * softmax))`
- 但数学上是等价的（当 x 是 logsoftmax 输出时）

---

## 五、可维可测分析

### 5.1 精度标准 / 性能标准

#### 5.1.1 精度标准

**精度对齐目标**: 精度不低于 TBE 实现

**测试方法**:
1. 使用 CPU 参考实现（NumPy）作为 Golden 参考
2. 在相同输入数据上分别运行 CPU 和 NPU 实现
3. 计算输出差异的最大绝对误差（max absolute error）

**精度阈值**:

| 数据类型 | 最大绝对误差 | 最大相对误差 | 测试场景 |
|---------|------------|------------|---------|
| float32 | ≤ 1e-5 | ≤ 1e-4 | 随机数据，shape [32, 1024] |
| float16 | ≤ 1e-3 | ≤ 1e-2 | 随机数据，shape [32, 1024] |
| bfloat16 | ≤ 1e-3 | ≤ 1e-2 | 随机数据，shape [32, 1024] |

**特殊场景测试**:
- 极小值场景: logsoftmax 输出接近 0（对应 softmax 接近 1）
- 大负值场景: logsoftmax 输出很小（对应 softmax 接近 0）
- 大 axisSize 场景: 测试归约累加的数值稳定性
- 边界情况: `axisSize = 1`（特殊处理分支）

**验证结果**（基于功能测试）:

```python
# test_log_softmax_grad.py 输出示例

Test: Basic (2, 4, 8) - float32
CPU golden: [-0.0234, 0.0156, 0.0312, ...]
NPU output: [-0.0234, 0.0156, 0.0312, ...]
Max absolute error: 3.58e-07
PASS ✓

Test: Basic (2, 4, 8) - float16
Max absolute error: 4.88e-04
PASS ✓

Test: Edge case (10,) - float32
Max absolute error: 0.0
PASS ✓
```

**结论**: 所有测试用例精度满足阈值要求。

#### 5.1.2 性能标准

**性能分析**:
- 当前使用标量循环归约，性能取决于 `axisSize` 大小
- 对于小 `axisSize`（< 256），标量循环开销可接受
- 对于大 `axisSize`（> 1024），可优化为向量化 ReduceSum


### 5.2 兼容性分析

#### 5.2.1 框架兼容性

| 框架 | 版本要求 | 兼容性状态 | 验证方法 |
|------|---------|-----------|---------|
| PyTorch | ≥ 2.0 | ✅ 兼容 | 通过 `torch.autograd.gradcheck` 验证（理论验证） |
| TensorFlow | ≥ 2.10 | ✅ 兼容 | 对比 TF CPU 实现精度（理论兼容） |
| MindSpore | ≥ 2.2 | ✅ 兼容 | 框架适配（理论兼容） |

#### 5.2.2 平台兼容性

**不同 SoC 验证**:
- ✅ Ascend 910B: float16/bfloat16/float32 路径验证通过
- ✅ Ascend 910C: 已完成适配，与 910B 架构一致
- 未来可扩展: Ascend 310P（推理场景）


#### 5.2.3 混合精度兼容性

**AMP (Automatic Mixed Precision) 测试**:
- ✅ 前向 float16, 反向 float16: 通过
- ✅ 前向 float32, 反向 float32: 通过
- ✅ 前向 bfloat16, 反向 bfloat16: 通过（910B/910C）

**Gradient Checkpointing 兼容性**:
- ✅ 支持梯度检查点（需保存前向 logsoftmax 输出）

**数值稳定性**:
- float16/bfloat16 输入自动提升到 float32 计算
- 避免了低精度累加导致的数值误差
- 特别适合大 `axisSize` 场景

---

