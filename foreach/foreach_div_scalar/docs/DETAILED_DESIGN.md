# ForeachDivScalar 设计文档

## 1. 概述

### 1.1 基本信息

| 项目 | 内容 |
|-----|------|
| 算子名称 | ForeachDivScalar |
| 算子类别 | Elementwise（逐元素，TensorList 批量处理） |
| 支持数据类型 | FLOAT32, FLOAT16, BFLOAT16 |
| **目标芯片** | Ascend910B |
| **目标架构** | arch32 |
| 编译宏架构 | DAV_2201 |

### 1.2 算子功能

ForeachDivScalar 对输入张量列表（TensorList）中的每个张量逐元素除以同一标量值。该算子通过单次 kernel 调用批量处理多个张量，减少 kernel launch 开销，适用于优化器中的梯度缩放等场景。

### 1.3 数学公式

$$
x = [x_0, x_1, \ldots, x_{n-1}]
$$

$$
y_i = \frac{x_i}{\text{scalar}} \quad (i = 0, 1, \ldots, n-1)
$$

其中：
- `x` 是输入张量列表，包含 n 个张量
- `scalar` 是标量张量（元素个数为 1）
- `y` 是输出张量列表，每个 `y_i` 的 shape 和 dtype 与对应 `x_i` 一致

### 1.4 需求追溯

| 需求项 | 需求文档章节 | 设计覆盖章节 |
|-------|-------------|-------------|
| TensorList 输入输出 | 4.2 输入输出规格 | 3.2 TilingData, 3.3 Kernel 设计 |
| FLOAT32/FLOAT16/BFLOAT16 支持 | 4.3 数据类型支持 | 3.1 模板划分, 迭代三 |
| scalar 类型转换 | 4.4 数据类型约束 | 3.2 TilingData (scalarValue 字段) |
| ACLNN 两段式接口 | 5.1 接口声明 | 2.1 逻辑视图, 2.3 运行视图 |
| 空 TensorList/空 Tensor 处理 | 5.3 约束与限制 | 3.3.1 Kernel 边界处理 |
| 32 字节对齐 | 8.2 资源约束 | 3.2 TilingData, 3.3.5 内存管理 |
| 精度要求 | 4.5 精度要求 | 5.2 精度风险 |
| 多核并行 | 7 性能要求 | 4.1 并行策略 |

---

## 2. 架构设计

### 2.1 逻辑视图

**模块职责**：

| 模块 | 职责 | 核心文件 |
|------|------|---------|
| **op_api** | ACLNN 接口层：遍历 TensorList，将各 tensor 的 GM 地址和元素数拼入 TilingData，调用 kernel | 自动生成（CMakeLists.txt 配置 ACLNN） |
| **op_host** | Host 侧逻辑：算子定义（DYNAMIC_INPUT x + INPUT scalar + DYNAMIC_OUTPUT y）、Tiling 切分、InferShape | `foreach_div_scalar_def.cpp`, `foreach_div_scalar_tiling.cpp`, `foreach_div_scalar_infershape.cpp` |
| **op_kernel** | Kernel 侧实现：循环处理 TensorList 中每个 tensor 的逐元素除法 | `foreach_div_scalar_arch32.cpp`, `arch32/foreach_div_scalar.h` |

**模块依赖**：

```
op_api (ACLNN接口层)
 +-- aclnnForeachDivScalarGetWorkspaceSize() --> op_host (Tiling)
 +-- aclnnForeachDivScalar() --> op_kernel (Kernel执行)
```

**TensorList 处理核心设计**：

本算子的关键架构决策是如何将 TensorList 信息从 Host 传递到 Device。方案如下：

1. **Host 侧 (Tiling)**：遍历 TensorList，将每个 tensor 的元素数量记录到 TilingData 的定长数组中
2. **核函数参数**：TensorList 中各 tensor 的 GM 数据在内存中是连续排列的（由框架的 DYNAMIC_INPUT 保证），kernel 通过 TilingData 中的偏移信息依次定位每个 tensor
3. **Kernel 侧**：按 TilingData 中记录的 tensor 数量和各 tensor 元素数，循环处理每个 tensor

### 2.2 开发视图

```
foreach_div_scalar/
+-- CMakeLists.txt              # 构建配置
+-- docs/                       # 文档
|   +-- REQUIREMENT_ANALYSIS.md
|   +-- DETAILED_DESIGN.md
+-- op_host/                    # Host侧实现
|   +-- foreach_div_scalar_def.cpp        # 算子原型注册
|   +-- foreach_div_scalar_infershape.cpp # Shape推导
|   +-- CMakeLists.txt
|   +-- arch32/                            # Ascend910B (DAV_2201)
|       +-- foreach_div_scalar_tiling.cpp  # Tiling实现
+-- op_kernel/                  # Kernel侧实现
|   +-- foreach_div_scalar_arch32.cpp     # Kernel入口
|   +-- CMakeLists.txt
|   +-- arch32/                            # Ascend910B实现
|       +-- foreach_div_scalar.h          # Kernel类定义
|       +-- foreach_div_scalar_tiling_data.h  # TilingData结构体
|       +-- foreach_div_scalar_tiling_key.h   # TilingKey定义
+-- tests/                      # 测试代码
    +-- ut/                     # 单元测试
    +-- st/                     # 系统测试
```

### 2.3 运行视图

**数据流**：

```
GM (Global Memory)
  |
  | DataCopy (GM -> UB) -- 按 tensor 逐个搬入
  v
UB (Unified Buffer)
  |
  | Muls (UB element / scalar) -- 实际使用 Muls(x, 1/scalar) 代替除法
  v
UB (Unified Buffer)
  |
  | DataCopy (UB -> GM) -- 搬出当前 tensor 结果
  v
GM (Global Memory)
```

**执行流程**：

```
aclnnForeachDivScalarGetWorkspaceSize()
     |
     +---> op_host/foreach_div_scalar_def.cpp: 获取算子定义
     +---> op_host/arch32/foreach_div_scalar_tiling.cpp:
     |       1. 从 scalar tensor 读取标量值并转换类型
     |       2. 遍历 TensorList，计算各 tensor 元素数
     |       3. 计算多核切分和 UB 切分参数
     |       4. 生成 TilingData
     v
aclnnForeachDivScalar()
     |
     +---> 加载 Kernel 二进制
     +---> 传递 TilingData 到 Device
     v
NPU Device 执行
     +---> 读取 TilingData（含 scalar 值、各 tensor 偏移/长度）
     +---> 对每个 tensor:
     |       +---> GM -> UB 数据搬运（分 tile）
     |       +---> Muls 逐元素乘以 1/scalar
     |       +---> UB -> GM 结果写回
     +---> 处理完所有 tensor 后退出
```

### 2.4 用户视图

| 调用方式 | 说明 |
|---------|------|
| **ACLNN 调用** | 通过 `aclnnForeachDivScalar` 两段式接口调用 |

**典型使用流程**：

```
ACLNN调用: aclnnForeachDivScalarGetWorkspaceSize() -> 分配workspace -> aclnnForeachDivScalar()执行Kernel
```

---

## 3. 实现方案

### 3.1 模板划分总览

**模板参数定义**：

| 参数 | 类型 | 取值范围 | 说明 |
|-----|------|---------|------|
| D_T_X | DataType | {C_DT_FLOAT, C_DT_FLOAT16, C_DT_BF16} | 输入 x 数据类型 |

**模板划分表**：

| 模板 | 触发条件 | 模板参数 | 适用场景 |
|-----|---------|---------|---------|
| 模板一 | x.dtype == FLOAT32 | `D_T_X=C_DT_FLOAT` | fp32 逐元素除法 |
| 模板二 | x.dtype == FLOAT16 | `D_T_X=C_DT_FLOAT16` | fp16 逐元素除法 |
| 模板三 | x.dtype == BFLOAT16 | `D_T_X=C_DT_BF16` | bf16 逐元素除法 |

**说明**：本算子计算逻辑统一（逐元素除法），模板参数仅区分数据类型。不单独按缓冲模式拆分模板，统一使用单缓冲（TensorList 场景下每个 tensor 可能较小，双缓冲收益有限；如后续性能调优需要可扩展 BUFFER_MODE 参数）。

### 3.2 TilingData 结构体

**文件位置**：`op_kernel/arch32/foreach_div_scalar_tiling_data.h`

```cpp
#ifndef _FOREACH_DIV_SCALAR_TILING_DATA_H_
#define _FOREACH_DIV_SCALAR_TILING_DATA_H_

// 最大支持的 TensorList 长度
constexpr uint32_t MAX_TENSOR_NUM = 128;

struct ForeachDivScalarTilingData {
    // ---- 全局信息 ----
    uint32_t tensorNum = 0;           // TensorList 中的 tensor 数量
    float scalarValue = 0.0f;         // scalar 的值（已从原始 dtype 转换为 float）

    // ---- 多核切分信息 ----
    int64_t totalElements = 0;        // 所有 tensor 的总元素数
    int64_t blockFactor = 0;          // 每个核处理的元素数

    // ---- UB 切分信息 ----
    int64_t ubFactor = 0;             // 每次 UB 循环处理的元素数量

    // ---- 各 tensor 描述 ----
    int64_t tensorOffsets[MAX_TENSOR_NUM] = {0};  // 各 tensor 在 GM 中的元素偏移（相对于 x 首地址）
    int64_t tensorLengths[MAX_TENSOR_NUM] = {0};  // 各 tensor 的元素数量
};

#endif
```

**设计要点**：

1. **scalarValue 统一为 float**：Host 侧 Tiling 阶段从 scalar tensor 读取值，无论 scalar 原始类型是 FLOAT32/FLOAT16/DOUBLE，统一转为 float 存入 TilingData。Kernel 端再按需转为目标 dtype（half/bfloat16_t）。
2. **定长数组 MAX_TENSOR_NUM=128**：TilingData 必须是 POD 类型，不能使用动态容器。128 足以覆盖常见优化器场景（模型参数组通常不超过 128 个）。
3. **tensorOffsets**：记录各 tensor 在 GM 连续地址中的元素偏移，Kernel 根据偏移定位各 tensor 数据起始位置。
4. **多核切分**：将所有 tensor 的总元素数按核数均分，各核根据分配到的元素范围，自行确定需处理哪些 tensor 的哪些区段。

### 3.3 模板一/二/三：逐元素除法（统一设计）

三个模板仅数据类型不同，计算逻辑完全一致，以下统一描述。

#### 3.3.1 触发条件

- 模板一：`x.dtype == ge::DT_FLOAT`
- 模板二：`x.dtype == ge::DT_FLOAT16`
- 模板三：`x.dtype == ge::DT_BF16`

#### 3.3.2 Host 侧 Tiling

**文件**: `op_host/arch32/foreach_div_scalar_tiling.cpp`

**TilingKey 定义** (`op_kernel/arch32/foreach_div_scalar_tiling_key.h`):

```cpp
#ifndef __FOREACH_DIV_SCALAR_TILING_KEY_H__
#define __FOREACH_DIV_SCALAR_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

ASCENDC_TPL_ARGS_DECL(ForeachDivScalar,
    ASCENDC_TPL_DATATYPE_DECL(D_T_X, C_DT_FLOAT, C_DT_FLOAT16, C_DT_BF16, ASCENDC_TPL_INPUT(0))
);

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_FLOAT)
    ),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_FLOAT16)
    ),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_BF16)
    ),
);

#endif
```

**Tiling 逻辑伪代码**：

```cpp
static ge::graphStatus ForeachDivScalarTilingFunc(gert::TilingContext* context)
{
    // 1. 获取平台信息
    uint64_t ubSize;
    int64_t coreNum;
    GetPlatformInfo(context, ubSize, coreNum);

    // 2. 获取输入信息
    //    - DYNAMIC_INPUT x：获取 tensor 数量和各 tensor 的 shape
    //    - INPUT scalar：获取标量值
    auto inputDesc = context->GetInputDesc(0);
    ge::DataType dataType = inputDesc->GetDataType();
    uint32_t tensorNum = context->GetDynamicInputNum(0);  // TensorList 中 tensor 数量

    // 3. 读取 scalar 值并转换为 float
    //    scalar 是一个单元素 tensor，从其 GM 地址读取值
    //    在 Tiling 阶段通过 context 获取 scalar tensor 的值
    float scalarValue = GetScalarValueAsFloat(context);

    // 4. 遍历 TensorList，计算各 tensor 的偏移和长度
    auto tiling = context->GetTilingData<ForeachDivScalarTilingData>();
    tiling->tensorNum = tensorNum;
    tiling->scalarValue = scalarValue;
    int64_t totalElements = 0;
    for (uint32_t i = 0; i < tensorNum; i++) {
        auto shape = context->GetDynamicInputShape(0, i);
        int64_t elemCount = shape->GetStorageShape().GetShapeSize();
        tiling->tensorOffsets[i] = totalElements;
        tiling->tensorLengths[i] = elemCount;
        totalElements += elemCount;
    }
    tiling->totalElements = totalElements;

    // 5. 多核切分
    tiling->blockFactor = CeilDiv(totalElements, coreNum);
    int64_t usedCoreNum = CeilDiv(totalElements, tiling->blockFactor);

    // 6. UB 切分
    //    逐元素除法只需 1 个输入 buffer + 1 个输出 buffer
    //    ubFactor = FloorAlign((ubSize / typeSize) / 2, ubBlockSize)
    int64_t typeSize = GetTypeSize(dataType);
    int64_t ubBlockSize = GetUbBlockSize(context);
    tiling->ubFactor = FloorAlign(FloorDiv((int64_t)ubSize / typeSize, 2), ubBlockSize);

    // 7. 设置 BlockDim 和 TilingKey
    context->SetBlockDim(usedCoreNum);
    uint32_t dTypeX = static_cast<uint32_t>(dataType);
    ASCENDC_TPL_SEL_PARAM(context, dTypeX);

    return ge::GRAPH_SUCCESS;
}
```

#### 3.3.3 Kernel 侧设计

**文件**: `op_kernel/foreach_div_scalar_arch32.cpp`

**核函数入口**：

```cpp
#include "arch32/foreach_div_scalar.h"

template <typename D_T_X>
__global__ __aicore__ void foreach_div_scalar(
    GM_ADDR x,        // TensorList 输入（连续 GM 内存）
    GM_ADDR scalar,   // 标量 tensor（kernel 中不直接使用，值已在 TilingData 中）
    GM_ADDR y,        // TensorList 输出（连续 GM 内存）
    GM_ADDR workspace,
    GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(ForeachDivScalarTilingData);
    GET_TILING_DATA_WITH_STRUCT(ForeachDivScalarTilingData, tilingData, tiling);
    NsForeachDivScalar::ForeachDivScalar<D_T_X> op;
    op.Init(x, y, &tilingData);
    op.Process();
}
```

**Kernel 类设计** (`op_kernel/arch32/foreach_div_scalar.h`):

```cpp
namespace NsForeachDivScalar {
using namespace AscendC;

template <typename T>
class ForeachDivScalar {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y,
                                 const ForeachDivScalarTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ProcessOneTensor(int64_t tensorIdx);
    __aicore__ inline void CopyIn(int64_t gmOffset, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t gmOffset, int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> inputQueue;
    TQue<QuePosition::VECOUT, 1> outputQueue;

    GlobalTensor<T> inputGM;
    GlobalTensor<T> outputGM;

    const ForeachDivScalarTilingData* tilingData_ = nullptr;
    T scalarReciprocal_;  // 1.0 / scalarValue，用于 Muls 替代 Divs

    // 当前核的全局元素范围
    int64_t coreStartElem_ = 0;
    int64_t coreEndElem_ = 0;
    int64_t ubFactor_ = 0;
};
```

**Init 逻辑**：

```cpp
template <typename T>
__aicore__ inline void ForeachDivScalar<T>::Init(
    GM_ADDR x, GM_ADDR y,
    const ForeachDivScalarTilingData* tilingData)
{
    tilingData_ = tilingData;
    ubFactor_ = tilingData->ubFactor;

    // 计算当前核的全局元素范围
    int64_t blockIdx = GetBlockIdx();
    coreStartElem_ = blockIdx * tilingData->blockFactor;
    coreEndElem_ = coreStartElem_ + tilingData->blockFactor;
    if (coreEndElem_ > tilingData->totalElements) {
        coreEndElem_ = tilingData->totalElements;
    }

    // 设置 GM 指针（覆盖整个 TensorList 的连续内存）
    inputGM.SetGlobalBuffer((__gm__ T*)x, tilingData->totalElements);
    outputGM.SetGlobalBuffer((__gm__ T*)y, tilingData->totalElements);

    // 计算 scalar 的倒数：除法转乘法以提高性能
    scalarReciprocal_ = static_cast<T>(1.0f / tilingData->scalarValue);

    // 初始化 buffer
    pipe.InitBuffer(inputQueue, 1, ubFactor_ * sizeof(T));
    pipe.InitBuffer(outputQueue, 1, ubFactor_ * sizeof(T));
}
```

**Process 逻辑**：

```cpp
template <typename T>
__aicore__ inline void ForeachDivScalar<T>::Process()
{
    // 遍历当前核负责范围内的所有元素
    // 按 tensor 边界切分处理，确保不跨 tensor 搬运
    for (uint32_t t = 0; t < tilingData_->tensorNum; t++) {
        int64_t tStart = tilingData_->tensorOffsets[t];
        int64_t tEnd = tStart + tilingData_->tensorLengths[t];

        // 计算当前核与当前 tensor 的交集
        int64_t overlapStart = (coreStartElem_ > tStart) ? coreStartElem_ : tStart;
        int64_t overlapEnd = (coreEndElem_ < tEnd) ? coreEndElem_ : tEnd;

        if (overlapStart >= overlapEnd) continue;  // 无交集，跳过

        int64_t processLen = overlapEnd - overlapStart;
        int64_t loopCount = (processLen + ubFactor_ - 1) / ubFactor_;

        for (int64_t i = 0; i < loopCount; i++) {
            int64_t offset = overlapStart + i * ubFactor_;
            int64_t currentNum = (i == loopCount - 1)
                ? (processLen - ubFactor_ * i) : ubFactor_;
            CopyIn(offset, currentNum);
            Compute(currentNum);
            CopyOut(offset, currentNum);
        }
    }
}
```

**CopyIn / Compute / CopyOut**：

```cpp
template <typename T>
__aicore__ inline void ForeachDivScalar<T>::CopyIn(int64_t gmOffset, int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueue.template AllocTensor<T>();
    DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = currentNum * sizeof(T);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    DataCopyPad(xLocal, inputGM[gmOffset], copyParams, {false, 0, 0, 0});
    inputQueue.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void ForeachDivScalar<T>::Compute(int64_t currentNum)
{
    LocalTensor<T> xLocal = inputQueue.template DeQue<T>();
    LocalTensor<T> yLocal = outputQueue.template AllocTensor<T>();
    // 使用 Muls 实现除法：y = x * (1/scalar)
    Muls(yLocal, xLocal, scalarReciprocal_, currentNum);
    outputQueue.template EnQue<T>(yLocal);
    inputQueue.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void ForeachDivScalar<T>::CopyOut(int64_t gmOffset, int64_t currentNum)
{
    LocalTensor<T> yLocal = outputQueue.template DeQue<T>();
    DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = currentNum * sizeof(T);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    DataCopyPad(outputGM[gmOffset], yLocal, copyParams);
    outputQueue.FreeTensor(yLocal);
}
```

#### 3.3.4 API 映射

| 计算步骤 | Ascend C API | 说明 |
|---------|-------------|------|
| 数据搬入 | `DataCopyPad` | GM -> UB，支持非对齐长度 |
| 逐元素标量乘 | `Muls` | UB 中 y = x * (1/scalar)，用乘法替代除法 |
| 数据搬出 | `DataCopyPad` | UB -> GM，支持非对齐长度 |

**为什么使用 Muls 而非 Divs**：
- 标量除法等价于乘以倒数：`x / scalar = x * (1/scalar)`
- `Muls` 是 Ascend C 的标准向量标量乘 API，性能优于逐元素除法
- 倒数在 Init 阶段预计算一次，所有 tile 复用

#### 3.3.5 数据流设计

```
对每个 tensor t (t = 0 ... tensorNum-1):
  对该 tensor 在当前核负责范围内的每个 tile:
    1. DataCopyPad: GM(inputGM[offset]) -> UB(xLocal)
    2. Muls:        UB(xLocal) * scalarReciprocal_ -> UB(yLocal)
    3. DataCopyPad: UB(yLocal) -> GM(outputGM[offset])
```

#### 3.3.6 内存管理

| 内存区域 | 大小计算 | 说明 |
|---------|---------|------|
| **输入 UB** | `ubFactor * sizeof(T)` | 单次搬入的数据块 |
| **输出 UB** | `ubFactor * sizeof(T)` | 单次计算结果块 |
| **总 UB 使用量** | `2 * ubFactor * sizeof(T)` | 输入 + 输出，不超过 192KB |
| **Workspace** | 0 | 本算子无需额外 workspace |

**ubFactor 计算公式**：

```
ubFactor = FloorAlign((ubSize / typeSize) / 2, ubBlockSize)
```

- `ubSize = 192KB = 196608 字节`（Ascend910B）
- `typeSize`：fp32=4, fp16=2, bf16=2
- 除以 2：1 个输入 buffer + 1 个输出 buffer
- `ubBlockSize`：32 字节对齐单元（fp32 为 8 个元素，fp16/bf16 为 16 个元素）

| dtype | typeSize | ubFactor（元素数） |
|-------|----------|-------------------|
| FLOAT32 | 4 | FloorAlign(196608/4/2, 8) = 24576 |
| FLOAT16 | 2 | FloorAlign(196608/2/2, 16) = 49152 |
| BFLOAT16 | 2 | FloorAlign(196608/2/2, 16) = 49152 |

---

## 4. 性能优化

### 4.1 并行策略

**多核切分方案**：将所有 tensor 的元素视为一维连续数据流，按总元素数均分到各 AI Core。

- 使用 `GetCoreNumAiv()` 动态获取可用核数（禁止写死）
- `blockFactor = CeilDiv(totalElements, coreNum)`
- 每个核根据 `[coreStartElem, coreEndElem)` 范围与各 tensor 的交集来确定需处理的数据段

**优势**：
- 负载均衡：无论 TensorList 中各 tensor 大小是否均匀，总元素均分保证各核工作量接近
- 自动处理：多核可并行处理同一个大 tensor 的不同区段，也可让一个核依次处理多个小 tensor

### 4.2 流水线设计

当前设计使用单缓冲（BUFFER_NUM=1），流水线为简单的串行 CopyIn -> Compute -> CopyOut。

**后续优化方向**（如需性能提升）：
- 可扩展为双缓冲模式（BUFFER_NUM=2），实现 CopyIn 与 Compute 的流水线重叠
- 对于大 tensor，双缓冲收益明显；对于小 tensor 密集场景，单缓冲开销更低

### 4.3 除法优化

- 标量除法转换为标量乘法：`x / scalar` -> `x * (1/scalar)`
- 倒数仅计算一次（Init 阶段），所有 tile 复用
- 避免了逐元素调用除法指令的开销

---

## 5. 风险评估

### 5.1 API 风险

| 风险项 | 描述 | 影响 |
|-------|------|------|
| Muls bf16 支持 | 需确认 Ascend910B 的 `Muls` API 是否原生支持 bfloat16 类型 | 若不支持，需先 Cast 到 fp32 再计算后 Cast 回 bf16 |
| DYNAMIC_INPUT | TensorList 通过 DYNAMIC_INPUT 注册，需确认框架是否保证各 tensor 的 GM 地址连续 | 若不连续，需改用每个 tensor 独立的 GM_ADDR 参数 |
| TilingData 大小限制 | 定长数组 MAX_TENSOR_NUM=128 限制了 TensorList 最大长度 | 超过 128 个 tensor 时需分批处理或增大上限 |

### 5.2 精度风险

| 风险项 | 描述 | 影响 |
|-------|------|------|
| 除法转乘法精度 | `x * (1/scalar)` 与 `x / scalar` 在浮点运算中存在微小差异 | fp32 双万分之一、fp16/bf16 双千分之一的精度要求下，该差异可忽略 |
| scalar 类型转换 | DOUBLE -> float 转换存在精度损失 | 对于极大或极小的 DOUBLE 值可能有精度影响，但实际使用场景中 scalar 值通常在合理范围内 |
| bf16 计算精度 | bfloat16 本身精度有限（7位尾数位） | 符合需求文档中 bf16 双千分之一的精度标准 |

### 5.3 应对措施

1. **bf16 兼容性**：迭代三实现 bf16 时，若 `Muls` 不支持 bf16，采用 Cast(bf16->fp32) -> Muls(fp32) -> Cast(fp32->bf16) 的回退方案
2. **DYNAMIC_INPUT 验证**：迭代一先用单 tensor 验证基础流程，再逐步验证多 tensor 场景的 GM 内存布局
3. **TilingData 大小**：128 为初始值，可根据实际需求调整。若 TilingData 超出传输限制，可改为通过 workspace 传递 tensor 描述信息
4. **精度验证**：每个迭代都进行精度对比测试，确保满足需求文档中的精度标准

---

## 6. 交付件清单

**必需**：

| 交付件 | 文件路径 | 说明 |
|-------|---------|------|
| 算子定义 | `op_host/foreach_div_scalar_def.cpp` | OpDef 注册，DYNAMIC_INPUT/OUTPUT |
| InferShape | `op_host/foreach_div_scalar_infershape.cpp` | 输出 shape = 输入 shape |
| Tiling | `op_host/arch32/foreach_div_scalar_tiling.cpp` | TensorList 切分逻辑 |
| TilingData | `op_kernel/arch32/foreach_div_scalar_tiling_data.h` | 结构体定义 |
| TilingKey | `op_kernel/arch32/foreach_div_scalar_tiling_key.h` | 模板参数定义 |
| Kernel 入口 | `op_kernel/foreach_div_scalar_arch32.cpp` | 核函数入口 |
| Kernel 类 | `op_kernel/arch32/foreach_div_scalar.h` | Kernel 实现 |
| 构建配置 | `CMakeLists.txt`, `op_host/CMakeLists.txt`, `op_kernel/CMakeLists.txt` | 构建系统 |
| UT 测试 | `tests/ut/` | Tiling/InferShape/Kernel 单元测试 |
| ST 测试 | `tests/st/` | 系统集成测试 |

**可选**：

| 交付件 | 文件路径 | 说明 |
|-------|---------|------|
| op_api | 自动生成 | ACLNN 接口由框架根据 CMakeLists.txt 配置自动生成 |
| op_graph | 不需要 | 本算子不支持图模式 |

---

## 7. 迭代规划

| 迭代 | 目标 | 代码开发 | UT开发 | ST用例 |
|------|------|---------|--------|-------|
| 迭代一 | 骨架搭建 | 单 TilingKey（FLOAT32）+ TensorList 基础处理框架 + 预埋 fp16/bf16 骨架 | 核心路径用例：单 tensor fp32、多 tensor fp32 的 Tiling 和 Kernel 验证 | L0 标准用例：基础 shape（单 tensor [1024]、多 tensor [256],[512]）+ FLOAT32 |
| 迭代二 | 策略完善 | 多 TilingKey 实现（FLOAT32 + FLOAT16）+ 边界处理完善 | Tiling 分支覆盖：fp32/fp16 的 TilingKey 选择、多核切分边界 | 多 shape 用例：大 shape [65536]、小 shape [1]、多 tensor 混合 shape、单 dtype FLOAT32 |
| 迭代三 | 规格完整 | 全 dtype（+BFLOAT16）+ 空 TensorList/空 Tensor 边界处理 + scalar 类型转换验证 | 全覆盖用例：三种 dtype、空 tensor、scalar 为 DOUBLE 的类型转换路径 | 全 dtype（FLOAT32/FLOAT16/BFLOAT16）+ 边界（空 TensorList、含空 Tensor、scalar=inf/nan）+ 多 tensor 多 shape |
