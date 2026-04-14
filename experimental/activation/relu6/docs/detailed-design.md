# Relu6 算子详细设计文档

## 1. 概述

### 1.1 基本信息

| 项目 | 值 |
|-----|-----|
| **算子名称** | Relu6 |
| **算子类别** | 逐元素激活函数（Element-wise Activation） |
| **数学公式** | `y = min(max(x, 0), 6)` |
| **目标芯片** | Ascend950DT / Ascend950PR |
| **架构编译宏** | DAV_3510 |
| **CANN 版本** | CANN 9.0.0 |
| **开发模式** | registry-invoke |

### 1.2 功能描述

Relu6 算子按元素对输入张量执行 Relu6 激活函数计算，将输入张量中的每个元素值限制在 `[0, 6]` 区间内。计算公式：

```
y = min(max(x, 0), 6)
```

等价于分段函数：
```
y = { 0,   if x < 0
    { x,   if 0 <= x <= 6
    { 6,   if x > 6
```

### 1.3 支持数据类型

| 数据类型 | C 类型 | Ascend950 (DAV_3510) | Maxs/Mins 支持 |
|---------|--------|---------------------|---------------|
| float16 (half) | half | 支持 | 支持 |
| float | float | 支持 | 支持 |
| int32 | int32_t | 支持 | 支持 |
| bfloat16 | bfloat16_t | 支持 | 支持 |

### 1.4 需求追溯

| 需求项 | 需求来源 | 设计对应 |
|-------|---------|---------|
| 公式 `y = min(max(x, 0), 6)` | 需求文档 1.1 | Kernel 使用 Maxs + Mins 组合 |
| 支持 fp16/fp32/int32/bf16 | 需求文档 4.2 | TilingKey 模板参数 D_T 覆盖 4 种 dtype |
| 任意维度 (1D~8D) | 需求文档 4.6 | 按展平后总元素数量 Tiling，不关心维度 |
| 空 tensor 快速返回 | 需求文档 5.5 | L2 API 中 HasEmptyTensor 检查 |
| 32 字节对齐 | 需求文档 8 | LocalTensor 地址通过 AscendC DataCopy 保证对齐 |
| AI Core 利用率 > 60% | 需求文档 7 | 多核分发 + UB 缓冲优化 |
| ACLNN 两段式调用 | 需求文档 5.1 | L2/L0 API 完整实现 |

---

## 2. 架构设计

### 2.1 整体架构（4 视图）

#### 逻辑视图

```
+-------------------+       +-------------------+       +-------------------+
|   L2 API          |       |   L0 API          |       |   Kernel          |
|  (aclnn_relu6)    |       |  (l0op::Relu6)    |       |  (relu6_arch35)   |
|                   |       |                   |       |                   |
| - 参数校验        | ----> | - 形状推导        | ----> | - GM -> UB 搬运   |
| - Contiguous      |       | - 执行路径判断    |       | - Maxs 计算       |
| - ViewCopy        |       | - Kernel 调度     |       | - Mins 计算       |
| - Workspace 管理  |       | - Tensor 分配     |       | - UB -> GM 搬运   |
+-------------------+       +-------------------+       +-------------------+
        ^                           ^                           ^
        |                           |                           |
+-------------------+       +-------------------+       +-------------------+
|   Tiling (Host)   |       |   OpDef (Host)    |       |   TilingData      |
|  (arch35/         |       |  (relu6_def.cpp)  |       |   (arch35/)       |
|   relu6_tiling.cpp)|       |                   |       |                   |
|                   |       | - 输入输出定义    |       | - totalNum        |
| - 平台信息获取    |       | - dtype 支持      |       | - blockFactor     |
| - dtype/shape解析 |       | - AICore 配置     |       | - ubFactor        |
| - TilingData 填充 |       | - 芯片注册        |       +-------------------+
| - TilingKey 选择  |       +-------------------+
+-------------------+
```

#### 数据流视图

```
输入 Tensor x (GM)
       |
       | GM -> UB (DataCopy)
       v
+------------------+
| UB: inputLocal   |  LocalTensor<T>
+------------------+
       |
       | Maxs(inputLocal, 0)
       v
+------------------+
| UB: tmpLocal     |  LocalTensor<T>，值 >= 0
+------------------+
       |
       | Mins(tmpLocal, 6)
       v
+------------------+
| UB: outputLocal  |  LocalTensor<T>，值 in [0, 6]
+------------------+
       |
       | UB -> GM (DataCopy)
       v
输出 Tensor y (GM)
```

#### 控制流视图

```
aclnnRelu6GetWorkspaceSize()
       |
       v
CREATE_EXECUTOR() -> CheckParams() -> HasEmptyTensor()
       |                                    |
       | (非空)                             | (空)
       v                                    v
Contiguous(x) -> l0op::Relu6()         *workspaceSize = 0
       |                                 直接返回
       v
ViewCopy() -> GetWorkspaceSize()
       |
       v
返回 executor + workspaceSize

aclnnRelu6()
       |
       v
CommonOpExecutorRun() -> 执行 Kernel -> 完成
```

#### 部署视图

```
+-----------------------------------------------------------+
|                      用户调用层                            |
|  #include "aclnn_relu6.h"                                  |
|  aclnnRelu6GetWorkspaceSize() / aclnnRelu6()              |
+-----------------------------------------------------------+
       |
       v
+-----------------------------------------------------------+
|                   L2 API 动态库                            |
|  op_api/aclnn_relu6.cpp -> libascendc_custom_ops.so       |
+-----------------------------------------------------------+
       |
       v
+-----------------------------------------------------------+
|                   L0 API                                  |
|  op_api/relu6.cpp -> l0op::Relu6()                        |
+-----------------------------------------------------------+
       |
       v
+-----------------------------------------------------------+
|                   Kernel 动态编译                          |
|  op_kernel/relu6_arch35.cpp -> JIT 编译为 AI Core 二进制    |
+-----------------------------------------------------------+
       |
       v
+-----------------------------------------------------------+
|                   AI Core (Ascend950)                      |
|  执行 Maxs + Mins 矢量计算                                  |
+-----------------------------------------------------------+
```

### 2.2 工程目录结构

```
ops/relu6/
├── build/                          # 编译产物
│   ├── ascendc/
│   ├── op_host/
│   └── op_api/
├── docs/                           # 文档
│   ├── requirement-analysis.md     # 需求分析文档
│   ├── aclnn-api.md               # ACLNN API 接口文档
│   └── detailed-design.md         # 详细设计文档（本文档）
├── issues/                         # 问题记录目录
├── ascendc/                        # Ascend C Kernel 代码
│   ├── CMakeLists.txt
│   ├── relu6_arch35.cpp           # DAV_3510 Kernel 入口
│   └── arch35/
│       ├── relu6.h                # Kernel 类定义
│       ├── relu6_tiling_data.h    # TilingData 结构体
│       └── relu6_tiling_key.h     # TilingKey 模板参数
├── op_host/                        # 主机端算子注册代码
│   ├── CMakeLists.txt
│   ├── relu6_def.cpp              # 算子定义
│   ├── relu6_infershape.cpp       # 形状推导
│   └── arch35/
│       └── relu6_tiling.cpp       # Tiling 实现
├── op_api/                         # API 封装代码
│   ├── CMakeLists.txt
│   ├── aclnn_relu6.h              # L2 API 头文件
│   ├── aclnn_relu6.cpp            # L2 API 实现
│   ├── relu6.h                    # L0 API 头文件
│   └── relu6.cpp                  # L0 API 实现
└── tests/                          # 测试代码
    ├── ut/                         # 单元测试
    │   ├── op_host/
    │   └── op_api/
    └── st/                         # 系统测试
```

---

## 3. 实现方案

### 3.1 算子定义（OpDef）

**文件**：`op_host/relu6_def.cpp`

```cpp
namespace ops {
class Relu6 : public OpDef {
public:
    explicit Relu6(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_INT32, ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_INT32, ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();

        OpAICoreConfig aicoreConfig950;
        aicoreConfig950.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(false)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("opFile.value", "relu6_arch35");
        this->AICore().AddConfig("ascend950", aicoreConfig950);
    }
};
OP_ADD(Relu6);
} // namespace ops
```

**要点**：
- 单输入 `x`，单输出 `y`，均使用 `FORMAT_ND`（任意维度连续排布）
- 支持 4 种数据类型：float16, float, int32, bfloat16
- `AutoContiguous()` 保证输入内存连续
- `ExtendCfgInfo("opFile.value", "relu6_arch35")` 指定 Kernel 入口文件名

### 3.2 形状推导（InferShape）

**文件**：`op_host/relu6_infershape.cpp`

```cpp
namespace ops {
static ge::graphStatus InferShape4Relu6(gert::InferShapeContext* context)
{
    const gert::Shape* input_shape = context->GetInputShape(0);
    if (input_shape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    gert::Shape* output_shape = context->GetOutputShape(0);
    if (output_shape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    // 输出 shape 与输入 shape 相同（逐元素计算）
    *output_shape = *input_shape;
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(Relu6).InferShape(InferShape4Relu6);
} // namespace ops
```

### 3.3 TilingData 定义

**文件**：`op_kernel/arch35/relu6_tiling_data.h`

```cpp
#ifndef _RELU6_TILING_DATA_H_
#define _RELU6_TILING_DATA_H_

#include <cstdint>

struct Relu6TilingData {
    int64_t totalNum = 0;     // 总元素数量
    int64_t blockFactor = 0;  // 每个 AI Core 处理的元素数量
    int64_t ubFactor = 0;     // 每次 UB 循环处理的元素数量
};

#endif // _RELU6_TILING_DATA_H_
```

**字段说明**：
- `totalNum`：输入张量展平后的总元素数量
- `blockFactor`：每个 AI Core 分配的元素数量 = `ceil(totalNum / coreNum)`
- `ubFactor`：UB 单次循环搬运的元素数量，根据 UB 大小和 buffer 数量计算

### 3.4 TilingKey 定义

**文件**：`op_kernel/arch35/relu6_tiling_key.h`

```cpp
#ifndef __RELU6_TILING_KEY_H__
#define __RELU6_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

ASCENDC_TPL_ARGS_DECL(Relu6,
    ASCENDC_TPL_DATATYPE_DECL(D_T, C_DT_FLOAT16, C_DT_FLOAT, C_DT_INT32, C_DT_BF16, ASCENDC_TPL_INPUT(0))
);

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T, C_DT_FLOAT16)
    ),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T, C_DT_FLOAT)
    ),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T, C_DT_INT32)
    ),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DATATYPE_SEL(D_T, C_DT_BF16)
    ),
);

#endif // __RELU6_TILING_KEY_H__
```

**说明**：
- 仅使用 `DATATYPE` 模板参数，Relu6 作为 Level 1 逐元素算子，不需要额外的调度模式参数
- 覆盖 4 种数据类型：float16, float, int32, bfloat16
- `ASCENDC_TPL_INPUT(0)` 表示根据输入 0 的实际数据类型选择对应实例化

### 3.5 Tiling 实现

**文件**：`op_host/arch35/relu6_tiling.cpp`

**Tiling 策略**：
1. **单核/多核判定**：根据总元素数量和 AI Core 数量决定
   - 小数据量（`totalNum <= UB 单次可容纳量`）：单核处理
   - 大数据量：多核分发，`usedCoreNum = ceil(totalNum / blockFactor)`
2. **UB 切分**：
   - 单 buffer 场景：2 个 LocalTensor（input + output）
   - Relu6 需要中间结果，实际为 3 个 LocalTensor：input、tmp（Maxs 输出）、output
3. **计算公式**：
   - `blockFactor = ceil(totalNum / coreNum)`
   - `ubBlockSize = GetUbBlockSize(context)`（由平台获取 UB 块大小）
   - `tensorNum = 3`（inputLocal、tmpLocal、outputLocal）
   - `ubFactor = floor_align(floor_div(ubSize / typeSize / tensorNum), ubBlockSize)`

```cpp
namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr size_t WS_SYS_SIZE = 0U;

// 双缓冲阈值：数据量大于此值时启用双缓冲
constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;

static const gert::Shape g_vec_1_shape = {1};

static inline const gert::Shape EnsureNotScalar(const gert::Shape& in_shape) {
    if (in_shape.GetDimNum() == 0) {
        return g_vec_1_shape;
    }
    return in_shape;
}

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetShapeAttrsInfo(gert::TilingContext* context, int64_t& totalNum, ge::DataType& dataType)
{
    auto inputX = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputX);
    auto inputShapeX = EnsureNotScalar(inputX->GetStorageShape());
    auto outY = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outY);
    auto outShapeY = EnsureNotScalar(outY->GetStorageShape());

    // Shape 校验
    OP_CHECK_IF(inputShapeX.GetShapeSize() != outShapeY.GetShapeSize(),
        OP_LOGE(context, "Relu6: input and output shape size mismatch"),
        return ge::GRAPH_FAILED);

    totalNum = inputShapeX.GetShapeSize();

    const std::set<ge::DataType> supportedDtype = {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_INT32, ge::DT_BF16};
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    dataType = inputDesc->GetDataType();
    if (supportedDtype.count(dataType) == 0) {
        OP_LOGE(context, "invalid dtype");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus Relu6TilingFunc(gert::TilingContext* context)
{
    // 1. 获取平台信息
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);

    // 2. 获取 shape、dtype 信息
    int64_t totalNum;
    ge::DataType dataType;
    OP_CHECK_IF(GetShapeAttrsInfo(context, totalNum, dataType) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetShapeAttrsInfo error"), return ge::GRAPH_FAILED);

    // 3. 获取 workspace 大小
    OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"), return ge::GRAPH_FAILED);

    // 4. 设置 TilingData
    Relu6TilingData* tiling = context->GetTilingData<Relu6TilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(memset_s(tiling, sizeof(Relu6TilingData), 0, sizeof(Relu6TilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);

    // 多核切分
    tiling->totalNum = totalNum;
    tiling->blockFactor = CeilDiv(totalNum, coreNum);
    int64_t usedCoreNum = CeilDiv(totalNum, tiling->blockFactor);

    // UB 切分
    // Relu6 需要 3 个 LocalTensor: inputLocal, tmpLocal(Maxs输出), outputLocal
    int64_t typeSize = ge::DataTypeSize(dataType);
    int64_t ubBlockSize = GetUbBlockSize(context);
    int64_t bufferNum = 3; // input + tmp + output
    tiling->ubFactor = FloorAlign(FloorDiv(static_cast<int64_t>(ubSize) / typeSize, bufferNum), ubBlockSize);

    context->SetBlockDim(usedCoreNum);

    // 5. 设置 TilingKey
    uint32_t dType = static_cast<uint32_t>(dataType);
    ASCENDC_TPL_SEL_PARAM(context, dType);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForRelu6([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct Relu6CompileInfo {};

IMPL_OP_OPTILING(Relu6).Tiling(Relu6TilingFunc).TilingParse<Relu6CompileInfo>(TilingParseForRelu6);

} // namespace optiling
```

### 3.6 Kernel 实现

#### 3.6.1 Kernel 入口

**文件**：`op_kernel/relu6_arch35.cpp`

```cpp
#include "arch35/relu6.h"

template <typename D_T>
__global__ __aicore__ void relu6(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(Relu6TilingData);
    GET_TILING_DATA_WITH_STRUCT(Relu6TilingData, tilingData, tiling);
    NsRelu6::Relu6<D_T> op;
    op.Init(x, y, &tilingData);
    op.Process();
}
```

**说明**：
- Kernel 入口函数名 `relu6`，与 `ExtendCfgInfo("opFile.value", "relu6_arch35")` 对应
- 模板参数 `D_T` 由 TilingKey 自动推导并实例化
- workspace 参数保留（固定位置），但 Relu6 不需要额外 workspace

#### 3.6.2 Kernel 类实现

**文件**：`op_kernel/arch35/relu6.h`

```cpp
#ifndef RELU6_H
#define RELU6_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "relu6_tiling_data.h"
#include "relu6_tiling_key.h"

namespace NsRelu6 {

using namespace AscendC;

template <typename T>
class Relu6 {
public:
    __aicore__ inline Relu6() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const Relu6TilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> inputQueue;
    TQue<QuePosition::VECOUT, 1> outputQueue;

    GlobalTensor<T> inputGM;
    GlobalTensor<T> outputGM;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

template <typename T>
__aicore__ inline void Relu6<T>::Init(GM_ADDR x, GM_ADDR y, const Relu6TilingData* tilingData)
{
    // 计算当前 AI Core 需要处理的元素数量
    int64_t remainderLength = tilingData->totalNum - tilingData->blockFactor * AscendC::GetBlockIdx();
    blockLength_ = (remainderLength > tilingData->blockFactor) ? tilingData->blockFactor : remainderLength;
    ubLength_ = tilingData->ubFactor;

    // 设置 Global Buffer，根据 blockIdx 偏移
    inputGM.SetGlobalBuffer((__gm__ T*)x + tilingData->blockFactor * AscendC::GetBlockIdx(), blockLength_);
    outputGM.SetGlobalBuffer((__gm__ T*)y + tilingData->blockFactor * AscendC::GetBlockIdx(), blockLength_);

    // 初始化 UB Buffer：每个 LocalTensor 大小为 ubLength_ * sizeof(T)
    // 32 字节对齐由 AscendC AllocTensor 自动保证
    pipe.InitBuffer(inputQueue, 1, ubLength_ * sizeof(T));
    pipe.InitBuffer(outputQueue, 1, ubLength_ * sizeof(T));
}

template <typename T>
__aicore__ inline void Relu6<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    AscendC::LocalTensor<T> inputLocal = inputQueue.template AllocTensor<T>();
    AscendC::DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = currentNum * sizeof(T);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    AscendC::DataCopyPad(inputLocal, inputGM[progress * ubLength_], copyParams, {false, 0, 0, 0});
    inputQueue.EnQue(inputLocal);
}

template <typename T>
__aicore__ inline void Relu6<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    AscendC::LocalTensor<T> outputLocal = outputQueue.template DeQue<T>();
    AscendC::DataCopyParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = currentNum * sizeof(T);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    AscendC::DataCopyPad(outputGM[progress * ubLength_], outputLocal, copyParams);
    outputQueue.FreeTensor(outputLocal);
}

template <typename T>
__aicore__ inline void Relu6<T>::Compute(int64_t currentNum)
{
    AscendC::LocalTensor<T> inputLocal = inputQueue.template DeQue<T>();
    AscendC::LocalTensor<T> outputLocal = outputQueue.template AllocTensor<T>();

    // Step 1: tmpLocal = max(inputLocal, 0)
    AscendC::LocalTensor<T> tmpLocal = outputQueue.template AllocTensor<T>();
    AscendC::Maxs(tmpLocal, inputLocal, static_cast<T>(0), currentNum);

    // Step 2: outputLocal = min(tmpLocal, 6)
    AscendC::Mins(outputLocal, tmpLocal, static_cast<T>(6), currentNum);

    // 释放 tmpLocal
    outputQueue.FreeTensor(tmpLocal);

    outputQueue.EnQue(outputLocal);
    inputQueue.FreeTensor(inputLocal);
}

template <typename T>
__aicore__ inline void Relu6<T>::Process()
{
    int64_t loopCount = (blockLength_ + ubLength_ - 1) / ubLength_;
    for (int64_t i = 0; i < loopCount; i++) {
        int64_t currentNum = (i == (loopCount - 1)) ? (blockLength_ - ubLength_ * i) : ubLength_;
        CopyIn(i, currentNum);
        Compute(currentNum);
        CopyOut(i, currentNum);
    }
}

} // namespace NsRelu6

#endif // RELU6_H
```

#### 3.6.3 关键实现说明

**Maxs API 调用**：
```cpp
AscendC::Maxs(tmpLocal, inputLocal, static_cast<T>(0), currentNum);
```
- `dst = tmpLocal`：输出到临时 LocalTensor
- `src = inputLocal`：输入数据
- `scalarValue = 0`：与 0 比较取大
- `count = currentNum`：处理元素数量
- 内部调用 `MaxsImpl` 在 DAV_3510 上已实现

**Mins API 调用**：
```cpp
AscendC::Mins(outputLocal, tmpLocal, static_cast<T>(6), currentNum);
```
- `dst = outputLocal`：输出到最终 LocalTensor
- `src = tmpLocal`：Maxs 的结果
- `scalarValue = 6`：与 6 比较取小
- `count = currentNum`：处理元素数量

**UB Buffer 管理**：
- `inputQueue`：1 个 buffer（单缓冲），用于存放从 GM 搬运到 UB 的输入数据
- `outputQueue`：需要 2 个 LocalTensor 槽位（tmpLocal + outputLocal），通过 `pipe.InitBuffer(outputQueue, 1, ubLength_ * sizeof(T))` 初始化，在 Compute 中通过 AllocTensor/FreeTensor 动态管理

**内存计算**：
- UB 总使用量 = `ubLength_ * sizeof(T) * 3`（inputLocal + tmpLocal + outputLocal）
- 对于 Ascend950，UB 大小为 256KB（需在实际环境确认），对于 fp16/bf16（2 字节），单循环可处理约 42K 元素
- 对于 fp32/int32（4 字节），单循环可处理约 21K 元素

**32 字节对齐**：
- AscendC 的 `AllocTensor` 自动保证 LocalTensor 起始地址 32 字节对齐
- `DataCopy` 的 `blockLen` 参数建议为 32 字节对齐长度，末尾不足的部分由 `DataCopyPad` 自动处理

### 3.7 L2 API 实现

#### 3.7.1 L2 API 头文件

**文件**：`op_api/aclnn_relu6.h`

```cpp
#ifndef ACLNN_RELU6_H_
#define ACLNN_RELU6_H_

#include "aclnn/aclnn_base.h"

#ifndef ACLNN_API
#define ACLNN_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

ACLNN_API aclnnStatus aclnnRelu6GetWorkspaceSize(
    const aclTensor* x,
    const aclTensor* y,
    uint64_t* workspaceSize,
    aclOpExecutor** executor);

ACLNN_API aclnnStatus aclnnRelu6(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // ACLNN_RELU6_H_
```

#### 3.7.2 L2 API 实现

**文件**：`op_api/aclnn_relu6.cpp`

```cpp
#include "aclnn_relu6.h"
#include "relu6.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/op_log.h"
#include "opdev/op_dfx.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/platform.h"

using namespace op;

#define ACLNN_MAX_SHAPE_RANK 8

static const std::initializer_list<op::DataType> AICORE_DTYPE_SUPPORT_LIST = {
    DataType::DT_FLOAT16, DataType::DT_FLOAT, DataType::DT_INT32, DataType::DT_BF16
};

static bool IsDtypeSupported(DataType dtype)
{
    return CheckType(dtype, AICORE_DTYPE_SUPPORT_LIST);
}

static bool HasEmptyTensor(const aclTensor* x)
{
    return x->IsEmpty();
}

static bool CheckNotNull(const aclTensor* x, const aclTensor* out)
{
    OP_CHECK_NULL(x, return false);
    OP_CHECK_NULL(out, return false);
    return true;
}

static bool CheckDtypeValid(const aclTensor* x, const aclTensor* out)
{
    OP_CHECK_DTYPE_NOT_MATCH(x, out->GetDataType(), return false);
    if (!IsDtypeSupported(x->GetDataType())) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Dtype not supported: dtype=%d", static_cast<int>(x->GetDataType()));
        return false;
    }
    return true;
}

static bool CheckFormat(const aclTensor* x, const aclTensor* out)
{
    auto formatX = x->GetStorageFormat();
    auto formatOut = out->GetStorageFormat();
    if (IsPrivateFormat(formatX) || IsPrivateFormat(formatOut)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Private format not supported");
        return false;
    }
    return true;
}

static bool CheckShape(const aclTensor* x, const aclTensor* out)
{
    OP_CHECK_MAX_DIM(x, ACLNN_MAX_SHAPE_RANK, return false);
    OP_CHECK_MAX_DIM(out, ACLNN_MAX_SHAPE_RANK, return false);
    return true;
}

static aclnnStatus CheckParams(const aclTensor* x, const aclTensor* out)
{
    if (!CheckNotNull(x, out)) {
        OP_LOGE(ACLNN_ERR_PARAM_NULLPTR, "CheckNotNull failed");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (!CheckDtypeValid(x, out)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "CheckDtypeValid failed");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (!CheckFormat(x, out)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "CheckFormat failed");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (!CheckShape(x, out)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "CheckShape failed");
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

extern "C" aclnnStatus aclnnRelu6GetWorkspaceSize(
    const aclTensor* x,
    const aclTensor* y,
    uint64_t* workspaceSize,
    aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnRelu6, DFX_IN(x), DFX_OUT(y));

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    auto ret = CheckParams(x, y);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    if (HasEmptyTensor(x)) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    auto xContiguous = l0op::Contiguous(x, uniqueExecutor.get());
    CHECK_RET(xContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    const aclTensor* opResult = l0op::Relu6(xContiguous, uniqueExecutor.get());
    CHECK_RET(opResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto viewCopyResult = l0op::ViewCopy(opResult, y, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

extern "C" aclnnStatus aclnnRelu6(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnRelu6);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
```

### 3.8 L0 API 实现

#### 3.8.1 L0 API 头文件

**文件**：`op_api/relu6.h`

```cpp
#ifndef OP_API_INC_LEVEL0_RELU6_H_
#define OP_API_INC_LEVEL0_RELU6_H_

#include "opdev/op_executor.h"

namespace l0op {

const aclTensor* Relu6(const aclTensor* x, const aclTensor* y, aclOpExecutor* executor);

} // namespace l0op

#endif // OP_API_INC_LEVEL0_RELU6_H_
```

#### 3.8.2 L0 API 实现

**文件**：`op_api/relu6.cpp`

```cpp
#include "relu6.h"
#include "opdev/op_log.h"
#include "opdev/op_dfx.h"
#include "opdev/shape_utils.h"
#include "opdev/make_op_executor.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(Relu6);

static const std::initializer_list<op::DataType> AICORE_DTYPE_SUPPORT_LIST = {
    DataType::DT_FLOAT16, DataType::DT_FLOAT, DataType::DT_INT32, DataType::DT_BF16
};

static bool IsAiCoreSupport(const aclTensor* x)
{
    return CheckType(x->GetDataType(), AICORE_DTYPE_SUPPORT_LIST);
}

static bool Relu6InferShape(const op::Shape& xShape, op::Shape& outShape)
{
    outShape = xShape;  // 逐元素计算，输出 shape 与输入一致
    return true;
}

static const aclTensor* Relu6AiCore(const aclTensor* x, const aclTensor* out, aclOpExecutor* executor)
{
    L0_DFX(Relu6AiCore, x, out);

    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(Relu6,
        OP_INPUT(x), OP_OUTPUT(out));
    OP_CHECK(ret == ACLNN_SUCCESS,
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "Relu6AiCore failed."),
        return nullptr);
    return out;
}

const aclTensor* Relu6(const aclTensor* x, aclOpExecutor* executor)
{
    Shape outShape;
    if (!Relu6InferShape(x->GetViewShape(), outShape)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Infer shape failed.");
        return nullptr;
    }

    if (!IsAiCoreSupport(x)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Relu6 not supported: dtype=%d", static_cast<int>(x->GetDataType()));
        return nullptr;
    }

    const aclTensor* out = executor->AllocTensor(outShape, x->GetDataType());
    return Relu6AiCore(x, out, executor);
}

} // namespace l0op
```

### 3.9 API 映射表

| 计算步骤 | 使用的 Ascend C API | 输入 | 输出 | 说明 |
|---------|-------------------|------|------|------|
| max(x, 0) | `Maxs(tmpLocal, inputLocal, 0, count)` | inputLocal | tmpLocal | 与标量 0 比较取大值 |
| min(tmp, 6) | `Mins(outputLocal, tmpLocal, 6, count)` | tmpLocal | outputLocal | 与标量 6 比较取小值 |

### 3.10 数据流与内存管理

```
+----------+    DataCopy     +-------------+
| GM: x[]  | -------------> | UB: input   |  LocalTensor<T>
+----------+                 +-------------+
                                    |
                                    | Maxs(src, 0)
                                    v
                              +-------------+
                              | UB: tmp     |  LocalTensor<T> (中间结果)
                              +-------------+
                                    |
                                    | Mins(src, 6)
                                    v
                              +-------------+
                              | UB: output  |  LocalTensor<T>
                              +-------------+
                                    |
                                    | DataCopy
                                    v
+----------+                 +-------------+
| GM: y[]  | <-------------- |             |
+----------+
```

**UB 内存使用**：
- 总 UB 需求 = `ubLength_ * sizeof(T) * 3`（同时存在 UB 中的 3 个 LocalTensor）
- `ubLength_` 由 Tiling 阶段计算，确保不超过 UB 容量
- 对于 Ascend950，UB 大小约 256KB

**Tiling 计算示意**（以 float 为例）：
- typeSize = 4 字节
- bufferNum = 3
- 假设 ubSize = 256KB = 262144 字节
- ubFactor = floor_align(floor_div(262144 / 4, 3), ubBlockSize)
- 假设 ubBlockSize = 32（Ascend950 默认值）
- ubFactor = floor_align(21845, 32) = 21824 元素

---

## 4. 性能优化策略

### 4.1 优化方向

| 优化项 | 策略 | 适用场景 |
|-------|------|---------|
| 多核并行 | 按 AI Core 数量切分数据，`GetBlockDim()` 动态获取核数 | 数据量 > 单核处理能力 |
| UB 缓冲优化 | 单缓冲/双缓冲自适应切换 | 数据量 > 1024 时启用双缓冲 |
| 对齐优化 | 32 字节对齐，`DataCopyPad` 处理尾部非对齐数据 | 所有场景 |
| 空 Tensor 优化 | 0 元素直接返回，不执行 Kernel | 空 Tensor 场景 |

### 4.2 双缓冲策略（可选优化）

对于大批量数据，可引入双缓冲模式：

```cpp
template <typename T, int BUFFER_MODE>
class Relu6 {
    static constexpr int32_t BUFFER_NUM = BUFFER_MODE ? 2 : 1;
    // ...
};
```

- **单缓冲（BUFFER_MODE=0）**：适用于小数据量，减少 UB 占用
- **双缓冲（BUFFER_MODE=1）**：适用于大数据量，CopyIn/Compute/CopyOut 流水线并行

### 4.3 性能预期

| 指标 | 目标值 | 说明 |
|-----|-------|------|
| AI Core 利用率 | > 60% | 逐元素算子以 Memory Bound 为主 |
| 内存带宽利用率 | > 70% | GM <-> UB 搬运效率 |
| 开发周期 | 1-2 天 | Level 1 难度 |

---

## 5. API 验证记录

### 5.1 Maxs API

| 验证项 | 结果 |
|-------|------|
| **API 路径** | `kernel_operator_vec_binary_scalar_intf_impl.h` → `dav_3510/kernel_operator_vec_binary_scalar_impl.h` |
| **DAV_3510 支持** | ✅ 已确认在 DAV_3510 目录下有 MaxsImpl 实现 |
| **float16 支持** | ✅ 支持（half 类型） |
| **float 支持** | ✅ 支持 |
| **int32 支持** | ✅ 支持 |
| **bfloat16 支持** | ✅ 支持（Ascend950 原生支持） |
| **参数签名** | `void Maxs(const LocalTensor<T>& dst, const LocalTensor<T>& src, const T& scalarValue, count)` |
| **约束条件** | LocalTensor 起始地址 32 字节对齐；dst 和 src 地址不可重叠 |

### 5.2 Mins API

| 验证项 | 结果 |
|-------|------|
| **API 路径** | `kernel_operator_vec_binary_scalar_intf_impl.h` → `dav_3510/kernel_operator_vec_binary_scalar_impl.h` |
| **DAV_3510 支持** | ✅ 已确认在 DAV_3510 目录下有 MinsImpl 实现 |
| **float16 支持** | ✅ 支持（half 类型） |
| **float 支持** | ✅ 支持 |
| **int32 支持** | ✅ 支持 |
| **bfloat16 支持** | ✅ 支持（Ascend950 原生支持） |
| **参数签名** | `void Mins(const LocalTensor<T>& dst, const LocalTensor<T>& src, const T& scalarValue, count)` |
| **约束条件** | LocalTensor 起始地址 32 字节对齐；dst 和 src 地址不可重叠 |

### 5.3 验证检查清单

- [x] 已用通配符搜索 API 所有变体文件（Maxs、Mins 在 binary_scalar 接口和实现文件中均有定义）
- [x] 已确认 API 在目标芯片平台（DAV_3510）上可用（dav_3510 目录下有 MaxsImpl 和 MinsImpl 实现）
- [x] 已确认 API 支持所需的数据类型（float16/float/int32/bfloat16 均支持）
- [x] 已确认参数签名与官方文档一致（dst, src, scalarValue, count）
- [x] 已确认对齐约束（LocalTensor 32 字节对齐，由 AscendC 自动保证）
- [x] 替代方案：如 Maxs/Mins 不可用，可使用 Vcmps + Select 组合实现（但性能更低）

---

## 6. 风险评估

| 风险项 | 影响 | 概率 | 缓解措施 |
|-------|------|------|---------|
| DAV_3510 Maxs/Mins 某些 dtype 不支持 | 功能缺失 | 低 | 已通过源码验证全部 4 种 dtype 支持 |
| UB 大小不足导致 ubFactor 过小 | 性能下降 | 低 | Tiling 中根据实际 UB 大小动态计算 |
| 尾部数据非 32 字节对齐 | 潜在精度问题 | 低 | 使用 DataCopyPad 处理 |
| 空 Tensor 未正确处理 | 运行时错误 | 低 | L2 API 中 HasEmptyTensor 快速返回 |

---

## 7. 迭代规划

### 迭代一：骨架搭建

**目标**：单 dtype（float16）+ 单核 + 基本数据流通

| 任务 | 说明 |
|-----|------|
| op_host | relu6_def.cpp + relu6_infershape.cpp + arch35/relu6_tiling.cpp |
| op_kernel | relu6_arch35.cpp + arch35/relu6.h + relu6_tiling_data.h + relu6_tiling_key.h |
| op_api | aclnn_relu6.h/cpp + relu6.h/cpp |
| Kernel 验证 | float16 dtype，基础 shape，单核模式 |

**穿刺验证**：Kernel 直调验证 float16 基本功能

### 迭代二：策略整合

**目标**：多 dtype（float, int32, bfloat16）+ 多核分发 + TilingKey 模板

| 任务 | 说明 |
|-----|------|
| Kernel | TilingKey 模板覆盖全部 4 种 dtype |
| Tiling | 多核分发逻辑完善，动态获取 coreNum |
| 测试 | 多 dtype 用例验证 |

### 迭代三：全量覆盖

**目标**：全 dtype + 多 shape + 边界场景 + 双缓冲优化

| 任务 | 说明 |
|-----|------|
| Kernel | 可选双缓冲优化（大数据量场景） |
| 测试 | 全 shape/dtype + 边界用例（空 tensor、大 tensor、尾部非对齐） |
| 优化 | AI Core 利用率 > 60%，内存带宽利用率 > 70% |

### 穿刺结果判定

| 结果 | 判定 |
|-----|------|
| 精度验证通过（误差 < 标准阈值） | 进入下一迭代 |
| 精度验证失败 | 定位问题，修复后重新验证 |
| 编译失败 | 定位编译错误，修复后重新编译 |

---

## 8. 交付件清单

| 交付件 | 文件路径 | 状态 |
|-------|---------|------|
| 算子定义 | `ops/relu6/op_host/relu6_def.cpp` | 待开发 |
| 形状推导 | `ops/relu6/op_host/relu6_infershape.cpp` | 待开发 |
| Tiling 实现 | `ops/relu6/op_host/arch35/relu6_tiling.cpp` | 待开发 |
| TilingData | `ops/relu6/op_kernel/arch35/relu6_tiling_data.h` | 待开发 |
| TilingKey | `ops/relu6/op_kernel/arch35/relu6_tiling_key.h` | 待开发 |
| Kernel 入口 | `ops/relu6/op_kernel/relu6_arch35.cpp` | 待开发 |
| Kernel 类 | `ops/relu6/op_kernel/arch35/relu6.h` | 待开发 |
| L2 API 头文件 | `ops/relu6/op_api/aclnn_relu6.h` | 待开发 |
| L2 API 实现 | `ops/relu6/op_api/aclnn_relu6.cpp` | 待开发 |
| L0 API 头文件 | `ops/relu6/op_api/relu6.h` | 待开发 |
| L0 API 实现 | `ops/relu6/op_api/relu6.cpp` | 待开发 |
| CMakeLists.txt | `ops/relu6/op_host/CMakeLists.txt` | 待开发 |
| CMakeLists.txt | `ops/relu6/op_kernel/CMakeLists.txt` | 待开发 |
| CMakeLists.txt | `ops/relu6/op_api/CMakeLists.txt` | 待开发 |
| 需求分析文档 | `ops/relu6/docs/requirement-analysis.md` | 已完成 |
| ACLNN API 文档 | `ops/relu6/docs/aclnn-api.md` | 已完成 |
| 详细设计文档 | `ops/relu6/docs/detailed-design.md` | 已完成（本文档） |
