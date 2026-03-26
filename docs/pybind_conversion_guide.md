# CANN 算子转换为 Pybind 直调算子 - 完整指南

> 本文档记录从 `matmul/quant_batch_matmul_v3` 转换到 `examples/pybind/quant_batch_matmul_v3` 的完整流程和规律，可作为后续算子转换的参考模板。

---

## 一、总体规划

### 1.1 转换核心思路

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    原始 CANN 算子架构                                        │
├─────────────────────────────────────────────────────────────────────────────┤
│  op_host/           op_kernel/              op_api/                         │
│  ├── op_tiling/     ├── *.h/cpp (内核实现)   ├── aclnn_*.cpp (API接口)       │
│  │   (依赖 context)  └── tiling_data.h      └── 注册到框架                  │
│  └── *_def.cpp                                                              │
│      (算子定义)                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
                                    ↓ 转换
┌─────────────────────────────────────────────────────────────────────────────┐
│                    Pybind 直调算子架构                                        │
├─────────────────────────────────────────────────────────────────────────────┤
│  op_tiling/                     qbmmv3_custom.cpp                           │
│  ├── tiling_base.h              ├── 核函数定义 (__global__ __aicore__)       │
│  ├── *_tiling.h/cpp             ├── ascendc_ops 命名空间                    │
│  │   (移除 context 依赖,        │   └── DoTiling(PureTensor[]) 直接调用    │
│  │    改用 PureTensor)          └── PYBIND11_MODULE 注册                    │
│  └── compile_info.h                                                         │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 1.2 文件依赖关系

| 源文件 | 目标文件 | 处理方式 |
|--------|----------|----------|
| `op_kernel/*.h` | 不复制 | **直接引用**（通过 `#include "matmul/..."`） |
| `op_kernel/*_tiling_data.h` | 不复制 | **直接引用** |
| `op_host/op_tiling/*_base.h/cpp` | `op_tiling/*_base.h/cpp` | **复制并修改**：替换基类、移除 context |
| `op_host/op_tiling/*_tiling.h/cpp` | `op_tiling/*_tiling.h/cpp` | **复制并修改**：简化接口 |
| 无 | `tiling_base.h` | **新建**：定义 `PureTilingBaseClass` |
| 无 | `qbmmv3_custom.cpp` | **新建**：Pybind 包装层 |

### 1.3 目标目录结构

```
examples/pybind/{operator_name}/
├── CMakeLists.txt              # 主编译配置
├── {operator}_custom.cpp       # Pybind 包装 + 核函数定义
├── {operator}_custom_test.py   # Python 测试脚本
├── test.sh                     # 编译运行脚本
├── op_tiling/                  # 精简的 Tiling 代码
│   ├── CMakeLists.txt          # Tiling 独立编译配置（可选）
│   ├── tiling_base.h           # 基类定义（新建）
│   ├── {operator}_tiling_base.h/cpp
│   ├── {operator}_basic_tiling.h/cpp
│   ├── {operator}_tiling.h/cpp
│   ├── {operator}_tiling_cache.h/cpp
│   ├── platform_util.h/cpp
│   └── {operator}_compile_info.h
└── assets/                     # 测试资源（可选）
    ├── test.py                 # Golden 函数
    ├── inputs.py
    └── golden.py
```

---

## 二、逐文件/逐函数转换规律

### 2.1 新建 `tiling_base.h` - 基础框架

**文件路径**: `op_tiling/tiling_base.h`

**核心改动**：创建不依赖 `gert::TilingContext` 的基类

```cpp
/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * ... 许可证信息 ...
 */

#pragma once

#include <cstdint>
#include <sstream>
#include <graph/utils/type_utils.h>
#include "tiling/platform/platform_ascendc.h"
#include "platform/soc_spec.h"
#include "log/log.h"

namespace Ops {
namespace NN {
namespace PureOptiling {

// 平台参数结构体
struct AiCoreParams {
    uint64_t ubSize = 0UL;
    uint64_t blockDim = 0UL;
    uint64_t numBlocks = 0UL;
    uint64_t aicNum = 0UL;
    uint64_t l1Size = 0UL;
    uint64_t l0aSize = 0UL;
    uint64_t l0bSize = 0UL;
    uint64_t l0cSize = 0UL;
};

// 替代 ge::Tensor 的简化结构
struct PureTensor {
    std::vector<int64_t> tShape;      // 替代 GetStorageShape()
    ge::DataType tDataType = ge::DT_MAX;  // 替代 GetDataType()
    bool tIsNull = false;             // 替代 Optional tensor 检查
};

// 替代 TilingBaseClass 的纯 C++ 基类
class PureTilingBaseClass
{
public:
    PureTilingBaseClass() = default;
    virtual ~PureTilingBaseClass() = default;

    // 核心入口：直接传入 PureTensor 数组
    bool DoTiling(std::vector<PureTensor> inTensorsSrc)
    {
        inTensors = inTensorsSrc;
        bool ret;
        
        ret = GetPlatformInfo();
        if (ret != true) return ret;
        
        ret = GetShapeAttrsInfo();
        if (ret != true) return ret;
        
        if (!IsCapable()) return false;
        
        ret = DoOpTiling();
        if (ret != true) return ret;
        
        ret = DoLibApiTiling();
        if (ret != true) return ret;
        
        ret = GetWorkspaceSize();
        if (ret != true) return ret;
        
        DumpTilingInfo();
        return true;
    }

protected:
    // 纯虚函数 - 子类必须实现
    virtual bool IsCapable() = 0;
    virtual bool GetPlatformInfo() = 0;
    virtual bool GetShapeAttrsInfo() = 0;
    virtual bool DoOpTiling() = 0;
    virtual bool DoLibApiTiling() = 0;
    virtual uint64_t GetTilingKey() const = 0;
    virtual bool GetWorkspaceSize() = 0;
    
    virtual void DumpTilingInfo() {
        printf("DumpTilingInfo\n");
    }

    static uint32_t CalcTschBlockDim(uint32_t sliceNum, uint32_t aicCoreNum, uint32_t aivCoreNum)
    {
        uint32_t ration;
        if (aicCoreNum == 0 || aivCoreNum == 0 || aicCoreNum > aivCoreNum) {
            return sliceNum;
        }
        ration = aivCoreNum / aicCoreNum;
        return (sliceNum + (ration - 1)) / ration;
    }

protected:
    std::vector<PureTensor> inTensors;  // 替代 context_->GetInputShape(i)
    uint32_t blockDim_{0};
    uint64_t workspaceSize_{0};
    uint64_t tilingKey_{0};
    AiCoreParams aicoreParams_;
};

} // namespace PureOptiling
} // namespace NN
} // namespace Ops
```

**规律总结**：

| 原始代码 | 替换为 |
|----------|--------|
| `context_->GetInputShape(i)->GetStorageShape()` | `inTensors[i].tShape` |
| `context_->GetOptionalInputDesc(i) == nullptr` | `inTensors[i].tIsNull` |
| `context_->GetAttrs()->GetAttrPointer<T>(idx)` | 直接传参/成员变量 |
| `context_->GetCompileInfo()` | `InitCompileInfo()` 初始化 |

---

### 2.2 修改 `*_tiling_base.h` - Tiling 基类头文件

**关键修改点**：

1. **继承关系修改**
```cpp
// 原始
#include "op_host/tiling_base.h"
class QuantBatchMatmulV3TilingBase : public Ops::NN::Optiling::TilingBaseClass {
    QuantBatchMatmulV3TilingBase(gert::TilingContext *context, bool isTilingOut);
};

// 修改后
#include "tiling_base.h"
class QuantBatchMatmulV3TilingBase : public Ops::NN::PureOptiling::PureTilingBaseClass {
public:
    QuantBatchMatmulV3TilingBase() = default;
    ~QuantBatchMatmulV3TilingBase() override = default;
};
```

2. **添加属性结构体（用于传递 attr）**
```cpp
struct QbmmAttr {
    int64_t outDtype = 0L;
    bool transA = false;
    bool transB = false;
    uint64_t groupSize = 0;
};
```

3. **头文件引用修改**
```cpp
// 移除
#include "op_host/tiling_base.h"
#include "op_host/op_cache_tiling.h"

// 改为
#include "tiling_base.h"
#include "op_host/op_cache_tiling.h"  // 保留，从 CANN 路径引用
```

4. **保留的数据成员**
```cpp
protected:
    QuantBatchMatmulInfo inputParams_;      // 输入参数
    bool isUbQuant_ = false;
    CacheTilingData tbeTiling_;
    QuantBatchMatmulV3CompileInfo compileInfo_{};
    bool compileInfoInit_ = false;
    
    std::vector<int64_t> outShape;
    QbmmAttr qbmmAttr;  // 新增：用于传递 attr
```

---

### 2.3 修改 `*_tiling_base.cpp` - Tiling 基类实现

#### 2.3.1 `AnalyzeInputs()` 函数修改

```cpp
bool QuantBatchMatmulV3TilingBase::AnalyzeInputs()
{
    // ============ 原始代码 ============
    // auto x1Shape = context_->GetInputShape(GetX1Idx())->GetStorageShape();
    // auto x2Shape = context_->GetInputShape(GetX2Idx())->GetStorageShape();
    // auto pertokenDesc = context_->GetOptionalInputDesc(GetPertokenIdx());
    // inputParams_.isPertoken = pertokenDesc != nullptr;
    // auto biasShape = context_->GetOptionalInputShape(GetBiasIdx())->GetStorageShape();
    // inputParams_.hasBias = biasShape.size() > 0;

    // ============ 修改后代码 ============
    auto x1Shape = inTensors[GetX1Idx()].tShape;
    auto x2Shape = inTensors[GetX2Idx()].tShape;
    auto scaleShape = inTensors[GetScaleIdx()].tShape;
    auto pertokenShape = inTensors[GetPertokenIdx()].tShape;
    inputParams_.isPertoken = !inTensors[GetPertokenIdx()].tIsNull;
    auto biasShape = inTensors[GetBiasIdx()].tShape;
    inputParams_.hasBias = !inTensors[GetBiasIdx()].tIsNull;
    
    // 后续逻辑保持不变...
    inputParams_.batchBias = inputParams_.hasBias ? biasShape.size() : 1;
    auto x1ShapeLen = x1Shape.size();
    auto x2ShapeLen = x2Shape.size();
    auto x1Inner = x1Shape[x1ShapeLen - LAST_FIRST_DIM_INDEX];
    auto x1Outer = x1Shape[x1ShapeLen - LAST_SECOND_DIM_INDEX];
    // ...
}
```

#### 2.3.2 `AnalyzeAttrs()` 函数修改

```cpp
bool QuantBatchMatmulV3TilingBase::AnalyzeAttrs()
{
    // ============ 原始代码 ============
    // auto attrs = context_->GetAttrs();
    // auto dtypePtr = attrs->GetAttrPointer<int64_t>(0);
    // auto transposeX1Ptr = attrs->GetAttrPointer<bool>(1);
    // auto transposeX2Ptr = attrs->GetAttrPointer<bool>(2);
    // inputParams_.outDtype = *dtypePtr;
    // inputParams_.transA = transposeX1Ptr ? *transposeX1Ptr : false;
    // inputParams_.transB = transposeX2Ptr ? *transposeX2Ptr : false;

    // ============ 修改后代码 ============
    inputParams_.outDtype = qbmmAttr.outDtype;
    inputParams_.transA = qbmmAttr.transA;
    inputParams_.transB = qbmmAttr.transB;
    inputParams_.groupSize = qbmmAttr.groupSize;
    
    // 后续逻辑保持不变...
    if (inputParams_.groupSize != 0ULL) {
        inputParams_.groupSizeK = inputParams_.groupSize & GROUP_MKN_BIT_SIZE;
        inputParams_.groupSizeN = (inputParams_.groupSize >> 16U) & GROUP_MKN_BIT_SIZE;
        inputParams_.groupSizeM = (inputParams_.groupSize >> 32U) & GROUP_MKN_BIT_SIZE;
    }
    // ...
}
```

#### 2.3.3 `AnalyzeDtype()` 函数修改

```cpp
bool QuantBatchMatmulV3TilingBase::AnalyzeDtype()
{
    // ============ 原始代码 ============
    // inputParams_.aDtype = context_->GetInputDesc(GetX1Idx())->GetDataType();
    // inputParams_.bDtype = context_->GetInputDesc(GetX2Idx())->GetDataType();
    // inputParams_.scaleDtype = context_->GetInputDesc(GetScaleIdx())->GetDataType();

    // ============ 修改后代码 ============
    // 从 inTensors 获取（如果 PureTensor 包含 tDataType）
    inputParams_.aDtype = inTensors[GetX1Idx()].tDataType;
    inputParams_.bDtype = inTensors[GetX2Idx()].tDataType;
    inputParams_.scaleDtype = inTensors[GetScaleIdx()].tDataType;
    
    // 或者使用默认值（根据算子规格）
    // inputParams_.aDtype = ge::DT_INT8;
    // inputParams_.bDtype = ge::DT_INT8;
    // inputParams_.scaleDtype = ge::DT_UINT64;
    
    SetFormat();
    return true;
}
```

#### 2.3.4 `SetPlatformInfoForTiling()` 函数修改

```cpp
bool QuantBatchMatmulV3TilingBase::SetPlatformInfoForTiling()
{
    // ============ 原始代码 ============
    // auto mmCompileInfo = reinterpret_cast<const QuantBatchMatmulV3CompileInfo*>(context_->GetCompileInfo());
    // compileInfo_ = *mmCompileInfo;

    // ============ 修改后代码 ============
    // 确保 InitCompileInfo() 已被调用
    OP_LOGE_IF(compileInfo_.aicNum <= 0, false, inputParams_.opName, "coreNum <= 0");
    
    auto ascendcPlatform = *platform_ascendc::PlatformAscendCManager::GetInstance();
    aicoreParams_.aicNum = compileInfo_.aicNum;
    
    // 纠正 L2 实际物理大小
    constexpr uint64_t L2_REAL_SIZE = 168;
    constexpr uint64_t L2_FAKE_SIZE = 96;
    constexpr uint64_t MB_SIZE = 1024UL * 1024UL;
    compileInfo_.l2Size = (compileInfo_.l2Size == L2_FAKE_SIZE * MB_SIZE) 
                          ? L2_REAL_SIZE * MB_SIZE 
                          : compileInfo_.l2Size;
    
    inputParams_.libApiWorkSpaceSize = compileInfo_.workspaceNum;
    aicoreParams_.ubSize = compileInfo_.ubSize;
    aicoreParams_.l1Size = compileInfo_.l1Size;
    aicoreParams_.l0aSize = compileInfo_.l0aSize;
    aicoreParams_.l0cSize = compileInfo_.l0cSize;
    aicoreParams_.blockDim = 0;
    
    return true;
}
```

#### 2.3.5 `InitCompileInfo()` 函数修改

```cpp
void QuantBatchMatmulV3TilingBase::InitCompileInfo()
{
    // ============ 原始代码 ============
    // 从 context_ 获取编译信息

    // ============ 修改后代码 ============
    auto ascendcPlatform = *platform_ascendc::PlatformAscendCManager::GetInstance();
    
    compileInfo_.workspaceNum = ascendcPlatform.GetLibApiWorkSpaceSize();
    compileInfo_.aicNum = ascendcPlatform.GetCoreNumAic();
    compileInfo_.aivNum = ascendcPlatform.GetCoreNumAiv();
    compileInfo_.socVersion = ascendcPlatform.GetSocVersion();
    
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfo_.ubSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L2, compileInfo_.l2Size);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, compileInfo_.l1Size);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, compileInfo_.l0cSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, compileInfo_.l0aSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, compileInfo_.l0bSize);
    
    // 硬编码平台能力（根据实际情况调整）
    compileInfo_.supportL0c2Out = true;
    compileInfo_.supportL12BtBf16 = true;
    compileInfo_.supportMmadS8S4 = true;
    
    compileInfoInit_ = true;
}
```

---

### 2.4 修改 `*_basic_tiling.h/cpp` - 具体 Tiling 实现

**继承保持不变**：
```cpp
class QuantBatchMatmulV3BasicTiling : public QuantBatchMatmulV3Tiling {
public:
    QuantBatchMatmulV3BasicTiling() = default;
    ~QuantBatchMatmulV3BasicTiling() override = default;
    
    // 虚函数实现保持不变，只需基类修改正确
protected:
    bool IsCapable() override;
    bool DoOpTiling() override;
    bool DoLibApiTiling() override;
    uint64_t GetTilingKey() const override;
    // ...
};
```

**主要修改点**：

1. **头文件引用**：
```cpp
// 移除
#include "op_host/tiling_base.h"

// 改为
#include "quant_batch_matmul_v3_tiling.h"
```

2. **添加调试输出（可选）**：
```cpp
bool QuantBatchMatmulV3BasicTiling::DoOpTiling()
{
    std::cout << "Function: " << __func__ << std::endl;
    // 原有逻辑...
}
```

3. **移除 context 相关断言**：
```cpp
// 删除这类代码
// OP_TILING_CHECK(CheckContext() != true, CUBE_INNER_ERR_REPORT(...), return false);
```

---

### 2.5 新建 `{operator}_custom.cpp` - Pybind 包装层

**文件路径**: `{operator}_custom.cpp`

#### 2.5.1 完整模板

```cpp
/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software...
 */

#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "kernel_operator.h"

// 引用原始算子内核（从 ops-nn 根目录引用）
#include "matmul/quant_batch_matmul_v3/op_kernel/quant_batch_matmul_v3.h"
#include "matmul/quant_batch_matmul_v3/op_kernel/quant_batch_matmul_v3_cube_basic.h"
#include "matmul/quant_batch_matmul_v3/op_kernel/quant_batch_matmul_v3_kernel_tiling_data.h"

// 引用本地 tiling
#include "op_tiling/quant_batch_matmul_v3_basic_tiling.h"

// ================== 宏定义：编译时常量 ==================
#define QBMMV3_DTYPE_X1 int8_t
#define QBMMV3_DTYPE_X2 int8_t
#define QBMMV3_DTYPE_SCALE uint64_t
#define QBMMV3_FORMAT_X1 2      // ge::FORMAT_ND = 2
#define QBMMV3_FORMAT_X2 2
#define QBMMV3_DTYPE_Y half
#define QBMMV3_TRANSPOSE_X1 false
#define QBMMV3_TRANSPOSE_X2 false

// ================== 核函数定义 ==================
__global__ __aicore__ void qbmmv3_basic(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR bias, GM_ADDR scale, GM_ADDR y,
    QuantBatchMatmulV3TilingData tilingData)
{
    // 方式1：使用 QuantBatchMatmulV3BaseKernel（推荐）
    AscendC::QuantBatchMatmulV3BaseKernel<
        QBMMV3_DTYPE_X1, QBMMV3_DTYPE_X2, QBMMV3_DTYPE_SCALE,
        QBMMV3_DTYPE_Y, QBMMV3_FORMAT_X1, QBMMV3_FORMAT_X2,
        QBMMV3_TRANSPOSE_X1, QBMMV3_TRANSPOSE_X2,
        AscendC::QuantBatchMatmulV3Update> op;
    
    AscendC::TPipe tPipe;
    GM_ADDR workSpace = nullptr;
    op.Init(x1, x2, scale, bias, y, workSpace, &tilingData, &tPipe);
    op.Process();
}

// 备用核函数（使用 BmmDequant 模板）
__global__ __aicore__ void qbmmv3_custom(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR bias, GM_ADDR scale, GM_ADDR y,
    QuantBatchMatmulV3TilingData tilingData)
{
    AscendC::BmmDequant<
        QBMMV3_DTYPE_X1, QBMMV3_DTYPE_X2, 
        QBMMV3_FORMAT_X1, QBMMV3_FORMAT_X2,
        int32_t, uint64_t, QBMMV3_DTYPE_Y,
        QBMMV3_TRANSPOSE_X1, QBMMV3_TRANSPOSE_X2> op;
    
    AscendC::TPipe tPipe;
    GM_ADDR workSpace = nullptr;
    op.Init(x1, x2, bias, scale, y, workSpace, &tilingData, &tPipe);
    op.Process();
}

// ================== 辅助函数 ==================
static std::vector<int64_t> getTensorShape(const at::Tensor &tensor)
{
    std::vector<int64_t> shape;
    try {
        shape = std::vector<int64_t>(tensor.sizes().begin(), tensor.sizes().end());
    } catch (const std::exception &e) {
        std::cerr << "Error getting tensor shape: " << e.what() << std::endl;
        shape = {0};
    }
    return shape;
}

// ================== Python 调用入口 ==================
namespace ascendc_ops {

at::Tensor ascendc_qbmmv3(
    const at::Tensor& x1, 
    const at::Tensor& x2,
    const at::Tensor& bias, 
    const at::Tensor& scale_uint64)
{
    // 1. 初始化 Tiling 对象
    optiling::QuantBatchMatmulV3BasicTiling tiling;
    
    // 2. 获取 NPU Stream
    auto aclStream = c10_npu::getCurrentNPUStream().stream(false);
    
    // 3. 获取 Shape
    std::vector<int64_t> shapeX1 = getTensorShape(x1);
    int64_t m = shapeX1[0];
    int64_t k = shapeX1[1];
    std::vector<int64_t> shapeX2 = getTensorShape(x2);
    int64_t n = shapeX2[1];
    
    // 4. 构造 PureTensor 数组
    using Ops::NN::PureOptiling::PureTensor;
    std::vector<PureTensor> inTensors;
    
    // 输入顺序必须与 GetXxxIdx() 返回值对应
    inTensors.push_back({{m, k}, ge::DT_INT8, false});      // X1_INDEX = 0
    inTensors.push_back({{k, n}, ge::DT_INT8, false});      // X2_INDEX = 1
    inTensors.push_back({{n}, ge::DT_UINT64, false});       // SCALE_INDEX = 2
    inTensors.push_back({{n}, ge::DT_FLOAT, false});        // OFFSET_INDEX = 3
    inTensors.push_back({{n}, ge::DT_INT32, true});         // BIAS_INDEX = 4 (optional)
    inTensors.push_back({{n}, ge::DT_UINT64, true});        // PERTOKEN_INDEX = 5 (optional)
    
    // 5. 设置属性（根据算子需求）
    tiling.qbmmAttr.transA = false;
    tiling.qbmmAttr.transB = false;
    tiling.qbmmAttr.outDtype = 0;
    tiling.qbmmAttr.groupSize = 0;
    
    // 6. 执行 Tiling
    tiling.DoTiling(inTensors);
    
    // 7. 准备输出 Tensor
    at::Tensor y = at::empty({m, n}, 
        at::dtype(at::kHalf).device(x1.device()).layout(x1.layout()));
    
    // 8. 获取核数
    uint32_t numBlocks = tiling.tilingData_.matmulTiling.usedCoreNum;
    
    // 9. 调用核函数
    qbmmv3_basic<<<numBlocks, nullptr, aclStream>>>(
        (uint8_t*)(x1.mutable_data_ptr()),
        (uint8_t*)(x2.mutable_data_ptr()),
        (uint8_t*)(bias.mutable_data_ptr()),
        (uint8_t*)(scale_uint64.mutable_data_ptr()),
        (uint8_t*)(y.mutable_data_ptr()),
        tiling.tilingData_
    );
    
    return y;
}

} // namespace ascendc_ops

// ================== Pybind11 注册 ==================
PYBIND11_MODULE(ascendc_ops, m)
{
    m.doc() = "qbmmv3_custom pybind11 interfaces";
    m.def("ascendc_qbmmv3", &ascendc_ops::ascendc_qbmmv3, "Quantized Batch MatMul V3");
}
```

#### 2.5.2 关键点说明

| 组件 | 说明 |
|------|------|
| 宏定义 | 定义数据类型、格式、转置等编译时常量，需与算子规格匹配 |
| `__global__ __aicore__` | 核函数修饰符，表明这是运行在 AI Core 上的内核 |
| `<<<>>>` | 内核调用符，参数：block数、shared memory、stream |
| `c10_npu::getCurrentNPUStream()` | 获取当前 NPU 流，确保操作在正确的流上执行 |
| `PureTensor` 数组 | 按顺序构造，索引与 `GetXxxIdx()` 对应 |
| `tilingData_` | Tiling 计算结果，直接传给核函数 |

---

### 2.6 CMakeLists.txt 配置

**文件路径**: `CMakeLists.txt`

```cmake
# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# ... 许可证信息 ...
# ----------------------------------------------------------------------------------------------------------

cmake_minimum_required(VERSION 3.16)
find_package(ASC REQUIRED)
project(kernel_samples LANGUAGES ASC CXX)

# ================== 1. 查找 Python/PyTorch/Pybind11 ==================
find_package(Python3 COMPONENTS Interpreter Development REQUIRED)

# 获取 PyTorch cmake 路径
execute_process(
    COMMAND ${Python3_EXECUTABLE} -c "import torch; print(torch.utils.cmake_prefix_path)"
    OUTPUT_STRIP_TRAILING_WHITESPACE
    OUTPUT_VARIABLE TORCH_CMAKE_PREFIX_PATH
)
find_package(Torch REQUIRED HINTS ${TORCH_CMAKE_PREFIX_PATH})

# 获取 torch_npu 路径
execute_process(
    COMMAND ${Python3_EXECUTABLE} -c "import os, torch_npu; print(os.path.dirname(torch_npu.__file__))"
    OUTPUT_STRIP_TRAILING_WHITESPACE
    OUTPUT_VARIABLE TORCH_NPU_PATH
)
set(TORCH_NPU_INCLUDE_DIRS ${TORCH_NPU_PATH}/include)
set(TORCH_NPU_LIBRARIES ${TORCH_NPU_PATH}/lib)

# 获取 pybind11 路径
execute_process(
    COMMAND ${Python3_EXECUTABLE} -c "import pybind11; print(pybind11.get_cmake_dir())"
    OUTPUT_STRIP_TRAILING_WHITESPACE
    OUTPUT_VARIABLE PYBIND11_CMAKE_PREFIX_PATH
)
find_package(pybind11 REQUIRED HINTS ${PYBIND11_CMAKE_PREFIX_PATH})

# ================== 2. 设置 C++ 标准 ==================
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ================== 3. 设置 ASC 语言属性（关键！） ==================
set_source_files_properties(
    op_tiling/quant_batch_matmul_v3_basic_tiling.cpp
    op_tiling/quant_batch_matmul_v3_tiling_base.cpp
    op_tiling/quant_batch_matmul_v3_tiling_cache.cpp
    op_tiling/quant_batch_matmul_v3_tiling.cpp
    qbmmv3_custom.cpp
    PROPERTIES LANGUAGE ASC  # 使用 ASC 编译器编译这些文件
)

# ================== 4. 创建 Pybind 模块 ==================
pybind11_add_module(ascendc_ops SHARED
    op_tiling/quant_batch_matmul_v3_basic_tiling.cpp
    op_tiling/quant_batch_matmul_v3_tiling_base.cpp
    op_tiling/quant_batch_matmul_v3_tiling_cache.cpp
    op_tiling/quant_batch_matmul_v3_tiling.cpp
    qbmmv3_custom.cpp
)

# ================== 5. 包含路径 ==================
target_include_directories(ascendc_ops PRIVATE
    ${TORCH_INCLUDE_DIRS}
    ${TORCH_NPU_INCLUDE_DIRS}
    ${CMAKE_CURRENT_SOURCE_DIR}/../../..           # 指向 ops-nn 根目录（关键！）
    /home/developer/Ascend/cann/aarch64-linux/pkg_inc/op_common/op_host/
    /home/developer/Ascend/cann/aarch64-linux/pkg_inc/
    /mnt/workspace/gitCode/cann/ops-nn/common/inc/
    /home/developer/Ascend/cann/aarch64-linux/pkg_inc/op_common/
    /home/developer/Ascend/cann/aarch64-linux/pkg_inc/base/
    /home/developer/Ascend/cann/opp/built-in/op_impl/ai_core/tbe/impl/ops_transformer/ascendc/3rd/ops_legacy/op_tiling/
)

# ================== 6. 链接库 ==================
target_link_libraries(ascendc_ops PRIVATE
    torch_npu      # PyTorch NPU 支持
    tiling_api     # Tiling 相关 API
    register       # 算子注册
    platform       # 平台信息
    unified_dlog   # 日志
    graph_base     # Graph 相关
    dl             # 动态链接
    m              # 数学库
)

target_link_directories(ascendc_ops PRIVATE
    ${TORCH_NPU_LIBRARIES}
)

# ================== 7. NPU 架构配置 ==================
# 910B = dav-2201
# A3 训练系列 = dav-3510
target_compile_options(ascendc_ops PRIVATE
    ${TORCH_CXX_FLAGS}
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-2201>
    # $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-3510>  # A3 服务器使用此配置
)
```

**NPU 架构对应表**：

| 硬件 | `--npu-arch` 值 | 说明 |
|------|-----------------|------|
| Atlas A2 训练/推理 | `dav-2201` | 910B |
| Atlas A3 训练/推理 | `dav-3510` | 910C |
| Ascend 950PR/DT | `dav-2201` | 与 A2 相同 |

---

### 2.7 Python 测试脚本

**文件路径**: `{operator}_custom_test.py`

```python
#!/usr/bin/python3
# coding=utf-8

# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# ... 许可证信息 ...
# ----------------------------------------------------------------------------------------------------------

import sys
import os
import torch
import torch_npu
from torch_npu.testing.testcase import TestCase, run_tests

# 导入编译的模块
sys.path.append(os.getcwd())
import ascendc_ops

def get_quant_pre(scale, offset):
    """将 float32 scale 和 offset 转换为 uint64 格式"""
    import struct
    scale_binary = struct.pack('f', scale)
    scale_int = int.from_bytes(scale_binary, byteorder='little')
    offset_round = round(float(offset))
    offset_round_clip = min(max(-256, offset_round), 255)
    offset_binary = struct.pack('i', offset_round_clip)
    offset_int = int.from_bytes(offset_binary, byteorder='little') & 0x1FF
    quant_pre_u64 = (1 << 46) + (offset_int << 37) + scale_int
    return quant_pre_u64

def golden(x1, x2, scale, offset, bias):
    """CPU 参考实现"""
    y = ((torch.matmul(x1.to(torch.int32), x2.to(torch.int32)) + bias.to(torch.int32)) 
         * scale.to(torch.float32) + offset.to(torch.float32)).to(torch.float16)
    return y

class TestCustomQbmmv3(TestCase):
    def test_qbmmv3_custom_ops(self):
        # 测试参数
        m, k, n = 1024, 1536, 768
        
        # 准备输入数据
        x1 = torch.randint(-10, 10, [m, k], device='cpu', dtype=torch.int8)
        x2 = torch.randint(-10, 10, [k, n], device='cpu', dtype=torch.int8)
        scale = torch.rand([n], device='cpu', dtype=torch.float32)
        offset = torch.rand([n], device='cpu', dtype=torch.float32)
        scale_uint64 = torch.zeros([n], device='cpu', dtype=torch.uint64)
        bias = torch.randint(-10, 10, [n], device='cpu', dtype=torch.int32)
        
        # 转换 scale
        for i in range(n):
            scale_uint64[i] = get_quant_pre(scale[i], offset[i])
        
        # 调用自定义算子
        output = ascendc_ops.ascendc_qbmmv3(
            x1.npu(),
            x2.npu(),
            bias.npu(),
            scale_uint64.npu(),
        ).cpu()
        
        # 计算参考结果
        cpuout = golden(x1, x2, scale, offset, bias)
        
        # 精度验证
        pass_rate = (torch.abs(output - cpuout) / (torch.maximum(torch.abs(output), torch.abs(cpuout)) + 0.0001) < 0.001).sum() / (m * n)
        print('pass_rate:', float(pass_rate))
        
        self.assertTrue(pass_rate > 0.99)

if __name__ == "__main__":
    run_tests()
```

---

### 2.8 编译运行脚本

**文件路径**: `test.sh`

```bash
#!/bin/bash

# 创建 build 目录并编译
mkdir -p build
cd build
cmake ..
make -j 15

# 运行测试
cd ..
python3 ${operator}_custom_test.py
```

---

## 三、数据结构映射表

### 3.1 Tiling 数据传递流程

```
┌─────────────────────────────────────────────────────────────────┐
│ Python Test Script                                              │
│   x1 = torch.randint(..., dtype=torch.int8)                     │
│   x2 = torch.randint(..., dtype=torch.int8)                     │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│ ascendc_ops::ascendc_qbmmv3()                                   │
│   at::Tensor → GM_ADDR (通过 mutable_data_ptr())                │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│ PureTensor 数组                                                 │
│   {{m, k}, DT_INT8, false}   // x1                              │
│   {{k, n}, DT_INT8, false}   // x2                              │
│   {{n}, DT_UINT64, false}    // scale                           │
│   ...                                                           │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│ QuantBatchMatmulV3BasicTiling.DoTiling(inTensors)               │
│   ├── GetPlatformInfo()                                         │
│   ├── GetShapeAttrsInfo()  → 解析 PureTensor 到 inputParams_    │
│   ├── DoOpTiling()         → 计算 baseM, baseN, baseK 等        │
│   └── DoLibApiTiling()     → 填充 matmulTiling                  │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│ QuantBatchMatmulV3TilingData (结构体)                           │
│   ├── QuantBatchMatmulV3Params params                           │
│   ├── TCubeTiling matmulTiling                                  │
│   ├── L2cacheTileParam tileL2cacheTiling                        │
│   └── SlidingWindowParam adaptiveSlidingWin                     │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│ 核函数调用 <<<>>>                                               │
│   qbmmv3_basic<<<numBlocks, nullptr, aclStream>>>(              │
│       x1_ptr, x2_ptr, bias_ptr, scale_ptr, y_ptr, tilingData)  │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│ BmmDequant/QBMMKernel.Init(&tilingData)                         │
│   从 tilingData 读取 M, N, K, singleCoreM, baseM 等             │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│ Process() 执行计算                                              │
│   mm_.SetTensorA/B() → mm_.IterateAll() → mm_.End()             │
└─────────────────────────────────────────────────────────────────┘
```

### 3.2 关键数据结构

| 结构体 | 作用 | 来源文件 |
|--------|------|----------|
| `PureTensor` | 简化输入描述（shape + dtype + isNull） | `tiling_base.h` |
| `AiCoreParams` | 平台参数（UB/L1/L0C 大小等） | `tiling_base.h` |
| `QuantBatchMatmulInfo` | 算子参数解析结果 | `*_tiling_base.h` |
| `QbmmAttr` | 算子属性（transA/B, groupSize 等） | `*_tiling_base.h` |
| `QuantBatchMatmulV3CompileInfo` | 平台编译信息 | `*_compile_info.h` |
| `QuantBatchMatmulV3TilingData` | 最终 Tiling 数据（传给内核） | `*_kernel_tiling_data.h` |
| `TCubeTiling` | Matmul 高阶 API 的 Tiling | CANN 框架 |

### 3.3 输入索引对应表

| 索引 | 输入 | 默认数据类型 | 必选/可选 |
|------|------|-------------|-----------|
| 0 | x1 (左矩阵) | DT_INT8 | 必选 |
| 1 | x2 (右矩阵) | DT_INT8 | 必选 |
| 2 | scale | DT_UINT64 | 必选 |
| 3 | offset | DT_FLOAT | 必选 |
| 4 | bias | DT_INT32 | 可选 |
| 5 | pertoken_scale | DT_FLOAT | 可选 |

---

## 四、常见问题与解决方案

### 4.1 编译错误

| 错误信息 | 原因 | 解决方案 |
|----------|------|----------|
| `undefined symbol: _ZN2ge...` | 链接缺失 graph 库 | 添加 `graph_base` 到 `target_link_libraries` |
| `fatal error: op_host/tiling_base.h: No such file` | 头文件路径错误 | 检查 `target_include_directories`，确保 CANN 路径正确 |
| `ASC language not supported` | CMake 未找到 ASC 编译器 | 确保 `find_package(ASC REQUIRED)` 成功 |
| `undefined reference to 'platform_ascendc::...'` | 平台库未链接 | 添加 `platform` 到 `target_link_libraries` |

### 4.2 运行错误

| 错误信息 | 原因 | 解决方案 |
|----------|------|----------|
| `ImportError: cannot import name 'ascendc_ops'` | 编译失败或路径问题 | 检查 `build/` 目录下是否生成 `ascendc_ops.so` |
| `kernel 加载失败` | Tiling 数据不正确 | 检查 `tilingData_` 是否正确填充，添加调试输出 |
| `核函数未执行` | `usedCoreNum` 为 0 | 检查 `DoTiling()` 返回值，确保 `DoOpTiling()` 成功 |
| `RuntimeError: CUDA error`（实际是 NPU） | torch-npu 版本不匹配 | 确保 torch-npu 与 CANN 版本配套 |

### 4.3 精度问题

| 问题 | 原因 | 解决方案 |
|------|------|----------|
| 输出全为 0 | scale/offset 格式不正确 | 检查 `get_quant_pre()` 函数实现 |
| 精度偏差大 | Tiling 参数不合适 | 调整 baseM/N/K 参数 |
| 部分数据错误 | 内存对齐问题 | 确保输入 shape 满足对齐要求（如 16/32 对齐） |

---

## 五、检查清单

### 5.1 转换前检查

- [ ] 确认原始算子目录结构完整
- [ ] 确认原始算子在当前环境可正常编译运行
- [ ] 确认目标 NPU 架构（910B/A3）

### 5.2 转换过程检查

#### tiling_base.h
- [ ] `PureTensor` 结构体定义正确
- [ ] `PureTilingBaseClass` 基类定义完整
- [ ] `DoTiling()` 流程调用正确

#### *_tiling_base.h/cpp
- [ ] 基类改为 `PureTilingBaseClass`
- [ ] 构造函数移除 `context` 参数
- [ ] `AnalyzeInputs()` 使用 `inTensors[]`
- [ ] `AnalyzeAttrs()` 从成员变量读取
- [ ] `SetPlatformInfoForTiling()` 调用 `InitCompileInfo()`
- [ ] `InitCompileInfo()` 使用 `PlatformAscendCManager`

#### *_basic_tiling.h/cpp
- [ ] 继承关系保持不变
- [ ] 头文件引用已修改
- [ ] 虚函数实现保持不变

#### {operator}_custom.cpp
- [ ] 宏定义与算子规格一致
- [ ] 核函数模板参数正确
- [ ] `PureTensor` 数组顺序与索引对应
- [ ] 属性设置正确
- [ ] `PYBIND11_MODULE` 注册正确

#### CMakeLists.txt
- [ ] `LANGUAGE ASC` 设置正确
- [ ] 包含路径指向 ops-nn 根目录
- [ ] `--npu-arch` 与目标硬件匹配
- [ ] 链接库完整

### 5.3 转换后验证

- [ ] 编译无错误无警告
- [ ] Python 可正常 import 模块
- [ ] 测试脚本运行无崩溃
- [ ] 输出精度符合预期（pass_rate > 99%）

---

## 六、扩展指南

### 6.1 添加新的输入参数

1. 在 `PureTensor` 数组中添加新元素
2. 更新 `GetXxxIdx()` 函数返回新索引
3. 在 `AnalyzeInputs()` 中解析新输入

### 6.2 添加新的属性

1. 在 `QbmmAttr` 结构体中添加新字段
2. 在 Python 调用入口设置新属性
3. 在 `AnalyzeAttrs()` 中解析新属性

### 6.3 支持新的数据类型

1. 修改宏定义中的 `DTYPE_*`
2. 更新 `PureTensor` 中的 `tDataType`
3. 确保核函数模板支持新类型

### 6.4 支持新的 NPU 架构

1. 修改 CMakeLists.txt 中的 `--npu-arch`
2. 检查 `InitCompileInfo()` 中的平台能力设置
3. 可能需要调整 Tiling 参数

---

## 七、参考资源

- [Ascend C 编程指南](https://www.hiascend.com/document)
- [Pybind11 文档](https://pybind11.readthedocs.io/)
- [torch-npu 文档](https://gitee.com/ascend/pytorch)
- 原始算子目录：`matmul/quant_batch_matmul_v3/`
- 示例目录：`examples/pybind/quant_batch_matmul_v3/`

---

## 八、修订历史

| 版本 | 日期 | 修订内容 | 作者 |
|------|------|----------|------|
| 1.0 | 2025-03-26 | 初始版本 | - |

---

> **注意**：本文档基于 `quant_batch_matmul_v3` 算子的转换经验总结，不同算子可能需要根据实际情况进行调整。如有疑问，请参考原始算子实现和 CANN 官方文档。
