# Ascend C 算子从分离架构迁移到 <<<>>> 框架指南

## 1. 概述

本文档介绍将 Ascend C 算子从传统 **Host/Device 分离模式** 迁移到 **<<<>>>直调** 的方法，实现算子通过 PyTorch Custom Operator Dispatch 机制直接调用。

本文档以 dequant_swiglu_quant 算子为例，基于 910B 平台进行改造，选取 非group场景 + 静态量化 + float16输入 场景。以下 tilingkey 的选取基于该前提条件进行。

### 1.1 适用场景

- 使用 `torch.ops.xxx.op_name()` 语法调用算子
- 支持 `torch.compile`、AutoGrad、AclGraph 等图加速特性
- 单一文件完成算子开发和 PyTorch 框架适配

### 1.2 迁移前后对比

| 维度 | 分离模式（原始） | torch.library 框架（迁移后） |
|------|------------------|------------------------------|
| 代码组织 | `op_host/` + `op_kernel/` 分离 | 单一 `.cpp` 文件统一编译 |
| 注册机制 | aclnn API | `TORCH_LIBRARY_FRAGMENT` + `TORCH_LIBRARY_IMPL` |
| Schema 定义 | `{算子名}_def.cpp` | `TORCH_LIBRARY_FRAGMENT` 中的 `m.def()` |
| Shape 推导 | `{算子名}_infershape.cpp` | Meta 函数（`TORCH_LIBRARY_IMPL(..., Meta, m)`） |
| Kernel 启动 | 框架自动调度 | `<<<blockDim, nullptr, stream>>>` |
| 调用入口 | `aclnnXxx` | `torch.ops.{lib_name}.{op_name}` |
| Kernel 调用封装 | 无 | `at_npu::native::OpCommand::RunOpApi/RunOpApiV2` |

## 2. 目录结构对比

### 2.1 原始分离模式目录

```
quant/dequant_swiglu_quant/
├── CMakeLists.txt
├── op_host/                                 # Host 侧代码
│   ├── dequant_swiglu_quant_def.cpp         # 算子定义
│   ├── dequant_swiglu_quant_infershape.cpp  # Shape 推导
│   ├── dequant_swiglu_quant_tiling.h        # Tiling 类定义
│   └── dequant_swiglu_quant_tiling.cpp      # Tiling 实现
├── op_kernel/                               # Kernel 侧代码
│   ├── dequant_swiglu_quant.cpp             # Kernel 入口
│   ├── dequant_swiglu_quant.h               # Kernel 类定义
│   └── dequant_swiglu_quant_static_base.hpp # Kernel 基类
└── op_graph/                                # 算子原型定义
    └── dequant_swiglu_quant_proto.h
```

### 2.2 torch.library 框架目录

```
fast_kernel_launch_example/csrc/dequant_swiglu_quant/ascend910b/
├── CMakeLists.txt                           # 仅一行：add_sources("--npu-arch=dav-2201")
├── dequant_swiglu_quant.cpp                 # 统一入口（Schema + Meta + Kernel + NPU实现）
├── dequant_swiglu_quant.h                   # PyTorch 工具函数（类型校验、设备检查等）
├── dequant_swiglu_quant_tiling.h            # Tiling 类（GE-free 版本）
└── op_kernel/                               # Kernel 侧代码（基本不变）
    ├── dequant_swiglu_quant_tilingdata.h    # TilingData struct
    ├── dequant_swiglu_quant_static_base.h   # Kernel 基类
    └── dequant_swiglu_quant_static_bf16.h   # Kernel 特化
```

## 3. Tiling 侧改造详解

### 3.1 去掉 GE Context 依赖

**改造思路**：原始算子的输入、属性、输出都通过 GE 提供的 `gert::TilingContext` 获取。新框架模式下直接对接 PyTorch，需要自定义 struct 封装输入、属性、输出，传递给 Tiling 类。参数组装顺序应参考 `{算子名}_def.cpp`，保持一致。

**原始代码（依赖 GE，arch32 非group场景）：**

```cpp
// op_host/dequant_swiglu_quant_tiling_base.cpp
// 本文件用于 910B/910C（arch32）的非 group 场景
class DequantSwigluQuantTiling : public TilingBaseClass {
public:
    explicit DequantSwigluQuantTiling(gert::TilingContext* tilingContext) 
        : TilingBaseClass(tilingContext) {}
    
    ge::graphStatus GetPlatformInfo() override {
        auto platformInfo = context_->GetPlatformInfo();
        // ...
    }
    
    ge::graphStatus GetShapeAttrsInfoInner() {
        // 从 GE context 获取输入 shape
        auto shapeX = context_->GetInputShape(0);
        // 从 GE context 获取属性
        auto* attrs = context_->GetAttrs();
        auto xPtr = context_->GetInputDesc(X_INDEX);
        // ...
    }
};
```

> **Tiling 实现选择依据**：
> - 本示例实现 910B（arch32）的非 group 场景，故选择 `dequant_swiglu_quant_tiling_base.cpp`
> - 若实现 950（arch35），选择 `dequant_swiglu_quant_tiling_arch35.cpp`
> - 若实现 group 场景，选择 `dequant_swiglu_quant_tiling.cpp`
>
> **架构说明**：910B/910C 属于 arch32 架构；950 属于 arch35 架构，代码通过 `IsRegbaseSocVersion` 判断架构类型。

**改造后代码（GE-free）：**

```cpp
// dequant_swiglu_quant_tiling.h
struct DsqTensorDescTiling {
    std::vector<int64_t> tShape;
    DsqDataType tDataType = DT_MAX;
    bool tIsNull = false;
};

struct DsqAttrTiling {
    bool activate_left = false;
    std::string quant_mode = "static";
    int64_t dst_type = 2;
    std::string round_mode = "rint";
    int64_t activate_dim = -1;
    int64_t swiglu_mode = 0;
    float clamp_limit = 7.0;
    float glu_alpha = 1.702;
    float glu_bias = 1.0;
};

class DequantSwigluQuantTiling {
public:
    explicit DequantSwigluQuantTiling(SwiGluTilingData *tilingdata) {
        tilingData_ = tilingdata;
    }
    
    bool DoTiling(
        const std::vector<DsqTensorDescTiling>& inTensors,
        const DsqAttrTiling& inAttrs,
        const std::vector<DsqTensorDescTiling>& outTensors,
        uint64_t& tilingKey,
        uint64_t& workspaceSize,
        uint64_t& blockDim
    );
    
protected:
    bool GetPlatformInfo() {
        auto ascendcPlatform = platform_ascendc::PlatformAscendCManager::GetInstance();
        curShortSocName_ = ascendcPlatform->GetSocVersion();
        totalCore_ = ascendcPlatform->GetCoreNumAiv();
        ascendcPlatform->GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize_);
        return true;
    }
    
    bool GetShapeAttrsInfoInner(
        const std::vector<DsqTensorDescTiling>& inTensors,
        const DsqAttrTiling& inAttrs,
        const std::vector<DsqTensorDescTiling>& outTensors
    ) {
        xInputDataType_ = inTensors[0].tDataType;
        // 直接从 struct 读取，无需 context
        if (SetTotalShape(inTensors[0].tShape) == false) return false;
        if (!SetAttr(inAttrs)) return false;
        // ...
    }
};
```

### 3.2 关键 API 改造对照表

| 原始 API | 改造后方式 |
|---------|-----------|
| `context_->GetPlatformInfo()` | `PlatformAscendCManager::GetInstance()` |
| `context_->GetInputShape(idx)` | `inTensors[idx].tShape` |
| `context_->GetInputDesc(idx)->GetDataType()` | `inTensors[idx].tDataType` |
| `context_->GetOptionalInputShape(idx)` | `inTensors[idx].tIsNull` 判断 + `inTensors[idx].tShape` |
| `context_->GetAttrs()->GetBool(idx)` | `inAttrs.activate_left` |
| `context_->GetAttrs()->GetStr(idx)` | `inAttrs.quant_mode` |
| `context_->SetTilingKey(key)` | 函数返回值 `tilingKey` |
| `context_->SetBlockDim(dim)` | 函数返回值 `blockDim` |
| `tilingData_.set_xxx(val)` | `tilingData_->xxx = val` |
| `OP_LOGE(context_, ...)` | `std::cout << "ERROR ..." << std::endl` |
| `OP_LOGI(context_, ...)` | `std::cout << "INFO ..." << std::endl` |
| `OP_CHECK_IF(cond, OP_LOGE(...), return false)` | `if (cond) { std::cout << "ERROR" << std::endl; return false; }` |

### 3.3 TilingData 结构改造

**原始代码（宏定义）：**

```cpp
// op_host/dequant_swiglu_quant_tiling.h
BEGIN_TILING_DATA_DEF(SwiGluTilingData)
TILING_DATA_FIELD_DEF(int64_t, rowLen);
TILING_DATA_FIELD_DEF(int64_t, colLen);
TILING_DATA_FIELD_DEF(int64_t, baseRowLen);
TILING_DATA_FIELD_DEF(int64_t, baseColLen);
TILING_DATA_FIELD_DEF(int64_t, usedCoreNum);
TILING_DATA_FIELD_DEF(int64_t, is32BAligned);
TILING_DATA_FIELD_DEF(int64_t, activateLeft);
TILING_DATA_FIELD_DEF(int64_t, biasIsEmpty);
TILING_DATA_FIELD_DEF(int64_t, quantScaleIsEmpty);
TILING_DATA_FIELD_DEF(int64_t, activateScaleIsEmpty);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(DequantSwigluQuant_10000, SwiGluTilingData)
REGISTER_TILING_DATA_CLASS(DequantSwigluQuant_10001, SwiGluTilingData)
// ... 大量 REGISTER_TILING_DATA_CLASS 宏
```

**改造后代码（标准 struct）：**

```cpp
// op_kernel/dequant_swiglu_quant_tilingdata.h
struct SwiGluTilingData {
    int64_t rowLen = 0;
    int64_t colLen = 0;
    int64_t baseRowLen = 0;
    int64_t baseColLen = 0;
    int64_t usedCoreNum = 0;
    int64_t is32BAligned = 0;
    int64_t activateLeft = 0;
    int64_t biasIsEmpty = 0;
    int64_t quantScaleIsEmpty = 0;
    int64_t activateScaleIsEmpty = 0;
};
// 无需 REGISTER_TILING_DATA_CLASS 宏
```

## 4. Kernel 侧改造详解

### 4.1 基本原则

**Kernel 代码尽量保持不变**，仅需：
1. 将 TilingData 访问方式从 `tl_->get_xxx()` 改为 `tl_->xxx`
2. 移除 `GET_TILING_DATA_WITH_STRUCT` 宏，直接传递 struct
3. 精简 TilingKey 分支，仅保留必要场景

### 4.2 Kernel 入口改造

**Kernel 入口文件选择**：
- `dequant_swiglu_quant.cpp`：arch32 架构（910B/910C）
- `dequant_swiglu_quant_apt.cpp`：arch35 架构（950），在 `dequant_swiglu_quant_def.cpp` 的 `config_950` 中通过 `ExtendCfgInfo("opFile.value", "dequant_swiglu_quant_apt")` 指定

本示例实现 910B（arch32），选择 `dequant_swiglu_quant.cpp`。

**原始代码（全量分支）：**

```cpp
// op_kernel/dequant_swiglu_quant.cpp
extern "C" __global__ __aicore__ void dequant_swiglu_quant(
    GM_ADDR xGM, GM_ADDR weightSscaleGM, GM_ADDR activationScaleGM, 
    GM_ADDR biasGM, GM_ADDR quantScaleGM, GM_ADDR quantOffsetGM,
    GM_ADDR groupIndex, GM_ADDR yGM, GM_ADDR scaleGM,
    GM_ADDR workspace, GM_ADDR tiling)
{
    GM_ADDR userspace = GetUserWorkspace(workspace);
    TPipe pipe;
    
    if (TILING_KEY_IS(10000)) {
        GET_TILING_DATA_WITH_STRUCT(SwiGluTilingData, tilingDataIn, tiling);
        const SwiGluTilingData* __restrict__ tilingData = &tilingDataIn;
        DequantSwigluQuant::DequantSwigluQuantStaticBF16<half, float, half, int8_t, 1, 1> op;
        op.Init(xGM, ...);
        op.Process();
    } else if (TILING_KEY_IS(10001)) {
        // ... 另一个分支
    } else if (TILING_KEY_IS(10002)) {
        // ... 另一个分支
    }
    // ... 几十个分支
}
```

**改造后代码（精简分支 + 直接传参）：**

```cpp
// dequant_swiglu_quant.cpp
__global__ __aicore__ void DequantSwigluQuantKernelLaunch_STATIC_FLOAT16_X(
    __gm__ uint8_t* xGM, __gm__ uint8_t* weightSscaleGM,
    __gm__ uint8_t* activationScaleGM, __gm__ uint8_t* biasGM,
    __gm__ uint8_t* quantScaleGM, __gm__ uint8_t* quantOffsetGM,
    __gm__ uint8_t* yGM, __gm__ uint8_t* scaleGM,
    SwiGluTilingData tilingData)  // 直接传 struct，不是 GM_ADDR
{
    AscendC::TPipe pipe;
    DequantSwigluQuant::DequantSwigluQuantStaticBF16<half, float, half, int8_t, 1, 1> op;
    op.Init(xGM, weightSscaleGM, activationScaleGM, biasGM, 
            quantScaleGM, quantOffsetGM, yGM, scaleGM, 
            &tilingData, &pipe);  // 传指针
    op.Process();
}

__global__ __aicore__ void DequantSwigluQuantKernelLaunch_STATIC_FLOAT16_XD(
    __gm__ uint8_t* xGM, __gm__ uint8_t* weightSscaleGM,
    __gm__ uint8_t* activationScaleGM, __gm__ uint8_t* biasGM,
    __gm__ uint8_t* quantScaleGM, __gm__ uint8_t* quantOffsetGM,
    __gm__ uint8_t* yGM, __gm__ uint8_t* scaleGM,
    SwiGluTilingData tilingData)
{
    AscendC::TPipe pipe;
    DequantSwigluQuant::DequantSwigluQuantStaticBF16<half, float, half, int8_t, 1, 0> op;
    op.Init(xGM, weightSscaleGM, activationScaleGM, biasGM,
            quantScaleGM, quantOffsetGM, yGM, scaleGM,
            &tilingData, &pipe);
    op.Process();
}
```

> **TilingKey 精简说明**：
> - 本示例仅支持 float16 输入，对应 `dequant_swiglu_quant_tiling_base.cpp` 中的 `STATIC_FLOAT16_X` 和 `STATIC_FLOAT16_XD`
> - `dequant_swiglu_quant.cpp` 中只保留了这两个 TilingKey 分支，其他分支已移除

### 4.3 Kernel 类内部改造

**原始代码：**

```cpp
// op_kernel/dequant_swiglu_quant_static_base.h
template <typename InType, typename CalcType, typename BiasType, typename OutType, int bufferNum, int quantIsOne>
class DequantSwigluQuantStaticBase {
public:
    __aicore__ inline void Init(...) {
        // 使用 get_xxx() 访问
        rowLen_ = tilingData->get_rowLen();
        colLen_ = tilingData->get_colLen();
        baseRowLen_ = tilingData->get_baseRowLen();
        baseColLen_ = tilingData->get_baseColLen();
    }
};
```

**改造后代码：**

```cpp
// op_kernel/dequant_swiglu_quant_static_base.h
template <typename InType, typename CalcType, typename BiasType, typename OutType, int bufferNum, int quantIsOne>
class DequantSwigluQuantStaticBase {
public:
    __aicore__ inline void Init(..., const SwiGluTilingData* tilingData, TPipe* pipe) {
        pipe_ = pipe;
        // 直接访问成员
        rowLen_ = tilingData->rowLen;
        colLen_ = tilingData->colLen;
        baseRowLen_ = tilingData->baseRowLen;
        baseColLen_ = tilingData->baseColLen;
    }
};
```

## 5. 核心迁移步骤

### 5.1 步骤一：创建目录结构

在 `csrc/` 下创建算子目录和 SoC 子目录：

```bash
mkdir -p csrc/{算子名}/{soc名}
# 例如：csrc/dequant_swiglu_quant/ascend910b
```

### 5.2 步骤二：创建 CMakeLists.txt

在 SoC 目录下创建简洁的 `CMakeLists.txt`：

```cmake
add_sources("--npu-arch=dav-2201")
```

> `dav-2201` 对应 Ascend910B 芯片，其他芯片参考 [NpuArch说明](https://gitcode.com/cann/ops-math/wiki/NpuArch%E8%AF%B4%E6%98%8E%E5%92%8C%E4%BD%BF%E7%94%A8%E6%8C%87%E5%AF%BC.md)

### 5.3 步骤三：迁移 Tiling 代码

参考 **第 3 章 Tiling 侧改造详解**，主要变更：

| 原始 API | 迁移后方式 |
|---------|-----------|
| `context_->GetPlatformInfo()` | `PlatformAscendCManager::GetInstance()` |
| `context_->GetInputShape(idx)` | `inTensors[idx].tShape` |
| `context_->GetAttrs()->GetBool(idx)` | `inAttrs.xxx` |
| `context_->SetTilingKey(key)` | 函数返回值 `tilingKey` |
| `tilingData_.set_xxx(val)` | `tilingData_->xxx = val` |
| `OP_LOGE(context_, ...)` | `std::cout << "ERROR ..." << std::endl` |

### 5.4 步骤四：迁移 Kernel 代码

参考 **第 4 章 Kernel 侧改造详解**，主要变更：

| 原始方式 | 改造后方式 |
|---------|-----------|
| `GET_TILING_DATA_WITH_STRUCT(..., tiling)` | 直接传递 struct 参数 |
| `TilingData->get_xxx()` | `TilingData->xxx` |
| 全量 TilingKey 分支 | 精简到必要分支 |

### 5.5 步骤五：编写统一入口文件

创建 `{算子名}.cpp`，包含四个核心模块：

```cpp
#include <ATen/Operators.h>
#include <torch/all.h>
#include <torch/library.h>
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"
#include "kernel_operator.h"
#include "platform/platform_ascendc.h"

namespace ascend_ops {
namespace DequantSwigluQuantNs {

// ==================== 1. Schema 注册 ====================
TORCH_LIBRARY_FRAGMENT(EXTENSION_MODULE_NAME, m)
{
    m.def("dequant_swiglu_quant(Tensor x, *, Tensor? weight_scale=None, ...) -> (Tensor, Tensor)");
}

// ==================== 2. Meta 函数实现 ====================
std::tuple<torch::Tensor, torch::Tensor> dequant_swiglu_quant_meta(
    const torch::Tensor x, ...)
{
    // 实现 InferShape + InferDtype
    torch::Tensor yOutTensor = torch::empty(yShape, 
        torch::dtype(yDtype).device(x.device()).layout(x.layout()));
    return std::make_tuple(yOutTensor, scaleOutTensor);
}

// 注册 Meta 实现
TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, Meta, m)
{
    m.impl("dequant_swiglu_quant", &dequant_swiglu_quant_meta);
}

// ==================== 3. Kernel 实现 ====================
__global__ __aicore__ void DequantSwigluQuantKernelLaunch_STATIC_FLOAT16_X(
    __gm__ uint8_t* xGM, __gm__ uint8_t* weightSscaleGM, ..., SwiGluTilingData tilingData)
{
    AscendC::TPipe pipe;
    DequantSwigluQuant::DequantSwigluQuantStaticBF16<half, float, half, int8_t, 1, 1> op;
    op.Init(xGM, weightSscaleGM, ..., &tilingData, &pipe);
    op.Process();
}

// ==================== 4. NPU 调用实现 ====================
std::tuple<torch::Tensor, torch::Tensor> dequant_swiglu_quant_npu(
    const torch::Tensor x, ...)
{
    // 4.1 参数校验
    checkTensorOnNPU(x, "x", false);
    
    // 4.2 类型匹配
    const auto& SUPPORTED_COMBOS = getSupportedCombos();
    int matched_index = TypeComboManager::findMatchingCombo(SUPPORTED_COMBOS, x, ...);
    TORCH_CHECK(matched_index != -1, "no match dtype combo");
    
    // 4.3 调用 Meta 函数获取输出 Tensor
    auto [yOutTensor, scaleOutTensor] = dequant_swiglu_quant_meta(x, ...);
    
    // 4.4 组装 Tiling 参数并执行 Tiling
    SwiGluTilingData tilingData;
    DequantSwigluQuantTiling opTiling(&tilingData);
    uint64_t tilingKey = 0, workspaceSize = 0, blockDim = 0;
    opTiling.DoTiling(inTensors, inAttrs, outTensors, tilingKey, workspaceSize, blockDim);
    
    // 4.5 分配 Workspace
    void* workspacePtr = nullptr;
    if (workspaceSize > 0) {
        aclrtMalloc(&workspacePtr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    }
    
    // 4.6 获取 Stream 和设备指针
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    auto x_ptr = get_first_tensor_address<torch::Tensor>(matched_combo.x, x, false);
    // ...
    
    // 4.7 使用 OpCommand 封装 Kernel Launch
    auto acl_call = [=]() mutable -> int {
        if (tilingKey == STATIC_FLOAT16_X) {
            DequantSwigluQuantKernelLaunch_STATIC_FLOAT16_X<<<blockDim, nullptr, stream>>>(
                (uint8_t*)x_ptr, (uint8_t*)weight_scale_ptr, ..., tilingData);
        } else if (tilingKey == STATIC_FLOAT16_XD) {
            DequantSwigluQuantKernelLaunch_STATIC_FLOAT16_XD<<<blockDim, nullptr, stream>>>(...);
        } else {
            TORCH_CHECK(false, "unsupported tilingKey: %lu\n", tilingKey);
        }
        return 0;
    };
    
    at_npu::native::OpCommand::RunOpApiV2("DSQ", acl_call);
    
    // 4.8 释放 Workspace
    if (workspaceSize > 0) {
        aclrtFree(workspacePtr);
    }
    
    return std::make_tuple(yOutTensor, scaleOutTensor);
}

// 注册 NPU 实现
TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, PrivateUse1, m)
{
    m.impl("dequant_swiglu_quant", dequant_swiglu_quant_npu);
}

} // namespace DequantSwigluQuantNs
} // namespace ascend_ops
```

## 6. 关键差异详解

### 6.1 Schema 定义

**分离模式（op_host/{算子名}_def.cpp）：**
```cpp
// 使用 GE 框架的算子定义宏
IMPL_OP(dequant_swiglu_quant)
    .Input("x", "required")
    .Input("weight_scale", "optional")
    // ...
    .Output("y", "required")
    .Attr("activate_left", Bool, false)
    // ...
```

**torch.library 框架：**
```cpp
TORCH_LIBRARY_FRAGMENT(EXTENSION_MODULE_NAME, m)
{
    m.def("dequant_swiglu_quant(Tensor x, *, Tensor? weight_scale=None, "
          "Tensor? activation_scale=None, Tensor? bias=None, Tensor? quant_scale=None, "
          "Tensor? quant_offset=None, Tensor? group_index=None, bool activate_left=False, "
          "int quant_mode=0, int? dst_type=None, ...) -> (Tensor, Tensor)");
}
```

> **要点**：
> - 使用 PyTorch Schema 语法
> - `Tensor?` 表示可选 Tensor
> - `*` 后面是关键字参数
> - 返回值用 `-> (Tensor, Tensor)` 表示多输出

### 6.2 Meta 函数

**分离模式**：在 `op_host/{算子名}_infershape.cpp` 中实现

**torch.library 框架**：在统一入口文件中实现 Meta 函数

```cpp
std::tuple<torch::Tensor, torch::Tensor> dequant_swiglu_quant_meta(
    const torch::Tensor x, const c10::optional<torch::Tensor> weight_scale, ...)
{
    // Shape 推导
    std::vector<int64_t> xShape = x.sizes().vec();
    std::vector<int64_t> yShape(xShape);
    yShape[selectDim] = xShape[selectDim] / 2;
    
    // Dtype 推导
    const c10::ScalarType yDtype = c10::ScalarType::Char;
    const c10::ScalarType scaleDtype = c10::ScalarType::Float;
    
    // 创建输出 Tensor（仅分配空间，不初始化）
    torch::Tensor yOutTensor = torch::empty(yShape,
        torch::dtype(yDtype).device(x.device()).layout(x.layout()));
    torch::Tensor scaleOutTensor = torch::empty(scaleShape,
        torch::dtype(scaleDtype).device(x.device()).layout(x.layout()));
    
    return std::make_tuple(yOutTensor, scaleOutTensor);
}

TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, Meta, m)
{
    m.impl("dequant_swiglu_quant", &dequant_swiglu_quant_meta);
}
```

> **要点**：
> - Meta 函数用于推导输出 Shape 和 Dtype
> - 使用 `torch::empty()` 创建未初始化的输出 Tensor
> - 输出 Tensor 需要与输入保持相同的 device 和 layout
> - 注册到 `Meta` 设备

### 6.3 NPU 实现与 OpCommand

**torch.library 框架**：使用 `OpCommand::RunOpApi` 或 `RunOpApiV2` 封装

```cpp
auto acl_call = [=]() mutable -> int {
    if (tilingKey == STATIC_FLOAT16_X) {
        DequantSwigluQuantKernelLaunch_STATIC_FLOAT16_X<<<blockDim, nullptr, stream>>>(
            (uint8_t*)x_ptr, ..., tilingData);
    }
    return 0;
};

// 使用 RunOpApiV2（推荐，支持异步）
at_npu::native::OpCommand::RunOpApiV2("DSQ", acl_call);

// 或使用 RunOpApi（同步）
at_npu::native::OpCommand::RunOpApi("DSQ", acl_call);
```

> **要点**：
> - 必须使用 `OpCommand::RunOpApi` 或 `RunOpApiV2` 封装
> - 保证时序与 TorchNPU 调用 aclnn 接口一致
> - `RunOpApiV2` 支持异步执行，推荐使用
> - Lambda 捕获使用 `[=] mutable`，因为可能修改 workspace 指针

### 6.4 注册机制

**torch.library 框架：**
```cpp
// 1. Schema 注册
TORCH_LIBRARY_FRAGMENT(EXTENSION_MODULE_NAME, m)
{
    m.def("dequant_swiglu_quant(...)");
}

// 2. Meta 实现（支持 torch.compile 等）
TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, Meta, m)
{
    m.impl("dequant_swiglu_quant", &dequant_swiglu_quant_meta);
}

// 3. NPU 实现（PrivateUse1 表示 NPU 设备）
TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, PrivateUse1, m)
{
    m.impl("dequant_swiglu_quant", dequant_swiglu_quant_npu);
}
```

> **要点**：
> - `EXTENSION_MODULE_NAME` 是项目级宏，定义库名称
> - `TORCH_LIBRARY_FRAGMENT` 允许多文件注册同一库
> - `Meta` 设备用于图模式优化
> - `PrivateUse1` 是 PyTorch 为自定义设备预留的 dispatch key

## 7. 调用方式

### 7.1 Python 调用

```python
import torch
import torch_npu
import ascend_ops

# 准备数据
x = torch.randn(2, 4096, dtype=torch.float16, device="npu:0")
weight_scale = torch.ones(8192, dtype=torch.float32, device="npu:0")

# 调用算子（使用 torch.ops 语法）
y, scale = torch.ops.ascend_ops.dequant_swiglu_quant(
    x=x,
    weight_scale=weight_scale,
    activation_scale=None,
    bias=None,
    quant_scale=quant_scale,
    quant_offset=quant_offset,
    activate_left=False,
    quant_mode=0,  # 0=static, 1=dynamic
)

print(f"Output y shape: {y.shape}, dtype: {y.dtype}")
print(f"Output scale shape: {scale.shape}, dtype: {scale.dtype}")
```

### 7.2 属性参数映射

| 分离模式属性 | torch.library 参数 | 说明 |
|-------------|-------------------|------|
| `quant_mode="static"` | `quant_mode=0` | 使用整数枚举 |
| `round_mode="rint"` | `round_mode=0` | 0=rint, 1=round, 2=floor, 3=ceil, 4=trunc |
| `dst_type=2` | `dst_type=2` | 保持不变 |

## 8. 构建与安装

### 8.1 构建命令

```bash
# 安装依赖
pip install -r requirements.txt

# 构建 Wheel 包
python3 -m build --wheel -n

# 安装
pip install dist/*.whl --force-reinstall --no-deps

# 清理（再次构建前）
python setup.py clean
```

### 8.2 项目级 CMakeLists.txt

新框架使用统一的构建系统，每个算子只需在 SoC 目录下添加一行：

```cmake
# csrc/dequant_swiglu_quant/ascend910b/CMakeLists.txt
add_sources("--npu-arch=dav-2201")
```

## 9. 迁移清单

### 9.1 必须改造项

| 序号 | 改造项 | 说明 |
|-----|-------|------|
| 1 | 目录结构 | 迁移到 `csrc/{算子名}/{soc}/` |
| 2 | CMakeLists.txt | 改为一行 `add_sources("--npu-arch=xxx")` |
| 3 | Schema 定义 | 使用 `TORCH_LIBRARY_FRAGMENT` + `m.def()` |
| 4 | Meta 函数 | 实现 InferShape + InferDtype，注册到 `Meta` |
| 5 | NPU 实现 | 使用 `OpCommand::RunOpApiV2` 封装 kernel launch |
| 6 | NPU 注册 | 注册到 `TORCH_LIBRARY_IMPL(..., PrivateUse1, m)` |
| 7 | 属性参数 | 字符串枚举改为整数枚举 |
| 8 | Tiling 类构造函数 | 移除 `gert::TilingContext*`，改为接收自定义 struct |
| 9 | Tiling 入口函数 | `DoTiling()` 改为接收 `vector<DsqTensorDescTiling>` + `DsqAttrTiling` |
| 10 | 平台信息获取 | 使用 `PlatformAscendCManager::GetInstance()` |
| 11 | Shape/Attr 访问 | 从 struct 直接读取，不用 `context_->GetInputShape()` |
| 12 | 日志输出 | `OP_LOGE`/`OP_LOGI` 改为 `std::cout` |
| 13 | TilingData 定义 | 宏定义改为标准 C++ struct |
| 14 | TilingData 赋值 | `set_xxx()` 改为直接赋值 `xxx =` |
| 15 | TilingData 访问 | `get_xxx()` 改为直接访问 `xxx` |
| 16 | TilingKey 返回 | `context_->SetTilingKey()` 改为函数返回值 |
| 17 | BlockDim 返回 | `context_->SetBlockDim()` 改为函数返回值 |
| 18 | Workspace 返回 | `context_->GetWorkspaceSizes()` 改为函数返回值 |
| 19 | Kernel 入口 | 移除 `extern "C"` 和 `GM_ADDR tiling`，直接传 struct |
| 20 | Kernel Launch | 使用 `<<<blockDim, nullptr, stream>>>` 语法 |

### 9.2 可复用项

| 序号 | 复用项 | 说明 |
|-----|-------|------|
| 1 | Tiling 类 | 改造后的 Tiling 类可直接复用 |
| 2 | TilingData struct | 直接复用 |
| 3 | Kernel 类 | 基本不变，只需改 TilingData 访问方式 |
| 4 | 类型校验工具 | TypeCombo、checkTensorOnNPU 等可直接复用 |

## 10. 注意事项

### 10.1 TilingKey 选择

新框架建议**精简 TilingKey 分支**，仅保留实际网络场景所需分支，以减少编译时间和二进制大小，简化代码维护，提高运行效率。

### 10.2 数据类型映射

需建立 PyTorch `c10::ScalarType` 到自定义 `DsqDataType` 的映射。

> **说明**：以下映射表仅包含本算子（dequant_swiglu_quant）所有输入、输出、属性实际使用到的数据类型。其他算子需根据自身需求补充完整映射。

```cpp
const std::map<c10::ScalarType, DsqDataType> scalarToDsqDataType = {
    {c10::ScalarType::Float, DT_FLOAT},
    {c10::ScalarType::Half, DT_FLOAT16},
    {c10::ScalarType::BFloat16, DT_BF16},
    {c10::ScalarType::Int, DT_INT32},
    {c10::ScalarType::Char, DT_INT8},
    {c10::ScalarType::Long, DT_INT64},
};
```

### 10.3 NPU 架构配置

CMakeLists.txt 中需根据部署硬件配置 `--npu-arch` 参数。本示例使用 `dav-2201`（Ascend 910B2）：

```cmake
add_sources("--npu-arch=dav-2201")
```

> **注意**：不同 NPU 架构对应不同参数，请根据实际硬件配置。

### 10.4 命名空间

建议每个算子使用独立的命名空间，防止全局变量污染：

```cpp
namespace ascend_ops {        // 项目级命名空间
namespace DequantSwigluQuantNs {  // 算子级命名空间
    // 算子实现
}
}
```

### 10.5 Schema 参数顺序

- 必选参数在前，可选参数在后
- 使用 `*` 分隔位置参数和关键字参数
- 可选 Tensor 使用 `Tensor?`，默认值为 `None`

### 10.6 Meta 函数的重要性

Meta 函数是 PyTorch 图模式的基础，必须正确实现：
- 支持 `torch.compile` 编译优化
- 支持 AutoGrad 自动微分
- 支持 AclGraph 图捕获

### 10.7 调试建议

1. 使用 `std::cout` 输出 Tiling 中间结果
2. 在 Python 测试中添加 CPU golden reference 对比
3. 使用 `TORCH_CHECK` 进行参数校验

## 11. 完整示例目录

```
fast_kernel_launch_example/
├── csrc/
│   └── dequant_swiglu_quant/
│       └── ascend910b/
│           ├── CMakeLists.txt
│           ├── dequant_swiglu_quant.cpp      # 统一入口
│           ├── dequant_swiglu_quant.h        # 工具函数
│           ├── dequant_swiglu_quant_tiling.h # Tiling 类
│           └── op_kernel/
│               ├── dequant_swiglu_quant_tilingdata.h
│               ├── dequant_swiglu_quant_static_base.h
│               └── dequant_swiglu_quant_static_bf16.h
├── tests/
│   └── dequant_swiglu_quant/
│       └── test_dequant_swiglu_quant.py
├── setup.py
├── pyproject.toml
└── requirements.txt
```

## 12. 总结

从分离架构迁移到 torch.library 框架的核心要点：

1. **目录结构**：迁移到 `csrc/{算子名}/{soc}/` 目录
2. **注册机制**：使用 `TORCH_LIBRARY_FRAGMENT` + `TORCH_LIBRARY_IMPL` 替代 pybind11
3. **Meta 函数**：新增 InferShape + InferDtype 实现，支持图模式优化
4. **Tiling 侧**：移除 GE context 依赖，改用自定义 struct 传参
5. **Kernel 侧**：基本不变，精简 TilingKey 分支，直接传递 TilingData struct
6. **Kernel 封装**：使用 `OpCommand::RunOpApiV2` 包装 kernel launch
7. **调用方式**：使用 `torch.ops.{lib_name}.{op_name}` 语法

**优势**：
- 单一文件完成算子开发
- 支持 PyTorch 生态特性（compile、autograd、graph）
- 统一的构建系统，简化部署

**适用场景**：推理框架直接集成、快速原型验证、特定场景优化
