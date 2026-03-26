# Ascend C 算子从分离架构迁移到 torch.library 框架指南

## 1. 概述

本文档介绍将 Ascend C 算子从传统 **Host/Device 分离模式** 迁移到 **<<<>>>直调** 的方法，以 dequant_swiglu_quant 算子为例（910B 平台，非group场景 + 静态量化 + float16输入）。

### 1.1 迁移前后对比

| 维度 | 分离模式（原始） | torch.library 框架（迁移后） |
|------|------------------|------------------------------|
| 代码组织 | `op_host/` + `op_kernel/` 分离 | 单一 `.cpp` 文件 |
| 注册机制 | aclnn API | `TORCH_LIBRARY_FRAGMENT` + `TORCH_LIBRARY_IMPL` |
| Shape 推导 | `{算子名}_infershape.cpp` | Meta 函数 |
| Kernel 启动 | 框架自动调度 | `<<<blockDim, nullptr, stream>>>` |
| 调用入口 | `aclnnXxx` | `torch.ops.{lib_name}.{op_name}` |

### 1.2 目录结构

**原始分离模式：**
```
quant/dequant_swiglu_quant/
├── op_host/         # Host 侧（算子定义、Shape推导、Tiling）
├── op_kernel/       # Kernel 侧
└── op_graph/        # 算子原型
```

**torch.library 框架：**
```
csrc/dequant_swiglu_quant/ascend910b/
├── CMakeLists.txt                    # 仅一行：add_sources("--npu-arch=dav-2201")
├── dequant_swiglu_quant.cpp          # 统一入口（Schema + Meta + Kernel + NPU实现）
├── dequant_swiglu_quant.h            # PyTorch 工具函数
├── dequant_swiglu_quant_tiling.h     # Tiling 类（GE-free 版本）
└── op_kernel/                        # Kernel 侧（基本不变）
    ├── dequant_swiglu_quant_tilingdata.h
    ├── dequant_swiglu_quant_static_base.h
    └── dequant_swiglu_quant_static_bf16.h
```

## 2. Tiling 侧改造

### 2.1 核心：去掉 GE Context 依赖

**改造思路**：用自定义 struct 封装输入、属性、输出，替代 `gert::TilingContext`。

**原始代码：**
```cpp
class DequantSwigluQuantTiling : public TilingBaseClass {
public:
    explicit DequantSwigluQuantTiling(gert::TilingContext* ctx) : TilingBaseClass(ctx) {}
    
    ge::graphStatus GetShapeAttrsInfoInner() {
        auto shapeX = context_->GetInputShape(0);      // 从 GE context 获取
        auto* attrs = context_->GetAttrs();
        auto xPtr = context_->GetInputDesc(X_INDEX);
    }
};
```

**改造后代码：**
```cpp
struct DsqTensorDescTiling {
    std::vector<int64_t> tShape;
    DsqDataType tDataType = DT_MAX;
    bool tIsNull = false;
};

struct DsqAttrTiling {
    bool activate_left = false;
    std::string quant_mode = "static";
    // ...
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
        uint64_t& tilingKey, uint64_t& workspaceSize, uint64_t& blockDim
    );
    
    bool GetShapeAttrsInfoInner(...) {
        xInputDataType_ = inTensors[0].tDataType;  // 直接从 struct 读取
        if (SetTotalShape(inTensors[0].tShape) == false) return false;
    }
};
```

### 2.2 API 改造对照表

| 原始 API | 改造后方式 |
|---------|-----------|
| `context_->GetPlatformInfo()` | `PlatformAscendCManager::GetInstance()` |
| `context_->GetInputShape(idx)` | `inTensors[idx].tShape` |
| `context_->GetAttrs()->GetBool(idx)` | `inAttrs.xxx` |
| `context_->SetTilingKey(key)` | 函数返回值 `tilingKey` |
| `context_->SetBlockDim(dim)` | 函数返回值 `blockDim` |
| `tilingData_.set_xxx(val)` | `tilingData_->xxx = val` |
| `OP_LOGE(context_, ...)` | `std::cout << "ERROR ..." << std::endl` |

### 2.3 TilingData 结构改造

**原始（宏定义）：**
```cpp
BEGIN_TILING_DATA_DEF(SwiGluTilingData)
TILING_DATA_FIELD_DEF(int64_t, rowLen);
TILING_DATA_FIELD_DEF(int64_t, colLen);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(DequantSwigluQuant_10000, SwiGluTilingData)
```

**改造后（标准 struct）：**
```cpp
struct SwiGluTilingData {
    int64_t rowLen = 0;
    int64_t colLen = 0;
    int64_t baseRowLen = 0;
    int64_t baseColLen = 0;
    // ...
};
// 无需 REGISTER_TILING_DATA_CLASS 宏
```

## 3. Kernel 侧改造

### 3.1 基本原则

**Kernel 代码尽量保持不变**，仅需：
1. TilingData 访问：`tl_->get_xxx()` → `tl_->xxx`
2. 移除 `GET_TILING_DATA_WITH_STRUCT` 宏，直接传递 struct
3. 精简 TilingKey 分支，仅保留必要场景

### 3.2 Kernel 入口改造

**原始代码（全量分支）：**
```cpp
extern "C" __global__ __aicore__ void dequant_swiglu_quant(
    GM_ADDR xGM, ..., GM_ADDR tiling)
{
    if (TILING_KEY_IS(10000)) {
        GET_TILING_DATA_WITH_STRUCT(SwiGluTilingData, tilingDataIn, tiling);
        const SwiGluTilingData* tilingData = &tilingDataIn;
        // ...
    } else if (TILING_KEY_IS(10001)) {
        // ... 几十个分支
    }
}
```

**改造后代码（精简分支 + 直接传参）：**
```cpp
__global__ __aicore__ void DequantSwigluQuantKernelLaunch_STATIC_FLOAT16_X(
    __gm__ uint8_t* xGM, __gm__ uint8_t* weightSscaleGM, ...,
    SwiGluTilingData tilingData)  // 直接传 struct
{
    AscendC::TPipe pipe;
    DequantSwigluQuant::DequantSwigluQuantStaticBF16<half, float, half, int8_t, 1, 1> op;
    op.Init(xGM, ..., &tilingData, &pipe);
    op.Process();
}
```

### 3.3 Kernel 类内部改造

**原始：**
```cpp
rowLen_ = tilingData->get_rowLen();  // 使用 get_xxx()
```

**改造后：**
```cpp
rowLen_ = tilingData->rowLen;  // 直接访问成员
```

## 4. 统一入口文件结构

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

// ==================== 2. Meta 函数（InferShape + InferDtype） ====================
std::tuple<torch::Tensor, torch::Tensor> dequant_swiglu_quant_meta(const torch::Tensor x, ...)
{
    torch::Tensor yOutTensor = torch::empty(yShape, 
        torch::dtype(yDtype).device(x.device()).layout(x.layout()));
    return std::make_tuple(yOutTensor, scaleOutTensor);
}

TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, Meta, m)
{
    m.impl("dequant_swiglu_quant", &dequant_swiglu_quant_meta);
}

// ==================== 3. Kernel 实现 ====================
__global__ __aicore__ void DequantSwigluQuantKernelLaunch_STATIC_FLOAT16_X(
    __gm__ uint8_t* xGM, ..., SwiGluTilingData tilingData)
{
    AscendC::TPipe pipe;
    DequantSwigluQuant::DequantSwigluQuantStaticBF16<half, float, half, int8_t, 1, 1> op;
    op.Init(xGM, ..., &tilingData, &pipe);
    op.Process();
}

// ==================== 4. NPU 调用实现 ====================
std::tuple<torch::Tensor, torch::Tensor> dequant_swiglu_quant_npu(const torch::Tensor x, ...)
{
    // 4.1 参数校验
    checkTensorOnNPU(x, "x", false);
    
    // 4.2 类型匹配
    int matched_index = TypeComboManager::findMatchingCombo(SUPPORTED_COMBOS, x, ...);
    TORCH_CHECK(matched_index != -1, "no match dtype combo");
    
    // 4.3 调用 Meta 函数获取输出 Tensor
    auto [yOutTensor, scaleOutTensor] = dequant_swiglu_quant_meta(x, ...);
    
    // 4.4 执行 Tiling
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
    
    // 4.7 使用 OpCommand 封装 Kernel Launch（必须！）
    auto acl_call = [=]() mutable -> int {
        if (tilingKey == STATIC_FLOAT16_X) {
            DequantSwigluQuantKernelLaunch_STATIC_FLOAT16_X<<<blockDim, nullptr, stream>>>(
                (uint8_t*)x_ptr, ..., tilingData);
        } else if (tilingKey == STATIC_FLOAT16_XD) {
            DequantSwigluQuantKernelLaunch_STATIC_FLOAT16_XD<<<blockDim, nullptr, stream>>>(...);
        } else {
            TORCH_CHECK(false, "unsupported tilingKey: %lu\n", tilingKey);
        }
        return 0;
    };
    
    at_npu::native::OpCommand::RunOpApiV2("DSQ", acl_call);  // 推荐 RunOpApiV2
    
    // 4.8 释放 Workspace
    if (workspaceSize > 0) { aclrtFree(workspacePtr); }
    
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

## 5. 关键要点

### 5.1 Schema 语法

```cpp
m.def("dequant_swiglu_quant(Tensor x, *, Tensor? weight_scale=None, "
      "bool activate_left=False, int quant_mode=0) -> (Tensor, Tensor)");
```

- `Tensor?` 表示可选 Tensor
- `*` 后面是关键字参数
- `-> (Tensor, Tensor)` 表示多输出

### 5.2 Meta 函数

用于推导输出 Shape 和 Dtype，支持 `torch.compile`、AutoGrad、AclGraph：

```cpp
std::tuple<torch::Tensor, torch::Tensor> dequant_swiglu_quant_meta(...) {
    torch::Tensor yOutTensor = torch::empty(yShape,
        torch::dtype(yDtype).device(x.device()).layout(x.layout()));
    return std::make_tuple(yOutTensor, scaleOutTensor);
}
```

### 5.3 OpCommand 封装（必须）

```cpp
auto acl_call = [=]() mutable -> int {
    Kernel<<<blockDim, nullptr, stream>>>(...);
    return 0;
};
at_npu::native::OpCommand::RunOpApiV2("OP_NAME", acl_call);  // 推荐异步
```

### 5.4 注册机制

```cpp
TORCH_LIBRARY_FRAGMENT(EXTENSION_MODULE_NAME, m) { m.def("op_name(...)"); }
TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, Meta, m) { m.impl("op_name", &meta_func); }
TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, PrivateUse1, m) { m.impl("op_name", npu_func); }
```

- `Meta`：图模式优化
- `PrivateUse1`：NPU 设备

## 6. 调用与构建

### 6.1 Python 调用

```python
import torch
import torch_npu
import ascend_ops

x = torch.randn(2, 4096, dtype=torch.float16, device="npu:0")
y, scale = torch.ops.ascend_ops.dequant_swiglu_quant(
    x=x, weight_scale=weight_scale, quant_mode=0  # 0=static, 1=dynamic
)
```

### 6.2 构建命令

```bash
pip install -r requirements.txt
python3 -m build --wheel -n
pip install dist/*.whl --force-reinstall --no-deps
```

### 6.3 CMakeLists.txt

每个算子只需一行：
```cmake
add_sources("--npu-arch=dav-2201")  # Ascend910B
```

## 7. 迁移清单

| 改造项 | 说明 |
|-------|------|
| 目录结构 | 迁移到 `csrc/{算子名}/{soc}/` |
| CMakeLists.txt | 改为一行 `add_sources("--npu-arch=xxx")` |
| Schema 定义 | 使用 `TORCH_LIBRARY_FRAGMENT` + `m.def()` |
| Meta 函数 | 实现 InferShape + InferDtype，注册到 `Meta` |
| NPU 实现 | 使用 `OpCommand::RunOpApiV2` 封装 |
| NPU 注册 | 注册到 `PrivateUse1` |
| Tiling 类 | 移除 `gert::TilingContext*`，改用自定义 struct |
| TilingData | 宏定义改为标准 struct，`get_xxx()` → `xxx` |
| Kernel 入口 | 移除 `extern "C"` 和 `GM_ADDR tiling`，直接传 struct |
| Kernel Launch | 使用 `<<<blockDim, nullptr, stream>>>` 语法 |

**可复用**：Tiling 类、TilingData struct、Kernel 类、类型校验工具

## 8. 注意事项

1. **TilingKey 精简**：仅保留实际场景所需分支
2. **数据类型映射**：建立 `c10::ScalarType` 到自定义类型的映射
3. **命名空间**：每个算子使用独立命名空间，防止污染
4. **Meta 函数**：必须正确实现，支持图模式优化

## 9. 总结

| 步骤 | 内容 |
|-----|------|
| 1 | 创建目录 `csrc/{算子名}/{soc}/` 和 `CMakeLists.txt` |
| 2 | 改造 Tiling：移除 GE context，用 struct 传参 |
| 3 | 改造 Kernel：精简分支，直接传 TilingData struct |
| 4 | 编写统一入口：Schema + Meta + Kernel + NPU实现 |
| 5 | 使用 `OpCommand::RunOpApiV2` 封装 kernel launch |

**优势**：单一文件、支持 PyTorch 生态（compile、autograd、graph）、统一构建
