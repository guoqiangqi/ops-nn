# Ascend C 算子 Host/Device 混编改造指南

## 1. 概述

本文档介绍将 Ascend C 算子从传统 **Host/Device 分离模式** 改造为 **Host/Device 混编模式** 的方法，实现 aclnn 到 `<<<>>>` 直接调用的转换，使算子通过 pybind11 被 PyTorch 直接调用。

本文档以dequant_swiglu_quant算子为例，基于910B平台进行改造，选取 非group场景 + 静态量化 + float16输入 场景。以下tilingkey的选取基于该前提条件进行。

### 1.1 适用场景

- 推理框架直接调用算子，无需 GE（Graph Engine）图模式
- 简化部署流程，避免 CANN 算子包的构建安装
- 精简 TilingKey，仅保留特定网络场景所需分支

### 1.2 改造前后对比

| 维度 | 分离模式（原始） | 混编模式（改造后） |
|------|------------------|-------------------|
| 代码组织 | `op_host/` + `op_kernel/` 分离 | 单一 `.cpp` 文件统一编译 |
| Host 入口 | `gert::TilingContext*` GE 上下文 | 自定义 struct 直接传参 |
| 日志系统 | `OP_LOGE`/`OP_LOGI` 宏 | `std::cout` |
| TilingData | 宏定义 `BEGIN_TILING_DATA_DEF` | 标准 C++ struct |
| Kernel 启动 | 框架自动调度 | `<<<blockDim, nullptr, stream>>>` |
| Python 绑定 | aclnn API | pybind11 直接绑定 |
| TilingKey | 全量支持 | 仅保留必要分支 |

## 2. 目录结构对比

### 2.1 原始分离模式目录

```
quant/dequant_swiglu_quant/
├── CMakeLists.txt
├── README.md
├── docs/                                    # 算子文档
│   ├── aclnnDequantSwigluQuant.md
│   └── aclnnDequantSwigluQuantV2.md
├── examples/                                # 调用示例
│   ├── test_aclnn_dequant_swiglu_quant.cpp
│   └── test_aclnn_dequant_swiglu_quant_v2.cpp
├── op_graph/                                # 算子原型定义
│   ├── CMakeLists.txt
│   └── dequant_swiglu_quant_proto.h
├── op_host/                                 # Host 侧代码
│   ├── CMakeLists.txt
│   ├── dequant_swiglu_quant_def.cpp         # 算子定义（输入/输出/属性）
│   ├── dequant_swiglu_quant_infershape.cpp  # Shape 推导
│   ├── dequant_swiglu_quant_tiling.h        # Tiling 类定义 + TilingData 宏定义
│   ├── dequant_swiglu_quant_tiling.cpp      # Tiling 实现（group 场景，arch32）
│   ├── dequant_swiglu_quant_tiling_base.cpp # Tiling 实现（非 group 场景，arch32）
│   ├── dequant_swiglu_quant_tiling_arch35.cpp # Tiling 实现（arch35）
│   ├── swi_glu_tiling.h                     # 公共 Tiling 头文件
│   ├── swi_glu_grad_tiling_regbase.h
│   ├── swi_glu_grad_regbase_tiling.h
│   └── config/                              # 各 SoC 配置文件
│       ├── ascend910_93/
│       ├── ascend910b/                      # 910B 配置
│       │   ├── dequant_swiglu_quant_binary.json
│       │   └── dequant_swiglu_quant_simplified_key.ini
│       ├── ascend950/
│       ├── kirin9030/
│       └── kirinx90/
├── op_kernel/                               # Kernel 侧代码
│   ├── CMakeLists.txt
│   ├── dequant_swiglu_quant.cpp             # Kernel 入口（arch32，910B/910C）
│   ├── dequant_swiglu_quant_apt.cpp         # Kernel 入口（arch35，950）
│   ├── dequant_swiglu_quant.h               # Kernel 类定义
│   ├── dequant_swiglu_quant_cut_group.h
│   ├── dequant_swiglu_quant_static_base.hpp
│   ├── dequant_swiglu_quant_static_bf16.hpp
│   ├── dequant_swiglu_quant_static_bias_int32.hpp
│   ├── dequant_swiglu_quant_dynamic_base.hpp
│   ├── dequant_swiglu_quant_dynamic_bf16.hpp
│   ├── dequant_swiglu_quant_dynamic_bias_float.hpp
│   ├── dequant_swiglu_quant_dynamic_bias_int32.hpp
│   ├── dequant_swiglu_quant_dynamic_performance.hpp
│   └── arch35/                              # arch35 专用实现
│       ├── dequant_swiglu_quant.h
│       ├── dequant_swiglu_quant_common.h
│       ├── dequant_swiglu_quant_static.h
│       ├── dequant_swiglu_quant_static_not_full.h
│       ├── dequant_swiglu_quant_dynamic_not_full.h
│       ├── dequant_swiglu_quant_dynamic_not_full_vf.h
│       └── dequant_swiglu_quant_nlast.h
└── tests/                                   # 单元测试
    ├── CMakeLists.txt
    └── ut/
        ├── op_host/
        │   ├── test_dequant_swiglu_quant.cpp
        │   ├── test_dequant_swiglu_quant_tiling.cpp
        │   ├── test_dequant_swiglu_quant_tiling.h
        │   ├── test_dequant_swiglu_quant_infershape.cpp
        │   └── test_dequant_swiglu_infershape.cpp
        └── op_kernel/
            ├── test_dequant_swiglu_quant.cpp
            ├── dequant_swiglu_quant_tiling_def.h
            └── data_utils.h
```

> **Tiling 类选择机制**：所有 Tiling 类继承自 `TilingBaseClass`，通过 `REGISTER_TILING_TEMPLATE` 注册，数字越小优先级越高。运行时按优先级依次调用 `IsCapable()` 判断是否选用该类。
>
> **Tiling 实现文件说明**：
> - `dequant_swiglu_quant_tiling_arch35.cpp`：arch35 架构（950），优先级最高
> - `dequant_swiglu_quant_tiling.cpp`：group 场景（arch32）
> - `dequant_swiglu_quant_tiling_base.cpp`：非 group 场景（arch32），910B/910C 使用
>
> **架构说明**：910B/910C 属于 arch32 架构；950 属于 arch35 架构，代码通过 `IsRegbaseSocVersion` 判断架构类型。

### 2.2 混编模式目录

```
examples/dequant_swiglu_quant/
├── dequant_swiglu_quant_torch.cpp         # 统一入口（pybind11 + host + kernel launch）
├── dequant_swiglu_quant_tiling.h          # Tiling 类（GE-free 版本）
├── dequant_swiglu_quant_torch.h           # PyTorch 工具函数
├── op_kernel/
│   ├── dequant_swiglu_quant_tilingdata.h  # TilingData struct（标准 C++）
│   ├── dequant_swiglu_quant_static_base.h # Kernel 基类（基本不变）
│   └── dequant_swiglu_quant_static_bf16.h # Kernel 特化（基本不变）
├── CMakeLists.txt
└── dequant_swiglu_quant_test.py           # Python 测试
```

## 3. Tiling 侧改造详解

### 3.1 去掉 GE Context 依赖

**改造思路**：原始算子的输入、属性、输出都通过 GE 提供的 `gert::TilingContext` 获取。混编模式下直接对接 pybind11，需要自定义 struct 封装输入、属性、输出，传递给 Tiling 类。参数组装顺序应参考 `{算子名}_def.cpp`，保持一致。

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

---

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
// dequant_swiglu_quant_torch.cpp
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
> - `dequant_swiglu_quant_torch.cpp` 中只保留了这两个 TilingKey 分支，其他分支已移除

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

---

## 5. Host/Device 混编入口

### 5.1 统一入口文件结构

混编模式的 `.cpp` 文件包含三部分：

```cpp
// dequant_swiglu_quant_torch.cpp

// ============== Part 1: 头文件和类型定义 ==============
#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include "dequant_swiglu_quant_tiling.h"
#include "kernel_operator.h"
#include "op_kernel/dequant_swiglu_quant_static_bf16.h"
#include "dequant_swiglu_quant_torch.h"

// ============== Part 2: Kernel Launch Wrapper ==============
__global__ __aicore__ void DequantSwigluQuantKernelLaunch_STATIC_FLOAT16_X(
    __gm__ uint8_t* xGM, __gm__ uint8_t* weightSscaleGM,
    __gm__ uint8_t* activationScaleGM, __gm__ uint8_t* biasGM,
    __gm__ uint8_t* quantScaleGM, __gm__ uint8_t* quantOffsetGM,
    __gm__ uint8_t* yGM, __gm__ uint8_t* scaleGM,
    SwiGluTilingData tilingData);

// ============== Part 3: Host 函数（Tiling + Kernel Launch） ==============
std::tuple<torch::Tensor, torch::Tensor> dequant_swiglu_quant(
    torch::Tensor x,
    c10::optional<torch::Tensor> weight_scale,
    c10::optional<torch::Tensor> activation_scale,
    c10::optional<torch::Tensor> bias,
    c10::optional<torch::Tensor> quant_scale,
    c10::optional<torch::Tensor> quant_offset,
    c10::optional<torch::Tensor> group_index,
    bool activate_left = false,
    std::string quant_mode = "static",
    int64_t dst_type = 2,
    std::string round_mode = "rint",
    int64_t activate_dim = -1,
    int64_t swiglu_mode = 0,
    float clamp_limit = 7.0,
    float glu_alpha = 1.702,
    float glu_bias = 1.0)
{
    // 1. 参数校验
    checkTensorOnNPU(x, "x", false);
    checkTensorOnNPU(weight_scale, "weight_scale", true);
    // ...
    
    // 2. 类型匹配
    const auto& SUPPORTED_COMBOS = getSupportedCombos();
    int matched_index = TypeComboManager::findMatchingCombo(SUPPORTED_COMBOS, x, weight_scale, ...);
    TORCH_CHECK(matched_index != -1, "no match dtype combo");
    
    // 3. 组装 Tiling 参数
    std::vector<DsqTensorDescTiling> inTensors;
    AddTensorDesc(x, "x", inTensors, false);
    AddTensorDesc(weight_scale, "weight_scale", inTensors, false);
    // ...
    
    DsqAttrTiling inAttrs = {
        .activate_left = activate_left,
        .quant_mode = quant_mode,
        // ...
    };
    
    // 4. 创建输出 Tensor
    at::Tensor yOutTensor = at::empty(yShape, at::dtype(yDtype).device(x.device()));
    at::Tensor scaleOutTensor = at::empty(scaleShape, at::dtype(scaleDtype).device(x.device()));
    
    // 5. 获取设备指针
    auto x_ptr = get_first_tensor_address<torch::Tensor>(matched_combo.x, x, false);
    auto weight_scale_ptr = get_first_tensor_address<c10::optional<torch::Tensor>>(...);
    // ...
    
    // 6. 执行 Tiling
    SwiGluTilingData tilingData;
    DequantSwigluQuantTiling opTiling(&tilingData);
    uint64_t tilingKey = 0;
    uint64_t workspaceSize = 0;
    uint64_t blockDim = 0;
    bool ret = opTiling.DoTiling(inTensors, inAttrs, outTensors, tilingKey, workspaceSize, blockDim);
    TORCH_CHECK(ret == true, "DequantSwigluQuantTiling tiling failed");
    
    // 7. 分配 Workspace
    void* workspacePtr = nullptr;
    if (workspaceSize > 0) {
        aclrtMalloc(&workspacePtr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
    }
    
    // 8. Kernel Launch
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    if (tilingKey == STATIC_FLOAT16_X) {
        DequantSwigluQuantKernelLaunch_STATIC_FLOAT16_X<<<blockDim, nullptr, stream>>>(
            (uint8_t*)x_ptr, (uint8_t*)weight_scale_ptr,
            (uint8_t*)activation_scale_ptr, (uint8_t*)bias_ptr,
            (uint8_t*)quant_scale_ptr, (uint8_t*)quant_offset_ptr,
            (uint8_t*)y_out_ptr, (uint8_t*)scale_out_ptr,
            tilingData);
    } else if (tilingKey == STATIC_FLOAT16_XD) {
        DequantSwigluQuantKernelLaunch_STATIC_FLOAT16_XD<<<blockDim, nullptr, stream>>>(...);
    } else {
        TORCH_CHECK(false, "unsupported tilingKey: %lu", tilingKey);
    }
    
    // 9. 释放 Workspace
    if (workspaceSize > 0) {
        aclrtFree(workspacePtr);
    }
    
    return std::make_tuple(yOutTensor, scaleOutTensor);
}

// ============== Part 4: pybind11 模块定义 ==============
PYBIND11_MODULE(ascendc_ops, m) {
    m.def("dequant_swiglu_quant", &dequant_swiglu_quant, "dequant_swiglu_quant",
        py::arg("x"),
        py::arg("weight_scale") = py::none(),
        py::arg("activation_scale") = py::none(),
        py::arg("bias") = py::none(),
        py::arg("quant_scale") = py::none(),
        py::arg("quant_offset") = py::none(),
        py::arg("group_index") = py::none(),
        py::arg("activate_left") = false,
        py::arg("quant_mode") = "static",
        py::arg("dst_type") = 2,
        py::arg("round_mode") = "rint",
        py::arg("activate_dim") = -1,
        py::arg("swiglu_mode") = 0,
        py::arg("clamp_limit") = 7.0,
        py::arg("glu_alpha") = 1.702,
        py::arg("glu_bias") = 1.0
    );
}
```

### 5.2 PyTorch 工具函数

```cpp
// dequant_swiglu_quant_torch.h

// 类型组合结构
struct TypeCombo {
    c10::ScalarType x;
    c10::ScalarType weight_scale;
    c10::ScalarType activation_scale;
    c10::ScalarType bias;
    c10::ScalarType quant_scale;
    c10::ScalarType quant_offset;
    c10::ScalarType group_index;
    c10::ScalarType output_y;
    c10::ScalarType output_scale;
};

// 类型映射表
const std::map<c10::ScalarType, DsqDataType> scalarToDsqDataType = {
    {c10::ScalarType::Float, DT_FLOAT},
    {c10::ScalarType::Half, DT_FLOAT16},
    {c10::ScalarType::Char, DT_INT8},
    {c10::ScalarType::Int, DT_INT32},
    {c10::ScalarType::BFloat16, DT_BF16},
};

// 类型组合管理器
class TypeComboManager {
public:
    static std::vector<TypeCombo> createCombosFromLists(...);
    static int findMatchingCombo(const std::vector<TypeCombo>& combos, ...);
    template <typename TensorContainer>
    static bool checkTensorType(const TensorContainer& container, c10::ScalarType expected_type, ...);
};

// NPU 设备检查
template <typename TensorContainer>
void checkTensorOnNPU(const TensorContainer& container, const std::string& name, bool allow_empty);

// 获取设备指针
template <typename TensorType>
void* get_first_tensor_address(c10::ScalarType dataType, const TensorType& input, bool allow_empty);

// 组装 Tensor 描述
template <typename TensorType>
void AddTensorDesc(const TensorType& atTensor, const std::string& name, 
                   std::vector<DsqTensorDescTiling>& tensorDescList, bool allow_empty);
```

---

## 6. 构建与安装

### 6.1 目录结构

```
dequant_swiglu_quant/
├── dequant_swiglu_quant_torch.cpp     # 统一入口（pybind11 + host + kernel launch）
├── dequant_swiglu_quant_tiling.h      # Tiling 类（GE-free 版本）
├── dequant_swiglu_quant_torch.h       # PyTorch 工具函数
├── dequant_swiglu_quant_test.py       # Python 测试脚本
├── op_kernel/
│   ├── dequant_swiglu_quant_tilingdata.h  # TilingData struct
│   ├── dequant_swiglu_quant_static_base.h # Kernel 基类
│   └── dequant_swiglu_quant_static_bf16.h # Kernel 特化
├── CMakeLists.txt
├── setup.py
└── README.md
```

### 6.2 CMakeLists.txt

```cmake
cmake_minimum_required(VERSION 3.16)

find_package(ASC REQUIRED)
project(kernel_samples LANGUAGES ASC CXX)
find_package(Python3 COMPONENTS Interpreter Development REQUIRED)

execute_process(
    COMMAND ${Python3_EXECUTABLE} -c "import torch; print(torch.utils.cmake_prefix_path)"
    OUTPUT_STRIP_TRAILING_WHITESPACE
    OUTPUT_VARIABLE TORCH_CMAKE_PREFIX_PATH
)
find_package(Torch REQUIRED HINTS ${TORCH_CMAKE_PREFIX_PATH})

execute_process(
    COMMAND ${Python3_EXECUTABLE} -c "import os, torch_npu; print(os.path.dirname(torch_npu.__file__))"
    OUTPUT_STRIP_TRAILING_WHITESPACE
    OUTPUT_VARIABLE TORCH_NPU_PATH
)
set(TORCH_NPU_INCLUDE_DIRS ${TORCH_NPU_PATH}/include)
set(TORCH_NPU_LIBRARIES ${TORCH_NPU_PATH}/lib)

execute_process(
    COMMAND ${Python3_EXECUTABLE} -c "import pybind11; print(pybind11.get_cmake_dir())"
    OUTPUT_STRIP_TRAILING_WHITESPACE
    OUTPUT_VARIABLE PYBIND11_CMAKE_PREFIX_PATH
)
find_package(pybind11 REQUIRED HINTS ${PYBIND11_CMAKE_PREFIX_PATH})

set(CMAKE_CXX_STANDARD 17)

set_source_files_properties(
    dequant_swiglu_quant_torch.cpp
    PROPERTIES LANGUAGE ASC
)

pybind11_add_module(ascendc_ops SHARED
    dequant_swiglu_quant_torch.cpp
)

target_include_directories(ascendc_ops PRIVATE
    ${TORCH_INCLUDE_DIRS}
    ${TORCH_NPU_INCLUDE_DIRS}
)

target_link_libraries(ascendc_ops PRIVATE
    torch_npu tiling_api register platform unified_dlog dl m graph_base
)

target_link_directories(ascendc_ops PRIVATE ${TORCH_NPU_LIBRARIES})

target_compile_options(ascendc_ops PRIVATE
    ${TORCH_CXX_FLAGS}
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-2201>
)
```

### 6.3 setup.py

使用 `setup.py` 封装 CMake 构建过程，支持多种安装方式：

```python
# setup.py
import os
import subprocess
import sys
import shutil
from pathlib import Path

from setuptools import setup, Extension
from setuptools.command.build_ext import build_ext


class CMakeExtension(Extension):
    def __init__(self, name, sourcedir=""):
        Extension.__init__(self, name, sources=[])
        self.sourcedir = os.path.abspath(sourcedir)


class CMakeBuild(build_ext):
    def build_extension(self, ext):
        if not isinstance(ext, CMakeExtension):
            super().build_extension(ext)
            return

        extdir = os.path.abspath(os.path.dirname(self.get_ext_fullpath(ext.name)))
        build_type = "Debug" if self.debug else "Release"
        build_temp = os.path.join(self.build_temp, ext.name)

        cmake_args = [
            f"-DCMAKE_LIBRARY_OUTPUT_DIRECTORY={extdir}",
            f"-DPYTHON_EXECUTABLE={sys.executable}",
            f"-DCMAKE_BUILD_TYPE={build_type}",
        ]

        if not os.path.exists(build_temp):
            os.makedirs(build_temp)

        subprocess.check_call(["cmake", ext.sourcedir] + cmake_args, cwd=build_temp)
        subprocess.check_call(["cmake", "--build", "."], cwd=build_temp)

        so_files = list(Path(extdir).glob("*.so"))
        if so_files:
            src_so = so_files[0]
            dst_so = self.get_ext_fullpath(ext.name)
            if str(src_so.resolve()) != str(Path(dst_so).resolve()):
                shutil.copy(str(src_so), dst_so)

            if self.inplace:
                inplace_so = os.path.join(os.getcwd(), os.path.basename(dst_so))
                shutil.copy(dst_so, inplace_so)


setup(
    name="dequant_swiglu_quant",
    version="1.0.0",
    author="Huawei Technologies Co., Ltd.",
    description="DequantSwigluQuant operator for Ascend NPU",
    ext_modules=[CMakeExtension("ascendc_ops", sourcedir=".")],
    cmdclass={"build_ext": CMakeBuild},
    zip_safe=False,
    python_requires=">=3.8",
)
```

### 6.4 编译与安装命令

#### 方式一：本地开发（生成 .so 到当前目录）

```bash
# 设置环境变量
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 编译，.so 文件生成到当前目录
python setup.py build_ext --inplace

# 测试
python dequant_swiglu_quant_test.py
```

#### 方式二：可编辑安装（开发模式）

```bash
# 安装到 Python 环境（符号链接方式，修改代码后无需重新安装）
pip install -e .

# 测试（可在任意目录运行）
python -c "import torch_npu; import ascendc_ops; print('OK')"
```

#### 方式三：正式安装

```bash
# 安装到 Python site-packages
pip install .

# 卸载
pip uninstall dequant-swiglu-quant
```

#### 方式四：传统 CMake 方式

```bash
mkdir -p build && cd build
cmake ..
make -j$(nproc)

# .so 生成在 build/ 目录下，使用时需要指定路径
# import sys; sys.path.insert(0, 'build')
```

---

## 7. Python 调用示例

```python
import torch
import torch_npu
import ascendc_ops

# 创建测试数据
x = torch.randn(2, 4096, dtype=torch.float16, device="npu:0")
weight_scale = torch.ones(8192, dtype=torch.float32, device="npu:0")
quant_scale = torch.ones(4096, dtype=torch.float32, device="npu:0")
quant_offset = torch.zeros(4096, dtype=torch.float32, device="npu:0")

# 调用算子
y, scale = ascendc_ops.dequant_swiglu_quant(
    x=x,
    weight_scale=weight_scale,
    activation_scale=None,
    bias=None,
    quant_scale=quant_scale,
    quant_offset=quant_offset,
    group_index=None,
    activate_left=False,
    quant_mode="static",
    dst_type=2,
    round_mode="rint",
    activate_dim=-1,
    swiglu_mode=0,
    clamp_limit=7.0,
    glu_alpha=1.702,
    glu_bias=1.0
)

print(f"Output y shape: {y.shape}, dtype: {y.dtype}")
print(f"Output scale shape: {scale.shape}, dtype: {scale.dtype}")
```

---

## 8. 改造清单

### 8.1 必须改造项

| 序号 | 改造项 | 说明 |
|-----|-------|------|
| 1 | Tiling 类构造函数 | 移除 `gert::TilingContext*`，改为接收自定义 struct |
| 2 | Tiling 入口函数 | `DoTiling()` 改为接收 `vector<DsqTensorDescTiling>` + `DsqAttrTiling` |
| 3 | 平台信息获取 | 使用 `PlatformAscendCManager::GetInstance()` |
| 4 | Shape/Attr 访问 | 从 struct 直接读取，不用 `context_->GetInputShape()` |
| 5 | 日志输出 | `OP_LOGE`/`OP_LOGI` 改为 `std::cout` |
| 6 | TilingData 定义 | 宏定义改为标准 C++ struct |
| 7 | TilingData 赋值 | `set_xxx()` 改为直接赋值 `xxx =` |
| 8 | TilingData 访问 | `get_xxx()` 改为直接访问 `xxx` |
| 9 | TilingKey 返回 | `context_->SetTilingKey()` 改为函数返回值 |
| 10 | BlockDim 返回 | `context_->SetBlockDim()` 改为函数返回值 |
| 11 | Workspace 返回 | `context_->GetWorkspaceSizes()` 改为函数返回值 |
| 12 | Kernel 入口 | 移除 `extern "C"` 和 `GM_ADDR tiling`，直接传 struct |
| 13 | Kernel Launch | 使用 `<<<blockDim, nullptr, stream>>>` 语法 |
| 14 | 统一入口文件 | 创建 `.cpp` 文件，包含 pybind11 + host + kernel launch |

### 8.2 可选改造项

| 序号 | 改造项 | 说明 |
|-----|-------|------|
| 1 | TilingKey 精简 | 仅保留必要场景的分支 |
| 2 | Workspace 分配 | 使用 `aclrtMalloc`/`aclrtFree` |
| 3 | 类型校验 | 添加 `TypeCombo` 系统 |
| 4 | 设备校验 | 添加 `checkTensorOnNPU` |

## 9. 注意事项

### 9.1 TilingKey 选择

混编模式建议**精简 TilingKey 分支**，仅保留实际网络场景所需分支，以减少编译时间和二进制大小，简化代码维护，提高运行效率。

### 9.2 数据类型映射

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

### 9.3 NPU 架构配置

CMakeLists.txt 中需根据部署硬件配置 `--npu-arch` 参数。本示例使用 `dav-2201`（Ascend 910B2）：

```cmake
target_compile_options(ascendc_ops PRIVATE
    ${TORCH_CXX_FLAGS}
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-2201>
)
```

> **注意**：不同 NPU 架构对应不同参数，请根据实际硬件配置。

### 9.4 调试建议

1. 使用 `std::cout` 输出 Tiling 中间结果
2. 在 Python 测试中添加 CPU golden reference 对比
3. 使用 `TORCH_CHECK` 进行参数校验

## 10. 总结

Host/Device 混编模式核心改造点：

1. **Tiling 侧**：移除 GE context 依赖，改用自定义 struct 传参
2. **Kernel 侧**：基本不变，精简 TilingKey 分支
3. **入口侧**：统一编译为单一 `.so`，通过 pybind11 暴露接口

**适用场景**：推理框架直接集成、快速原型验证、特定场景优化

完整示例代码：`/mnt/workspace/gitCode/zhidiao/ops-nn/examples/dequant_swiglu_quant/`
