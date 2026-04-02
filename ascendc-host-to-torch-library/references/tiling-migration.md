# Tiling 侧改造指南

本文档介绍如何将 Tiling 代码从 GE Context 依赖模式改造为 GE-free 模式。

## 1. 核心改造思路

**改造目标**：移除对 `gert::TilingContext*` 的依赖，使用自定义 struct 封装输入、输出、属性信息。

```
原始模式                          改造后模式
─────────────────────────────────────────────────────────────────
gert::TilingContext* ctx    →    自定义 struct (TensorDesc + Attr)
context_->GetInputShape(i)  →    inTensors[i].tShape
context_->GetAttrs()->GetX()→    inAttrs.xxx
context_->SetTilingKey(k)   →    函数返回值 tilingKey
tilingData_.set_xxx(v)      →    tilingData_->xxx = v
```

## 2. 定义 Tiling 辅助结构

### 2.1 数据类型枚举

```cpp
// op_name_tiling.h

namespace OpNameNs {

enum DsqDataType {
    DT_FLOAT = 0,
    DT_FLOAT16 = 1,
    DT_INT8 = 2,
    DT_INT32 = 3,
    DT_UINT8 = 4,
    DT_INT16 = 6,
    DT_UINT16 = 7,
    DT_UINT32 = 8,
    DT_INT64 = 9,
    DT_UINT64 = 10,
    DT_DOUBLE = 11,
    DT_BOOL = 12,
    DT_BF16 = 27,
    DT_MAX = 255
};

} // namespace OpNameNs
```

### 2.2 Tensor 描述结构

```cpp
// op_name_tiling.h

struct OpTensorDescTiling {
    std::vector<int64_t> tShape;    // Tensor 形状
    DsqDataType tDataType = DT_MAX; // 数据类型
    bool tIsNull = false;           // 是否为空（用于 optional tensor）
};
```

### 2.3 属性结构

```cpp
// op_name_tiling.h

struct OpAttrTiling {
    // 根据算子属性定义
    bool activate_left = false;
    std::string quant_mode = "static";
    int64_t dst_type = 2;
    std::string round_mode = "rint";
    int64_t activate_dim = -1;
    int64_t swiglu_mode = 0;
    double clamp_limit = 7.0;
    double glu_alpha = 1.702;
    double glu_bias = 1.0;
};
```

## 3. TilingData 结构改造

### 3.1 原始模式（宏定义）

```cpp
// op_kernel/op_name_tilingdata.h

BEGIN_TILING_DATA_DEF(SwiGluTilingData)
    TILING_DATA_FIELD_DEF(int64_t, rowLen);
    TILING_DATA_FIELD_DEF(int64_t, colLen);
    TILING_DATA_FIELD_DEF(int64_t, baseRowLen);
    TILING_DATA_FIELD_DEF(int64_t, baseColLen);
    TILING_DATA_FIELD_DEF(int64_t, usedCoreNum);
    TILING_DATA_FIELD_DEF(uint32_t, activateLeft);
    TILING_DATA_FIELD_DEF(uint32_t, biasIsEmpty);
    TILING_DATA_FIELD_DEF(uint32_t, activateScaleIsEmpty);
    TILING_DATA_FIELD_DEF(uint32_t, quantScaleIsEmpty);
    TILING_DATA_FIELD_DEF(uint32_t, is32BAligned);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(DequantSwigluQuant_10000, SwiGluTilingData)
REGISTER_TILING_DATA_CLASS(DequantSwigluQuant_10001, SwiGluTilingData)
// ... 每个分支都需要注册
```

### 3.2 改造后模式（标准 struct）

```cpp
// op_kernel/op_name_tilingdata.h

namespace OpNameNs {

struct SwiGluTilingData {
    int64_t rowLen = 0;
    int64_t colLen = 0;
    int64_t baseRowLen = 0;
    int64_t baseColLen = 0;
    int64_t usedCoreNum = 0;
    uint32_t activateLeft = 0;
    uint32_t biasIsEmpty = 1;
    uint32_t activateScaleIsEmpty = 1;
    uint32_t quantScaleIsEmpty = 1;
    uint32_t is32BAligned = 0;
    // 其他字段...
};

} // namespace OpNameNs

// 无需 REGISTER_TILING_DATA_CLASS 宏
```

## 4. Tiling 类改造

### 4.1 原始模式

```cpp
// op_host/op_name_tiling.cpp

#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {

class OpNameTiling : public TilingBaseClass {
public:
    explicit OpNameTiling(gert::TilingContext* ctx) : TilingBaseClass(ctx) {}
    
    ge::graphStatus DoTiling() {
        // 从 GE Context 获取信息
        auto shapeX = context_->GetInputShape(0);
        auto* attrs = context_->GetAttrs();
        auto xPtr = context_->GetInputDesc(0);
        
        // 获取平台信息
        auto platformInfo = context_->GetPlatformInfo();
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
        
        // 设置 Tiling 结果
        context_->SetTilingKey(tilingKey_);
        context_->SetBlockDim(blockDim_);
        
        // 使用宏设置 TilingData
        tilingData_.set_rowLen(rowLen_);
        tilingData_.set_colLen(colLen_);
        
        return ge::GRAPH_SUCCESS;
    }

private:
    SwiGluTilingData tilingData_;
    uint64_t tilingKey_ = 0;
    uint64_t blockDim_ = 0;
};

static ge::graphStatus TilingFunc(gert::TilingContext* context) {
    OpNameTiling tiling(context);
    return tiling.DoTiling();
}

} // namespace optiling
```

### 4.2 改造后模式

```cpp
// op_name_tiling.h

#include "tiling/platform/platform_ascendc.h"
#include "op_kernel/op_name_tilingdata.h"

namespace OpNameNs {

class OpNameTiling {
public:
    explicit OpNameTiling(SwiGluTilingData* tilingdata) {
        tilingData_ = tilingdata;
    }
    
    bool DoTiling(
        const std::vector<OpTensorDescTiling>& inTensors,
        const OpAttrTiling& inAttrs,
        const std::vector<OpTensorDescTiling>& outTensors,
        uint64_t& tilingKey,
        uint64_t& workspaceSize,
        uint64_t& blockDim
    ) {
        // 1. 获取平台信息（不再从 context 获取）
        if (!GetPlatformInfo()) {
            return false;
        }
        
        // 2. 执行 Tiling 计算
        if (!DoOpTiling(inTensors, inAttrs, outTensors)) {
            return false;
        }
        
        // 3. 计算 workspace
        if (!GetWorkspaceSize()) {
            return false;
        }
        
        // 4. 返回结果（不再调用 context_->SetXXX）
        tilingKey = GetTilingKey();
        workspaceSize = workspaceSize_;
        blockDim = totalUsedCoreNum_;
        
        return true;
    }

private:
    bool GetPlatformInfo() {
        // 直接使用 PlatformAscendCManager 获取平台信息
        auto ascendcPlatform = platform_ascendc::PlatformAscendCManager::GetInstance();
        curShortSocName_ = ascendcPlatform->GetSocVersion();
        totalCore_ = ascendcPlatform->GetCoreNumAiv();
        ascendcPlatform->GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize_);
        
        if (totalCore_ == 0 || ubSize_ == 0) {
            std::cout << "ERROR: totalCore or ubSize is zero" << std::endl;
            return false;
        }
        return true;
    }
    
    bool DoOpTiling(
        const std::vector<OpTensorDescTiling>& inTensors,
        const OpAttrTiling& inAttrs,
        const std::vector<OpTensorDescTiling>& outTensors
    ) {
        // 从 struct 获取信息（不再从 context 获取）
        xInputDataType_ = inTensors[0].tDataType;
        if (SetTotalShape(inTensors[0].tShape) == false) {
            return false;
        }
        if (!SetAttr(inAttrs)) {
            return false;
        }
        // ... Tiling 计算逻辑
        return true;
    }
    
    uint64_t GetTilingKey() {
        // 根据输入类型、属性计算 TilingKey
        if (quantMode_ == 0) { // static
            return getTilingKeyStatic(xInputDataType_, biasDataType_, quantScaleShapeSize_);
        } else { // dynamic
            return getTilingKeyDynamic(xInputDataType_, biasDataType_, quantScaleShapeSize_);
        }
    }
    
    bool GetWorkspaceSize() {
        workspaceSize_ = USER_WORKSPACE;
        // ... workspace 计算逻辑
        return true;
    }
    
    // 辅助函数
    bool SetTotalShape(const std::vector<int64_t>& inShape) {
        int64_t dimNum = inShape.size();
        if (dimNum <= 1) {
            std::cout << "ERROR: shape dim must be > 1" << std::endl;
            return false;
        }
        int64_t shapeAfter = inShape.back();
        int64_t shapeBefore = 1;
        for (int64_t i = 0; i < dimNum - 1; i++) {
            shapeBefore *= inShape[i];
        }
        if (shapeAfter % 2 != 0) {
            std::cout << "ERROR: last dim must be even" << std::endl;
            return false;
        }
        
        // 直接设置 TilingData（不再使用 set_xxx）
        tilingData_->rowLen = shapeBefore;
        tilingData_->colLen = shapeAfter / 2;
        return true;
    }
    
    bool SetAttr(const OpAttrTiling& inAttrs) {
        std::string quantModeAttr = inAttrs.quant_mode;
        std::transform(quantModeAttr.begin(), quantModeAttr.end(), 
                       quantModeAttr.begin(), ::tolower);
        
        if (quantModeAttr != "static" && quantModeAttr != "dynamic") {
            std::cout << "ERROR: quant_mode must be 'static' or 'dynamic'" << std::endl;
            return false;
        }
        
        activateLeft_ = inAttrs.activate_left ? 1 : 0;
        quantMode_ = (quantModeAttr == "static") ? 0 : 1;
        tilingData_->activateLeft = activateLeft_;
        return true;
    }

    // 成员变量
    SwiGluTilingData* tilingData_ = nullptr;
    platform_ascendc::SocVersion curShortSocName_;
    uint32_t totalCore_ = 0;
    uint64_t ubSize_ = 0;
    uint64_t workspaceSize_ = 0;
    uint32_t totalUsedCoreNum_ = 0;
    uint32_t activateLeft_ = 0;
    int32_t quantMode_ = 0;
    DsqDataType xInputDataType_;
    DsqDataType biasDataType_ = DT_FLOAT;
    uint64_t quantScaleShapeSize_ = 0;
};

} // namespace OpNameNs
```

## 5. API 改造对照表

| 原始 API | 改造后方式 |
|---------|-----------|
| `context_->GetPlatformInfo()` | `platform_ascendc::PlatformAscendCManager::GetInstance()` |
| `context_->GetInputShape(idx)` | `inTensors[idx].tShape` |
| `context_->GetOptionalInputShape(idx)` | `inTensors[idx].tShape`（通过 `tIsNull` 判断是否为空） |
| `context_->GetInputDesc(idx)->GetDataType()` | `inTensors[idx].tDataType` |
| `context_->GetAttrs()->GetBool(idx)` | `inAttrs.xxx` |
| `context_->GetAttrs()->GetString(idx)` | `inAttrs.xxx` |
| `context_->GetAttrs()->GetInt(idx)` | `inAttrs.xxx` |
| `context_->SetTilingKey(key)` | 函数返回值 `tilingKey` |
| `context_->SetBlockDim(dim)` | 函数返回值 `blockDim` |
| `tilingData_.set_xxx(val)` | `tilingData_->xxx = val` |
| `OP_LOGE(context_, ...)` | `std::cout << "ERROR ..." << std::endl` |
| `OP_LOGI(context_, ...)` | `std::cout << "INFO ..." << std::endl` |
| `CHECK_FAIL(context, cond, ...)` | `if (cond) { std::cout << ...; return false; }` |

## 6. 错误处理改造

### 6.1 原始模式

```cpp
OP_CHECK_NULL_WITH_CONTEXT(context_, ptr);
OP_CHECK_IF(ptr == nullptr, OP_LOGE(opName, "msg"), return false);
CHECK_FAIL(context_, condition, "error msg: %d", value);
```

### 6.2 改造后模式

```cpp
if (ptr == nullptr) {
    std::cout << "ERROR: ptr is null" << std::endl;
    return false;
}

if (condition) {
    std::cout << "ERROR: error msg: " << value << std::endl;
    return false;
}
```

## 7. 常量定义

```cpp
// op_name_tiling.h

constexpr uint32_t UB_RESERVED_BUFF = 0;
constexpr uint32_t PACK_UINT_IN_CACHE_512B = 512;
constexpr uint32_t ALIGN_UINT_IN_CACHE_32B = 32;
constexpr uint32_t ALIGN_UINT_IN_CACHE_64B = 64;
constexpr uint32_t DEFAULT_BUFFER_NUM = 2;
constexpr uint32_t MAX_BLOCK_COUNT = 4095;
constexpr uint32_t MAX_BLOCK_LEN = 2097120;
constexpr uint32_t MAX_UINT32 = 4294967295;
constexpr uint32_t MAX_CORE_NUMBER = 64;

// TilingKey 常量
const int64_t STATIC_FLOAT16_X = 10000;
const int64_t STATIC_BFLOAT16_X = 10001;
const int64_t STATIC_FLOAT16_XD = 10002;
const int64_t STATIC_BFLOAT16_XD = 10003;
// ... 根据算子需要定义

// 对齐辅助函数
template <typename T>
inline auto AlignUp(T num, T rnd) -> decltype(num) {
    return (((rnd) == 0) ? 0 : (((num) + (rnd) - 1) / (rnd) * (rnd)));
}

template <typename T>
inline auto AlignDown(T num, T rnd) -> decltype(num) {
    return ((((rnd) == 0) || ((num) < (rnd))) ? 0 : ((num) / (rnd) * (rnd)));
}

template <typename T>
inline auto DivCeil(T num, T div) -> decltype(num) {
    return (((div) == 0) ? 0 : (((num) + (div) - 1) / (div)));
}
```

## 8. 改造检查清单

| 改造项 | 原始 | 改造后 | 检查 |
|-------|------|-------|------|
| Tiling 类基类 | `TilingBaseClass` | 无基类 | □ |
| 构造函数参数 | `gert::TilingContext*` | `TilingData*` | □ |
| DoTiling 返回值 | `ge::graphStatus` | `bool` | □ |
| DoTiling 参数 | 无 | `inTensors, inAttrs, outTensors, tilingKey, workspaceSize, blockDim` | □ |
| 获取平台信息 | `context_->GetPlatformInfo()` | `PlatformAscendCManager::GetInstance()` | □ |
| 获取输入 Shape | `context_->GetInputShape()` | `inTensors[i].tShape` | □ |
| 获取属性 | `context_->GetAttrs()->GetXxx()` | `inAttrs.xxx` | □ |
| 设置 TilingKey | `context_->SetTilingKey()` | 函数返回值 | □ |
| 设置 BlockDim | `context_->SetBlockDim()` | 函数返回值 | □ |
| TilingData 设置 | `tilingData_.set_xxx()` | `tilingData_->xxx =` | □ |
| 日志输出 | `OP_LOGE/OP_LOGI` | `std::cout` | □ |
| TilingData 定义 | 宏定义 | 标准 struct | □ |
