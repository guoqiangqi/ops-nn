# API 映射对照表

本文档提供 GE Context API 到 GE-free API 的详细映射。

---

## 1. Tiling 类 API 映射

| 原始 API | 改造后方式 | 说明 |
|---------|-----------|------|
| `context_->GetPlatformInfo()` | `platform_ascendc::PlatformAscendCManager::GetInstance()` | 平台信息获取 |
| `context_->GetInputShape(idx)` | `inTensors[idx].tShape` | 直接从 struct 读取 |
| `context_->GetOptionalInputShape(idx)` | `inTensors[idx].tShape`（通过 `tIsNull` 判断是否为空） | 可选输入处理 |
| `context_->GetInputDesc(idx)->GetDataType()` | `inTensors[idx].tDataType` | 输入数据类型 |
| `context_->GetAttrs()->GetBool(idx)` | `inAttrs.xxx` | 直接从 struct 读取 |
| `context_->GetAttrs()->GetString(idx)` | `inAttrs.xxx` | 直接从 struct 读取 |
| `context_->GetAttrs()->GetInt(idx)` | `inAttrs.xxx` | 直接从 struct 读取 |
| `context_->SetTilingKey(key)` | 函数返回值 `tilingKey` | 通过函数参数返回 |
| `context_->SetBlockDim(dim)` | 函数返回值 `blockDim` | 通过函数参数返回 |
| `tilingData_.set_xxx(val)` | `tilingData_->xxx = val` | 直接赋值 |
| `OP_LOGE(context_, ...)` | `std::cout << "ERROR ..." << std::endl` | 日志输出（开发调试用） |
| `OP_LOGI(context_, ...)` | `std::cout << "INFO ..." << std::endl` | 日志输出（开发调试用） |
| `CHECK_FAIL(context_, cond, ...)` | `if (cond) { std::cout << ...; return false; }` | 错误检查 |

---

## 2. Kernel 侧 API 映射

| 原始 API | 改造后方式 | 说明 |
|---------|-----------|------|
| `TILING_KEY_IS(key)` | `if (tilingKey == key)` | 直接比较 |
| `GET_TILING_DATA_WITH_STRUCT(T, data, tiling)` | 直接传 struct 参数 `T data` | 函数参数传递 |
| `tilingData->get_xxx()` | `tilingData->xxx` 或 `tilingData.xxx` | 成员变量直接访问 |

---

## 3. 平台信息获取

### 原始方式

```cpp
#include "register/op_impl_registry.h"

auto platformInfo = context_->GetPlatformInfo();
auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
```

### 改造后方式

```cpp
#include "platform/platform_ascendc.h"

auto ascendcPlatform = platform_ascendc::PlatformAscendCManager::GetInstance();
```

---

## 4. 输入 Shape 获取

### 原始方式

```cpp
auto xShapePtr = context_->GetInputShape(0);
const gert::Shape xShape = xShapePtr->GetStorageShape();
int64_t dimNum = xShape.GetDimNum();
int64_t lastDim = xShape.GetDim(dimNum - 1);
```

### 改造后方式

```cpp
std::vector<int64_t> xShape = inTensors[0].tShape;
int64_t dimNum = xShape.size();
int64_t lastDim = xShape.back();
```

---

## 5. 可选输入处理

### 原始方式

```cpp
auto weightScalePtr = context_->GetOptionalInputShape(1);
if (weightScalePtr == nullptr) {
    // 输入为空
    return;
}
const gert::Shape weightScaleShape = weightScalePtr->GetStorageShape();
```

### 改造后方式

```cpp
if (inTensors[1].tIsNull) {
    // 输入为空
    return;
}
std::vector<int64_t> weightScaleShape = inTensors[1].tShape;
```

---

## 6. 属性获取

### 原始方式

```cpp
const gert::RuntimeAttrs* attrs = context_->GetAttrs();
bool activateLeft = *(attrs->GetBool(0));
std::string quantMode = attrs->GetString(1);
int64_t dstType = *(attrs->GetInt(2));
```

### 改造后方式

```cpp
bool activateLeft = inAttrs.activate_left;
std::string quantMode = inAttrs.quant_mode;
int64_t dstType = inAttrs.dst_type;
```

---

## 7. TilingData 设置

### 原始方式

```cpp
SwiGluTilingData tilingData_;
tilingData_.set_rowLen(rowLen);
tilingData_.set_colLen(colLen);
tilingData_.set_usedCoreNum(usedCoreNum);
```

### 改造后方式

```cpp
SwiGluTilingData* tilingData_;
tilingData_->rowLen = rowLen;
tilingData_->colLen = colLen;
tilingData_->usedCoreNum = usedCoreNum;
```

---

## 8. Tiling 结果返回

### 原始方式

```cpp
context_->SetTilingKey(tilingKey_);
context_->SetBlockDim(blockDim_);
return ge::GRAPH_SUCCESS;
```

### 改造后方式

```cpp
tilingKey = tilingKey_;
blockDim = blockDim_;
workspaceSize = workspaceSize_;
return true;
```

---

## 9. 日志输出

### 原始方式

```cpp
OP_LOGE(context_, "error message: %d", value);
OP_LOGI(context_, "info message: %s", str);
```

### 改造后方式

```cpp
std::cout << "ERROR: error message: " << value << std::endl;
std::cout << "INFO: info message: " << str << std::endl;
```

---

## 10. 完整改造示例

### 原始 Tiling 类

```cpp
class OpTiling : public TilingBaseClass {
public:
    explicit OpTiling(gert::TilingContext* ctx) : TilingBaseClass(ctx) {}
    
    ge::graphStatus DoTiling() {
        auto xShape = context_->GetInputShape(0)->GetStorageShape();
        auto attrs = context_->GetAttrs();
        
        int64_t rowLen = xShape.GetDim(0);
        int64_t colLen = xShape.GetDim(1);
        
        tilingData_.set_rowLen(rowLen);
        tilingData_.set_colLen(colLen);
        
        context_->SetTilingKey(10000);
        context_->SetBlockDim(8);
        
        return ge::GRAPH_SUCCESS;
    }

private:
    OpTilingData tilingData_;
};
```

### 改造后 Tiling 类

```cpp
class OpTiling {
public:
    explicit OpTiling(OpTilingData* tilingData) : tilingData_(tilingData) {}
    
    bool DoTiling(
        const std::vector<OpTensorDescTiling>& inTensors,
        const OpAttrTiling& inAttrs,
        const std::vector<OpTensorDescTiling>& outTensors,
        uint64_t& tilingKey,
        uint64_t& workspaceSize,
        uint64_t& blockDim
    ) {
        std::vector<int64_t> xShape = inTensors[0].tShape;
        
        int64_t rowLen = xShape[0];
        int64_t colLen = xShape[1];
        
        tilingData_->rowLen = rowLen;
        tilingData_->colLen = colLen;
        
        tilingKey = 10000;
        blockDim = 8;
        workspaceSize = 0;
        
        return true;
    }

private:
    OpTilingData* tilingData_;
};
```
