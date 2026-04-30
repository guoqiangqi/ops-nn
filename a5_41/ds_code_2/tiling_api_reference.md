# AscendC Tiling 阶段获取 Attr / Dtype / Shape 方式

## 1. 获取 Attr（属性）

接口来自 `ExtendedKernelContext` 基类，`TilingContext` 继承后直接可用。

### 调用链

```
context->GetAttrs()  →  const RuntimeAttrs*
    .GetFloat(index)          →  const float*
    .GetInt(index)            →  const int64_t*
    .GetBool(index)           →  const bool*
    .GetStr(index)            →  const char*
    .GetAttrPointer<T>(index) →  const T*         ← 泛型模板，支持任意类型
```

### 两类访问方法

| 方法 | 适用场景 |
|------|----------|
| `GetFloat` / `GetInt` / `GetBool` / `GetStr` | 简单类型（float, int64_t, bool, string），便捷封装 |
| `GetAttrPointer<T>(index)` | 泛型模板，适用于复杂类型（`ContinuousVector`, `Tensor`, 自定义 struct）或无专用方法的类型 |

`GetFloat` 等本质上是 `GetAttrPointer<float>(index)` 的别名，两者等价。

### GetAttrPointer 示例

```cpp
// 获取 listInt 类型属性（如 .ATTR(axes, ListInt) → index 2）
auto attrs = context->GetAttrs();
const gert::ContinuousVector* axes = attrs->GetAttrPointer<gert::ContinuousVector>(2);
if (axes != nullptr) {
    for (size_t i = 0; i < axes->size(); i++) {
        int64_t val = axes->Get<int64_t>(i);
    }
}

// 获取 float 类型属性，等价于 GetFloat(0)
const float* momentumPtr = attrs->GetAttrPointer<float>(0);
```

### 规则

- `GetAttrs()` 返回 `const RuntimeAttrs*`，不是 `GetAllAttrs()`
- 按 **REG_OP 中属性定义的顺序** 用索引访问，不是按属性名称
- 返回值是指针，需判空；若用户未指定则返回默认值指针
- 属性默认值已在 REG_OP 中声明（如 `.ATTR(momentum, Float, 0.01f)`），框架保证非空

### 示例：简单类型属性

```cpp
// REG_OP 定义顺序: .ATTR(momentum, Float, 0.01f)    → index 0
//                   .ATTR(epsilon, Float, 0.00001f)  → index 1
float momentum = 0.01f;     // 默认值兜底
float epsilon = 0.00001f;
auto attrs = context->GetAttrs();
if (attrs != nullptr) {
    const float* p = attrs->GetFloat(0);
    if (p != nullptr) { momentum = *p; }
    p = attrs->GetFloat(1);
    if (p != nullptr) { epsilon = *p; }
}
```

---

## 2. 获取 Dtype（数据类型）

```cpp
auto inputDesc = context->GetInputDesc(0);   // 按索引获取 TensorDesc
// 或按名称: context->GetInputDescByName("mean_all");
ge::DataType dataType = inputDesc->GetDataType();

// 转字节数
int64_t dtypeSize = static_cast<int64_t>(ge::GetSizeByDataType(dataType));
```

常用 dtype 枚举：`ge::DT_FLOAT` (4B)、`ge::DT_FLOAT16` (2B)、`ge::DT_BF16` (2B)。

---

## 3. 获取 Shape

```cpp
auto inputShape = context->GetInputShape(0);                  // 按索引
auto storageShape = inputShape->GetStorageShape();            // 获取存储shape
auto shape = Ops::NN::OpTiling::EnsureNotScalar(storageShape); // 标量防护

int64_t rank = shape.GetDimNum();                             // 维度数
int64_t dim0 = shape.GetDim(0);                               // 第0维大小
int64_t totalElems = shape.GetShapeSize();                    // 总元素数
```

### 合轴（FusedAxis）

```cpp
// 将 [0] 轴作为 reduce 轴(R)，其余轴合并为非 reduce 轴(A)
r = shape.GetDim(0);
a = shape.GetShapeSize() / r;   // 总元素数 / 第0维 = 剩余轴乘积
```

---

## 4. 获取平台硬件信息

```cpp
fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);

int64_t coreNum = ascendcPlatform.GetCoreNumAiv();
uint64_t ubSize;
ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);

uint64_t cacheLineSize = Ops::Base::GetCacheLineSize(context);
uint64_t blockSize = static_cast<uint64_t>(Ops::Base::GetUbBlockSize(context));
```

> **严禁**将 `blockSize` 硬编码为 `32`，必须通过 `GetUbBlockSize()` 获取。

---

## 5. 常见错误对照

| 错误写法 | 正确写法 |
|----------|----------|
| `context->GetAllAttrs()` | `context->GetAttrs()` |
| `attrs->find("momentum")` | `attrs->GetFloat(0)` 按索引 |
| `it->second.GetValue<float>()` | `*attrs->GetFloat(0)` 解引用指针 |
| `ge::TypeUtils::DataTypeToSize(dtype)` | `ge::GetSizeByDataType(dtype)` |
| `constexpr uint64_t UB_BLOCK_SIZE = 32` | `GetUbBlockSize(context)` |
| 用 `sizeof(D_T)` 直接当对齐单位 | 用 `blockSize_ / dtypeSize` 换算元素数 |
