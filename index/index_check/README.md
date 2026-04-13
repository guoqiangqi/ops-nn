# IndexCheck 算子

## 功能描述

IndexCheck 算子用于检查索引是否越界。当索引超出张量对应维度的有效范围时，算子会通过 assert 报错。

## 算子规格

### 输入

- **self**: 输入张量，shape 为 0-8 维，支持多种数据类型（float, float16, int32, int64, bool, uint8, int8, uint16, int16, uint32, uint64, double, bf16, complex64, complex128）。实际不参与 kernel 计算，仅用于获取 shape。
- **indices**: 张量列表，列表中每一个张量按顺序对应 self 的维度。每个张量维度为 1，支持的数据类型为 int32 或 int64。

### 输出

- 无

### 特殊说明

1. indices 列表中的每个 tensor 非空指针，且形状完全一致。
2. indices 中可能是负数索引，负数索引会被转换为正数索引（idx < 0 时，idx += dimSize）。
3. 如果索引越界，算子会使用 assert 报错，错误信息包含越界的索引值、有效范围和对应的维度。

## 实现方案

### Tiling 策略

1. 获取 self 的 shape，将每个维度的值编成 array，写在 tilingdata 中，供 kernel 读取调用。该 array 固定长为 8，若 self 的维度小于 8，则 array 的后面部分值无效。
2. 将 indices 列表中的每一个 tensor 中所有元素尽可能均分给每一个 core，若存在无法均分的情况，则遵循前多后少的原则，前面的 core 多处理一个元素。此时，每一个 core 会处理所有 tensor 的特定位置元素。

### Kernel 策略

1. 外层循环读取 indices tensor list 中的每个 tensor。
2. 内层循环读取每个 tensor 中的此核心负责计算的元素。
3. 将元素值与 tilingdata 中传入的边界值比较上下界：
   - 如果索引为负数，先转换为正数（idx += dimSize）
   - 检查索引是否在有效范围内（0 <= idx < dimSize）
   - 如果越界，使用 assert 报错

## 使用示例

```cpp
#include "op_api/index_check.h"

// 在 aclnnIndex 或 aclnnIndexPutImpl 中调用
void aclnnIndex(const aclTensor* self, const aclTensorList* indices, aclTensor* out, aclOpExecutor* executor) {
    // 先调用 IndexCheck 检查索引是否越界
    l0op::IndexCheck(self, indices, executor);
    
    // 然后执行实际的索引操作
    // ...
}
```

## 支持的平台

- ascend910b
- ascend910_93
- ascend950

## 参考

- [aclnnIndex 接口文档](../index/docs/aclnnIndex.md)
- [aclnnIndexPutImpl 接口文档](../index_put_v2/docs/aclnnIndexPutImpl.md)
