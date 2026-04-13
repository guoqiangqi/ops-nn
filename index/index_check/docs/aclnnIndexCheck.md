# IndexCheck 算子 API 文档

## 概述

IndexCheck 算子用于检查索引是否越界，主要用于在 aclnnIndex 和 aclnnIndexPutImpl 接口中进行索引合法性检查。

## 接口定义

### L0 接口

```cpp
namespace l0op {
void IndexCheck(
    const aclTensor* self, 
    const aclTensorList* indices, 
    aclOpExecutor* executor);
}
```

### 参数说明

| 参数名 | 类型 | 说明 |
|--------|------|------|
| self | const aclTensor* | 输入张量，用于获取 shape 信息 |
| indices | const aclTensorList* | 索引张量列表，每个张量对应 self 的一个维度 |
| executor | aclOpExecutor* | 算子执行器 |

### 返回值

无返回值。如果索引越界，算子会通过 assert 报错。

## 使用示例

### 在 aclnnIndex 中使用

```cpp
#include "op_api/index_check.h"

namespace l0op {
void aclnnIndex(
    const aclTensor* self, 
    const aclTensorList* indices, 
    aclTensor* out, 
    aclOpExecutor* executor) 
{
    // 先检查索引是否越界
    IndexCheck(self, indices, executor);
    
    // 执行实际的索引操作
    // ...
}
}
```

### 在 aclnnIndexPutImpl 中使用

```cpp
#include "op_api/index_check.h"

namespace l0op {
void aclnnIndexPutImpl(
    const aclTensor* self, 
    const aclTensorList* indices, 
    const aclTensor* values, 
    bool accumulate,
    aclTensor* out,
    aclOpExecutor* executor) 
{
    // 先检查索引是否越界
    IndexCheck(self, indices, executor);
    
    // 执行实际的索引写入操作
    // ...
}
}
```

## 错误处理

当索引越界时，算子会通过 assert 报错，错误信息格式如下：

```
Index <idx> out of range[0, <dimSize>) in dimension <dim>!
```

其中：
- `<idx>`: 越界的索引值
- `<dimSize>`: 对应维度的大小
- `<dim>`: 对应的维度编号

## 注意事项

1. **负数索引**: 算子支持负数索引，会自动将其转换为正数索引（idx < 0 时，idx += dimSize）
2. **空张量**: indices 列表中的每个 tensor 必须非空
3. **形状一致性**: indices 列表中的所有 tensor 形状必须完全一致
4. **维度匹配**: indices 列表的长度应该等于 self 的维度数

## 支持的数据类型

### self 张量支持的数据类型

- float
- float16
- int32
- int64
- bool
- uint8
- int8
- uint16
- int16
- uint32
- uint64
- double
- bf16
- complex64
- complex128

### indices 张量支持的数据类型

- int32
- int64

## 性能优化

1. **多核并行**: 算子会将索引检查任务均匀分配到多个核心上并行执行
2. **内存访问优化**: 使用 UB 缓存优化内存访问性能
3. **提前终止**: 一旦发现越界索引，立即报错终止，避免不必要的计算

## 版本支持

- CANN 9.0.0 及以上版本
- 支持平台：ascend910b, ascend910_93, ascend950
