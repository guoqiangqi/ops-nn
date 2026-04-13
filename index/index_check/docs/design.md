# IndexCheck 算子设计文档

## 1. 需求分析

### 1.1 背景

当前 aclnnIndex、aclnnIndexPutImpl 接口对越界索引静默处理，而竞品会对越界索引主动报错。为对齐竞品功能，需要开发 IndexCheck 算子，在调用底层算子前进行索引越界检查。

### 1.2 功能需求

- 检查索引是否在对应维度的有效范围内
- 支持负数索引（自动转换为正数索引）
- 越界时通过 assert 报错，提供清晰的错误信息

### 1.3 性能需求

- 尽可能高效，避免对整体性能造成显著影响
- 支持多核并行处理

## 2. 接口设计

### 2.1 L0 接口

```cpp
namespace l0op {
void IndexCheck(
    const aclTensor* self, 
    const aclTensorList* indices, 
    aclOpExecutor* executor);
}
```

### 2.2 输入输出

**输入**:
- `self`: 输入张量，shape 为 0-8 维，仅用于获取 shape
- `indices`: 张量列表，每个张量维度为 1，对应 self 的维度

**输出**:
- 无

### 2.3 数据类型支持

**self 张量**:
- 支持所有常用数据类型：float, float16, int32, int64, bool, uint8, int8, uint16, int16, uint32, uint64, double, bf16, complex64, complex128

**indices 张量**:
- int32
- int64

## 3. 实现方案

### 3.1 Tiling 策略

#### 3.1.1 Tiling 数据结构

```cpp
BEGIN_TILING_DATA_DEF(IndexCheckTilingParam)
TILING_DATA_FIELD_DEF(uint64_t, usedCoreNum)        // 使用的核心数
TILING_DATA_FIELD_DEF(uint64_t, tensorId)           // tensor 列表中的 tensor 数量
TILING_DATA_FIELD_DEF(uint64_t, formerCoreNum)      // 前面的核心数量
TILING_DATA_FIELD_DEF(uint64_t, formerCoreDataNum)  // 前面的核心处理的数据量
TILING_DATA_FIELD_DEF(uint64_t, tailCoreNum)        // 后面的核心数量
TILING_DATA_FIELD_DEF(uint64_t, tailCoreDataNum)    // 后面的核心处理的数据量
TILING_DATA_FIELD_DEF_ARR(int64_t, MAX_DIM_NUM, selfShape)  // self 的 shape
TILING_DATA_FIELD_DEF(uint64_t, selfDimNum)         // self 的维度数
END_TILING_DATA_DEF
```

#### 3.1.2 Tiling 计算逻辑

1. **获取 self 的 shape**: 从输入张量中提取 shape 信息，存储到 tilingdata 中
2. **计算核心分配**: 
   - 获取索引张量的元素数量
   - 计算使用的核心数：`usedCoreNum = min(totalCoreNum, idxNum)`
   - 均分数据：`formerCoreNum = idxNum % usedCoreNum`
   - 前面的核心多处理一个元素：`formerCoreDataNum = (idxNum + usedCoreNum - 1) / usedCoreNum`
   - 后面的核心处理：`tailCoreDataNum = idxNum / usedCoreNum`

### 3.2 Kernel 策略

#### 3.2.1 核心流程

```cpp
__aicore__ inline void Process() {
    for (int i = 0; i < tensorId_; i++) {
        // 设置当前 tensor 的全局内存地址
        indexGm_.SetGlobalBuffer(GetTensorAddr(indexList_, i) + idxAddrOffset_);
        
        // 遍历此核心负责的所有元素
        for (int j = 0; j < dataNum_; j++) {
            CheckIndex(i, j);
        }
    }
}
```

#### 3.2.2 索引检查逻辑

```cpp
__aicore__ inline void CheckIndex(const int tensorIdx, const int dataIdx) {
    // 1. 从全局内存读取索引值
    T indexValue = ReadIndexFromGM(dataIdx);
    
    // 2. 转换为 int64
    int64_t idx = static_cast<int64_t>(indexValue);
    
    // 3. 处理负数索引
    int64_t dimSize = selfShape_[tensorIdx];
    if (idx < 0) {
        idx += dimSize;
    }
    
    // 4. 检查是否越界
    assert((0 <= idx && idx < dimSize), 
           "Index %ld out of range[%d, %ld) in dimension %d!\n", 
           idx, 0, dimSize, tensorIdx);
}
```

#### 3.2.3 aclTensorList 读取

参考 linear_index_v2 的实现：

```cpp
__aicore__ inline __gm__ T* GetTensorAddr(GM_ADDR indexListPtr, const int offset) {
    // 获取 tensorList 中 tensor 的首地址
    __gm__ uint64_t* dataAddr = reinterpret_cast<__gm__ uint64_t*>(indexListPtr);
    uint64_t tensorPtrOffset = *dataAddr;
    __gm__ uint64_t* tensorPtr = dataAddr + (tensorPtrOffset >> 3);
    return reinterpret_cast<__gm__ T*>(*(tensorPtr + offset));
}
```

### 3.3 错误处理

使用 assert 进行越界检查：

```cpp
assert(condition, "Error message format string", args...);
```

错误信息格式：
```
Index <idx> out of range[0, <dimSize>) in dimension <dim>!
```

## 4. 性能优化

### 4.1 多核并行

- 将索引检查任务均匀分配到多个核心
- 每个核心独立处理一部分索引
- 前面的核心多处理一个元素（如果无法均分）

### 4.2 内存访问优化

- 使用 UB 缓存存储临时数据
- 批量读取索引值（如果可能）

### 4.3 提前终止

- 一旦发现越界索引，立即报错终止
- 避免不必要的计算

## 5. 测试策略

### 5.1 单元测试

- 测试有效索引
- 测试负数索引
- 测试越界索引（预期报错）
- 测试多个 tensor 的情况

### 5.2 集成测试

- 在 aclnnIndex 中集成测试
- 在 aclnnIndexPutImpl 中集成测试
- 测试不同数据类型

### 5.3 性能测试

- 测试不同规模的索引检查性能
- 测试多核并行效率

## 6. 风险与限制

### 6.1 限制

- self 张量维度不超过 8
- indices 列表中的 tensor 必须非空
- indices 列表中的 tensor 形状必须一致

### 6.2 风险

- assert 报错会导致程序终止，需要确保错误信息清晰
- 性能开销需要在可接受范围内

## 7. 后续优化方向

### 7.1 性能优化

- 考虑使用向量指令批量检查索引
- 优化内存访问模式

### 7.2 功能扩展

- 支持更灵活的错误处理方式（如返回错误码而非 assert）
- 支持自定义错误信息格式

## 8. 参考资料

- [aclnnIndex 接口文档](../index/docs/aclnnIndex.md)
- [aclnnIndexPutImpl 接口文档](../index_put_v2/docs/aclnnIndexPutImpl.md)
- [linear_index_v2 算子实现](../linear_index_v2/)
- [gather_v3 算子实现](../gather_v3/)
