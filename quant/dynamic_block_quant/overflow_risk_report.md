# Dynamic Block Quant 算子整数溢出风险分析报告

## 分析概述

**分析日期**: 2026-05-30  
**分析目录**: `d:\project\gitcode\ops-nn\quant\dynamic_block_quant`  
**分析范围**: Tiling 计算和 Kernel 计算中的 int32/uint32 偏移量及中间变量溢出风险  
**测试场景**: 输入 tensor shape 为 `[4096, 1280000]` 或更大

---

## 风险等级定义

- 🔴 **高风险**: 典型参数即可触发溢出，可能导致内存越界或计算错误
- 🟡 **中风险**: 极端参数或特定条件下可能触发溢出
- ✅ **安全**: 已使用足够位宽类型或有充分保护

---

## 风险点汇总

| 编号 | 风险等级 | 文件 | 行号 | 风险描述 |
|------|---------|------|------|---------|
| R1 | 🔴 高 | dynamic_block_quant_small_blocksize_kernel.h | 337 | xTotalNum uint32_t 截断 |
| R2 | 🔴 高 | dynamic_block_quant_small_blocksize_kernel.h | 96-101 | coreRowNum_ int32_t 成员变量 |
| R3 | 🔴 高 | dynamic_block_quant_large_blocksize_kernel.h | 407 | xTotalNum uint32_t 截断 |
| R4 | 🟡 中 | dynamic_block_quant_small_blocksize_kernel.h | 345 | DataCopyExtParams srcStride uint32_t |
| R5 | 🟡 中 | dynamic_block_quant_small_blocksize_kernel.h | 365 | DataCopyExtParams dstStride uint32_t |
| R6 | 🟡 中 | dynamic_block_quant_large_blocksize_kernel.h | 396 | DataCopyExtParams srcStride uint32_t |
| R7 | 🟡 中 | dynamic_block_quant_large_blocksize_kernel.h | 529 | DataCopyExtParams dstStride uint32_t |
| R8 | 🟡 中 | dynamic_block_quant_single_row_kernel.h | 227 | DataCopyExtParams srcStride uint32_t |
| R9 | 🟡 中 | dynamic_block_quant_single_row_kernel.h | 261 | DataCopyExtParams dstStride uint32_t |
| R10 | 🟡 中 | dynamic_block_quant_tiling.cpp | 348 | tilingParam 成员 uint32_t 存储 |
| S1 | ✅ 安全 | dynamic_block_quant_large_blocksize_kernel.h | 67-138 | 使用 int64_t 成员变量 |
| S2 | ✅ 安全 | dynamic_block_quant_single_row_kernel.h | 63-70 | 使用 int64_t 成员变量 |

**统计**: 🔴 高风险 3 项 | 🟡 中风险 7 项 | ✅ 安全 2 项

---

## 详细风险分析

### R1: small_blocksize 路径 xTotalNum uint32_t 截断 🔴

**文件**: `op_kernel/arch35/dynamic_block_quant_small_blocksize_kernel.h`  
**行号**: 337  
**代码**:
```cpp
uint32_t xTotalNum = rowNum * colNum;
```

**风险分析**:
- `rowNum` 和 `colNum` 均为 `int32_t` 类型（见行 96-101）
- 表达式在 int32_t 范围内计算，然后转换为 uint32_t
- 对于 shape `[4096, 1280000]`：
  - `rowNum * colNum = 4096 * 1280000 = 5,242,880,000`
  - **超过 INT32_MAX (2,147,483,647)**，发生溢出
  - 转换为 uint32_t 后值为 `948,917,760`（错误值）

**触发条件**: `rowNum * colNum > INT32_MAX`  
**影响**: 总元素数量计算错误，导致后续循环次数和数据处理错误

**修复建议**:
```cpp
int64_t xTotalNum = (int64_t)rowNum * colNum;
```

---

### R2: small_blocksize 路径 coreRowNum_ int32_t 成员变量 🔴

**文件**: `op_kernel/arch35/dynamic_block_quant_small_blocksize_kernel.h`  
**行号**: 96-101  
**代码**:
```cpp
int32_t coreRowNum_;
int32_t coreColNum_;
int32_t rowUbNum_;
int32_t colUbNum_;
int32_t rowUbBlockNum_;
int32_t colUbBlockNum_;
```

**风险分析**:
- 这些成员变量使用 `int32_t` 存储行数和列数
- 对于超大 shape，某些值可能超过 INT32_MAX
- 例如：`coreRowNum_ = batchNum * rowNum`，如果 `batchNum = 1000`, `rowNum = 4096`：
  - `coreRowNum_ = 4,096,000`，**未溢出**
- 但如果 `batchNum = 1000000`, `rowNum = 4096`：
  - `coreRowNum_ = 4,096,000,000 > INT32_MAX`，**溢出**

**触发条件**: `batchNum * rowNum > INT32_MAX`  
**影响**: 行数/列数截断，导致循环次数和数据处理错误

**缓解因素**: 实际使用中，batchNum 通常不会如此之大

**修复建议**: 将关键成员变量改为 `int64_t`

---

### R3: large_blocksize 路径 xTotalNum uint32_t 截断 🔴

**文件**: `op_kernel/arch35/dynamic_block_quant_large_blocksize_kernel.h`  
**行号**: 407  
**代码**:
```cpp
uint32_t xTotalNum = rowNum * blockColNum;
```

**风险分析**:
- 与 R1 相同的根因
- `rowNum` 和 `blockColNum` 均为 `int64_t`，但结果截断为 `uint32_t`
- 对于 shape `[4096, 1280000]`：
  - `rowNum * blockColNum` 可能超过 UINT32_MAX

**触发条件**: `rowNum * blockColNum > UINT32_MAX`  
**影响**: 总元素数量计算错误

**修复建议**:
```cpp
int64_t xTotalNum = rowNum * blockColNum;
```

---

### R4: small_blocksize 路径 DataCopyExtParams srcStride uint32_t 🟡

**文件**: `op_kernel/arch35/dynamic_block_quant_small_blocksize_kernel.h`  
**行号**: 345  
**代码**:
```cpp
DataCopyExtParams copyParams = {
    static_cast<uint16_t>(rowNum), 
    static_cast<uint32_t>(colNum * sizeof(T)),
    static_cast<uint32_t>((colNum_ - colNum) * sizeof(T)),  // srcStride
    0, 0
};
```

**风险分析**:
- `srcStride` 字段类型为 `uint32_t`
- 对于 shape `[4096, 1280000]`，`colNum_ = 1280000`
- `srcStride = (colNum_ - colNum) * sizeof(T)`
- 假设 `T = float16` (2 bytes)：
  - `srcStride = 1280000 * 2 = 2,560,000`
  - **未溢出**
- 但如果 `colNum_` 更大（如 `2,147,483,648`）：
  - `srcStride = 2,147,483,648 * 2 = 4,294,967,296 > UINT32_MAX`
  - **溢出**

**触发条件**: `colNum * sizeof(T) > UINT32_MAX`  
**影响**: DataCopy 的 stride 参数截断

**修复建议**: 检查 stride 是否超过 UINT32_MAX，如果超过需要分多次搬运

---

### R5: small_blocksize 路径 DataCopyExtParams dstStride uint32_t 🟡

**文件**: `op_kernel/arch35/dynamic_block_quant_small_blocksize_kernel.h`  
**行号**: 365  
**代码**:
```cpp
DataCopyExtParams outCopyParams = {
    static_cast<uint16_t>(rowNum), 
    static_cast<uint32_t>(colNum * sizeof(U)),
    0, 
    static_cast<uint32_t>((colNum_ - colNum) * sizeof(U)),  // dstStride
    0
};
```

**风险分析**:
- 与 R4 类似
- `dstStride` 字段类型为 `uint32_t`

**触发条件**: `colNum * sizeof(U) > UINT32_MAX`  
**影响**: DataCopy 的 stride 参数截断

**修复建议**: 同 R4

---

### R6: large_blocksize 路径 DataCopyExtParams srcStride uint32_t 🟡

**文件**: `op_kernel/arch35/dynamic_block_quant_large_blocksize_kernel.h`  
**行号**: 396  
**代码**:
```cpp
DataCopyExtParams copyParams = {
    static_cast<uint16_t>(rowNum), 
    static_cast<uint32_t>(blockColNum * sizeof(T)),
    static_cast<uint32_t>((colNum_ - blockColNum) * sizeof(T)),  // srcStride
    0, 0
};
```

**风险分析**:
- 与 R4 类似

**触发条件**: `colNum * sizeof(T) > UINT32_MAX`  
**影响**: DataCopy 的 stride 参数截断

**修复建议**: 同 R4

---

### R7: large_blocksize 路径 DataCopyExtParams dstStride uint32_t 🟡

**文件**: `op_kernel/arch35/dynamic_block_quant_large_blocksize_kernel.h`  
**行号**: 529  
**代码**:
```cpp
DataCopyExtParams outCopyParams = {
    static_cast<uint16_t>(rowNum), 
    static_cast<uint32_t>(colNum * sizeof(U)), 
    0, 
    static_cast<uint32_t>((colNum_ - colNum) * sizeof(U)),  // dstStride
    0
};
```

**风险分析**:
- 与 R4、R5 类似

**触发条件**: `colNum * sizeof(U) > UINT32_MAX`  
**影响**: DataCopy 的 stride 参数截断

**修复建议**: 同 R4

---

### R8: single_row 路径 DataCopyExtParams srcStride uint32_t 🟡

**文件**: `op_kernel/arch35/dynamic_block_quant_single_row_kernel.h`  
**行号**: 227  
**代码**:
```cpp
DataCopyExtParams dataCopyExtParams = {
    static_cast<uint16_t>(rowSize), 
    static_cast<uint32_t>(colSize * sizeof(IN_TYPE)),
    static_cast<uint32_t>((tilingData_->colNum - colSize) * sizeof(IN_TYPE)),  // srcStride
    static_cast<uint32_t>(0), 0
};
```

**风险分析**:
- 与 R4-R7 类似

**触发条件**: `colNum * sizeof(IN_TYPE) > UINT32_MAX`  
**影响**: DataCopy 的 stride 参数截断

**修复建议**: 同 R4

---

### R9: single_row 路径 DataCopyExtParams dstStride uint32_t 🟡

**文件**: `op_kernel/arch35/dynamic_block_quant_single_row_kernel.h`  
**行号**: 261  
**代码**:
```cpp
DataCopyExtParams dataCopyExtParams = {
    static_cast<uint16_t>(rowSize), 
    static_cast<uint32_t>(colSize * sizeof(OUT_TYPE)), 0,
    static_cast<uint32_t>((tilingData_->colNum - colSize) * sizeof(OUT_TYPE)),  // dstStride
    0
};
```

**风险分析**:
- 与 R4-R8 类似

**触发条件**: `colNum * sizeof(OUT_TYPE) > UINT32_MAX`  
**影响**: DataCopy 的 stride 参数截断

**修复建议**: 同 R4

---

### R10: tilingParam 成员 uint32_t 存储 🟡

**文件**: `op_host/dynamic_block_quant_tiling.cpp`  
**行号**: 348  
**代码**:
```cpp
tilingParam.rowNum = xShape.GetDim(0);
tilingParam.colNum = xShape.GetDim(xShape.GetDimNum() - 1);
```

**风险分析**:
- `tilingParam` 结构体中某些成员使用 `uint32_t` 或 `int32_t` 存储
- 如果 `rowNum` 或 `colNum` 超过 INT32_MAX，会发生截断
- 但实际使用中，shape 通常不会超过 INT32_MAX

**触发条件**: shape 维度 > INT32_MAX  
**影响**: Tiling 数据截断，导致 kernel 计算错误

**缓解因素**: 实际使用中极少出现如此大的 shape

**修复建议**: 将关键 tiling 成员改为 `int64_t`

---

## 安全项说明

### S1: large_blocksize 路径使用 int64_t 成员变量 ✅

**文件**: `op_kernel/arch35/dynamic_block_quant_large_blocksize_kernel.h`  
**行号**: 67-138  
**代码**:
```cpp
int64_t totalCoreNum_ = 0;
int64_t ubSize_ = 0;
int64_t vfLen_ = 0;
int64_t roundMode_ = 0;
int64_t dstType_ = 0;
int64_t blockSizeRow_ = 0;
int64_t blockSizeCol_ = 0;
// ... 其他成员也使用 int64_t
```

**安全原因**: 所有关键成员变量使用 `int64_t`，避免溢出

---

### S2: single_row 路径使用 int64_t 成员变量 ✅

**文件**: `op_kernel/arch35/dynamic_block_quant_single_row_kernel.h`  
**行号**: 63-70  
**代码**:
```cpp
int64_t rowCoreNum_ = 0;
int64_t colCoreNum_ = 0;
```

**安全原因**: 关键成员变量使用 `int64_t`

---

## 测试场景分析: Shape [4096, 1280000]

### 关键计算

对于输入 shape `[4096, 1280000]`：
- `rowNum = 4096`
- `colNum = 1280000`
- `rowNum * colNum = 5,242,880,000`

### 溢出判断

| 计算项 | 数值 | 是否溢出 |
|--------|------|---------|
| `rowNum * colNum` | 5,242,880,000 | ❌ **溢出** (> INT32_MAX) |
| `colNum * sizeof(T)` (T=float16) | 2,560,000 | ✅ 未溢出 |
| `colNum * sizeof(U)` (U=int8) | 1,280,000 | ✅ 未溢出 |
| `coreRowNum_` (batch=1) | 4096 | ✅ 未溢出 |

### 结论

对于 shape `[4096, 1280000]`：
- **R1, R3 (xTotalNum)**: ❌ **会触发溢出**
- **R2 (coreRowNum_)**: ✅ 不会触发（batch=1 时）
- **R4-R9 (DataCopyExtParams stride)**: ✅ 不会触发溢出
- **R10 (tilingParam)**: ✅ 不会触发溢出

---

## 根因分析

### 核心问题 1: small_blocksize 路径使用 int32_t 成员变量

**问题代码**:
```cpp
int32_t coreRowNum_;
int32_t coreColNum_;
```

**对比**: large_blocksize 和 single_row 路径使用 `int64_t`

### 核心问题 2: xTotalNum 使用 uint32_t

**问题代码**:
```cpp
uint32_t xTotalNum = rowNum * colNum;
```

**影响**: 当 `rowNum * colNum > UINT32_MAX` 时，发生溢出截断

### 核心问题 3: DataCopyExtParams stride 字段为 uint32_t

**问题代码**:
```cpp
DataCopyExtParams copyParams = {
    ...,
    static_cast<uint32_t>((colNum_ - colNum) * sizeof(T)),  // srcStride
    ...
};
```

**影响**: 当 stride 超过 UINT32_MAX 时，发生截断

---

## 修复建议汇总

### 优先级 1: 修复 xTotalNum 计算 (R1, R3)

**影响文件**:
- `dynamic_block_quant_small_blocksize_kernel.h`
- `dynamic_block_quant_large_blocksize_kernel.h`

**修复模式**:
```cpp
// 修复前
uint32_t xTotalNum = rowNum * colNum;

// 修复后
int64_t xTotalNum = (int64_t)rowNum * colNum;
```

### 优先级 2: 修复 small_blocksize 成员变量类型 (R2)

**影响文件**: `dynamic_block_quant_small_blocksize_kernel.h`

**修复建议**: 将 `coreRowNum_`, `coreColNum_` 等关键成员变量从 `int32_t` 改为 `int64_t`，与 large_blocksize 和 single_row 路径保持一致

### 优先级 3: 修复 DataCopyExtParams stride 溢出 (R4-R9)

**影响文件**:
- `dynamic_block_quant_small_blocksize_kernel.h`
- `dynamic_block_quant_large_blocksize_kernel.h`
- `dynamic_block_quant_single_row_kernel.h`

**修复建议**:
1. 在调用 DataCopy 前检查 stride 是否超过 UINT32_MAX
2. 如果超过，需要分多次搬运或使用其他策略

### 优先级 4: 修复 tilingParam 成员类型 (R10)

**影响文件**: `dynamic_block_quant_tiling.cpp`

**修复建议**: 将关键 tiling 成员从 `int32_t`/`uint32_t` 改为 `int64_t`

---

## 总结

`dynamic_block_quant` 算子存在 **3 个高风险** 和 **7 个中风险** 整数溢出问题，以及 **2 个安全项**：

### 高风险 (🔴)
- **R1, R3**: xTotalNum uint32_t 截断，对于 shape `[4096, 1280000]` **会触发溢出**
- **R2**: small_blocksize 路径使用 int32_t 成员变量

### 中风险 (🟡)
- **R4-R9**: DataCopyExtParams 的 stride 字段可能溢出（需要极大 colNum）
- **R10**: tilingParam 成员使用 uint32_t 存储

### 安全项 (✅)
- **S1**: large_blocksize 路径全面使用 int64_t 成员变量
- **S2**: single_row 路径关键成员使用 int64_t

### 根因
1. small_blocksize 路径使用 `int32_t` 成员变量，而 large_blocksize 和 single_row 使用 `int64_t`
2. `xTotalNum` 使用 `uint32_t` 存储行列乘积
3. DataCopyExtParams 的 stride 字段为 `uint32_t`

### 建议
1. **立即修复** R1、R3 的 xTotalNum 计算（shape `[4096, 1280000]` 即触发）
2. **优先修复** R2 的 small_blocksize 成员变量类型，与 large_blocksize 保持一致
3. **建议修复** R4-R9 的 DataCopyExtParams stride 问题
4. 保持 S1、S2 的良好实践，large_blocksize 和 single_row 路径的 int64_t 使用模式值得推广