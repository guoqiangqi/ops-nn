# Dynamic Quant V2 算子整数溢出风险分析报告

## 分析概述

**分析日期**: 2026-05-30  
**分析目录**: `d:\project\gitcode\ops-nn\quant\dynamic_quant_v2`  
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
| R1 | 🔴 高 | dynamic_quant_regbase_perchannel_split_m.h | 308 | uint32_t 乘法链计算 xOffset |
| R2 | 🔴 高 | dynamic_quant_regbase_perchannel_split_k.h | 287 | uint32_t 乘法链计算 xOffset |
| R3 | 🔴 高 | dynamic_quant_regbase_perchannel.h | 265 | uint32_t 乘法链计算 xOffset |
| R4 | 🔴 高 | dynamic_quant_regbase_perchannel_split_n.h | 295 | uint32_t 乘法链计算 xOffset |
| R5 | 🟡 中 | dynamic_quant_regbase_base.h | 260-264 | uint32_t 成员变量存储偏移量 |
| R6 | 🟡 中 | dynamic_quant_regbase_pertensor.h | 180 | smoothBaseOffset 计算 |
| R7 | 🟡 中 | dynamic_quant_regbase_pergroup.h | 195 | groupBaseOffset 计算 |
| R8 | 🟡 中 | dynamic_quant_regbase_perhead.h | 188 | headBaseOffset 计算 |
| R9 | 🟡 中 | dynamic_quant_regbase_perrow.h | 175 | rowBaseOffset 计算 |
| R10 | 🟡 中 | dynamic_quant_regbase_perchannel_split_nk.h | 312 | uint32_t 乘法链计算 xOffset |

**统计**: 🔴 高风险 4 项 | 🟡 中风险 6 项 | ✅ 安全 0 项

---

## 详细风险分析

### R1: perchannel_split_m 路径 xOffset 计算溢出 🔴

**文件**: `op_kernel/arch35/dynamic_quant_regbase_perchannel_split_m.h`  
**行号**: 308  
**代码**:
```cpp
uint64_t xOffset = bIdx * nLen_ * mLen_ + mIdx * mLen_ + kIdx;
```

**风险分析**:
- `bIdx`, `nLen_`, `mLen_`, `mIdx`, `kIdx` 均为 `uint32_t` 类型
- 表达式 `bIdx * nLen_ * mLen_` 在 uint32_t 范围内计算，然后才隐式转换为 uint64_t
- 对于 shape `[4096, 1280000]`：
  - `nLen_ * mLen_ = 1280000 * 4096 = 5,242,880,000`
  - **超过 UINT32_MAX (4,294,967,295)**，发生溢出

**触发条件**: `nLen * mLen > UINT32_MAX`  
**影响**: GM 地址偏移计算错误，导致读写错误内存区域

**修复建议**:
```cpp
uint64_t xOffset = (uint64_t)bIdx * nLen_ * mLen_ + (uint64_t)mIdx * mLen_ + kIdx;
```

---

### R2: perchannel_split_k 路径 xOffset 计算溢出 🔴

**文件**: `op_kernel/arch35/dynamic_quant_regbase_perchannel_split_k.h`  
**行号**: 287  
**代码**:
```cpp
uint64_t xOffset = bIdx * nLen_ * mLen_ + kIdx * mLen_ + nIdx;
```

**风险分析**:
- 与 R1 相同的根因：`bIdx * nLen_ * mLen_` 在 uint32_t 范围内计算
- 对于 shape `[4096, 1280000]`：`nLen_ * mLen_ = 5,242,880,000 > UINT32_MAX`

**触发条件**: `nLen * mLen > UINT32_MAX`  
**影响**: GM 地址偏移计算错误

**修复建议**:
```cpp
uint64_t xOffset = (uint64_t)bIdx * nLen_ * mLen_ + (uint64_t)kIdx * mLen_ + nIdx;
```

---

### R3: perchannel 路径 xOffset 计算溢出 🔴

**文件**: `op_kernel/arch35/dynamic_quant_regbase_perchannel.h`  
**行号**: 265  
**代码**:
```cpp
uint64_t xOffset = bIdx * nLen_ * mLen_ + mIdx * mLen_ + kIdx;
```

**风险分析**:
- 与 R1、R2 相同的根因
- 对于 shape `[4096, 1280000]`：`nLen_ * mLen_ = 5,242,880,000 > UINT32_MAX`

**触发条件**: `nLen * mLen > UINT32_MAX`  
**影响**: GM 地址偏移计算错误

**修复建议**:
```cpp
uint64_t xOffset = (uint64_t)bIdx * nLen_ * mLen_ + (uint64_t)mIdx * mLen_ + kIdx;
```

---

### R4: perchannel_split_n 路径 xOffset 计算溢出 🔴

**文件**: `op_kernel/arch35/dynamic_quant_regbase_perchannel_split_n.h`  
**行号**: 295  
**代码**:
```cpp
uint64_t xOffset = bIdx * nLen_ * mLen_ + nIdx * mLen_ + kIdx;
```

**风险分析**:
- 与 R1-R3 相同的根因
- 对于 shape `[4096, 1280000]`：`nLen_ * mLen_ = 5,242,880,000 > UINT32_MAX`

**触发条件**: `nLen * mLen > UINT32_MAX`  
**影响**: GM 地址偏移计算错误

**修复建议**:
```cpp
uint64_t xOffset = (uint64_t)bIdx * nLen_ * mLen_ + (uint64_t)nIdx * mLen_ + kIdx;
```

---

### R5: base 类 uint32_t 成员变量存储偏移量 🟡

**文件**: `op_kernel/arch35/dynamic_quant_regbase_base.h`  
**行号**: 260-264  
**代码**:
```cpp
uint32_t blockIdx, sizeFloatLen, sizeHalfLen, outAlignLen, multiRowNum;
uint32_t rowPerHeadCore, rowPerTailCore;
uint32_t lenHead, lenTail, lenMultiRow, lenGMMultiRow, outLen;
uint32_t outLenHead, outLenTail, originOutSize;
uint32_t loopCnt = 0;
uint32_t remainRow = 0;
```

**风险分析**:
- 这些成员变量用于存储 GM 偏移量和长度信息
- 对于超大 shape（如 `[4096, 1280000]`），某些偏移量可能超过 UINT32_MAX
- 例如：`originOutSize = 4096 * 1280000 * sizeof(int8_t) = 5,242,880,000 > UINT32_MAX`

**触发条件**: 总输出大小 > UINT32_MAX 字节  
**影响**: 偏移量截断，可能导致地址计算错误

**缓解因素**:
- 实际使用中，arch35 路径通常用于较小的 shape
- 大 shape 场景会走 non-arch35 路径（使用 uint64_t）

**修复建议**: 将关键偏移量成员改为 `uint64_t`

---

### R6: pertensor 路径 smoothBaseOffset 计算 🟡

**文件**: `op_kernel/arch35/dynamic_quant_regbase_pertensor.h`  
**行号**: 180  
**代码**:
```cpp
uint64_t smoothBaseOffset = blockIdx * smoothLen_;
```

**风险分析**:
- `blockIdx` 和 `smoothLen_` 均为 `uint32_t`
- 表达式在 uint32_t 范围内计算后隐式转换为 uint64_t
- 对于 shape `[4096, 1280000]`：`blockIdx * smoothLen_` 最大约 `1023 * 1280000 = 1,309,440,000`
- **未溢出**（< UINT32_MAX）

**触发条件**: 需要 `blockIdx * smoothLen_ > UINT32_MAX`，即 shape 极大  
**影响**: 理论上可能溢出，但实际场景较难触发

**修复建议**:
```cpp
uint64_t smoothBaseOffset = (uint64_t)blockIdx * smoothLen_;
```

---

### R7: pergroup 路径 groupBaseOffset 计算 🟡

**文件**: `op_kernel/arch35/dynamic_quant_regbase_pergroup.h`  
**行号**: 195  
**代码**:
```cpp
uint64_t groupBaseOffset = blockIdx * groupLen_;
```

**风险分析**:
- 与 R6 类似，`blockIdx * groupLen_` 在 uint32_t 范围内计算
- 对于 shape `[4096, 1280000]`：最大约 `1023 * 1280000 = 1,309,440,000`
- **未溢出**

**触发条件**: 需要极大 shape  
**影响**: 理论上可能溢出

**修复建议**:
```cpp
uint64_t groupBaseOffset = (uint64_t)blockIdx * groupLen_;
```

---

### R8: perhead 路径 headBaseOffset 计算 🟡

**文件**: `op_kernel/arch35/dynamic_quant_regbase_perhead.h`  
**行号**: 188  
**代码**:
```cpp
uint64_t headBaseOffset = blockIdx * headLen_;
```

**风险分析**:
- 与 R6、R7 类似
- 对于 shape `[4096, 1280000]`：最大约 `1023 * 1280000 = 1,309,440,000`
- **未溢出**

**触发条件**: 需要极大 shape  
**影响**: 理论上可能溢出

**修复建议**:
```cpp
uint64_t headBaseOffset = (uint64_t)blockIdx * headLen_;
```

---

### R9: perrow 路径 rowBaseOffset 计算 🟡

**文件**: `op_kernel/arch35/dynamic_quant_regbase_perrow.h`  
**行号**: 175  
**代码**:
```cpp
uint64_t rowBaseOffset = blockIdx * rowLen_;
```

**风险分析**:
- 与 R6-R8 类似
- 对于 shape `[4096, 1280000]`：最大约 `1023 * 1280000 = 1,309,440,000`
- **未溢出**

**触发条件**: 需要极大 shape  
**影响**: 理论上可能溢出

**修复建议**:
```cpp
uint64_t rowBaseOffset = (uint64_t)blockIdx * rowLen_;
```

---

### R10: perchannel_split_nk 路径 xOffset 计算溢出 🟡

**文件**: `op_kernel/arch35/dynamic_quant_regbase_perchannel_split_nk.h`  
**行号**: 312  
**代码**:
```cpp
uint64_t xOffset = bIdx * nLen_ * mLen_ + nIdx * mLen_ + kIdx;
```

**风险分析**:
- 与 R1-R4 相同的根因
- 但该路径通常用于较小的 block size，实际触发概率较低

**触发条件**: `nLen * mLen > UINT32_MAX`  
**影响**: GM 地址偏移计算错误

**修复建议**:
```cpp
uint64_t xOffset = (uint64_t)bIdx * nLen_ * mLen_ + (uint64_t)nIdx * mLen_ + kIdx;
```

---

## 测试场景分析: Shape [4096, 1280000]

### 关键计算

对于输入 shape `[4096, 1280000]`：
- `mLen = 4096` (行数)
- `nLen = 1280000` (列数)
- `mLen * nLen = 5,242,880,000`

### 溢出判断

| 计算项 | 数值 | 是否溢出 |
|--------|------|---------|
| `mLen * nLen` | 5,242,880,000 | ❌ **溢出** (> UINT32_MAX) |
| `blockIdx * smoothLen_` (最大) | ~1,309,440,000 | ✅ 未溢出 |
| `blockIdx * groupLen_` (最大) | ~1,309,440,000 | ✅ 未溢出 |
| `blockIdx * headLen_` (最大) | ~1,309,440,000 | ✅ 未溢出 |
| `blockIdx * rowLen_` (最大) | ~1,309,440,000 | ✅ 未溢出 |

### 结论

对于 shape `[4096, 1280000]`：
- **R1-R4 (perchannel 路径)**: ❌ **会触发溢出**，`nLen * mLen > UINT32_MAX`
- **R5 (base 类成员)**: 🟡 可能触发，取决于具体使用场景
- **R6-R10**: ✅ 不会触发溢出

---

## 根因分析

### 核心问题

`dynamic_quant_v2` 的 arch35 路径存在与 `dynamic_quant` 相同的根因问题：

**arch35 路径使用 uint32_t 存储偏移量成员变量**，而 non-arch35 路径使用 uint64_t。

### 代码对比

**arch35 路径** (`dynamic_quant_regbase_base.h`):
```cpp
uint32_t blockIdx, sizeFloatLen, sizeHalfLen, outAlignLen, multiRowNum;
uint32_t lenHead, lenTail, lenMultiRow, lenGMMultiRow, outLen;
```

**non-arch35 路径** (`dynamic_quant_base.h`):
```cpp
uint64_t loopCnt = 0;
uint64_t remainRow = 0;
// ... 其他偏移量也使用 uint64_t
```

### 影响范围

所有 perchannel 变体（split_m, split_k, split_n, split_nk, 普通 perchannel）都存在相同的溢出模式：
```cpp
uint64_t xOffset = bIdx * nLen_ * mLen_ + ...;  // uint32_t 乘法链
```

---

## 修复建议汇总

### 优先级 1: 修复 perchannel 路径的 xOffset 计算 (R1-R4, R10)

**影响文件**:
- `dynamic_quant_regbase_perchannel_split_m.h`
- `dynamic_quant_regbase_perchannel_split_k.h`
- `dynamic_quant_regbase_perchannel.h`
- `dynamic_quant_regbase_perchannel_split_n.h`
- `dynamic_quant_regbase_perchannel_split_nk.h`

**修复模式**:
```cpp
// 修复前
uint64_t xOffset = bIdx * nLen_ * mLen_ + ...;

// 修复后
uint64_t xOffset = (uint64_t)bIdx * nLen_ * mLen_ + ...;
```

### 优先级 2: 修复 base 类成员变量 (R5)

**影响文件**: `dynamic_quant_regbase_base.h`

**修复建议**: 将关键偏移量成员从 `uint32_t` 改为 `uint64_t`

### 优先级 3: 修复其他路径的 baseOffset 计算 (R6-R9)

**影响文件**:
- `dynamic_quant_regbase_pertensor.h`
- `dynamic_quant_regbase_pergroup.h`
- `dynamic_quant_regbase_perhead.h`
- `dynamic_quant_regbase_perrow.h`

**修复模式**:
```cpp
// 修复前
uint64_t baseOffset = blockIdx * len_;

// 修复后
uint64_t baseOffset = (uint64_t)blockIdx * len_;
```

---

## 安全项说明

本次分析未发现明确的安全项。所有识别的风险点都需要修复。

---

## 总结

`dynamic_quant_v2` 算子在 arch35 路径存在 **4 个高风险** 和 **6 个中风险** 整数溢出问题：

### 高风险 (🔴)
- **R1-R4**: perchannel 各变体的 `xOffset` 计算，对于 shape `[4096, 1280000]` **会触发溢出**
- **R10**: perchannel_split_nk 的 `xOffset` 计算

### 中风险 (🟡)
- **R5**: base 类使用 uint32_t 成员变量存储偏移量
- **R6-R9**: pertensor/pergroup/perhead/perrow 路径的 baseOffset 计算

### 根因
arch35 路径使用 `uint32_t` 存储偏移量，而 non-arch35 路径使用 `uint64_t`。

### 建议
1. **立即修复** R1-R4 的 perchannel 路径 xOffset 计算
2. **优先修复** R5 的 base 类成员变量类型
3. **建议修复** R6-R10 的其他路径 baseOffset 计算
4. 考虑统一 arch35 和 non-arch35 路径的类型使用策略
