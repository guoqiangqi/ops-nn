# Activation 目录算子 Int32 溢出风险分析报告

## 1. 概述

### 1.1 分析目标
对 `activation/` 目录下所有算子进行 int32 溢出风险排查，评估在输入 tensor shape 为 `[4096, 1280000]` 或更大时，是否可能产生错误的计算结果。

### 1.2 分析范围
共扫描 activation 目录下 **70+ 个算子**，重点深入分析了以下复杂算子：

| 算子类别 | 具体算子 | 分析深度 |
|---------|---------|---------|
| Softmax 系列 | softmax_grad, softmax_v2, log_softmax_v2, confusion_softmax_grad | 完整分析 kernel + tiling |
| GELU 系列 | gelu_mul, ge_glu_v2, ge_glu_grad_v2 | 完整分析 kernel + tiling |
| GLU 系列 | swi_glu, swi_glu_grad | 完整分析 kernel + tiling |
| 其他激活函数 | erfinv, threshold_v2, relu, sigmoid, silu, mish 等 | 框架级分析 |

### 1.3 溢出检查方法论
按照以下模式系统化检查：
- **模式 A**：int32_t 乘法链溢出后赋给 int64_t
- **模式 B**：跨循环累加溢出（int32_t 累加器）
- **模式 C**：Tiling→Kernel 类型收窄（tiling 侧 uint64 → kernel struct 中 uint32）
- **模式 D**：固定大小数组越界

### 1.4 硬件约束校准
- NPU 显存上限：64GB
- FP16 下单个 tensor 最多约 3.2×10¹⁰ 个元素
- UB（Unified Buffer）大小：通常 192KB~256KB

---

## 2. 风险发现汇总

| 风险编号 | 算子 | 风险等级 | 问题描述 | 用户输入 [4096, 1280000] 是否触发 |
|---------|------|---------|---------|------|
| R1 | gelu_mul | 🟡 中 | `int32_t` 偏移计算（BigTailProcess） | ❌ 被 tiling 拒绝 |
| R2 | gelu_mul | 🟡 中 | `int32_t` 偏移计算（SmallTailProcess） | ❌ 被 tiling 拒绝 |
| R3 | gelu_mul | 🟡 中 | Tiling 数据结构 `int32_t` 字段 | ❌ 被 tiling 拒绝 |
| R4 | softmax_grad/v2 | ✅ 安全 | 全链路 `int64_t` | ✅ 安全 |
| R5 | ge_glu_v2 | ✅ 安全 | 全链路 `int64_t` | ✅ 安全 |
| R6 | swi_glu | ✅ 安全 | GM 偏移 `uint64_t` | ✅ 安全 |
| R7 | 其他激活函数 | ✅ 安全 | 标准框架调度 | ✅ 安全 |

---

## 3. 详细风险分析

### 3.1 🟡 R1: gelu_mul — BigTailProcess 偏移计算溢出风险

**文件位置**：
- Kernel: `activation/gelu_mul/op_kernel/gelu_mul.h:141-142`
- Tiling: `activation/gelu_mul/op_host/gelu_mul_tiling.h:27-31`

**问题代码**：
```cpp
// gelu_mul.h:134-142 BigTailProcess()
template <typename T>
__aicore__ inline void GeluMulND<T>::BigTailProcess() {
    int32_t loopNum = batchSize / needCoreNumber;
    int32_t loopRemain = batchSize % needCoreNumber;
    // ...
    for (int32_t i = 0; i < loopNum; i++) {
        int32_t totalOffset = i * needCoreNumber * lastDimSize + blockIdx * lastDimSize;  // ⚠️ int32_t 乘法链
        int32_t outOffset = i * needCoreNumber * d + blockIdx * d;                        // ⚠️ int32_t 乘法链
```

**Tiling 侧校验情况**：
✅ 有显式上限校验。
- `gelu_mul_tiling.cpp:91`：`OP_CHECK_IF((lastDimSize > LENGTH_1024), ...)` — lastDimSize ≤ 1024
- `gelu_mul_tiling.cpp:99`：`OP_CHECK_IF((batchSize > LENGTH_LIMIT), ...)` — batchSize ≤ 200000

**触发举例**：
- **Tiling 约束下最大值**：`batchSize=200000, lastDimSize=1024, needCoreNumber=1`
  - `totalOffset` 最大 ≈ `199999 × 1 × 1024 = 204,798,976` < `INT32_MAX(2,147,483,647)` → **安全**
- **用户输入 [4096, 1280000]**：`lastDimSize=1280000 > 1024`，**会被 tiling 拒绝**，不会进入 kernel
- **如果 tiling 校验被绕过**（如直接调用 kernel）：
  - `i=4095, needCoreNumber=1, lastDimSize=1280000`
  - `totalOffset = 4095 × 1 × 1280000 = 5,241,600,000 > INT32_MAX(2,147,483,647)`
  - 溢出后值 = `5,241,600,000 - 2³² = 946,632,704`，偏移错误

**后果**：GM 偏移错误 → 读取/写入错误的内存位置 → 数据损坏或越界访问

**修复建议**：
```cpp
// Before:
int32_t totalOffset = i * needCoreNumber * lastDimSize + blockIdx * lastDimSize;
int32_t outOffset = i * needCoreNumber * d + blockIdx * d;

// After:
int64_t totalOffset = static_cast<int64_t>(i) * needCoreNumber * lastDimSize + blockIdx * lastDimSize;
int64_t outOffset = static_cast<int64_t>(i) * needCoreNumber * d + blockIdx * d;
```

---

### 3.2 🟡 R2: gelu_mul — SmallTailProcess 偏移计算溢出风险

**文件位置**：
- `activation/gelu_mul/op_kernel/gelu_mul.h:372`
- `activation/gelu_mul/op_kernel/gelu_mul.h:389`

**问题代码**：
```cpp
// gelu_mul.h:351-398 SmallTailProcess()
template <typename T>
__aicore__ inline void GeluMulND<T>::SmallTailProcess() {
    // ...
    int32_t totalOffset = eachCoreNum * blockIdx * lastDimSize;  // ⚠️ int32_t 乘法链
    // ...
    for (int32_t i = 0; i < loopNum; i++) {
        int32_t localOffset = i * n * lastDimSize;  // ⚠️ int32_t 乘法链
```

**Tiling 侧校验情况**：
✅ 同 R1，`lastDimSize ≤ 1024`，`batchSize ≤ 200000`。

**触发分析**：
- `eachCoreNum * blockIdx * lastDimSize`：最大 ≈ `200000 × 1 × 1024 = 204,800,000` < `INT32_MAX` → 安全
- 但 `eachCoreNum`、`blockIdx`、`lastDimSize` 均为 `int32_t`，乘法链在 `int32_t` 域执行

**后果**：同 R1

**修复建议**：
```cpp
// Before:
int32_t totalOffset = eachCoreNum * blockIdx * lastDimSize;
int32_t localOffset = i * n * lastDimSize;

// After:
int64_t totalOffset = static_cast<int64_t>(eachCoreNum) * blockIdx * lastDimSize;
int64_t localOffset = static_cast<int64_t>(i) * n * lastDimSize;
```

---

### 3.3 🟡 R3: gelu_mul — Tiling 数据结构使用 int32_t

**文件位置**：
- `activation/gelu_mul/op_host/gelu_mul_tiling.h:27-31`

**问题代码**：
```cpp
BEGIN_TILING_DATA_DEF(GeluMulTilingData)
TILING_DATA_FIELD_DEF(int32_t, lastDimSize);    // ⚠️ 应为 int64_t
TILING_DATA_FIELD_DEF(int32_t, batchSize);      // ⚠️ 应为 int64_t
TILING_DATA_FIELD_DEF(int32_t, approximateMode);
TILING_DATA_FIELD_DEF(int32_t, PPMaxCalNum);
TILING_DATA_FIELD_DEF(uint32_t, needCoreNum);
END_TILING_DATA_DEF;
```

**分析**：
- `batchSize` 和 `lastDimSize` 定义为 `int32_t`，虽然当前有上限校验，但如果未来放宽约束，`batchSize × lastDimSize` 可能溢出
- 用户输入 `[4096, 1280000]`：`batchSize=4096, lastDimSize=1280000`，乘积 `5,242,880,000 > INT32_MAX`
- 对比 ge_glu_v2 的 tiling 数据结构，所有字段均使用 `int64_t`

**修复建议**：
```cpp
BEGIN_TILING_DATA_DEF(GeluMulTilingData)
TILING_DATA_FIELD_DEF(int64_t, lastDimSize);
TILING_DATA_FIELD_DEF(int64_t, batchSize);
TILING_DATA_FIELD_DEF(int64_t, approximateMode);
TILING_DATA_FIELD_DEF(int64_t, PPMaxCalNum);
TILING_DATA_FIELD_DEF(uint32_t, needCoreNum);
END_TILING_DATA_DEF;
```

---

### 3.4 ✅ R4: softmax_grad / softmax_v2 — 无显著溢出风险

**文件位置**：
- `activation/softmax_grad/op_kernel/arch35/softmax_grad_base.h`
- `activation/softmax_grad/op_host/arch35/softmax_grad_tiling.h`
- `activation/softmax_v2/op_kernel/arch35/softmax_v2_base.h`

**分析**：

| 检查项 | 结果 | 说明 |
|--------|------|------|
| Tiling 数据结构字段类型 | ✅ `int64_t` | `a`, `r`, `rAligned`, `ubFactor`, `aBlockFactor`, `totalRLen`, `totalA0Len` 等 |
| Kernel GM 偏移计算 | ✅ `int64_t` | `int64_t aGmOffset = tl_->aBlockFactor * AscendC::GetBlockIdx() * tl_->r` |
| Kernel buffer 大小计算 | ✅ `int64_t` | `int64_t ubBufferSize = tl_->ubFactor * tl_->rAligned` |
| uint16_t 类型收窄 | ✅ 安全 | `uint16_t outerLoopTimes = static_cast<uint16_t>(rowSize)` — rowSize 受 UB 约束，远小于 65535 |
| uint32_t stride | ✅ 安全 | stride 是 UB 级别跨度，受 UB 大小约束 |

**对于 [4096, 1280000] 输入**：
- Tiling 侧将数据分块到 UB 可容纳的大小
- Kernel 侧的 `int64_t` 偏移计算不会溢出
- `uint16_t` 循环变量受 UB 硬件约束保护

**结论**：✅ 安全

---

### 3.5 ✅ R5: ge_glu_v2 — 无显著溢出风险

**文件位置**：
- `activation/ge_glu_v2/op_kernel/ge_glu_v2_base.h`
- `activation/ge_glu_v2/op_host/ge_glu_v2_tiling.h`
- `activation/ge_glu_v2/op_host/ge_glu_v2_tiling.cpp`

**分析**：

| 检查项 | 结果 | 说明 |
|--------|------|------|
| Tiling 数据结构字段类型 | ✅ `int64_t` | `group`, `loopNum`, `splitSize`, `numPerCore`, `ny` 等 |
| Kernel GM 偏移 | ✅ `int64_t` | `gmXOffset = blockIdx * m_tilingData.numPerCore * m_tilingData.splitSize * 2` |
| Tiling 侧合轴累乘 | ✅ `int64_t` | `x *= inputShape.GetDim(i)` 使用 `int64_t` |
| UB 缓冲区计算 | ✅ `int64_t` | `group_ub_num = m_tilingData.group * m_tilingData.splitSize` |

**对于 [4096, 1280000] 输入**：
- `x = 4096, ny = 1280000/2 = 640000`（splitDim 处除以 2）
- `gmXOffset` 最大 ≈ `coreNum × numPerCore × splitSize × 2`，全 `int64_t` 链
- 不存在溢出风险

**结论**：✅ 安全

---

### 3.6 ✅ R6: swi_glu — 无显著溢出风险

**文件位置**：
- `activation/swi_glu/op_kernel/glu_tiling_kernel.hpp`
- `activation/swi_glu/op_host/swi_glu_tiling.h`
- `activation/swi_glu/op_host/swi_glu_tiling.cpp`

**分析**：

| 检查项 | 结果 | 说明 |
|--------|------|------|
| Tiling 数据结构 | ✅ `uint64_t` | `rowLen`, `colLen` 为 `uint64_t` |
| Kernel GM 偏移 | ✅ `uint64_t` | `totalBlockLen = rowLen * combColLen` |
| Tile offset 计算 | ✅ `uint64_t` | `offsetParam.splitVecGmOffset1 = gmRowOffset * combColLen + colIdx * baseColLen` |
| tileLength | ✅ 安全 | `uint32_t tileLength = baseRowLen * baseColLen`，受 UB 大小约束 |
| Tiling 侧合轴 | ✅ `int64_t` | `shapeBefore *= inShape.GetDim(i)` |

**对于 [4096, 1280000] 输入**：
- `rowLen = 4096, colLen = 640000`
- `totalBlockLen = 4096 × 1280000 = 5,242,880,000` — `uint64_t` 可容纳
- GM 偏移全 `uint64_t` 链

**结论**：✅ 安全

---

### 3.7 ✅ R7: 其他激活函数 — 无溢出风险

以下算子使用标准 DAG/ElementwiseSch 框架调度，偏移计算由框架保证使用 `int64_t`：

| 算子 | 框架 | 偏移类型 | 风险 |
|------|------|---------|------|
| erfinv | DAG + SIMT | `int64_t totalNum` | ✅ 安全 |
| threshold_v2 | ElementwiseSch | 框架管理 | ✅ 安全 |
| relu / relu_v2 | ElementwiseSch | 框架管理 | ✅ 安全 |
| sigmoid / sigmoid_grad | ElementwiseSch | 框架管理 | ✅ 安全 |
| silu_grad | ElementwiseSch | 框架管理 | ✅ 安全 |
| mish / mish_grad | ElementwiseSch | 框架管理 | ✅ 安全 |
| swish / swish_grad | ElementwiseSch | 框架管理 | ✅ 安全 |
| hard_swish / hard_swish_grad | ElementwiseSch | 框架管理 | ✅ 安全 |
| elu / elu_grad | ElementwiseSch | 框架管理 | ✅ 安全 |
| selu / selu_grad | ElementwiseSch | 框架管理 | ✅ 安全 |
| celu_v2 | ElementwiseSch | 框架管理 | ✅ 安全 |
| softplus / softplus_v2 | ElementwiseSch | 框架管理 | ✅ 安全 |
| leaky_relu / leaky_relu_grad | ElementwiseSch | 框架管理 | ✅ 安全 |
| hard_sigmoid / hard_sigmoid_grad | ElementwiseSch | 框架管理 | ✅ 安全 |
| hard_shrink / hard_shrink_grad | ElementwiseSch | 框架管理 | ✅ 安全 |
| log_sigmoid / logsigmoid_grad | ElementwiseSch | 框架管理 | ✅ 安全 |
| fast_gelu / fast_gelu_grad | ElementwiseSch | 框架管理 | ✅ 安全 |
| squared_relu | ElementwiseSch | 框架管理 | ✅ 安全 |
| p_relu / p_relu_grad | ElementwiseSch | 框架管理 | ✅ 安全 |
| heaviside | ElementwiseSch | 框架管理 | ✅ 安全 |
| shrink / softshrink | ElementwiseSch | 框架管理 | ✅ 安全 |
| softsign_grad | ElementwiseSch | 框架管理 | ✅ 安全 |
| hardtanh_grad | ElementwiseSch | 框架管理 | ✅ 安全 |
| gelu / gelu_v2 / gelu_grad | ElementwiseSch | 框架管理 | ✅ 安全 |
| gelu_quant | ElementwiseSch | 框架管理 | ✅ 安全 |
| glu | ElementwiseSch | 框架管理 | ✅ 安全 |
| confusion_softmax_grad | 同 softmax_grad 框架 | `int64_t` | ✅ 安全 |
| softmax_cross_entropy_with_logits | ElementwiseSch | 框架管理 | ✅ 安全 |
| log_softmax_grad | 同 softmax_grad 框架 | `int64_t` | ✅ 安全 |
| softmax_grad_ext | 同 softmax_grad 框架 | `int64_t` | ✅ 安全 |
| clipped_swiglu | 同 swi_glu 框架 | `uint64_t` | ✅ 安全 |
| swi_glu_grad | 同 swi_glu 框架 | `uint64_t` | ✅ 安全 |
| ge_glu_grad_v2 | 同 ge_glu_v2 框架 | `int64_t` | ✅ 安全 |
| fatrelu_mul | ElementwiseSch | 框架管理 | ✅ 安全 |
| threshold / threshold_grad_v2_d | ElementwiseSch | 框架管理 | ✅ 安全 |

---

## 4. 对比分析：安全 vs 风险算子的关键差异

| 特征 | 安全算子 (softmax_grad, ge_glu_v2, swi_glu) | 风险算子 (gelu_mul) |
|------|---------------------------------------------|---------------------|
| Tiling 数据结构字段类型 | `int64_t` | `int32_t` |
| Kernel GM 偏移变量类型 | `int64_t` / `uint64_t` | `int32_t` |
| 乘法链起始类型 | `int64_t` | `int32_t` |
| Shape 约束 | 无显式上限或上限很大 | `lastDimSize ≤ 1024` |

---

## 5. 结论与建议

### 5.1 总体结论
对于输入 shape `[4096, 1280000]` 或更大的场景：

1. **softmax_grad/softmax_v2、ge_glu_v2、swi_glu** 等复杂算子已使用 `int64_t`/`uint64_t` 进行偏移计算，**不存在溢出风险**
2. **gelu_mul** 的 kernel 代码使用 `int32_t` 做偏移计算，存在代码模式风险，但 tiling 侧有 `lastDimSize ≤ 1024` 的显式校验，**用户输入的 shape 会被拒绝**，实际不会触发溢出
3. 其余 60+ 个简单激活函数算子使用标准框架调度，**不存在溢出风险**

### 5.2 修复优先级

| 优先级 | 算子 | 修复内容 | 原因 |
|--------|------|---------|------|
| P2 | gelu_mul | 偏移变量 `int32_t` → `int64_t` | 消除潜在风险，支持未来约束放宽 |
| P2 | gelu_mul | Tiling 字段 `int32_t` → `int64_t` | 与 ge_glu_v2 等算子保持一致 |
| P3 | gelu_mul | 放宽 `lastDimSize ≤ 1024` 约束 | 需先完成上述修复后才能放宽 |

### 5.3 修复代码示例

**gelu_mul.h 完整修复**：
```cpp
// BigTailProcess() - line 134-167
template <typename T>
__aicore__ inline void GeluMulND<T>::BigTailProcess() {
    int32_t loopNum = batchSize / needCoreNumber;
    int32_t loopRemain = batchSize % needCoreNumber;
    if (loopRemain > 0 && blockIdx < loopRemain) {
        loopNum++;
    }
    for (int32_t i = 0; i < loopNum; i++) {
        // FIX: int32_t → int64_t
        int64_t totalOffset = static_cast<int64_t>(i) * needCoreNumber * lastDimSize + blockIdx * lastDimSize;
        int64_t outOffset = static_cast<int64_t>(i) * needCoreNumber * d + blockIdx * d;
        // ... rest unchanged
    }
}

// SmallTailProcess() - line 351-403
template <typename T>
__aicore__ inline void GeluMulND<T>::SmallTailProcess() {
    // ...
    // FIX: int32_t → int64_t
    int64_t totalOffset = static_cast<int64_t>(eachCoreNum) * blockIdx * lastDimSize;
    // ...
    for (int32_t i = 0; i < loopNum; i++) {
        // FIX: int32_t → int64_t
        int64_t localOffset = static_cast<int64_t>(i) * n * lastDimSize;
        // ... rest unchanged
    }
}
```

**gelu_mul_tiling.h 修复**：
```cpp
BEGIN_TILING_DATA_DEF(GeluMulTilingData)
TILING_DATA_FIELD_DEF(int64_t, lastDimSize);      // was int32_t
TILING_DATA_FIELD_DEF(int64_t, batchSize);        // was int32_t
TILING_DATA_FIELD_DEF(int64_t, approximateMode);  // was int32_t
TILING_DATA_FIELD_DEF(int64_t, PPMaxCalNum);      // was int32_t
TILING_DATA_FIELD_DEF(uint32_t, needCoreNum);
END_TILING_DATA_DEF;
```

---

*报告生成时间：2026-05-28*
*分析工具：code-review-int32 skill*
