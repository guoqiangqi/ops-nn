# DynamicMxQuantWithDualAxis 代码Review报告

**日期**: 2026-04-03
**分支**: DynamicMxQuantWithDualAxis2604
**Review范围**: 算子全量代码（op_kernel、op_host、op_graph）

---

## 一、高优先级问题（潜在Bug/功能缺陷）

### 1. InferShape 日志打印错误

**文件**: `op_host/dynamic_mx_quant_with_dual_axis_infershape.cpp:110`

**问题描述**: mxscale2 的日志实际打印的是 `scaleShape1`，属于 copy-paste bug。虽然不影响运行结果，但调试时会给出误导信息。

**现有代码**:
```cpp
OP_LOGD(
    context->GetNodeName(), "x shape is : %s, mxscale2 shape is %s.", Shape2String(*xShape).c_str(),
    Shape2String(*scaleShape1).c_str());  // 应该是 scaleShape2
```

**修复建议**: 改为 `Shape2String(*scaleShape2).c_str()`。

---

### 2. `FLOAT_OVERFLOW_MODE_CTRL` 宏重复定义

**文件**:
- `op_kernel/dynamic_mx_quant_with_dual_axis.cpp:19`
- `op_kernel/arch35/dynamic_mx_quant_with_dual_axis_base.h:19`

**问题描述**: `#define FLOAT_OVERFLOW_MODE_CTRL 60` 在两个文件中分别定义。由于 `.cpp` include 了 `base.h`，会导致**宏重定义编译警告**。

**修复建议**: 只在 `base.h` 中保留定义，删除 `.cpp` 中的重复定义。

---

### 3. `CopyIn` 不必要的全 buffer 清零（性能问题）

**文件**: `op_kernel/arch35/dynamic_mx_quant_with_dual_axis_base.h:2084`

**问题描述**: `Process()` 函数中 `dimNeg1IsOdd` 取决于 `ubRowLenTail_ < ubRowLen_`，这是一个**对所有迭代都相同的常量值**。当 dimNeg1 不是 blockW 的整数倍时，**每次迭代**（包括非尾块）都会进入 `CopyIn` 的清零路径：

```cpp
// Process() 中
int64_t dimNeg1IsOdd = ubRowLenTail_ < ubRowLen_;  // 全局常量，非按块判断
ProcessOneLoop(calcCol, calcRow, xUbOffset, scale1Offset, scale2Offset, dimNeg1IsOdd);
```

```cpp
// CopyIn() 中
if (dimNeg1IsOdd) {
    Duplicate<xDtype>(xLocal, static_cast<xDtype>(0), inBufferSize_ / sizeof(xDtype));
    // ... V_MTE2 同步
}
```

非尾块不需要清零，DataCopyPad 会完整填充 buffer。当前写法会为非尾块带来 `Duplicate` 清零 + `V_MTE2` 同步的额外开销。

**修复建议**: 改为判断当前块是否为 -1 轴的尾块：

```cpp
int64_t isNeg1TailBlock = ((blockOffset_ + i) % tilingData_->dimNeg1BlockNum == tilingData_->dimNeg1BlockNum - 1)
                           && (ubRowLenTail_ < ubRowLen_);
ProcessOneLoop(calcCol, calcRow, xUbOffset, scale1Offset, scale2Offset, isNeg1TailBlock);
```

---

## 二、中优先级问题（代码质量）

### 4. 拼写错误

| 文件 | 行号 | 原文 | 应改为 |
|------|------|------|--------|
| `op_host/dynamic_mx_quant_with_dual_axis_tiling.cpp` | 506 | `mxQunatTiling` | `mxQuantTiling` |
| `op_kernel/arch35/dynamic_mx_quant_with_dual_axis_base.h` | 177 | `// base varible` | `// base variable` |

---

### 5. 未使用的局部变量

**文件**: `op_kernel/arch35/dynamic_mx_quant_with_dual_axis_base.h` — `ComputeY2ToFP4` 函数（行1762-1770）

**问题描述**: 以下变量声明了但从未使用，可能是从 `ComputeFP4FromHalf` 重构时遗留的：

```cpp
MicroAPI::MaskReg zeroMask;       // 未使用
MicroAPI::MaskReg specialMask;    // 未使用
MicroAPI::MaskReg negInfMask;     // 未使用

MicroAPI::RegTensor<int32_t> negZero;       // Duplicate了但未在循环中使用
MicroAPI::RegTensor<int32_t> maxExpFP32;    // 未使用
MicroAPI::RegTensor<int32_t> exp0FP32;      // 未使用
MicroAPI::RegTensor<int32_t> exp1FP32;      // 未使用
```

**修复建议**: 删除这些变量声明和 `MicroAPI::Duplicate(negZero, NEG_ZERO)` 调用。

---

### 6. 未使用的成员变量

**文件**: `op_kernel/arch35/dynamic_mx_quant_with_dual_axis_base.h:205`

```cpp
bool scaleNeedsPad_ = false;  // 声明但从未被赋值或读取
```

**修复建议**: 直接删除。

---

### 7. `dataLen` 参数未使用

**问题描述**: 以下函数都接收 `dataLen` 参数但**函数体内从未引用**：

- `ComputeAll`
- `ComputeScaleOcp`
- `ComputeScaleCublas`
- `ComputeScaleDynamicDefault`
- `ComputeScaleDynamicCustom`
- `ComputeYVf`
- `ComputeY1ToFP4`
- `ComputeY1ToFP8`
- `ComputeY2ToFP4`
- `ComputeY2ToFP8`

函数内部使用的是硬编码的 `ubRowLen_`（256）和寄存器级 MicroAPI 操作。

**修复建议**: 确认 `dataLen` 是否有遗留用途，如无则清理掉。

---

### 8. Copyright 年份不一致

**文件**: `op_kernel/arch35/dynamic_mx_quant_with_dual_axis_tilingdata.h:2`

该文件标注 `Copyright (c) 2026`，其他所有文件均为 `2025`。建议统一。

---

### 9. `ComputeAll` 中 `if constexpr` 缩进不一致

**文件**: `op_kernel/arch35/dynamic_mx_quant_with_dual_axis_base.h:326-393`

```cpp
        if constexpr (scaleAlg == 0) {
        ComputeScaleOcp(...)     // ← 缺少4空格缩进
        } else if constexpr (scaleAlg == 1) {
        ComputeScaleCublas(...)  // ← 同上
        } else if constexpr (scaleAlg == 2) {
        // ...
        }
```

**修复建议**: 函数调用体应相对 `if` 语句增加一级缩进。

---

## 三、低优先级问题（建议性改进）

### 10. `mode` 模板参数始终为 0

**文件**: `op_host/dynamic_mx_quant_with_dual_axis_tiling.cpp:440`

```cpp
mode_ = 0;
```

`TPL_MODE_1` 在 `struct.h` 中声明但从未被使用。如果短期内没有使用计划，建议移除或添加注释说明预留用途。

---

### 11. 脆弱的相对 include 路径

**文件**: `op_host/dynamic_mx_quant_with_dual_axis_infershape.cpp:22`

```cpp
#include "../../../foreach/foreach_utils/op_host/common_dtype.h"
```

跨越3层目录的相对路径非常脆弱，目录结构变化会导致编译失败。建议使用更稳定的 include path。

---

### 12. 代码重复度高

4个 ComputeScale 函数（`Ocp`、`Cublas`、`DynamicDefault`、`DynamicCustom`）结构高度相似：

- 循环 blockCount 次处理 -1 轴 scale
- 循环后处理 -2 轴 scale
- 交织搬出

其中 `Cublas` 和 `DynamicCustom` 几乎一模一样（仅 `invDtypeMax_` vs `invDstTypeMax_` 和 subnormal 处理差异）。如果后续需要新增 scale 算法，建议考虑模板化或函数拆分来减少重复代码。

---

### 13. FP4 模式下 outBuffer 分配偏大

**文件**: `op_kernel/arch35/dynamic_mx_quant_with_dual_axis_base.h:2031`

```cpp
int64_t outBufferSize = ubRowLen_ * ubRowCount_;  // 按 FP8 算的
```

FP4 每个元素只需 0.5 byte，实际只需一半空间。当前分配 2 倍于 FP4 所需的 buffer，增加了 UB 内存压力。

---

### 14. `dstTypeMax` 路径划分建议补充注释

**文件**: `op_host/dynamic_mx_quant_with_dual_axis_tiling.cpp:156-162`

当前校验逻辑接受 `0` 或 `[6, 12]`，但 kernel 端 `InitParams` 只对 `0.0/6.0/7.0` 做了 `addValueBit_` 初始化，`8.0-12.0` 走 `ComputeScaleDynamicCustom` 路径。逻辑正确，但建议在注释中明确说明 Default 和 Custom 路径的 dstTypeMax 划分逻辑，便于后续维护。

---

## 四、总结

| 优先级 | 问题数 | 关键点 |
|--------|--------|--------|
| **高** | 3 | infershape日志bug、宏重定义、CopyIn性能浪费 |
| **中** | 6 | 拼写错误、未使用变量/参数、缩进、Copyright |
| **低** | 5 | 代码重复、buffer过大、死代码清理 |

### 最需要修复的3个问题

1. **`infershape.cpp:110`** 日志 bug → 1行改动
2. **`base.h`** 中 `FLOAT_OVERFLOW_MODE_CTRL` 宏重复 → 删一处
3. **`Process()`** 中 `dimNeg1IsOdd` 应按当前块判断是否为尾块 → 避免不必要的全 buffer 清零，提升性能
