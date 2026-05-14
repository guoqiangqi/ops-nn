# Regbase 编程模型概述

## 什么是 Regbase

Regbase（寄存器基）编程模型是 AscendC 的**底层微 API**（在代码中通过 `#if defined(__NPU_ARCH__)` 条件引入）。它不直接操作 `LocalTensor<T>` 对象，而是直接操作**向量寄存器**（`RegTensor<T>`）和**掩码寄存器**（`MaskReg`）。

## 核心优势：VF 指令融合

Regbase 的核心价值在于 **VF（Vector Function）指令融合**。所有操作通过 `__simd_vf__` 标记的函数执行，编译器可以将**一连续的寄存器操作融合为单条指令序列**，中间结果保留在寄存器中，无需写回 UB（Unified Buffer）。

## Membase vs Regbase 对比

### Membase（标准基础 API）

```cpp
// 每次操作都是流水线操作——结果写回 UB
AscendC::Mul(yLocal, xLocal, xLocal, n);
AscendC::PipeBarrier<PIPE_V>();  // 需要同步
AscendC::Mul(yLocal, yLocal, xLocal, n);
AscendC::PipeBarrier<PIPE_V>();  // 需要同步
AscendC::Muls(yLocal, yLocal, COEFF_A, n);
AscendC::PipeBarrier<PIPE_V>();  // 需要同步
```

### Regbase（微 API）

```cpp
// 所有操作在寄存器中融合——只在最后 Store 时写回 UB
AscendC::Reg::LoadAlign(xReg, xAddr + i * oneRepeatSize);
AscendC::Reg::Mul(yReg, xReg, xReg, mask);        // 保留在寄存器
AscendC::Reg::Mul(yReg, yReg, xReg, mask);        // 保留在寄存器
AscendC::Reg::Muls(yReg, yReg, COEFF_A, mask);    // 保留在寄存器
AscendC::Reg::Add(yReg, xReg, yReg, mask);        // 保留在寄存器
AscendC::Reg::Muls(yReg, yReg, COEFF_B, mask);    // 保留在寄存器
AscendC::Reg::Exp(yReg, yReg, mask);              // 保留在寄存器
AscendC::Reg::Adds(yReg, yReg, 1.0f, mask);       // 保留在寄存器
AscendC::Reg::Div(yReg, xReg, yReg, mask);        // 保留在寄存器
AscendC::Reg::StoreAlign(yAddr + i * oneRepeatSize, yReg, mask);  // 仅 1 次写回
```

## 适用场景

- 需要**极致 SIMD 性能**——编译器可将寄存器操作链融合
- Membase API 的单条张量操作开销过大时
- **计算密集型、逐元素向量操作**（激活函数、算术运算等）
- 愿意手动管理原始 UB 指针和同步

## 架构支持

Regbase 在较新架构上可用：`__NPU_ARCH__ == 3003, 3113, 3510, 5102`（昇腾 910B、950 系列等）。

包含路径：
```cpp
#include "kernel_operator.h"
// kernel_operator_intf.h 中条件包含:
// #if defined(__NPU_ARCH__) && ((__NPU_ARCH__ == 5102) || ...)
// #include "reg_compute/kernel_reg_compute_intf.h"
// #endif
```
