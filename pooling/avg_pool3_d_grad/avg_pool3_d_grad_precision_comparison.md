# avg_pool3_d_grad float32 精度对比：非arch35 vs arch35 SIMD vs arch35 SIMT

## 1. 概述

| 实现路径 | 关键文件 | 核心特征 |
|----------|----------|----------|
| 非arch35 向量 | `avg_pool3_d_grad_no_cast.h`, `avg_pool3_d_grad_normal.h`, `avg_pool3_d_grad_scatter.h` | `Muls` 乘倒数 |
| arch35 SIMD 向量 (NCDHW) | `arch35/avg_pool3_d_grad_base.h`, `arch35/avg_pool3_d_grad_ncdhw_kernel.h` | `Div<PRECISION_0ULP>` 真除法 |
| arch35 SIMD 向量 (NDHWC) | `arch35/avg_pool3_d_grad_base.h`, `arch35/avg_pool3_d_grad_ndhwc_kernel.h` | `GradientAccBigC`: 默认 `Div`；`DoMulCNdhwc`: `PRECISION_0ULP` |
| arch35 SIMT 标量 | `arch35/avg_pool3_d_grad_simt.h` | C++ `operator/` IEEE 754 |

---

## 2. 除法方法对比（核心差异）

### 非arch35：乘倒数

```cpp
// avg_pool3_d_grad_base.h:159-165
mulsFactor = (float)1.0 / static_cast<float>(divisorOverride);  // 预计算倒数

// avg_pool3_d_grad_no_cast.h:141
Muls(inputGradUb, outputGradUb, mulsFactor, count);  // 每个元素乘倒数
```

- 两步舍入：① `1.0f / N` 计算倒数有1次舍入误差，② `grad * mulsFactor` 乘法有1次舍入误差
- 同一池化窗口内所有元素共享同一个有偏倒数，误差具有**系统性偏差**
- 总误差：~1 ULP

### arch35 SIMD 向量 (NCDHW)：0-ULP 真除法

```cpp
// arch35/avg_pool3_d_grad_base.h:68-69
constexpr DivSpecificMode divHighPrecisionMode = {
    MaskMergeMode::ZEROING, true, DivAlgo::PRECISION_0ULP_FTZ_TRUE};

// arch35/avg_pool3_d_grad_base.h:206-208
Cast<float, int32_t, castTraitI32F32>(divisorCastReg, divisorReg, pregRes);
Div<float, &divHighPrecisionMode>(divisorResReg, gradReg, divisorCastReg, pregRes);
```

- 硬件保证 0-ULP 精度，单次舍入
- 每个元素独立除法，无系统性偏差
- 总误差：≤0.5 ULP

### arch35 SIMD 向量 (NDHWC)：内部不一致

```cpp
// GradientAccBigC (ndhwc_kernel.h:59) — 默认 Div，未指定精度模式
MicroAPI::Div(divisorResReg, gradReg, divisorCastReg, pregRes);

// DoMulCNdhwc 调用 base GradientAcc — 使用 PRECISION_0ULP
MicroAPI::Div<float, &divHighPrecisionMode>(divisorResReg, gradReg, divisorCastReg, pregRes);
```

- `GradientAccBigC`（单通道处理）：默认除法，精度未指定
- `DoMulCNdhwc`（多通道并发）：0-ULP 真除法
- 同一 NDHWC 内核内，精度取决于通道数走哪条路径

### arch35 SIMT 标量：IEEE 754 除法

```cpp
// arch35/avg_pool3_d_grad_simt.h:140-143
*gradient += static_cast<ACC_VALUE_T>(xDataSlice[pwIdx])
           / static_cast<ACC_VALUE_T>(divideFactor);
```

- 标准 IEEE 754 binary32 除法，正确舍入
- 总误差：≤0.5 ULP

### 除法精度排序

```
arch35 SIMD NCDHW (0-ULP) ≈ arch35 SIMT (IEEE 754) > 非arch35 (乘倒数, ~1 ULP)
```

---

## 3. 累加方式对比

| 维度 | 非arch35 | arch35 SIMD 向量 | arch35 SIMT 标量 |
|------|----------|------------------|------------------|
| **累加类型** | float32 | float32 | float32（寄存器） |
| **累加位置** | UB buffer 或 GM workspace | UB 本地内存（scatter/gather） | 线程局部寄存器 |
| **累加顺序** | 按向量化批次 | 按向量化批次（w→hw→dhw） | 顺序遍历 (d,h,w) |
| **Atomic 操作** | overlap 时使用 `SetAtomicAdd<float>()` | 无 | 无 |
| **确定性** | overlap + atomic 可能非确定性 | 完全确定性 | 完全确定性 |

### 累加顺序差异的影响

浮点加法不满足结合律：`(a + b) + c ≠ a + (b + c)`

- **SIMD 向量**：按向量化批次处理，先并行处理 W 维度所有元素，再迭代 H、D
- **SIMT 标量**：按顺序 (d, h, w) 遍历池化窗口
- 不同累加顺序可导致结果差**几个 ULP**，池化窗口越大差异越明显

### Overlap 处理差异

```
非arch35 overlap:
  多个 core 通过 GM atomic add 写入同一位置
  → 累加顺序取决于 core 调度，可能非确定性

arch35 (SIMD + SIMT):
  每个 core/线程独占输出区域，无 atomic
  → 完全确定性
```

---

## 4. 类型转换对比

对于 float32 输入，**三种实现均不涉及数据类型转换**。

| 操作 | 非arch35 | arch35 SIMD | arch35 SIMT |
|------|----------|-------------|-------------|
| 输入加载 | 直接 `DataCopy`，无 Cast | `DataCopyGather`，无 Cast | 直接读取，`static_cast<float>` 为 no-op |
| 输出写入 | 直接 `DataCopyPad`，无 Cast | float32 跳过 Cast | `static_cast<float>` 为 no-op |
| 中间计算 | float32 | float32 | float32 |

---

## 5. divisor_override 处理对比

| 维度 | 非arch35 | arch35 SIMD 向量 | arch35 SIMT 标量 |
|------|----------|------------------|------------------|
| **存储类型** | `float mulsFactor`（预计算倒数） | `int32_t` 寄存器 | `int32_t` UB buffer |
| **转换时机** | 初始化时一次计算 | 每次除法前 Cast int32→float32 | 每次除法前 `static_cast<float>` |
| **转换方式** | `(float)1.0 / (float)49` | `Cast<float, int32_t, CAST_RINT>` | `static_cast<float>(49)` |
| **转换精度** | 倒数本身有舍入误差 | int→float 精确（49 < 2^24） | int→float 精确 |

### 以 divisor_override=49 为例

```
非arch35:
  mulsFactor = 1.0f / 49.0f
  float32 表示: 0.0204081628471... (真值 0.0204081632653...)
  误差: ~2.04e-10 (相对误差 ~1e-7)
  每个元素: grad * 0.0204081628471...

arch35 SIMD:
  divisorReg = int32(49)
  每次: Cast → float32(49.0) → Div<0ULP>(grad, 49.0f)
  结果: 正确舍入的 grad/49

arch35 SIMT:
  divideFactor = int32(49)
  每次: static_cast<float>(49) = 49.0f → grad / 49.0f
  结果: IEEE 754 正确舍入的 grad/49
```

---

## 6. FTZ / 舍入模式对比

| 维度 | 非arch35 | arch35 SIMD NCDHW | arch35 SIMD NDHWC | arch35 SIMT |
|------|----------|-------------------|-------------------|-------------|
| **FTZ (次正规数→0)** | 未显式设置 | `FTZ_TRUE`（显式） | 未显式设置 | 未显式设置 |
| **int→float 舍入** | 隐式 | `CAST_RINT` | `CAST_RINT` | `static_cast`（默认） |
| **Add 舍入** | 硬件默认 | 硬件默认 | 硬件默认 | IEEE 754 round-to-nearest |

### FTZ 影响

- 仅 arch35 NCDHW 向量核显式开启 `FTZ_TRUE`
- 当中间结果出现次正规数（|x| < 1.175e-38）时，NCDHW 向量核会将其置零，其他路径保留
- 对于正常范围的梯度值，FTZ 不产生影响

---

## 7. 总结对比表

| 维度 | 非arch35 | arch35 SIMD NCDHW | arch35 SIMD NDHWC | arch35 SIMT |
|------|----------|-------------------|-------------------|-------------|
| 除法方式 | `Muls` 乘倒数 | `Div<0ULP>` 真除 | 默认 `Div` / `Div<0ULP>` | C++ `/` |
| 除法误差 | ~1 ULP | ≤0.5 ULP | 未指定 / ≤0.5 ULP | ≤0.5 ULP |
| 舍入次数 | 2次（倒数+乘法） | 1次 | 1次 | 1次 |
| 系统性偏差 | 有（共享倒数） | 无 | 无 | 无 |
| 累加类型 | float32 | float32 | float32 | float32 |
| 累加顺序 | 向量化批次 | 向量化批次 | 向量化批次 | 顺序(d,h,w) |
| 确定性 | overlap时可能不确定 | 确定 | 确定 | 确定 |
| FTZ | 未设置 | `FTZ_TRUE` | 未设置 | 未设置 |
| Atomic | overlap时使用 | 不使用 | 不使用 | 不使用 |

### 精度排序（float32）

```
arch35 SIMD NCDHW (0-ULP + 无偏差)
    ≈ arch35 SIMT (IEEE 754 + 无偏差)
    > arch35 SIMD NDHWC GradientAccBigC (默认Div + 无偏差)
    > 非arch35 (乘倒数 + 系统性偏差)
```

### 对于测试用例 float32, ksize=2,2,2, stride=1,1,1, divisor_override=49

- 池化窗口大小：2×2×2 = 8，每个输出元素最多8次累加
- 非arch35 与 arch35 的预期差异：**~1 ULP**（约 1e-7 相对误差）
- arch35 SIMD 与 SIMT 的预期差异：**< 1 ULP**（主要来自累加顺序）
- 三种实现在此小窗口场景下精度差异极小，均在 float32 精度范围内
