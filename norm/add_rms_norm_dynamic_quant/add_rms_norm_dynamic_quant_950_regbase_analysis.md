# AddRmsNormDynamicQuant 950 Regbase 全载模板分析

> **硬件基准**：Ascend 950 (Arch35/Regbase)，UB = 253 KB (259,072 bytes)，AI Core = 64 个。
> **分析对象**：`regbase.h` (NORMAL 模板) + `regbase_perf.h` (PERF 全载模板)。

---

## 1. 950 与 910B 的架构差异

### 1.1 编程模型：MicroAPI RegTensor vs AscendC High-Level

910B 使用 AscendC 高层 API（`LocalTensor<T>`, `TQue`, `TBuf`, `Cast/Mul/Add`），由编译器自动分配寄存器。950 使用 **MicroAPI**，直接操作向量寄存器：

```cpp
// 910B (AscendC):
Cast(xBufLocal, x1Local, RoundMode::CAST_NONE, numLastDim);
Add(xBufLocal, yBufLocal1, xBufLocal, numLastDim);

// 950 (MicroAPI RegTensor):
RegTensor<float> x1, xSum, x2;
MaskReg pregLoop = UpdateMask<float>(sreg);
LoadTensorForDtypeTIn<T_X>(x1InUb, x1, pregLoop, offset);
Add(xSum, x1, x2, pregLoop);
StoreTensorForDtypeTOut<T_X>(xOutInUb, xSum, pregLoop, offset);
```

核心区别：950 编程者显式控制 MaskReg、RegTensor 分配、Load/Store 指令，消除了编译器的自动 buffer 分配开销，但牺牲了可读性。

### 1.2 计算范式：加法与 RMS Norm 解耦

```
910B (Normal/SingleRow):
  一次 Compute 调用完成: Add → Mul(x²) → ReduceSum → Muls(rstd) → Mul(gamma) → [+beta] → Abs → ReduceMax → Muls(scale)

950 (PERF):
  步骤 1: CalculateXAdd()          → 仅做 x1 + x2，写 xOutTmpBuf (float32)
  步骤 2: CalculateSquareReduceSum() → xOutTmpBuf 上做 x² + 二分累加 → Σx² per row
  步骤 3: ComputeRstdNewtonRaphson() → rstd = 1/sqrt(Σx²/n + eps)
  步骤 4: ComputeMutlScale()        → y = x*rstd*gamma[+beta]*smooth1, 累加 |y| → ReduceMax → scale
  步骤 5: ComputeMutlY()            → y/scale → 量化 → int8/fp8
```

950 的 RMS Norm 部分（Add → ReduceSum → rstd）被拆成了独立函数，便于在多个模板间复用。

### 1.3 Reduce 机制

```
910B:
  ReduceSumHalfInterval() — 软件 findPowerTwo + 二分折叠 + WholeReduceSum

950:
  CalculateSquareReduceSum() — 按 N 大小分四档，使用 MicroAPI 的 VF ReduceSum
    N <= VL:               CalculateSquareReduceSumLessThanVL (直接 ReduceSum)
    N <= 2*VL:             CalculateSquareReduceSumLessThanTwoVL (两段折叠)
    N <= VL²*2:            CalculateSquareReduceSumCommon<1> (先用 powerSplit 二分)
    N > VL²*2:             CalculateSquareReduceSumCommon<2> (更多迭代)
  VL = 256 / 4 = 64 (float)
```

950 的 Reduce 使用 **MicroAPI 寄存器级 ReduceSum**，比 910B 软件折叠快一个数量级，且能与 Add/Mul 在同一 `__VEC_SCOPE__` 内完成，避免 PipeBarrier。

### 1.4 Newton-Raphson vs 直接 sqrt

```
910B:  rstd = 1 / sqrt(squareSum * aveNum + eps)
950:   NormCommon::ComputeRstdNewtonRaphson(xReduceLocal, rstdLocal, realM, epsilon, avgFactor, V_LENGTH)

950 用 Newton-Raphson 迭代计算 1/sqrt，精度更高且可以在 VEC_SCOPE 内完成。
```

---

## 2. Newton-Raphson 算法详解

这是 950 平台 `ComputeRstdNewtonRaphson` 的核心——用两次 Newton-Raphson 迭代计算 `1/sqrt(x)`，替换 910B 平台的直接 `1/sqrt()` + 软件二分 reduce 方案。

> **源码位置**: `norm_common/op_kernel/reduce_common_regbase.h:468-520`

### 2.1 数学目标

RMS Norm 中需要计算：

$$rstd = \frac{1}{\sqrt{\sigma^2}} = \frac{1}{\sqrt{\frac{\sum x_i^2}{n} + \varepsilon}}$$

其中 `var = Σx²/n + ε` 已经由前一步 `CalculateSquareReduceSum` 求出（PERF）或由 `ReduceSumRstd` 内部 reduce 得到（NORMAL）。

### 2.2 Newton-Raphson 公式推导

要求 `y = 1/√x`，构造等价方程 `f(y) = 0`：

$$f(y) = \frac{1}{y^2} - x = 0$$

NR 迭代公式 `y_{n+1} = y_n - f(y_n) / f'(y_n)`：

$$f'(y) = -\frac{2}{y^3}$$

$$y_{n+1} = y_n - \frac{y_n^{-2} - x}{-2y_n^{-3}} = y_n + \frac{1 - x \cdot y_n^2}{2y_n}$$

$$= y_n + \frac{y_n \cdot (1 - x \cdot y_n^2)}{2} = y_n \cdot \left(1 + \frac{1 - x \cdot y_n^2}{2}\right)$$

$$= y_n \cdot \left(\frac{3}{2} - \frac{1}{2} \cdot x \cdot y_n^2\right)$$

$$\boxed{y_{n+1} = y_n \cdot \left(1.5 - 0.5 \cdot x \cdot y_n^2\right)}$$

这就是代码中两次迭代的核心公式。NR 对 `1/√x` 具有**二次收敛**特性（每步有效位数翻倍），两次迭代即可达到 fp32 精度。

### 2.3 初始猜测 y₀

```cpp
// Line 503-504
Div(r, one, var, preg);      // r = 1 / var
Sqrt(y, r, preg);            // y = sqrt(1/var) = 1/sqrt(var)
```

用硬件指令 `Sqrt(1/x)` 得到初始猜测 y₀。硬件 Sqrt 的精度约 8~12 bit，需要 NR 迭代提精到 fp32 的 24 bit。

### 2.4 第一次 NR 迭代：y₀ → y₁

公式：`y₁ = y₀ * (1.5 - 0.5 * var * y₀²)`

```cpp
// Line 505-508
Muls(t,  var, -0.5);         // t  = -0.5 * var
Mul(t,   t,   y);            // t  = -0.5 * var * y₀
Mula(t1, t,   y);            // t1 = 1.5 + t * y₀ = 1.5 - 0.5 * var * y₀²
Mul(rstd, y, t1);            // y₁ = y₀ * (1.5 - 0.5 * var * y₀²)
```

寄存器状态：
```
t  = -0.5 × var × y₀
t1 = 1.5 + (-0.5 × var × y₀) × y₀ = 1.5 - 0.5 × var × y₀²
rstd = y₁
```

### 2.5 第二次 NR 迭代：y₁ → y₂

公式：`y₂ = y₁ * (1.5 - 0.5 * var * y₁²)`

但代码用了**代数分解**来节省寄存器（避免直接算 y₁²）：

```cpp
// Line 509-515 — 分解版 y₂ = y₁ * (1.5 - 0.5 * var * y₁²)
Muls(t3,  var, -1.0);        // t3 = -var
Mula(s,   t3,  r);           // s  = 1.0 + (-var) * (1/var) = 0.0  ← 重置 s
Muls(t4,  rstd, -1.0);       // t4 = -y₁
Mula(r,   t4,  rstd);        // r  = (1/var) + (-y₁) * y₁ = 1/var - y₁²
Mula(s,   var, r);           // s  = 0 + var * (1/var - y₁²) = 1 - var * y₁²
Mul(s,    s,   rstd);        // s  = (1 - var * y₁²) * y₁
Mula(rstd, s,  0.5);         // y₂ = y₁ + (1 - var * y₁²) * y₁ * 0.5
                              //    = y₁ * (1 + 0.5 - 0.5 * var * y₁²)
                              //    = y₁ * (1.5 - 0.5 * var * y₁²) ✓
```

这个分解的核心思路：

| 步骤 | 代数含义 |
|------|----------|
| `r = 1/var - y₁²` | 计算 `y₁²` 与 `1/var` 的差值（用已有 `r=1/var` 寄存器省空间） |
| `s = var * r` | `s = var * (1/var - y₁²) = 1 - var * y₁²` |
| `s = s * y₁` | 修正量 `(1 - var*y₁²) * y₁` |
| `rstd += s * 0.5` | `y₁ + 0.5 * 修正量` = 标准 NR 公式结果 |

**为什么这样分解？** 直接算 `y₁²` 需要一个额外的 RegTensor（存 y₁²），而代码已经用了 12 个 RegTensor（VF 寄存器压力大）。通过复用 `r = 1/var`（之前用于 Sqrt 输入），用 `r = 1/var - y₁²` 就地覆盖，省掉一个临时寄存器。

### 2.6 数值边界处理

```cpp
// Line 499-502: 输入预处理
Adds(var, var, epsilon);             // var = var + ε
if constexpr (NEED_MAX) {
    Maxs(var, var, -99.99);          // var = max(var, -99.99)
}

// Line 516-519: 输出边界处理
CompareScalar(cmpRegZero, var, POS_INF);
Select(rstd, 0.0, rstd, cmpRegZero); // var == +∞ → rstd = 0

CompareScalar(cmpRegInf, var, 0.0);
Select(rstd, +∞, rstd, cmpRegInf);   // var == 0 → rstd = +∞
```

| 边界 | 处理 | 原因 |
|------|------|------|
| `var < -99.99` | Clamp 到 -99.99 | `1/sqrt(负数)` 产生 NaN，提前阻断 |
| `var = 0` | `rstd = +∞` | `1/sqrt(0)` 理论上无穷大 |
| `var = +∞` | `rstd = 0` | `1/sqrt(∞) = 0` |

`NEED_MAX` 模板参数在 NORMAL 和 PERF 中都设为 `true`。

### 2.7 外层循环：逐行处理

```cpp
// Line 522-545
template <bool NEED_MAX, bool NEED_AVG_FACTOR>
void ComputeRstdNewtonRaphson(
    __local_mem__ float* src,     // 输入: Σx² per row (rowCount 个 float)
    __local_mem__ float* dst,     // 输出: rstd per row (rowCount 个 float)
    uint32_t rowCount,            // 行数
    float epsilon,
    float avgFactor,              // 1/n (仅 NEED_AVG_FACTOR=true 时使用)
    uint32_t vectorLen)           // V_LENGTH (=64 for fp32)
{
    uint16_t loopRows = (rowCount + vectorLen - 1) / vectorLen;
    __VEC_SCOPE__
    {
        RegTensor<float> var, rstd;
        MaskReg pregLoop;
        uint32_t sreg = rowCount;
        for (uint16_t i = 0; i < loopRows; ++i) {
            pregLoop = UpdateMask<float>(sreg);
            DataCopy(var, src + i * vectorLen);         // 从 UB 加载 var
            if constexpr (NEED_AVG_FACTOR) {
                Muls(var, var, avgFactor, pregLoop);     // var *= 1/n
            }
            ComputeRstdNewtonRaphsonReg<NEED_MAX>(var, rstd, pregLoop, epsilon);
            DataCopy(dst + i * vectorLen, rstd, pregLoop); // 存到 UB
        }
    }
}
```

**注意 `NEED_AVG_FACTOR`**：
- NORMAL 的 `ReduceSumRstd` 内部将 `NEED_AVG_FACTOR=true`，因为 ReduceSum 做的是 `Σx²`（未除以 n），需要乘 `avgFactor = 1/n`
- PERF 的 `CalculateSquareReduceSum` 做的是 `Σx²`（也未除以 n），调用时 `NEED_AVG_FACTOR=true`，乘 `avgFactor`

### 2.8 函数调用链

```
PERF 调用链:
  Process()
    → CalculateSquareReduceSum(xOutTmpBuf, xReduceTmpBuf, realM)
        // 输出: xReduceTmpBuf[i] = Σx²  per row
    → ComputeRstdNewtonRaphson<true, true>(xReduceTmpBuf, rstdBuf, realM, epsilon, avgFactor, V_LENGTH)
        // 输入: xReduceTmpBuf (Σx²)
        // 内部: var = Σx² * avgFactor (= Σx²/n)
        //       var = var + epsilon
        //       NR迭代 → 1/sqrt(var)
        // 输出: rstdBuf[i] = rstd

NORMAL 调用链:
  Process()
    → NormCommon::ReduceSumRstd<T_X, true, true, true>(
        rstdLocal, xOutLocal, xOutTmpLocal, x1Local, x2Local, reduceLocal, ...)
        // 内部封装了:
        //   Add x1+x2 → Mul x² → ReduceSum → ComputeRstdNewtonRaphson
        //   NEED_AVG_FACTOR = true (因为ReduceSum得到的是Σx²不是均值)
```

### 2.9 与 910B 方案的对比

```
                    910B ReduceSumHalfInterval     950 ComputeRstdNewtonRaphson
                    ─────────────────────────       ──────────────────────────────
初始猜测            无 (从 D 个元素逐步归约)         Sqrt(1/x) 硬件指令
归约方式            软件二分折叠 + WholeReduceSum    MicroAPI ReduceSum (寄存器级)
精度提升            无迭代 (单次 1/sqrt)            2 次 Newton-Raphson 迭代
UB 中间存储         需要 (二分折叠累积 UB)          仅 src/dst (寄存器内完成)
PipeBarrier         多次 (每次折叠都需要)           0 次 (__VEC_SCOPE__ 内)
收敛阶              一阶                           二次收敛
寄存器压力          低                             高 (12 个 RegTensor)
```

核心差异：910B 是把几千个元素逐步折叠到一个 float，再做一次 `1/sqrt`。950 是先用 MicroAPI ReduceSum 把几千个元素归约到每行一个 float（Σx²），再用 NR 迭代从 `1/sqrt(x)` 的硬件近似值提精。前者是 reduce 维度的复杂度，后者是算数精度的复杂度。

---

## 3. Tiling 策略总览

### 3.1 三级递进选择

```
SetTilingParams() 优先级 (tiling_arch35.cpp:438-501):

  ① PERF (tilingType=2)  ← 全载多行，最优先
    条件: CalFullLoadBaseM(numN) >= 1 && numN <= 16384
  
  ② NORMAL (tilingType=0) ← 逐行，N 维不切
    条件: CalUBTotalSize(1, numN) <= maxUbSize
  
  ③ SPLIT (tilingType=1) ← 切 D 维，兜底
    条件: CalUBTotalSize(1, xReduceAlignNum, SPLIT) <= maxUbSize
```

### 3.2 TilingKey 编码

```
TilingKey = TILING_OFFSET_REGBASE (100)
          + hasSmooth1 << 1 | hasSmooth2               (×10)
          + hasBeta ? 40 : 0
          + tilingType                                  (PERF=2, NORMAL=0, SPLIT=1)

例如: hasSmooth1+hasSmooth2, 无beta, PERF → key = 100 + 30 + 0 + 2 = 132
```

### 3.3 Kernel 分发

```cpp
// add_rms_norm_dynamic_quant_apt.cpp (推测)
if (tiling == PERF)
    KernelAddRmsNormDynamicQuantRegbasePerf<T_X, T_Y, KEY>
else if (tiling == NORMAL)
    KernelAddRmsNormDynamicQuantRegbase<T_X, T_Y, KEY>
else if (tiling == SPLIT)
    KernelAddRmsNormDynamicQuantRegbaseSpiltReduce<T_X, T_Y, KEY>
```

---

## 4. NORMAL 模板分析 (`regbase.h`)

### 4.1 资源一览

```
NORMAL 模板 UB 分配 (InitUBBuffer):

  位置: op_kernel/arch35/add_rms_norm_dynamic_quant_regbase.h:93-123

  TQue<VECIN,1>  inQueueX1_        ← baseNReduceAlign_ × sizeof(T_X)     x1 输入
  TQue<VECIN,1>  inQueueX2_        ← baseNReduceAlign_ × sizeof(T_X)     x2 输入
  TQue<VECIN,1>  inQueueGamma_     ← baseNDtypeAlign_ × sizeof(T_X)      gamma 权重
  TQue<VECIN,1>  inQueueSmoothScale1_  ← ubFactorQuant × sizeof(T_X)     smooth1 (可选)
  TQue<VECIN,1>  inQueueSmoothScale2_  ← ubFactorQuant × sizeof(T_X)     smooth2 (可选)
  TQue<VECIN,1>  inQueueBeta_      ← baseNDtypeAlign_ × sizeof(T_X)      beta (可选)
  TQue<VECOUT,1> outQueueX_        ← baseNReduceAlign_ × sizeof(T_X)     x 中间输出
  TQue<VECOUT,1> outQueueY1_       ← baseNB8Align_ × sizeof(T_Y)         y1 量化输出
  TQue<VECOUT,1> outQueueY2_       ← baseNB8Align_ × sizeof(T_Y)         y2 (可选)
  TQue<VECOUT,1> outQueueScale1_   ← ubFactorRstd × sizeof(float)        scale1 输出
  TQue<VECOUT,1> outQueueScale2_   ← ubFactorRstd × sizeof(float)        scale2 (可选)
  TBuf<VECCALC>  rstdBuf_          ← ubFactorRstd × sizeof(float)        rstd 中间值
  TBuf<VECCALC>  y1TmpBuf_         ← baseNB32Align_ × sizeof(float)      y1 临时缓冲
  TBuf<VECCALC>  y2TmpBuf_         ← baseNB32Align_ × sizeof(float)      y2 临时缓冲
  TBuf<VECCALC>  xOutTmpBuf_       ← baseNReduceAlign_ × sizeof(float)   x 中间缓冲(float32)
  TBuf<VECCALC>  reduceSumBuf_     ← reduceSumBufAlign_ × sizeof(float)  reduce 缓冲
```

**注**：所有 Queue 的 `BUFFER_NUM = 1`（无双缓冲）。

### 4.2 循环结构与数据流

```
Process() 主循环:
─────────────────────────────────────────────────────────────

① CopyInGamma()          // gamma 从 GM 拷入 inQueueGamma_
   CopyInDynamicQuant()   // smooth1/smooth2 从 GM 拷入对应 Queue
   DeQue 所有权重 (gamma, smooth1, smooth2, beta)
      ↓ 权重 DeQue 后在整个外层循环常驻 (类似 910B Normal 的 TBuf 策略)

② for (mOuterIdx < mOuterCnt_):       // 外层: 每 baseM_ 行一批
     realM = (最后一批) ? tailMOuter_ : baseM_

     outQueueScale1_.AllocTensor()     // 申请 scale 输出区

     ┌─ SubProcess (内层: realM 行逐行处理) ────────────────────┐
     │ for (mInnerIdx < realM):                                 │
     │                                                          │
     │   ③ CopyInX(inQueueX1_, x1Gm_, ...)  // copy 一行 x1    │
     │     CopyInX(inQueueX2_, x2Gm_, ...)  // copy 一行 x2    │
     │                                                          │
     │   ④ Compute():                                           │
     │     DeQue x1, x2                                         │
     │     NormCommon::ReduceSumRstd<T_X, true, true, true>     │
     │       (内部: Add x1+x2 → xOut(x) → Cast 到 xOutTmpBuf   │
     │               Mul x² → ReduceSum → rstd → Muls x*rstd)  │
     │       ← 一步完成: Add + Reduce + Rstd + Norm             │
     │                                                          │
     │     ComputeYScale()  // y1 = y*smooth1, 量化             │
     │     ComputeYScale()  // y2 = y*smooth2, 量化 (可选)      │
     │                                                          │
     │   ⑤ CopyOutY(y1Gm_, ...)  // 写出 y1                    │
     │     CopyOutY(y2Gm_, ...)  // 写出 y2 (可选)              │
     │                                                          │
     └──────────────────────────────────────────────────────────┘

     ⑥ outQueueScale1_.EnQue(scale1Local)   // scale 入队
     ⑦ CopyOutScale(scale1Gm_, ...)          // 批量写出 scale1
```

### 4.3 关键：ReduceSumRstd 融合 API

NORMAL 模板的核心是一步调用的 `NormCommon::ReduceSumRstd`，它在一个函数内完成：

```
  x1 + x2 → xOut (cast to fp16) → 写出 x 到 GM
  x1 + x2 (fp32) → x² → ReduceSum → rstd = 1/sqrt(Σx²/n+eps)
  x * rstd → xOutTmpBuf (后续量化使用)
```

这与 910B Normal 的分步实现不同——950 使用 MicroAPI 在单个 VEC_SCOPE 内完成 Add + Reduce + Rstd，避免了多次 PipeBarrier。

### 4.4 ComputeYScale：量化计算

```cpp
// regbase_common.h:104-203
ComputeYScale<float, T_X, T_SMOOTH_SCALE, HAS_SMOOTH_SCALE, HAS_BETA, T_Y>(
    yLocal, scaleLocal, xOutTmpLocal, rstdLocal, gammaLocal, betaLocal, smoothScaleLocal, yTmpLocal, mInnerIdx, calCount)
```

内部逻辑：

```
VF0 (VEC_SCOPE 1): 计算 scale
  每 VL 一段:
    Load x, gamma, [beta], [smoothScale] → RegTensor
    x = x * rstd * gamma [+ beta]         → y
    if smoothScale: y = y * smoothScale
    存 yTmp                                  → yTmpBuf (供 VF1 用)
    Abs(y) → Max(scaleReg, ...)             → 跨 VL 的逐段 max
  ReduceMax → 最终 scale = row_max / 127

PipeBarrier<PIPE_V>

VF1 (VEC_SCOPE 2): 计算 y
  DataCopy(scaleReg)
  每 VL 一段:
    Load yTmp → Div(yTmp / scale) → Cast(int8/fp8) → Store(yAddr)
```

**双 VF 原因**：VF0 的 ReduceMax 跨越所有 VL 段，必须先完成才能得到最终 scale，所以 Div 需要等 PipeBarrier 后在 VF1 中进行。

---

## 5. PERF 全载模板分析 (`regbase_perf.h`)

### 5.1 与 NORMAL 的核心差异

| | NORMAL | PERF |
|---|---|---|
| **行处理** | 逐行 (realM=1 或小 batch) | **baseM 行批量**（全载，多行并行） |
| **x1/x2 Queue 大小** | 1 行 × D | **baseM 行 × D** |
| **y1 Queue** | 1 行，BUFFER_NUM=1 | baseM 行，**BUFFER_NUM=2（双缓冲）** |
| **scale Queue** | 1 行，BUFFER_NUM=1 | baseM 行，**BUFFER_NUM=2（双缓冲）** |
| **Reduce** | ReduceSumRstd (融合) | **CalculateSquareReduceSum (独立) + Newton-Raphson** |
| **量化** | ComputeYScale (双 VF) | **ComputeMutlScale + ComputeMutlY (拆分)** |
| **Add** | ReduceSumRstd 内部 | **CalculateXAdd (独立 VF)** |
| **额外 Buffer** | 无 | xReduceTmpBuf + xTmpBuf (Register → UB 中转) |

### 5.2 资源一览

```
PERF 模板 UB 分配 (InitUBBuffer):

  TQue<VECIN,1>  inQueueX1_        ← baseM_ × baseNDtypeAlign_ × sizeof(T_X)   ← NORMAL 的 baseM 倍
  TQue<VECIN,1>  inQueueX2_        ← baseM_ × baseNDtypeAlign_ × sizeof(T_X)
  TQue<VECIN,1>  inQueueGamma_     ← baseNDtypeAlign_ × sizeof(T_X)             (相同)
  TQue<VECOUT,1> outQueueX_        ← baseM_ × baseNDtypeAlign_ × sizeof(T_X)
  TQue<VECOUT,2> outQueueY1_       ← baseM_ × baseNB8Align_ × sizeof(T_Y)       ← 双缓冲!
  TQue<VECOUT,2> outQueueScale1_   ← ubFactorRstd × sizeof(float)               ← 双缓冲!
  TQue<VECOUT,2> outQueueY2_       ← baseM_ × baseNB8Align_ × sizeof(T_Y)       (可选, 双缓冲)
  TQue<VECOUT,2> outQueueScale2_   ← ubFactorRstd × sizeof(float)               (可选, 双缓冲)

  TBuf<VECCALC>  xOutTmpBuf_       ← baseM_ × baseNDtypeAlign_ × sizeof(float)  ← baseM 倍
  TBuf<VECCALC>  y1TmpBuf_         ← baseM_ × baseNB32Align_ × sizeof(float)    ← baseM 倍
  TBuf<VECCALC>  rstdBuf_          ← ubFactorRstd × sizeof(float)
  TBuf<VECCALC>  xReduceTmpBuf_    ← ubFactorRstd × sizeof(float)               ← 新增: reduce 中间值
  TBuf<VECCALC>  xTmpBuf_          ← firstVcaddResult × sizeof(float)            ← 新增: 二分累加临时
```

### 5.3 Process 流程

```
Process() 单次迭代 (baseM_ 行):
─────────────────────────────────────────

① CopyInGamma / CopyInDynamicQuant (同 NORMAL)
   权重 DeQue 后常驻整个循环

② CopyInXMutiMoveAlign(gmOffset, realM):
   DataCopyPad: 一次搬 baseM_ 行 x1, 一次搬 baseM_ 行 x2
   ↓ inQueueX1_, inQueueX2_ 各含 baseM 行数据

③ DeQue x1, x2; AllocTensor xOut, y1, y2

④ CalculateXAdd(x1, x2, xOut, xOutTmpLocal, realM):
   __VEC_SCOPE__ 内:
     for i in 0..loopCount:
       Load x1[i*VL], x2[i*VL] → RegTensor
       Add(xSum, x1, x2)         ← fp32 加法
       Store xOut (fp16)          ← 写到 outQueueX_
       Store xOutTmp (fp32)       ← 写到 xOutTmpBuf (供后续 reduce 用)
   出队 xOut → CopyOutX → GM

⑤ CalculateSquareReduceSum(xOutTmpBuf, xReduceTmpBuf, realM):
   按 N 大小分四档:
     N <= VL:         每行 Load → Mul(x²) → ReduceSum → Store
     N <= 2*VL:       两段 Load → Mul → Shift+Fold → Add → ReduceSum
     N <= VL²*2:      powerSplit 分两半, 每段 Load Mul Fold Add ReduceSum,
                      tmpBuf 存中间值, 最后回 Read tmpBuf → Add → ReduceSum
     N > VL²*2:       与上类似但用两轮累加

   输出: xReduceTmpBuf[i] = Σx² per row (realM 个 float)

⑥ ComputeRstdNewtonRaphson(xReduceTmpBuf, rstdBuf, realM, ...):
   Newton-Raphson 迭代 → rstdBuf[i] = 1/sqrt(Σx²/n + eps)

⑦ ComputeMutlScale(scale1, xOutTmpBuf, rstdBuf, gamma, beta, smooth1, y1TmpBuf, ...):
   __VEC_SCOPE__ 内:
     for curA in 0..realM:
       DataCopy(rstdReg)
       for idx in 0..repeatTimes:
         Load x[idx*VL], gamma[idx*VL], [beta], [smooth]
         x = x * rstd * gamma [+beta] [*smoothScale]   ← 全部在寄存器
         存 yTmp
         Abs → Max(scaleReg) over 所有 VL 段
       ReduceMax → Muls(scaleReg, 1/127) → Store scaleAddr

⑧ ComputeMutlY(y1, scale1, y1TmpBuf, ...):
   __VEC_SCOPE__ 内:
     for curA in 0..realM:
       DataCopy(scaleReg)
       for idx in 0..repeatTimes:
         Load yTmp → Div(yTmp/scaleReg) → Cast(int8/fp8) → Store yAddr

⑨ CopyOutY / CopyOutScale → GM
```

### 5.4 双缓冲的意义

PERF 对 y1/y2 和 scale 使用 `DOUBLE_BUFFER`：

```
NORMAL (BUFFER_NUM=1):
  outQueueY1_.AllocTensor → 填充 → EnQue → CopyOutY 内部 DeQue → FreeTensor
  单缓冲意味着 CopyOutY 必须在 ComputeMutlY 完成后才能执行，
  VE 与 MTEC2 之间无重叠。

PERF (BUFFER_NUM=2):
  迭代 k:   AllocTensor(buf_a) → 填充 → EnQue
  迭代 k+1: AllocTensor(buf_b) → 填充 → EnQue
            CopyOutY(buf_a) 同时进行  ← VE 和 MTEC2 并行!
```

双缓冲让 VECALC（量化计算）与 VECOUT（写出 GM）能够重叠，消除 MTEC2 流水线的等待气泡。

### 5.5 四档 Reduce 分派

```cpp
void CalculateSquareReduceSum(xOutTmp, xReduceUb, realM)
{
    if (baseN_ <= V_LENGTH) {
        // 档1: N <= 64
        CalculateSquareReduceSumLessThanVL();
        // 每行: Load → Mul(x²) → ReduceSum(1次) → Store
    } else if (baseN_ <= V_LENGTH + V_LENGTH) {
        // 档2: 64 < N <= 128
        CalculateSquareReduceSumLessThanTwoVL();
        // 每行: Load两段, Fold(Mul+Shift+Add), ReduceSum
    } else if (baseN_ <= V_LENGTH * V_LENGTH * 2) {
        // 档3: 128 < N <= 8192
        CalculateSquareReduceSumCommon<1>();
        // powerSplit二分, 每半独立Mul→Fold→ReduceSum, tmpBuf存中间,
        // 最后再Load tmpBuf→ReduceSum (1次末尾归约)
    } else {
        // 档4: N > 8192
        CalculateSquareReduceSumCommon<2>();
        // 更多分段, 两次末尾归约
    }
}
```

四档递进体现了为不同 D 值量身定制最优数据流的设计——短向量用简单 Reduce，长向量用多级折叠再尾归约。

---

## 6. PERF vs NORMAL UB 占用对比

### 6.1 公共部分（与 baseM 无关）

```
NORMAL 和 PERF 共享部分:
  gamma:         baseNDtypeAlign_ × 2B
  smooth1:       baseNDtypeAlign_ × 2B  (可选)
  smooth2:       baseNDtypeAlign_ × 2B  (可选)
  beta:          baseNDtypeAlign_ × 2B  (可选)
  rstd/xReduce:  2 × baseMB32Align × 4B
```

### 6.2 与 baseM 成正比的开销

```
NORMAL (每增加 1 行):
  + 3 × baseNDtypeAlign_ × 2B                    // x1, x2, xOut
  + 1 × baseNDtypeAlign_ × 4B                    // xOutTmp
  + 1 × baseNB8Align_ × 1B                       // y1
  + 1 × baseNB32Align_ × 4B                      // y1Tmp
  + 1 × baseMB32Align_ × 4B                      // scale
  ------------------------------------------
  ≈ 3×2D + 4D + 1D + 4D + 4 = 15D + 4

PERF (每增加 1 行):
  + 3 × baseNDtypeAlign_ × 2B                    // x1, x2, xOut
  + 1 × baseNDtypeAlign_ × 4B                    // xOutTmp
  + 2 × baseNB8Align_ × 1B                       // y1 (双缓冲)
  + 1 × baseNB32Align_ × 4B                      // y1Tmp
  + 2 × baseMB32Align_ × 4B                      // scale (双缓冲)
  + 1 × firstVcaddLength × 4B                    // xTmp (新增)
  ------------------------------------------
  ≈ 3×2D + 4D + 2D + 4D + 8 + xTmp = 16D + xTmp + 8
```

PERF 单行 UB 开销实际上与 NORMAL 接近（15D vs 16D+xTmp），但 PERF 通过双缓冲换来了流水重叠，xTmp 是二分累加需要的额外临时缓冲。

### 6.3 PERF 的 baseM 上限

`CalFullLoadBaseM()` 从 maxUbSize 减去权重的 UB 后，计算能容纳的最大行数：

```cpp
LastUbSize = maxUbSize - gamma - smooth*quantBufCnt - alignSpace [-beta]
mutilBaseM = 3*D*2 + D*4 + 2*D*1 + D*4 + 8 + xTmp + 2*4 [+ y2*2]
fullLoadBaseM = LastUbSize / mutilBaseM
```

典型值（D=4096, fp16, smooth1+smooth2, 无beta）：

```
LastUbSize   = 259072 - 4096×2 - 2×4096×2 - 1024 = 259072 - 24576 - 1024 = 233472
mutilBaseM   = 4096 × (6 + 4 + 2 + 4) + xTmp(≈1024×4) + 16 ≈ 65536 + 4096 + 16 ≈ 69648
fullLoadBaseM = 233472 / 69648 ≈ 3.3 → baseM = 3
```

即 D=4096 时 PERF 一次可处理 3 行（NORMAL 的 baseM 也类似但无双缓冲）。

---

## 7. 性能分析

### 7.1 PERF 的优势

| 优化点 | 机制 |
|--------|------|
| **多行并行** | baseM 行批量处理，VL 向量填充率更高 |
| **双缓冲输出** | VECALC（量化）+ VECOUT（写出）流水重叠 |
| **寄存器级 Reduce** | MicroAPI ReduceSum，避免 UB 反复读写 |
| **四档 Reduce** | 按 N 大小选最优路径，小 N 避免多余循环 |
| **Newton-Raphson** | 寄存器内完成 1/sqrt，无需 UB 中转 |
| **单 VEC_SCOPE** | Add/Mul/Max/Load 全在寄存器域完成，仅最终存 UB |

### 7.2 PERF vs NORMAL 预期性能

```
D=4096, M 充足, PERF baseM=3, NORMAL baseM 也是~3

  NORMAL (逐行):
    ─ 每行: ReduceSumRstd (1次融合调用) + ComputeYScale (2次VF)
    ─ 无流水重叠 (BUFFER_NUM=1)
    ─ 每行 ~N 次 Load/Store

  PERF (3行并行):
    ─ 3行同时: CalculateXAdd (VL覆盖3行) + SquareReduceSum (3行交错)
    ─ 双缓冲: 计算行k的同时写出行k-1
    ─ 每行均摊: 更少的 Load/Store 次数 (gamma 广播复用)
    ─ 预期每行延迟比 NORMAL 低 15%~30%

D 较小时 (D<2K):
  PERF baseM 更大 (如 6~8 行), 优势更明显
  预期比 NORMAL 快 20%~40%

D 较大时 (8K<D<16K):
  PERF baseM 退化为 1~2 行, 双缓冲优势仍在
  预期比 NORMAL 快 10%~20%
```

### 7.3 与 910B 的性能对比

```
                   910B Normal       950 PERF          优势来源
                   ──────────        ────────          ────────
Reduce             软件二分折叠       MicroAPI Reduce   硬件加速
                   WholeReduceSum    + Newton-Raphson
Add+Norm           分步(5次Barrier)  单/双VEC_SCOPE     减少同步
Output             单缓冲            双缓冲             流水重叠
Vec Width          256 fp32/cycle    同 (VF)            相同
UB size            192 KB            253 KB             +32%
Core count         40                64                 +60%
```

在 D=4096 典型场景下，950 PERF 预计约为 910B Normal 的 **1.5×~2×** 吞吐（综合考虑 core 数、UB 量、MicroAPI 优化）。

---

## 8. TilingKey 与模板路由

```
TilingKey 计算 (GetTilingKey):
  baseKey = 100 (REGBASE offset)
  + (hasSmooth1 << 1 | hasSmooth2) × 10
  + hasBeta × 40
  + tilingType (PERF=2 / NORMAL=0 / SPLIT=1)

完整 Key 表:

  配置                    PERF    NORMAL   SPLIT
  ─────────────────────  ─────   ──────   ─────
  无smooth,无beta         102      100      101
  smooth1,无beta          122      120      121
  smooth1+smooth2,无beta  132      130      131
  无smooth,有beta         142      140      141
  smooth1,有beta          162      160      161
  smooth1+smooth2,有beta  172      170      171
  空tensor                  199 (UNRUN)
```

---

## 9. 对比总结：910B vs 950 架构演进

```
                910B                        950
                ─────                       ─────
编程抽象        AscendC 高层API              MicroAPI (RegTensor)
               LocalTensor, TQue, TBuf      RegTensor<float>, MaskReg
               编译器管寄存器                手工管寄存器

Tiling策略      3级 (Normal/SingleRow/SliceD) 3级 (PERF/Normal/Split)
               按UB能否放rowStep行决定        按UB能放baseM行决定
               SingleRow∈[8.7K,12K]          PERF优先(全载多行)

Reduce机制      软件二分折叠                  四档MicroAPI Reduce
               ReduceSumHalfInterval         + Newton-Raphson

输出机制        单缓冲(BUFFER_NUM=1)          双缓冲(BUFFER_NUM=2, PERF)
                                            计算与写出重叠

Add+Norm融合    ComputeRmsNorm               ReduceSumRstd (NORMAL)
               (5次Barrier, 软件reduce)      (MicroAPI融合, 1函数)

量化            手工ScaleTensor               模板ComputeYScale
               (Abs→ReduceMax→Muls)          (VF0:scale, VF1:quant)

UB (KB)         192                          253 (+32%)
Cores           40                           64 (+60%)
```

---

## 10. 一句话总结

> 950 的 Regbase 模板是 910B 架构的**全面 MicroAPI 化升级**：用寄存器级 VF 操作替代 AscendC 高层 API、用 MicroAPI ReduceSum + Newton-Raphson 替代软件二分折叠、用双缓冲替代单缓冲实现计算与写出的流水重叠。PERF 全载模板进一步通过 baseM 行批量处理 + 四档 Reduce 分派 + VEC_SCOPE 内寄存器域计算，在更大 UB 和更多 Core 的硬件基础上充分挖掘 950 的向量算力。
