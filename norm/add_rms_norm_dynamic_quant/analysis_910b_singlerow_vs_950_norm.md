# 910B SingleRow vs 950 Norm 模板对比分析

## 一、整体架构对比

| 维度 | 910B SingleRow | 950 Regbase (Norm) |
|------|---------------|-------------------|
| **入口文件** | `op_kernel/add_rms_norm_dynamic_quant.cpp` | `op_kernel/add_rms_norm_dynamic_quant_apt.cpp` |
| **Tiling Key** | 2 (SINGLE_ROW) | 100 (NORMAL), 102 (PERF), 101 (SPLIT) |
| **Tiling类** | `AddRmsNormDynamicQuantTilingHelper` | `AddRmsNormDynamicQuantRegbaseTiling` (继承 `TilingBaseClass`) |
| **Tiling数据** | `AddRmsNormDynamicQuantTilingData` | `AddRmsNormDynamicQuantRegbaseTilingData` |
| **输出类型** | INT8, INT4 | INT8, FP8_E4M3FN, FP8_E5M2, HIFP8 |

---

## 二、Tiling 策略分析

### 2.1 910B SingleRow 的 Tiling 决策链

优先级从高到低 (`add_rms_norm_dynamic_quant_tiling.cpp:373-378`)：

```
DoUbTiling():
  CheckUbNormalTiling()   → 成功则用 Normal (多行并行)
  CheckUbSingleRowTiling() → 失败则尝试 SingleRow
  CheckUbSliceDTiling()   → 都不行则切 D 维度
```

**SingleRow 触发条件** (`CheckUbSingleRowTiling`, 行 413-428)：
```cpp
ubRequired = ((2 + 1 + 1) * dtSize_ + 2 * sizeof(float)) * numLastDimAligned_
           + 2 * ROW_FACTOR * sizeof(float);
// = (4*2 + 8) * D_aligned + 2*128*4
// = 16 * D_aligned + 1024 字节
```

当 Normal 模式算出的 `rowStep < 1`（即 UB 放不下多行所需的 buffer）时，回退到 SingleRow。
SingleRow 的 **firstDimPerLoop = 1**，每次只处理一行，且不切 D 维度。

910B UB上限 ~192KB (196608 bytes)，所以 SingleRow 能容纳的最大 D ≈ (196608 - 1024) / 16 ≈ **12224 元素**。

### 2.2 950 Regbase 的 Tiling 决策链

优先级从高到低 (`add_rms_norm_dynamic_quant_tiling_arch35.cpp:435-498`)：

```
SetTilingParams():
  1. PERF (全载模板): CalFullLoadBaseM(numN) >= 1 && numN <= 16384
     → baseN = numN, baseM = min(fullLoadBaseM, mPerCore)

  2. NORMAL (常规模板): CalUBTotalSize(1, numN) <= ubSize
     → baseN = numN (整行放入UB)
     → baseM 由剩余 UB 空间反算

  3. SPLIT (切N模板): 都不满足时切 D 维度
     → 找最大 powerSplit 使得 UB 装下
     → 需要 workspace 存放部分 reduce 结果
```

950 PERF 条件限制：N ≤ 16384 且 `fullLoadBaseM >= 1`，使用双缓冲 + 多行批量 DMA + 二分 reduce。

950 SPLIT：当 N 太大放不下 UB 时，按 `powerSplit` 切分 N，做 binary-tree split reduce 后合并部分结果，需要 workspace。

### 2.3 Tiling 数据字段对比

**910B TilingData** (15 个字段)：
```
useCore, numFirstDim, numLastDimAligned, numLastDim, firstDimPerCoreTail,
firstDimPerCore, firstDimPerLoop, lastDimLoopNum, lastDimSliceLen,
lastDimSliceLenTail, smoothNum1, smoothNum2, epsilon, outQuant1Flag,
outQuant2Flag, avgFactor, betaFlag
```

**950 Regbase TilingData** (13 个字段)：
```
numM, numN, baseM, baseN, baseNDtypeAlign, baseNReduceAlign,
powerSplit, powerLoop, mPerCore, mLastCore, epsilon, avgFactor,
hasSmoothScale1, hasSmoothScale2, hasBeta
```

核心差异：910B 使用 `firstDimPerLoop` / `lastDimSliceLen` 等 flat 参数；950 使用 `baseM` / `baseN` + `powerSplit` / `powerLoop` 等层次化参数。

---

## 三、UB 占用分析

### 3.1 910B SingleRow UB 布局

定义在 `add_rms_norm_dynamic_quant_single_row_kernel.h:43-52`：

| Buffer | 类型 | 大小 | 用途 |
|--------|------|------|------|
| `inRowsQue` | VECIN Que (BUFFER_NUM=1) | `2 * D_aligned * sizeof(T)` | x1/x2 加载 (2行), 同时复用为 gamma, beta, smooth2 |
| `yQue` | VECOUT Que (BUFFER_NUM=1) | `D_aligned * sizeof(T)` | 中间结果 x (fp16) 和最终 y1/y2 |
| `xBufFp32` | VECCALC TBuf | `D_aligned * sizeof(float)` | 主计算 buffer (fp32) |
| `yBufFp32` | VECCALC TBuf | `D_aligned * sizeof(float)` | 辅助计算 buffer (fp32) |
| `smoothBuf` | VECCALC TBuf | `D_aligned * sizeof(T)` | smooth1 常驻 |
| `scalesQue` | VECOUT Que (BUFFER_NUM=1) | `2 * 128 * sizeof(float)` = 1024B | scale 输出，128行批量写出 |

**总 UB = 16 * D_aligned + 1024 字节** (fp16/bf16)。

#### UB 复用策略

```
inRowsQue [4D]:
├─ 复用为 x1, x2 加载
├─ 复用为 gamma 加载
├─ 复用为 beta 加载
└─ 复用为 smooth2 加载

yQue [2D]:
├─ 复用为 Add 后的 x (fp16)
└─ 复用为量化后的 y1/y2 (int8/int4)

xBufFp32 [4D]: 主 fp32 计算空间
yBufFp32 [4D]: 辅助 fp32 计算空间
smoothBuf [2D]: smooth1 常驻（只加载一次）
scalesQue [1024B]: 2×128×float
```

关键特点：
- **无双缓冲**：所有 Queue 的 BUFFER_NUM=1，计算和 DMA 串行
- **inRowsQue 重度复用**：同一块 buffer 先后用于加载 x1/x2、gamma、beta、smooth2，靠流水线屏障保证正确性
- **gamma 每次重载**：每处理一行都要重新 DMA gamma（浪费带宽但节省 UB）
- **smooth1 驻留**：单独分配 `smoothBuf`，只加载一次，所有行复用

### 3.2 950 Regbase (NORMAL) UB 布局

定义在 `add_rms_norm_dynamic_quant_regbase.h:93-123`：

| Buffer | 类型 | 大小 | 用途 |
|--------|------|------|------|
| `inQueueX1_` | VECIN (1) | `baseNReduceAlign * sizeof(T_X)` | x1 加载 |
| `inQueueX2_` | VECIN (1) | `baseNReduceAlign * sizeof(T_X)` | x2 加载 |
| `outQueueX_` | VECOUT (1) | `baseNReduceAlign * sizeof(T_X)` | xOut 写出 |
| `inQueueGamma_` | VECIN (1) | `baseNDtypeAlign * sizeof(T_X)` | gamma (一次性加载，驻留) |
| `inQueueSmoothScale1_` | VECIN (1) | `ubFactorQuant * sizeof(T)` | smooth1 (一次性，驻留) |
| `inQueueSmoothScale2_` | VECIN (1) | `ubFactorQuant * sizeof(T)` | smooth2 (一次性，驻留) |
| `inQueueBeta_` | VECIN (1) | `baseNDtypeAlign * sizeof(T_X)` | beta (一次性，驻留) |
| `outQueueY1_` | VECOUT (1) | `baseNB8Align * sizeof(T_Y)` | y1 输出 |
| `outQueueY2_` | VECOUT (1) | `baseNB8Align * sizeof(T_Y)` | y2 输出 |
| `outQueueScale1_` | VECOUT (1) | `ubFactorRstd * sizeof(float)` | scale1 (baseM 个 float) |
| `outQueueScale2_` | VECOUT (1) | `ubFactorRstd * sizeof(float)` | scale2 |
| `xOutTmpBuf_` | VECCALC | `baseNReduceAlign * sizeof(float)` | x 的 fp32 副本 |
| `y1TmpBuf_` | VECCALC | `baseNB32Align * sizeof(float)` | y1 量化中间 buffer |
| `y2TmpBuf_` | VECCALC | `baseNB32Align * sizeof(float)` | y2 量化中间 buffer |
| `rstdBuf_` | VECCALC | `ubFactorRstd * sizeof(float)` | rstd (baseM 个) |
| `reduceSumBuf_` | VECCALC | `reduceSumBufAlign * sizeof(float)` | reduce 累加 buffer |

UB 总大小由 `CalUBTotalSize()` (tiling_arch35.cpp 行 324-368) 计算：

```
totalSize =
  // N 维 buffer (单行数据)
  3 * baseNReduceAlign * xDtypeSize        // x1, x2, xOut
  + baseNReduceAlign * sizeof(float)       // xOutTmp
  + reduceSumBufLenAlign * sizeof(float)   // reduce buffer
  + baseNDtypeAlign * xDtypeSize           // gamma (驻留)
  + quantBufCnt * baseNDtypeAlign * xDtypeSize  // smooth (驻留)
  [+ beta: baseNDtypeAlign * xDtypeSize]
  + baseNB8Align * sizeof(int8_t)          // y1
  + baseNB32Align * sizeof(float)          // y1Tmp
  [+ y2 + y2Tmp]
  // M 维 buffer
  + 2 * baseMB32Align * sizeof(float)      // rstd + scale1
  [+ scale2: baseMB32Align * sizeof(float)]
```

#### 三模式之间的 UB 对比

| Buffer\模式 | NORMAL (TLP=100) | PERF (TLP=102) | SPLIT (TLP=101) |
|------------|-------------------|-----------------|-----------------|
| x1/x2/outX | 单行 | baseM行批量 | 单行(切N) |
| y队列 | 单缓冲 | **双缓冲** | 单缓冲 |
| scale队列 | 单缓冲 | **双缓冲** | 单缓冲 |
| 额外buffer | — | xReduceTmp, xTmp | levelBuf, tempBuf |
| gamma/smooth | 驻留 | 驻留 | 驻留 |

---

## 四、计算逻辑对比

### 4.1 910B SingleRow 计算流程

```
Process():
  for outer in 0..outLoopCount:       // outLoopCount = rowWork / 128
    scale = alloc scalesQue            // 分配 scale buffer
    for inner in 0..127:               // ROW_FACTOR = 128
      ┌─ CopyInX1X2(gmOffset)         // DMA: x1[offset:D], x2[offset:D] → inRowsQue
      ├─ AddSingleRow(gmOffset):       // Cast→fp32, Add, Cast→fp16
      │   xLocal = inRowsQue.DeQue()  // 取 x1,x2
      │   Cast(xBufFp32, x1, fp32)    // to fp32
      │   Cast(yBufFp32, x2, fp32)
      │   Add(xBufFp32, yBufFp32)     // x1 + x2 (fp32)
      │   Cast(xLocal, xBufFp32, fp16) // back to fp16
      │   yQue.EnQue(xLocal)          // 放入输出队列
      │   DataCopy(xGm[offset], x)    // 写出 x 到 GM
      ├─ CopyInGamma()                // DMA gamma → inRowsQue
      ├─ ComputeRmsNorm(gmOffset):
      │   x = yQue.DeQue()            // 取 x
      │   Mul(yBuf, xBuf, xBuf)       // x^2
      │   sum = ReduceSumHalfInterval(yBuf)
      │   rstd = 1/sqrt(sum*avg + eps)
      │   S_V event sync              // 标量同步
      │   Muls(xBuf, xBuf, rstd)      // x * rstd
      │   gamma = inRowsQue.DeQue()   // 取 gamma
      │   Cast(yBuf, gamma, fp32)     // gamma→fp32
      │   Mul(xBuf, xBuf, yBuf)       // * gamma
      │   [if beta: load beta, Cast, Add]
      ├─ CopyInSmooth()               // DMA smooth2 (如果需要)
      ├─ ComputeDynamicQuant(idx, scale, offset):
      │   y = yQue.Alloc()
      │   Cast(yBuf, smooth2, fp32)   // smooth2→fp32
      │   Mul(yBuf, xBuf, yBuf)       // * smooth2
      │   ScaleTensor(yBuf, tmp, scale, idx+128):
      │     Abs(tmp, yBuf)
      │     ReduceMaxInplace(tmp)
      │     max = tmp[0]
      │     scale_val = quantMaxVal / max
      │     scale[idx+128] = 1/scale_val
      │     Muls(yBuf, yBuf, scale_val)
      │   RoundFloat2IntQuant(y2, yBuf)
      │   [对 y1 重复上述过程，使用 smooth1, scale idx]
      │   yQue.EnQue(y)
      ├─ CopyOut(gmOffset):
      │   res = yQue.DeQue()
      │   DataCopy(y1Gm[offset], res[0:D])  // y1 → GM
      │   DataCopy(y2Gm[offset], res[D:2D]) // y2 → GM
    scalesQue.EnQue(scale)
    CopyOutScale(gmReduceOffset, 128)  // scale1, scale2 → GM, 128个
  // tail处理 (rowTail)
```

#### 关键子过程

**AddSingleRow**（`single_row_kernel.h:103-127`）：
```
x1x2Local = inRowsQue.DeQue()         // 取刚加载的 x1, x2
x1Local = x1x2Local[0]                // 前半段是 x1
x2Local = x1x2Local[numLastDimAligned] // 后半段是 x2
Cast(xBufFp32, x1Local, fp32)         // x1 → fp32
Cast(yBufFp32, x2Local, fp32)         // x2 → fp32
Add(xBufFp32, yBufFp32)               // fp32 加法
Cast(xLocal, xBufFp32, fp16)          // 转回 fp16
yQue.EnQue(xLocal)                    // 暂存
DataCopy(xGm[offset], x)              // 写 GM
```

**ComputeRmsNorm**（`single_row_kernel.h:129-160`）：
```
xBufFp32 = yQue.DeQue()               // 取 x (fp32)
yBufFp32 = xBufFp32^2                 // square
sum = ReduceSumHalfInterval(yBufFp32) // reduce sum
rstd = 1/sqrt(sum*avg + eps)          // rstd
S_V event sync                         // 标量屏障
xBufFp32 *= rstd                       // x * rstd
gamma = inRowsQue.DeQue()             // 取 gamma
Cast(yBufFp32, gamma, fp32)           // gamma→fp32
xBufFp32 *= yBufFp32                  // x * rstd * gamma
[if beta: load beta, Cast→fp32, Add]
```

**ComputeDynamicQuant & ScaleTensor**（`single_row_kernel.h:162-229`）：
```
yLocal = yQue.Alloc()                 // 分配 y 空间 (y1 + y2)

// --- 对 y2 ---
Cast(yBufFp32, smooth2, fp32)
yBufFp32 = xBufFp32 * smooth2         // * smooth2
Abs(tmp, yBufFp32)                     // |y*smooth|
ReduceMaxInplace(tmp)                  // max(|y*smooth|)
max = tmp[0]
scale_val = quantMaxVal / max
scale[idx+128] = 1/scale_val           // 存 scale2
yBufFp32 *= scale_val                  // 缩放
RoundFloat2IntQuant(y2Local, yBufFp32) // fp32→int8/int4

// --- 对 y1 (同样过程) ---
```

`ReduceMaxInplace` 和 `ReduceSumInplace` 是手写向量化 reduce（`helper.h:117-161`），注释表明在 910B 上性能优秀：
```
ReduceMaxInplace: about 20us faster in case fp16:(1024, 11264) on 910B
```

### 4.2 950 Regbase (NORMAL) 计算流程

```
Process():
  CopyInGamma()           // gamma 一次性 DMA → inQueueGamma_, 驻留 UB
  CopyInDynamicQuant()    // smooth1/2 一次性 DMA (如果存在)
  gamma = inQueueGamma_.DeQue()
  smooth1 = inQueueSmoothScale1_.DeQue()
  smooth2 = inQueueSmoothScale2_.DeQue()
  [if beta: CopyInBeta(), beta = inQueueBeta_.DeQue()]

  for outer in 0..mOuterCnt_:
    scale1 = outQueueScale1_.Alloc()     // baseM 个 float
    [scale2 = outQueueScale2_.Alloc()]

    for inner in 0..baseM:               // 处理 baseM 行
      CopyInX(x1), CopyInX(x2)           // DMA x1, x2 (各一行)

      Compute():                         // 核心计算
        x1 = inQueueX1_.DeQue()
        x2 = inQueueX2_.DeQue()
        reduce = reduceSumBuf_.Get()
        rstd = rstdBuf_.Get()
        xOutTmp = xOutTmpBuf_.Get()
        y1Tmp = y1TmpBuf_.Get()

        // 1. Pad 对齐区域为 0
        Duplicate(x1[baseNDtypeAlign_:], 0, dupLen)
        Duplicate(x2[baseNDtypeAlign_:], 0, dupLen)
        Duplicate(reduce, 0, reduceSumBufAlign_)

        // 2. Calc xOut: 加法 + RMS Norm + Rstd (融合操作)
        xOut = outQueueX_.Alloc()
        ReduceSumRstd<T_X, true, true, true>(
            rstd, xOut, xOutTmp, x1, x2, reduce,
            innerIdx, baseNReduceAlign_, powerSplit_, avgFactor_, epsilon_)
        // ↑ 单次调用完成: x1+x2 → xOut (fp16),
        //   square → reduce, rstd = rsqrt(sum*avg+eps)
        outQueueX_.EnQue(xOut)
        CopyOutX(xGm, xOut)             // x → GM

        // 3. Calc Y1 Scale + Quantize
        y1 = outQueueY1_.Alloc()
        [y2 = outQueueY2_.Alloc()]

        SetOverflowMode<T_Y>(0)          // 允许 fp8 上溢
        DispatchYScale(y1, scale1, xOutTmp, rstd, gamma, beta, smooth1, y1Tmp, innerIdx, baseNDtypeAlign_)
        [DispatchYScale(y2, scale2, xOutTmp, rstd, gamma, beta, smooth2, y2Tmp, innerIdx, baseNDtypeAlign_)]
        SetOverflowMode<T_Y>(ori)        // 恢复原始溢出模式

        outQueueY1_.EnQue(y1)
        [outQueueY2_.EnQue(y2)]

      CopyOutY(y1Gm, y1)
      [CopyOutY(y2Gm, y2)]

    outQueueScale1_.EnQue(scale1)
    CopyOutScale(scale1Gm, scale1, mOuterOffset, baseM)
    [对 scale2 同理]

  FreeTensor(gamma, smooth1, smooth2, beta)
```

**ComputeYScale 内部**（`regbase_common.h:101-203`）——使用 VEC_SCOPE + RegTensor 实现向量级优化：

```
VF0: // 计算 scale
  for idx in 0..repeatTimes (以 VL 步长遍历):
    加载 x[fp32], gamma[fp32], [beta], [smooth]
    x = x * rstd * gamma [+ beta]
    yTmp = x * smooth (or x if no smooth)
    存储 yTmp[idx*VL:]
    Abs(yTmp) → Max(scale, yTmp)  // running max
  ReduceMax(scale)                 // 全局 max
  scale = scale * DIV_FACTOR       // 按输出类型缩放 (INT8: 1/127, FP8E4: 1/448, FP8E5: 1/57344, HIFP8: 1/32768)

PipeBarrier

VF1: // 计算 Y
  for idx in 0..repeatTimes:
    加载 yTmp[idx*VL:]
    y = yTmp / scale
    [INT8]: Truncate→fp32→Cast(half)→Cast(int8)
    [FP8]:  直接 Cast(fp32→fp8)
    [HIFP8]: Cast(fp32→hifp8)
    存储 y[idx*VL:]
```

### 4.3 950 Regbase (PERF) 计算流程

与 NORMAL 的关键差异——baseM 行同时处理：

```
Process():
  // ... 同样的 gamma/smooth 加载 ...

  for outer in 0..mOuterCnt_:
    // Step 1: 批量 x1 + x2 (一次 DMA baseM 行)
    CopyInXMutiMoveAlign(gmOffset, realM)
    // 使用 DataCopyPad 直接搬 baseM 行 x1, x2

    CalculateXAdd(x1, x2, xOut, realM):
      // 单层循环遍历 baseM * baseNDtypeAlign_ / VL
      // Load fp16 → Cast fp32 → Add → Store fp16 + fp32
      // 一步到位，同时产出 fp16 (写GM) 和 fp32 (后续计算)

    CopyOutX(gmOffset, realM)              // 批量写出 x

    // Step 2: 二分累加计算 SquareSum + Rstd
    CalculateSquareReduceSum(xOutTmp, xReduce, realM):
      if baseN <= VL:           直接逐行 square+reduce
      elif baseN <= 2*VL:       两段 fold + Add + reduce
      elif baseN <= VL*VL*2:    单层二分累加
      else:                      两层二分累加
    // 产生 realM 个 reduce 结果在 xReduceUb 中

    ComputeRstdNewtonRaphson(xReduce, rstd, realM):
      // Newton-Raphson 迭代求 rsqrt
      // 比 1/sqrt 精度更高

    // Step 3: Per-row scale + quantize
    y1 = Alloc(DOUBLE_BUFFER)
    for each row (curA in 0..realM):
      ComputeMutlScale:  // 与 NORMAL 相同的 VF0 逻辑
        x * rstd[curA] * gamma [+ beta] * smooth → absmax → scale[curA]
    循环间 PipeBarrier

    for each row:
      ComputeMutlY:       // 与 NORMAL 相同的 VF1 逻辑
        yTmp / scale[curA] → cast → y[curA]

    CopyOutY(gmOffset, realM)
    CopyOutScale(mOuterOffset, realM)
```

---

## 五、核心差异总结

### 5.1 Tiling 维度

```
910B SingleRow:
  M 维度: firstDimPerLoop = 1 (一次一行)
  N 维度: 不切分 (完整 D)
  回退策略: Normal → SingleRow → SliceD (切 D)
  ROW_FACTOR = 128 行批量写 scale

950 Regbase (三种策略):
  PERF:   baseM 行 × 完整N (N ≤ 16384, 双缓冲)
  NORMAL: baseM 行 × 完整N (N 较大, 单缓冲)
  SPLIT:  baseM=1 × powerSplit (切 N, 二分 reduce)
```

### 5.2 DMA 效率

| 操作 | 910B SingleRow | 950 Regbase (NORMAL) |
|------|---------------|---------------------|
| **gamma 加载** | 每行一次 (极度浪费) | 一次性加载，驻留 UB |
| **beta 加载** | 每行一次 | 一次性加载，驻留 UB |
| **smooth1 加载** | 一次性 (smoothBuf 驻留) | 一次性加载，驻留 UB |
| **smooth2 加载** | 每行一次 (复用 inRowsQue) | 一次性加载，驻留 UB |
| **x1/x2 加载** | 单行 DMA (每次 2D 元素) | 单行 DMA |
| **双缓冲** | 无 (BUFFER_NUM=1) | NORMAL: 无; PERF: y/scale 双缓冲 |
| **批量 DMA** | 无 | PERF: baseM 行批量 |

### 5.3 计算精度与算法

| 维度 | 910B SingleRow | 950 Regbase |
|------|---------------|------------|
| **Reduce算法** | `ReduceSumHalfInterval` (单次手写向量化) | 二分树 reduce (powerSplit) |
| **Rstd算法** | `1 / sqrt(sum*avg + eps)` | Newton-Raphson 迭代 (精度更高) |
| **ReduceMax算法** | `ReduceMaxInplace` (手写向量化, 注释称比默认快20us) | RegTensor `ReduceMax` + VEC_SCOPE `Max` chain |
| **流水线同步** | 硬件 Event (S_V, V_S) | PipeBarrier 为主 |
| **fp32 路径** | Cast ↔ fp16 多次转换 | RegTensor 全程 fp32，最后才 cast |
| **量化 scale** | `quantMaxVal / max` | `max * DIV_FACTOR` (等价但预存除数为乘) |

### 5.4 UB 效率

| 维度 | 910B SingleRow | 950 Regbase (NORMAL) |
|------|---------------|---------------------|
| **单行 UB 开销** | ~16 * D + const | ~26 * D + const |
| **设计哲学** | DMA次数换UB空间 | UB空间换DMA效率 |
| **buffer 复用** | 重度 (inRowsQue 5种用途) | 轻度 (独立 buffer) |
| **gamma/smooth** | 除 smooth1 外每行重载 | 全部常驻 |
| **baseM=1 时效率** | 高 (设计目标) | 低 (UB浪费严重) |
| **baseM>1 时效率** | N/A (单行) | 高 (多行共享驻留数据) |

---

## 六、性能问题根因：D > 12000 时 950 比 910B 慢

### 6.1 定量对比 (D=12000, fp16, smooth1+smooth2, 无beta)

**910B SingleRow** UB 需求：
```
ubRequired = 16 * 12000 + 1024 = 193,024 字节 ≈ 188.5 KB
```
刚好卡进 910B 的 192KB UB，tiling 成功，走完整的 full-D 单行路径。

**950 NORMAL (baseM=1)** UB 需求：

| Buffer | 计算 | 大小 |
|--------|------|------|
| x1 + x2 + xOut | `3 × 12032 × 2` | 72,192 |
| xOutTmp (fp32) | `12032 × 4` | 48,128 |
| reduceSumBuf | `96 × 4` | 384 |
| gamma (驻留) | `12000 × 2` | 24,000 |
| smooth1 + smooth2 (驻留) | `2 × 12000 × 2` | 48,000 |
| y1 (int8) | `12000 × 1` | 12,000 |
| y1Tmp (fp32) | `12000 × 4` | 48,000 |
| y2 (int8) | `12000 × 1` | 12,000 |
| y2Tmp (fp32) | `12000 × 4` | 48,000 |
| rstd + scale1 + scale2 | ~96 | 96 |
| **合计** | | **~312,800 字节 ≈ 305 KB** |

**305 KB >> 192 KB (910B UB) 也 > 256 KB (950 UB)**，NORMAL 必然失败。

### 6.2 失败后的路径：SPLIT

```
SPLIT 处理 D=12000:
  powerSplit = 2048 (最大2的幂使得 CalUBTotalSize(1, 2048, SPLIT) ≤ ubSize)
  powerLoop = 12000 / 2048 ≈ 6
  
  每行处理:
    for i in 0..6:
      DMA 加载 D[2048] 切片
      Compute partial reduce
      写 workspace (partial results)
    合并 workspace 中的 partial reduce 结果
    Compute final rstd + quantize
    
  ← 6轮切片 + workspace 读写 = 性能下降
```

### 6.3 差距根源

```
910B SingleRow (D=12000):
  UB = 188KB → 一次完整处理
  每行: 1轮 DMA (x1, x2, gamma, smooth2) + 计算 + 写出

950 SPLIT (D=12000):
  UB 装不下 NORMAL → 退到 SPLIT
  每行: 6轮 DMA切片 + 6轮 partial reduce + workspace R/W
  每行 DMA 量 ≈ 6x
```

问题不在硬件，而在于 **950 的 Regbase 模板族缺少"大D / baseM=1"场景的专用优化路径**。

---

## 七、NORMAL 模板的定位与价值

### 7.1 三模式的有效区间

```
N 维度:
  0 ─────── 8000 ────── 10000 ────── 16384 ────────→∞
  │  PERF   │ NORMAL  │  PERF/NORMAL 都失败    │
  │ baseM≥2 │ baseM=1 │  只有 SPLIT 可用       │
  │   ✅    │   😰    │      ❌                │
```

NORMAL 只在 N ≈ 8000~10000 且 baseM=1 的场景有意义：
- PERF 因双缓冲/二分 reduce 额外开销在此区间装不下
- SPLIT 正确但慢
- 但这个窗口非常窄(N增量仅 ~2000)，不值得维护完整的独立模板

### 7.2 各模式的核心价值

| 模式 | 定位 | 有效区间 | 核心优势 |
|------|------|---------|---------|
| **PERF** | baseM ≥ 2 的多行并行 | N ≤ 16384 且 UB 充足 | 双缓冲 + 批量 DMA + 二分 reduce，最强性能 |
| **NORMAL** | PERF 的 UB 降级版 | N ≈ 8000~10000, baseM=1 | 去掉双缓冲省 UB，但 baseM=1 时无任何并行度 |
| **SPLIT** | 最后兜底 | 任意 D 都能走 | 切 N 维度保证 UB 不溢出，但多次切片有额外开销 |
| **SingleRow** (910B) | 专门优化 baseM=1 + 大 D | D ≤ ~15000 | buffer 重度复用，16D 单行开销，无 N 切片 |

### 7.3 结论：NORMAL 应该被替换

PERF 已经覆盖了 baseM ≥ 2 的所有场景（更好的双缓冲，更优的批量 DMA），而 NORMAL 在 baseM=1 时 UB 开销（26D）远不如 SingleRow（16D）。**NORMAL 作为"夹心层"没有自己独有的优势区间。**

---

## 八、改进建议

### 8.1 方案：用 SingleRow 替换 NORMAL

调整后的 950 决策链：

```
1. PERF:      numN ≤ 16384 且 fullLoadBaseM ≥ 2
             → 多行并行 + 双缓冲 的高速路径

2. SingleRow: ubRequired(16*D+const) ≤ ubSize
             → 大D / 单行场景，buffer 复用，覆盖 D ≤ ~15000

3. SPLIT:     都失败时切 D
             → 超大 D 的最后兜底
```

| 场景 | 现状 (910B) | 现状 (950) | 改后 (950) |
|------|-----------|-----------|----------|
| N≤8000, batch大 | Normal baseM多行 | PERF baseM≥2 ✅ | PERF ✅ |
| N=12000, 任意batch | **SingleRow** ✅ | **SPLIT** ❌ | **SingleRow** ✅ |
| N=20000 | SliceD | SPLIT | SPLIT |

### 8.2 实现要点

#### 8.2.1 Tiling 数据字段

现有 `AddRmsNormDynamicQuantRegbaseTilingData` 中的字段与 SingleRow 需求的对应：

| 现有字段 | 复用 | SingleRow 中的等价含义 |
|---------|------|---------------------|
| `numM` | ✅ | numFirstDim（行数） |
| `numN` | ✅ | numLastDim（列数） |
| `mPerCore` | ✅ | firstDimPerCore |
| `mLastCore` | ✅ | firstDimPerCoreTail |
| `epsilon` | ✅ | eps |
| `avgFactor` | ✅ | avgFactor |
| `hasSmoothScale1` | ✅ | smooth1Exist |
| `hasSmoothScale2` | ✅ | smooth2Exist + hasY2Scale2 |
| `hasBeta` | ✅ | betaFlag |
| `baseM` | ❌ | 不需要，SingleRow 固定 firstDimPerLoop=1 |
| `baseN` | ❌ | 不需要，SingleRow 不切 N 维度 |
| `baseNDtypeAlign` | ❌ | 不够，这只是输入对齐(=16)，y 为 int8 时需要 32 对齐 |
| `baseNReduceAlign` | ❌ | 不需要，SingleRow 不做 binary-tree reduce |
| `powerSplit` | ❌ | 不需要 |
| `powerLoop` | ❌ | 不需要 |

**`numLastDimAligned` 不需要作为新字段。** Kernel 侧可以从已有字段自行计算：

```cpp
// kernel 侧：T_Y 是模板参数，编译期确定
constexpr uint32_t ALIGN = BLOCK_SIZE / sizeof(T_Y);  // int8→32, fp8→32
uint64_t numLastDimAligned = CeilAlign(tilingData->numN, ALIGN);
```

Host 侧做 UB 预算时，通过 output dtype 算出同样的对齐值即可。两端独立计算，不经过 tiling data。

**结论：`AddRmsNormDynamicQuantRegbaseTilingData` 一个字段都不用改。**

#### 8.2.2 Host 侧 Tiling 改动

`SetTilingParams()` 中原来走 NORMAL 的分支，改用 SingleRow 的 UB 预算公式：

```cpp
// 原 NORMAL 分支 → 改为 SingleRow
uint64_t D_aligned = CeilAlign(numN, BLOCK_SIZE / sizeof(T_Y));  // int8/fp8 → 32
uint64_t ubRequired = 16 * D_aligned + 1024;  // 1024 = 2 * 128 * sizeof(float)

if (ubRequired <= maxUbSize) {
    tilingParams.baseN = numN;      // 全 N，不切片
    tilingParams.baseM = 1;         // 固定 1，实际 kernel 不读
    tilingParams.tilingType = TILING_TYPE_NORMAL;  // key = 100，不变
    return SUCCESS;
}
// 失败则继续走到 SPLIT
```

#### 8.2.3 Kernel 侧

TILING_KEY_IS(100) 时 new 一个 950 SingleRow kernel class，**计算流参考 910B SingleRow，计算细节改成 Regbase 写法**：

- **UB 布局**：与 910B 完全一致——`inRowsQue`(2D) + `yQue`(D) + `xBufFp32`(D) + `yBufFp32`(D) + `smoothBuf`(D) + `scalesQue`(1024B)。总 UB = 16D + const。
- **buffer 复用策略**：inRowsQue 复用为 x1/x2/gamma/beta/smooth2 的加载 buffer，gamma/beta/smooth2 每行重载（DMA 换 UB），smooth1 驻留在 smoothBuf。
- **外层计算流**：AddSingleRow → ComputeRmsNorm → ComputeDynamicQuant → CopyOut，与 910B 一致，ROW_FACTOR=128 行批量写 scale。
- **内层计算细节用 Regbase 改写**：`Cast`→`Mul`→`Add`→`Abs`→`ReduceMax` 这些操作，用 `RegTensor` + `VEC_SCOPE` + `LoadCastRegVF` 改写，寄存器承载中间值，不再频繁 Cast 到 UB。收益：
  - 消除 fp32→fp16→fp32 一次冗余往返（910B 的 x 会经过 yQue 做一次 fp16 中转）
  - gamma/beta/smooth 的加载一步到位（`LoadCastRegVF` 替代 `Cast`→`Mul` 两步）
  - 直接继承 950 已有的 `castTraitFp322Fp8` / `castTraitFp322Hifp8` 等 FP8 量化路径
- **额外适配**：FP8 输出类型（FP8_E4M3FN, FP8_E5M2, HIFP8），直接在 Regbase 已有的 `ComputeY` / CastTraits 基础上加分支。
- **Tiling 数据读取**：从 `AddRmsNormDynamicQuantRegbaseTilingData` 读，字段映射见上表。`numLastDimAligned` 由 kernel 侧从 `numN` + `sizeof(T_Y)` 自行计算，不需要 tiling 传递。

#### 8.2.4 数值一致性分析

将新的 Regbase-SingleRow 分别与 910B SingleRow 和 950 NORMAL 对比：

**A. x = x1 + x2** — 三者一致（fp32 Add → Cast fp16 写 GM），无差异。

**B. ReduceSum（求 x² 的和）**

| | 910B SingleRow | 950 NORMAL | 新 950 SingleRow |
|---|---|---|---|
| 算法 | ReduceSumHalfInterval（手写向量化） | 二分树 reduce | 使用 950 二分树 reduce |
| 累加顺序 | 不同于二分树 | 不同于手写 | 与 950 NORMAL 相同 |

浮点累加顺序不同导致末位 ULP 级差异。新 SingleRow 用 950 二分树 reduce 保证与 950 NORMAL 结果一致。

**C. Rstd 计算**

| | 910B SingleRow | 950 NORMAL | 新 950 SingleRow |
|---|---|---|---|
| 公式 | `1.0 / sqrt(sum*avg + eps)` | Newton-Raphson | 与 NORMAL 一致 |

新 SingleRow 复用 ReduceSumRstd 或 ComputeRstdNewtonRaphson，保证与 950 NORMAL bitwise 一致。

**D. Scale 计算**

| | 910B SingleRow | 950 NORMAL | 新 950 SingleRow |
|---|---|---|---|
| 公式 | `quantMaxVal / max` → 存 `1/scale` | `max * DIV_FACTOR` | 同 950 NORMAL |

数学等价，fp32 末位可能不同。用 `max * DIV_FACTOR` 保证与 950 NORMAL 一致。

**E. INT8 量化路径**

| | 910B SingleRow | 950 NORMAL | 新 950 SingleRow |
|---|---|---|---|
| 路径 | fp32→(rint)→int32→(none)→half→(trunc)→int8 | fp32→(trunc rint)→half→(trunc)→int8 | 同 950 NORMAL |

路径不同但语义等价（round-to-nearest → clamp to int8）。新 SingleRow 用 950 的 ComputeY / CastTraits。

**F. FP8 量化路径** — 910B 不支持。新 950 SingleRow 直接复用 castTraitFp322Fp8 / castTraitFp322Hifp8，与 950 NORMAL 完全一致。

**G. API 语义差异**

| | 910B SingleRow | 950 NORMAL | 新 950 SingleRow |
|---|---|---|---|
| y1 输出条件 | `isOld || outQuant1Flag==1` | `hasSmoothScale1` | `hasSmoothScale1` |
| y2 输出条件 | `oldDouble || outQuant2Flag==1` | `hasSmoothScale2` | `hasSmoothScale2` |

新 SingleRow 使用 950 语义，调度表：

| hasSmooth1 | hasSmooth2 | hasBeta | 行为 |
|---|---|---|---|
| 0 | 0 | 0 | 仅 y1 输出（无 smooth 乘法），scale1 |
| 1 | 0 | 0 | y1 = x\*rstd\*gamma\*smooth1 → quant，scale1 |
| 1 | 1 | 0 | 同上 + y2 = x\*rstd\*gamma\*smooth2 → quant，scale2 |
| 0 | 0 | 1 | y1 = x\*rstd\*gamma+beta → quant，scale1 |
| 1 | 0 | 1 | y1 = (x\*rstd\*gamma+beta)\*smooth1 → quant，scale1 |
| 1 | 1 | 1 | 同上 + y2 = (x\*rstd\*gamma+beta)\*smooth2 → quant，scale2 |

**smoothScale1 / smoothScale2 的输入合法性约束**（来自 `CheckOptionalInput`, tiling_arch35.cpp:77-100）：

`smoothScale1` 和 `smoothScale2` 都是算子的可选输入（optional input），用户传入对应 tensor 即为 true，否则为 false。约束：如果传了 smoothScale2，必须同时传 smoothScale1（不允许只传 scale2 不传 scale1）。

```
hasSmoothScale1 = (smoothScale1Shape != nullptr)
hasSmoothScale2 = (smoothScale2Shape != nullptr)
// 约束: !hasSmoothScale1 && hasSmoothScale2 → 报错
hasY2Scale2 = hasSmoothScale2
```

所以 smoothScale1/smoothScale2 只有三种合法组合（beta 独立，可任意叠加）：

| smoothScale1 | smoothScale2 | 行为 |
|---|---|---|
| 不传 | 不传 | y1 无 smooth 量化，无 y2 输出 |
| 传 | 不传 | y1 用 smoothScale1 量化，无 y2 输出 |
| 传 | 传 | y1 用 smoothScale1 量化，y2 用 smoothScale2 量化，两路 scale 都输出 |

**输入到输出的完整计算公式**（perf.h 推导）：

```
// ===== 公共部分（只算一次） =====
x_fp32 = cast_to_fp32(x1) + cast_to_fp32(x2)
x      = cast_to_T_X(x_fp32)                                   // → 写 xGm

square_sum = Σ_i x_fp32[i]^2                                   // per-row reduce sum of squares
rstd = 1 / sqrt(square_sum * avgFactor + epsilon)               // avgFactor = 1/N

base = x_fp32 * rstd * gamma                                   // element-wise, in fp32
if hasBeta:
    base = base + beta                                          // element-wise

// ===== y1 路径（始终输出） =====
temp1 = base [* smoothScale1]                                   // if hasSmoothScale1
scaley1 = max(|temp1|) * DIV_FACTOR                             // → 写 scale1Gm
y1 = quantize(temp1 / scaley1)                                  // → 写 y1Gm

// ===== y2 路径（hasSmoothScale2 = true 时存在） =====
temp2 = base * smoothScale2                                     // y2 必然有 smoothScale
scaley2 = max(|temp2|) * DIV_FACTOR                             // → 写 scale2Gm
y2 = quantize(temp2 / scaley2)                                  // → 写 y2Gm
```

**DIV_FACTOR 对照**：

| 输出类型 T_Y | DIV_FACTOR | 量化后理论范围 |
|-------------|-----------|--------------|
| int8 | 1/127 | [-127, 127] |
| fp8_e4m3fn | 1/448 | [-448, 448] |
| fp8_e5m2 | 1/57344 | [-57344, 57344] |
| hifp8 | 1/32768 | [-32768, 32768] |

**公式要点**：
- y1 和 y2 共享同一个 `x`、`rstd`、`gamma`、`beta`（公共部分只算一次）
- 两路的 smoothScale 不同，量化 scale 各自独立计算
- `beta` 在 smoothScale 之前加入（`(x*rstd*gamma + beta) * smoothScale`），不在之后

首要是保证与 950 NORMAL 的 bitwise 一致性。与 910B SingleRow 允许末位 ULP 差异。关键措施：
- rstd 计算复用 950 Newton-Raphson 路径
- scale 计算使用 `max * DIV_FACTOR`
- 量化路径复用 950 现有 ComputeY / CastTraits
- 调度逻辑使用 hasSmoothScale1/hasSmoothScale2/hasBeta

#### 8.2.5 Regbase 改写后的关键函数伪代码

**AddSingleRow（Regbase 版）**：寄存器计算，同时产出 fp16（写 GM）和 fp32（留 UB）

```
AddSingleRow(gmOffset):
    x1x2Local = inRowsQue.DeQue()
    x1Addr = (__local_mem__ T_X*)x1x2Local[0].GetPhyAddr()
    x2Addr = (__local_mem__ T_X*)x1x2Local[numLastDimAligned].GetPhyAddr()
    xOutAddr = (__local_mem__ T_X*)yQue.AllocTensor<T_X>().GetPhyAddr()
    xFp32Addr = (__local_mem__ float*)xBufFp32.GetPhyAddr()

    VEC_SCOPE {
        for idx in 0..loopCount(VL步长):
            LoadCastRegVF(x1Reg, x1Addr, idx)       // x1: fp16→fp32 (寄存器)
            LoadCastRegVF(x2Reg, x2Addr, idx)       // x2: fp16→fp32
            Add(xSumReg, x1Reg, x2Reg)              // fp32 加法
            StoreRegAsFp16(xOutAddr, xSumReg, idx)   // 存 fp16 → yQue → DMA 到 xGm
            DataCopy(xFp32Addr+idx*VL, xSumReg)      // 存 fp32 → xBufFp32（后续计算）
    }
    inRowsQue.FreeTensor(x1x2Local)
    DataCopy(xGm[gmOffset], yQue.DeQue<T_X>())      // DMA x→GM
```

**ComputeRmsNorm（Regbase 版）**：两种实现选择
- 方案 A：复用 ReduceSumRstd（与 NORMAL 同一套），保证 bitwise 一致，需构造 x2=0 的伪输入
- 方案 B：独立写 square+reduce+NR-rstd 函数，更简洁

```
ComputeRmsNorm():
    xFp32Addr = xBufFp32.GetPhyAddr()
    gammaLocal = inRowsQue.DeQue()
    gammaAddr = gammaLocal.GetPhyAddr()
    [if beta: betaLocal = inRowsQue.DeQue()]

    // 方案 A: 复用 ReduceSumRstd（square + binary-tree reduce + NR-rsqrt）
    ReduceSumRstd<T_X, true, true, true>(
        rstdReg, xOutDummy, xFp32, xFp32, zeroBuf, reduceBuf,
        0, numLastDimAligned, powerSplit_, avgFactor_, epsilon_)

    VEC_SCOPE {
        for idx in 0..loopCount:
            DataCopy(xReg, xFp32Addr+idx*VL)
            LoadCastRegVF(gammaReg, gammaAddr, idx)  // gamma: fp16→fp32
            Mul(xReg, xReg, rstdReg)                  // * rstd
            Mul(xReg, xReg, gammaReg)                 // * gamma
            [if beta: LoadCastRegVF(betaReg, betaAddr, idx), Add(xReg, xReg, betaReg)]
            DataCopy(xFp32Addr+idx*VL, xReg)          // 写回 xBufFp32
    }
    inRowsQue.FreeTensor(gammaLocal)
    [if beta: inRowsQue.FreeTensor(betaLocal)]
```

**ComputeDynamicQuant（Regbase 版）**：VF0→VF1 两段，与 ComputeYScale 同策略

```
ComputeDynamicQuant(rowIdx, scaleOut, gmOffset):
    xFp32Addr = xBufFp32.GetPhyAddr()
    yTmpAddr  = yBufFp32.GetPhyAddr()  // 复用 yBufFp32 作为 yTmp
    yOutAddr  = yQue.AllocTensor<T_Y>().GetPhyAddr()

    // --- y2 ---
    if (hasSmoothScale2):
        smooth2Local = inRowsQue.DeQue()  // smooth2 每行 DMA
        VEC_SCOPE {  // VF0: yTmp = x * smooth2, running Max → scale2
            Dup(scaleReg, -INFINITY)
            for idx in 0..loopCount:
                DataCopy(xReg, xFp32Addr+idx*VL)
                LoadCastRegVF(sReg, smooth2Addr, idx)
                Mul(xReg, xReg, sReg)
                DataCopy(yTmpAddr+idx*VL, xReg)     // 存 yTmp
                Abs(xReg, xReg), Max(scaleReg, scaleReg, xReg)
            ReduceMax(scaleReg, scaleReg)
            Muls(scaleReg, scaleReg, DIV_FACTOR)    // scale = max * DIV_FACTOR
            DataCopy_FirstElem(scaleOut+128+rowIdx, scaleReg)
        }
        PipeBarrier
        VEC_SCOPE {  // VF1: yTmp / scale → cast → store y2
            for idx in 0..loopCount:
                DataCopy(yReg, yTmpAddr+idx*VL)
                Div(yReg, yReg, scaleReg)
                Cast<DstType>(yReg, yReg)  // 复用 950 CastTraits
                DataCopy_Pack(yOutAddr+numLastDimAligned+idx*VL, yReg)
        }
        inRowsQue.FreeTensor(smooth2Local)

    // --- y1（同样逻辑，smooth1 从 smoothBuf 指针直读，yTmp 覆盖 y2 数据）---
    if (hasSmoothScale1):
        smooth1Addr = smoothBuf.GetPhyAddr()
        VEC_SCOPE { /* VF0: 同 y2 */ }
        PipeBarrier
        VEC_SCOPE { /* VF1: 同 y2 */ }

    yQue.EnQue(yLocal)
```

关键点：
- y2 和 y1 串行执行，复用同一个 yTmp（yBufFp32）
- smooth1 驻留 smoothBuf（VECCALC），直读指针
- smooth2 每行通过 inRowsQue（VECIN）DMA 加载
- rstd 使用 950 Newton-Raphson（方案 A 复用 ReduceSumRstd）
- 量化 scale 使用 `max * DIV_FACTOR`

#### 8.2.6 改动范围

| 文件 | 改动 |
|------|------|
| `op_host/add_rms_norm_dynamic_quant_tiling_arch35.cpp` | `SetTilingParams()` 的 NORMAL 分支改为 SingleRow 的 UB 预算公式 |
| `op_kernel/arch35/` | 新增 `add_rms_norm_dynamic_quant_regbase_single_row.h` |
| `op_kernel/add_rms_norm_dynamic_quant_apt.cpp` | TILING_KEY_IS(100) 改为 new SingleRow kernel |

Tiling 数据结构体无需修改。


---

## 九、910B 与 arch35 Tiling 参数逐字段映射

### 9.1 完全等价（仅名称不同）

| 910B (`AddRmsNormDynamicQuantTilingData`) | arch35 (`AddRmsNormDynamicQuantRegbaseTilingData`) | 语义 |
|---|---|---|
| `numFirstDim` | `numM` | M 方向总行数 |
| `numLastDim` | `numN` | N 方向总列数 |
| `firstDimPerCore` | `mPerCore` | 每个 core 分配的 M 行数 |
| `firstDimPerCoreTail` | `mLastCore` | 最后一个 core 的 M tail 行数 |
| `epsilon` | `epsilon` | RMS norm 的 epsilon |
| `avgFactor` | `avgFactor` | `1.0f / numN`，均值计算因子 |
| `smoothNum1` | `hasSmoothScale1` | 是否存在 smoothScale1 可选输入 |
| `smoothNum2` | `hasSmoothScale2` | 是否存在 smoothScale2 可选输入 |
| `betaFlag` | `hasBeta` | 是否存在 beta 可选输入 |

### 9.2 概念等价但粒度/用途不同

| 910B 参数 | arch35 对应参数 | 本质共性 | 差异 |
|---|---|---|---|
| `firstDimPerLoop` | `baseM` | UB 内一次处理的 M 行数 | 910B 作为循环步长（Normal=1~16, SingleRow=1）；arch35 作为 M 方向 UB 分块大小（Normal=1, Perf=fullLoadM） |
| `lastDimLoopNum` | `powerLoop` | N 维度的循环迭代次数 | 910B SliceD 用 `sliceLen` 切 D；arch35 SplitReduce 用 `powerSplit` 二分切 N |
| `lastDimSliceLen` | `baseN` (`powerSplit`) | N 维度每次迭代处理的元素数 | 910B 固定 8864/8832；arch35 动态选择最大 power-of-2 |
| `numLastDimAligned` | `baseNDtypeAlign` | N 的对齐值 | 910B 是全局对齐（在 tiling 层计算）；arch35 是 per-block 对齐（在 kernel 内自行 `CeilAlign`），不通过 tiling 传递 |

### 9.3 仅在 910B 存在的参数

| 参数 | 说明 | arch35 为何不需要 |
|---|---|---|
| `useCore` | 使用的 core 数量 | arch35 通过 `SetBlockDim` + kernel 内 `GetBlockNum()` 获取，无需 tiling 字段 |
| `lastDimSliceLenTail` | SliceD kernel 的 N 尾块大小 | arch35 SplitReduce 的 tail 在 kernel 内动态计算 `tailN_ = numN_ - (nCnt_-1) * baseN_` |
| `outQuant1Flag` / `outQuant2Flag` | 旧版量化模式标志（-1=旧模式） | arch35 只支持新模式（fp8 输出），不再需要旧版兼容标志 |

### 9.4 仅在 arch35 存在的参数

| 参数 | 说明 | 910B 为何不需要 |
|---|---|---|
| `baseN` | UB N 方向分块大小 | 910B 用全局 `numLastDimAligned` 或 `lastDimSliceLen`，不区分 per-block baseN |
| `baseNDtypeAlign` | dtype 对齐后的 N（`CeilAlign(baseN, 16)`） | 910B 全局对齐 `numLastDimAligned` 等效 |
| `baseNReduceAlign` | reduce 对齐后的 N（`CeilAlign(baseN, 256)`） | 910B Normal/SingleRow 用标量 reduce（不求二分对齐），SliceD 隐式用 `sliceLen` |
| `powerSplit` | 递归二分 reduce 的 pow2 因子 | 910B Normal/SingleRow 用单次 `ReduceSumHalfInterval` 标量 reduce，不做二分 |
| `powerLoop` | N 维度二分循环次数 | 910B 等效于 `lastDimLoopNum`，但语义是二分而非简单切片 |

### 9.5 差异根源

两套参数的核心分歧在于 **UB buffer 管理策略的演进**：

```
910B 模式: "先选 kernel → 填固定参数"
  ├─ Normal:   UB 布局硬编码，firstDimPerLoop 描述循环步长
  ├─ SingleRow: UB 布局硬编码，buffer 重度复用
  └─ SliceD:   UB 布局硬编码，lastDimSliceLen 描述切 D 长度
  所有 kernel 的 buffer 尺寸直接写死在 kernel 代码中

arch35 模式: "先算 UB 容量 → 动态决定分块 → 选 kernel"
  ├─ PERF:     baseM/baseN 由 UB 预算反算
  ├─ SingleRow (100): baseM=1, baseN=numN
  └─ SPLIT:    powerSplit 由 UB 容量反算
  buffer 尺寸 = f(baseM, baseN, baseNDtypeAlign, ...)，在 kernel InitBuffer 中动态计算
```

核心变化：910B 把 buffer 大小**硬编码**在 kernel 代码中；arch35 把 buffer 大小**参数化**，通过 tiling 字段 `baseM`/`baseN`/`baseNDtypeAlign`/`baseNReduceAlign` 传递给 kernel，kernel 据此动态初始化 buffer。这使得 arch35 能用同一套 kernel 代码适配不同的 UB 容量（不同芯片），而不需要像 910B 那样为每种 buffer 布局写一个独立的 kernel class。

