# AddRmsNormDynamicMxQuant 实现文档

本文档详细说明 Tiling（Host 侧切分策略）和 Kernel（Device 侧计算逻辑）的实现细节，结合代码逐步分析执行流程。

## 目录

1. [总体架构](#1-总体架构)
2. [Tiling 实现详解](#2-tiling-实现详解)
3. [Kernel 入口与模板分发](#3-kernel-入口与模板分发)
4. [Full-Load Kernel 流程](#4-full-load-kernel-流程)
5. [Recompute Kernel 流程](#5-recompute-kernel-流程)
6. [VF 量化函数详解](#6-vf-量化函数详解)
7. [类型转换管线](#7-类型转换管线)
8. [关键数据结构](#8-关键数据结构)

---

## 1. 总体架构

算子由 Host 侧和 Device 侧两部分组成：

```
Host 侧（CPU 执行）                    Device 侧（AICore 执行）
┌──────────────────────┐               ┌──────────────────────────────┐
│ _def.cpp             │               │ _apt.cpp                     │
│  算子注册（dtype 组合）│               │  TilingKey 分发 → Kernel 模板│
├──────────────────────┤               ├──────────────────────────────┤
│ _infershape.cpp      │               │ _regbase_full_load.h         │
│  输出 shape/dtype 推导│               │  Full-load 路径 Kernel       │
├──────────────────────┤               ├──────────────────────────────┤
│ _tiling.h            │               │ _regbase_recompute.h         │
│  TilingData 结构定义  │               │  Recompute 路径 Kernel       │
├──────────────────────┤               ├──────────────────────────────┤
│ _tiling_arch35.cpp   │               │ _regbase_common.h            │
│  Tiling 策略计算      │               │  VF 量化函数 + 公共辅助      │
└──────────────────────┘               └──────────────────────────────┘
```

**数据流向**：`_def.cpp` 注册算子签名 → `_infershape.cpp` 推导输出 shape → `_tiling_arch35.cpp` 计算切分参数并选择 TilingKey → `_apt.cpp` 根据 TilingKey 实例化对应的 Kernel 模板类 → Kernel 执行计算。

---

## 2. Tiling 实现详解

**源文件**：`op_host/add_rms_norm_dynamic_mx_quant_tiling_arch35.cpp`

### 2.1 入口函数

```
TilingAddRmsNormDynamicMxQuant(context)
    │
    ├── 获取平台信息（核数、UB 大小、Block 大小）
    ├── 读取输入 shape 和 attr
    ├── 参数校验（FP8 + round_mode 限制）
    ├── 计算 UB 预算
    │
    ├── if rowFactor >= 1:
    │   └── Full-Load 路径 → 设置 FullLoadTilingData
    │
    └── else:
        └── Recompute 路径 → 设置 RecomputeTilingData
```

### 2.2 平台信息获取

`_tiling_arch35.cpp:75-81`：

- `numCore`：AIV 核数量（Ascend950 = 20 核）
- `ubSize`：每核 UB 容量（Ascend950 = 248 KB = 253952 bytes）
- `ubBlockSize`：UB 数据块对齐粒度（32 bytes）
- `vRegSize`：向量寄存器大小（256 bytes）
- `vlfp32`：每次 FP32 向量运算处理的元素数 = 256 / 4 = 64

### 2.3 属性读取与校验

`_tiling_arch35.cpp:87-118`：

1. **检测 optional beta**：`context->GetInputShape(BETA_INDEX)` 是否为 nullptr
2. **读取 round_mode**：字符串属性（"rint"/"floor"/"round"）→ 映射为整数（0/1/2）
3. **硬件约束校验**：如果输出是 FP8 且 round_mode 不是 rint，直接返回 `GRAPH_FAILED`
   ```cpp
   // Ascend950 vcvt f32->f8 only supports ROUND_R (rint)
   bool isFp8 = (dstType == DT_FP8_E4M3FN || dstType == DT_FP8_E5M2);
   if (isFp8 && roundMode != ROUND_MODE_RINT) {
       return ge::GRAPH_FAILED;
   }
   ```

### 2.4 行列维度解析

`_tiling_arch35.cpp:123-131`：

算子将 N 维输入 `x1[d0, d1, ..., dN-1]` 解释为 2D：
- `numRow = d0 * d1 * ... * d_{N-1-gammaDims}` — 所有 batch 维度的乘积
- `numCol = gamma.size()` — hidden_size（最后若干维）

```cpp
for (size_t i = 0; i < xDimNum - gammaDimNum; i++) {
    numRow *= xShape.GetDim(i);
}
```

### 2.5 列对齐和 Scale 维度

`_tiling_arch35.cpp:138-146`：

```cpp
numColAlign = CeilDiv(numCol * curElementByte, ubBlockSize) * ubBlockSize / curElementByte;
scaleNum    = CeilDiv(numCol, MX_BLOCK_SIZE);      // 每 32 元素产生 1 个 scale
scaleNumAlign = CeilAlign(scaleNum, 2);              // 对齐到偶数（FP4 要求）
```

**binAddQuotient**：二叉归约的分裂点，取 numColAlign 的最大 2 的幂次的一半：
```cpp
binAddQuotient = 1 << (63 - __builtin_clzl(numColAlign));
if (binAddQuotient == numColAlign) binAddQuotient /= 2;
```

### 2.6 Full-Load 模式判定

`_tiling_arch35.cpp:160-196`：

UB 预算分为**逐行开销**（乘以 rowFactor）和**固定开销**（仅分配一次）：

**逐行开销（fullLoadPerRow）**：
| Buffer | 大小 | 说明 |
|--------|------|------|
| x1 (双缓冲) | numColAlign × sizeof(T) × 2 | 输入 1 |
| x2 (双缓冲) | numColAlign × sizeof(T) × 2 | 输入 2 |
| xOut (双缓冲) | numColAlign × sizeof(T) × 2 | 残差输出 |
| y (双缓冲) | yBytesPerRow × 2 | FP4: numColAlign/2, FP8: numColAlign |
| mxscale (双缓冲) | flMxscaleBufSize × 2 | scale 输出 |
| xFp32 | numColAlign × 4 | FP32 中间结果 |
| normOut | numColAlign × 2 | **始终 bf16**，非 sizeof(T) |
| rstd | 4 | 每行一个 float |

**固定开销（fullLoadFixedCost）**：
| Buffer | 大小 | 说明 |
|--------|------|------|
| gamma | numColAlign × sizeof(T) | 单缓冲 |
| beta（可选）| numColAlign × sizeof(T) | 有 beta 时分配 |
| maxExp | scaleNumAlign × 2 对齐 | 量化中间 |
| invScale | scaleNumAlign × 2 对齐 | 量化中间 |
| binAdd 工作区 | ~binAddQuotient × 4 | 归约工作区 |

**判定逻辑**：
```cpp
rowFactor = (ubAvail - fullLoadFixedCost) / fullLoadPerRow;
if (rowFactor >= 1) → Full-Load 模式
else                → Recompute 模式
```

### 2.7 Full-Load TilingData 填充

`_tiling_arch35.cpp:198-231`：

```
rowFactor = min(rowFactor, blockFactor)  // 不超过该核的总行数
tilingKey = SelectTilingKey(dstType, quantAlg, isFullLoad=true)
```

`SelectTilingKey` 函数 (`_tiling_arch35.cpp:48-68`) 编码方案：
```
base = full_load ? 1000 : 2000
+0 = FP4_E2M1,  +1 = FP4_E1M2
+2 = FP8_E4M3 (alg=0),  +3 = FP8_E5M2 (alg=0)
+4 = FP8_E4M3 (alg=1),  +5 = FP8_E5M2 (alg=1)
```

### 2.8 Recompute 模式参数计算

`_tiling_arch35.cpp:233-343`：

当整行无法放入 UB 时，沿列方向分 tile。

**baseN 搜索**：从 64 开始，每次翻倍，直到 UB 放不下：
```cpp
while (true) {
    nextBaseN = baseN * 2;
    neededUb = ... (估算所有 buffer 需求)
    if (neededUb > ubAvail || nextBaseN > numCol) break;
    baseN = nextBaseN;
}
baseN = (baseN / MX_BLOCK_SIZE) * MX_BLOCK_SIZE;  // 对齐到 32
```

**Inter-tile 二叉累加参数**：
```
nUbLoops = ceil(numCol / baseN)            // 列方向总 tile 数
powerSplit = largest_pow2 <= nUbLoops      // 二叉树的第一半
mainFoldCount = nUbLoops - powerSplit - (has_tail ? 1 : 0)
foldTail = 最后一个不完整 tile 的列数
```

**多核分配**：
```
mPerCore  = ceil(numRow / numCore)
mLastCore = numRow - (numCore - 1) * mPerCore
```

---

## 3. Kernel 入口与模板分发

**源文件**：`op_kernel/add_rms_norm_dynamic_mx_quant_apt.cpp`

入口函数签名：
```cpp
extern "C" __global__ __aicore__ void add_rms_norm_dynamic_mx_quant(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR gamma, GM_ADDR beta,
    GM_ADDR y, GM_ADDR mxscale, GM_ADDR x,
    GM_ADDR workspace, GM_ADDR tiling)
```

通过 12 个 `TILING_KEY_IS(N)` 分支，实例化对应的模板类：

```cpp
KernelFullLoad<T, U, CeilExp>   // T=DTYPE_X1, U=输出量化类型, CeilExp=是否 quant_alg=1
KernelRecompute<T, U, CeilExp>
```

模板参数组合：
| TilingKey | 模板参数 U | CeilExp |
|-----------|-----------|---------|
| 1000/2000 | `fp4x2_e2m1_t` | false |
| 1001/2001 | `fp4x2_e1m2_t` | false |
| 1002/2002 | `fp8_e4m3fn_t` | false |
| 1003/2003 | `fp8_e5m2_t` | false |
| 1004/2004 | `fp8_e4m3fn_t` | true |
| 1005/2005 | `fp8_e5m2_t` | true |

参数 T 通过编译宏 `DTYPE_X1` 在编译期确定（bf16/fp16/fp32），不需要运行时 TilingKey 区分。

---

## 4. Full-Load Kernel 流程

**源文件**：`op_kernel/arch35/add_rms_norm_dynamic_mx_quant_regbase_full_load.h`

### 4.1 初始化（Init）

`full_load.h:29-97`：

1. **读取 Tiling 参数**到成员变量
2. **计算本核工作行数**：`rowWork = (最后一核?) ? 剩余行 : blockFactor`
3. **设置 GM 指针**：按 `blockFactor * blockIdx` 偏移
   - FP4 的 y 偏移为 `numCol/2`（pack 格式，2 元素 1 字节）
4. **分配 UB Buffer**：
   - x1, x2: 双缓冲，`numColAlign × sizeof(T) × rowFactor`
   - gamma: 单缓冲（全行共享）
   - beta: 可选，单缓冲
   - normOut: **`numColAlign × sizeof(bfloat16_t) × rowFactor`**（始终 bf16，非 sizeof(T)）
   - xFp32: `numColAlign × sizeof(float) × rowFactor`

### 4.2 主循环（Process）

`full_load.h:99-119`：

```
CopyInGamma()           // 一次性加载，全行共享
CopyInBeta()            // 可选

for repeat = 0 to ceil(rowWork / rowFactor):
    curRows = min(剩余行, rowFactor)
    ProcessOneRow(repeat, gammaLocal, betaLocal, curRows, offset)
```

### 4.3 单批次处理（ProcessOneRow）

`full_load.h:140-180`：

```
Step 1: CopyInX(x1, x2)               ← GM → UB (DataCopyPad，支持非对齐 numCol)
Step 2: CalculateXAdd()                ← x1 + x2 → xFp32(fp32) + xOut(T)
Step 3: CopyOutXOut()                  ← UB → GM (残差输出)
Step 4: CalculateSquareReduceSum()     ← sum(xFp32^2) → rstd[row]
Step 5: CalculateRstd()               ← Newton-Raphson: rstd = 1/sqrt(mean(sq) + eps)
Step 6: CalculateNormOut()             ← normOut = gamma * xFp32 * rstd [+ beta] → bf16
Step 7: MxQuantize()                   ← normOut(bf16) → y(fp4/fp8) + mxscale(e8m0)
Step 8: CopyOutY(), CopyOutYScale()    ← UB → GM
```

### 4.4 残差计算（CalculateXAdd）

`full_load.h:196-223`：

在 `__VEC_SCOPE__` 中逐 VL_FP32（64 个 float）处理：
```cpp
for (i = 0; i < loopCount; i++) {
    pregLoop = UpdateMask<float>(sreg);            // 自动处理尾部不足 64 的情况
    LoadTensorForDtypeTIn<T>(x1, x1Reg, preg, off);  // 泛型加载：bf16→fp32 或直接 fp32
    LoadTensorForDtypeTIn<T>(x2, x2Reg, preg, off);
    Add(xSumReg, x1Reg, x2Reg, pregLoop);            // fp32 加法
    DataCopy<float>(xFp32 + off, xSumReg, pregLoop);  // 保存 fp32 中间结果
    StoreTensorForDtypeTOut<T>(xOut + off, xSumReg, pregLoop, off);  // 转回 T 类型写出
}
```

### 4.5 平方归约求和（CalculateSquareReduceSum）

`full_load.h:225-254`：

对每行独立计算 `sum(x^2)`：
```cpp
for (row = 0; row < curRows; row++) {
    __VEC_SCOPE__ {
        Duplicate(accumReg, 0.0f);
        for (i = 0; i < loopCols; i++) {
            DataCopy(xReg, rowAddr + i * VL_FP32);
            Mul(xReg, xReg, xReg, pregLoop);    // x^2
            ReduceSum(partialReg, xReg, pregLoop);  // 一个 VL 内求和
            Add(accumReg, accumReg, partialReg);     // 跨 VL 累加
        }
        DataCopy<DIST_FIRST_ELEMENT_B32>(rstd + row, accumReg);
    }
}
```

### 4.6 逆标准差计算（CalculateRstd）

`full_load.h:256-312`：

Newton-Raphson 3 轮迭代计算 `rstd = 1 / sqrt(var + eps)`：
```
var = sum_sq * avgFactor + epsilon
r = 1 / var
y = sqrt(r)                        // 初始近似
t = var * (-0.5) * y
t1 = 1.5 + t * y                   // 第 1 轮校正
rstd = y * t1
... (第 2 轮 + 第 3 轮校正)
// 特殊值处理：var=Inf → rstd=0, var=0 → rstd=Inf
```

### 4.7 归一化输出（CalculateNormOut）

`full_load.h:314-352`：

对每行，逐 VL_FP32 处理：
```cpp
DataCopy<DIST_BRC_B32>(rstdReg, rstdAddr + row);   // 广播 rstd 到整个寄存器
for (i = 0; i < loopCols; i++) {
    DataCopy(xReg, xFp32 + row * numColAlign + off);
    LoadTensorForDtypeTIn<T>(gamma, gammaReg, preg, off);
    Mul(normReg, xReg, rstdReg);      // x * rstd
    Mul(normReg, normReg, gammaReg);   // * gamma
    if (hasBeta) {
        LoadTensorForDtypeTIn<T>(beta, betaReg, preg, off);
        Add(normReg, normReg, betaReg);  // + beta
    }
    StoreTensorForDtypeTOut<bfloat16_t>(normOut + row * numColAlign, normReg, preg, off);
    // ↑ 关键：无论 T 是什么类型，normOut 始终存为 bf16
}
```

**设计决策**：normOut 始终存为 bf16 而非 T，因为后续 VF 量化函数使用 `DIST_DINTLV_B16` 加载，要求 16-bit 数据。输出精度为 fp4/fp8（远低于 bf16），因此 bf16 中转不损失最终精度。

### 4.8 MX 量化（MxQuantize）

`full_load.h:354-407`：

对每行调用 VF 函数三步流水线：
```cpp
for (row = 0; row < curRows; row++) {
    if constexpr (CeilExp) {
        // quant_alg=1: ceil exponent (仅 FP8)
        vfComputeMaxExpCeilAlg(normOut, maxExp, ...);
        vfComputeScaleCeilAlg(maxExp, mxscale, invScale, ...);
    } else {
        // quant_alg=0: 标准 floor-log2
        vfComputeMaxExp(normOut, maxExp, ...);
        vfComputeScale(maxExp, mxscale, invScale, ...);
    }

    if constexpr (IsFP4<U>) {
        vfComputeDataFP4(normOut, invScale, y, ..., roundMode);
    } else {
        vfComputeDataFP8(normOut, invScale, y, ...);
        // FP8 始终使用 rint（硬件约束，host 侧已校验）
    }
}
```

---

## 5. Recompute Kernel 流程

**源文件**：`op_kernel/arch35/add_rms_norm_dynamic_mx_quant_regbase_recompute.h`

### 5.1 两遍遍历（Two-Pass）策略

当 hidden_size 超过 UB 容量时，无法一次加载整行。采用两遍遍历：

```
Pass 1: 计算 sum(x^2)
    for each tile [0, nUbLoops):
        加载 x1_tile, x2_tile
        计算 (x1+x2)^2
        ReduceSum → tile 内求和
        Inter-tile 二叉累加 → 全行 sum

CalculateRstd: 全行 rstd = 1/sqrt(sum * avgFactor + eps)

Pass 2: Normalize + Quantize
    for each tile [0, nUbLoops):
        重新加载 x1_tile, x2_tile
        x_add = x1 + x2
        CopyOut xOut_tile
        normOut = gamma_tile * x_add * rstd [+ beta_tile]
        MxQuantize(normOut) → y_tile, mxscale_tile
        CopyOut y_tile, mxscale_tile
```

### 5.2 Inter-tile 折叠优化

`recompute.h:168-235`：

为减少 GM 访问次数，Pass 1 使用 **powerSplit 折叠**策略：

```
tiles:      [ 0,  1,  2,  3 | 4,  5,  6 ]
                                 折叠伙伴
powerSplit = 4 (largest pow2 <= 7)
mainFoldCount = 7 - 4 = 3
```

tile 0 与 tile 4 同时加载，`(x1+x2)^2 + (x1_fold+x2_fold)^2` 一起计算，减少循环次数。

```cpp
for (r = 0; r < powerSplit; r++) {
    CopyInXTile(tile r);
    if (r < mainFoldCount) {
        CopyInXFoldTile(tile r + powerSplit);     // 同时加载折叠伙伴
        FoldAddAndSquare(x1, x2, x1_fold, x2_fold, fp32);
    } else {
        AddAndSquare(x1, x2, fp32);
    }
    CalculateSquareReduceSum(fp32);
    UpdateCache(cache, fp32, GetCacheId(r));       // 二叉树累加
}
```

### 5.3 Inter-tile 二叉树缓存

`recompute.h:237-270`：

`GetCacheId(r)` 返回 r+1 的尾部零位数，形成二叉树索引：
```
r=0 → cacheId=0   (直接写入 cache[0])
r=1 → cacheId=1   (读 cache[0]+当前 → cache[1])
r=2 → cacheId=0   (直接写入 cache[0])
r=3 → cacheId=2   (读 cache[0]+cache[1]+当前 → cache[2])
```

最终结果在 `cache[resultCacheID]`（= powerSplit - 1）。

### 5.4 Pass 2 归一化与量化

Pass 2 对每个 tile 重新加载 x1+x2，并加载 gamma/beta tile，执行与 Full-Load 相同的归一化和量化逻辑。区别在于按 tile 输出 y 和 mxscale，需要正确计算 GM 偏移。

---

## 6. VF 量化函数详解

**源文件**：`op_kernel/arch35/add_rms_norm_dynamic_mx_quant_regbase_common.h`

所有量化核心函数使用 `__simd_vf__` 调用约定（Vector Function），提供比 `__VEC_SCOPE__` 更细粒度的数据布局控制。

### 6.1 vfComputeMaxExp（quant_alg=0）

`_regbase_common.h:178-219`：

**目标**：提取每 32 元素组内的最大指数。

**数据流**：
```
normOut(bf16/fp16) → de-interleave 为奇偶两组 → 提取指数域 → Max → ReduceMaxWithDataBlock → maxExpOut
```

**关键步骤**：
1. `DataCopy<DIST_DINTLV_B16>(x0, x1, xAddr, vlForT*2)`：将连续 16-bit 数据拆分为奇偶两组
2. `And(exp, x, emask)`：用掩码提取指数域（BF16: 0x7F80，FP16: 0x7C00）
3. FP16 特殊处理：先检测 NaN/Inf（`Compare(exp, emask)`），再 `Cast<bf16, fp16>` 转换后提取 BF16 指数域
4. `Max(maxExp, exp0, exp1)`：取奇偶组的逐元素最大值
5. `ReduceMaxWithDataBlock(maxExp)`：在每 32 元素块内取最大

### 6.2 vfComputeScale（quant_alg=0，floor-log2）

`_regbase_common.h:222-275`：

**目标**：从 maxExp 计算 MX scale (E8M0) 和 invScale (BF16)。

**计算流程**：
```
maxExp
  → Compare + Select: 钳位到 expLowerBound（防止下溢）
  → sharedExp = maxExp - expLowerBound
  → mxScale = sharedExp >> 7              (E8M0 编码)
  → 特殊值处理: maxExp=Inf → NaN(0xFF), maxExp=0 → 0
  → invScale = BF16_EXP_INVSUB - sharedExp  (BF16 编码的 2^(-sharedExp))
  → 特殊值处理: Inf → NaN(BF16), zero → 0, invSub=sharedExp → specialMin
```

**expLowerBound 值**（由 `GetExpLowerBound<U>()` 提供）：
| 输出类型 | emax | expLowerBound |
|----------|------|---------------|
| FP8_E4M3FN | 8 | 0x0400 |
| FP8_E5M2 | 15 | 0x0780 |
| FP4_E2M1 | 2 | 0x0100 |
| FP4_E1M2 | 0 | 0x0000 |

### 6.3 vfComputeDataFP8

`_regbase_common.h:280-355`：

**目标**：用 invScale 缩放并量化到 FP8。

**BF16 输入路径**（T=bfloat16_t）：
```
1. de-interleave: normOut → x0(偶), x1(奇)
2. 加载 invScale (E2B broadcast 到 32 元素)
3. Mul(x0, x0, invScale)  // bf16 精度乘法
4. Mul(x1, x1, invScale)
5. Interleave: x0, x1 → 恢复原序
6. Cast<bf16→fp32, Layout0>(x0 → fp32_0)   // 偶位元素
7. Cast<bf16→fp32, Layout1>(x0 → fp32_1)   // 奇位元素
8. Interleave: fp32_0, fp32_1 → 恢复原序
9. Cast<fp32→fp8, SAT+RINT>(fp32 → fp8)    // 饱和 + 最近偶数舍入
10. DataCopy<DIST_PACK4_B32>: 4 个 FP8 打包写出
```

**FP16 输入路径**（T=half）额外增加 `Cast<fp16→bf16>` 步骤，然后在 FP32 精度下乘 invScale。

### 6.4 vfComputeDataFP4

`_regbase_common.h:360-472`：

FP4 量化在 invScale 缩放后执行精度预处理，然后打包输出。根据输入 T 类型走不同路径。

**FP16 输入路径（T=half，FP32 域优化）**：

FP16 输入在 FP32 域完成 invScale 乘法和舍入归一化，对齐 `dynamic_mx_quant_tail_axis_optimize_fp16.h` 实现，精度优于 BF16 域基础路径（避免了 fp16→bf16 的中间精度损失）：

```
1. de-interleave: normOut(fp16) → x0(偶), x1(奇)
2. Cast<fp32, fp16, Layout0>(x0 → fp32_x0)   // fp16→fp32，取偶数位元素
   Cast<fp32, fp16, Layout1>(x0 → fp32_x1)   // fp16→fp32，取奇数位元素
3. Cast<fp32, bf16, Layout0>(invScale → fp32_invScale)  // bf16 invScale 转 fp32
4. Mul(fp32_x0, fp32_x0, fp32_invScale)       // FP32 精度乘 invScale
   Mul(fp32_x1, fp32_x1, fp32_invScale)
5. ComputeFP4FromHalf(fp32_x0)                // FP32 域舍入归一化（见下文）
   ComputeFP4FromHalf(fp32_x1)
6. Cast<bf16, fp32, NO_SAT, Layout0>(fp32_x0 → xBf16_0)  // FP32→BF16，不饱和截断
   Cast<bf16, fp32, NO_SAT, Layout0>(fp32_x1 → xBf16_1)
7. Pack<LOWEST>(xBf16_0)                      // 取低半部分
   Pack<LOWEST>(xBf16_1)                      // 取低半部分
8. Interleave(xBf16_0, xBf16_1)               // Layout0 和 Layout1 交错合并
   Interleave(x0, x1)                          // 偶/奇两组交错合并
9. Cast<bf16→fp4x2, UNKNOWN>(xBf16 → fp4)    // 最终量化（traitBf16ToFp4）
10. DataCopy<DIST_PACK4_B32>                  // 写出
```

**BF16 输入路径（T=bfloat16_t，保持不变）**：

BF16 输入在 BF16 域完成 invScale 乘法，无中间精度损失，沿用原有实现：

```
1. de-interleave: normOut(bf16) → x0(偶), x1(奇)
2. 加载 invScale (E2B broadcast 到 32 元素)
3. Mul(x0, x0, invScale)                      // BF16 精度乘法
   Mul(x1, x1, invScale)
4. Interleave(x0, x1)                         // 恢复原序
5. Cast<bf16→fp4x2, UNKNOWN>(xBf16 → fp4)    // 最终量化（traitBf16ToFp4）
6. DataCopy<DIST_PACK4_B32>                   // 写出
```

**vfComputeFP4FromHalf 函数（FP32 域舍入归一化）**：

该函数在 FP32 域对单个寄存器执行量化友好的舍入，逻辑与 `dynamic_mx_quant_tail_axis_optimize_fp16.h` 中的 `CalcElement` 对齐：

- **E2M1 路径**（指数提取+归一化）：
  ```
  1. And(x_int, MANTISSA_MASK)        // 提取尾数域（去掉指数和符号）
  2. ShiftRight(exp, x_int, 23)        // 提取 FP32 指数域 (bits 22:30)
  3. exp = exp - 127 + BIAS_ADJUST     // 调整偏置，映射到 E2M1 指数范围
  4. scale_factor = pow2(exp)           // 计算归一化缩放因子
  5. y = x * scale_factor              // 缩放到 1-bit 尾数精度范围
  6. Truncate(y, RINT)                  // 舍入到 1-bit 尾数精度
  7. y = y * (1 / scale_factor)        // 反向还原 scale
  8. -0 保护：若结果为 -0，置为 +0
  ```

- **E1M2 路径**（简单缩放）：
  ```
  1. y = x * 4.0                       // 左移 2 位（匹配 2-bit 尾数精度）
  2. Truncate(y, RINT)                  // 舍入到整数精度
  3. y = y * 0.25                       // 右移 2 位还原
  ```

**最终 Cast Trait**（`_regbase_common.h`）：

两条路径的最终 Cast 统一使用 `traitBf16ToFp4`（SatMode::UNKNOWN），硬编码 CAST_RINT，不再有 round_mode 运行时分支：

```cpp
Cast<U, bfloat16_t, traitBf16ToFp4>(xQuant, xBf16, maskAllB16);
```

### 6.5 vfComputeMaxExpCeilAlg / vfComputeScaleCeilAlg（quant_alg=1）

`_regbase_common.h:477-593`：

quant_alg=1 仅用于 FP8，使用 ceil exponent 方式计算 scale：

**MaxExp 差异**：提取 |x| 的绝对值最大值（非指数最大值），因为需要在 FP32 精度下计算 `amax / dtype_max`。

**Scale 计算**：
```
S = amax / dtype_max                    // FP32 精度
expBits = S 的指数部分 (>>23)
manBits = S 的尾数部分 (& 0x007FFFFF)
if (manBits > 0 && expBits < 254):     // 尾数非零 → 需要 ceil
    expBits += 1
mxScale = Pack_to_uint16(expBits)       // E8M0 编码
invScale = BF16_EXP_INVSUB - (mxScale << 7)
```

---

## 7. 类型转换管线

### 7.1 CastTrait 定义

`_regbase_common.h:91-118`：

| Trait | Layout | SatMode | RoundMode | 用途 |
|-------|--------|---------|-----------|------|
| `traitFP16ToBF16` | UNKNOWN | UNKNOWN | TRUNC | FP16 → BF16 中转 |
| `traitB16ToB32Layout0` | ZERO | UNKNOWN | UNKNOWN | BF16 → FP32（取偶数位） |
| `traitB16ToB32Layout1` | ONE | UNKNOWN | UNKNOWN | BF16 → FP32（取奇数位） |
| `traitB32ToB8Layout0` | ZERO | SAT | RINT | FP32 → FP8（饱和+rint） |
| `traitB32ToBf16Layout0NoSat` | ZERO | NO_SAT | RINT | FP32 → BF16（FP4 中转，不饱和截断） |
| `traitBf16ToFp4` | ZERO | UNKNOWN | RINT | BF16 → FP4（硬编码 CAST_RINT，FP32 域预处理后精度已足够） |

### 7.2 Layout0/Layout1 机制

BF16 是 16-bit，FP32 是 32-bit。在 regbase 模式下，`Cast<fp32, bf16>` 无法原地 1:1 扩展，而是：
- **Layout0**：提取寄存器中偶数位置的元素 → FP32
- **Layout1**：提取寄存器中奇数位置的元素 → FP32

因此一个 BF16 RegTensor 需要两次 Cast 才能完全转为 FP32，计算完成后用 `Interleave` 将两个 FP32 RegTensor 重新交错合并为连续数据。

### 7.3 LoadTensorForDtypeTIn / StoreTensorForDtypeTOut

`_regbase_common.h:130-155`：

泛型辅助函数，根据 T 类型编译时选择加载/存储方式：
- `T = float`：直接 `DataCopy<DIST_NORM>`
- `T = bf16 或 fp16`：`DataCopy<DIST_UNPACK_B16>` 加载 → `Cast<fp32, T>` 转换

这使得同一段计算代码可以处理 bf16/fp16/fp32 三种输入。

---

## 8. 关键数据结构

### 8.1 FullLoadTilingData 字段说明

| 字段 | 类型 | 含义 | 计算方式 |
|------|------|------|---------|
| numRow | uint64 | 总行数 | batch 维度乘积 |
| numCol | uint64 | hidden_size | gamma.size() |
| numColAlign | uint64 | 对齐列数 | ceil(numCol × sizeof(T) / 32) × 32 / sizeof(T) |
| blockFactor | uint64 | 每核行数 | ceil(numRow / coreNum) |
| rowFactor | uint64 | 每批行数 | (ubAvail - fixedCost) / perRowCost |
| binAddQuotient | uint64 | 二叉归约分裂点 | numColAlign 的最大 pow2 的一半 |
| scaleNum | uint64 | scale 个数 | ceil(numCol / 32) |
| scaleNumAlign | uint64 | 对齐 scale 数 | ceil_align(scaleNum, 2) |
| epsilon | float | RMS epsilon | 用户 attr |
| avgFactor | float | 1 / numCol | 求均值用 |
| dstType | int64 | 输出量化类型 | 35/36/40/41 |
| quantAlg | int64 | 量化算法 | 0 或 1 |
| isFp4 | uint64 | FP4 标记 | dstType ∈ {40,41} ? 1 : 0 |
| roundMode | int64 | 舍入模式 | 0=rint, 1=floor, 2=round |
| hasBeta | uint64 | 是否有 beta | optional input 检测 |

### 8.2 RecomputeTilingData 额外字段

| 字段 | 类型 | 含义 |
|------|------|------|
| baseN | uint64 | 每 tile 列数（32 的倍数，UB 能放下的最大值） |
| nUbLoops | uint64 | 列方向 tile 总数 = ceil(numN / baseN) |
| powerSplit | uint64 | 二叉累加的第一半（最大 pow2 ≤ nUbLoops） |
| mainFoldCount | uint64 | 有完整折叠伙伴的 tile 数 |
| foldTail | uint64 | 最后不完整折叠 tile 的列数（0 表示无尾部） |
| mPerCore | uint64 | 每核行数 |
| mLastCore | uint64 | 最后一核行数 |

### 8.3 Buffer 分类

| 队列类型 | Buffer | 说明 |
|----------|--------|------|
| VECIN (双缓冲) | inQueueX1, inQueueX2 | 输入数据，支持 DMA+计算重叠 |
| VECIN (单缓冲) | inQueueGamma, inQueueBeta | 全行共享，无需双缓冲 |
| VECOUT (双缓冲) | outQueueY, outQueueYScale, outQueueXOut | 输出数据 |
| VECCALC | xFp32Buf, normOutBuf | 计算中间结果 |
| VECCALC | maxExpBuf, invScaleBuf | 量化中间结果 |
| VECCALC | rstdBuf | 逆标准差 |
| VECCALC | binAddBufObj | 二叉归约工作区 |
| VECCALC | cacheBuf (recompute only) | Inter-tile 累加缓存 |
