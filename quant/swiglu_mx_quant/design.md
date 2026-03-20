# SwiGLU MX Quant 算子设计文档

## 1. 算子概述

### 1.1 功能描述

`swiglu_mx_quant` 算子将 SwiGLU 激活函数与 MX（Microscaling）量化相结合，实现端到端的高效计算。该算子接收 FP16/BF16 输入，经过 SwiGLU 激活后输出 FP4/FP8 量化数据及其对应的 scale。

### 1.2 数学公式

#### 标准SwiGLU公式
```
SwiGLU(x) = sigmoid(x₁) × x₂
```
其中 x₁ 和 x₂ 分别为输入的 gate 部分和 up 部分。

#### SwiGLU变体公式（V2模式）
```
y = min(clamp_limit, x₁) × sigmoid(-α × min(clamp_limit, x₁))
result = y × clamp(x₂ + bias, -clamp_limit, clamp_limit)
```

#### MX量化公式
```
scale = 2^(shared_e_max - E_max)
output = round(input × scale)
```
其中 `shared_e_max` 为每个 32 元素块内的最大指数，`E_max` 为目标数据类型的最大指数。

### 1.3 输入输出

| 名称 | 类型 | 形状 | 说明 |
|------|------|------|------|
| x | FP16/BF16 | [M, 2N] | 输入数据（gate+up拼接） |
| group_index (可选) | INT32/INT64 | [G] | 变长行分组索引 |
| y | FP4/FP8 | [M, N] | 量化后输出 |
| mxscale | FP8_E8M0 | [M, N/32] | 每块的scale值 |

### 1.4 支持的TilingKey

| TilingKey | 说明 |
|-----------|------|
| 1000 | activate_dim=-1, axis=-1, 无group_index |
| 1100 | activate_dim=-1, axis=-1, group_index为INT32 |
| 1200 | activate_dim=-1, axis=-1, group_index为INT64 |

---

## 2. UB分配策略

### 2.1 内存布局

```
+------------------ UB ------------------+
|                                        |
|  +-------- inQuex_ (双缓冲) --------+  |  输入数据：存储gate+up
|  |  buffer0: [M×N×2 elements of T]  |  |  大小 = factorSize × 2 × 256 × sizeof(T)
|  |  buffer1: [M×N×2 elements of T]  |  |
|  +-----------------------------------+  |
|                                        |
|  +-------- swigluBuffer_ ------------+ |  SwiGLU中间结果
|  |  [M×N elements of T]              | |  大小 = factorSize × 256 × sizeof(T)
|  +-----------------------------------+  |
|                                        |
|  +-------- outQuey_ (双缓冲) --------+ |  量化输出
|  |  buffer0: FP4: M×N/2 bytes        | |  FP4: factorSize × 128 bytes
|  |          FP8: M×N bytes           | |  FP8: factorSize × 256 bytes
|  |  buffer1: 同上                    | |
|  +-----------------------------------+  |
|                                        |
|  +----- outQueScale_ (双缓冲) -------+ |  Scale输出
|  |  buffer0: [M×N/32 × FP8]          | |  大小 = factorSize × 8 bytes (对齐到64)
|  |  buffer1: 同上                    | |
|  +-----------------------------------+  |
|                                        |
|  +-------- maxExpBuffer_ ------------+ |  最大指数
|  |  [M×N/32 × uint16]                | |  大小 = factorSize × 8 × sizeof(uint16)
|  +-----------------------------------+  |
|                                        |
|  +----- maxhalfScaleBuffer_ ---------+ |  半精度scale（用于量化计算）
|  |  [M×N/32 × uint16]                | |  大小 = factorSize × 8 × sizeof(uint16)
|  +-----------------------------------+  |
|                                        |
|  +----- reduceSumBuffer_ (可选) -----+ |  group_index求和
|  |  [32 bytes]                       | |  仅当存在group_index时分配
|  +-----------------------------------+  |
+----------------------------------------+
```

### 2.2 UB大小计算（以FP16输入、FP4输出为例）

设 `factorSize = maxBasicNumUbDim1 × maxBasicNumUbDim1`，基本块为 1行×256元素：

| 缓冲区 | 大小计算 |
|--------|----------|
| inQuex_ | factorSize × 2 × 256 × 2B = factorSize × 1024B |
| swigluBuffer_ | factorSize × 256 × 2B = factorSize × 512B |
| outQuey_ (FP4) | factorSize × 128B × 2 = factorSize × 256B |
| outQueScale_ | factorSize × 8B × 2 = factorSize × 16B |
| maxExpBuffer_ | factorSize × 16B |
| maxhalfScaleBuffer_ | factorSize × 16B |

**总UB占用 ≈ factorSize × 1840B**

### 2.3 与 dynamic_mx_quant 的UB差异

| 特性 | dynamic_mx_quant | swiglu_mx_quant |
|------|------------------|-----------------|
| 输入缓冲区 | 存储原始输入 | 存储 gate+up 双份数据 |
| 中间缓冲区 | 无 | **swigluBuffer_** 存储SwiGLU结果 |
| 输入大小 | M×N | M×2N（输入维度翻倍） |
| group_index支持 | 无 | **reduceSumBuffer_** 支持变长分组 |

---

## 3. 计算流程

### 3.1 整体流程图

```
┌─────────────────────────────────────────────────────────────────────┐
│                           Process() 主循环                           │
├─────────────────────────────────────────────────────────────────────┤
│  for dim0LoopIdx (行循环)                                            │
│    for dim1LoopIdx (列循环)                                          │
│      ┌──────────────┐                                                │
│      │   CopyIn()   │  GM → inQuex_                                  │
│      └──────┬───────┘                                                │
│             │                                                        │
│             ▼                                                        │
│      ┌──────────────┐                                                │
│      │   Compute()  │                                                │
│      │  ┌─────────────────────────────────────────┐                 │
│      │  │ 1. ComputeVfSwiglu (V1或V2)             │                 │
│      │  │    inQuex_ → swigluBuffer_              │                 │
│      │  │    gate&up → SwiGLU激活结果              │                 │
│      │  └─────────────────────────────────────────┘                 │
│      │  ┌─────────────────────────────────────────┐                 │
│      │  │ 2. ComputeVfMaxExp (OCP或BLAS)          │                 │
│      │  │    swigluBuffer_ → maxExpBuffer_        │                 │
│      │  │    提取每个32元素块的最大指数            │                 │
│      │  └─────────────────────────────────────────┘                 │
│      │  ┌─────────────────────────────────────────┐                 │
│      │  │ 3. ComputeScale (OCP或BLAS)             │                 │
│      │  │    maxExpBuffer_ → outQueScale_         │                 │
│      │  │    maxExpBuffer_ → maxhalfScaleBuffer_  │                 │
│      │  │    计算scale和半精度scale               │                 │
│      │  └─────────────────────────────────────────┘                 │
│      │  ┌─────────────────────────────────────────┐                 │
│      │  │ 4. ComputeData/ComputeDataF8            │                 │
│      │  │    swigluBuffer_ + maxhalfScaleBuffer_  │                 │
│      │  │    → outQuey_                           │                 │
│      │  │    量化计算                             │                 │
│      │  └─────────────────────────────────────────┘                 │
│      └──────┬───────┘                                                │
│             │                                                        │
│             ▼                                                        │
│      ┌──────────────┐                                                │
│      │   CopyOut()  │  outQuey_ → GM_y                               │
│      │              │  outQueScale_ → GM_scale                       │
│      └──────────────┘                                                │
└─────────────────────────────────────────────────────────────────────┘
```

### 3.2 与 dynamic_mx_quant 的流程对比

```
dynamic_mx_quant 流程:
  CopyIn → ComputeMaxExp → ComputeScale → ComputeData → CopyOut
  (直接对输入数据进行量化)

swiglu_mx_quant 流程:
  CopyIn → ComputeVfSwiglu → ComputeVfMaxExp → ComputeScale → ComputeData → CopyOut
  (先计算SwiGLU，再对结果进行量化)
```

**核心差异**：swiglu_mx_quant 在量化前增加了一步 SwiGLU 激活计算，这是两者的本质区别。

---

## 4. SwiGLU模式详解

### 4.1 输入数据分割模式（swigluMode）

#### Mode 0：左右分割
```
输入 x: [gate部分 | up部分]
        ←─── N ───→←─── N ───→

当 activateLeft = 0 (右半部分激活):
  x1 (gate) = x[:, N:]    # 右半部分
  x2 (up)   = x[:, :N]    # 左半部分

当 activateLeft = 1 (左半部分激活):
  x1 (gate) = x[:, :N]    # 左半部分
  x2 (up)   = x[:, N:]    # 右半部分
```

#### Mode 1：奇偶分割
```
输入 x: [x₀, x₁, x₂, x₃, x₄, x₅, ...]
         ↑   ↑   ↑   ↑   ↑   ↑
         偶   奇   偶   奇   偶   奇

x1 (gate): 偶数位置元素 (x₀, x₂, x₄, ...)
x2 (up):   奇数位置元素 (x₁, x₃, x₅, ...)
```

### 4.2 CopyIn 实现细节

```cpp
if (swigluMode_ == 0) {
    // 左右分割模式：分两次搬运
    copyInParam.blockLen = dim1OnceSize * sizeof(T);
    copyInParam.srcStride = (dim1Size_ - dim1OnceSize) * sizeof(T);
    
    // 搬运第一部分（根据activateLeft决定是gate还是up）
    DataCopyPad(xlocal, xGm_[offset], copyInParam, copyPadParams);
    
    // 搬运第二部分
    DataCopyPad(xlocal[...], xGm_[offset+dim1OnceSize], copyInParam, copyPadParams);
} else {
    // 奇偶分割模式：一次搬运，在VF中拆分
    copyInParam.blockLen = dim1OnceSize * 2 * sizeof(T);
    DataCopyPad(xlocal, xGm_[offset], copyInParam, copyPadParams);
}
```

---

## 5. VF函数设计

### 5.1 SwiGLU VF函数

#### ComputeVfSwigluV1（标准SwiGLU）

```cpp
// 公式: sigmoid(x1) × x2
// 输入: x1UbAddr (gate), x2UbAddr (up)
// 输出: swigluUbAddr

__aicore__ inline void ComputeVfSwigluV1(...) {
    for (dim0, dim1) {
        // 1. 加载数据
        DataCopy(vregX1, x1UbAddr, srcIdxOffset);
        DataCopy(vregX2, x2UbAddr, srcIdxOffset);
        
        // 2. 转换为FP32计算
        Cast(vregX1F, vregX1, mask);  // → FP32
        Cast(vregX2F, vregX2, mask);
        
        // 3. 计算sigmoid(x1)
        // sigmoid(x) = x / (1 + exp(-x))
        Muls(negReg, vregX1F, -1.0f, mask);
        Exp(expReg, negReg, mask);
        Adds(addsReg, expReg, 1.0f, mask);
        Div(sigmoidReg, vregX1F, addsReg, mask);
        
        // 4. 计算 sigmoid(x1) × x2
        Mul(outFReg, sigmoidReg, vregX2F, mask);
        
        // 5. 转回原类型并存储
        Cast(outTReg, outFReg, mask);
        DataCopy(swigluUbAddr, outTReg, outOffset, mask);
    }
    
    // 处理尾部数据的padding
    // ...
}
```

#### ComputeVfSwigluV2（带参数的SwiGLU变体）

```cpp
// 公式:
//   gate = min(clamp_limit, x1)
//   sigmoid_gate = gate / (1 + exp(-α × gate))
//   up_clamped = clamp(x2 + bias, -clamp_limit, clamp_limit)
//   output = sigmoid_gate × up_clamped

__aicore__ inline void ComputeVfSwigluV2(...) {
    for (dim0, dim1) {
        // 1. 加载并转换
        DataCopy(vregX1, x1UbAddr, srcIdxOffset);
        DataCopy(vregX2, x2UbAddr, srcIdxOffset);
        Cast(vregX1F, vregX1, mask);
        Cast(vregX2F, vregX2, mask);
        DeInterleave(vregX1DeF, vregX2DeF, vregX1F, vregX2F);
        
        // 2. gate分支：clamp → sigmoid
        Mins(minsReg, vregX1DeF, clampLimit, mask);
        Muls(mulsReg, minsReg, -gluAlpha, mask);
        Exp(expReg, mulsReg, mask);
        Adds(addsReg, expReg, 1.0f, mask);
        Div(sigmoidReg, minsReg, addsReg, mask);
        
        // 3. up分支：clamp → add bias
        Mins(vregX2DeF, vregX2DeF, clampLimit, mask);
        Maxs(vregX2DeF, vregX2DeF, -clampLimit, mask);
        Adds(vregX2DeF, vregX2DeF, gluBias, mask);
        
        // 4. 最终乘法
        Mul(outFReg, sigmoidReg, vregX2DeF, mask);
        
        // 5. 存储结果
        Cast(outTReg, outFReg, mask);
        DataCopy(swigluUbAddr, outTReg, outOffset, mask);
    }
}
```

**V1与V2的关键差异**：
- V1：纯 sigmoid(x) × y，无额外参数
- V2：支持 clamp_limit、gluAlpha、gluBias 三个参数，实现更灵活的激活控制

### 5.2 MaxExp VF函数

#### ComputeVfMaxExpVf（OCP算法）

```cpp
// OCP算法：提取每个元素的最大指数，然后reduce
// 对于每个32元素块，计算max(exponent)

__aicore__ inline void ComputeVfMaxExpVf(...) {
    for (each 256 elements) {
        // 1. 加载数据（deinterleave分离）
        DataCopy(vdExp0, vdExp1, srcAddr, 256);  // DIST_DINTLV_B16
        
        // 2. FP16特殊处理：检测INF/NAN
        if constexpr (IsSame<T, half>::value) {
            And(vdExpSelect0, vdExp0, invalidmaskfp16, mask);
            Compare(invalidDataMask0, vdExpSelect0, invalidmaskfp16, mask);
            Cast(vdExp0BF16, vdExp0, mask);  // FP16 → BF16
            And(vdExpExtract0, vdExp0BF16, expMaskBF16, mask);
            Select(vdExpExtract0, vdExpExtract0, expMaskBF16, invalidDataMask0);
        } else {
            // BF16直接提取指数位
            And(vdExpExtract0, vdExp0, expMaskBF16, mask);
        }
        
        // 3. 取两部分的max
        Max(vdMaxExp, vdExpExtract0, vdExpExtract1, mask);
        
        // 4. Reduce到每块一个max值（每32元素一块）
        ReduceMaxWithDataBlock(vdMaxExp, vdMaxExp, mask);
        
        // 5. 存储结果（非对齐写）
        DataCopyUnAlign(maxExpAddr, vdMaxExp, u1, 8);
    }
}
```

#### ComputeVfMaxExpVfBLAS（BLAS算法）

```cpp
// BLAS算法：取绝对值后reduce max
// max(abs(x)) 然后提取指数

__aicore__ inline void ComputeVfMaxExpVfBLAS(...) {
    for (each 256 elements) {
        // 1. 加载数据
        DataCopy(vdExp0, vdExp1, srcAddr, 256);
        
        // 2. 取绝对值（清除符号位）
        And(vdExp0, vdExp0, absMask16Bit, mask);  // 0x7fff
        And(vdExp1, vdExp1, absMask16Bit, mask);
        
        // 3. Reduce max
        Max(vdMaxExp, vdExp0, vdExp1, mask);
        ReduceMaxWithDataBlock(vdMaxExp, vdMaxExp, mask);
        
        // 4. 存储
        DataCopyUnAlign(maxExpAddr, vdMaxExp, u1, 8);
    }
}
```

**OCP vs BLAS 算法对比**：
| 特性 | OCP算法 | BLAS算法 |
|------|---------|----------|
| 处理方式 | 直接提取指数位 | 取绝对值后提取 |
| INF/NAN处理 | 特殊检测和处理 | 自然处理 |
| 精度 | 更符合OCP规范 | 更接近cuBLAS行为 |
| 适用场景 | FP4量化 | FP8量化（scaleAlg=1） |

### 5.3 Scale VF函数

#### ComputeScale（OCP算法）

```cpp
// 输入: maxExpAddr (最大指数)
// 输出: mxScaleLocalAddr (输出scale), halfScaleLocalAddr (量化用scale)

__aicore__ inline void ComputeScale(...) {
    for (each 128 scale values) {
        // 1. 加载maxExp
        DataCopy(vdMaxExp, maxExpAddr, 128);
        
        // 2. 检测INF/NAN和零值
        Compare(cmpResult, vdMaxExp, expMask, mask);  // INF/NAN?
        Compare(zeroMask, vdMaxExp, zeroRegTensor, mask);  // zero?
        Compare(invalidDataMask, vdMaxExp, maxExpValue, mask);  // 超限?
        
        // 3. 限制最大值
        Select(vdMaxExp, maxExpValue, vdMaxExp, invalidDataMask);
        
        // 4. 计算sharedExp
        // sharedExp = maxExp - Emax (Emax=0x0100 for FP4_E2M1)
        Sub(sharedExp, vdMaxExp, maxExpValue, mask);
        ShiftRights(scaleValue, sharedExp, 7, mask);  // 右移7位(BF16指数偏移)
        
        // 5. 处理特殊情况
        Select(scaleValue, scaleValue, fp8NanRegTensor, cmpResult);  // INF/NAN
        Select(scaleValue, scaleValue, zeroRegTensor, zeroMask);  // zero
        
        // 6. 存储输出scale (FP8_E8M0格式)
        DataCopy(mxScaleLocalAddr, scaleValue, 64, mask);
        
        // 7. 计算半精度scale用于量化
        // halfScale = 0x7F00 - sharedExp (BF16 bias = 127 << 7)
        Sub(halfScale, scaleBias, sharedExp, mask);
        Select(halfScale, halfScale, nanRegTensor, cmpResult);
        Select(halfScale, halfScale, zeroRegTensor, zeroMask);
        
        DataCopy(halfScaleLocalAddr, halfScale, 128, mask);
    }
}
```

### 5.4 量化VF函数

#### ComputeData（FP4量化）

```cpp
// FP4量化：输入 × halfScale → FP4

__aicore__ inline void ComputeData(...) {
    for (each 256 elements) {
        // 1. 加载数据（deinterleave）
        DataCopy(vdExp0, vdExp1, srcAddr, 256);  // 加载128个元素，拆成两组
        DataCopy(halfScaleForMul, halfScaleLocalAddr, 8);  // 加载scale
        
        // 2. FP16特殊路径：需要FP32计算
        if constexpr (IsSame<T, half>::value && roundMode != FLOOR) {
            // 转FP32计算
            Cast(halfScaleForMulFP32, halfScaleForMul, mask);
            Cast(vdExp0ZeroFP32, vdExp0, mask);  // Zero layout
            Cast(vdExp0OneFP32, vdExp0, mask);   // One layout
            
            // 乘scale
            Mul(vdExp0ZeroFP32, vdExp0ZeroFP32, halfScaleForMulFP32, mask);
            Mul(vdExp0OneFP32, vdExp0OneFP32, halfScaleForMulFP32, mask);
            
            // FP4转换（特殊处理）
            ComputeFP4FromHalf(vdExp0ZeroFP32, negZero, mask);
            ComputeFP4FromHalf(vdExp0OneFP32, negZero, mask);
            
            // 转回BF16并interleave
            Cast(vdExp0ZeroBF16, vdExp0ZeroFP32, mask);
            Interleave(vdExp0ZeroBF16, vdExp0OneBF16, ...);
            
            // 最终Cast到FP4
            Cast(vdExp0FP4, vdExp0ZeroBF16, mask);
        } else {
            // BF16直接计算
            Mul(vdExp0, vdExp0, halfScaleForMul, mask);
            Interleave(vdExp0, vdExp1, vdExp0, vdExp1);
            Cast(vdExp0FP4, vdExp0, mask);
        }
        
        // 3. 存储结果（PACK4格式，每32字节4个FP4元素）
        DataCopy(outLocalAddr, vdExp0FP4, 64, mask);
    }
}
```

#### ComputeDataF8（FP8量化）

```cpp
// FP8量化：输入 × halfScale → FP8

__aicore__ inline void ComputeDataF8(...) {
    for (each 256 elements) {
        // 1. 加载数据
        DataCopy(vdExp0, vdExp1, srcAddr, 256);
        DataCopy(halfScaleForMul, halfScaleLocalAddr, 8);
        
        if constexpr (IsSame<T, half>::value) {
            // FP16路径：转FP32计算
            Cast(vdExp0FP32Zero, vdExp0, mask);  // Zero layout
            Cast(vdExp0FP32One, vdExp0, mask);   // One layout
            Cast(floatScaleForMul, halfScaleForMul, mask);
            
            // 乘scale
            Mul(vdExp0FP32Zero, vdExp0FP32Zero, floatScaleForMul, mask);
            Mul(vdExp0FP32One, vdExp0FP32One, floatScaleForMul, mask);
            Interleave(vdExp0FP32Zero, vdExp0FP32One, ...);
            
            // 同样处理vdExp1
            // ...
            
            // Interleave两组结果
            Interleave(vdExp0FP32Zero, vdExp1FP32Zero, ...);
            Interleave(vdExp0FP32One, vdExp1FP32One, ...);
            
            // Cast到FP8（带饱和）
            Cast(vdExp0FP8Zero, vdExp0FP32Zero, mask);  // CAST_RINT
            Cast(vdExp0FP8One, vdExp1FP32Zero, mask);
            Cast(vdExp1FP8Zero, vdExp0FP32One, mask);
            Cast(vdExp1FP8One, vdExp1FP32One, mask);
        } else {
            // BF16路径
            Mul(vdExp0, vdExp0, halfScaleForMul, mask);
            Interleave(vdExp0, vdExp1, vdExp0, vdExp1);
            Cast(vdExp0FP32Zero, vdExp0, mask);
            // ... 类似处理
        }
        
        // 2. 存储结果（4次DataCopy，因为FP8需要4个寄存器）
        DataCopy(outLocalAddr, vdExp0FP8Zero, 64, mask);
        DataCopy(outLocalAddr, vdExp0FP8One, 64, mask);
        DataCopy(outLocalAddr, vdExp1FP8Zero, 64, mask);
        DataCopy(outLocalAddr, vdExp1FP8One, 64, mask);
    }
}
```

---

## 6. Padding处理

### 6.1 VF函数内的Padding

SwiGLU VF函数在计算时直接处理padding，避免额外的数据搬运：

```cpp
// 在ComputeVfSwigluV1/V2中：
// 1. 计算尾部元素数量
uint32_t dim1Tail = dim1OnceSize % 64;  // 64元素为一组
uint16_t dim1TailTimes = (dim1Tail > 0) ? 1 : 0;

// 2. 计算需要padding的数量
uint32_t padNum = alignDim1Out - dim1VfTimes * 64;

// 3. 主循环处理对齐部分
for (dim1vfLoopIdx < dim1VfTimes) {
    // 正常计算
}

// 4. 尾部循环处理非对齐部分
for (dim1TailTimes) {
    // 用mask1控制有效元素
    // 用mask2控制输出padding
}

// 5. 额外padding填充零
for (dim1Tail2) {
    Duplicate(vregX1, 0);  // 填充零
    DataCopy(swigluUbAddr2, vregX1, mask3);  // 写入padding区域
}
```

### 6.2 与 dynamic_mx_quant 的Padding差异

| 特性 | dynamic_mx_quant | swiglu_mx_quant |
|------|------------------|-----------------|
| Padding位置 | DeletePadData函数单独处理 | VF函数内联处理 |
| 数据搬运 | 需要额外搬运到outBuffer_ | 无额外搬运 |
| 代码复杂度 | 较高（需处理DataCopyUnAlign限制） | 较低（在计算时直接处理） |

---

## 7. Group Index支持

### 7.1 功能说明

`group_index` 参数支持变长行分组，允许不同行归属不同的组，实现灵活的量化策略。

### 7.2 实现原理

```cpp
// Init中的处理：
if constexpr (isGroupIndex) {
    // 1. 加载group_index到UB
    DataCopyPad(groupIndexUb, groupIndexGm_[0], copyInParam, copyPadParams);
    
    // 2. AllReduce求总行数
    ReduceAllVf<T_IDX>(reduceSumUb, groupIndexUb, groupIndexNum_);
    
    // 3. 等待V→S同步
    SetFlag<HardEvent::V_S>(eventVS);
    WaitFlag<HardEvent::V_S>(eventVS);
    
    // 4. 根据总行数重新计算分核策略
    int64_t allNum = reduceSumUb.GetValue(0);
    blockFactor_ = allNum / realCoreNum_;
    tailBlock_ = allNum % realCoreNum_;
    // ... 计算各核的循环参数
}
```

### 7.3 ReduceAllVf 实现

```cpp
template <typename T_IDX>
__aicore__ inline void ReduceAllVf(LocalTensor<T_IDX> &reduceSumUb, 
                                    LocalTensor<T_IDX> &groupIndexUb, 
                                    int64_t groupIndexNum_) {
    uint32_t vfTidx = 256 / sizeof(T_IDX);  // 每次处理256/T_IDX个元素
    uint16_t times = groupIndexNum_ / vfTidx;
    
    __VEC_SCOPE__ {
        RegTensor<T_IDX> addReg;
        RegTensor<T_IDX> reduceSumReg;
        RegTensor<T_IDX> srcReg;
        
        Duplicate(addReg, 0);
        MaskReg mask = CreateMask<T_IDX, MaskPattern::ALL>();
        
        // 累加所有元素
        for (i = 0; i < times; i++) {
            DataCopy(srcReg, srcAddr, srcIdxOffset);
            Add(addReg, addReg, srcReg, mask);
        }
        
        // ReduceSum得到最终结果
        ReduceSum(reduceSumReg, addReg, mask);
        
        // 存储结果（只存第一个元素）
        MaskReg maskOne = CreateMask<T_IDX, MaskPattern::VL1>();
        DataCopy(dstAddr, reduceSumReg, maskOne);
    }
}
```

---

## 8. Tiling策略

### 8.1 基本块定义

```
基本块大小：1行 × 256元素（axis=-1时）
- basicDim1 = 1  (行方向的块数)
- basicDim2 = 256 (列方向每块的元素数)
```

### 8.2 UB分配计算

```cpp
// CalculateTiling() 中的UB容量计算：

int64_t availableUB = ubSize - 32 - 128;  // 预留group和对齐空间

int64_t bytesPerIteration = 0;
bytesPerIteration += basicDim1 * basicDim2 * 2 * 2;  // 输入 (FP16, 双缓冲)
bytesPerIteration += basicDim1 * basicDim2 / 2;       // FP4输出 (双缓冲)
// 或 bytesPerIteration += basicDim1 * basicDim2;     // FP8输出 (双缓冲)
bytesPerIteration += basicDim1 * basicDim2 / 32;      // Scale输出 (双缓冲)
bytesPerIteration *= 2;  // 双缓冲
bytesPerIteration += basicDim1 * basicDim2 / 32 * 2;  // maxExp (uint16)
bytesPerIteration += basicDim1 * basicDim2 / 32 * 2;  // halfScale (uint16)
bytesPerIteration += basicDim1 * basicDim2 * 2;       // SwiGLU中间结果

int64_t ubTotalBasicBlock = availableUB / bytesPerIteration;
```

### 8.3 分核策略

```
行数 M 分配到 coreNum 个核：
- frontCoreNum = M % coreNum  (处理 blockFactor+1 行)
- tailCoreNum = coreNum - frontCoreNum  (处理 blockFactor 行)

每个核内的UB循环：
- loopTimesDim0 = ceil(每核行数 / maxBasicNumUbDim1)
- loopTimesDim1 = ceil(每行元素 / (maxBasicNumUbDim2 × 256))
```

---

## 9. 数据类型支持

### 9.1 输入类型

| 类型 | 枚举值 | 说明 |
|------|--------|------|
| FP16 | DT_FLOAT16 | 半精度浮点 |
| BF16 | DT_BF16 | Brain Float16 |

### 9.2 输出类型

| 类型 | 枚举值 | dstType值 | Emax | 说明 |
|------|--------|-----------|------|------|
| FP4_E2M1 | DT_FLOAT4_E2M1 | 40 | 0x0100 | 2位指数，1位尾数 |
| FP4_E1M2 | DT_FLOAT4_E1M2 | 41 | 0x0000 | 1位指数，2位尾数 |
| FP8_E4M3FN | DT_FLOAT8_E4M3FN | 36 | 0x0400 | 4位指数，3位尾数 |
| FP8_E5M2 | DT_FLOAT8_E5M2 | 35 | 0x0780 | 5位指数，2位尾数 |

### 9.3 Round模式

| 模式 | 值 | 说明 |
|------|-----|------|
| RINT | 1 | 四舍五入到最近偶数 |
| FLOOR | 2 | 向下取整 |
| ROUND | 4 | 四舍五入 |

**约束**：FP8输出仅支持RINT模式。

---

## 10. 性能优化要点

### 10.1 双缓冲

所有Queue均采用双缓冲（DB_BUFFER=2），实现搬运与计算的流水线并行。

### 10.2 VF指令优化

1. **Deinterleave**：加载时直接拆分数据，减少额外指令
2. **Interleave**：存储前合并数据，优化内存访问
3. **ReduceMaxWithDataBlock**：单指令完成块内reduce

### 10.3 内存对齐

- Scale输出按32字节对齐
- 输出数据按32字节块对齐
- 使用 `DataCopyUnAlign` 处理非对齐尾部

### 10.4 与 dynamic_mx_quant 的性能对比

| 特性 | dynamic_mx_quant | swiglu_mx_quant |
|------|------------------|-----------------|
| 计算步骤 | 3步 (MaxExp → Scale → Quant) | 4步 (SwigLU → MaxExp → Scale → Quant) |
| UB占用 | 较小 | 较大（多swigluBuffer_） |
| 数据搬运 | 较少 | 输入数据翻倍 |
| Padding开销 | 单独处理 | 内联处理，效率更高 |

---

## 11. 约束与限制

### 11.1 维度约束

- 当前仅支持 `activate_dim = -1` 和 `axis = -1`
- FP4输出：activate_dim 维度必须能被4整除
- FP8输出：activate_dim 维度必须能被2整除

### 11.2 group_index约束

- 仅支持1维张量
- shape[0] ≤ 256
- 数据类型：INT32 或 INT64

### 11.3 算法约束

- FP4输出仅支持 OCP 算法（scaleAlg=0）
- FP8输出支持 OCP（scaleAlg=0）和 BLAS（scaleAlg=1）算法

---

## 12. 代码文件结构

```
swiglu_mx_quant/
├── op_kernel/
│   ├── swiglu_mx_quant_apt.cpp          # Kernel入口
│   └── arch35/
│       ├── swiglu_mx_quant_last_last.h   # 主实现类
│       ├── swiglu_mx_quant_common.h      # 常量定义
│       └── swiglu_mx_quant_tiling_data.h # Tiling数据结构
├── op_host/
│   └── arch35/
│       ├── swiglu_mx_quant_tiling_arch35.cpp  # Tiling实现
│       └── swiglu_mx_quant_tiling_arch35.h    # Tiling类定义
└── design.md                             # 本文档
```