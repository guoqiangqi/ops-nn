# Clipped SwiGLU 算子设计文档 (Ascend 950 / DAV_3510)

## 1. 算子概述

### 1.1 数学定义
```
sigmoid(x_act) = min(x_act, limit) / (1 + exp(-alpha * min(x_act, limit)))
clip(x_gate) = clamp(x_gate, -limit, limit) + bias
output = sigmoid(x_act) * clip(x_gate)
```

### 1.2 输入输出

| 参数 | 类型 | 约束 |
|------|------|------|
| x | required | DT_FLOAT16 / DT_FLOAT / DT_BF16, ND |
| group_index | optional | DT_INT64, 1D |
| y | required | 同 x dtype, axis维度减半 |

### 1.3 激活方式

**interleaved=True (奇偶激活):**
```
输入: [a0,b0,a1,b1,...] — 交错排列
act = [a0,a1,...] (偶数位), gate = [b0,b1,...] (奇数位)
output = sigmoid(act) * clip(gate)
```

**interleaved=False (左右激活):**
```
输入: [left0,...,left(H-1), right0,...,right(H-1)]
act = left, gate = right
output = sigmoid(act) * clip(gate)
```

---

## 2. Shape 变换 (合轴)

输入 N 维: `(d0,...,d_dim,...,d_{N-1})`
- B = dim 之前所有维度乘积
- 2H = dim 及之后所有维度乘积 (约束: d_dim % 2 == 0)
- 合轴等效: (B, 2H); 输出等效: (B, H)

---

## 3. TilingKey 设计 (TPL 变量化)

```cpp
ASCENDC_TPL_UINT_DECL(isInterleaved, 1, ...)  // 0=False, 1=True (LSB)
ASCENDC_TPL_UINT_DECL(isGroup, 1, ...)        // 0=无group, 1=有  (bit 1)
```

4 种 TilingKey × 3 dtype = 12 编译实例。

Host Tiling: `tilingKey = GET_TPL_TILING_KEY(isInterleavedKey, isGroupKey)`

Kernel 入口 (`clipped_swiglu_apt.cpp`):
```cpp
template <uint64_t isInterleaved, uint64_t isGroup>
extern "C" __global__ __aicore__ void clipped_swiglu_apt(...)
{
    ClippedSwigluKernel<TYPE_X, isInterleaved, isGroup> op(&tilingData, &pipe);
    op.Init(x, groupIndex, y);
    op.Process();
}
```

使用 `if constexpr(isInterleaved)` / `if constexpr(isGroup)` 编译期分派。

---

## 4. TilingData 结构

```cpp
struct ClippedSwigluArch35TilingData {
    int64_t realCoreNum;   // 实际核数
    int64_t dimBatchSize;  // 合轴后 B
    int64_t dim2H;         // 合轴后 2H
    int64_t groupNum;      // group_index 长度
    int64_t ubBFactor;     // UB B方向 batch 数 (默认1)
    int64_t ubHFactor;     // UB H方向 pair 数 (对齐到 blockSize/dtypeSize)
    float   gluAlpha;
    float   gluLimit;
    float   gluBias;
};
```

`isInterleaved` / `isGroup` 由模板参数决定，不进入 TilingData。

---

## 5. UB Buffer 规划

采用 2D 分块 (B × H), 公式分母=`7` 的含义:
- input: `DB_BUFFER * 2 * ubBFactor * ubHFactor`  (= 4 * factor)
- output: `DB_BUFFER * ubBFactor * ubHFactor`       (= 2 * factor)
- vector: `ubBFactor * ubHFactor`                    (= 1 * factor)

### CountUbFactor

```
oneBlockNum = blockSize / dtypeSize
available = (ubSize - (isGroup ? blockSize : 0)) / dtypeSize
ubFactor = floorDiv(available / 7, oneBlockNum) * oneBlockNum
ubHFactor = ubFactor
ubBFactor = 1

// interleaved=False 且 dimH < ubHFactor 时:
ubHFactor = floorDiv(dimH, oneBlockNum) * oneBlockNum
ubBFactor = ubFactor / ubHFactor
```

### Buffer 初始化

| Buffer | 容量 |
|--------|------|
| inQueX  | `DB_BUFFER * ubBFactor * ubHFactor * 2 * sizeof(T)` |
| outQueY | `DB_BUFFER * ubBFactor * ubHFactor * sizeof(T)` |
| vectorBuf | `ubBFactor * ubHFactor * sizeof(T)` |
| reduceSumBuf | `BLOCK_SIZE` (32, 仅 isGroup) |

约束: `groupNum * sizeof(int64_t) <= ubHFactor * 2`。

---

## 6. 多核切分

### interleaved=True
```
pairTotal = dimH * dimBatchSize
hBlockFactor = ceilDiv(pairTotal, coreNumAll)
realCoreNum = ceilDiv(pairTotal, hBlockFactor)
// 前端核和尾核分别计算 hPreBlockNum / hTailNum
```

### interleaved=False — B+H 二维分核
```
// B 方向优先
bBlockFactor = ceilDiv(dimBatchSize, coreNumAll)
bCore = ceilDiv(dimBatchSize, bBlockFactor)

// H 方向
hCore = 1
if (coreNumAll / bCore > 1) {
    hCore = coreNumAll / bCore
    hBlockFactor = ceilDiv(dimH, hCore)
}

realCoreNum = bCore * hCore
if (isGroup) realCoreNum = coreNumAll
```

核内 tiling:
- B方向: `bPreBlockNum / bTailNum`, `bLoopTimes`
- H方向: `hPreBlockNum / hTailNum`, `hLoopTimes`

---

## 7. 计算流程

### 主循环 (Process)

**interleaved=True:**
```
gmOffset = blockIdx * hBlockFactor * 2
for hLoop:
    onceNum = hLoop < lastLoop ? hBlockFactor : hTailNum
    CopyIn(gmOffset, blockLen=onceNum*2)
    inputUb = DeQue
    ComputeVfSwiglu(actAddr[inputUb], gateAddr[inputUb+VF_LEN_FP32], swigluUb,
                    dim0=1, dim1=onceNum)
    FreeTensor(inputUb)
    UbDataCopy(swigluUb → outUb, onceNum)
    CopyOut(gmOffset/2, onceNum)
    gmOffset += hBlockFactor * 2
```

**interleaved=False:**
```
for bLoop (onceBNum):
    for hLoop (onceHNum):
        inGmOff = (bCoreOff+bLoop*bUbFactor)*dimH*2 + hCoreOff+hLoop*hUbFactor
        CopyIn(inGmOff, count=onceBNum, blockLen=onceHNum)
        inputUb = DeQue
        actAddr = inputUb[0]
        gateAddr = inputUb[ubBFactor*ubHFactor]
        ComputeVfSwiglu(actAddr, gateAddr, swigluUb,
                        dim0=onceBNum, dim1=onceHNum)
        FreeTensor(inputUb)
        UbDataCopy(swigluUb → outUb, onceBNum*alignDim1)
        outGmOff = inGmOff / 2
        CopyOut(outGmOff, count=onceBNum, blockLen=onceHNum)
```

### CopyIn

| 模式 | 搬运方式 | 参数 |
|------|---------|------|
| interleaved | 1段 DataCopyPad | blockCount=1, blockLen=onceHNum×2 |
| 左右 | 2段 DataCopyPad (act/gate) | count=onceBNum, blockLen=onceHNum, srcStride=dimH×2-blockLen |

左右模式下 act/gate 分上下半区: `inputUb[0..]` 和 `inputUb[ubBFactor*ubHFactor..]`

### ComputeVfSwiglu

VF 循环 (dim0 × dim1):
```
vfLen = VF_LEN_FP32 * 2 (interleaved) 或 VF_LEN_FP32 (左右)
dim1VfTimes = dim1OnceSize / VF_LEN_FP32
tail = dim1OnceSize % VF_LEN_FP32

for d0[0..dim0VF]:
    for d1[0..dim1VF]:
        // 加载
        if half/bf16: DIST_UNPACK_B16(actAddr, gateAddr)
        else:         DataCopy(float reg)
        Cast(float) / 直接DataCopy(float)
        DeInterleave → actF, gateF
        // Sigmoid(act)
        Mins(actF, limit) → Muls(-alpha) → Exp → Adds(1) → Div(actF, sigmoid)
        // Clamp(gate)
        Mins(gateF, limit) → Maxs(-limit) → Adds(bias)
        // 融合
        Mul(sigmoid, gateF)
        // 写回
        if half/bf16: Cast(dtype) + DIST_PACK_B32
        else:         DataCopy(float)
    tail(mask):
        同上 + UpdateMask(tail)
```

### UbDataCopy

VF → Vec 搬运: `forall i in ceil(aligned/ vfLen): DataCopy(xReg, in[i* vfLen]) → DataCopy(out[i* vfLen], xReg, mask)`

### CopyOut

| 模式 | 参数 |
|------|------|
| interleaved | blockCount=1, dstStride=0 |
| 左右 | count=onceBNum, dstStride=(dimH-blockLen) |

### group_index 处理 (ReduceAllVf)

```
ReduceAllVf(reduceSumUb, groupUb, groupNum)
  → VF Add + ReduceSum → dimB = min(value, dimBatchSize)
```

---

## 8. 数据类型分派

| dtype | VF Load | Cast In | Cast Out | VF Store |
|-------|---------|---------|----------|----------|
| half/bf16 | `DIST_UNPACK_B16` | `CAST_BF16_FP16_TO_FP32` | `CAST_FP32_TO_FP16_BF16` (RINT) | `DIST_PACK_B32` |
| float | Direct `DataCopy` | — | — | Direct `DataCopy` |

使用 `if constexpr(sizeof(T) == sizeof(half))` 编译期分派。

---

## 9. 文件组织 (A3/A5 分离)

| 层 | A3 (ascend910b) | A5 (ascend950) |
|----|----------------|----------------|
| Kernel入口 | `clipped_swiglu.cpp` (`extern "C"`) | `clipped_swiglu_apt.cpp` (`template<uint64_t...>`) |
| Kernel类 | `clipped_swiglu.hpp` (op_kernel/) | `arch35/clipped_swiglu_kernel.h` |
| TilingKey | `tilingKey_=1` | `arch35/clipped_swiglu_tiling_key.h` (TPL) |
| TilingData | `clipped_swiglu_tiling.h` (old-style) | `arch35/clipped_swiglu_tiling_data.h` (MAKE_TILING_DATA) |
| Host Tiling | `clipped_swiglu_tiling.cpp` | `clipped_swiglu_tiling_arch35.cpp` |
| Dispatch | `IsRegbaseSocVersion()` → `Tiling4ClippedSwigluArch35` |
