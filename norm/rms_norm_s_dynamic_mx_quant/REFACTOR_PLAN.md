# `rms_norm_s_dynamic_mx_quant` Norm 阶段重构方案

> 严格对齐参考算子 `rms_norm_dynamic_mx_quant` 与 `rms_norm_quant_v2` 的 norm 模板。
> 命名同步 v2 风格（保留 `VL_FP32`），ComputeRstd 走 Newton 精化版。
>
> **目标平台**：ascend950（torino），对应 golden 走 `rms_norm_golden_torino` 分支：
> ```python
> tmpX = x_fp32 * rstd                  # fp32
> y = tmpX * gamma.type(torch.float32)  # fp32（无中间截断）
> return y.type(x.dtype)                 # 仅最终一次 cast
> ```
> kernel 的 ComputeY 一次性 store cast 即对齐 golden_torino，**不做 C3 intermediate cast roundtrip**。

---

## 0. 锁定的设计决策

| 决策 | 值 |
|---|---|
| Helper 接口风格 | v2 参数化风格 |
| 命名 | 同步 v2，**`VL_FP32` 保留** |
| ComputeRstd | Newton 迭代精化 + Inf/Zero 兜底（照搬 v2/参考） |
| Cast roundtrip | **不做 intermediate 截断**（对齐 `rms_norm_golden_torino` + 参考算子结构）；只在最终 store 时通过 `StoreTensorForDtypeTOut` 自带的 cast 一次性截到 DX |
| Phase 结构 | dispatcher 一次调用，helper 内部循环 sub-row（对齐参考） |
| Buffers | 删 `normedFp32Buf` / `xFp32Buf`；新增 `normOutBuf`（DX）/ `xTmpBuf`（fp32 binary fold scratch） |
| MxQuantize 输入 | 改读 `normOutBuf`，不再复用 `inQueueX` 作 `quantDxLocal` |
| Tiling 框架 | 改成 v2 同款 `Ops::NN::Optiling::TilingBaseClass` + `REGISTER_OPS_TILING_TEMPLATE` |

---

## 1. 文件改动总览

| 文件 | 改动类型 | 内容 |
|---|---|---|
| `op_kernel/arch35/rms_norm_s_dynamic_mx_quant_common.h` | 改 | 加常量、`LoadTensorForDtypeTIn` / `StoreTensorForDtypeTOut`、`ComputeRstd` |
| `op_kernel/arch35/rms_norm_s_dynamic_mx_quant_full_load.h` | 大改 | class 重构、ComputeNorm 重写、4 reduce helper、ComputeY、Init/MxQuantize/Process 调整 |
| `op_host/arch35/rms_norm_s_dynamic_mx_quant_tiling_arch35.h` | 改 | 新 tilingData 字段 `colFlodFactor`、删 `colFoldFactor`、`TilingBaseClass` 类层级 |
| `op_host/arch35/rms_norm_s_dynamic_mx_quant_base_tiling.cpp` | 大改 | 入口走 `TilingRegistry::DoTilingImpl`、base class 的 `GetShapeAttrsInfo` / `GetPlatformInfo` / `SetInputParams` / `GetWorkspaceSize` / `DoLibApiTiling` |
| `op_host/arch35/rms_norm_s_dynamic_mx_quant_full_load_tiling.cpp` | 大改 | full load 类的 `IsCapable` / `DoOpTiling` / `GetTilingKey` / `PostTiling` / `SetTilingData` / `PrintTilingData` + `REGISTER_OPS_TILING_TEMPLATE` |

---

## 2. `rms_norm_s_dynamic_mx_quant_common.h` 改动

### 2.1 新增常量

```cpp
constexpr int32_t NUM_ONE = 1;
constexpr int32_t NUM_TWO = 2;
constexpr uint32_t BLK_B32 = 8;  // = 32B / sizeof(float), 硬编码避免反向依赖 full_load.h

// 用于 ComputeRstd 的 Inf/Zero 兜底（照搬 v2）
constexpr float RMS_POS_INF = 0x7F800000;  // float bit pattern for +Inf
constexpr float RMS_ZERO = 0.0f;

// CastTraits（照搬 v2 命名）
// NO_SAT 对齐 golden 的 y.type(torch.bfloat16) 语义（溢出走 +/-inf 不是 clamp）
constexpr CastTrait castTraitF162F32 = {
    RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr CastTrait castTraitF322F16 = {
    RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
```

### 2.2 新增辅助函数 `LoadTensorForDtypeTIn`

```cpp
template <typename T_IN>
__aicore__ inline void LoadTensorForDtypeTIn(
    __local_mem__ T_IN* src, RegTensor<float>& dst, MaskReg& preg, uint32_t offset)
{
    if constexpr (IsSameType<T_IN, float>::value) {
        DataCopy<float, LoadDist::DIST_NORM>(dst, src + offset);
    } else {  // bf16 / fp16
        RegTensor<T_IN> xIn;
        DataCopy<T_IN, LoadDist::DIST_UNPACK_B16>(xIn, src + offset);
        Cast<float, T_IN, castTraitF162F32>(dst, xIn, preg);
    }
}
```

### 2.3 新增辅助函数 `StoreTensorForDtypeTOut`

我们 op 的 `normOutBuf` 是 DX 类型（bf16/fp16/fp32）。**Cast 用 NO_SAT 对齐 golden_torino 的 `y.type(torch.bfloat16)` 语义**（溢出走 ±inf 不是 clamp 到 max-finite，跟 PyTorch 一致）。参考算子 `dynamic_mx_quant_common.h` 的 `StoreTensorForDtypeT` 也用 NO_SAT。

```cpp
template <typename T_OUT>
__aicore__ inline void StoreTensorForDtypeTOut(
    __local_mem__ T_OUT* dst, RegTensor<float>& src, MaskReg& preg, uint32_t offset)
{
    if constexpr (IsSameType<T_OUT, float>::value) {
        DataCopy<T_OUT, StoreDist::DIST_NORM>(dst + offset, src, preg);
    } else {
        RegTensor<T_OUT> xOut;
        Cast<T_OUT, float, castTraitF322F16>(xOut, src, preg);  // NO_SAT, 对齐 golden
        DataCopy<T_OUT, StoreDist::DIST_PACK_B32>(dst + offset, xOut, preg);
    }
}
```

### 2.4 新增 `ComputeRstd`（Newton 精化版，完整照搬 v2）

```cpp
__aicore__ inline void ComputeRstd(
    __local_mem__ float* xReduceTmpLocalUbAddr,
    __local_mem__ float* rstdLocalUbAddr,
    int64_t curUbFactor, float epsilon, float avgFactor)
{
    uint16_t aLoop = static_cast<uint16_t>((curUbFactor + VL_FP32 - 1) / VL_FP32);
    __VEC_SCOPE__
    {
        MaskReg pregMain = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> var, one, r, y, s, t;
        RegTensor<float> scalar1, scalarInf, scalarZero;
        RegTensor<float> t1, t3, t4, rstd;
        MaskReg cmpRegZero, cmpRegInf, pregLoop;

        Duplicate(one, 1.0, pregMain);
        uint32_t sreg0 = static_cast<uint32_t>(curUbFactor);
        for (uint16_t a = 0; a < aLoop; a++) {
            pregLoop = UpdateMask<float>(sreg0);
            Duplicate(scalar1,    float(0.5),    pregLoop);
            Duplicate(scalarInf,  RMS_POS_INF,   pregLoop);
            Duplicate(scalarZero, RMS_ZERO,      pregLoop);
            Duplicate(t1,         float(1.5),    pregLoop);
            Duplicate(s,          float(1.0),    pregLoop);

            DataCopy(var, xReduceTmpLocalUbAddr + a * VL_FP32);
            Muls(var, var, avgFactor, pregLoop);
            Adds(var, var, epsilon,   pregLoop);
            Div(r, one, var, pregLoop);
            Sqrt(y, r, pregLoop);
            Muls(t, var, float(-0.5), pregLoop);
            Mul(t, t, y, pregLoop);                    // t = -0.5 * var * y
            Mula(t1, t, y, pregLoop);                  // t1 = 1.5 + (-0.5*var*y)*y
            Mul(rstd, y, t1, pregLoop);                // 第一次 Newton 精化
            Muls(t3, var, float(-1.0), pregLoop);
            Mula(s, t3, r, pregLoop);
            Muls(t4, rstd, float(-1.0), pregLoop);
            Mula(r, t4, rstd, pregLoop);
            Mula(s, var, r, pregLoop);
            Mul(s, s, rstd, pregLoop);
            Mula(rstd, s, scalar1, pregLoop);          // 第二次 Newton 精化
            CompareScalar(cmpRegZero, var, RMS_POS_INF, pregLoop);
            Select(rstd, scalarZero, rstd, cmpRegZero);
            CompareScalar(cmpRegInf, var, RMS_ZERO, pregLoop);
            Select(rstd, scalarInf, rstd, cmpRegInf);
            DataCopy(rstdLocalUbAddr + a * VL_FP32, rstd, pregLoop);
        }
    }
}
```

注意：**输入和输出 buffer 可以是同一个**（`xReduceTmpLocalUbAddr == rstdLocalUbAddr`）——我们的方案用 `workAddr` 既作 sum 输入又作 rstd 输出，覆盖式更新。

---

## 3. `rms_norm_s_dynamic_mx_quant_full_load.h` 改动

### 3.1 Class 声明 diff

```cpp
template <typename DX, typename DG, typename DY>
class KernelRmsNormSDynamicMxQuant {
public:
    __aicore__ inline KernelRmsNormSDynamicMxQuant() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR gamma, GM_ADDR smooth_scale,
                                GM_ADDR y, GM_ADDR mxscale,
                                const RmsNormSDmqFullLoadTilingData* tiling);
    __aicore__ inline void Process();

private:
    // ---- Data movement ----
    __aicore__ inline void CopyInGamma();
    __aicore__ inline void CopyInSmoothScale();
    __aicore__ inline void CopyInX(uint64_t batchOffset);
    __aicore__ inline void CopyOutY(uint64_t batchOffset);
    __aicore__ inline void CopyOutMxScale(uint64_t batchOffset);

    // ---- Phase 1: RmsNorm ----
    __aicore__ inline void ComputeNorm();

    // Reduce dispatcher (v2 风格 wrapper)
    __aicore__ inline void ComputeSquareReduceSum(
        __local_mem__ DX* xLocalAddr,
        __local_mem__ float* xTmpLocalUbAddr,
        __local_mem__ float* xReduceTmpLocalUbAddr,
        int64_t curUbFactor, int64_t numCol, int64_t numColAlign, int64_t colFlodFactor);

    // 4 个独立 reduce helper（v2 参数化风格）
    __aicore__ inline void CalculateSquareReduceSumRLessThanVL(
        __local_mem__ DX* xLocalAddr,
        __local_mem__ float* xReduceTmpLocalUbAddr,
        int64_t curUbFactor, int64_t numCol, int64_t numColAlign);

    __aicore__ inline void CalculateSquareReduceSumRLessThanTwoVL(
        __local_mem__ DX* xLocalAddr,
        __local_mem__ float* xReduceTmpLocalUbAddr,
        int64_t curUbFactor, int64_t numCol, int64_t numColAlign);

    template <int32_t LAST_LOOP_NUMS>
    __aicore__ inline void CalculateSquareReduceSumRCommon(
        __local_mem__ DX* xLocalAddr,
        __local_mem__ float* xTmpLocalUbAddr,
        __local_mem__ float* xReduceTmpLocalUbAddr,
        int64_t curUbFactor, int64_t numCol, int64_t numColAlign, int64_t colFlodFactor);

    // ComputeY: norm * gamma * smooth → normOutBuf (DX)
    template <bool HasSmooth>
    __aicore__ inline void ComputeY(
        __local_mem__ DX* xLocalAddr,
        __local_mem__ DG* gammaLocalUbAddr,
        __local_mem__ DX* smoothLocalUbAddr,
        __local_mem__ float* rstdLocalUbAddr,
        __local_mem__ DX* yLocalUbAddr,
        int64_t curUbFactor, int64_t numCol, int64_t numColAlign, int64_t yOutputStride);

    // 尾部 pad（type C 修复保留）
    __aicore__ inline void PrepareQuantInputTailPad(LocalTensor<DX>& normOutLocal);

    // ---- Phase 2: MX Quantization ----
    __aicore__ inline void MxQuantize(LocalTensor<DX>& normOutLocal);

    // ... 其余 quant sub-functions 不变 ...

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, DB_NUM> inQueueX;
    TQue<QuePosition::VECIN, 1> inQueueGamma;
    TQue<QuePosition::VECIN, 1> inQueueSmooth;
    TQue<QuePosition::VECOUT, DB_NUM> outQueueY;
    TQue<QuePosition::VECOUT, DB_NUM> outQueueScale;

    // 删除：normedFp32Buf, xFp32Buf
    TBuf<TPosition::VECCALC> normOutBuf;          // NEW: DX 类型 normed 输出
    TBuf<TPosition::VECCALC> xTmpBuf;             // NEW: binary fold partial sum scratch
    TBuf<TPosition::VECCALC> workLocalBuf;        // 复用：sum + rstd（覆盖式）
    TBuf<QuePosition::VECCALC> maxExpBuf;
    TBuf<QuePosition::VECCALC> invScaleBuf;

    // ... GlobalTensor 不变 ...

    // Tiling fields
    uint64_t batchSize, headNum, headDim, headDimAligned, quantRowLen, nMxBlock;
    uint32_t blockFactor, usedCoreNum;
    float epsilon, avgFactor;
    int64_t scaleAlg, roundMode;
    uint32_t rowFactor;
    uint64_t colFlodFactor;                       // NEW（替代旧 colFoldFactor）

    // Derived
    uint32_t rowWork;
    uint32_t hasSmoothScale;
    uint64_t quantRowFp32Aligned;
    uint32_t vlForHalfNumber;
    uint32_t elementAfterReduce;
    uint16_t f8Emax;
    uint32_t dtypeMax;
    __local_mem__ DG* gammaAddr;
    __local_mem__ DX* smoothAddr;
};
```

**删除的成员**：`normedFp32Buf`、`xFp32Buf`、`colFoldFactor`（旧名），以及之前 plan 加的 `xAddr / normedAddr / xFp32Addr / workAddr / hd / hdAligned / xSubRowStride`（v2 风格用参数传，不需要这些 cache 成员）。

**新增的成员**：`normOutBuf` (TBuf<DX>)、`xTmpBuf` (TBuf<float>)、`colFlodFactor` (uint64_t)、`firstVcaddNumCeilAlign` (uint64_t)。

**删除的方法**：`ComputeRstdSubRow` / `ComputeNormedMulGamma` / `ApplySmoothScaleSubRow` / `CastRoundtripSubRow` / 旧的 `PrepareQuantInput`。

class 私有字段最终列表（除 buffer 外）：
```cpp
uint64_t colFlodFactor;          // NEW，二分累加折叠点
uint64_t firstVcaddNumCeilAlign; // NEW，xTmpBuf per sub-row 间距（UB block 对齐）
```

### 3.2 `Init()` 改动

```cpp
template <typename DX, typename DG, typename DY>
__aicore__ inline void KernelRmsNormSDynamicMxQuant<DX, DG, DY>::Init(...)
{
    // ... 读 tiling 字段，包括新的 colFlodFactor 和 firstVcaddNumCeilAlign ...
    colFlodFactor          = tiling->colFlodFactor;
    firstVcaddNumCeilAlign = tiling->firstVcaddNumCeilAlign;   // NEW，从 tiling 拿精确值

    // ... GlobalTensor SetGlobalBuffer 不变 ...

    // Buffer sizes
    // inQueueX 只装 raw x 输入；不再复用作 quantDxLocal，所以不需要 ceilTo quantRowFp32Aligned
    uint64_t xBufElems = (headDim == headDimAligned) ? quantRowLen : (headNum * headDimAligned);
    uint64_t xBufSize = CeilAlign(xBufElems * sizeof(DX), BLOCK_SIZE_BYTES);

    // 新：normOutBuf，DX 类型，容纳 quantRowFp32Aligned 个元素（tail pad 后的全长）
    uint64_t normOutBufSize = CeilAlign(quantRowFp32Aligned * sizeof(DX), BLOCK_SIZE_BYTES);

    // 新：xTmpBuf，per sub-row 的 binary fold partial sums（仅 RCommon 路径用）
    // size = headNum * firstVcaddNumCeilAlign * sizeof(float)
    // firstVcaddNumCeilAlign 由 tiling 计算并通过 tilingData 传入（精确值，省 UB）
    uint64_t xTmpBufSize = CeilAlign(headNum * firstVcaddNumCeilAlign * sizeof(float), BLOCK_SIZE_BYTES);

    uint64_t gammaBufSize = CeilAlign(headDimAligned * sizeof(DG), BLOCK_SIZE_BYTES);
    uint64_t yBufSize = CeilAlign(quantRowFp32Aligned > quantRowLen ? quantRowFp32Aligned : quantRowLen, BLOCK_SIZE_BYTES);
    uint64_t scaleBufSize = CeilAlign(nMxBlock * sizeof(uint16_t), BLOCK_SIZE_BYTES);
    uint64_t workBufSize = ONCE_VEC_SIZE * UNROLL_2 * sizeof(float);  // 2048 B
    uint64_t maxExpBufSize = scaleBufSize;
    uint64_t invScaleBufSize = scaleBufSize;

    // InitBuffer 顺序（按 POSTMORTEM Bug #1 规则：小 TQue 在大 TBuf 之后）
    pipe.InitBuffer(inQueueX,      DB_NUM, xBufSize);
    pipe.InitBuffer(inQueueGamma,  1,      gammaBufSize);
    pipe.InitBuffer(outQueueY,     DB_NUM, yBufSize);
    pipe.InitBuffer(normOutBuf,    normOutBufSize);          // 大 TBuf
    pipe.InitBuffer(workLocalBuf,  workBufSize);             // 大 TBuf
    pipe.InitBuffer(xTmpBuf,       xTmpBufSize);             // 大 TBuf
    // 小 TQue 放最后
    pipe.InitBuffer(outQueueScale, DB_NUM, scaleBufSize);
    pipe.InitBuffer(maxExpBuf,     maxExpBufSize);
    pipe.InitBuffer(invScaleBuf,   invScaleBufSize);

    if (hasSmoothScale) {
        uint64_t smoothBufSize = CeilAlign(quantRowLen * sizeof(DX), BLOCK_SIZE_BYTES);
        pipe.InitBuffer(inQueueSmooth, 1, smoothBufSize);
    }
}
```

### 3.3 `ComputeNorm()` 重写（dispatcher）

```cpp
template <typename DX, typename DG, typename DY>
__aicore__ inline void KernelRmsNormSDynamicMxQuant<DX, DG, DY>::ComputeNorm()
{
    LocalTensor<DX>    xLocal       = inQueueX.DeQue<DX>();
    LocalTensor<DX>    normOutLocal = normOutBuf.Get<DX>();
    LocalTensor<float> xTmpLocal    = xTmpBuf.Get<float>();
    LocalTensor<float> workLocal    = workLocalBuf.Get<float>();

    // 用 __local_mem__ 显式 cast，跟参考算子一致
    __local_mem__ DX*    xLocalAddr           = (__local_mem__ DX*)xLocal.GetPhyAddr();
    __local_mem__ DX*    normOutLocalAddr     = (__local_mem__ DX*)normOutLocal.GetPhyAddr();
    __local_mem__ float* xTmpLocalUbAddr      = (__local_mem__ float*)xTmpLocal.GetPhyAddr();
    __local_mem__ float* workLocalUbAddr      = (__local_mem__ float*)workLocal.GetPhyAddr();

    int64_t numCol      = static_cast<int64_t>(headDim);
    int64_t numColAlign = static_cast<int64_t>(
        (headDim == headDimAligned) ? headDim : headDimAligned);
    int64_t curUbFactor = static_cast<int64_t>(headNum);

    // ===== Phase 1: square reduce sum → workLocalUbAddr[0..headNum-1] =====
    ComputeSquareReduceSum(
        xLocalAddr, xTmpLocalUbAddr, workLocalUbAddr,
        curUbFactor, numCol, numColAlign, static_cast<int64_t>(colFlodFactor));

    // ===== Phase 2: workLocalUbAddr[0..headNum-1] sum → rstd（in-place 覆盖）=====
    ComputeRstd(workLocalUbAddr, workLocalUbAddr, curUbFactor, epsilon, avgFactor);

    // ===== Phase 3: ComputeY → normOutLocal (DX) =====
    int64_t yOutputStride = static_cast<int64_t>(headDim);  // tight pack
    if (hasSmoothScale && smoothAddr != nullptr) {
        ComputeY<true>(xLocalAddr, gammaAddr, smoothAddr, workLocalUbAddr,
                       normOutLocalAddr, curUbFactor, numCol, numColAlign, yOutputStride);
    } else {
        ComputeY<false>(xLocalAddr, gammaAddr, smoothAddr, workLocalUbAddr,
                        normOutLocalAddr, curUbFactor, numCol, numColAlign, yOutputStride);
    }

    inQueueX.FreeTensor(xLocal);

    // ===== Phase 4: tail pad (type C 修复) =====
    PrepareQuantInputTailPad(normOutLocal);
}
```

注意：
- ComputeNorm 只做编排，不再 alloc quantDxLocal、不再 EnQue inQueueX
- normOutLocal 是 TBuf（不是 TQue），不需要 EnQue/DeQue，MxQuantize 直接 Get

### 3.4 `ComputeSquareReduceSum` dispatcher

```cpp
template <typename DX, typename DG, typename DY>
__aicore__ inline void KernelRmsNormSDynamicMxQuant<DX, DG, DY>::ComputeSquareReduceSum(
    __local_mem__ DX* xLocalAddr,
    __local_mem__ float* xTmpLocalUbAddr,
    __local_mem__ float* xReduceTmpLocalUbAddr,
    int64_t curUbFactor, int64_t numCol, int64_t numColAlign, int64_t colFlodFactor)
{
    if (numColAlign <= VL_FP32) {
        CalculateSquareReduceSumRLessThanVL(
            xLocalAddr, xReduceTmpLocalUbAddr, curUbFactor, numCol, numColAlign);
    } else if (numColAlign <= 2 * VL_FP32) {
        CalculateSquareReduceSumRLessThanTwoVL(
            xLocalAddr, xReduceTmpLocalUbAddr, curUbFactor, numCol, numColAlign);
    } else if (numColAlign <= VL_FP32 * VL_FP32 * NUM_TWO) {
        CalculateSquareReduceSumRCommon<NUM_ONE>(
            xLocalAddr, xTmpLocalUbAddr, xReduceTmpLocalUbAddr,
            curUbFactor, numCol, numColAlign, colFlodFactor);
    } else {
        CalculateSquareReduceSumRCommon<NUM_TWO>(
            xLocalAddr, xTmpLocalUbAddr, xReduceTmpLocalUbAddr,
            curUbFactor, numCol, numColAlign, colFlodFactor);
    }
}
```

### 3.5 `CalculateSquareReduceSumRLessThanVL`（照搬 v2，dtype 替换）

```cpp
template <typename DX, typename DG, typename DY>
__aicore__ inline void KernelRmsNormSDynamicMxQuant<DX, DG, DY>::CalculateSquareReduceSumRLessThanVL(
    __local_mem__ DX* xLocalAddr,
    __local_mem__ float* xReduceTmpLocalUbAddr,
    int64_t curUbFactor, int64_t numCol, int64_t numColAlign)
{
    uint32_t colNum      = static_cast<uint32_t>(numCol);
    uint16_t curAloops   = static_cast<uint16_t>(curUbFactor);
    uint32_t colNumAlign = static_cast<uint32_t>(numColAlign);
    __VEC_SCOPE__
    {
        RegTensor<float> xReg, squareReg, sumReg;
        MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
        uint32_t colCountSreg = colNum;
        MaskReg pregLoop = UpdateMask<float>(colCountSreg);
        for (uint16_t i = 0; i < curAloops; i++) {
            LoadTensorForDtypeTIn(xLocalAddr, xReg, pregLoop, (i * colNumAlign));
            Mul(squareReg, xReg, xReg, pregLoop);
            ReduceSum(sumReg, squareReg, pregLoop);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                xReduceTmpLocalUbAddr + i, sumReg, pregOne);
        }
    }
}
```

### 3.6 `CalculateSquareReduceSumRLessThanTwoVL`（照搬 v2）

```cpp
template <typename DX, typename DG, typename DY>
__aicore__ inline void KernelRmsNormSDynamicMxQuant<DX, DG, DY>::CalculateSquareReduceSumRLessThanTwoVL(
    __local_mem__ DX* xLocalAddr,
    __local_mem__ float* xReduceTmpLocalUbAddr,
    int64_t curUbFactor, int64_t numCol, int64_t numColAlign)
{
    uint32_t colNum      = static_cast<uint32_t>(numCol);
    uint32_t colNumAlign = static_cast<uint32_t>(numColAlign);
    uint16_t curAloops   = static_cast<uint16_t>(curUbFactor);

    __VEC_SCOPE__
    {
        RegTensor<float> xReg, xTailReg, squareReg, squareTailReg, addReg, sumReg;
        MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
        MaskReg pregOne  = CreateMask<float, MaskPattern::VL1>();
        uint32_t colTailSreg = colNum - VL_FP32;
        MaskReg pregTail = UpdateMask<float>(colTailSreg);
        for (uint16_t i = 0; i < curAloops; i++) {
            LoadTensorForDtypeTIn(xLocalAddr, xReg, pregFull, (i * colNumAlign));
            Mul(squareReg, xReg, xReg, pregFull);
            LoadTensorForDtypeTIn(xLocalAddr + VL_FP32, xTailReg, pregTail, (i * colNumAlign));
            Mul(squareTailReg, xTailReg, xTailReg, pregTail);
            Add(addReg, squareReg, squareTailReg, pregFull);
            ReduceSum(sumReg, addReg, pregFull);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                xReduceTmpLocalUbAddr + i, sumReg, pregOne);
        }
    }
}
```

### 3.7 `CalculateSquareReduceSumRCommon<LAST_LOOP_NUMS>`（照搬 v2）

```cpp
template <typename DX, typename DG, typename DY>
template <int32_t LAST_LOOP_NUMS>
__aicore__ inline void KernelRmsNormSDynamicMxQuant<DX, DG, DY>::CalculateSquareReduceSumRCommon(
    __local_mem__ DX* xLocalAddr,
    __local_mem__ float* xTmpLocalUbAddr,
    __local_mem__ float* xReduceTmpLocalUbAddr,
    int64_t curUbFactor, int64_t numCol, int64_t numColAlign, int64_t colFlodFactor)
{
    uint32_t colNum      = static_cast<uint32_t>(numCol);
    uint32_t colNumAlign = static_cast<uint32_t>(numColAlign);
    uint32_t colFlodNum  = static_cast<uint32_t>(colFlodFactor);
    uint16_t curAloops   = static_cast<uint16_t>(curUbFactor);

    uint32_t firstFlodTial = static_cast<uint32_t>(colNum - colFlodFactor);
    uint16_t firstFlodAddLoops = static_cast<uint16_t>((firstFlodTial + VL_FP32 - 1) / VL_FP32);
    uint16_t firstFlodWithOutAddLoops =
        static_cast<uint16_t>((colFlodFactor + VL_FP32 - 1) / VL_FP32) - firstFlodAddLoops;

    uint32_t firstVcaddNum = static_cast<uint32_t>((colFlodFactor + VL_FP32 - 1) / VL_FP32);
    uint32_t firstVcaddNumCeilAlign =
        static_cast<uint32_t>((firstVcaddNum + BLK_B32 - 1) / BLK_B32 * BLK_B32);

    __VEC_SCOPE__
    {
        RegTensor<float> xReg1, xReg2, squareReg1, squareReg2, addReg, sumReg;
        RegTensor<float> xReg3, squareReg3, sumReg3;
        MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
        MaskReg pregOne  = CreateMask<float, MaskPattern::VL1>();
        MaskReg pregLoop;

        // ===== first pass =====
        for (uint16_t i = 0; i < curAloops; i++) {
            uint32_t sregfirstFlodTial = firstFlodTial;
            for (uint16_t j = 0; j < firstFlodAddLoops; j++) {
                pregLoop = UpdateMask<float>(sregfirstFlodTial);
                LoadTensorForDtypeTIn(xLocalAddr, xReg1, pregFull,
                                      (i * colNumAlign + j * VL_FP32));
                Mul(squareReg1, xReg1, xReg1, pregFull);
                LoadTensorForDtypeTIn(xLocalAddr + colFlodNum, xReg2, pregFull,
                                      (i * colNumAlign + j * VL_FP32));
                Mul(squareReg2, xReg2, xReg2, pregLoop);
                Add(addReg, squareReg1, squareReg2, pregFull);
                ReduceSum(sumReg, addReg, pregFull);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                    xTmpLocalUbAddr + static_cast<uint32_t>(i * firstVcaddNumCeilAlign + j),
                    sumReg, pregOne);
            }
            for (uint16_t j = 0; j < firstFlodWithOutAddLoops; j++) {
                LoadTensorForDtypeTIn(xLocalAddr + firstFlodAddLoops * VL_FP32, xReg3, pregFull,
                                      (i * colNumAlign + j * VL_FP32));
                Mul(squareReg3, xReg3, xReg3, pregFull);
                ReduceSum(sumReg3, squareReg3, pregFull);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                    xTmpLocalUbAddr + static_cast<uint32_t>(
                        i * firstVcaddNumCeilAlign + firstFlodAddLoops + j),
                    sumReg3, pregOne);
            }
        }

        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

        // ===== second pass =====
        if constexpr (LAST_LOOP_NUMS == NUM_ONE) {
            uint32_t sregSecondReduce = firstVcaddNum;
            MaskReg pregLast = UpdateMask<float>(sregSecondReduce);
            for (uint16_t i = 0; i < curAloops; i++) {
                DataCopy(xReg1, xTmpLocalUbAddr + static_cast<uint32_t>(i * firstVcaddNumCeilAlign));
                ReduceSum(sumReg, xReg1, pregLast);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                    xReduceTmpLocalUbAddr + i, sumReg, pregOne);
            }
        } else if constexpr (LAST_LOOP_NUMS == NUM_TWO) {
            uint32_t sregSecondReduce = firstVcaddNum - VL_FP32;
            MaskReg pregLast = UpdateMask<float>(sregSecondReduce);
            RegTensor<float> shiftLeft;
            for (uint16_t i = 0; i < curAloops; i++) {
                DataCopy(xReg1, xTmpLocalUbAddr + static_cast<uint32_t>(i * firstVcaddNumCeilAlign));
                DataCopy(xReg2, xTmpLocalUbAddr + static_cast<uint32_t>(i * firstVcaddNumCeilAlign + VL_FP32));
                ShiftLefts((RegTensor<uint32_t>&)shiftLeft, (RegTensor<uint32_t>&)xReg2,
                           static_cast<int16_t>(0), pregLast);
                Add(addReg, xReg1, shiftLeft, pregFull);
                ReduceSum(sumReg, addReg, pregFull);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                    xReduceTmpLocalUbAddr + i, sumReg, pregOne);
            }
        }
    }
}
```

### 3.8 `ComputeY<HasSmooth>`（对齐 `rms_norm_golden_torino`：无 intermediate cast roundtrip）

```cpp
template <typename DX, typename DG, typename DY>
template <bool HasSmooth>
__aicore__ inline void KernelRmsNormSDynamicMxQuant<DX, DG, DY>::ComputeY(
    __local_mem__ DX* xLocalAddr,
    __local_mem__ DG* gammaLocalUbAddr,
    __local_mem__ DX* smoothLocalUbAddr,
    __local_mem__ float* rstdLocalUbAddr,
    __local_mem__ DX* yLocalUbAddr,
    int64_t curUbFactor, int64_t numCol, int64_t numColAlign, int64_t yOutputStride)
{
    uint32_t nNum         = static_cast<uint32_t>(numCol);
    uint16_t mloops       = static_cast<uint16_t>(curUbFactor);
    uint16_t nloops       = static_cast<uint16_t>((nNum + VL_FP32 - 1) / VL_FP32);
    uint32_t xInputStride = static_cast<uint32_t>(numColAlign);
    uint32_t yStride      = static_cast<uint32_t>(yOutputStride);

    __VEC_SCOPE__
    {
        RegTensor<float> xReg, rstdReg, gammaReg, smoothReg, yReg;
        MaskReg pregMask;
        for (uint16_t i = 0; i < mloops; i++) {
            uint32_t sreg = nNum;
            DataCopy<float, LoadDist::DIST_BRC_B32>(rstdReg, rstdLocalUbAddr + i);
            for (uint16_t j = 0; j < nloops; j++) {
                pregMask = UpdateMask<float>(sreg);
                uint32_t gammaElemOffset = j * VL_FP32;
                uint32_t xElemOffset     = i * xInputStride + gammaElemOffset;
                uint32_t yElemOffset     = i * yStride + gammaElemOffset;
                LoadTensorForDtypeTIn<DX>(xLocalAddr, xReg, pregMask, xElemOffset);
                Mul(yReg, xReg, rstdReg, pregMask);                      // y = x * rstd
                LoadTensorForDtypeTIn<DG>(gammaLocalUbAddr, gammaReg, pregMask, gammaElemOffset);
                Mul(yReg, yReg, gammaReg, pregMask);                     // y *= gamma
                if constexpr (HasSmooth) {
                    LoadTensorForDtypeTIn<DX>(smoothLocalUbAddr, smoothReg, pregMask, yElemOffset);
                    Mul(yReg, yReg, smoothReg, pregMask);                // y *= smooth
                }
                StoreTensorForDtypeTOut<DX>(yLocalUbAddr, yReg, pregMask, yElemOffset);
            }
        }
    }
}
```

注意：
- **没有 intermediate cast roundtrip**——`x*rstd*gamma` 全程 fp32 在 reg 内完成，仅 store 时 `StoreTensorForDtypeTOut` 自带的 fp32→DX cast 一次截断，bit-exact 对齐 `rms_norm_golden_torino` 的 `y.type(x.dtype)`
- `yElemOffset = i * yStride + j * VL_FP32`，yStride = headDim（tight pack）；当 `hd*sizeof(DX)` 不是 32B 整数倍时仍有 unaligned 写（type B 残留，POSTMORTEM 已确认数据正确）
- smooth 路径用 `yElemOffset`（与 yLocalUbAddr 同样的 offset 推导）—— smoothLocalUbAddr 是 tight pack 的 quantRowLen，跟 yLocal 的 stride 一致，可以共用偏移
- 旧代码的 C3 cast roundtrip（fp32→DX→fp32）是**冗余的**：之前误以为 golden 有 intermediate 截断，实际 950 走 torino 分支没有；删掉 C3 后语义反而**更准确**

### 3.9 `PrepareQuantInputTailPad`（type C 修复保留）

```cpp
template <typename DX, typename DG, typename DY>
__aicore__ inline void KernelRmsNormSDynamicMxQuant<DX, DG, DY>::PrepareQuantInputTailPad(
    LocalTensor<DX>& normOutLocal)
{
    if (quantRowLen % MX_BLOCK_SIZE != 0) {
        uint32_t padStart = static_cast<uint32_t>(quantRowLen);
        uint32_t padEnd   = static_cast<uint32_t>(quantRowFp32Aligned);
        if (padEnd > padStart) {
            if constexpr (IsSameType<DX, float>::value) {
                Duplicate(normOutLocal[padStart], 0.0f, padEnd - padStart);
                PipeBarrier<PIPE_V>();
            } else {
                PipeBarrier<PIPE_ALL>();
                auto u16Tensor = normOutLocal.template ReinterpretCast<uint16_t>();
                for (uint32_t j = padStart; j < padEnd; j++) {
                    u16Tensor.SetValue(j, static_cast<uint16_t>(0));
                }
                PipeBarrier<PIPE_ALL>();
            }
        }
    }
}
```

### 3.10 `MxQuantize` 改造

```cpp
template <typename DX, typename DG, typename DY>
__aicore__ inline void KernelRmsNormSDynamicMxQuant<DX, DG, DY>::MxQuantize(
    LocalTensor<DX>& normOutLocal)
{
    LocalTensor<uint16_t> maxExpLocal   = maxExpBuf.Get<uint16_t>();
    LocalTensor<uint16_t> invScaleLocal = invScaleBuf.Get<uint16_t>();

    // 显式 __local_mem__ cast 跟参考算子一致
    __local_mem__ DX*       srcAddr       = (__local_mem__ DX*)normOutLocal.GetPhyAddr();
    __local_mem__ uint16_t* maxExpAddr    = (__local_mem__ uint16_t*)maxExpLocal.GetPhyAddr();
    __local_mem__ uint16_t* halfScaleAddr = (__local_mem__ uint16_t*)invScaleLocal.GetPhyAddr();

    LocalTensor<uint16_t> mxScaleLocal = outQueueScale.AllocTensor<uint16_t>();
    __local_mem__ uint16_t* mxScaleLocalAddr = (__local_mem__ uint16_t*)mxScaleLocal.GetPhyAddr();

    LocalTensor<int8_t> outLocal = outQueueY.AllocTensor<int8_t>();
    __local_mem__ int8_t* outLocalAddr = (__local_mem__ int8_t*)outLocal.GetPhyAddr();

    uint32_t totalScaleInUB = static_cast<uint32_t>(nMxBlock);
    uint32_t totalCountInUB = totalScaleInUB * MX_BLOCK_SIZE;
    uint16_t loopNum = (totalCountInUB + vlForHalfNumber * DIGIT_TWO - 1) / (vlForHalfNumber * DIGIT_TWO);
    uint16_t loopNumScale = (totalScaleInUB + vlForHalfNumber - 1) / vlForHalfNumber;
    uint32_t vlForFloat32Number = Ops::Base::GetVRegSize() / sizeof(float);
    uint16_t loopNumScale4NV = (totalScaleInUB + vlForFloat32Number - 1) / vlForFloat32Number;

    if (scaleAlg == 0) {
        ComputeMaxExpOCP(srcAddr, maxExpAddr, totalCountInUB, loopNum);
        ComputeScaleOCP(maxExpAddr, mxScaleLocalAddr, halfScaleAddr, totalScaleInUB, loopNumScale);
    } else {
        ComputeMaxExpcuBLAS(srcAddr, maxExpAddr, totalCountInUB, loopNum);
        ComputeScalecuBLAS(maxExpAddr, mxScaleLocalAddr, halfScaleAddr, totalScaleInUB, loopNumScale4NV);
    }
    ComputeData<RoundMode::CAST_TRUNC, RoundMode::CAST_RINT>(
        srcAddr, halfScaleAddr, outLocalAddr, totalCountInUB, loopNum);

    outQueueY.EnQue(outLocal);
    outQueueScale.EnQue(mxScaleLocal);
    // ← 不再 inQueueX.FreeTensor，因为输入已不在 inQueueX
}
```

### 3.11 `Process` 改造

```cpp
template <typename DX, typename DG, typename DY>
__aicore__ inline void KernelRmsNormSDynamicMxQuant<DX, DG, DY>::Process()
{
    if (GetBlockIdx() >= usedCoreNum) return;

    CopyInGamma();
    LocalTensor<DG> gammaLocal = inQueueGamma.DeQue<DG>();
    gammaAddr = (__local_mem__ DG*)gammaLocal.GetPhyAddr();

    CopyInSmoothScale();
    LocalTensor<DX> smoothLocal;
    if (hasSmoothScale) {
        smoothLocal = inQueueSmooth.DeQue<DX>();
        smoothAddr = (__local_mem__ DX*)smoothLocal.GetPhyAddr();
    } else {
        smoothAddr = nullptr;
    }

    uint64_t yBytesPerRow = quantRowLen;

    for (uint32_t row = 0; row < rowWork; row++) {
        uint64_t xOffset = row * quantRowLen;
        CopyInX(xOffset);
        ComputeNorm();                              // 写 normOutBuf
        LocalTensor<DX> normOutLocal = normOutBuf.Get<DX>();
        MxQuantize(normOutLocal);                   // 读 normOutBuf
        CopyOutY(row * yBytesPerRow);
        CopyOutMxScale(row * nMxBlock);
    }

    if (hasSmoothScale) inQueueSmooth.FreeTensor(smoothLocal);
    inQueueGamma.FreeTensor(gammaLocal);
}
```

---

## 4. Tiling 改动

### 4.1 `_tiling_arch35.h`

```cpp
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"
#include "register/op_def_registry.h"
#include "op_host/tiling_base.h"
#include "op_host/tiling_templates_registry.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(RmsNormSDmqFullLoadTilingData)
    TILING_DATA_FIELD_DEF(uint64_t, batchSize);
    TILING_DATA_FIELD_DEF(uint64_t, headNum);
    TILING_DATA_FIELD_DEF(uint64_t, headDim);
    TILING_DATA_FIELD_DEF(uint64_t, headDimAligned);
    TILING_DATA_FIELD_DEF(uint64_t, quantRowLen);
    TILING_DATA_FIELD_DEF(uint64_t, nMxBlock);
    TILING_DATA_FIELD_DEF(uint32_t, blockFactor);
    TILING_DATA_FIELD_DEF(uint32_t, usedCoreNum);
    TILING_DATA_FIELD_DEF(float,    epsilon);
    TILING_DATA_FIELD_DEF(float,    avgFactor);
    TILING_DATA_FIELD_DEF(int64_t,  scaleAlg);
    TILING_DATA_FIELD_DEF(int64_t,  roundMode);
    TILING_DATA_FIELD_DEF(uint32_t, rowFactor);
    TILING_DATA_FIELD_DEF(uint64_t, colFlodFactor);          // 新增：二分累加折叠点
    TILING_DATA_FIELD_DEF(uint64_t, firstVcaddNumCeilAlign); // 新增：xTmpBuf per sub-row 间距
END_TILING_DATA_DEF;
// 删除：colFoldFactor

REGISTER_TILING_DATA_CLASS(RmsNormSDynamicMxQuant, RmsNormSDmqFullLoadTilingData)

struct RmsNormSDynamicMxQuantCompileInfo {
    int64_t totalCoreNum = 0;
    uint64_t maxUbSize = 0;
};

struct RmsNormSDmqRegbaseTilingParams {
    // Platform
    uint64_t maxUbSize{0};
    int64_t totalCoreNum{0};
    int64_t vecLength{64};         // VL_FP32 = 64 for arch35
    int64_t ubBlockSize{32};

    // Input shape
    int64_t batchSize{1};
    int64_t headNum{0};
    int64_t headDim{0};
    int64_t quantRowLen{0};
    int64_t headDimAligned{0};
    int64_t nMxBlock{0};

    // Dtype
    int64_t xDtypeSize{0};
    int64_t gammaDtypeSize{0};
    int64_t xElemSize{0};
    bool hasSmoothScale{false};

    // Computed
    int64_t colFlodFactor{0};
    int64_t firstVcaddNumCeilAlign{0};   // NEW: xTmpBuf per sub-row 间距
    int64_t blockFactor{0};
    int64_t usedCoreNum{0};
    int64_t rowFactor{1};
    int64_t rowFactorMin{1};
    int64_t rowFactorMaxByUb{1};

    // Attrs
    float epsilon{1e-6f};
    float avgFactor{0.0f};
    int64_t scaleAlg{0};
    int64_t roundMode{4};
    int64_t dstType{0};
    bool needGetCompileInfo{false};
};

class RmsNormSDmqRegbaseTilingBase : virtual public Ops::NN::Optiling::TilingBaseClass {
public:
    explicit RmsNormSDmqRegbaseTilingBase(gert::TilingContext* ctx)
        : Ops::NN::Optiling::TilingBaseClass(ctx) {}
    ~RmsNormSDmqRegbaseTilingBase() override = default;
    void Reset(gert::TilingContext* ctx) override { TilingBaseClass::Reset(ctx); }
protected:
    ge::graphStatus GetShapeAttrsInfo() override;
    ge::graphStatus GetPlatformInfo() override;
    ge::graphStatus DoLibApiTiling() override { return ge::GRAPH_SUCCESS; }
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus SetInputParams();
    bool CheckInputDtype();
    bool CheckInputShape();

    RmsNormSDmqRegbaseTilingParams tilingParams;
    const std::string nodeName = "RmsNormSDynamicMxQuant";
};

class RmsNormSDmqRegbaseTilingFullLoad : public RmsNormSDmqRegbaseTilingBase {
public:
    explicit RmsNormSDmqRegbaseTilingFullLoad(gert::TilingContext* ctx)
        : Ops::NN::Optiling::TilingBaseClass(ctx),
          RmsNormSDmqRegbaseTilingBase(ctx) {}
    ~RmsNormSDmqRegbaseTilingFullLoad() override = default;
    void Reset(gert::TilingContext* ctx) override { RmsNormSDmqRegbaseTilingBase::Reset(ctx); }
    void SetTilingData();
    void PrintTilingData();
protected:
    bool IsCapable() override;
    uint64_t GetTilingKey() const override { return 100; }
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus PostTiling() override;
private:
    RmsNormSDmqFullLoadTilingData tilingData;
};

}  // namespace optiling
```

### 4.2 `_base_tiling.cpp`

```cpp
#include "rms_norm_s_dynamic_mx_quant_tiling_arch35.h"
#include "log/log.h"
using namespace ge;

namespace optiling {

ge::graphStatus Tiling4RmsNormSDynamicMxQuant(gert::TilingContext* context)
{
    return Ops::NN::Optiling::TilingRegistry::GetInstance().DoTilingImpl(context);
}

ge::graphStatus TilingPrepare4RmsNormSDynamicMxQuant(gert::TilingParseContext* context)
{
    auto compileInfoPtr = context->GetCompiledInfo<RmsNormSDynamicMxQuantCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfoPtr);
    auto* platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfoPtr->totalCoreNum = platform.GetCoreNumAiv();
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfoPtr->maxUbSize);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(RmsNormSDynamicMxQuant)
    .Tiling(Tiling4RmsNormSDynamicMxQuant)
    .TilingParse<RmsNormSDynamicMxQuantCompileInfo>(TilingPrepare4RmsNormSDynamicMxQuant);

// ===== RmsNormSDmqRegbaseTilingBase 实现 =====

ge::graphStatus RmsNormSDmqRegbaseTilingBase::GetPlatformInfo()
{
    auto compileInfo = context_->GetCompileInfo<RmsNormSDynamicMxQuantCompileInfo>();
    if (compileInfo != nullptr) {
        tilingParams.totalCoreNum = compileInfo->totalCoreNum;
        tilingParams.maxUbSize    = compileInfo->maxUbSize;
    }
    tilingParams.vecLength   = 64;   // VL_FP32 for arch35
    tilingParams.ubBlockSize = 32;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RmsNormSDmqRegbaseTilingBase::GetShapeAttrsInfo()
{
    // 提取 x shape (batchSize, headNum, headDim)
    auto xShapeRef = context_->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xShapeRef);
    const auto& xShape = xShapeRef->GetStorageShape();
    size_t dimNum = xShape.GetDimNum();
    tilingParams.headDim = xShape.GetDim(dimNum - 1);
    tilingParams.headNum = xShape.GetDim(dimNum - 2);
    tilingParams.batchSize = 1;
    for (size_t i = 0; i < dimNum - 2; i++) {
        tilingParams.batchSize *= xShape.GetDim(i);
    }

    // dtype
    auto xDesc = context_->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xDesc);
    ge::DataType xDtype = xDesc->GetDataType();
    tilingParams.xElemSize     = (xDtype == ge::DT_FLOAT) ? 4 : 2;
    tilingParams.xDtypeSize    = tilingParams.xElemSize;
    tilingParams.gammaDtypeSize = (context_->GetInputDesc(1)->GetDataType() == ge::DT_FLOAT) ? 4 : 2;

    tilingParams.hasSmoothScale = (context_->GetOptionalInputTensor(2) != nullptr);

    // attrs
    auto attrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    auto* eps = attrs->GetAttrPointer<float>(0);
    if (eps != nullptr) tilingParams.epsilon = *eps;
    auto* sa = attrs->GetAttrPointer<int64_t>(1);
    if (sa != nullptr) tilingParams.scaleAlg = *sa;
    auto* rmStr = attrs->GetAttrPointer<char>(2);
    if (rmStr != nullptr) {
        std::string s = rmStr;
        if (s == "rint") tilingParams.roundMode = 4;
        else if (s == "round") tilingParams.roundMode = 0;
        else if (s == "floor") tilingParams.roundMode = 1;
    }
    auto* dt = attrs->GetAttrPointer<int64_t>(3);
    if (dt != nullptr) tilingParams.dstType = *dt;

    return SetInputParams();
}

ge::graphStatus RmsNormSDmqRegbaseTilingBase::SetInputParams()
{
    OP_CHECK_IF(!CheckInputDtype(),
        OP_LOGE(nodeName.c_str(), "input dtype check failed"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(!CheckInputShape(),
        OP_LOGE(nodeName.c_str(), "input shape check failed"),
        return ge::GRAPH_FAILED);

    tilingParams.headDimAligned = (tilingParams.headDim * tilingParams.xElemSize + 31) / 32 * 32 / tilingParams.xElemSize;
    tilingParams.quantRowLen = tilingParams.headNum * tilingParams.headDim;
    tilingParams.nMxBlock = (tilingParams.quantRowLen + 31) / 32;
    tilingParams.avgFactor = tilingParams.headDim > 0 ? (1.0f / tilingParams.headDim) : 0.0f;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RmsNormSDmqRegbaseTilingBase::GetWorkspaceSize()
{
    size_t* ws = context_->GetWorkspaceSizes(1);
    if (ws != nullptr) ws[0] = 16 * 1024 * 1024;
    return ge::GRAPH_SUCCESS;
}

bool RmsNormSDmqRegbaseTilingBase::CheckInputDtype() {
    // x: bf16 / fp16 / fp32
    auto xDesc = context_->GetInputDesc(0);
    if (xDesc == nullptr) return false;
    ge::DataType xDtype = xDesc->GetDataType();
    if (xDtype != ge::DT_BF16 && xDtype != ge::DT_FLOAT16 && xDtype != ge::DT_FLOAT) {
        OP_LOGE(nodeName.c_str(), "x dtype must be bf16/fp16/fp32, got %d", (int)xDtype);
        return false;
    }
    // gamma: 与 x 同 dtype（或 fp32）
    auto gammaDesc = context_->GetInputDesc(1);
    if (gammaDesc == nullptr) return false;
    ge::DataType gDtype = gammaDesc->GetDataType();
    if (gDtype != xDtype && gDtype != ge::DT_FLOAT) {
        OP_LOGE(nodeName.c_str(), "gamma dtype must match x or be fp32, got %d", (int)gDtype);
        return false;
    }
    // smooth（可选）: 必须与 x 同 dtype
    if (tilingParams.hasSmoothScale) {
        auto sDesc = context_->GetOptionalInputDesc(2);
        if (sDesc != nullptr && sDesc->GetDataType() != xDtype) {
            OP_LOGE(nodeName.c_str(), "smooth_scale dtype must match x, got %d",
                    (int)sDesc->GetDataType());
            return false;
        }
    }
    // y 输出（FP8 量化）的校验由 dstType attr 承担，这里不查
    return true;
}

bool RmsNormSDmqRegbaseTilingBase::CheckInputShape() {
    return tilingParams.headDim > 0 && tilingParams.headNum > 0 && tilingParams.batchSize > 0;
}

}  // namespace optiling
```

### 4.3 `_full_load_tiling.cpp`

```cpp
#include "rms_norm_s_dynamic_mx_quant_tiling_arch35.h"
#include "op_host/tiling_templates_registry.h"   // 显式 include，REGISTER_OPS_TILING_TEMPLATE 来自这里
#include "log/log.h"
#include <algorithm>

namespace optiling {

constexpr int64_t HEAD_DIM_MAX = 16384;
constexpr int64_t MIN_COPY_BYTES = 4;
constexpr int64_t MX_BLK = 32;
constexpr int64_t DB_NUM = 2;
constexpr int64_t BLOCK_BYTES = 32;
constexpr int64_t VL_FP32_TILING = 64;
constexpr int64_t BLK_B32_TILING = 8;

static int64_t CeilAlign(int64_t x, int64_t a) { return (x + a - 1) / a * a; }
static int64_t CeilDiv(int64_t x, int64_t a) { return (x + a - 1) / a; }

bool RmsNormSDmqRegbaseTilingFullLoad::IsCapable()
{
    // 1. headDim 上限
    OP_CHECK_IF(tilingParams.headDim > HEAD_DIM_MAX,
        OP_LOGI(nodeName.c_str(), "FullLoad not capable: headDim=%ld > %ld",
                tilingParams.headDim, HEAD_DIM_MAX),
        return false);

    // 2. colFlodFactor = 2^floor(log2(headDimAligned - 1))
    int64_t hdA = tilingParams.headDimAligned;
    if (hdA <= 1) {
        tilingParams.colFlodFactor = 1;
    } else {
        int64_t v = hdA - 1;
        int64_t r = 1;
        while (r <= v) r <<= 1;
        tilingParams.colFlodFactor = r >> 1;
    }

    // 2.5. firstVcaddNumCeilAlign = CeilAlign(CeilDiv(colFlodFactor, VL_FP32), BLK_B32)
    //      存到 tilingParams 给 kernel Init 用，省得 kernel 重复算
    int64_t firstVcaddNum = CeilDiv(tilingParams.colFlodFactor, VL_FP32_TILING);
    tilingParams.firstVcaddNumCeilAlign = CeilAlign(firstVcaddNum, BLK_B32_TILING);

    // 3. UB 占用估算
    int64_t hd = tilingParams.headDim;
    int64_t qrl = tilingParams.quantRowLen;
    int64_t nMx = tilingParams.nMxBlock;
    int64_t qrAligned = nMx * MX_BLK;
    int64_t xElem = tilingParams.xElemSize;
    int64_t headNum = tilingParams.headNum;

    // inQueueX 只装 raw x 输入；不再复用，所以不再 ceil 到 quantRowFp32Aligned
    int64_t xBufElems = (hd == hdA) ? qrl : (headNum * hdA);
    int64_t xBufSize = CeilAlign(xBufElems * xElem, BLOCK_BYTES);

    int64_t normOutBufSize = CeilAlign(qrAligned * xElem, BLOCK_BYTES);

    // xTmpBuf: headNum × firstVcaddNumCeilAlign × 4
    int64_t xTmpBufSize = CeilAlign(headNum * tilingParams.firstVcaddNumCeilAlign * 4, BLOCK_BYTES);

    int64_t gammaBufSize = CeilAlign(hdA * tilingParams.gammaDtypeSize, BLOCK_BYTES);
    int64_t workBufSize = 256 * 2 * 4;  // 2048 B
    int64_t smoothBufSize = tilingParams.hasSmoothScale ? CeilAlign(qrl * xElem, BLOCK_BYTES) : 0;

    int64_t yBufSize = CeilAlign(std::max(qrl, qrAligned), BLOCK_BYTES);
    int64_t scaleBufSize = CeilAlign(((nMx + 1) / 2 * 2) * 2, BLOCK_BYTES);
    int64_t maxExpBufSize = scaleBufSize;

    int64_t fixedUbSize = gammaBufSize + workBufSize + smoothBufSize + xTmpBufSize + normOutBufSize;
    int64_t perRowUbSize = DB_NUM * xBufSize
                         + DB_NUM * yBufSize
                         + DB_NUM * scaleBufSize
                         + maxExpBufSize    // maxExpBuf
                         + maxExpBufSize;   // invScaleBuf

    int64_t avail = (int64_t)tilingParams.maxUbSize - fixedUbSize;
    OP_CHECK_IF(avail <= 0,
        OP_LOGI(nodeName.c_str(), "FullLoad not capable: fixed UB %ld > maxUb %lu",
                fixedUbSize, tilingParams.maxUbSize),
        return false);

    int64_t rowFactorMaxByUb = avail / perRowUbSize;
    int64_t rowFactorMin = (nMx >= MIN_COPY_BYTES) ? 1 : ((MIN_COPY_BYTES + nMx - 1) / nMx);
    OP_CHECK_IF(rowFactorMaxByUb < rowFactorMin,
        OP_LOGI(nodeName.c_str(), "FullLoad not capable: rowFactorMax=%ld < min=%ld",
                rowFactorMaxByUb, rowFactorMin),
        return false);

    tilingParams.rowFactorMin     = rowFactorMin;
    tilingParams.rowFactorMaxByUb = rowFactorMaxByUb;
    return true;
}

ge::graphStatus RmsNormSDmqRegbaseTilingFullLoad::DoOpTiling()
{
    int64_t coreNum = tilingParams.totalCoreNum;
    tilingParams.blockFactor = CeilDiv(tilingParams.batchSize, coreNum);
    tilingParams.usedCoreNum = CeilDiv(tilingParams.batchSize, tilingParams.blockFactor);

    int64_t rfMax = std::min((int64_t)tilingParams.blockFactor, tilingParams.rowFactorMaxByUb);
    int64_t rf = std::max(tilingParams.rowFactorMin, rfMax);
    if (rf > 1 && tilingParams.blockFactor % rf != 0) {
        while (rf > tilingParams.rowFactorMin && tilingParams.blockFactor % rf != 0) rf--;
    }
    tilingParams.rowFactor = rf;

    SetTilingData();
    PrintTilingData();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RmsNormSDmqRegbaseTilingFullLoad::PostTiling()
{
    context_->SetBlockDim(tilingParams.usedCoreNum);
    auto* raw = context_->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(context_, raw);
    tilingData.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(tilingData.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

void RmsNormSDmqRegbaseTilingFullLoad::SetTilingData()
{
    tilingData.set_batchSize(tilingParams.batchSize);
    tilingData.set_headNum(tilingParams.headNum);
    tilingData.set_headDim(tilingParams.headDim);
    tilingData.set_headDimAligned(tilingParams.headDimAligned);
    tilingData.set_quantRowLen(tilingParams.quantRowLen);
    tilingData.set_nMxBlock(tilingParams.nMxBlock);
    tilingData.set_blockFactor(tilingParams.blockFactor);
    tilingData.set_usedCoreNum(tilingParams.usedCoreNum);
    tilingData.set_epsilon(tilingParams.epsilon);
    tilingData.set_avgFactor(tilingParams.avgFactor);
    tilingData.set_scaleAlg(tilingParams.scaleAlg);
    tilingData.set_roundMode(tilingParams.roundMode);
    tilingData.set_rowFactor(tilingParams.rowFactor);
    tilingData.set_colFlodFactor(tilingParams.colFlodFactor);
    tilingData.set_firstVcaddNumCeilAlign(tilingParams.firstVcaddNumCeilAlign);
}

void RmsNormSDmqRegbaseTilingFullLoad::PrintTilingData() {
    OP_LOGI(nodeName.c_str(),
        "TilingData: batch=%ld headNum=%ld headDim=%ld hdA=%ld quantRowLen=%ld nMxBlock=%ld "
        "blockFactor=%ld usedCoreNum=%ld colFlodFactor=%ld rowFactor=%ld",
        tilingParams.batchSize, tilingParams.headNum, tilingParams.headDim,
        tilingParams.headDimAligned, tilingParams.quantRowLen, tilingParams.nMxBlock,
        (int64_t)tilingParams.blockFactor, (int64_t)tilingParams.usedCoreNum,
        tilingParams.colFlodFactor, (int64_t)tilingParams.rowFactor);
}

REGISTER_OPS_TILING_TEMPLATE(RmsNormSDynamicMxQuant, RmsNormSDmqRegbaseTilingFullLoad, 100);

}  // namespace optiling
```

---

## 5. CSV 测试覆盖

加 1-2 条触发 RCommon 路径的用例（headDim > 2*VL_FP32 = 128）：

```csv
RmsNormSDmq_bf16_bf16_e4m3_ocp_largeR,...,"([1, 2, 200], [200], None)",...,"([1, 2, 200], [1, 13])",...
RmsNormSDmq_fp16_fp16_e4m3_ocp_largeR,...,"([1, 2, 200], [200], None)",...,"([1, 2, 200], [1, 13])",...
```

可选：再加一条 `headDim=10000` 触发 `LAST_LOOP_NUMS=2` 路径。

---

## 6. 执行步骤

| Step | 内容 | 走 subagent？ |
|---|---|---|
| 1 | common.h：加常量、`LoadTensorForDtypeTIn`、`StoreTensorForDtypeTOut`、`ComputeRstd` | 我直接 Edit |
| 2 | full_load.h：class 声明 + Init + ComputeNorm dispatcher + 4 reduce helper + ComputeY + PrepareQuantInputTailPad + MxQuantize + Process 改造 | **subagent**（大改） |
| 3 | 编译 + 跑现有 ti=0/1/13/14/15/16/17 验证精度 + assertion 计数 | 我跑 |
| 4 | tiling _arch35.h：类层级、tilingData 字段、Params 结构 | 我直接 Write |
| 5 | tiling _base_tiling.cpp：入口 + base class 实现 | 我直接 Write |
| 6 | tiling _full_load_tiling.cpp：IsCapable + DoOpTiling + 注册 | **subagent** |
| 7 | 编译 tiling 修编译错 | 我修 |
| 8 | 加 CSV 大 headDim 用例，跑覆盖 RCommon | 我跑 |

---

## 7. 风险点速记

1. **`Mula` 指令**（`Mula(t1, t, y, ...)`）需要确认 ascendc API 支持，参考算子和 v2 都用了，应该 OK
2. **`ShiftLefts((RegTensor<uint32_t>&)..., 0, ...)`** 强转语法照搬参考
3. **`LoadTensorForDtypeTIn` 模板对 fp32 / bf16 / fp16 三种 DX 都生效**——fp32 走 `DIST_NORM` 不需要 cast
4. **`StoreTensorForDtypeTOut` 用 `castTraitF322F16`（NO_SAT）**：对齐 golden_torino 的 `y.type(bf16)` 语义（溢出走 ±inf 不是 clamp），与 dynamic_mx_quant 的 `CAST_B32_TO_B16` 一致
5. **`xTmpBuf` 的 InitBuffer 顺序**：放在大 TBuf 之后、小 TQue 之前（POSTMORTEM Bug #1 规则）
6. **MxQuantize 改成接受 LocalTensor 参数**：之前从 inQueueX DeQue 拿，现在直接传入 normOutBuf。`Process` 里调用方式变了
7. **RCommon 第二段 load 越界假设**：RCommon 的 second-half 最后一个 chunk 用 VL_FP32 步长 load，最后会读到 sub-row 之外的字节（mask 掉无效 lane 不影响计算）。**参考算子和 v2 也是这样**（参考的 xBufSize = `mUbFactor * nMxblockAligned * sizeof(T_X)` 同样不留 padding），依赖 UB 是连续物理区域、邻接 allocation 提供天然"软 padding"。simulator 的 `check_addr_aligned` 只查对齐不查边界。我们沿用相同假设，**不额外加 padding**
8. **`__local_mem__` 类型**：所有从 `LocalTensor.GetPhyAddr()` 拿到的指针都用 `__local_mem__` 显式 cast，跟参考算子一致；不要用 `auto` + `__ubuf__`
9. **`BLK_B32` 在 common.h 硬编码 = 8**：避免反向依赖 full_load.h 的 `BLOCK_SIZE_BYTES`

---

## 8. Buffer 总览

| Buffer | 类型 | 大小 | 删/留 |
|---|---|---|---|
| `inQueueX` | DX × DB_NUM | xBufSize | 留（input） |
| `inQueueGamma` | DG | gammaBufSize | 留 |
| `inQueueSmooth` | DX | smoothBufSize | 留（可选） |
| `outQueueY` | uint8 × DB_NUM | yBufSize | 留 |
| `outQueueScale` | uint8 × DB_NUM | scaleBufSize | 留 |
| **`normOutBuf`** | DX | quantRowFp32Aligned × sizeof(DX) | **新增** |
| ~~`normedFp32Buf`~~ | ~~fp32~~ | ~~normedBufSize~~ | **删** |
| ~~`xFp32Buf`~~ | ~~fp32~~ | ~~headDimAligned × 4~~ | **删** |
| **`xTmpBuf`** | fp32 | headNum × firstVcaddNumCeilAlign × 4 | **新增** |
| `workLocalBuf` | fp32 | 2048（现有，用于 sum/rstd） | 留 |
| `maxExpBuf` | uint16 | scaleBufSize | 留 |
| `invScaleBuf` | uint16 | scaleBufSize | 留 |

UB 净变化（[1,3,33] fp16 估算）：
- 删：`normedFp32Buf` (~512 B) + `xFp32Buf` (~192 B) ≈ -700 B
- 增：`normOutBuf` (~256 B) + `xTmpBuf` (~512 B max) ≈ +768 B
- 净：约 +68 B，可忽略
