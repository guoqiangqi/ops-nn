/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file rms_norm_s_dynamic_mx_quant_full_load.h
 * \brief Full-load kernel: RmsNorm + optional SmoothScale + DynamicMxQuant fused.
 *        Norm and Quant are separated into independent phases.
 *        Quant phase follows dynamic_mx_quant_tail_axis_fp8.h reference:
 *          ComputeMaxExpOCP/cuBLAS → ComputeScaleOCP/cuBLAS → ComputeData
 */
#ifndef RMS_NORM_S_DYNAMIC_MX_QUANT_FULL_LOAD_H
#define RMS_NORM_S_DYNAMIC_MX_QUANT_FULL_LOAD_H

#include "rms_norm_s_dynamic_mx_quant_common.h"
#include "op_kernel/platform_util.h"

namespace RmsNormSDynMxQ {
using namespace AscendC;
using namespace AscendC::MicroAPI;

constexpr uint32_t BLOCK_SIZE_BYTES = 32;
constexpr uint32_t DB_NUM = 2;
constexpr uint32_t ONCE_VEC_SIZE = 256;
constexpr uint32_t UNROLL_2 = 2;
constexpr uint32_t VL_FP32 = Ops::Base::GetVRegSize() / sizeof(float);
constexpr uint32_t MX_BLOCK_SIZE = 32;
constexpr int64_t DIGIT_TWO = 2;
constexpr int64_t OUT_ALL = 256;
constexpr int64_t OUT_ELE_NUM_ONE_BLK = 64;

// CastTraits for b16<->fp32 conversion
static constexpr CastTrait castTraitB162B32 = {
    RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
static constexpr CastTrait castTraitB322B16 = {
    RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
static constexpr CastTrait castTraitB322B16Sat = {
    RegLayout::ZERO, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
static constexpr CastTrait castTraitB162B32One = {
    RegLayout::ONE, SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
// fp32→fp8 4-route CastTraits (byte positions 0,1,2,3 in 32-bit lane)
static constexpr CastTrait castTraitFp32ToFp8_0 = {
    RegLayout::ZERO, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
static constexpr CastTrait castTraitFp32ToFp8_1 = {
    RegLayout::ONE, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
static constexpr CastTrait castTraitFp32ToFp8_2 = {
    RegLayout::TWO, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
static constexpr CastTrait castTraitFp32ToFp8_3 = {
    RegLayout::THREE, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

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
    // Decomposed: one top-level dispatcher + 5 single-responsibility helpers.
    // Each helper opens its own __VEC_SCOPE__ and is self-contained.
    __aicore__ inline void ComputeNorm();
    __aicore__ inline void ComputeRstdSubRow(uint32_t subRow);         // load x, save xFp32, sum(x²), rstd
    __aicore__ inline void ComputeNormedMulGamma(uint32_t subRow);     // normed = xFp32 * rstd * gamma
    __aicore__ inline void ApplySmoothScaleSubRow(uint32_t subRow);    // optional: normed *= smooth
    __aicore__ inline void CastRoundtripSubRow(uint32_t subRow);       // fp32 → DX → fp32 (fp8 precision)
    __aicore__ inline void PrepareQuantInput(LocalTensor<DX>& quantDxLocal);  // compact + tail pad

    // ---- Phase 2: MX Quantization ----
    __aicore__ inline void MxQuantize();

    // Quant sub-functions (following dynamic_mx_quant_tail_axis_fp8.h reference)
    __aicore__ inline void ComputeMaxExpOCP(
        __ubuf__ DX* srcAddr, __ubuf__ uint16_t* maxExpAddr,
        uint32_t totalCountInUB, uint16_t loopNum);
    __aicore__ inline void ComputeScaleOCP(
        __ubuf__ uint16_t* maxExpAddr, __ubuf__ uint16_t* mxScaleLocalAddr,
        __ubuf__ uint16_t* halfScaleLocalAddr,
        uint32_t totalScaleInUB, uint16_t loopNumScale);
    __aicore__ inline void ComputeMaxExpcuBLAS(
        __ubuf__ DX* srcAddr, __ubuf__ uint16_t* maxExpAddr,
        uint32_t totalCountInUB, uint16_t loopNum);
    __aicore__ inline void ComputeScalecuBLAS(
        __ubuf__ uint16_t* maxExpAddr, __ubuf__ uint16_t* mxScaleLocalAddr,
        __ubuf__ uint16_t* halfScaleLocalAddr,
        uint32_t totalScaleInUB, uint16_t loopNumScale);
    template <AscendC::RoundMode toBf16RoundMode, AscendC::RoundMode roundMode>
    __aicore__ inline void ComputeData(
        __ubuf__ DX* srcAddr, __ubuf__ uint16_t* halfScaleLocalAddr,
        __ubuf__ int8_t* outLocalAddr,
        uint32_t totalCountInUB, uint16_t loopNum);

    // Helper for DataCopy with padding (GM->UB direction)
    template <typename T>
    __aicore__ inline void DataCopyCustom(LocalTensor<T>& dst, GlobalTensor<T>& src, uint32_t count)
    {
        uint32_t blockLen = count * sizeof(T);
        uint32_t aligned = (blockLen + BLOCK_SIZE_BYTES - 1) / BLOCK_SIZE_BYTES * BLOCK_SIZE_BYTES;
        DataCopyExtParams extParams{1, aligned, 0, 0, 0};
        DataCopyPadExtParams<T> padParams{false, 0, 0, static_cast<T>(0)};
        DataCopyPad(dst, src, extParams, padParams);
    }

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, DB_NUM> inQueueX;
    TQue<QuePosition::VECIN, 1> inQueueGamma;
    TQue<QuePosition::VECIN, 1> inQueueSmooth;   // smooth_scale uses queue, not buf
    TQue<QuePosition::VECOUT, DB_NUM> outQueueY;
    TQue<QuePosition::VECOUT, DB_NUM> outQueueScale;
    TBuf<TPosition::VECCALC> normedFp32Buf;       // norm output (fp32), quant reads from here
    TBuf<TPosition::VECCALC> xFp32Buf;
    TBuf<TPosition::VECCALC> workLocalBuf;
    TBuf<QuePosition::VECCALC> maxExpBuf;          // quant: per-block max exponent
    TBuf<QuePosition::VECCALC> invScaleBuf;        // quant: per-block inverse scale

    GlobalTensor<DX> xGm;
    GlobalTensor<DG> gammaGm;
    GlobalTensor<DX> smoothScaleGm;
    GlobalTensor<uint8_t> yGm;
    GlobalTensor<uint8_t> mxScaleGm;

    // Tiling fields
    uint64_t batchSize;
    uint64_t headNum;
    uint64_t headDim;
    uint64_t headDimAligned;
    uint64_t quantRowLen;
    uint64_t nMxBlock;
    uint32_t blockFactor;
    uint32_t usedCoreNum;
    float epsilon;
    float avgFactor;
    uint64_t colFoldFactor;
    int64_t scaleAlg;  // 0=OCP, 1=CuBLAS
    int64_t roundMode; // 0=round, 1=floor, 4=rint (from tiling, reserved for future use)

    // Derived
    uint32_t rowWork;
    uint32_t hasSmoothScale;
    uint64_t quantRowFp32Aligned;
    uint32_t vlForHalfNumber;
    uint32_t elementAfterReduce;
    uint16_t f8Emax;
    uint32_t dtypeMax;
    __local_mem__ DG* gammaAddr;
    __local_mem__ DX* smoothAddr;  // smooth_scale raw data pointer (set after DeQue)

    // Address caches valid only during ComputeNorm() execution; set at entry.
    __local_mem__ DX* xAddr;
    __local_mem__ float* normedAddr;
    __local_mem__ float* xFp32Addr;
    __local_mem__ float* workAddr;
    uint32_t hd;            // headDim as uint32_t
    uint32_t hdAligned;     // headDimAligned as uint32_t
    uint32_t xSubRowStride; // xLocal sub-row element stride (= hd if tight, else hdAligned)
};

// ======================== Init ========================
template <typename DX, typename DG, typename DY>
__aicore__ inline void KernelRmsNormSDynamicMxQuant<DX, DG, DY>::Init(
    GM_ADDR x, GM_ADDR gamma, GM_ADDR smooth_scale,
    GM_ADDR y, GM_ADDR mxscale,
    const RmsNormSDmqFullLoadTilingData* tiling)
{
#if (__NPU_ARCH__ == 3510)
    AscendC::SetCtrlSpr<60, 60>(0);
#endif
    batchSize = tiling->batchSize;
    headNum = tiling->headNum;
    headDim = tiling->headDim;
    headDimAligned = tiling->headDimAligned;
    quantRowLen = tiling->quantRowLen;
    nMxBlock = tiling->nMxBlock;
    blockFactor = tiling->blockFactor;
    usedCoreNum = tiling->usedCoreNum;
    epsilon = tiling->epsilon;
    avgFactor = tiling->avgFactor;
    colFoldFactor = tiling->colFoldFactor;
    scaleAlg = tiling->scaleAlg;
    roundMode = tiling->roundMode;
    hasSmoothScale = (smooth_scale != nullptr) ? 1 : 0;

    vlForHalfNumber = Ops::Base::GetVRegSize() / sizeof(DX);
    elementAfterReduce = Ops::Base::GetVRegSize() / Ops::Base::GetUbBlockSize();

    if constexpr (IsSameType<DY, fp8_e4m3fn_t>::value) {
        f8Emax = FP8_E4M3_MAX_EXP;
        dtypeMax = FP8_E4M3_MAX;
    } else {
        f8Emax = FP8_E5M2_MAX_EXP;
        dtypeMax = FP8_E5M2_MAX;
    }

    uint32_t blockIdx = GetBlockIdx();
    rowWork = (blockIdx < usedCoreNum - 1) ? blockFactor :
              static_cast<uint32_t>(batchSize - static_cast<uint64_t>(usedCoreNum - 1) * blockFactor);

    uint64_t xOffset = static_cast<uint64_t>(blockIdx) * blockFactor * quantRowLen;
    xGm.SetGlobalBuffer((__gm__ DX*)x + xOffset, rowWork * quantRowLen);
    gammaGm.SetGlobalBuffer((__gm__ DG*)gamma, headDim);
    if (hasSmoothScale) {
        smoothScaleGm.SetGlobalBuffer((__gm__ DX*)smooth_scale, quantRowLen);
    }

    // y: FP8 = quantRowLen bytes per row
    uint64_t yBytesPerRow = quantRowLen;
    uint64_t yOffset = static_cast<uint64_t>(blockIdx) * blockFactor * yBytesPerRow;
    yGm.SetGlobalBuffer((__gm__ uint8_t*)y + yOffset, rowWork * yBytesPerRow);

    uint64_t scaleOffset = static_cast<uint64_t>(blockIdx) * blockFactor * nMxBlock;
    mxScaleGm.SetGlobalBuffer((__gm__ uint8_t*)mxscale + scaleOffset, rowWork * nMxBlock);

    // Buffer sizes
    quantRowFp32Aligned = nMxBlock * MX_BLOCK_SIZE;  // align to MX_BLOCK_SIZE for quant phase

    uint64_t xBufElems = (headDim == headDimAligned) ? quantRowLen : (headNum * headDimAligned);
    if (xBufElems < quantRowFp32Aligned) xBufElems = quantRowFp32Aligned;  // must hold nMxBlock*32 for quant pad
    uint64_t xBufSize = xBufElems * sizeof(DX);
    xBufSize = (xBufSize + BLOCK_SIZE_BYTES - 1) / BLOCK_SIZE_BYTES * BLOCK_SIZE_BYTES;

    uint64_t normedBufElems = (headNum > 0) ? ((headNum - 1) * headDim + headDimAligned) : headDimAligned;
    if (normedBufElems < quantRowFp32Aligned) normedBufElems = quantRowFp32Aligned;
    uint64_t normedBufSize = normedBufElems * sizeof(float);
    normedBufSize = (normedBufSize + BLOCK_SIZE_BYTES - 1) / BLOCK_SIZE_BYTES * BLOCK_SIZE_BYTES;

    uint64_t xFp32BufSize = headDimAligned * sizeof(float);
    xFp32BufSize = (xFp32BufSize + BLOCK_SIZE_BYTES - 1) / BLOCK_SIZE_BYTES * BLOCK_SIZE_BYTES;

    uint64_t gammaBufSize = headDimAligned * sizeof(DG);
    gammaBufSize = (gammaBufSize + BLOCK_SIZE_BYTES - 1) / BLOCK_SIZE_BYTES * BLOCK_SIZE_BYTES;

    uint64_t yBufSize = (quantRowFp32Aligned > yBytesPerRow) ? quantRowFp32Aligned : yBytesPerRow;
    yBufSize = (yBufSize + BLOCK_SIZE_BYTES - 1) / BLOCK_SIZE_BYTES * BLOCK_SIZE_BYTES;

    uint64_t scaleBufSize = nMxBlock * sizeof(uint16_t);
    scaleBufSize = (scaleBufSize + BLOCK_SIZE_BYTES - 1) / BLOCK_SIZE_BYTES * BLOCK_SIZE_BYTES;

    uint64_t workBufSize = ONCE_VEC_SIZE * UNROLL_2 * sizeof(float);

    // maxExp and invScale buffers for quant phase
    uint64_t maxExpBufSize = (nMxBlock * sizeof(uint16_t) + BLOCK_SIZE_BYTES - 1) / BLOCK_SIZE_BYTES * BLOCK_SIZE_BYTES;
    uint64_t invScaleBufSize = maxExpBufSize;

    pipe.InitBuffer(inQueueX, DB_NUM, xBufSize);
    pipe.InitBuffer(inQueueGamma, 1, gammaBufSize);
    pipe.InitBuffer(outQueueY, DB_NUM, yBufSize);
    pipe.InitBuffer(outQueueScale, DB_NUM, scaleBufSize);
    pipe.InitBuffer(normedFp32Buf, normedBufSize);
    pipe.InitBuffer(xFp32Buf, xFp32BufSize);
    pipe.InitBuffer(workLocalBuf, workBufSize);
    pipe.InitBuffer(maxExpBuf, maxExpBufSize);
    pipe.InitBuffer(invScaleBuf, invScaleBufSize);

    if (hasSmoothScale) {
        uint64_t smoothBufSize = quantRowLen * sizeof(DX);
        smoothBufSize = (smoothBufSize + BLOCK_SIZE_BYTES - 1) / BLOCK_SIZE_BYTES * BLOCK_SIZE_BYTES;
        pipe.InitBuffer(inQueueSmooth, 1, smoothBufSize);
    }
}

// ======================== CopyInGamma ========================
template <typename DX, typename DG, typename DY>
__aicore__ inline void KernelRmsNormSDynamicMxQuant<DX, DG, DY>::CopyInGamma()
{
    LocalTensor<DG> gammaLocal = inQueueGamma.AllocTensor<DG>();
    DataCopyCustom<DG>(gammaLocal, gammaGm, headDim);
    inQueueGamma.EnQue(gammaLocal);
}

// ======================== CopyInSmoothScale ========================
template <typename DX, typename DG, typename DY>
__aicore__ inline void KernelRmsNormSDynamicMxQuant<DX, DG, DY>::CopyInSmoothScale()
{
    if (!hasSmoothScale) return;

    LocalTensor<DX> smoothLocal = inQueueSmooth.AllocTensor<DX>();
    uint32_t alignedBytes = static_cast<uint32_t>(
        (quantRowLen * sizeof(DX) + BLOCK_SIZE_BYTES - 1) / BLOCK_SIZE_BYTES * BLOCK_SIZE_BYTES);
    DataCopyExtParams extParams{1, alignedBytes, 0, 0, 0};
    DataCopyPadExtParams<DX> padParams{false, 0, 0, static_cast<DX>(0)};
    DataCopyPad(smoothLocal, smoothScaleGm, extParams, padParams);
    inQueueSmooth.EnQue(smoothLocal);
}

// ======================== CopyInX ========================
template <typename DX, typename DG, typename DY>
__aicore__ inline void KernelRmsNormSDynamicMxQuant<DX, DG, DY>::CopyInX(uint64_t batchOffset)
{
    LocalTensor<DX> xLocal = inQueueX.AllocTensor<DX>();
    if (headDim == headDimAligned) {
        uint32_t totalBytes = static_cast<uint32_t>(quantRowLen * sizeof(DX));
        uint32_t alignedBytes = (totalBytes + BLOCK_SIZE_BYTES - 1) / BLOCK_SIZE_BYTES * BLOCK_SIZE_BYTES;
        DataCopyExtParams extParams{1, alignedBytes, 0, 0, 0};
        DataCopyPadExtParams<DX> padParams{false, 0, 0, static_cast<DX>(0)};
        DataCopyPad(xLocal, xGm[batchOffset], extParams, padParams);
    } else {
        uint32_t rowBytes = static_cast<uint32_t>(headDim * sizeof(DX));
        uint32_t padElems = static_cast<uint32_t>(headDimAligned - headDim);
        DataCopyExtParams extParams{
            static_cast<uint16_t>(headNum), rowBytes, 0, 0, 0};
        DataCopyPadExtParams<DX> padParams{true, 0, static_cast<uint8_t>(padElems), static_cast<DX>(0)};
        DataCopyPad(xLocal, xGm[batchOffset], extParams, padParams);
    }
    inQueueX.EnQue(xLocal);
}

// ======================== CopyOutY ========================
template <typename DX, typename DG, typename DY>
__aicore__ inline void KernelRmsNormSDynamicMxQuant<DX, DG, DY>::CopyOutY(uint64_t batchOffset)
{
    LocalTensor<uint8_t> yLocal = outQueueY.DeQue<uint8_t>();
    uint64_t yBytesPerRow = quantRowLen;
    uint32_t alignedBytes = static_cast<uint32_t>((yBytesPerRow + BLOCK_SIZE_BYTES - 1) /
                                                    BLOCK_SIZE_BYTES * BLOCK_SIZE_BYTES);
    DataCopyExtParams extParams{1, alignedBytes, 0, 0, 0};
    DataCopyPad(yGm[batchOffset], yLocal, extParams);
    outQueueY.FreeTensor(yLocal);
}

// ======================== CopyOutMxScale ========================
template <typename DX, typename DG, typename DY>
__aicore__ inline void KernelRmsNormSDynamicMxQuant<DX, DG, DY>::CopyOutMxScale(uint64_t batchOffset)
{
    LocalTensor<uint8_t> scaleLocal = outQueueScale.DeQue<uint8_t>();
    uint32_t scaleBytes = static_cast<uint32_t>(nMxBlock);
    DataCopyExtParams extParams{1, scaleBytes, 0, 0, 0};
    DataCopyPad<uint8_t, PaddingMode::Compact>(mxScaleGm[batchOffset], scaleLocal, extParams);
    outQueueScale.FreeTensor(scaleLocal);
}

// ======================== ComputeNorm ========================
// Phase 1: RmsNorm + optional smooth_scale.
// Decomposed into single-responsibility helpers; this dispatcher loops sub-rows
// and calls each helper in order. Each helper opens its own __VEC_SCOPE__.
//
// Layout: normedFp32Buf is tight-packed (sub-row stride = headDim).
//   - Pros: matches the tight-pack requirement of MxQuantize, which scans
//     quantRowFp32Aligned contiguous DX elements with aligned strides.
//   - Cons: writes at sub-row offsets `subRow * headDim` are non-32B-aligned
//     when headDim*sizeof(fp32) is not a multiple of 32. This trips
//     check_addr_aligned in the simulator but produces correct data via
//     masked DataCopy. See TODO_unaligned_access_refactor.md.
template <typename DX, typename DG, typename DY>
__aicore__ inline void KernelRmsNormSDynamicMxQuant<DX, DG, DY>::ComputeNorm()
{
    LocalTensor<DX> xLocal = inQueueX.DeQue<DX>();
    LocalTensor<float> normedFp32 = normedFp32Buf.Get<float>();
    LocalTensor<float> xFp32 = xFp32Buf.Get<float>();
    LocalTensor<float> workLocal = workLocalBuf.Get<float>();

    // Cache addresses + dimension values for the sub-row helpers
    xAddr = (__ubuf__ DX*)xLocal.GetPhyAddr();
    normedAddr = (__ubuf__ float*)normedFp32.GetPhyAddr();
    xFp32Addr = (__ubuf__ float*)xFp32.GetPhyAddr();
    workAddr = (__ubuf__ float*)workLocal.GetPhyAddr();
    hd = static_cast<uint32_t>(headDim);
    hdAligned = static_cast<uint32_t>(headDimAligned);
    xSubRowStride = (headDim == headDimAligned) ? hd : hdAligned;

    // CopyInX's DataCopyPad already zero-pads the per-sub-row tail via
    // rightPadding+padValue=0, so no per-sub-row Duplicate is needed here.

    // Loop sub-rows: rstd → norm*gamma → smooth (optional) → cast roundtrip
    uint16_t srLoops = static_cast<uint16_t>(headNum);
    for (uint16_t sr = 0; sr < srLoops; sr++) {
        ComputeRstdSubRow(sr);
        ComputeNormedMulGamma(sr);
        if (hasSmoothScale && smoothAddr != nullptr) {
            ApplySmoothScaleSubRow(sr);
        }
        CastRoundtripSubRow(sr);
    }

    inQueueX.FreeTensor(xLocal);

    // Compact normedFp32Buf → quantDxLocal (DX tight) + tail zero-pad
    LocalTensor<DX> quantDxLocal = inQueueX.AllocTensor<DX>();
    PrepareQuantInput(quantDxLocal);
    inQueueX.EnQue(quantDxLocal);
}

// ---------- Helper 1: per-sub-row sum(x²) → rstd ----------
// Loads x sub-row, casts to fp32, saves to xFp32Buf for reuse, computes
// sum of squares, then rstd = 1/sqrt(sum*avgFactor + eps), stores to workAddr[0].
//
// Three reduction variants based on headDim vs VL_FP32 (= 64 for arch35):
//   A. hd <= VL          : single-shot Mul + ReduceSum
//   B. VL < hd <= 2*VL   : two VLs, Add the squares, ReduceSum
//   C. hd > 2*VL         : per-VL register-accumulator, single ReduceSum at end
template <typename DX, typename DG, typename DY>
__aicore__ inline void KernelRmsNormSDynamicMxQuant<DX, DG, DY>::ComputeRstdSubRow(uint32_t subRow)
{
    __local_mem__ DX* srcA = xAddr + subRow * xSubRowStride;

    __VEC_SCOPE__
    {
        RegTensor<float> sumReg;
        RegTensor<float> rstdReg, oneReg, sqrtReg;
        MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
        MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();

        if (hd <= VL_FP32) {
            // Variant A: single-shot
            RegTensor<DX> xB16Reg;
            RegTensor<float> xFp32Reg, sqReg;
            MaskReg maskReg;
            uint32_t sreg = hd;
            maskReg = UpdateMask<float>(sreg);

            if constexpr (IsSameType<DX, float>::value) {
                DataCopy(xFp32Reg, (__local_mem__ float*)srcA);
            } else {
                DataCopy<DX, LoadDist::DIST_UNPACK_B16>(xB16Reg, srcA);
                Cast<float, DX, castTraitB162B32>(xFp32Reg, xB16Reg, maskReg);
            }
            DataCopy(xFp32Addr, xFp32Reg, maskReg);
            Mul(sqReg, xFp32Reg, xFp32Reg, maskReg);
            ReduceSum(sumReg, sqReg, maskReg);
        } else if (hd <= 2 * VL_FP32) {
            // Variant B: full VL + tail, add then reduce
            RegTensor<DX> xB16RegA, xB16RegB;
            RegTensor<float> xFp32RegA, xFp32RegB;
            RegTensor<float> sqRegA, sqRegB, addReg;
            uint32_t tailSreg = hd - VL_FP32;
            MaskReg pregTail = UpdateMask<float>(tailSreg);

            if constexpr (IsSameType<DX, float>::value) {
                DataCopy(xFp32RegA, (__local_mem__ float*)srcA);
                DataCopy(xFp32RegB, (__local_mem__ float*)srcA + VL_FP32);
            } else {
                DataCopy<DX, LoadDist::DIST_UNPACK_B16>(xB16RegA, srcA);
                DataCopy<DX, LoadDist::DIST_UNPACK_B16>(xB16RegB, srcA + VL_FP32);
                Cast<float, DX, castTraitB162B32>(xFp32RegA, xB16RegA, pregFull);
                Cast<float, DX, castTraitB162B32>(xFp32RegB, xB16RegB, pregTail);
            }
            DataCopy(xFp32Addr, xFp32RegA, pregFull);
            DataCopy(xFp32Addr + VL_FP32, xFp32RegB, pregTail);
            Mul(sqRegA, xFp32RegA, xFp32RegA, pregFull);
            Mul<float, MaskMergeMode::ZEROING>(sqRegB, xFp32RegB, xFp32RegB, pregTail);
            Add(addReg, sqRegA, sqRegB, pregFull);
            ReduceSum(sumReg, addReg, pregFull);
        } else {
            // Variant C: register accumulator across multiple VLs
            RegTensor<DX> xB16Reg;
            RegTensor<float> xFp32Reg, sqReg, accReg;
            MaskReg maskReg;

            Duplicate(accReg, 0.0f);

            uint16_t fullLoops = static_cast<uint16_t>(hd / VL_FP32);
            uint32_t tailLen = hd - static_cast<uint32_t>(fullLoops) * VL_FP32;

            for (uint16_t i = 0; i < fullLoops; i++) {
                uint32_t off = static_cast<uint32_t>(i) * VL_FP32;
                if constexpr (IsSameType<DX, float>::value) {
                    DataCopy(xFp32Reg, (__local_mem__ float*)srcA + off);
                } else {
                    DataCopy<DX, LoadDist::DIST_UNPACK_B16>(xB16Reg, srcA + off);
                    Cast<float, DX, castTraitB162B32>(xFp32Reg, xB16Reg, pregFull);
                }
                DataCopy(xFp32Addr + off, xFp32Reg, pregFull);
                Mul(sqReg, xFp32Reg, xFp32Reg, pregFull);
                Add(accReg, accReg, sqReg, pregFull);
            }
            if (tailLen > 0) {
                uint32_t tailSreg = tailLen;
                maskReg = UpdateMask<float>(tailSreg);
                uint32_t tailOff = static_cast<uint32_t>(fullLoops) * VL_FP32;
                if constexpr (IsSameType<DX, float>::value) {
                    DataCopy(xFp32Reg, (__local_mem__ float*)srcA + tailOff);
                } else {
                    DataCopy<DX, LoadDist::DIST_UNPACK_B16>(xB16Reg, srcA + tailOff);
                    Cast<float, DX, castTraitB162B32>(xFp32Reg, xB16Reg, maskReg);
                }
                DataCopy(xFp32Addr + tailOff, xFp32Reg, maskReg);
                Mul<float, MaskMergeMode::ZEROING>(sqReg, xFp32Reg, xFp32Reg, maskReg);
                Add(accReg, accReg, sqReg, pregFull);
            }
            ReduceSum(sumReg, accReg, pregFull);
        }

        // Common: sum_squares → rstd
        Muls(sumReg, sumReg, avgFactor, pregOne);
        Adds(sumReg, sumReg, epsilon, pregOne);
        Sqrt(sqrtReg, sumReg, pregOne);
        Duplicate(oneReg, 1.0f, pregOne);
        Div(rstdReg, oneReg, sqrtReg, pregOne);
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr, rstdReg, pregOne);
    }
}

// ---------- Helper 2: normed = xFp32 * rstd * gamma ----------
// Reads xFp32Addr (saved by ComputeRstdSubRow), broadcasts rstd from workAddr,
// loads gamma, multiplies, writes to normedFp32Buf[subRow*hd .. +hd-1].
template <typename DX, typename DG, typename DY>
__aicore__ inline void KernelRmsNormSDynamicMxQuant<DX, DG, DY>::ComputeNormedMulGamma(uint32_t subRow)
{
    uint64_t normedSubRowOffset = static_cast<uint64_t>(subRow) * hd;

    __VEC_SCOPE__
    {
        RegTensor<float> xFp32Reg, gammaReg, normReg, rstdReg;
        MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
        MaskReg maskReg;

        DataCopy<float, LoadDist::DIST_BRC_B32>(rstdReg, workAddr);

        uint16_t fullLoops = static_cast<uint16_t>(hd / VL_FP32);
        uint32_t tailLen = hd - static_cast<uint32_t>(fullLoops) * VL_FP32;

        for (uint16_t i = 0; i < fullLoops; i++) {
            uint32_t off = static_cast<uint32_t>(i) * VL_FP32;
            DataCopy(xFp32Reg, xFp32Addr + off);
            if constexpr (IsSameType<DG, float>::value) {
                DataCopy(gammaReg, (__local_mem__ float*)gammaAddr + off);
            } else {
                RegTensor<DG> gB16Reg;
                DataCopy<DG, LoadDist::DIST_UNPACK_B16>(gB16Reg, gammaAddr + off);
                Cast<float, DG, castTraitB162B32>(gammaReg, gB16Reg, pregFull);
            }
            Mul(normReg, xFp32Reg, rstdReg, pregFull);
            Mul(normReg, normReg, gammaReg, pregFull);
            DataCopy(normedAddr + normedSubRowOffset + off, normReg, pregFull);
        }
        if (tailLen > 0) {
            uint32_t tailSreg = tailLen;
            maskReg = UpdateMask<float>(tailSreg);
            uint32_t off = static_cast<uint32_t>(fullLoops) * VL_FP32;
            DataCopy(xFp32Reg, xFp32Addr + off);
            if constexpr (IsSameType<DG, float>::value) {
                DataCopy(gammaReg, (__local_mem__ float*)gammaAddr + off);
            } else {
                RegTensor<DG> gB16Reg;
                DataCopy<DG, LoadDist::DIST_UNPACK_B16>(gB16Reg, gammaAddr + off);
                Cast<float, DG, castTraitB162B32>(gammaReg, gB16Reg, maskReg);
            }
            Mul(normReg, xFp32Reg, rstdReg, maskReg);
            Mul(normReg, normReg, gammaReg, maskReg);
            DataCopy(normedAddr + normedSubRowOffset + off, normReg, maskReg);
        }
    }
}

// ---------- Helper 3: normed *= smooth_scale (optional) ----------
// Reads normedFp32Buf[subRow*hd..+hd], multiplies by smooth_scale[subRow*hd..+hd],
// writes back. smoothAddr is tight-packed in UB (loaded by CopyInSmoothScale).
template <typename DX, typename DG, typename DY>
__aicore__ inline void KernelRmsNormSDynamicMxQuant<DX, DG, DY>::ApplySmoothScaleSubRow(uint32_t subRow)
{
    uint64_t normedSubRowOffset = static_cast<uint64_t>(subRow) * hd;
    uint64_t smoothOffset = static_cast<uint64_t>(subRow) * hd;

    __VEC_SCOPE__
    {
        RegTensor<float> normReg, smoothReg;
        MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
        MaskReg maskReg;

        uint16_t fullLoops = static_cast<uint16_t>(hd / VL_FP32);
        uint32_t tailLen = hd - static_cast<uint32_t>(fullLoops) * VL_FP32;

        for (uint16_t i = 0; i < fullLoops; i++) {
            uint32_t off = static_cast<uint32_t>(i) * VL_FP32;
            DataCopy(normReg, normedAddr + normedSubRowOffset + off);
            if constexpr (IsSameType<DX, float>::value) {
                DataCopy(smoothReg, (__local_mem__ float*)smoothAddr + smoothOffset + off);
            } else {
                RegTensor<DX> sB16Reg;
                DataCopy<DX, LoadDist::DIST_UNPACK_B16>(sB16Reg, smoothAddr + smoothOffset + off);
                Cast<float, DX, castTraitB162B32>(smoothReg, sB16Reg, pregFull);
            }
            Mul(normReg, normReg, smoothReg, pregFull);
            DataCopy(normedAddr + normedSubRowOffset + off, normReg, pregFull);
        }
        if (tailLen > 0) {
            uint32_t tailSreg = tailLen;
            maskReg = UpdateMask<float>(tailSreg);
            uint32_t off = static_cast<uint32_t>(fullLoops) * VL_FP32;
            DataCopy(normReg, normedAddr + normedSubRowOffset + off);
            if constexpr (IsSameType<DX, float>::value) {
                DataCopy(smoothReg, (__local_mem__ float*)smoothAddr + smoothOffset + off);
            } else {
                RegTensor<DX> sB16Reg;
                DataCopy<DX, LoadDist::DIST_UNPACK_B16>(sB16Reg, smoothAddr + smoothOffset + off);
                Cast<float, DX, castTraitB162B32>(smoothReg, sB16Reg, maskReg);
            }
            Mul(normReg, normReg, smoothReg, maskReg);
            DataCopy(normedAddr + normedSubRowOffset + off, normReg, maskReg);
        }
    }
}

// ---------- Helper 4: fp32 → DX → fp32 cast roundtrip ----------
// For fp8 quant precision alignment: truncates the normed fp32 to DX precision
// then casts back to fp32, so the subsequent quant cast sees pre-rounded values.
// No-op for DX == float.
template <typename DX, typename DG, typename DY>
__aicore__ inline void KernelRmsNormSDynamicMxQuant<DX, DG, DY>::CastRoundtripSubRow(uint32_t subRow)
{
    if constexpr (IsSameType<DX, float>::value) {
        return;
    } else {
        uint64_t normedSubRowOffset = static_cast<uint64_t>(subRow) * hd;

        __VEC_SCOPE__
        {
            RegTensor<float> normReg;
            RegTensor<DX> dxTmp;
            MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
            MaskReg maskReg;

            uint16_t fullLoops = static_cast<uint16_t>(hd / VL_FP32);
            uint32_t tailLen = hd - static_cast<uint32_t>(fullLoops) * VL_FP32;

            for (uint16_t i = 0; i < fullLoops; i++) {
                uint32_t off = static_cast<uint32_t>(i) * VL_FP32;
                DataCopy(normReg, normedAddr + normedSubRowOffset + off);
                Cast<DX, float, castTraitB322B16Sat>(dxTmp, normReg, pregFull);
                Cast<float, DX, castTraitB162B32>(normReg, dxTmp, pregFull);
                DataCopy(normedAddr + normedSubRowOffset + off, normReg, pregFull);
            }
            if (tailLen > 0) {
                uint32_t tailSreg = tailLen;
                maskReg = UpdateMask<float>(tailSreg);
                uint32_t off = static_cast<uint32_t>(fullLoops) * VL_FP32;
                DataCopy(normReg, normedAddr + normedSubRowOffset + off);
                Cast<DX, float, castTraitB322B16Sat>(dxTmp, normReg, maskReg);
                Cast<float, DX, castTraitB162B32>(normReg, dxTmp, maskReg);
                DataCopy(normedAddr + normedSubRowOffset + off, normReg, maskReg);
            }
        }
    }
}

// ---------- Helper 5: prepare quantDxLocal for MxQuantize ----------
// Converts normedFp32Buf (tight-packed fp32) → quantDxLocal (tight-packed DX)
// over [0..quantRowFp32Aligned), then zeros the tail [quantRowLen..quantRowFp32Aligned).
//
// Type C fix: bf16/fp16 tail-pad uses scalar uint16_t writes via ReinterpretCast
// (avoids the float→bf16 cast that the kernel backend rejects), guarded by
// PipeBarrier<PIPE_ALL> on both sides for V↔S synchronization.
template <typename DX, typename DG, typename DY>
__aicore__ inline void KernelRmsNormSDynamicMxQuant<DX, DG, DY>::PrepareQuantInput(LocalTensor<DX>& quantDxLocal)
{
    __local_mem__ DX* quantDxAddr = (__ubuf__ DX*)quantDxLocal.GetPhyAddr();

    if constexpr (!IsSameType<DX, float>::value) {
        // Vector compact: fp32 tight → DX tight. The halfQrl split is safe
        // because quantRowFp32Aligned is always a multiple of MX_BLOCK_SIZE = 32,
        // so both halves start on 32B-aligned offsets.
        uint32_t halfQrl = static_cast<uint32_t>(quantRowFp32Aligned / 2);
        uint16_t convRepeats = static_cast<uint16_t>((halfQrl + VL_FP32 - 1) / VL_FP32);
        __VEC_SCOPE__
        {
            RegTensor<float> fReg1, fReg2;
            RegTensor<DX> dxR1, dxR2;
            MaskReg cm;
            uint32_t csreg = halfQrl;
            for (uint16_t ci = 0; ci < convRepeats; ci++) {
                cm = UpdateMask<float>(csreg);
                uint32_t off = static_cast<uint32_t>(ci) * VL_FP32;
                DataCopy(fReg1, normedAddr + off);
                DataCopy(fReg2, normedAddr + halfQrl + off);
                Cast<DX, float, castTraitB322B16Sat>(dxR1, fReg1, cm);
                Cast<DX, float, castTraitB322B16Sat>(dxR2, fReg2, cm);
                DataCopy<DX, StoreDist::DIST_PACK_B32>(quantDxAddr + off, dxR1, cm);
                DataCopy<DX, StoreDist::DIST_PACK_B32>(quantDxAddr + halfQrl + off, dxR2, cm);
            }
        }
    }

    // Tail pad: zero [quantRowLen..quantRowFp32Aligned)
    if (quantRowLen % MX_BLOCK_SIZE != 0) {
        uint32_t padStart = static_cast<uint32_t>(quantRowLen);
        uint32_t padEnd = static_cast<uint32_t>(quantRowFp32Aligned);
        if (padEnd > padStart) {
            uint32_t padCount = padEnd - padStart;
            if constexpr (IsSameType<DX, float>::value) {
                LocalTensor<float> normedFp32L = normedFp32Buf.Get<float>();
                Duplicate(normedFp32L[padStart], 0.0f, padCount);
                PipeBarrier<PIPE_V>();
            } else {
                PipeBarrier<PIPE_ALL>();
                auto u16Tensor = quantDxLocal.template ReinterpretCast<uint16_t>();
                for (uint32_t j = padStart; j < padEnd; j++) {
                    u16Tensor.SetValue(j, static_cast<uint16_t>(0));
                }
                PipeBarrier<PIPE_ALL>();
            }
        }
    }
}

// ======================== ComputeMaxExpOCP ========================
// Reference: dynamic_mx_quant_tail_axis_fp8.h::ComputeMaxExpOCP
// Extract bf16 exponent per MX block, find max via ReduceMaxWithDataBlock.
template <typename DX, typename DG, typename DY>
__aicore__ inline void KernelRmsNormSDynamicMxQuant<DX, DG, DY>::ComputeMaxExpOCP(
    __ubuf__ DX* srcAddr, __ubuf__ uint16_t* maxExpAddr,
    uint32_t totalCountInUB, uint16_t loopNum)
{
    __VEC_SCOPE__
    {
        RegTensor<DX> vdExp0;
        RegTensor<DX> vdExp1;
        RegTensor<bfloat16_t> vdExp0BF16;
        RegTensor<bfloat16_t> vdExp1BF16;
        RegTensor<uint16_t> vdExpSelect0;
        RegTensor<uint16_t> vdExpSelect1;
        RegTensor<uint16_t> vdExpExtract0;
        RegTensor<uint16_t> vdExpExtract1;

        RegTensor<uint16_t> expMaskBF16;
        Duplicate(expMaskBF16, MAX_EXP_FOR_BF16);

        RegTensor<uint16_t> invalidMaskFP16;
        Duplicate(invalidMaskFP16, INVALID_FLOAT16);
        RegTensor<uint16_t> vdMaxExp;
        MaskReg scaleMask1;
        MaskReg scaleMask2;
        MaskReg invalidDataMask0;
        MaskReg invalidDataMask1;
        UnalignReg u1;
        static constexpr CastTrait castTraitHalf2Bf16 = {
            RegLayout::UNKNOWN, SatMode::UNKNOWN,
            MaskMergeMode::ZEROING, RoundMode::CAST_TRUNC};
        for (uint16_t i = 0; i < loopNum; i++) {
            scaleMask1 = UpdateMask<DX>(totalCountInUB);
            scaleMask2 = UpdateMask<DX>(totalCountInUB);
            DataCopy<DX, PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_DINTLV_B16>(
                vdExp0, vdExp1, srcAddr, vlForHalfNumber * DIGIT_TWO);
            if constexpr (IsSameType<DX, half>::value) {
                And(vdExpSelect0, (RegTensor<uint16_t>&)vdExp0, invalidMaskFP16, scaleMask1);
                And(vdExpSelect1, (RegTensor<uint16_t>&)vdExp1, invalidMaskFP16, scaleMask1);
                Compare<uint16_t, CMPMODE::NE>(invalidDataMask0, vdExpSelect0, invalidMaskFP16, scaleMask1);
                Compare<uint16_t, CMPMODE::NE>(invalidDataMask1, vdExpSelect1, invalidMaskFP16, scaleMask1);
                Cast<bfloat16_t, DX, castTraitHalf2Bf16>(vdExp0BF16, vdExp0, scaleMask1);
                Cast<bfloat16_t, DX, castTraitHalf2Bf16>(vdExp1BF16, vdExp1, scaleMask1);
                And(vdExpExtract0, (RegTensor<uint16_t>&)vdExp0BF16, expMaskBF16, scaleMask1);
                And(vdExpExtract1, (RegTensor<uint16_t>&)vdExp1BF16, expMaskBF16, scaleMask1);
                Select<uint16_t>(vdExpExtract0, vdExpExtract0, expMaskBF16, invalidDataMask0);
                Select<uint16_t>(vdExpExtract1, vdExpExtract1, expMaskBF16, invalidDataMask1);
            } else {
                And(vdExpExtract0, (RegTensor<uint16_t>&)vdExp0, expMaskBF16, scaleMask1);
                And(vdExpExtract1, (RegTensor<uint16_t>&)vdExp1, expMaskBF16, scaleMask1);
            }

            Max(vdMaxExp, vdExpExtract0, vdExpExtract1, scaleMask1);
            ReduceMaxWithDataBlock(vdMaxExp, vdMaxExp, scaleMask1);

            DataCopyUnAlign<uint16_t, PostLiteral::POST_MODE_UPDATE>(
                maxExpAddr, vdMaxExp, u1, elementAfterReduce);
        }
        DataCopyUnAlignPost(maxExpAddr, u1, 0);
    }
}

// ======================== ComputeScaleOCP ========================
// Reference: dynamic_mx_quant_tail_axis_fp8.h::ComputeScaleOCP
template <typename DX, typename DG, typename DY>
__aicore__ inline void KernelRmsNormSDynamicMxQuant<DX, DG, DY>::ComputeScaleOCP(
    __ubuf__ uint16_t* maxExpAddr, __ubuf__ uint16_t* mxScaleLocalAddr,
    __ubuf__ uint16_t* halfScaleLocalAddr,
    uint32_t totalScaleInUB, uint16_t loopNumScale)
{
    __VEC_SCOPE__
    {
        RegTensor<uint16_t> expMask;
        Duplicate(expMask, MAX_EXP_FOR_BF16);
        RegTensor<uint16_t> vdMaxExp;

        MaskReg cmpResult;
        MaskReg zeroMask;
        MaskReg preMaskScale;
        RegTensor<uint16_t> maxExpValue;
        Duplicate(maxExpValue, f8Emax);
        RegTensor<uint16_t> sharedExp;
        RegTensor<uint16_t> scaleValue;
        RegTensor<uint16_t> scaleBias;
        Duplicate(scaleBias, BF16_EXP_BIAS);
        RegTensor<uint16_t> halfScale;
        RegTensor<uint16_t> fp8NanRegTensor;
        Duplicate(fp8NanRegTensor, MAX_EXP_FOR_FP8);
        RegTensor<uint16_t> zeroRegTensor;
        Duplicate(zeroRegTensor, static_cast<uint16_t>(0));
        RegTensor<uint16_t> nanRegTensor;
        Duplicate(nanRegTensor, NAN_CUSTOMIZATION);
        MaskReg invalidDataMask;
        MaskReg specialDataMask;
        RegTensor<uint16_t> specialExpRegTensor;
        Duplicate(specialExpRegTensor, SPECIAL_EXP_THRESHOLD);
        for (uint16_t i = 0; i < loopNumScale; i++) {
            preMaskScale = UpdateMask<uint16_t>(totalScaleInUB);
            DataCopy<uint16_t, PostLiteral::POST_MODE_UPDATE>(
                vdMaxExp, maxExpAddr, vlForHalfNumber);
            Compare<uint16_t, CMPMODE::NE>(cmpResult, vdMaxExp, expMask, preMaskScale);
            Compare<uint16_t, CMPMODE::NE>(zeroMask, vdMaxExp, zeroRegTensor, preMaskScale);
            Compare<uint16_t, CMPMODE::LE>(invalidDataMask, vdMaxExp, maxExpValue, preMaskScale);

            Select<uint16_t>(vdMaxExp, maxExpValue, vdMaxExp, invalidDataMask);

            Sub(sharedExp, vdMaxExp, maxExpValue, preMaskScale);
            ShiftRights(scaleValue, sharedExp, SHR_NUM_FOR_BF16, preMaskScale);

            Select<uint16_t>(scaleValue, scaleValue, fp8NanRegTensor, cmpResult);
            Select<uint16_t>(scaleValue, scaleValue, zeroRegTensor, zeroMask);

            DataCopy<uint16_t, PostLiteral::POST_MODE_UPDATE, StoreDist::DIST_PACK_B16>(
                mxScaleLocalAddr, scaleValue, vlForHalfNumber / DIGIT_TWO, preMaskScale);

            Compare<uint16_t, CMPMODE::EQ>(specialDataMask, sharedExp, scaleBias, preMaskScale);
            Sub(halfScale, scaleBias, sharedExp, preMaskScale);
            Select<uint16_t>(halfScale, halfScale, nanRegTensor, cmpResult);
            Select<uint16_t>(halfScale, halfScale, zeroRegTensor, zeroMask);
            Select<uint16_t>(halfScale, specialExpRegTensor, halfScale, specialDataMask);

            DataCopy<uint16_t, PostLiteral::POST_MODE_UPDATE>(
                halfScaleLocalAddr, halfScale, vlForHalfNumber, preMaskScale);
        }
    }
}

// ======================== ComputeMaxExpcuBLAS ========================
// Reference: dynamic_mx_quant_tail_axis_fp8.h::ComputeMaxExpcuBLAS
template <typename DX, typename DG, typename DY>
__aicore__ inline void KernelRmsNormSDynamicMxQuant<DX, DG, DY>::ComputeMaxExpcuBLAS(
    __ubuf__ DX* srcAddr, __ubuf__ uint16_t* maxExpAddr,
    uint32_t totalCountInUB, uint16_t loopNum)
{
    __VEC_SCOPE__
    {
        RegTensor<DX> vdExp0;
        RegTensor<DX> vdExp1;
        RegTensor<uint16_t> absMask16Bit;
        Duplicate(absMask16Bit, ABS_MASK_FOR_16BIT);
        RegTensor<uint16_t> vdMaxExp;
        MaskReg scaleMask1;
        UnalignReg u1;
        for (uint16_t i = 0; i < loopNum; i++) {
            scaleMask1 = UpdateMask<DX>(totalCountInUB);
            DataCopy<DX, PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_DINTLV_B16>(
                vdExp0, vdExp1, srcAddr, vlForHalfNumber * DIGIT_TWO);
            And((RegTensor<uint16_t>&)vdExp0, (RegTensor<uint16_t>&)vdExp0, absMask16Bit, scaleMask1);
            And((RegTensor<uint16_t>&)vdExp1, (RegTensor<uint16_t>&)vdExp1, absMask16Bit, scaleMask1);
            Max(vdMaxExp, (RegTensor<uint16_t>&)vdExp0, (RegTensor<uint16_t>&)vdExp1, scaleMask1);
            ReduceMaxWithDataBlock(vdMaxExp, vdMaxExp, scaleMask1);
            DataCopyUnAlign<uint16_t, PostLiteral::POST_MODE_UPDATE>(
                maxExpAddr, vdMaxExp, u1, elementAfterReduce);
        }
        DataCopyUnAlignPost(maxExpAddr, u1, 0);
    }
}

// ======================== ComputeScalecuBLAS ========================
// Reference: dynamic_mx_quant_tail_axis_fp8.h::ComputeScalecuBLAS
template <typename DX, typename DG, typename DY>
__aicore__ inline void KernelRmsNormSDynamicMxQuant<DX, DG, DY>::ComputeScalecuBLAS(
    __ubuf__ uint16_t* maxExpAddr, __ubuf__ uint16_t* mxScaleLocalAddr,
    __ubuf__ uint16_t* halfScaleLocalAddr,
    uint32_t totalScaleInUB, uint16_t loopNumScale)
{
    uint32_t vlForFloat32Number = Ops::Base::GetVRegSize() / sizeof(float);
    __VEC_SCOPE__
    {
        RegTensor<uint16_t> max16;
        RegTensor<uint32_t> max32;
        RegTensor<uint32_t> exp32;
        RegTensor<uint32_t> man32;
        RegTensor<uint32_t> normalExp32;
        RegTensor<uint32_t> expAddOne32;
        RegTensor<uint32_t> extractExp;
        RegTensor<uint16_t> expOut;
        RegTensor<uint32_t> halfScale;
        RegTensor<uint16_t> recExpOut;

        RegTensor<uint32_t> invMax;
        Duplicate(invMax, dtypeMax);
        RegTensor<uint32_t> manMaskFP32;
        Duplicate(manMaskFP32, MAN_MASK_FLOAT);
        RegTensor<uint32_t> expMask;
        Duplicate(expMask, MAX_EXP_FOR_FP32);
        RegTensor<uint32_t> zeroRegTensor32;
        Duplicate(zeroRegTensor32, static_cast<uint32_t>(0));
        RegTensor<uint32_t> scaleBias;
        Duplicate(scaleBias, FP32_EXP_BIAS_CUBLAS);
        RegTensor<uint32_t> nanRegTensor;
        Duplicate(nanRegTensor, static_cast<uint32_t>(NAN_CUSTOMIZATION_PACK));
        RegTensor<uint32_t> fp8NanRegTensor;
        Duplicate(fp8NanRegTensor, MAX_EXP_FOR_FP8_IN_FP32);

        MaskReg cmpResult;
        MaskReg zeroMask;
        MaskReg p0, p1, p2;
        MaskReg preMaskScale;
        MaskReg maskHalf;
        preMaskScale = CreateMask<uint32_t>();
        maskHalf = CreateMask<uint16_t>();
        static constexpr CastTrait castTraitHalf2Float = {
            RegLayout::ZERO, SatMode::UNKNOWN,
            MaskMergeMode::ZEROING, RoundMode::UNKNOWN};

        uint32_t zeroForAll = 0x00000000;
        uint32_t Exp254 = 0x000000fe;
        uint32_t halfForMan = 0x00400000;

        for (uint16_t i = 0; i < loopNumScale; i++) {
            DataCopy<uint16_t, PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_UNPACK_B16>(
                max16, maxExpAddr, vlForFloat32Number);

            Cast<float, DX, castTraitHalf2Float>(
                (RegTensor<float>&)max32, (RegTensor<DX>&)max16, preMaskScale);
            Compare<uint32_t, CMPMODE::LT>(cmpResult, max32, expMask, preMaskScale);
            Compare<uint32_t, CMPMODE::NE>(zeroMask, max32, zeroRegTensor32, preMaskScale);

            Mul((RegTensor<float>&)max32, (RegTensor<float>&)max32,
                (RegTensor<float>&)invMax, preMaskScale);
            ShiftRights(exp32, max32, SHR_NUM_FOR_FP32, preMaskScale);
            And(man32, max32, manMaskFP32, preMaskScale);

            CompareScalar<uint32_t, CMPMODE::GT>(p0, exp32, zeroForAll, preMaskScale);
            CompareScalar<uint32_t, CMPMODE::LT>(p1, exp32, Exp254, preMaskScale);
            CompareScalar<uint32_t, CMPMODE::GT>(p2, man32, zeroForAll, preMaskScale);
            MaskAnd(p0, p0, p1, preMaskScale);
            MaskAnd(p0, p0, p2, preMaskScale);

            CompareScalar<uint32_t, CMPMODE::EQ>(p1, exp32, zeroForAll, preMaskScale);
            CompareScalar<uint32_t, CMPMODE::GT>(p2, man32, halfForMan, preMaskScale);
            MaskAnd(p1, p1, p2, preMaskScale);
            MaskOr(p0, p0, p1, preMaskScale);

            Adds(expAddOne32, exp32, 1, preMaskScale);
            Select(extractExp, expAddOne32, exp32, p0);
            Select<uint32_t>(extractExp, extractExp, fp8NanRegTensor, cmpResult);
            Select<uint32_t>(extractExp, extractExp, zeroRegTensor32, zeroMask);
            Pack<uint16_t, uint32_t, HighLowPart::LOWEST>(expOut, extractExp);

            DataCopy<uint16_t, PostLiteral::POST_MODE_UPDATE, StoreDist::DIST_PACK_B16>(
                mxScaleLocalAddr, expOut, vlForFloat32Number / DIGIT_TWO, maskHalf);

            ShiftLefts(extractExp, extractExp, SHR_NUM_FOR_BF16, preMaskScale);
            Sub(halfScale, scaleBias, extractExp, preMaskScale);
            Select<uint32_t>(halfScale, halfScale, nanRegTensor, cmpResult);
            Select<uint32_t>(halfScale, halfScale, zeroRegTensor32, zeroMask);
            Pack<uint16_t, uint32_t, HighLowPart::LOWEST>(recExpOut, halfScale);

            DataCopy<uint16_t, PostLiteral::POST_MODE_UPDATE>(
                halfScaleLocalAddr, recExpOut, vlForFloat32Number, maskHalf);
        }
    }
}

// ======================== ComputeData ========================
// Reference: dynamic_mx_quant_tail_axis_fp8.h::ComputeData
// Apply inverse scale and cast to FP8 output type.
template <typename DX, typename DG, typename DY>
template <AscendC::RoundMode toBf16RoundMode, AscendC::RoundMode roundMode>
__aicore__ inline void KernelRmsNormSDynamicMxQuant<DX, DG, DY>::ComputeData(
    __ubuf__ DX* srcAddr, __ubuf__ uint16_t* halfScaleLocalAddr,
    __ubuf__ int8_t* outLocalAddr,
    uint32_t totalCountInUB, uint16_t loopNum)
{
    __VEC_SCOPE__
    {
        MaskReg dataMask1;
        MaskReg dataMask2;
        MaskReg dataMask3;
        MaskReg dataMask4;
        MaskReg dataMask5;
        MaskReg maskAll = CreateMask<uint16_t, MaskPattern::ALL>();
        RegTensor<uint16_t> halfScaleForMul;
        RegTensor<float> floatScaleForMul;
        RegTensor<DX> vdExp0;
        RegTensor<DX> vdExp1;
        RegTensor<float> vdExp0FP32Zero;
        RegTensor<float> vdExp0FP32One;
        RegTensor<float> vdExp1FP32Zero;
        RegTensor<float> vdExp1FP32One;
        RegTensor<DY> vdExp0FP8Zero;
        RegTensor<DY> vdExp0FP8One;
        RegTensor<DY> vdExp1FP8Zero;
        RegTensor<DY> vdExp1FP8One;

        static constexpr CastTrait castTraitZero = {
            RegLayout::ZERO, SatMode::UNKNOWN,
            MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
        static constexpr CastTrait castTraitOne = {
            RegLayout::ONE, SatMode::UNKNOWN,
            MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
        static constexpr CastTrait castTrait32to80 = {
            RegLayout::ZERO, SatMode::SAT,
            MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
        static constexpr CastTrait castTrait32to81 = {
            RegLayout::ONE, SatMode::SAT,
            MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
        static constexpr CastTrait castTrait32to82 = {
            RegLayout::TWO, SatMode::SAT,
            MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
        static constexpr CastTrait castTrait32to83 = {
            RegLayout::THREE, SatMode::SAT,
            MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

        dataMask1 = CreateMask<DX>();
        dataMask2 = CreateMask<DX>();
        dataMask3 = CreateMask<DX>();
        dataMask4 = CreateMask<DX>();
        dataMask5 = CreateMask<DY>();
        for (uint16_t i = 0; i < loopNum; i++) {
            DataCopy<DX, PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_DINTLV_B16>(
                vdExp0, vdExp1, srcAddr, vlForHalfNumber * DIGIT_TWO);
            DataCopy<uint16_t, PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_E2B_B16>(
                halfScaleForMul, halfScaleLocalAddr, elementAfterReduce);
            if constexpr (IsSameType<DX, half>::value) {
                Cast<float, DX, castTraitZero>(vdExp0FP32Zero, vdExp0, dataMask1);
                Cast<float, DX, castTraitOne>(vdExp0FP32One, vdExp0, dataMask1);
                Cast<float, bfloat16_t, castTraitZero>(
                    floatScaleForMul, (RegTensor<bfloat16_t>&)halfScaleForMul, maskAll);
                Mul(vdExp0FP32Zero, vdExp0FP32Zero, floatScaleForMul, dataMask3);
                Mul(vdExp0FP32One, vdExp0FP32One, floatScaleForMul, dataMask4);

                Cast<float, DX, castTraitZero>(vdExp1FP32Zero, vdExp1, dataMask1);
                Cast<float, DX, castTraitOne>(vdExp1FP32One, vdExp1, dataMask1);
                Mul(vdExp1FP32Zero, vdExp1FP32Zero, floatScaleForMul, dataMask3);
                Mul(vdExp1FP32One, vdExp1FP32One, floatScaleForMul, dataMask4);
            } else {
                Mul(vdExp0, vdExp0, (RegTensor<DX>&)halfScaleForMul, dataMask1);
                Mul(vdExp1, vdExp1, (RegTensor<DX>&)halfScaleForMul, dataMask1);

                Cast<float, DX, castTraitZero>(vdExp0FP32Zero, vdExp0, dataMask1);
                Cast<float, DX, castTraitOne>(vdExp0FP32One, vdExp0, dataMask1);
                Cast<float, DX, castTraitZero>(vdExp1FP32Zero, vdExp1, dataMask2);
                Cast<float, DX, castTraitOne>(vdExp1FP32One, vdExp1, dataMask2);
            }
            Cast<DY, float, castTrait32to80>(vdExp0FP8Zero, vdExp0FP32Zero, dataMask3);
            Cast<DY, float, castTrait32to82>(vdExp0FP8One, vdExp0FP32One, dataMask3);
            Cast<DY, float, castTrait32to81>(vdExp1FP8Zero, vdExp1FP32Zero, dataMask4);
            Cast<DY, float, castTrait32to83>(vdExp1FP8One, vdExp1FP32One, dataMask4);

            Add((RegTensor<uint8_t>&)vdExp0FP8Zero, (RegTensor<uint8_t>&)vdExp0FP8Zero,
                (RegTensor<uint8_t>&)vdExp0FP8One, dataMask5);
            Add((RegTensor<uint8_t>&)vdExp0FP8Zero, (RegTensor<uint8_t>&)vdExp0FP8Zero,
                (RegTensor<uint8_t>&)vdExp1FP8Zero, dataMask5);
            Add((RegTensor<uint8_t>&)vdExp0FP8Zero, (RegTensor<uint8_t>&)vdExp0FP8Zero,
                (RegTensor<uint8_t>&)vdExp1FP8One, dataMask5);

            DataCopy<int8_t, PostLiteral::POST_MODE_UPDATE, StoreDist::DIST_NORM_B8>(
                outLocalAddr, (RegTensor<int8_t>&)vdExp0FP8Zero, OUT_ALL, dataMask5);
        }
    }
}

// ======================== MxQuantize ========================
// Phase 2: MX Quantization on entire quant-row.
// Input:  inQueueX (DX normed data from ComputeNorm)
// Output: outQueueY (packed FP8), outQueueScale (E8M0 scale)
// Follows dynamic_mx_quant_tail_axis_fp8.h::Compute() pattern:
//   ComputeMaxExp → ComputeScale → ComputeData
template <typename DX, typename DG, typename DY>
__aicore__ inline void KernelRmsNormSDynamicMxQuant<DX, DG, DY>::MxQuantize()
{
    LocalTensor<DX> inLocal = inQueueX.DeQue<DX>();
    LocalTensor<uint16_t> maxExpLocal = maxExpBuf.Get<uint16_t>();
    LocalTensor<uint16_t> invScaleLocal = invScaleBuf.Get<uint16_t>();

    // totalScaleInUB = number of MX blocks = nMxBlock
    // totalCountInUB = number of elements = nMxBlock * MX_BLOCK_SIZE
    // For our full-load case: 1 row at a time, so dim0=1.
    uint32_t totalScaleInUB = static_cast<uint32_t>(nMxBlock);
    uint32_t totalCountInUB = totalScaleInUB * MX_BLOCK_SIZE;

    uint16_t loopNum = (totalCountInUB + vlForHalfNumber * DIGIT_TWO - 1) / (vlForHalfNumber * DIGIT_TWO);
    uint16_t loopNumScale = (totalScaleInUB + vlForHalfNumber - 1) / vlForHalfNumber;
    uint32_t vlForFloat32Number = Ops::Base::GetVRegSize() / sizeof(float);
    uint16_t loopNumScale4NV = (totalScaleInUB + vlForFloat32Number - 1) / vlForFloat32Number;

    auto srcAddr = reinterpret_cast<__ubuf__ DX*>(inLocal.GetPhyAddr());
    auto maxExpAddr = reinterpret_cast<__ubuf__ uint16_t*>(maxExpLocal.GetPhyAddr());

    LocalTensor<uint16_t> mxScaleLocal = outQueueScale.AllocTensor<uint16_t>();
    auto mxScaleLocalAddr = reinterpret_cast<__ubuf__ uint16_t*>(mxScaleLocal.GetPhyAddr());

    auto halfScaleLocalAddr = reinterpret_cast<__ubuf__ uint16_t*>(invScaleLocal.GetPhyAddr());

    LocalTensor<int8_t> outLocal = outQueueY.AllocTensor<int8_t>();
    auto outLocalAddr = reinterpret_cast<__ubuf__ int8_t*>(outLocal.GetPhyAddr());

    // Step 1+2: ComputeMaxExp + ComputeScale
    maxExpAddr = reinterpret_cast<__ubuf__ uint16_t*>(maxExpLocal.GetPhyAddr());
    if (scaleAlg == 0) {
        ComputeMaxExpOCP(srcAddr, maxExpAddr, totalCountInUB, loopNum);
        ComputeScaleOCP(maxExpAddr, mxScaleLocalAddr, halfScaleLocalAddr, totalScaleInUB, loopNumScale);
    } else {
        ComputeMaxExpcuBLAS(srcAddr, maxExpAddr, totalCountInUB, loopNum);
        ComputeScalecuBLAS(maxExpAddr, mxScaleLocalAddr, halfScaleLocalAddr, totalScaleInUB, loopNumScale4NV);
    }

    // Step 3: ComputeData
    srcAddr = reinterpret_cast<__ubuf__ DX*>(inLocal.GetPhyAddr());
    halfScaleLocalAddr = reinterpret_cast<__ubuf__ uint16_t*>(invScaleLocal.GetPhyAddr());
    ComputeData<RoundMode::CAST_TRUNC, RoundMode::CAST_RINT>(
        srcAddr, halfScaleLocalAddr, outLocalAddr, totalCountInUB, loopNum);

    inQueueX.FreeTensor(inLocal);
    outQueueY.EnQue(outLocal);
    outQueueScale.EnQue(mxScaleLocal);
}

// ======================== Process ========================
template <typename DX, typename DG, typename DY>
__aicore__ inline void KernelRmsNormSDynamicMxQuant<DX, DG, DY>::Process()
{
    if (GetBlockIdx() >= usedCoreNum) {
        return;
    }

    // Load gamma once (constant across all rows) into VECIN queue
    CopyInGamma();
    LocalTensor<DG> gammaLocal = inQueueGamma.DeQue<DG>();
    gammaAddr = (__ubuf__ DG*)gammaLocal.GetPhyAddr();

    // Load smooth_scale once if present (via queue with EnQue/DeQue)
    CopyInSmoothScale();
    LocalTensor<DX> smoothLocal;
    if (hasSmoothScale) {
        smoothLocal = inQueueSmooth.DeQue<DX>();
        smoothAddr = (__ubuf__ DX*)smoothLocal.GetPhyAddr();
    } else {
        smoothAddr = nullptr;
    }

    uint64_t yBytesPerRow = quantRowLen;

    // Process each quant-row: Norm → Quant → CopyOut
    for (uint32_t row = 0; row < rowWork; row++) {
        uint64_t xOffset = row * quantRowLen;
        CopyInX(xOffset);
        ComputeNorm();       // Phase 1: RmsNorm → DX in inQueueX
        MxQuantize();        // Phase 2: MxQuant → FP8 in outQueueY + scale in outQueueScale
        CopyOutY(row * yBytesPerRow);
        CopyOutMxScale(row * nMxBlock);
    }

    // Free gamma and smooth after all rows processed
    if (hasSmoothScale) {
        inQueueSmooth.FreeTensor(smoothLocal);
    }
    inQueueGamma.FreeTensor(gammaLocal);
}

}  // namespace RmsNormSDynMxQ

// Expose to apt.cpp
using RmsNormSDynMxQ::KernelRmsNormSDynamicMxQuant;

#endif  // RMS_NORM_S_DYNAMIC_MX_QUANT_FULL_LOAD_H
