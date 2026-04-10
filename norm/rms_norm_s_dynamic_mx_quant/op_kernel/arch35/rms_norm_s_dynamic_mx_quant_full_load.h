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
    __aicore__ inline void ComputeNorm();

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
    pipe.InitBuffer(normedFp32Buf, normedBufSize);
    pipe.InitBuffer(xFp32Buf, xFp32BufSize);
    pipe.InitBuffer(workLocalBuf, workBufSize);
    // [FIX] outQueueScale must be init'd AFTER the large TBufs (normedFp32Buf/xFp32Buf/
    // workLocalBuf). When init'd earlier, its UB physical address falls in a region where
    // vector writes silently drop — causing scale output to be all zero for small nMxBlock.
    pipe.InitBuffer(outQueueScale, DB_NUM, scaleBufSize);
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
// Input:  inQueueX (DX raw data)
// Output: normedFp32Buf (fp32 normed data, tightly packed quantRowLen elements)
//         inQueueX tensor is freed; a new DX tensor is allocated in inQueueX
//         containing the normed data cast back to DX for the quant phase.
template <typename DX, typename DG, typename DY>
__aicore__ inline void KernelRmsNormSDynamicMxQuant<DX, DG, DY>::ComputeNorm()
{
    LocalTensor<DX> xLocal = inQueueX.DeQue<DX>();
    LocalTensor<float> normedFp32 = normedFp32Buf.Get<float>();
    LocalTensor<float> xFp32 = xFp32Buf.Get<float>();
    LocalTensor<float> workLocal = workLocalBuf.Get<float>();

    __local_mem__ DX* xAddr = (__ubuf__ DX*)xLocal.GetPhyAddr();
    __local_mem__ float* normedAddr = (__ubuf__ float*)normedFp32.GetPhyAddr();
    __local_mem__ float* xFp32Addr = (__ubuf__ float*)xFp32.GetPhyAddr();
    __local_mem__ float* workAddr = (__ubuf__ float*)workLocal.GetPhyAddr();

    // [REMOVED] Redundant sub-row tail zeroing.
    // CopyInX's DataCopyPad already uses rightPadding with padValue=0 to fill each
    // sub-row tail. This Duplicate loop was both redundant AND harmful: its dst offset
    // (sr*headDimAligned + headDim) is never 32B-aligned for headDim=33, causing the
    // simulator to flag unaligned RV_VST and the SIMD store to potentially corrupt
    // valid data in the preceding 32B block.

    uint32_t hdAligned = static_cast<uint32_t>(headDimAligned);
    uint32_t hd = static_cast<uint32_t>(headDim);
    uint32_t halfDim = hdAligned / 2;
    uint16_t repeatTimesHalf = static_cast<uint16_t>((halfDim + VL_FP32 - 1) / VL_FP32);

    for (uint32_t subRow = 0; subRow < static_cast<uint32_t>(headNum); subRow++) {
        uint64_t xSubRowStride = (headDim == headDimAligned) ? headDim : headDimAligned;
        uint64_t xSubRowOffset = subRow * xSubRowStride;
        uint64_t normedSubRowOffset = subRow * headDim;

        if constexpr (!IsSameType<DX, float>::value) {
            __local_mem__ DX* srcA1 = xAddr + xSubRowOffset;
            __local_mem__ DX* srcA2 = xAddr + xSubRowOffset + halfDim;
            __local_mem__ float* fp32A1 = xFp32Addr;
            __local_mem__ float* fp32A2 = xFp32Addr + halfDim;

            // VEC_SCOPE AB: Load x, cast to fp32, compute x^2, reduce, rstd
            __VEC_SCOPE__
            {
                RegTensor<DX> xB16Reg1, xB16Reg2;
                RegTensor<float> xFp32Reg1, xFp32Reg2;
                RegTensor<float> sqReg1, sqReg2;
                RegTensor<float> rstdReg, oneReg, sqrtReg, sumReg;
                MaskReg maskReg;
                MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();

                // Step A: cast b16→fp32, save xFp32, compute x^2 (no avgFactor yet)
                uint32_t sreg = halfDim;
                for (uint16_t i = 0; i < repeatTimesHalf; i++) {
                    maskReg = UpdateMask<float>(sreg);
                    DataCopy<DX, LoadDist::DIST_UNPACK_B16>(xB16Reg1, srcA1 + i * VL_FP32);
                    DataCopy<DX, LoadDist::DIST_UNPACK_B16>(xB16Reg2, srcA2 + i * VL_FP32);
                    Cast<float, DX, castTraitB162B32>(xFp32Reg1, xB16Reg1, maskReg);
                    Cast<float, DX, castTraitB162B32>(xFp32Reg2, xB16Reg2, maskReg);
                    DataCopy(fp32A1 + i * VL_FP32, xFp32Reg1, maskReg);
                    DataCopy(fp32A2 + i * VL_FP32, xFp32Reg2, maskReg);
                    Mul(sqReg1, xFp32Reg1, xFp32Reg1, maskReg);
                    Mul(sqReg2, xFp32Reg2, xFp32Reg2, maskReg);
                    DataCopy(normedAddr + normedSubRowOffset + i * VL_FP32, sqReg1, maskReg);
                    DataCopy(normedAddr + normedSubRowOffset + halfDim + i * VL_FP32, sqReg2, maskReg);
                }

                // Step B: fold two halves
                sreg = halfDim;
                for (uint16_t i = 0; i < repeatTimesHalf; i++) {
                    maskReg = UpdateMask<float>(sreg);
                    DataCopy(sqReg1, normedAddr + normedSubRowOffset + i * VL_FP32);
                    DataCopy(sqReg2, normedAddr + normedSubRowOffset + halfDim + i * VL_FP32);
                    Add(sqReg1, sqReg1, sqReg2, maskReg);
                    DataCopy(normedAddr + normedSubRowOffset + i * VL_FP32, sqReg1, maskReg);
                }

                // Binary fold until fits in one VL
                uint32_t foldLen = halfDim;
                while (foldLen > VL_FP32) {
                    uint32_t newLen = foldLen / 2;
                    uint32_t foldSreg = newLen;
                    uint16_t foldRepeats = static_cast<uint16_t>((newLen + VL_FP32 - 1) / VL_FP32);
                    for (uint16_t i = 0; i < foldRepeats; i++) {
                        maskReg = UpdateMask<float>(foldSreg);
                        DataCopy(sqReg1, normedAddr + normedSubRowOffset + i * VL_FP32);
                        DataCopy(sqReg2, normedAddr + normedSubRowOffset + newLen + i * VL_FP32);
                        Add(sqReg1, sqReg1, sqReg2, maskReg);
                        DataCopy(normedAddr + normedSubRowOffset + i * VL_FP32, sqReg1, maskReg);
                    }
                    foldLen = newLen;
                }

                // Final ReduceSum → multiply avgFactor → rstd
                {
                    uint32_t finalSreg = foldLen;
                    maskReg = UpdateMask<float>(finalSreg);
                    DataCopy(sqReg1, normedAddr + normedSubRowOffset);
                    ReduceSum(sumReg, sqReg1, maskReg);
                }

                Muls(sumReg, sumReg, avgFactor, pregOne);
                Adds(sumReg, sumReg, epsilon, pregOne);
                Sqrt(sqrtReg, sumReg, pregOne);
                Duplicate(oneReg, 1.0f, pregOne);
                Div(rstdReg, oneReg, sqrtReg, pregOne);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr, rstdReg, pregOne);
            }

            // VEC_SCOPE C1: normed = xFp32 * rstd * gamma → normedAddr (fp32)
            __VEC_SCOPE__
            {
                RegTensor<float> xFp32Reg1, xFp32Reg2;
                RegTensor<float> gammaReg1, gammaReg2;
                RegTensor<float> normReg1, normReg2;
                RegTensor<float> rstdReg;
                MaskReg maskReg;

                DataCopy<float, LoadDist::DIST_BRC_B32>(rstdReg, workAddr);

                __local_mem__ DG* gammaAddr1 = gammaAddr;
                __local_mem__ DG* gammaAddr2 = gammaAddr + halfDim;

                uint32_t sreg = halfDim;
                for (uint16_t i = 0; i < repeatTimesHalf; i++) {
                    maskReg = UpdateMask<float>(sreg);
                    DataCopy(xFp32Reg1, fp32A1 + i * VL_FP32);
                    DataCopy(xFp32Reg2, fp32A2 + i * VL_FP32);
                    if constexpr (IsSameType<DG, float>::value) {
                        DataCopy(gammaReg1, (__local_mem__ float*)gammaAddr1 + i * VL_FP32);
                        DataCopy(gammaReg2, (__local_mem__ float*)gammaAddr2 + i * VL_FP32);
                    } else {
                        RegTensor<DG> gB16Reg1, gB16Reg2;
                        DataCopy<DG, LoadDist::DIST_UNPACK_B16>(gB16Reg1, gammaAddr1 + i * VL_FP32);
                        DataCopy<DG, LoadDist::DIST_UNPACK_B16>(gB16Reg2, gammaAddr2 + i * VL_FP32);
                        Cast<float, DG, castTraitB162B32>(gammaReg1, gB16Reg1, maskReg);
                        Cast<float, DG, castTraitB162B32>(gammaReg2, gB16Reg2, maskReg);
                    }
                    Mul(normReg1, xFp32Reg1, rstdReg, maskReg);
                    Mul(normReg2, xFp32Reg2, rstdReg, maskReg);
                    Mul(normReg1, normReg1, gammaReg1, maskReg);
                    Mul(normReg2, normReg2, gammaReg2, maskReg);
                    DataCopy(normedAddr + normedSubRowOffset + i * VL_FP32, normReg1, maskReg);
                    DataCopy(normedAddr + normedSubRowOffset + halfDim + i * VL_FP32, normReg2, maskReg);
                }
            }

            // VEC_SCOPE C2: Optional smooth_scale multiply (entirely outside VEC_SCOPE if not needed)
            if (hasSmoothScale && smoothAddr != nullptr) {
                __VEC_SCOPE__
                {
                    RegTensor<float> normReg1, normReg2;
                    RegTensor<float> smoothReg1, smoothReg2;
                    RegTensor<DX> sB16Reg1, sB16Reg2;
                    MaskReg maskReg;

                    uint32_t sreg = halfDim;
                    for (uint16_t i = 0; i < repeatTimesHalf; i++) {
                        maskReg = UpdateMask<float>(sreg);
                        DataCopy(normReg1, normedAddr + normedSubRowOffset + i * VL_FP32);
                        DataCopy(normReg2, normedAddr + normedSubRowOffset + halfDim + i * VL_FP32);
                        uint64_t smoothOffset = subRow * headDim;
                        DataCopy<DX, LoadDist::DIST_UNPACK_B16>(sB16Reg1, smoothAddr + smoothOffset + i * VL_FP32);
                        DataCopy<DX, LoadDist::DIST_UNPACK_B16>(sB16Reg2, smoothAddr + smoothOffset + halfDim + i * VL_FP32);
                        Cast<float, DX, castTraitB162B32>(smoothReg1, sB16Reg1, maskReg);
                        Cast<float, DX, castTraitB162B32>(smoothReg2, sB16Reg2, maskReg);
                        Mul(normReg1, normReg1, smoothReg1, maskReg);
                        Mul(normReg2, normReg2, smoothReg2, maskReg);
                        DataCopy(normedAddr + normedSubRowOffset + i * VL_FP32, normReg1, maskReg);
                        DataCopy(normedAddr + normedSubRowOffset + halfDim + i * VL_FP32, normReg2, maskReg);
                    }
                }
            }

            // VEC_SCOPE C3: Truncate fp32 → DX precision (Cast roundtrip for fp8 quant alignment)
            __VEC_SCOPE__
            {
                RegTensor<float> normReg1, normReg2;
                RegTensor<DX> dxTmp1, dxTmp2;
                MaskReg maskReg;

                uint32_t sreg = halfDim;
                for (uint16_t i = 0; i < repeatTimesHalf; i++) {
                    maskReg = UpdateMask<float>(sreg);
                    DataCopy(normReg1, normedAddr + normedSubRowOffset + i * VL_FP32);
                    DataCopy(normReg2, normedAddr + normedSubRowOffset + halfDim + i * VL_FP32);
                    Cast<DX, float, castTraitB322B16Sat>(dxTmp1, normReg1, maskReg);
                    Cast<DX, float, castTraitB322B16Sat>(dxTmp2, normReg2, maskReg);
                    Cast<float, DX, castTraitB162B32>(normReg1, dxTmp1, maskReg);
                    Cast<float, DX, castTraitB162B32>(normReg2, dxTmp2, maskReg);
                    DataCopy(normedAddr + normedSubRowOffset + i * VL_FP32, normReg1, maskReg);
                    DataCopy(normedAddr + normedSubRowOffset + halfDim + i * VL_FP32, normReg2, maskReg);
                }
            }

        } else {
            // DX == float path
            __local_mem__ float* fp32A1 = xFp32Addr;
            __local_mem__ float* fp32A2 = xFp32Addr + halfDim;

            __local_mem__ float* srcA1F = (__local_mem__ float*)xAddr + xSubRowOffset;
            __local_mem__ float* srcA2F = (__local_mem__ float*)xAddr + xSubRowOffset + halfDim;

            // VEC_SCOPE AB: Load x, compute x^2, reduce, rstd
            __VEC_SCOPE__
            {
                RegTensor<float> xReg1, xReg2;
                RegTensor<float> sqReg1, sqReg2;
                RegTensor<float> rstdReg, oneReg, sqrtReg, sumReg;
                MaskReg maskReg;
                MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();

                // Step A: save xFp32, compute x^2 (no avgFactor yet)
                uint32_t sreg = halfDim;
                for (uint16_t i = 0; i < repeatTimesHalf; i++) {
                    maskReg = UpdateMask<float>(sreg);
                    DataCopy(xReg1, srcA1F + i * VL_FP32);
                    DataCopy(xReg2, srcA2F + i * VL_FP32);
                    DataCopy(fp32A1 + i * VL_FP32, xReg1, maskReg);
                    DataCopy(fp32A2 + i * VL_FP32, xReg2, maskReg);
                    Mul(sqReg1, xReg1, xReg1, maskReg);
                    Mul(sqReg2, xReg2, xReg2, maskReg);
                    DataCopy(normedAddr + normedSubRowOffset + i * VL_FP32, sqReg1, maskReg);
                    DataCopy(normedAddr + normedSubRowOffset + halfDim + i * VL_FP32, sqReg2, maskReg);
                }

                // Step B: fold two halves
                sreg = halfDim;
                for (uint16_t i = 0; i < repeatTimesHalf; i++) {
                    maskReg = UpdateMask<float>(sreg);
                    DataCopy(sqReg1, normedAddr + normedSubRowOffset + i * VL_FP32);
                    DataCopy(sqReg2, normedAddr + normedSubRowOffset + halfDim + i * VL_FP32);
                    Add(sqReg1, sqReg1, sqReg2, maskReg);
                    DataCopy(normedAddr + normedSubRowOffset + i * VL_FP32, sqReg1, maskReg);
                }

                // Binary fold until fits in one VL
                uint32_t foldLen = halfDim;
                while (foldLen > VL_FP32) {
                    uint32_t newLen = foldLen / 2;
                    uint32_t foldSreg = newLen;
                    uint16_t foldRepeats = static_cast<uint16_t>((newLen + VL_FP32 - 1) / VL_FP32);
                    for (uint16_t i = 0; i < foldRepeats; i++) {
                        maskReg = UpdateMask<float>(foldSreg);
                        DataCopy(sqReg1, normedAddr + normedSubRowOffset + i * VL_FP32);
                        DataCopy(sqReg2, normedAddr + normedSubRowOffset + newLen + i * VL_FP32);
                        Add(sqReg1, sqReg1, sqReg2, maskReg);
                        DataCopy(normedAddr + normedSubRowOffset + i * VL_FP32, sqReg1, maskReg);
                    }
                    foldLen = newLen;
                }

                // Final ReduceSum → multiply avgFactor → rstd
                {
                    uint32_t finalSreg = foldLen;
                    maskReg = UpdateMask<float>(finalSreg);
                    DataCopy(sqReg1, normedAddr + normedSubRowOffset);
                    ReduceSum(sumReg, sqReg1, maskReg);
                }

                Muls(sumReg, sumReg, avgFactor, pregOne);
                Adds(sumReg, sumReg, epsilon, pregOne);
                Sqrt(sqrtReg, sumReg, pregOne);
                Duplicate(oneReg, 1.0f, pregOne);
                Div(rstdReg, oneReg, sqrtReg, pregOne);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(workAddr, rstdReg, pregOne);
            }

            // VEC_SCOPE C1: normed = xFp32 * rstd * gamma → normedAddr
            __VEC_SCOPE__
            {
                RegTensor<float> xReg1, xReg2;
                RegTensor<float> gammaReg1, gammaReg2;
                RegTensor<float> normReg1, normReg2;
                RegTensor<float> rstdReg;
                MaskReg maskReg;

                DataCopy<float, LoadDist::DIST_BRC_B32>(rstdReg, workAddr);

                __local_mem__ DG* gammaAddr1 = gammaAddr;
                __local_mem__ DG* gammaAddr2 = gammaAddr + halfDim;

                uint32_t sreg = halfDim;
                for (uint16_t i = 0; i < repeatTimesHalf; i++) {
                    maskReg = UpdateMask<float>(sreg);
                    DataCopy(xReg1, fp32A1 + i * VL_FP32);
                    DataCopy(xReg2, fp32A2 + i * VL_FP32);
                    if constexpr (IsSameType<DG, float>::value) {
                        DataCopy(gammaReg1, (__local_mem__ float*)gammaAddr1 + i * VL_FP32);
                        DataCopy(gammaReg2, (__local_mem__ float*)gammaAddr2 + i * VL_FP32);
                    } else {
                        RegTensor<DG> gB16Reg1, gB16Reg2;
                        DataCopy<DG, LoadDist::DIST_UNPACK_B16>(gB16Reg1, gammaAddr1 + i * VL_FP32);
                        DataCopy<DG, LoadDist::DIST_UNPACK_B16>(gB16Reg2, gammaAddr2 + i * VL_FP32);
                        Cast<float, DG, castTraitB162B32>(gammaReg1, gB16Reg1, maskReg);
                        Cast<float, DG, castTraitB162B32>(gammaReg2, gB16Reg2, maskReg);
                    }
                    Mul(normReg1, xReg1, rstdReg, maskReg);
                    Mul(normReg2, xReg2, rstdReg, maskReg);
                    Mul(normReg1, normReg1, gammaReg1, maskReg);
                    Mul(normReg2, normReg2, gammaReg2, maskReg);
                    DataCopy(normedAddr + normedSubRowOffset + i * VL_FP32, normReg1, maskReg);
                    DataCopy(normedAddr + normedSubRowOffset + halfDim + i * VL_FP32, normReg2, maskReg);
                }
            }

            // VEC_SCOPE C2: Optional smooth_scale multiply
            if (hasSmoothScale && smoothAddr != nullptr) {
                __VEC_SCOPE__
                {
                    RegTensor<float> normReg1, normReg2;
                    RegTensor<float> smoothReg1F, smoothReg2F;
                    MaskReg maskReg;

                    uint32_t sreg = halfDim;
                    for (uint16_t i = 0; i < repeatTimesHalf; i++) {
                        maskReg = UpdateMask<float>(sreg);
                        DataCopy(normReg1, normedAddr + normedSubRowOffset + i * VL_FP32);
                        DataCopy(normReg2, normedAddr + normedSubRowOffset + halfDim + i * VL_FP32);
                        uint64_t smoothOffset = subRow * headDim;
                        DataCopy(smoothReg1F, (__local_mem__ float*)smoothAddr + smoothOffset + i * VL_FP32);
                        DataCopy(smoothReg2F, (__local_mem__ float*)smoothAddr + smoothOffset + halfDim + i * VL_FP32);
                        Mul(normReg1, normReg1, smoothReg1F, maskReg);
                        Mul(normReg2, normReg2, smoothReg2F, maskReg);
                        DataCopy(normedAddr + normedSubRowOffset + i * VL_FP32, normReg1, maskReg);
                        DataCopy(normedAddr + normedSubRowOffset + halfDim + i * VL_FP32, normReg2, maskReg);
                    }
                }
            }
        }
    }

    inQueueX.FreeTensor(xLocal);

    // Convert normed fp32 → DX and store to inQueueX (VECIN) for quant phase
    LocalTensor<DX> quantDxLocal = inQueueX.AllocTensor<DX>();
    __local_mem__ DX* quantDxAddr = (__ubuf__ DX*)quantDxLocal.GetPhyAddr();
    if constexpr (!IsSameType<DX, float>::value) {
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
                DataCopy(fReg1, normedAddr + ci * VL_FP32);
                DataCopy(fReg2, normedAddr + halfQrl + ci * VL_FP32);
                Cast<DX, float, castTraitB322B16Sat>(dxR1, fReg1, cm);
                Cast<DX, float, castTraitB322B16Sat>(dxR2, fReg2, cm);
                DataCopy<DX, StoreDist::DIST_PACK_B32>(quantDxAddr + ci * VL_FP32, dxR1, cm);
                DataCopy<DX, StoreDist::DIST_PACK_B32>(quantDxAddr + halfQrl + ci * VL_FP32, dxR2, cm);
            }
        }
    }

    // Pad DX tail if quantRowLen not multiple of MX_BLOCK_SIZE
    if (quantRowLen % MX_BLOCK_SIZE != 0) {
        uint32_t padStart = static_cast<uint32_t>(quantRowLen);
        uint32_t padEnd = static_cast<uint32_t>(quantRowFp32Aligned);
        if (padEnd > padStart) {
            uint32_t padCount = padEnd - padStart;
            if constexpr (IsSameType<DX, float>::value) {
                LocalTensor<float> normedFp32L = normedFp32Buf.Get<float>();
                Duplicate(normedFp32L[padStart], 0.0f, padCount);
            } else {
                Duplicate(quantDxLocal[padStart], static_cast<DX>(0), padCount);
            }
            PipeBarrier<PIPE_V>();
        }
    }

    // EnQue the DX data for quant phase to consume
    inQueueX.EnQue(quantDxLocal);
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

    // [DEBUG2] Skip Cast - just enqueue the raw uint16 buffer and let CopyOut dump it.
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
