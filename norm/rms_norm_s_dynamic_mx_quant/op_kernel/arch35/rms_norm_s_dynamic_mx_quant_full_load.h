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

// Byte-level UB→UB compaction using DataCopyUnAlign MicroAPI.
// Copies `rowNum` rows from padded-stride source to tight destination.
// Source row i: [inAddr + i*colStride, inAddr + i*colStride + colNum)
// Dest row i:   [outAddr + i*colNum,   outAddr + (i+1)*colNum)
// Adapted from rms_norm_dynamic_mx_quant_common.h::DeletePadData.
__aicore__ inline void DeletePadDataBytes(
    __ubuf__ int8_t* outAddr, __ubuf__ int8_t* inAddr,
    uint16_t rowNum, uint32_t colNum, uint32_t colStride)
{
    constexpr uint32_t vl_b8 = 256;  // Ascend950 vector register = 256 bytes
    if (colNum == 0 || rowNum == 0) return;
    uint16_t nloops = static_cast<uint16_t>((colNum + vl_b8 - 1) / vl_b8);
    uint32_t remain = colNum - (nloops - 1) * vl_b8;

    __VEC_SCOPE__
    {
        AscendC::MicroAPI::UnalignReg uIn;
        AscendC::MicroAPI::UnalignReg uOut;
        AscendC::MicroAPI::RegTensor<int8_t> inputRegTensor;

        for (uint16_t i = 0; i < rowNum; i++) {
            __ubuf__ int8_t* currInAddr = inAddr + i * colStride;
            __ubuf__ int8_t* currOutAddr = outAddr + i * colNum;
            for (uint16_t j = 0; j < static_cast<uint16_t>(nloops - 1); j++) {
                AscendC::MicroAPI::DataCopyUnAlignPre(uIn, currInAddr);
                AscendC::MicroAPI::DataCopyUnAlign<int8_t,
                    AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                    inputRegTensor, uIn, currInAddr, vl_b8);
                AscendC::MicroAPI::DataCopyUnAlign<int8_t,
                    AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                    currOutAddr, inputRegTensor, uOut, vl_b8);
                AscendC::MicroAPI::DataCopyUnAlignPost(currOutAddr, uOut, 0);
            }
            AscendC::MicroAPI::DataCopyUnAlignPre(uIn, currInAddr);
            AscendC::MicroAPI::DataCopyUnAlign<int8_t,
                AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                inputRegTensor, uIn, currInAddr, remain);
            AscendC::MicroAPI::DataCopyUnAlign<int8_t,
                AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                currOutAddr, inputRegTensor, uOut, remain);
            AscendC::MicroAPI::DataCopyUnAlignPost(currOutAddr, uOut, 0);
        }
    }
}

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
                                GM_ADDR y, GM_ADDR mxscale, GM_ADDR workspace,
                                const RmsNormSDmqFullLoadTilingData* tiling);
    __aicore__ inline void Process();

private:
    // ---- Data movement ----
    __aicore__ inline void CopyInGamma();
    __aicore__ inline void CopyInSmoothScale();
    __aicore__ inline void CopyInX(uint64_t batchOffset, int64_t curM);
    __aicore__ inline void CopyOutY(uint64_t batchOffset, int64_t curM);
    __aicore__ inline void CopyOutMxScale(uint64_t batchOffset, int64_t curM);

    // ---- Phase 1: RmsNorm (v2 参数化风格) ----
    __aicore__ inline void ComputeNorm(int64_t curM);
    __aicore__ inline void CompactAndTailPad(LocalTensor<DX>& normOutLocal, int64_t curM);

    // Reduce dispatcher
    __aicore__ inline void ComputeSquareReduceSum(
        __local_mem__ DX* xLocalAddr,
        __local_mem__ float* xTmpLocalUbAddr,
        __local_mem__ float* xReduceTmpLocalUbAddr,
        int64_t curUbFactor, int64_t numCol, int64_t numColAlign, int64_t colFlodFactor);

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
        int64_t curUbFactor, int64_t numCol, int64_t numColAlign, int64_t colFlodFactorArg);

    template <bool HasSmooth>
    __aicore__ inline void ComputeY(
        __local_mem__ DX* xLocalAddr,
        __local_mem__ DG* gammaLocalUbAddr,
        __local_mem__ DX* smoothLocalUbAddr,
        __local_mem__ float* rstdLocalUbAddr,
        __local_mem__ DX* yLocalUbAddr,
        int64_t curUbFactor, int64_t numCol, int64_t numColAlign, int64_t yOutputStride);

    __aicore__ inline void PrepareQuantInputTailPad(LocalTensor<DX>& normOutLocal, int64_t curM);

    // ---- Phase 2: MX Quantization ----
    __aicore__ inline void MxQuantize(LocalTensor<DX>& normOutLocal, int64_t curM);

    // Quant sub-functions (following dynamic_mx_quant_tail_axis_fp8.h reference)
    __aicore__ inline void ComputeMaxExpOCP(
        __local_mem__ DX* srcAddr, __local_mem__ uint16_t* maxExpAddr,
        uint32_t totalCountInUB, uint16_t loopNum);
    __aicore__ inline void ComputeScaleOCP(
        __local_mem__ uint16_t* maxExpAddr, __local_mem__ uint16_t* mxScaleLocalAddr,
        __local_mem__ uint16_t* halfScaleLocalAddr,
        uint32_t totalScaleInUB, uint16_t loopNumScale);
    __aicore__ inline void ComputeMaxExpcuBLAS(
        __local_mem__ DX* srcAddr, __local_mem__ uint16_t* maxExpAddr,
        uint32_t totalCountInUB, uint16_t loopNum);
    __aicore__ inline void ComputeScalecuBLAS(
        __local_mem__ uint16_t* maxExpAddr, __local_mem__ uint16_t* mxScaleLocalAddr,
        __local_mem__ uint16_t* halfScaleLocalAddr,
        uint32_t totalScaleInUB, uint16_t loopNumScale);
    template <AscendC::RoundMode toBf16RoundMode, AscendC::RoundMode roundMode>
    __aicore__ inline void ComputeData(
        __local_mem__ DX* srcAddr, __local_mem__ uint16_t* halfScaleLocalAddr,
        __local_mem__ int8_t* outLocalAddr,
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
    TBuf<TPosition::VECCALC> normOutBuf;           // DX-typed normed output (quant reads this)
    TBuf<TPosition::VECCALC> xTmpBuf;              // fp32 binary-fold partial-sum scratch (RCommon)
    TBuf<TPosition::VECCALC> workLocalBuf;         // fp32 sum/rstd scratch (overwrite-in-place)
    TBuf<QuePosition::VECCALC> maxExpBuf;          // quant: per-block max exponent
    TBuf<QuePosition::VECCALC> invScaleBuf;        // quant: per-block inverse scale

    GlobalTensor<DX> xGm;
    GlobalTensor<DG> gammaGm;
    GlobalTensor<DX> smoothScaleGm;
    GlobalTensor<uint8_t> yGm;
    GlobalTensor<uint8_t> mxScaleGm;
    GlobalTensor<DX> workspaceGm;  // per-block scratch for unalign compact round-trip

    // Tiling fields
    uint64_t batchSize;
    uint64_t headNum;
    uint64_t headDim;
    uint64_t headDimAligned;
    uint64_t quantRowLen;
    uint64_t nMxBlock;
    uint64_t nMxBlockAligned;   // = CeilAlign(nMxBlock, 2)，匹配 infershape GM 每行容量
    uint64_t mUbFactor;         // NEW: rows processed per Process iteration
    uint32_t blockFactor;
    uint32_t usedCoreNum;
    float epsilon;
    float avgFactor;
    uint32_t rowFactor;
    uint64_t colFlodFactor;          // NEW (replaces old colFoldFactor)
    uint64_t firstVcaddNumCeilAlign; // NEW: xTmpBuf per sub-row stride (UB-block aligned)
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
    GM_ADDR y, GM_ADDR mxscale, GM_ADDR workspace,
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
    nMxBlockAligned = tiling->nMxBlockAligned;
    mUbFactor = tiling->mUbFactor > 0 ? tiling->mUbFactor : 1;
    blockFactor = tiling->blockFactor;
    usedCoreNum = tiling->usedCoreNum;
    epsilon = tiling->epsilon;
    avgFactor = tiling->avgFactor;
    colFlodFactor = tiling->colFlodFactor;
    firstVcaddNumCeilAlign = tiling->firstVcaddNumCeilAlign;
    rowFactor = tiling->rowFactor;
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

    // mxscale GM 每行容量 = nMxBlockAligned 字节（匹配 infershape [..., ceil(n/2), 2]）
    uint64_t scaleOffset = static_cast<uint64_t>(blockIdx) * blockFactor * nMxBlockAligned;
    mxScaleGm.SetGlobalBuffer((__gm__ uint8_t*)mxscale + scaleOffset, rowWork * nMxBlockAligned);

    // Buffer sizes (batched by mUbFactor rows per Process iteration)
    quantRowFp32Aligned = nMxBlockAligned * MX_BLOCK_SIZE;  // 2-block aligned, even count
    uint64_t curMMax = mUbFactor;

    // Workspace: per-block scratch to hold one UB batch worth of ComputeY output
    // (curMMax * headNum * headDimAligned DX elements) for the compact round-trip.
    uint64_t wsElemsPerBlock = curMMax * headNum * headDimAligned;
    uint64_t wsPerBlockBytes = wsElemsPerBlock * sizeof(DX);
    wsPerBlockBytes = (wsPerBlockBytes + BLOCK_SIZE_BYTES - 1) / BLOCK_SIZE_BYTES * BLOCK_SIZE_BYTES;
    uint64_t wsOffset = static_cast<uint64_t>(blockIdx) * wsPerBlockBytes;
    workspaceGm.SetGlobalBuffer((__gm__ DX*)(workspace + wsOffset), wsElemsPerBlock);

    // inQueueX: raw x input for curMMax rows, per-head-aligned stride for unalign case.
    uint64_t xBufElemsPerRow = (headDim == headDimAligned) ? quantRowLen : (headNum * headDimAligned);
    uint64_t xBufSize = curMMax * xBufElemsPerRow * sizeof(DX);
    xBufSize = (xBufSize + BLOCK_SIZE_BYTES - 1) / BLOCK_SIZE_BYTES * BLOCK_SIZE_BYTES;

    // normOutBuf: DX-typed. Must fit BOTH layouts:
    //   (1) ComputeY output: curMMax * headNum * headDimAligned (contiguous per-head-aligned)
    //   (2) Compact quant input: curMMax * quantRowFp32Aligned (per-row stride = quantRowFp32Aligned)
    // Take max, plus VL_FP32 slack for StoreTensorForDtypeTOut's full-lane addressing reach.
    uint64_t nloopsMax = (headDim + VL_FP32 - 1) / VL_FP32;
    uint64_t computeYReach = curMMax * headNum * headDimAligned;
    if (headDim != headDimAligned) {
        // last store reaches (curMMax*headNum - 1) * headDimAligned + nloopsMax * VL_FP32
        uint64_t reach = (curMMax * headNum - 1) * headDimAligned + nloopsMax * VL_FP32;
        if (reach > computeYReach) computeYReach = reach;
    }
    uint64_t compactReach = curMMax * quantRowFp32Aligned;
    uint64_t normOutElems = (computeYReach > compactReach) ? computeYReach : compactReach;
    uint64_t normOutBufSize = normOutElems * sizeof(DX);
    normOutBufSize = (normOutBufSize + BLOCK_SIZE_BYTES - 1) / BLOCK_SIZE_BYTES * BLOCK_SIZE_BYTES;

    // xTmpBuf: per sub-row binary-fold partial sums for RCommon path, batched.
    uint64_t xTmpBufSize = curMMax * headNum * firstVcaddNumCeilAlign * sizeof(float);
    xTmpBufSize = (xTmpBufSize + BLOCK_SIZE_BYTES - 1) / BLOCK_SIZE_BYTES * BLOCK_SIZE_BYTES;
    if (xTmpBufSize == 0) xTmpBufSize = BLOCK_SIZE_BYTES;

    uint64_t gammaBufSize = headDimAligned * sizeof(DG);
    gammaBufSize = (gammaBufSize + BLOCK_SIZE_BYTES - 1) / BLOCK_SIZE_BYTES * BLOCK_SIZE_BYTES;

    // yBuf holds curMMax * quantRowLen bytes of packed FP8 (int8) output
    uint64_t yBufElems = curMMax * yBytesPerRow;
    uint64_t yBufSize = (yBufElems > curMMax * quantRowFp32Aligned)
                         ? yBufElems : (curMMax * quantRowFp32Aligned);
    yBufSize = (yBufSize + BLOCK_SIZE_BYTES - 1) / BLOCK_SIZE_BYTES * BLOCK_SIZE_BYTES;

    uint64_t scaleBufSize = curMMax * nMxBlockAligned * sizeof(uint16_t);
    scaleBufSize = (scaleBufSize + BLOCK_SIZE_BYTES - 1) / BLOCK_SIZE_BYTES * BLOCK_SIZE_BYTES;

    // workLocalBuf: holds curMMax * headNum fp32 slots for sum/rstd (one per head).
    // Keep at least ONCE_VEC_SIZE*UNROLL_2*4 so the rstd vector ops have enough slack.
    uint64_t workElems = curMMax * headNum;
    uint64_t workBufSize = workElems * sizeof(float);
    if (workBufSize < ONCE_VEC_SIZE * UNROLL_2 * sizeof(float)) {
        workBufSize = ONCE_VEC_SIZE * UNROLL_2 * sizeof(float);
    }
    workBufSize = (workBufSize + BLOCK_SIZE_BYTES - 1) / BLOCK_SIZE_BYTES * BLOCK_SIZE_BYTES;

    // maxExp / invScale buffers for quant phase, batched.
    uint64_t maxExpBufSize = (curMMax * nMxBlockAligned * sizeof(uint16_t) + BLOCK_SIZE_BYTES - 1)
                              / BLOCK_SIZE_BYTES * BLOCK_SIZE_BYTES;
    uint64_t invScaleBufSize = maxExpBufSize;

    // InitBuffer order (POSTMORTEM Bug #1): large TBufs BEFORE small TQues.
    pipe.InitBuffer(inQueueX,     DB_NUM, xBufSize);
    pipe.InitBuffer(inQueueGamma, 1,      gammaBufSize);
    pipe.InitBuffer(outQueueY,    DB_NUM, yBufSize);
    pipe.InitBuffer(normOutBuf,   normOutBufSize);
    pipe.InitBuffer(workLocalBuf, workBufSize);
    pipe.InitBuffer(xTmpBuf,      xTmpBufSize);
    // small TQues last
    pipe.InitBuffer(outQueueScale, DB_NUM, scaleBufSize);
    pipe.InitBuffer(maxExpBuf,     maxExpBufSize);
    pipe.InitBuffer(invScaleBuf,   invScaleBufSize);

    if (hasSmoothScale) {
        // smooth_scale is broadcast across all rows, so size for ONE row (not batched).
        uint64_t smoothElems = (headDim == headDimAligned)
            ? quantRowLen
            : (headNum * headDimAligned);
        uint64_t smoothBufSize = smoothElems * sizeof(DX);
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
    if (headDim == headDimAligned) {
        // Aligned: single tight-packed block
        uint32_t totalBytes = static_cast<uint32_t>(quantRowLen * sizeof(DX));
        uint32_t alignedBytes = (totalBytes + BLOCK_SIZE_BYTES - 1) / BLOCK_SIZE_BYTES * BLOCK_SIZE_BYTES;
        DataCopyExtParams extParams{1, alignedBytes, 0, 0, 0};
        DataCopyPadExtParams<DX> padParams{false, 0, 0, static_cast<DX>(0)};
        DataCopyPad(smoothLocal, smoothScaleGm, extParams, padParams);
    } else {
        // Unalign: load with per-head-aligned stride (headDimAligned) so that in-UB offset
        // i * headDimAligned reads head i's first element — matching ComputeY's yStride=numColAlign.
        uint32_t rowBytes = static_cast<uint32_t>(headDim * sizeof(DX));
        uint32_t padElems = static_cast<uint32_t>(headDimAligned - headDim);
        DataCopyExtParams extParams{
            static_cast<uint16_t>(headNum), rowBytes, 0, 0, 0};
        DataCopyPadExtParams<DX> padParams{true, 0, static_cast<uint8_t>(padElems), static_cast<DX>(0)};
        DataCopyPad(smoothLocal, smoothScaleGm, extParams, padParams);
    }
    inQueueSmooth.EnQue(smoothLocal);
}

// ======================== CopyInX ========================
// Load curM quant-rows into inQueueX. UB layout:
//   align path  : [row0_tight | row1_tight | ...], each row = quantRowLen elements
//   unalign path: per-head stride = headDimAligned; row stride = headNum*headDimAligned.
//                 Produced by a single DataCopyPad with blockCount = curM*headNum.
template <typename DX, typename DG, typename DY>
__aicore__ inline void KernelRmsNormSDynamicMxQuant<DX, DG, DY>::CopyInX(
    uint64_t batchOffset, int64_t curM)
{
    LocalTensor<DX> xLocal = inQueueX.AllocTensor<DX>();
    if (headDim == headDimAligned) {
        uint32_t totalBytes = static_cast<uint32_t>(curM * quantRowLen * sizeof(DX));
        uint32_t alignedBytes = (totalBytes + BLOCK_SIZE_BYTES - 1) / BLOCK_SIZE_BYTES * BLOCK_SIZE_BYTES;
        DataCopyExtParams extParams{1, alignedBytes, 0, 0, 0};
        DataCopyPadExtParams<DX> padParams{false, 0, 0, static_cast<DX>(0)};
        DataCopyPad(xLocal, xGm[batchOffset], extParams, padParams);
    } else {
        uint32_t rowBytes = static_cast<uint32_t>(headDim * sizeof(DX));
        uint32_t padElems = static_cast<uint32_t>(headDimAligned - headDim);
        DataCopyExtParams extParams{
            static_cast<uint16_t>(curM * headNum), rowBytes, 0, 0, 0};
        DataCopyPadExtParams<DX> padParams{true, 0, static_cast<uint8_t>(padElems), static_cast<DX>(0)};
        DataCopyPad(xLocal, xGm[batchOffset], extParams, padParams);
    }
    inQueueX.EnQue(xLocal);
}

// ======================== CopyOutY ========================
// Writes curM rows of packed FP8 output. In UB, each row spans quantRowFp32Aligned
// bytes (MxQuantize output stride). On GM each row is tight at quantRowLen bytes.
// Because quantRowLen may be non-32B-aligned (unalign case), we cannot express the
// per-row gap via a block-stride; instead loop curM times with single-row DataCopyPad.
template <typename DX, typename DG, typename DY>
__aicore__ inline void KernelRmsNormSDynamicMxQuant<DX, DG, DY>::CopyOutY(
    uint64_t batchOffset, int64_t curM)
{
    LocalTensor<uint8_t> yLocal = outQueueY.DeQue<uint8_t>();
    uint32_t rowBytes = static_cast<uint32_t>(quantRowLen);
    uint64_t ubRowStride = quantRowFp32Aligned;  // uint8 element stride in UB between rows
    for (int64_t m = 0; m < curM; m++) {
        DataCopyExtParams extParams{1, rowBytes, 0, 0, 0};
        DataCopyPad(
            yGm[batchOffset + m * rowBytes],
            yLocal[m * ubRowStride],
            extParams);
    }
    outQueueY.FreeTensor(yLocal);
}

// ======================== CopyOutMxScale ========================
// UB scaleLocal: curM rows tight-packed, each row = nMxBlockAligned bytes.
//                由 ComputeScale* 用 StoreAlign + POST_MODE_UPDATE 顺序写入。
// GM mxscale:    每行容量 = nMxBlockAligned 字节（匹配 infershape [..., ceil(n/2), 2]）。
// 由于 UB 和 GM 的行布局完全一致（都是 nMxBlockAligned 字节 per row，无 gap），
// 使用单次 DMA 平铺 curM * nMxBlockAligned 字节即可。这样避免 per-m 索引进 UB 触发
// 非 32B 对齐的 VEC 访问异常。
template <typename DX, typename DG, typename DY>
__aicore__ inline void KernelRmsNormSDynamicMxQuant<DX, DG, DY>::CopyOutMxScale(
    uint64_t batchOffset, int64_t curM)
{
    LocalTensor<uint8_t> scaleLocal = outQueueScale.DeQue<uint8_t>();
    uint32_t totalBytes = static_cast<uint32_t>(curM * nMxBlockAligned);
    DataCopyExtParams extParams{1, totalBytes, 0, 0, 0};
    DataCopyPad<uint8_t, PaddingMode::Compact>(
        mxScaleGm[batchOffset],
        scaleLocal,
        extParams);
    outQueueScale.FreeTensor(scaleLocal);
}

// ======================== ComputeNorm (dispatcher) ========================
// Phase 1: square-reduce → rstd → ComputeY → workspace compact + tail pad.
// Handles curM rows at once: treats them as curM*headNum independent heads in ComputeY.
template <typename DX, typename DG, typename DY>
__aicore__ inline void KernelRmsNormSDynamicMxQuant<DX, DG, DY>::ComputeNorm(int64_t curM)
{
    LocalTensor<DX>    xLocal       = inQueueX.DeQue<DX>();
    LocalTensor<DX>    normOutLocal = normOutBuf.Get<DX>();
    LocalTensor<float> xTmpLocal    = xTmpBuf.Get<float>();
    LocalTensor<float> workLocal    = workLocalBuf.Get<float>();

    __local_mem__ DX*    xLocalAddr       = (__local_mem__ DX*)xLocal.GetPhyAddr();
    __local_mem__ DX*    normOutLocalAddr = (__local_mem__ DX*)normOutLocal.GetPhyAddr();
    __local_mem__ float* xTmpLocalUbAddr  = (__local_mem__ float*)xTmpLocal.GetPhyAddr();
    __local_mem__ float* workLocalUbAddr  = (__local_mem__ float*)workLocal.GetPhyAddr();

    int64_t numCol      = static_cast<int64_t>(headDim);
    int64_t numColAlign = static_cast<int64_t>(
        (headDim == headDimAligned) ? headDim : headDimAligned);
    // Treat curM rows as (curM * headNum) independent "heads" for both the square-sum
    // and ComputeY kernels. In UB, each head is at offset `i * numColAlign`, which
    // exactly matches the layout produced by CopyInX (unalign) or CopyInX (align,
    // where headDimAligned == headDim so numColAlign == headDim).
    int64_t curUbFactor = static_cast<int64_t>(curM * headNum);

    // Phase 1: sum(x²) across last axis → workLocalUbAddr[0..curM*headNum-1]
    ComputeSquareReduceSum(
        xLocalAddr, xTmpLocalUbAddr, workLocalUbAddr,
        curUbFactor, numCol, numColAlign, static_cast<int64_t>(colFlodFactor));

    // Phase 2: sum → rstd (in-place overwrite)
    ComputeRstd<VL_FP32>(workLocalUbAddr, workLocalUbAddr, curUbFactor, epsilon, avgFactor);

    // Phase 3: ComputeY → normOutLocal (DX).
    // Output layout: per-head stride = numColAlign (headDimAligned in unalign, headDim in align).
    // Heads are laid out contiguously: head i at offset i*numColAlign for i in [0, curM*headNum).
    // Rows are therefore back-to-back with per-head pad (unalign) or tight (align) — no
    // row-to-row gap. Phase 4 re-lays into per-row quantRowFp32Aligned stride via workspace.
    int64_t yOutputStride = numColAlign;
    if (hasSmoothScale && smoothAddr != nullptr) {
        ComputeY<true>(xLocalAddr, gammaAddr, smoothAddr, workLocalUbAddr,
                       normOutLocalAddr, curUbFactor, numCol, numColAlign, yOutputStride);
    } else {
        ComputeY<false>(xLocalAddr, gammaAddr, smoothAddr, workLocalUbAddr,
                        normOutLocalAddr, curUbFactor, numCol, numColAlign, yOutputStride);
    }

    inQueueX.FreeTensor(xLocal);

    // Phase 4: transform from [curM * headNum * headDimAligned] (per-head-padded, no
    // per-row gap) into [curM * quantRowFp32Aligned] (per-row stride with tail zeros).
    // This is a pure DMA + vector operation — NO scalar SetValue/GetValue.
    CompactAndTailPad(normOutLocal, curM);
}

// ======================== CompactAndTailPad ========================
// Transforms normOutLocal layout from ComputeY output to MxQuantize input:
//   IN:  [head0_padded | head1_padded | ... | head_{curM*headNum-1}_padded]
//        where each "head_padded" spans headDimAligned elements (last (hdA-hd) are pad).
//   OUT: row_m spans [m*quantRowFp32Aligned, (m+1)*quantRowFp32Aligned) with
//        real data in [m*qrFp32Aligned, m*qrFp32Aligned + quantRowLen) and zeros after.
//
// Path A (headDim == headDimAligned): skip workspace round-trip; ComputeY already
//   produced tight-packed rows back-to-back. We only need to expand per-row stride
//   if quantRowFp32Aligned > quantRowLen. This is the common test case where
//   nMxBlock is even (nMxBlockAligned == nMxBlock), in which case qrFp32Aligned ==
//   quantRowLen exactly and there is nothing to do.
//
// Path B (headDim != headDimAligned, or align case with per-row gap): use workspace
//   round-trip — Step 1 UB→WS (one big DMA), Step 2 WS→UB (curM DataCopyPads with
//   srcStride dropping per-head pad), Step 3 tail-zero Duplicate per row.
template <typename DX, typename DG, typename DY>
__aicore__ inline void KernelRmsNormSDynamicMxQuant<DX, DG, DY>::CompactAndTailPad(
    LocalTensor<DX>& normOutLocal, int64_t curM)
{
    uint64_t perHeadStride = headDimAligned;        // per-head stride in ComputeY output
    uint64_t srcRowElems   = headNum * perHeadStride;  // bytes-per-row before compaction
    uint64_t perRowElems   = quantRowFp32Aligned;   // target per-row stride in UB

    bool alignedAndTight = (headDim == headDimAligned) && (perRowElems == quantRowLen);

    if (alignedAndTight) {
        // Already tight-packed, no per-row gap, and quantRowFp32Aligned matches quantRowLen.
        // Nothing to do — MxQuantize can read directly. No tail pad needed.
        return;
    }

    // Approach follows rms_norm_dynamic_mx_quant::DeletePadData: use
    // MicroAPI::DataCopyUnAlign to compact per-head-padded UB data into a
    // tight per-row UB layout. This is a pure UB→UB vector op; no workspace
    // round-trip needed.
    //
    // Source layout (normOutLocal): curM * headNum * headDimAligned DX elements
    // Dest layout (normOutLocal in-place starting from row m's tight slot):
    //   curM rows, each row = quantRowLen real DX elems followed by zero tail.
    //
    // In-place is safe because for any row m, the tight destination region
    // [m*perRowElems, m*perRowElems + quantRowLen) is always <= the source
    // region [m*srcRowElems, m*srcRowElems + curM*srcRowElems) when processed
    // in increasing m order — BUT per-head, dst may overlap src for later
    // heads of the same row. To keep it simple, use xTmpBuf (already sized
    // per row) as the tight destination, then copy back.
    //
    // Simpler: call DeletePadData per-row with per-head blockCount inside —
    // this is what reference does. Pre-zero the target region for tails.

    // Reuse xTmpBuf as the scratch compact buffer. xTmpBuf is curM * headNum *
    // firstVcaddNumCeilAlign floats which is larger than curM * perRowElems * DX
    // for typical cases (firstVcaddNumCeilAlign is VL-aligned ≥ 8).
    LocalTensor<float> xTmpLocal = xTmpBuf.Get<float>();
    LocalTensor<DX>    compactLocal = xTmpLocal.template ReinterpretCast<DX>();

    // Pre-zero compactLocal[0 .. curM*perRowElems) so tails stay zero.
    {
        uint32_t zeroCount = static_cast<uint32_t>(curM * perRowElems);
        if constexpr (IsSameType<DX, float>::value) {
            Duplicate(compactLocal, 0.0f, zeroCount);
        } else {
            auto u16View = compactLocal.template ReinterpretCast<uint16_t>();
            Duplicate(u16View, static_cast<uint16_t>(0), zeroCount);
        }
        PipeBarrier<PIPE_V>();
    }

    // Compact each row: copy headNum heads from padded stride to tight stride.
    // Byte-level copy via DataCopyUnAlign (inside DeletePadData helper).
    __ubuf__ int8_t* srcAddr =
        reinterpret_cast<__ubuf__ int8_t*>(normOutLocal.GetPhyAddr());
    __ubuf__ int8_t* dstAddr =
        reinterpret_cast<__ubuf__ int8_t*>(compactLocal.GetPhyAddr());
    uint32_t headDimBytes      = static_cast<uint32_t>(headDim * sizeof(DX));
    uint32_t headDimAlignedBytes = static_cast<uint32_t>(headDimAligned * sizeof(DX));
    uint32_t perRowElemBytes   = static_cast<uint32_t>(perRowElems * sizeof(DX));
    uint32_t srcRowBytes       = static_cast<uint32_t>(srcRowElems * sizeof(DX));

    for (int64_t m = 0; m < curM; m++) {
        DeletePadDataBytes(
            dstAddr + m * perRowElemBytes,
            srcAddr + m * srcRowBytes,
            static_cast<uint16_t>(headNum),
            headDimBytes,
            headDimAlignedBytes);
    }
    PipeBarrier<PIPE_V>();

    // Copy the compacted data back into normOutLocal[0..curM*perRowElems)
    // so downstream MxQuantize can read from normOutLocal as before.
    {
        uint32_t copyCount = static_cast<uint32_t>(curM * perRowElems);
        if constexpr (IsSameType<DX, float>::value) {
            DataCopy(normOutLocal, compactLocal, copyCount);
        } else {
            auto srcU16 = compactLocal.template ReinterpretCast<uint16_t>();
            auto dstU16 = normOutLocal.template ReinterpretCast<uint16_t>();
            DataCopy(dstU16, srcU16, copyCount);
        }
        PipeBarrier<PIPE_V>();
    }
}

// ======================== ComputeSquareReduceSum (dispatcher) ========================
template <typename DX, typename DG, typename DY>
__aicore__ inline void KernelRmsNormSDynamicMxQuant<DX, DG, DY>::ComputeSquareReduceSum(
    __local_mem__ DX* xLocalAddr,
    __local_mem__ float* xTmpLocalUbAddr,
    __local_mem__ float* xReduceTmpLocalUbAddr,
    int64_t curUbFactor, int64_t numCol, int64_t numColAlign, int64_t colFlodFactorArg)
{
    if (numColAlign <= static_cast<int64_t>(VL_FP32)) {
        CalculateSquareReduceSumRLessThanVL(
            xLocalAddr, xReduceTmpLocalUbAddr, curUbFactor, numCol, numColAlign);
    } else if (numColAlign <= static_cast<int64_t>(2 * VL_FP32)) {
        CalculateSquareReduceSumRLessThanTwoVL(
            xLocalAddr, xReduceTmpLocalUbAddr, curUbFactor, numCol, numColAlign);
    } else if (numColAlign <= static_cast<int64_t>(VL_FP32 * VL_FP32 * NUM_TWO)) {
        CalculateSquareReduceSumRCommon<NUM_ONE>(
            xLocalAddr, xTmpLocalUbAddr, xReduceTmpLocalUbAddr,
            curUbFactor, numCol, numColAlign, colFlodFactorArg);
    } else {
        CalculateSquareReduceSumRCommon<NUM_TWO>(
            xLocalAddr, xTmpLocalUbAddr, xReduceTmpLocalUbAddr,
            curUbFactor, numCol, numColAlign, colFlodFactorArg);
    }
}

// ======================== CalculateSquareReduceSumRLessThanVL ========================
// Verbatim from rms_norm_quant_v2_regbase_full_load.h, dtype replaced with DX.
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
        RegTensor<float> xReg;
        RegTensor<float> squareReg;
        RegTensor<float> sumReg;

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

// ======================== CalculateSquareReduceSumRLessThanTwoVL ========================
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
        RegTensor<float> xReg;
        RegTensor<float> xTailReg;
        RegTensor<float> squareReg;
        RegTensor<float> squareTailReg;
        RegTensor<float> addReg;
        RegTensor<float> sumReg;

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

// ======================== CalculateSquareReduceSumRCommon ========================
// Verbatim from rms_norm_quant_v2_regbase_full_load.h.
template <typename DX, typename DG, typename DY>
template <int32_t LAST_LOOP_NUMS>
__aicore__ inline void KernelRmsNormSDynamicMxQuant<DX, DG, DY>::CalculateSquareReduceSumRCommon(
    __local_mem__ DX* xLocalAddr,
    __local_mem__ float* xTmpLocalUbAddr,
    __local_mem__ float* xReduceTmpLocalUbAddr,
    int64_t curUbFactor, int64_t numCol, int64_t numColAlign, int64_t colFlodFactorArg)
{
    uint32_t colNum      = static_cast<uint32_t>(numCol);
    uint32_t colNumAlign = static_cast<uint32_t>(numColAlign);
    uint32_t colFlodNum  = static_cast<uint32_t>(colFlodFactorArg);
    uint16_t curAloops   = static_cast<uint16_t>(curUbFactor);

    // first flod
    uint32_t firstFlodTial = static_cast<uint32_t>(colNum - colFlodFactorArg);
    uint16_t firstFlodAddLoops = static_cast<uint16_t>((firstFlodTial + VL_FP32 - 1) / VL_FP32);
    uint16_t firstFlodWithOutAddLoops =
        static_cast<uint16_t>((colFlodFactorArg + VL_FP32 - 1) / VL_FP32) - firstFlodAddLoops;

    // first vcadd
    uint32_t firstVcaddNum = static_cast<uint32_t>((colFlodFactorArg + VL_FP32 - 1) / VL_FP32);
    uint32_t firstVcaddNumCeilAlignLocal =
        static_cast<uint32_t>((firstVcaddNum + BLK_B32 - 1) / BLK_B32 * BLK_B32);

    __VEC_SCOPE__
    {
        RegTensor<float> xReg1;
        RegTensor<float> xReg2;
        RegTensor<float> squareReg1;
        RegTensor<float> squareReg2;
        RegTensor<float> addReg;
        RegTensor<float> sumReg;

        RegTensor<float> xReg3;
        RegTensor<float> squareReg3;
        RegTensor<float> sumReg3;

        MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
        MaskReg pregOne  = CreateMask<float, MaskPattern::VL1>();
        MaskReg pregLoop;

        for (uint16_t i = 0; i < curAloops; i++) {
            uint32_t sregfirstFlodTial = firstFlodTial;
            for (uint16_t j = 0; j < firstFlodAddLoops; j++) {
                pregLoop = UpdateMask<float>(sregfirstFlodTial);
                LoadTensorForDtypeTIn(xLocalAddr, xReg1, pregFull, (i * colNumAlign + j * VL_FP32));
                Mul(squareReg1, xReg1, xReg1, pregFull);
                LoadTensorForDtypeTIn(xLocalAddr + colFlodNum, xReg2, pregFull, (i * colNumAlign + j * VL_FP32));
                Mul(squareReg2, xReg2, xReg2, pregLoop);
                Add(addReg, squareReg1, squareReg2, pregFull);
                ReduceSum(sumReg, addReg, pregFull);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                    xTmpLocalUbAddr + static_cast<uint32_t>(i * firstVcaddNumCeilAlignLocal + j),
                    sumReg, pregOne);
            }
            for (uint16_t j = 0; j < static_cast<uint16_t>(firstFlodWithOutAddLoops); j++) {
                LoadTensorForDtypeTIn(xLocalAddr + firstFlodAddLoops * VL_FP32, xReg3, pregFull,
                                      (i * colNumAlign + j * VL_FP32));
                Mul(squareReg3, xReg3, xReg3, pregFull);
                ReduceSum(sumReg3, squareReg3, pregFull);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                    xTmpLocalUbAddr + static_cast<uint32_t>(
                        i * firstVcaddNumCeilAlignLocal + firstFlodAddLoops + j),
                    sumReg3, pregOne);
            }
        }

        // if need a add to last repeat
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        if constexpr (LAST_LOOP_NUMS == 1) {
            uint32_t sregSecondReduce = firstVcaddNum;
            MaskReg pregLast = UpdateMask<float>(sregSecondReduce);
            for (uint16_t i = 0; i < curAloops; i++) {
                DataCopy(xReg1, xTmpLocalUbAddr + static_cast<uint32_t>(i * firstVcaddNumCeilAlignLocal));
                ReduceSum(sumReg, xReg1, pregLast);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                    xReduceTmpLocalUbAddr + i, sumReg, pregOne);
            }
        } else if constexpr (LAST_LOOP_NUMS == 2) {
            uint32_t sregSecondReduce = firstVcaddNum - VL_FP32;
            MaskReg pregLast = UpdateMask<float>(sregSecondReduce);
            RegTensor<float> shiftLeft;
            for (uint16_t i = 0; i < curAloops; i++) {
                DataCopy(xReg1, xTmpLocalUbAddr + static_cast<uint32_t>(i * firstVcaddNumCeilAlignLocal));
                DataCopy(xReg2, xTmpLocalUbAddr + static_cast<uint32_t>(i * firstVcaddNumCeilAlignLocal + VL_FP32));
                ShiftLefts((RegTensor<uint32_t> &)shiftLeft, (RegTensor<uint32_t> &)xReg2,
                           static_cast<int16_t>(0), pregLast);
                Add(addReg, xReg1, shiftLeft, pregFull);
                ReduceSum(sumReg, addReg, pregFull);
                DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                    xReduceTmpLocalUbAddr + i, sumReg, pregOne);
            }
        }
    }
}

// ======================== ComputeY ========================
// Aligned with rms_norm_golden_torino: no intermediate cast roundtrip.
// y = x * rstd * gamma (*smooth), fp32 throughout; single cast to DX on store.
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
        RegTensor<float> xReg;
        RegTensor<float> rstdReg;
        RegTensor<float> gammaReg;
        RegTensor<float> smoothReg;
        RegTensor<float> yReg;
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
                Mul(yReg, xReg, rstdReg, pregMask);
                LoadTensorForDtypeTIn<DG>(gammaLocalUbAddr, gammaReg, pregMask, gammaElemOffset);
                Mul(yReg, yReg, gammaReg, pregMask);
                if constexpr (HasSmooth) {
                    LoadTensorForDtypeTIn<DX>(smoothLocalUbAddr, smoothReg, pregMask, yElemOffset);
                    Mul(yReg, yReg, smoothReg, pregMask);
                }
                StoreTensorForDtypeTOut<DX>(yLocalUbAddr, yReg, pregMask, yElemOffset);
            }
        }
    }
}

// ======================== PrepareQuantInputTailPad ========================
// Deprecated: tail zeros are now produced by full-buffer Duplicate inside
// CompactAndTailPad (Step 2, before restoring real data from workspace).
// Kept for ABI compatibility — body is intentionally empty.
template <typename DX, typename DG, typename DY>
__aicore__ inline void KernelRmsNormSDynamicMxQuant<DX, DG, DY>::PrepareQuantInputTailPad(
    LocalTensor<DX>& /*normOutLocal*/, int64_t /*curM*/)
{
}

// ======================== ComputeMaxExpOCP ========================
// Reference: dynamic_mx_quant_tail_axis_fp8.h::ComputeMaxExpOCP
// Extract bf16 exponent per MX block, find max via ReduceMaxWithDataBlock.
template <typename DX, typename DG, typename DY>
__aicore__ inline void KernelRmsNormSDynamicMxQuant<DX, DG, DY>::ComputeMaxExpOCP(
    __local_mem__ DX* srcAddr, __local_mem__ uint16_t* maxExpAddr,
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
    __local_mem__ uint16_t* maxExpAddr, __local_mem__ uint16_t* mxScaleLocalAddr,
    __local_mem__ uint16_t* halfScaleLocalAddr,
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

            StoreAlign<uint16_t, PostLiteral::POST_MODE_UPDATE, StoreDist::DIST_PACK_B16>(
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
    __local_mem__ DX* srcAddr, __local_mem__ uint16_t* maxExpAddr,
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
    __local_mem__ uint16_t* maxExpAddr, __local_mem__ uint16_t* mxScaleLocalAddr,
    __local_mem__ uint16_t* halfScaleLocalAddr,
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

            StoreAlign<uint16_t, PostLiteral::POST_MODE_UPDATE, StoreDist::DIST_PACK_B16>(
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
    __local_mem__ DX* srcAddr, __local_mem__ uint16_t* halfScaleLocalAddr,
    __local_mem__ int8_t* outLocalAddr,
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

            StoreAlign<int8_t, PostLiteral::POST_MODE_UPDATE, StoreDist::DIST_NORM_B8>(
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
__aicore__ inline void KernelRmsNormSDynamicMxQuant<DX, DG, DY>::MxQuantize(
    LocalTensor<DX>& normOutLocal, int64_t curM)
{
    LocalTensor<uint16_t> maxExpLocal = maxExpBuf.Get<uint16_t>();
    LocalTensor<uint16_t> invScaleLocal = invScaleBuf.Get<uint16_t>();

    __local_mem__ DX*       srcAddr       = (__local_mem__ DX*)normOutLocal.GetPhyAddr();
    __local_mem__ uint16_t* maxExpAddr    = (__local_mem__ uint16_t*)maxExpLocal.GetPhyAddr();
    __local_mem__ uint16_t* halfScaleLocalAddr = (__local_mem__ uint16_t*)invScaleLocal.GetPhyAddr();

    LocalTensor<uint16_t> mxScaleLocal = outQueueScale.AllocTensor<uint16_t>();
    __local_mem__ uint16_t* mxScaleLocalAddr = (__local_mem__ uint16_t*)mxScaleLocal.GetPhyAddr();

    LocalTensor<int8_t> outLocal = outQueueY.AllocTensor<int8_t>();
    __local_mem__ int8_t* outLocalAddr = (__local_mem__ int8_t*)outLocal.GetPhyAddr();

    // curM rows, each with nMxBlockAligned blocks of 32 elements.
    uint32_t totalScaleInUB = static_cast<uint32_t>(curM * nMxBlockAligned);
    uint32_t totalCountInUB = totalScaleInUB * MX_BLOCK_SIZE;

    uint16_t loopNum = (totalCountInUB + vlForHalfNumber * DIGIT_TWO - 1) / (vlForHalfNumber * DIGIT_TWO);
    uint16_t loopNumScale = (totalScaleInUB + vlForHalfNumber - 1) / vlForHalfNumber;
    uint32_t vlForFloat32Number = Ops::Base::GetVRegSize() / sizeof(float);
    uint16_t loopNumScale4NV = (totalScaleInUB + vlForFloat32Number - 1) / vlForFloat32Number;

    if (scaleAlg == 0) {
        ComputeMaxExpOCP(srcAddr, maxExpAddr, totalCountInUB, loopNum);
        ComputeScaleOCP(maxExpAddr, mxScaleLocalAddr, halfScaleLocalAddr, totalScaleInUB, loopNumScale);
    } else {
        ComputeMaxExpcuBLAS(srcAddr, maxExpAddr, totalCountInUB, loopNum);
        ComputeScalecuBLAS(maxExpAddr, mxScaleLocalAddr, halfScaleLocalAddr, totalScaleInUB, loopNumScale4NV);
    }
    ComputeData<RoundMode::CAST_TRUNC, RoundMode::CAST_RINT>(
        srcAddr, halfScaleLocalAddr, outLocalAddr, totalCountInUB, loopNum);

    outQueueY.EnQue(outLocal);
    outQueueScale.EnQue(mxScaleLocal);
    // Note: normOutBuf is a TBuf (no EnQue/DeQue/Free needed).
    // inQueueX was already freed in ComputeNorm().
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
    gammaAddr = (__local_mem__ DG*)gammaLocal.GetPhyAddr();

    // Load smooth_scale once if present (via queue with EnQue/DeQue)
    CopyInSmoothScale();
    LocalTensor<DX> smoothLocal;
    if (hasSmoothScale) {
        smoothLocal = inQueueSmooth.DeQue<DX>();
        smoothAddr = (__local_mem__ DX*)smoothLocal.GetPhyAddr();
    } else {
        smoothAddr = nullptr;
    }

    uint64_t yBytesPerRow = quantRowLen;

    // Batched Process: each iteration handles curM quant-rows at once.
    int64_t rowsLeft = static_cast<int64_t>(rowWork);
    int64_t mLoop = (rowsLeft + static_cast<int64_t>(mUbFactor) - 1)
                    / static_cast<int64_t>(mUbFactor);
    for (int64_t i = 0; i < mLoop; i++) {
        int64_t curM = (i == mLoop - 1)
                        ? (rowsLeft - i * static_cast<int64_t>(mUbFactor))
                        : static_cast<int64_t>(mUbFactor);
        uint64_t xOffset     = static_cast<uint64_t>(i) * mUbFactor * quantRowLen;
        uint64_t yOffset     = static_cast<uint64_t>(i) * mUbFactor * yBytesPerRow;
        uint64_t scaleOffset = static_cast<uint64_t>(i) * mUbFactor * nMxBlockAligned;
        CopyInX(xOffset, curM);
        ComputeNorm(curM);                                    // writes normOutBuf
        LocalTensor<DX> normOutLocal = normOutBuf.Get<DX>();
        MxQuantize(normOutLocal, curM);                       // reads normOutBuf
        CopyOutY(yOffset, curM);
        CopyOutMxScale(scaleOffset, curM);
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
