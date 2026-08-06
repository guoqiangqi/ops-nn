/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it
 * under the terms of the CANN Open Software License Agreement Version 2.0.
 */

/*!
 * \file pool_data_copy_common.h
 * \brief Common GM↔UB data copy helpers for all pooling operators.
 */

#ifndef POOLING_COMMON_POOL_DATA_COPY_COMMON_H_
#define POOLING_COMMON_POOL_DATA_COPY_COMMON_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "pool_kernel_common.h"

namespace PoolingCommon {

// ============================================================
// CopyInSingleRow — 9 identical copies unified
// All 9 instances were 100% identical (same DataCopyPad, no padding, blockCount=1).
// Member dependencies: inputQue_.AllocTensor / EnQue, xGm_[offset]
// → Passed as parameters: TQue ref + GlobalTensor ref
// ============================================================
template <typename T, typename QueType>
__aicore__ inline void CopyInSingleRow(QueType& inputQue, const GlobalTensor<T>& xGm, int64_t offset, int64_t blockLen)
{
    LocalTensor<T> xLocal = inputQue.template AllocTensor<T>();
    DataCopyPadExtParams<T> padExtParams;
    padExtParams.isPad = false;
    padExtParams.leftPadding = 0;
    padExtParams.rightPadding = 0;
    padExtParams.paddingValue = 0;
    DataCopyExtParams extParams;
    extParams.blockCount = 1;
    extParams.blockLen = blockLen * sizeof(T);
    extParams.srcStride = 0;
    extParams.dstStride = 0;
    DataCopyPad(xLocal, xGm[offset], extParams, padExtParams);
    inputQue.template EnQue(xLocal);
}

// ============================================================
// CopyInMultiRows — unified from 9 distinct patterns
//
// Common parameters across all patterns:
//   offset, blockCount, blockLen, srcStride, channels multiplier
//
// Pattern families:
//   A) NCHW simple: Compact, (wInDim - blockLen) * sizeof(T) srcStride, no channels
//   B) NHWC simple: (wInDim - blockLen) * channels * sizeof(T) srcStride, blockLen * channels * sizeof(T)
//   C) NHWC pad:  same as B + n>1 loopParams
//   D) NCHW pad:  same as A + Compact mode + loopParams
//   E) Sparse:    special splitMode logic
//   F) 3D big:    3D loopParams with D/H/W strides
//   G) 3D small:  splitMode logic with PaddingMode::Compact
//
// We unify A+B+C+D into one template. E/F/G need separate handling
// due to 3D-specific strides and sparse splitMode divergence.
// ============================================================

// Pattern A/C/D: NCHW Compact/Regular (big kernel + NCHW pad)
template <typename T, bool COMPACT, typename QueType>
__aicore__ inline void CopyInMultiRowsNCHW(QueType& inputQue, const GlobalTensor<T>& xGm, int64_t offset,
                                           int64_t blockCount, int64_t blockLen, int64_t wInDim, int64_t dstStride = 0)
{
    LocalTensor<T> xLocal = inputQue.template AllocTensor<T>();
    DataCopyPadExtParams<T> padExtParams;
    padExtParams.isPad = false;
    padExtParams.leftPadding = 0;
    padExtParams.rightPadding = 0;
    padExtParams.paddingValue = 0;
    DataCopyExtParams extParams;
    extParams.blockCount = blockCount;
    extParams.blockLen = blockLen * sizeof(T);
    extParams.srcStride = (wInDim - blockLen) * sizeof(T);
    extParams.dstStride = dstStride;
    if constexpr (COMPACT) {
        DataCopyPad<T, PaddingMode::Compact>(xLocal, xGm[offset], extParams, padExtParams);
    } else {
        DataCopyPad<T>(xLocal, xGm[offset], extParams, padExtParams);
    }
    inputQue.template EnQue(xLocal);
}

// Pattern B/C: NHWC (small + pad), supports channels multiplier + n>1 loop
template <typename T, typename QueType, typename TilingDataType>
__aicore__ inline void CopyInMultiRowsNHWC(QueType& inputQue, const GlobalTensor<T>& xGm, int64_t offset, int64_t n,
                                           int64_t blockCount, int64_t blockLen, uint32_t inColsElms, uint32_t channels,
                                           const TilingDataType* tilingData)
{
    LocalTensor<T> xLocal = inputQue.template AllocTensor<T>();
    DataCopyPadExtParams<T> padExtParams;
    padExtParams.isPad = false;
    padExtParams.leftPadding = 0;
    padExtParams.rightPadding = 0;
    padExtParams.paddingValue = 0;
    uint32_t dstStride = (inColsElms - blockLen * channels) * sizeof(T) / Ops::Base::GetUbBlockSize();
    DataCopyExtParams extParams;
    extParams.blockCount = blockCount;
    extParams.blockLen = blockLen * channels * sizeof(T);
    extParams.srcStride = (tilingData->wInDim - blockLen) * channels * sizeof(T);
    extParams.dstStride = dstStride;
    if (n > 1) {
        LoopModeParams loopParams;
        loopParams.loop2Size = 1;
        loopParams.loop1Size = n;
        loopParams.loop2SrcStride = 0;
        loopParams.loop2DstStride = 0;
        loopParams.loop1SrcStride = tilingData->wInDim * tilingData->hInDim * channels * sizeof(T);
        loopParams.loop1DstStride = blockCount * inColsElms * sizeof(T);
        SetLoopModePara(loopParams, DataCopyMVType::OUT_TO_UB);
        DataCopyPad<T>(xLocal, xGm[offset], extParams, padExtParams);
        ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
    } else {
        DataCopyPad<T>(xLocal, xGm[offset], extParams, padExtParams);
    }
    inputQue.template EnQue(xLocal);
}

// Pattern B simplified: NHWC without n-loop (no pad case)
template <typename T, typename QueType>
__aicore__ inline void CopyInMultiRowsNHWCSimple(QueType& inputQue, const GlobalTensor<T>& xGm, int64_t offset,
                                                 int64_t n, int64_t blockCount, int64_t blockLen, uint32_t inColsElms,
                                                 uint32_t channels, int64_t wInDim, int32_t splitMode)
{
    LocalTensor<T> xLocal = inputQue.template AllocTensor<T>();
    DataCopyPadExtParams<T> padExtParams;
    padExtParams.isPad = false;
    padExtParams.leftPadding = 0;
    padExtParams.rightPadding = 0;
    padExtParams.paddingValue = 0;
    if (splitMode != SPLIT_COLS) {
        DataCopyExtParams extParams;
        extParams.blockCount = 1;
        extParams.blockLen = n * blockCount * blockLen * channels * sizeof(T);
        extParams.srcStride = 0;
        extParams.dstStride = 0;
        DataCopyPad<T>(xLocal, xGm[offset], extParams, padExtParams);
    } else {
        uint32_t dstStride = (inColsElms - blockLen * channels) * sizeof(T) / Ops::Base::GetUbBlockSize();
        DataCopyExtParams extParams;
        extParams.blockCount = blockCount;
        extParams.blockLen = blockLen * channels * sizeof(T);
        extParams.srcStride = (wInDim - blockLen) * channels * sizeof(T);
        extParams.dstStride = dstStride;
        DataCopyPad<T>(xLocal, xGm[offset], extParams, padExtParams);
    }
    inputQue.template EnQue(xLocal);
}

// Pattern D simplified: NCHW without n-loop (no pad case)
template <typename T, typename QueType>
__aicore__ inline void CopyInMultiRowsNCHWSimple(QueType& inputQue, const GlobalTensor<T>& xGm, int64_t offset,
                                                 int64_t n, int64_t blockCount, int64_t blockLen, uint32_t colsInUb,
                                                 int64_t wInDim, int32_t splitMode)
{
    LocalTensor<T> xLocal = inputQue.template AllocTensor<T>();
    DataCopyPadExtParams<T> padExtParams;
    padExtParams.isPad = false;
    padExtParams.leftPadding = 0;
    padExtParams.rightPadding = 0;
    padExtParams.paddingValue = 0;
    if (splitMode != SPLIT_COLS) {
        DataCopyExtParams extParams;
        extParams.blockCount = 1;
        extParams.blockLen = n * blockCount * blockLen * sizeof(T);
        extParams.srcStride = 0;
        extParams.dstStride = 0;
        DataCopyPad<T>(xLocal, xGm[offset], extParams, padExtParams);
    } else {
        uint32_t dstStride = (colsInUb - blockLen) * sizeof(T) / Ops::Base::GetUbBlockSize();
        DataCopyExtParams extParams;
        extParams.blockCount = blockCount;
        extParams.blockLen = blockLen * sizeof(T);
        extParams.srcStride = (wInDim - blockLen) * sizeof(T);
        extParams.dstStride = dstStride;
        DataCopyPad<T>(xLocal, xGm[offset], extParams, padExtParams);
    }
    inputQue.template EnQue(xLocal);
}

// ============================================================
// CopyMaxOut — unified from 5 distinct patterns
// All follow: DeQue → DataCopyPad to GM → FreeTensor
// ============================================================

// Pattern D/NCHW: (offset, n, blockCount, blockLen) — no channels
template <typename T, typename QueType>
__aicore__ inline void CopyMaxOutNCHW(QueType& outputQue, const GlobalTensor<T>& maxGm, int64_t offset, int64_t n,
                                      int64_t blockCount, int64_t blockLen)
{
    LocalTensor<T> maxOutLocal = outputQue.template DeQue<T>();
    DataCopyExtParams extParams;
    extParams.blockCount = 1;
    extParams.blockLen = (n * blockCount * blockLen) * sizeof(T);
    extParams.srcStride = 0;
    extParams.dstStride = 0;
    DataCopyPad<T>(maxGm[offset], maxOutLocal, extParams);
    outputQue.template FreeTensor<T>(maxOutLocal);
}

// Pattern C/NHWC: (offset, n, blockCount, blockLen, channels) — with channels
template <typename T, typename QueType>
__aicore__ inline void CopyMaxOutNHWC(QueType& outputQue, const GlobalTensor<T>& maxGm, int64_t offset, int64_t n,
                                      int64_t blockCount, int64_t blockLen, int64_t channels = 1)
{
    LocalTensor<T> maxOutLocal = outputQue.template DeQue<T>();
    DataCopyExtParams extParams;
    extParams.blockCount = 1;
    extParams.blockLen = (n * blockCount * blockLen * channels) * sizeof(T);
    extParams.srcStride = 0;
    extParams.dstStride = 0;
    DataCopyPad<T>(maxGm[offset], maxOutLocal, extParams);
    outputQue.template FreeTensor<T>(maxOutLocal);
}

// Pattern E: simple (offset, blockLen)
template <typename T, typename QueType>
__aicore__ inline void CopyMaxOutSimple(QueType& outputQue, const GlobalTensor<T>& maxGm, int64_t offset,
                                        int64_t blockLen)
{
    LocalTensor<T> maxOutLocal = outputQue.template DeQue<T>();
    DataCopyExtParams extParams;
    extParams.blockCount = 1;
    extParams.blockLen = blockLen * sizeof(T);
    extParams.srcStride = 0;
    extParams.dstStride = 0;
    DataCopyPad<T>(maxGm[offset], maxOutLocal, extParams);
    outputQue.template FreeTensor<T>(maxOutLocal);
}

// ============================================================
// CopyInMultiChannels — 4 identical copies unified
// ============================================================
template <typename T, typename QueType>
__aicore__ inline void CopyInMultiChannelsCommon(QueType& inputQue, const GlobalTensor<T>& xGm, int64_t offset,
                                                 int64_t n, int64_t rows, int64_t cols, int64_t channels,
                                                 int64_t alignChannels, int64_t winDim, int32_t splitMode)
{
    LocalTensor<T> xLocal = inputQue.template AllocTensor<T>();
    DataCopyPadExtParams<T> padExtParams;
    padExtParams.isPad = false;
    padExtParams.leftPadding = 0;
    padExtParams.rightPadding = 0;
    padExtParams.paddingValue = 0;
    uint32_t dstStride = (alignChannels - channels) * sizeof(T) / Ops::Base::GetUbBlockSize();
    DataCopyExtParams extParams;
    extParams.blockCount = n * rows * cols;
    extParams.blockLen = channels * sizeof(T);
    extParams.srcStride = 0;
    extParams.dstStride = dstStride;
    if (splitMode != SPLIT_COLS) {
        DataCopyPad<T>(xLocal, xGm[offset], extParams, padExtParams);
    } else {
        LoopModeParams loopParams;
        loopParams.loop2Size = 1;
        loopParams.loop1Size = rows;
        loopParams.loop2SrcStride = 0;
        loopParams.loop2DstStride = 0;
        loopParams.loop1SrcStride = winDim * channels * sizeof(T);
        loopParams.loop1DstStride = cols * alignChannels * sizeof(T);
        SetLoopModePara(loopParams, DataCopyMVType::OUT_TO_UB);
        extParams.blockCount = cols;
        DataCopyPad<T>(xLocal, xGm[offset], extParams, padExtParams);
        ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
    }
    inputQue.template EnQue(xLocal);
}

// ============================================================
// CopyOutMultiChannels — 4 identical copies unified
// ============================================================
template <typename T, typename QueType>
__aicore__ inline void CopyOutMultiChannelsCommon(QueType& outputQue, const GlobalTensor<T>& maxGm, int64_t offset,
                                                  int64_t n, int64_t rows, int64_t cols, int64_t channels)
{
    LocalTensor<T> maxOutLocal = outputQue.template DeQue<T>();
    DataCopyExtParams extParams;
    extParams.blockCount = n * rows * cols;
    extParams.blockLen = channels * sizeof(T);
    extParams.srcStride = 0;
    extParams.dstStride = 0;
    DataCopyPad<T>(maxGm[offset], maxOutLocal, extParams);
    outputQue.template FreeTensor<T>(maxOutLocal);
}

// ============================================================
// CopyOutMultiChannels 3D: (offset, n, deps, rows, cols, channels)
// ============================================================
template <typename T, typename QueType>
__aicore__ inline void CopyOutMultiChannels3DCommon(QueType& outputQue, const GlobalTensor<T>& maxGm, int64_t offset,
                                                    int64_t n, int64_t deps, int64_t rows, int64_t cols,
                                                    int64_t channels)
{
    LocalTensor<T> maxOutLocal = outputQue.template DeQue<T>();
    DataCopyExtParams extParams;
    extParams.blockCount = n * deps * rows * cols;
    extParams.blockLen = channels * sizeof(T);
    extParams.srcStride = 0;
    extParams.dstStride = 0;
    DataCopyPad<T>(maxGm[offset], maxOutLocal, extParams);
    outputQue.template FreeTensor<T>(maxOutLocal);
}

// ============================================================
// CopyResultToUb — IDENTICAL in avg_pool_big_kernel.h and pool_3d_ncdhw_big_kernel.h
// Variant A: ubLoopResult_ → uBOutput_[curIdx] (single-element unaligned copy)
// ============================================================
template <typename T>
__aicore__ inline void CopyResultToUbSingleElem(LocalTensor<T>& ubOutput, int64_t curIdx, LocalTensor<T>& ubLoopResult)
{
    __local_mem__ T* dstAddr = (__local_mem__ T*)ubOutput.GetPhyAddr() + curIdx;
    __local_mem__ T* srcAddr = (__local_mem__ T*)ubLoopResult.GetPhyAddr();
    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<T> res;
        MicroAPI::UnalignReg u0;
        MicroAPI::DataCopyUnAlignPre(u0, srcAddr);
        MicroAPI::DataCopyUnAlign(res, u0, srcAddr, 1);
        MicroAPI::UnalignReg u1;
        MicroAPI::DataCopyUnAlign(dstAddr, res, u1, 1);
        MicroAPI::DataCopyUnAlignPost(dstAddr, u1, 0);
    }
}

// ============================================================
// CopyResultToUb — IDENTICAL in max_pool_with_argmax nhwc_big_c v1 and v3
// Variant B: helperTBuf_ → maxValueLocal/argmaxLocal (masked DataCopy)
// ============================================================
template <typename T1, typename T2>
__aicore__ inline void CopyResultToUbArgmax(__local_mem__ T1* maxValueLocal, __local_mem__ T2* argmaxLocal,
                                            LocalTensor<T1>& maxValueHelper, LocalTensor<T2>& argmaxHelper,
                                            int64_t argmaxOffset)
{
    __local_mem__ T1* maxValueHelp = (__local_mem__ T1*)maxValueHelper.GetPhyAddr();
    __local_mem__ T2* argmaxHelp = (__local_mem__ T2*)argmaxHelper.GetPhyAddr() + argmaxOffset;
    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<T1> vreg0;
        AscendC::MicroAPI::RegTensor<T2> argmaxUpdateVreg;
        AscendC::MicroAPI::MaskReg pregAllT1 = AscendC::MicroAPI::CreateMask<T1, AscendC::MicroAPI::MaskPattern::ALL>();
        AscendC::MicroAPI::MaskReg pregAllT2 = AscendC::MicroAPI::CreateMask<T2, AscendC::MicroAPI::MaskPattern::ALL>();
        AscendC::MicroAPI::DataCopy(vreg0, maxValueHelp);
        AscendC::MicroAPI::DataCopy(argmaxUpdateVreg, argmaxHelp);
        AscendC::MicroAPI::DataCopy(maxValueLocal, vreg0, pregAllT1);
        AscendC::MicroAPI::DataCopy(argmaxLocal, argmaxUpdateVreg, pregAllT2);
    }
}

} // namespace PoolingCommon
#endif // POOLING_COMMON_POOL_DATA_COPY_COMMON_H_
