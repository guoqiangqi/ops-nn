/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it
 * under the terms of the CANN Open Software License Agreement Version 2.0.
 */

/*!
 * \file pool_argmax_big_c_common.h
 * \brief Common big-C kernel implementations for max_pool_with_argmax v1/v3.
 * All was IDENTICAL between v1 and v3 except TilingData type and template params.
 */

#ifndef POOLING_COMMON_POOL_ARGMAX_BIG_C_COMMON_H_
#define POOLING_COMMON_POOL_ARGMAX_BIG_C_COMMON_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "pool_kernel_common.h"

namespace PoolingCommon {

// ============================================================
// TilingTraits: maps v1/v3 TilingData fields to common names
// ============================================================

template <typename TilingData>
struct ArgmaxBigCTilingTraits;

// v1 TilingData fields we need: All offset/index/output fields, hInput_, wInput_, cInput_
// v3 TilingData: same semantic fields, potentially different struct member names
// Both have: nOutputActual_, hOutputActual_, wOutputActual_, cOutputActual_,
//            hInputActual_, wInputActual_, cOutputActualAlign_,
//            hOutputOuter_, wOutputOuter_, cOutputOuter_, nOutputOuter_,
//            hOutputInner_, wOutputInner_, cOutputInner_, nOutputInner_,
//            hOutputTail_, wOutputTail_, cOutputTail_, nOutputTail_,
//            hStride_, wStride_, hKernel_, wKernel_,
//            padTop_, padLeft_, hInput_, wInput_, cInput_,
//            isSplitKernel_, wKernelOuter_, wKernelInner_, wKernelIndex_,
//            wKernelTail_, hKernelOuter_, hKernelInner_, hKernelIndex_, hKernelTail_,
//            normalCoreProcessNum_, blockIdx_

// ============================================================
// Context struct: captures all member variables needed by common functions
// ============================================================
template <typename T1, typename T2>
struct ArgmaxBigCContext {
    // Output dimensions
    int64_t nOutputActual;
    int64_t hOutputActual;
    int64_t wOutputActual;
    int64_t cOutputActual;
    int64_t cOutputActualAlign;
    // Output outer/inner/tail
    int64_t nOutputOuter;
    int64_t hOutputOuter;
    int64_t wOutputOuter;
    int64_t cOutputOuter;
    int64_t nOutputInner;
    int64_t hOutputInner;
    int64_t wOutputInner;
    int64_t cOutputInner;
    int64_t nOutputTail;
    int64_t hOutputTail;
    int64_t wOutputTail;
    int64_t cOutputTail;
    // Input dimensions
    int64_t hInputActual;
    int64_t wInputActual;
    int64_t hInput;
    int64_t wInput;
    int64_t cInput;
    // Strides & kernels
    int64_t hStride;
    int64_t wStride;
    int64_t hKernel;
    int64_t wKernel;
    int64_t hKernelActual;
    int64_t wKernelActual;
    // Padding
    int64_t padTop;
    int64_t padLeft;
    int64_t baseBlockTopOffsetInOcean;
    int64_t baseBlockDownOffsetInOcean;
    int64_t baseBlockLeftOffsetInOcean;
    int64_t baseBlockRightOffsetInOcean;
    // Split kernel
    int64_t isSplitKernel;
    int64_t wKernelOuter;
    int64_t wKernelInner;
    int64_t wKernelIndex;
    int64_t wKernelTail;
    int64_t hKernelOuter;
    int64_t hKernelInner;
    int64_t hKernelIndex;
    int64_t hKernelTail;
    // Block
    int64_t normalCoreProcessNum;
    int64_t blockIdx;
    // Axis offsets
    int64_t nInputAxisOffset;
    int64_t hInputAxisOffset;
    int64_t wInputAxisOffset;
    int64_t cInputAxisOffset;
    int64_t nOutputAxisOffset;
    int64_t hOutputAxisOffset;
    int64_t wOutputAxisOffset;
    int64_t cOutputAxisOffset;
    // Axis indices
    int64_t nAxisIndex;
    int64_t hAxisIndex;
    int64_t wAxisIndex;
    int64_t cAxisIndex;
    // Helpers
    int64_t hInputPad;
    int64_t wInputPad;
    int64_t indexWHplanOffset;
    int64_t xLocalUbOffset;
    int64_t wOutput;
    int64_t hOutput;
};

// ============================================================
// ScalarCompute common body
// ============================================================
template <typename T1, typename T2>
__aicore__ inline void ScalarComputeBigCCommon(ArgmaxBigCContext<T1, T2>& ctx, int64_t loopNum)
{
    int64_t baseBlockIdx = ctx.blockIdx * ctx.normalCoreProcessNum + loopNum;
    int64_t hwc = ctx.hOutputOuter * ctx.wOutputOuter * ctx.cOutputOuter;
    int64_t wc = ctx.wOutputOuter * ctx.cOutputOuter;

    ctx.nAxisIndex = baseBlockIdx / hwc;
    baseBlockIdx = baseBlockIdx % hwc;
    ctx.hAxisIndex = baseBlockIdx / wc;
    baseBlockIdx = baseBlockIdx % wc;
    ctx.wAxisIndex = baseBlockIdx / ctx.cOutputOuter;
    ctx.cAxisIndex = baseBlockIdx % ctx.cOutputOuter;

    ctx.nOutputActual = ctx.nAxisIndex == (ctx.nOutputOuter - 1) ? ctx.nOutputTail : ctx.nOutputInner;
    ctx.hOutputActual = ctx.hAxisIndex == (ctx.hOutputOuter - 1) ? ctx.hOutputTail : ctx.hOutputInner;
    ctx.wOutputActual = ctx.wAxisIndex == (ctx.wOutputOuter - 1) ? ctx.wOutputTail : ctx.wOutputInner;
    ctx.cOutputActual = ctx.cAxisIndex == (ctx.cOutputOuter - 1) ? ctx.cOutputTail : ctx.cOutputInner;

    ctx.cOutputActualAlign = Ops::Base::CeilAlign(ctx.cOutputActual, int64_t(Ops::Base::GetUbBlockSize() / sizeof(T1)));

    ctx.hInputActual = (ctx.hOutputActual - 1) * ctx.hStride + ctx.hKernel;
    ctx.wInputActual = (ctx.wOutputActual - 1) * ctx.wStride + ctx.wKernel;
    ctx.cInputAxisOffset = ctx.cAxisIndex * ctx.cOutputInner;
    ctx.wInputAxisOffset = (ctx.wAxisIndex * ctx.wStride * ctx.wOutputInner + ctx.wKernelIndex * ctx.wKernelInner) *
                           ctx.cInput;
    ctx.hInputAxisOffset = (ctx.hAxisIndex * ctx.hStride * ctx.hOutputInner + ctx.hKernelIndex * ctx.hKernelInner) *
                           ctx.wInput * ctx.cInput;
    ctx.nInputAxisOffset = ctx.nAxisIndex * ctx.nOutputInner * ctx.hInput * ctx.wInput * ctx.cInput;

    ctx.cOutputAxisOffset = ctx.cAxisIndex * ctx.cOutputInner;
    ctx.wOutputAxisOffset = ctx.wAxisIndex * ctx.wOutputInner * ctx.cInput;
    ctx.hOutputAxisOffset = ctx.hAxisIndex * ctx.hOutputInner * ctx.wOutput * ctx.cInput;
    ctx.nOutputAxisOffset = ctx.nAxisIndex * ctx.nOutputInner * ctx.hOutput * ctx.wOutput * ctx.cInput;

    ctx.hKernelActual = ctx.hKernel;
    ctx.wKernelActual = ctx.wKernel;

    if (ctx.isSplitKernel == 1) {
        ctx.wInputActual = ctx.wKernelIndex == (ctx.wKernelOuter - 1) ? ctx.wKernelTail : ctx.wKernelInner;
        ctx.hInputActual = ctx.hKernelIndex == (ctx.hKernelOuter - 1) ? ctx.hKernelTail : ctx.hKernelInner;
        ctx.hKernelActual = ctx.hInputActual;
        ctx.wKernelActual = ctx.wInputActual;
    }
    ctx.hInputPad = ctx.hInputActual;
    ctx.wInputPad = ctx.wInputActual;
}

// FillPadNegVFCommon: identity between v1 and v3 except negInf register init
template <typename T1, typename T2>
__aicore__ inline void FillPadNegVFBigCCommon(const ArgmaxBigCContext<T1, T2>& ctx, __local_mem__ T1* xLocalAddr,
                                              AscendC::MicroAPI::RegTensor<T1>& negInfReg)
{
    int32_t top = ctx.baseBlockTopOffsetInOcean;
    int32_t left = ctx.baseBlockLeftOffsetInOcean;
    int32_t right = ctx.baseBlockRightOffsetInOcean;
    int32_t down = ctx.baseBlockDownOffsetInOcean;
    int64_t wInputActual = ctx.wInputPad;
    int64_t hInputActual = ctx.hInputPad;
    int32_t cOutputActualAlign = ctx.cOutputActualAlign;
    int32_t hInputActualAmend = (ctx.wOutput - 1) * ctx.wStride + ctx.wKernel;
    int32_t wInputActualAmend = (ctx.hOutput - 1) * ctx.hStride + ctx.hKernel;
    uint32_t computeSize = AscendC::platform::GetVRegSize() / sizeof(T1);

    uint32_t topCount = top * wInputActualAmend * cOutputActualAlign;
    uint16_t topRepeatTimes = (topCount + computeSize - 1) / computeSize;

    int32_t leftSingleRowCount = left * cOutputActualAlign;
    uint16_t leftSingleRowRepeatTimes = (leftSingleRowCount + computeSize - 1) / computeSize;
    int32_t leftStartOffset = topCount;

    int32_t rightSingleRowCount = right * cOutputActualAlign;
    uint16_t rightSingleRowRepeatTimes = (rightSingleRowCount + computeSize - 1) / computeSize;
    int32_t rightStartOffset = topCount + (wInputActual + left) * cOutputActualAlign;

    uint32_t downCount = down * wInputActualAmend * cOutputActualAlign;
    uint16_t downRepeatTimes = (downCount + computeSize - 1) / computeSize;
    int32_t downStartOffset = (hInputActual + top) * wInputActualAmend * cOutputActualAlign;
    uint16_t nOutputActual = ctx.nOutputActual;
    int32_t nStartOffset = hInputActualAmend * wInputActualAmend * cOutputActualAlign;
    __VEC_SCOPE__
    {
        for (uint16_t n = 0; n < nOutputActual; n++) {
            int32_t nOffset = n * nStartOffset;
            uint32_t topCountTmp = topCount;
            for (uint16_t i = 0; i < topRepeatTimes; i++) {
                AscendC::MicroAPI::MaskReg preg = AscendC::MicroAPI::UpdateMask<T1>(topCountTmp);
                AscendC::MicroAPI::DataCopy(xLocalAddr + nOffset + i * computeSize, negInfReg, preg);
            }
            for (uint16_t hIndex = 0; hIndex < static_cast<uint16_t>(hInputActual); hIndex++) {
                int32_t leftOffsetFix = hIndex * wInputActualAmend * cOutputActualAlign + leftStartOffset;
                uint32_t leftCount = leftSingleRowCount;
                for (uint16_t i = 0; i < leftSingleRowRepeatTimes; i++) {
                    AscendC::MicroAPI::MaskReg preg = AscendC::MicroAPI::UpdateMask<T1>(leftCount);
                    AscendC::MicroAPI::DataCopy(xLocalAddr + nOffset + leftOffsetFix + i * computeSize, negInfReg,
                                                preg);
                }
            }
            for (uint16_t hIndex = 0; hIndex < static_cast<uint16_t>(hInputActual); hIndex++) {
                int32_t rightOffsetFix = hIndex * wInputActualAmend * cOutputActualAlign + rightStartOffset;
                uint32_t rightCount = rightSingleRowCount;
                for (uint16_t i = 0; i < rightSingleRowRepeatTimes; i++) {
                    AscendC::MicroAPI::MaskReg preg = AscendC::MicroAPI::UpdateMask<T1>(rightCount);
                    AscendC::MicroAPI::DataCopy(xLocalAddr + nOffset + rightOffsetFix + i * computeSize, negInfReg,
                                                preg);
                }
            }
            uint32_t downCountTmp = downCount;
            for (uint16_t i = 0; i < downRepeatTimes; i++) {
                AscendC::MicroAPI::MaskReg preg = AscendC::MicroAPI::UpdateMask<T1>(downCountTmp);
                AscendC::MicroAPI::DataCopy(xLocalAddr + nOffset + downStartOffset + i * computeSize, negInfReg, preg);
            }
        }
    }
}

} // namespace PoolingCommon
#endif // POOLING_COMMON_POOL_ARGMAX_BIG_C_COMMON_H_
