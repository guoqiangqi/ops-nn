/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file pool_2d_copy_common.h
 * \brief Common data copy functions for 2D/3D pooling operators
 */
#ifndef POOL_2D_COPY_COMMON_H_
#define POOL_2D_COPY_COMMON_H_

#include "kernel_operator.h"
#include "op_kernel/platform_util.h"
#include "maxpool_argmax_base_common.h"

namespace PoolCommon {

using namespace AscendC;

struct SingleRowCopyParams {
    int64_t offset;
    int64_t blockLen;
};

struct MaxOutCopyParams {
    int64_t gmOffset;
    int64_t n;
    int64_t blockCount;
    int64_t blockLen;
    int64_t channels;
};

struct MultiChannelCopyParams {
    int64_t srcOffset;
    int64_t n;
    int64_t rows;
    int64_t cols;
    int64_t channels;
    int64_t alignChannels;
    int64_t winDim;
    int64_t splitMode;
};

struct MultiChannelCopyOutParams {
    int64_t gmOffset;
    int64_t n;
    int64_t rows;
    int64_t cols;
    int64_t channels;
};

struct MultiRowsCopyParams {
    int64_t srcOffset;
    int64_t n;
    int64_t blockCount;
    int64_t blockLen;
    int64_t inColsElms;
    int64_t channels;
    int64_t wInDim;
    int64_t splitMode;
    int64_t hInDim;
    bool isPad;
};

constexpr int32_t SPLIT_COLS = 1;
constexpr int32_t ONE = 1;

template <typename T1, typename T2>
__aicore__ inline auto CeilAlign(T1 a, T2 align) -> decltype(a)
{
    return (a + align - 1) / align * align;
}

template <typename T>
__aicore__ inline void CopyInSingleRowCore(const GlobalTensor<T>& srcGm, LocalTensor<T>& dstLocal,
                                           const SingleRowCopyParams& params)
{
    DataCopyPadExtParams<T> padExtParams;
    padExtParams.isPad = false;
    padExtParams.leftPadding = 0;
    padExtParams.rightPadding = 0;
    padExtParams.paddingValue = 0;
    DataCopyExtParams extParams;
    extParams.blockCount = 1;
    extParams.blockLen = params.blockLen * sizeof(T);
    extParams.srcStride = 0;
    extParams.dstStride = 0;
    DataCopyPad(dstLocal, srcGm[params.offset], extParams, padExtParams);
}

template <typename T>
__aicore__ inline void CopyMaxOutCommon(TQue<QuePosition::VECOUT, 2>& maxUBOutput, const GlobalTensor<T>& maxGm,
                                        const MaxOutCopyParams& params)
{
    LocalTensor<T> maxOutLocal = maxUBOutput.template DeQue<T>();
    DataCopyExtParams extParams;
    extParams.blockCount = 1;
    extParams.blockLen = (params.n * params.blockCount * params.blockLen * params.channels) * sizeof(T);
    extParams.srcStride = 0;
    extParams.dstStride = 0;
    DataCopyPad<T>(maxGm[params.gmOffset], maxOutLocal, extParams);
    maxUBOutput.template FreeTensor<T>(maxOutLocal);
}

template <typename T>
__aicore__ inline void CopyInMultiChannelsCommon(TQue<QuePosition::VECIN, 2>& inputQue, const GlobalTensor<T>& xGm,
                                                 const MultiChannelCopyParams& params)
{
    LocalTensor<T> xLocal = inputQue.template AllocTensor<T>();
    DataCopyPadExtParams<T> padExtParams;
    padExtParams.isPad = false;
    padExtParams.leftPadding = 0;
    padExtParams.rightPadding = 0;
    padExtParams.paddingValue = 0;
    uint32_t dstStride = (params.alignChannels - params.channels) * sizeof(T) / Ops::Base::GetUbBlockSize();
    DataCopyExtParams extParams;
    extParams.blockCount = params.n * params.rows * params.cols;
    extParams.blockLen = params.channels * sizeof(T);
    extParams.srcStride = 0;
    extParams.dstStride = dstStride;
    if (params.splitMode != 1) {
        DataCopyPad<T>(xLocal, xGm[params.srcOffset], extParams, padExtParams);
    } else {
        LoopModeParams loopParams;
        loopParams.loop2Size = 1;
        loopParams.loop1Size = params.rows;
        loopParams.loop2SrcStride = 0;
        loopParams.loop2DstStride = 0;
        loopParams.loop1SrcStride = params.winDim * params.channels * sizeof(T);
        loopParams.loop1DstStride = params.cols * params.alignChannels * sizeof(T);
        SetLoopModePara(loopParams, DataCopyMVType::OUT_TO_UB);
        extParams.blockCount = params.cols;
        DataCopyPad<T>(xLocal, xGm[params.srcOffset], extParams, padExtParams);
        ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
    }
    inputQue.template EnQue(xLocal);
}

template <typename T>
__aicore__ inline void CopyOutMultiChannelsCommon(TQue<QuePosition::VECOUT, 2>& maxUBOutput,
                                                  const GlobalTensor<T>& maxGm, const MultiChannelCopyOutParams& params)
{
    LocalTensor<T> maxOutLocal = maxUBOutput.template DeQue<T>();
    DataCopyExtParams extParams;
    extParams.blockCount = params.n * params.rows * params.cols;
    extParams.blockLen = params.channels * sizeof(T);
    extParams.srcStride = 0;
    extParams.dstStride = 0;
    DataCopyPad<T>(maxGm[params.gmOffset], maxOutLocal, extParams);
    maxUBOutput.template FreeTensor<T>(maxOutLocal);
}

template <typename T>
__aicore__ inline void CopyInMultiRowsNHWCCommon(TQue<QuePosition::VECIN, 2>& inputQue, const GlobalTensor<T>& xGm,
                                                 const MultiRowsCopyParams& params)
{
    LocalTensor<T> xLocal = inputQue.template AllocTensor<T>();
    DataCopyPadExtParams<T> padExtParams;
    padExtParams.isPad = false;
    padExtParams.leftPadding = 0;
    padExtParams.rightPadding = 0;
    padExtParams.paddingValue = 0;
    if (!params.isPad && params.splitMode != SPLIT_COLS) {
        DataCopyExtParams extParams;
        extParams.blockCount = 1;
        extParams.blockLen = params.n * params.blockCount * params.blockLen * params.channels * sizeof(T);
        extParams.srcStride = 0;
        extParams.dstStride = 0;
        DataCopyPad<T>(xLocal, xGm[params.srcOffset], extParams, padExtParams);
    } else {
        uint32_t dstStride = (params.inColsElms - params.blockLen * params.channels) * sizeof(T) /
                             Ops::Base::GetUbBlockSize();
        DataCopyExtParams extParams;
        extParams.blockCount = params.blockCount;
        extParams.blockLen = params.blockLen * params.channels * sizeof(T);
        extParams.srcStride = (params.wInDim - params.blockLen) * params.channels * sizeof(T);
        extParams.dstStride = dstStride;
        if (params.n > 1 && params.isPad) {
            int64_t batchStride = params.blockCount * params.inColsElms;
            LoopModeParams loopParams;
            loopParams.loop2Size = 1;
            loopParams.loop1Size = params.n;
            loopParams.loop2SrcStride = 0;
            loopParams.loop2DstStride = 0;
            loopParams.loop1SrcStride = params.wInDim * params.hInDim * params.channels * sizeof(T);
            loopParams.loop1DstStride = batchStride * sizeof(T);
            SetLoopModePara(loopParams, DataCopyMVType::OUT_TO_UB);
            DataCopyPad<T>(xLocal, xGm[params.srcOffset], extParams, padExtParams);
            ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
        } else {
            DataCopyPad<T>(xLocal, xGm[params.srcOffset], extParams, padExtParams);
        }
    }
    inputQue.template EnQue(xLocal);
}

template <typename T, bool IS_PAD, bool COMPACT>
__aicore__ inline void CopyInMultiRowsNCHWCommon(TQue<QuePosition::VECIN, 2>& inputQue, const GlobalTensor<T>& xGm,
                                                 const MultiRowsCopyParams& params)
{
    LocalTensor<T> xLocal = inputQue.template AllocTensor<T>();
    DataCopyPadExtParams<T> padExtParams;
    padExtParams.isPad = false;
    padExtParams.leftPadding = 0;
    padExtParams.rightPadding = 0;
    padExtParams.paddingValue = 0;
    if constexpr (IS_PAD) {
        int32_t elemNum = Ops::Base::GetUbBlockSize() / sizeof(T);
        int64_t channelStride;
        if constexpr (COMPACT) {
            channelStride = CeilAlign(static_cast<int32_t>(params.blockCount * params.blockLen), elemNum);
        } else {
            channelStride = params.blockCount * CeilAlign(static_cast<int32_t>(params.blockLen), elemNum);
        }
        DataCopyExtParams extParams;
        extParams.blockCount = params.blockCount;
        extParams.blockLen = params.blockLen * sizeof(T);
        extParams.srcStride = (params.wInDim - params.blockLen) * sizeof(T);
        extParams.dstStride = 0;
        if (params.n > 1) {
            LoopModeParams loopParams;
            loopParams.loop2Size = 1;
            loopParams.loop1Size = params.n;
            loopParams.loop2SrcStride = 0;
            loopParams.loop2DstStride = 0;
            loopParams.loop1SrcStride = params.wInDim * params.hInDim * sizeof(T);
            loopParams.loop1DstStride = channelStride * sizeof(T);
            SetLoopModePara(loopParams, DataCopyMVType::OUT_TO_UB);
            if constexpr (COMPACT) {
                DataCopyPad<T, PaddingMode::Compact>(xLocal, xGm[params.srcOffset], extParams, padExtParams);
            } else {
                DataCopyPad<T>(xLocal, xGm[params.srcOffset], extParams, padExtParams);
            }
            ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
        } else {
            if constexpr (COMPACT) {
                DataCopyPad<T, PaddingMode::Compact>(xLocal, xGm[params.srcOffset], extParams, padExtParams);
            } else {
                DataCopyPad<T>(xLocal, xGm[params.srcOffset], extParams, padExtParams);
            }
        }
    } else {
        int64_t channelStride = params.blockCount * params.inColsElms;
        if (params.splitMode != 1) {
            DataCopyExtParams extParams;
            extParams.blockCount = 1;
            extParams.blockLen = params.n * params.blockCount * params.blockLen * sizeof(T);
            extParams.srcStride = 0;
            extParams.dstStride = 0;
            DataCopyPad<T>(xLocal, xGm[params.srcOffset], extParams, padExtParams);
        } else {
            uint32_t dstStride = (params.inColsElms - params.blockLen) * sizeof(T) / Ops::Base::GetUbBlockSize();
            DataCopyExtParams extParams;
            extParams.blockCount = params.blockCount;
            extParams.blockLen = params.blockLen * sizeof(T);
            extParams.srcStride = (params.wInDim - params.blockLen) * sizeof(T);
            extParams.dstStride = dstStride;
            DataCopyPad<T>(xLocal, xGm[params.srcOffset], extParams, padExtParams);
        }
    }
    inputQue.template EnQue(xLocal);
}

struct SparseCopyParams {
    int64_t srcOffset;
    int64_t n;
    int64_t outRows;
    int64_t inCols;
    int64_t colsInUb;
    int64_t channelStride;
    int64_t wInDim;
    int64_t hInDim;
    int64_t kH;
    int64_t sH;
    int64_t splitMode;
};

template <typename T>
__aicore__ inline void CopyInMultiRowsSparseCommon(TQue<QuePosition::VECIN, 2>& inputQue, const GlobalTensor<T>& xGm,
                                                   const SparseCopyParams& params)
{
    LocalTensor<T> xLocal = inputQue.template AllocTensor<T>();
    DataCopyExtParams extParams;
    DataCopyPadExtParams<T> padExtParams;
    LoopModeParams loopParams;
    padExtParams.isPad = false;
    padExtParams.leftPadding = 0;
    padExtParams.rightPadding = 0;
    padExtParams.paddingValue = 0;
    if (params.splitMode != SPLIT_COLS) {
        uint32_t elemNum = Ops::Base::GetUbBlockSize() / sizeof(T);
        extParams.blockCount = params.outRows;
        extParams.blockLen = params.kH * params.wInDim * sizeof(T);
        extParams.srcStride = (params.sH - params.kH) * params.wInDim * sizeof(T);
        extParams.dstStride = 0;
        loopParams.loop2Size = 1;
        loopParams.loop1Size = params.n;
        loopParams.loop2SrcStride = 0;
        loopParams.loop2DstStride = 0;
        loopParams.loop1SrcStride = params.wInDim * params.hInDim * sizeof(T);
        loopParams.loop1DstStride = params.channelStride * sizeof(T);
        SetLoopModePara(loopParams, DataCopyMVType::OUT_TO_UB);
        DataCopyPad<T, PaddingMode::Compact>(xLocal, xGm[params.srcOffset], extParams, padExtParams);
        ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
    } else {
        uint32_t dstStride = (params.colsInUb - params.inCols) * sizeof(T) / Ops::Base::GetUbBlockSize();
        extParams.blockCount = params.kH;
        extParams.blockLen = params.inCols * sizeof(T);
        extParams.srcStride = (params.wInDim - params.inCols) * sizeof(T);
        extParams.dstStride = dstStride;
        loopParams.loop2Size = params.n;
        loopParams.loop1Size = params.outRows;
        loopParams.loop2SrcStride = params.wInDim * params.hInDim * sizeof(T);
        loopParams.loop2DstStride = params.outRows * params.kH * params.colsInUb * sizeof(T);
        loopParams.loop1SrcStride = params.wInDim * params.sH * sizeof(T);
        loopParams.loop1DstStride = params.kH * params.colsInUb * sizeof(T);
        SetLoopModePara(loopParams, DataCopyMVType::OUT_TO_UB);
        DataCopyPad<T>(xLocal, xGm[params.srcOffset], extParams, padExtParams);
        ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
    }
    inputQue.template EnQue(xLocal);
}

template <typename T>
__aicore__ inline void CopyResultToUbCommon(TBuf<TPosition::VECCALC>& uBOutput, TBuf<TPosition::VECCALC>& ubLoopResult,
                                            int64_t curIdx)
{
    LocalTensor<T> uboutLocal = uBOutput.template Get<T>();
    __ubuf__ T* dstAddr = (__ubuf__ T*)uboutLocal.GetPhyAddr() + curIdx;
    LocalTensor<T> ubResult = ubLoopResult.template Get<T>();
    __ubuf__ T* srcAddr = (__ubuf__ T*)ubResult.GetPhyAddr();
    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<T> res;
        MicroAPI::UnalignReg u0;
        MicroAPI::LoadUnAlignPre(u0, srcAddr);
        MicroAPI::LoadUnAlign(res, u0, srcAddr, ONE);
        MicroAPI::UnalignReg u1;
        MicroAPI::StoreUnAlign(dstAddr, res, u1, ONE);
        MicroAPI::StoreUnAlignPost(dstAddr, u1, 0);
    }
}

template <typename T1, typename T2>
__aicore__ inline void CopyResultToUbArgmaxCommon(__ubuf__ T1* maxValueLocal, __ubuf__ T2* argmaxLocal,
                                                  __ubuf__ T1* maxValueHelp, __ubuf__ T2* argmaxHelp)
{
    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<T1> vreg0;
        AscendC::MicroAPI::RegTensor<T2> argmaxUpdateVreg;
        AscendC::MicroAPI::MaskReg pregAllT1 = AscendC::MicroAPI::CreateMask<T1, AscendC::MicroAPI::MaskPattern::ALL>();
        AscendC::MicroAPI::MaskReg pregAllT2 = AscendC::MicroAPI::CreateMask<T2, AscendC::MicroAPI::MaskPattern::ALL>();
        AscendC::MicroAPI::LoadAlign(vreg0, maxValueHelp);
        AscendC::MicroAPI::LoadAlign(argmaxUpdateVreg, argmaxHelp);
        AscendC::MicroAPI::StoreAlign(maxValueLocal, vreg0, pregAllT1);
        AscendC::MicroAPI::StoreAlign(argmaxLocal, argmaxUpdateVreg, pregAllT2);
    }
}

template <typename T>
__aicore__ inline void FillPadNegVFCommon(__ubuf__ T* xLocalAddr, int32_t top, int32_t left, int32_t right,
                                          int32_t down, int32_t wInputActual, int32_t hInputActual,
                                          int32_t cOutputActualAlign, uint16_t nOutputActual, int32_t hInputActualAmend,
                                          int32_t wInputActualAmend)
{
    uint32_t computeSize = Ops::Base::GetVRegSize() / sizeof(T);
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
    int32_t nStartOffset = hInputActualAmend * wInputActualAmend * cOutputActualAlign;

    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<T> negInfReg;
        PoolCommon::DuplicateNegInfReg(negInfReg);
        for (uint16_t n = 0; n < nOutputActual; n++) {
            int32_t nOffset = n * nStartOffset;
            uint32_t topCountTmp = topCount;
            for (uint16_t i = 0; i < topRepeatTimes; i++) {
                AscendC::MicroAPI::MaskReg preg = AscendC::MicroAPI::UpdateMask<T>(topCountTmp);
                AscendC::MicroAPI::StoreAlign(xLocalAddr + nOffset + i * computeSize, negInfReg, preg);
            }
            for (uint16_t hIndex = 0; hIndex < static_cast<uint16_t>(hInputActual); hIndex++) {
                int32_t leftOffset = hIndex * wInputActualAmend * cOutputActualAlign + leftStartOffset;
                uint32_t leftCount = leftSingleRowCount;
                for (uint16_t i = 0; i < leftSingleRowRepeatTimes; i++) {
                    AscendC::MicroAPI::MaskReg preg = AscendC::MicroAPI::UpdateMask<T>(leftCount);
                    AscendC::MicroAPI::StoreAlign(xLocalAddr + nOffset + leftOffset + i * computeSize, negInfReg, preg);
                }
            }
            for (uint16_t hIndex = 0; hIndex < static_cast<uint16_t>(hInputActual); hIndex++) {
                int32_t rightOffset = hIndex * wInputActualAmend * cOutputActualAlign + rightStartOffset;
                uint32_t rightCount = rightSingleRowCount;
                for (uint16_t i = 0; i < rightSingleRowRepeatTimes; i++) {
                    AscendC::MicroAPI::MaskReg preg = AscendC::MicroAPI::UpdateMask<T>(rightCount);
                    AscendC::MicroAPI::StoreAlign(xLocalAddr + nOffset + rightOffset + i * computeSize, negInfReg,
                                                  preg);
                }
            }
            uint32_t downCountTmp = downCount;
            for (uint16_t i = 0; i < downRepeatTimes; i++) {
                AscendC::MicroAPI::MaskReg preg = AscendC::MicroAPI::UpdateMask<T>(downCountTmp);
                AscendC::MicroAPI::StoreAlign(xLocalAddr + nOffset + downStartOffset + i * computeSize, negInfReg,
                                              preg);
            }
        }
    }
}

} // namespace PoolCommon

#endif // POOL_2D_COPY_COMMON_H_
