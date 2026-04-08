/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MAX_POOL_GRAD_NHWC_BIG_C_KERNEL_H_
#define MAX_POOL_GRAD_NHWC_BIG_C_KERNEL_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "max_pool_grad_struct.h"
#include "../inc/platform.h"
#include "../pool_grad_common/arch35/max_pool_grad_with_argmax_base_common.h"
#include "max_pool_grad_nhwc_backward_base.h"
#include "../../max_pool_with_argmax_v3/arch35/max_pool_with_argmax_v3_base.h"

namespace MaxPoolGradNHWCBigCKernelNameSpace {
using namespace AscendC;
using NHWCTilingData = MaxPoolGradWithArgmaxNHWCNameSpace::MaxPoolGradWithArgmaxNHWCTilingCommonData;
using MaxPoolGradNHWCBackwardBaseNameSpace::HELP_BUFFER;

constexpr int32_t BK_BUFFER_NUM = 2;
constexpr int64_t DIGIT_1 = 1;
constexpr int64_t DIGIT_2 = 2;
constexpr int64_t RATIO = 2;
constexpr int64_t BIG_KERNEL_THRESHOLD = 512;

template <typename T1, typename T2, const uint32_t IS_PAD>
class PoolGradNHWCBigCKernel : public MaxPoolGradNHWCBackwardBaseNameSpace::MaxPoolGradNHWCBackwardBase<T1, T2, T2, 0> {
    using BkBase = MaxPoolGradNHWCBackwardBaseNameSpace::MaxPoolGradNHWCBackwardBase<T1, T2, T2, 0>;

public:
    __aicore__ inline PoolGradNHWCBigCKernel(TPipe& pipeIn, const NHWCTilingData& tilingData)
        : pipe_(pipeIn), tilingData_(tilingData)
    {}

    __aicore__ inline void Init(GM_ADDR orig_x, GM_ADDR orig_y, GM_ADDR grads, GM_ADDR y);
    __aicore__ inline void Process();
    __aicore__ inline void SmallKernelForward();
    __aicore__ inline void BigKernelForward();
    __aicore__ inline void Backward();

    __aicore__ inline void ForwardCopyInSmall();
    __aicore__ inline void BackwardCopyIn();
    __aicore__ inline void ForwardComputeBigC(__local_mem__ T1* xAddr, __local_mem__ T2* argmaxAddr);
    __aicore__ inline void ForwardCopyInBigKernel(
        int64_t nIndex, int64_t hOrigin, int64_t wOrigin, int64_t curkH, int64_t curkW, int64_t cOffset,
        uint32_t cCopyLen);
    __aicore__ inline void BigKernelProcessChunkBigC(
        int64_t nIndex, int64_t chunkHOrigin, int64_t chunkWOrigin, int64_t chunkH, int64_t chunkW, int64_t cOffset,
        uint32_t cLoopCount, __local_mem__ T1* mergeMaxAddr, __local_mem__ T2* mergeArgmaxAddr);
    __aicore__ inline void ForwardComputeBigKernelBigC();

    TPipe& pipe_;
    const NHWCTilingData& tilingData_;
    TQue<QuePosition::VECIN, BK_BUFFER_NUM> inputQue_;
    TBuf<TPosition::VECCALC> mergeBuf_;

    GlobalTensor<T1> xGm_;

    int64_t hInputActual_ = 0;
    int64_t wInputActual_ = 0;
    int64_t cOutputActualAlign_ = 0;
    int64_t inputBufferSize_ = 0;
    int64_t mergeMaxBytes_ = 0;
    int64_t mergeArgmaxBytes_ = 0;

    constexpr static int32_t BLOCK_SIZE = platform::GetUbBlockSize();
    constexpr static int32_t V_REG_SIZE = platform::GetVRegSize();
    constexpr static int64_t MAX_DATA_NUM_IN_ONE_BLOCK = BLOCK_SIZE / sizeof(T1);
    constexpr static uint16_t vlT2_ = platform::GetVRegSize() / sizeof(T2);
};

template <typename T1, typename T2, const uint32_t IS_PAD>
__aicore__ inline void PoolGradNHWCBigCKernel<T1, T2, IS_PAD>::Init(
    GM_ADDR orig_x, GM_ADDR orig_y, GM_ADDR grads, GM_ADDR y)
{
    BkBase::ParseTilingData(tilingData_);
    BkBase::blockIdx_ = GetBlockIdx();
    if (BkBase::blockIdx_ >= BkBase::usedCoreNum_) {
        return;
    }
    xGm_.SetGlobalBuffer((__gm__ T1*)orig_x);
    BkBase::gradGm_.SetGlobalBuffer((__gm__ T1*)grads);
    BkBase::yGm_.SetGlobalBuffer((__gm__ T1*)y);

    int64_t cOutputInnerAligned =
        (BkBase::cOutputInner_ + MAX_DATA_NUM_IN_ONE_BLOCK - 1) / MAX_DATA_NUM_IN_ONE_BLOCK * MAX_DATA_NUM_IN_ONE_BLOCK;
    int64_t hInputInner = (BkBase::hOutputInner_ - 1) * BkBase::strideH_ + BkBase::kernelH_;
    int64_t wInputInner = (BkBase::wOutputInner_ - 1) * BkBase::strideW_ + BkBase::kernelW_;
    int64_t smallKernelBufSize = BkBase::nOutputInner_ * hInputInner * wInputInner * cOutputInnerAligned * sizeof(T1);
    int64_t bigKernelBufSize = BkBase::kernelH_ * BkBase::kernelW_ * vlT2_ * sizeof(T1);
    inputBufferSize_ = (bigKernelBufSize > smallKernelBufSize) ? bigKernelBufSize : smallKernelBufSize;

    constexpr int64_t VREG_BYTES = platform::GetVRegSize();
    mergeMaxBytes_ = VREG_BYTES;
    mergeArgmaxBytes_ = VREG_BYTES;

    pipe_.InitBuffer(inputQue_, BK_BUFFER_NUM, inputBufferSize_);
    pipe_.InitBuffer(mergeBuf_, mergeMaxBytes_ + mergeArgmaxBytes_);
    pipe_.InitBuffer(BkBase::outputQue_, BK_BUFFER_NUM, BkBase::outputBufferSize_);
    pipe_.InitBuffer(BkBase::gradQue_, BK_BUFFER_NUM, BkBase::gradBufferSize_);
    pipe_.InitBuffer(BkBase::argmaxBuf_, BkBase::argmaxBufferSize_);
    pipe_.InitBuffer(BkBase::helpBuf_, HELP_BUFFER);
}

template <typename T1, typename T2, const uint32_t IS_PAD>
__aicore__ inline void PoolGradNHWCBigCKernel<T1, T2, IS_PAD>::ForwardCopyInSmall()
{
    hInputActual_ = BkBase::hInputActual_;
    wInputActual_ = BkBase::wInputActual_;
    cOutputActualAlign_ = BkBase::cOutputActualAlign_;

    LocalTensor<T1> xLocal = inputQue_.AllocTensor<T1>();
    int64_t cOutputActual = BkBase::cOutputActual_;
    int64_t nOutputActual = BkBase::nOutputActual_;
    int64_t cOutput = BkBase::cOutput_;
    int64_t xGmOffset = BkBase::nInputOffset_ + BkBase::hInputOffset_ + BkBase::wInputOffset_ + BkBase::cInputOffset_;

    DataCopyPadExtParams<T1> paramsT1 = {false, 0, 0, 0};
    LoopModeParams loopParamsIn;
    loopParamsIn.loop2Size = nOutputActual;
    loopParamsIn.loop2SrcStride = BkBase::hOutput_ * BkBase::wOutput_ * cOutput * sizeof(T1);
    loopParamsIn.loop2DstStride = hInputActual_ * wInputActual_ * cOutputActualAlign_ * sizeof(T1);
    loopParamsIn.loop1Size = hInputActual_;
    loopParamsIn.loop1SrcStride = BkBase::wOutput_ * cOutput * sizeof(T1);
    loopParamsIn.loop1DstStride = wInputActual_ * cOutputActualAlign_ * sizeof(T1);
    SetLoopModePara(loopParamsIn, DataCopyMVType::OUT_TO_UB);
    DataCopyExtParams copyExtParamsIn;
    copyExtParamsIn.blockCount = wInputActual_;
    copyExtParamsIn.blockLen = cOutputActual * sizeof(T1);
    copyExtParamsIn.srcStride = (cOutput - cOutputActual) * sizeof(T1);
    copyExtParamsIn.dstStride = 0;
    DataCopyPad(xLocal, xGm_[xGmOffset], copyExtParamsIn, paramsT1);
    ResetLoopModePara(DataCopyMVType::OUT_TO_UB);

    inputQue_.EnQue(xLocal);
}

template <typename T1, typename T2, const uint32_t IS_PAD>
__aicore__ inline void PoolGradNHWCBigCKernel<T1, T2, IS_PAD>::BackwardCopyIn()
{
    LocalTensor<T1> gradLocal = BkBase::gradQue_.template AllocTensor<T1>();
    int64_t cOutputActual = BkBase::cOutputActual_;
    int64_t nOutputActual = BkBase::nOutputActual_;
    int64_t cOutput = BkBase::cOutput_;
    int64_t argmaxPlaneSize = BkBase::hArgmax_ * BkBase::wArgmax_;
    int64_t gradGmOffset = BkBase::nOutputArgmaxOffset_ + BkBase::hAxisArgmaxOffset_ + BkBase::wAxisArgmaxOffset_ +
                           BkBase::cAxisArgmaxOffset_;

    DataCopyPadExtParams<T1> paramsGrad = {false, 0, 0, 0};
    LoopModeParams loopParamsGrad;
    loopParamsGrad.loop2Size = nOutputActual;
    loopParamsGrad.loop2SrcStride = argmaxPlaneSize * cOutput * sizeof(T1);
    loopParamsGrad.loop2DstStride = BkBase::hArgmaxActual_ * BkBase::wArgmaxActual_ * cOutputActualAlign_ * sizeof(T1);
    loopParamsGrad.loop1Size = BkBase::hArgmaxActual_;
    loopParamsGrad.loop1SrcStride = BkBase::wArgmax_ * cOutput * sizeof(T1);
    loopParamsGrad.loop1DstStride = BkBase::wArgmaxActual_ * cOutputActualAlign_ * sizeof(T1);
    SetLoopModePara(loopParamsGrad, DataCopyMVType::OUT_TO_UB);
    DataCopyExtParams copyExtParamsGrad;
    copyExtParamsGrad.blockCount = BkBase::wArgmaxActual_;
    copyExtParamsGrad.blockLen = cOutputActual * sizeof(T1);
    copyExtParamsGrad.srcStride = (cOutput - cOutputActual) * sizeof(T1);
    copyExtParamsGrad.dstStride = 0;
    DataCopyPad(gradLocal, BkBase::gradGm_[gradGmOffset], copyExtParamsGrad, paramsGrad);
    ResetLoopModePara(DataCopyMVType::OUT_TO_UB);

    BkBase::gradQue_.EnQue(gradLocal);
}

template <typename T1, typename T2, const uint32_t IS_PAD>
__aicore__ inline void PoolGradNHWCBigCKernel<T1, T2, IS_PAD>::ForwardComputeBigC(
    __local_mem__ T1* xAddr, __local_mem__ T2* argmaxAddr)
{
    int64_t nOutputActual = BkBase::nOutputActual_;
    int64_t hArgmaxActual = BkBase::hArgmaxActual_;
    int64_t wArgmaxActual = BkBase::wArgmaxActual_;
    int64_t cLoop = (BkBase::cOutputActual_ + vlT2_ - 1) / vlT2_;
    int64_t cOutputActualAlign = cOutputActualAlign_;
    int64_t cOutputActual = BkBase::cOutputActual_;
    int64_t wInputActual = wInputActual_;
    int64_t hInputActual = hInputActual_;

    int64_t hStride = BkBase::strideH_;
    int64_t wStride = BkBase::strideW_;
    int64_t hKernel = BkBase::kernelH_;
    int64_t wKernel = BkBase::kernelW_;
    int64_t wInput = BkBase::wOutput_;

    int64_t cOutputTail = (cOutputActual % vlT2_) == 0 ? vlT2_ : (cOutputActual % vlT2_);

    for (uint16_t nIndex = 0; nIndex < nOutputActual; ++nIndex) {
        for (uint16_t cIndex = 0; cIndex < cLoop; ++cIndex) {
            uint32_t computeLoopTmp = cIndex == (cLoop - 1) ? cOutputTail : vlT2_;
            uint32_t computeLoopVL = computeLoopTmp;
            uint32_t computeLoopVLT2 = computeLoopTmp;
            __VEC_SCOPE__
            {
                AscendC::MicroAPI::RegTensor<T1> vreg0;
                AscendC::MicroAPI::RegTensor<T1> vreg1;
                AscendC::MicroAPI::RegTensor<T2> argmaxUpdateVreg;
                AscendC::MicroAPI::RegTensor<T2> argmaxResVreg;
                AscendC::MicroAPI::MaskReg neMask;
                AscendC::MicroAPI::MaskReg gtMask;
                AscendC::MicroAPI::MaskReg gtMaskT2;
                AscendC::MicroAPI::MaskReg gtMaskT4;

                AscendC::MicroAPI::MaskReg computeMaskT1 = AscendC::MicroAPI::UpdateMask<T1>(computeLoopVL);
                AscendC::MicroAPI::MaskReg computeMaskT2 = AscendC::MicroAPI::UpdateMask<T2>(computeLoopVLT2);

                for (uint16_t hIndex = 0; hIndex < static_cast<uint16_t>(hArgmaxActual); ++hIndex) {
                    for (uint16_t wIndex = 0; wIndex < static_cast<uint16_t>(wArgmaxActual); ++wIndex) {
                        int64_t argmaxOutputOffset = nIndex * hArgmaxActual * wArgmaxActual * cOutputActualAlign +
                                                     hIndex * wArgmaxActual * cOutputActualAlign +
                                                     wIndex * cOutputActualAlign + cIndex * vlT2_;

                        int64_t offsetC = cIndex * vlT2_;
                        int64_t offsetW = wIndex * wStride * cOutputActualAlign;
                        int64_t offsetH = hIndex * hStride * wInputActual * cOutputActualAlign;
                        int64_t offsetN = nIndex * hInputActual * wInputActual * cOutputActualAlign;
                        int64_t startInUb = offsetC + offsetW + offsetH + offsetN;

                        int64_t scopeHWOffset = (BkBase::hArgmaxActualStart_ + hIndex) * hStride * wInput +
                                                (BkBase::wArgmaxActualStart_ + wIndex) * wStride;

                        AscendC::MicroAPI::DataCopy(vreg0, xAddr + startInUb);
                        AscendC::MicroAPI::Duplicate(argmaxResVreg, static_cast<T2>(scopeHWOffset));

                        for (uint16_t hKernelIdx = 0; hKernelIdx < static_cast<uint16_t>(hKernel); ++hKernelIdx) {
                            for (uint16_t wKernelIdx = 0; wKernelIdx < static_cast<uint16_t>(wKernel); ++wKernelIdx) {
                                AscendC::MicroAPI::DataCopy(
                                    vreg1,
                                    xAddr + startInUb + (hKernelIdx * wInputActual + wKernelIdx) * cOutputActualAlign);

                                AscendC::MicroAPI::Compare<T1, CMPMODE::GT>(gtMask, vreg1, vreg0, computeMaskT1);
                                AscendC::MicroAPI::Compare<T1, CMPMODE::NE>(neMask, vreg1, vreg1, computeMaskT1);
                                AscendC::MicroAPI::MaskOr(gtMask, gtMask, neMask, computeMaskT1);

                                Duplicate(
                                    argmaxUpdateVreg,
                                    static_cast<T2>(scopeHWOffset + hKernelIdx * wInput + wKernelIdx));
                                if constexpr (sizeof(T2) / sizeof(T1) == DIGIT_1) {
                                    AscendC::MicroAPI::Select(argmaxResVreg, argmaxUpdateVreg, argmaxResVreg, gtMask);
                                } else if constexpr (sizeof(T2) / sizeof(T1) == DIGIT_2) {
                                    AscendC::MicroAPI::MaskUnPack(gtMaskT2, gtMask);
                                    AscendC::MicroAPI::Select(argmaxResVreg, argmaxUpdateVreg, argmaxResVreg, gtMaskT2);
                                } else {
                                    AscendC::MicroAPI::MaskUnPack(gtMaskT2, gtMask);
                                    AscendC::MicroAPI::MaskUnPack(gtMaskT4, gtMaskT2);
                                    AscendC::MicroAPI::Select(argmaxResVreg, argmaxUpdateVreg, argmaxResVreg, gtMaskT4);
                                }

                                AscendC::MicroAPI::Max(vreg0, vreg0, vreg1, computeMaskT1);
                            }
                        }

                        AscendC::MicroAPI::DataCopy(argmaxAddr + argmaxOutputOffset, argmaxResVreg, computeMaskT2);
                    }
                }
            }
        }
    }
}

template <typename T1, typename T2, const uint32_t IS_PAD>
__aicore__ inline void PoolGradNHWCBigCKernel<T1, T2, IS_PAD>::ForwardCopyInBigKernel(
    int64_t nIndex, int64_t hOrigin, int64_t wOrigin, int64_t curkH, int64_t curkW, int64_t cOffset, uint32_t cCopyLen)
{
    int64_t cOutput = BkBase::cOutput_;
    int64_t cAlign = BkBase::cOutputActualAlign_;
    int32_t wInput = static_cast<int32_t>(BkBase::wOutput_);
    int64_t hInput = BkBase::hOutput_;

    int64_t absN = BkBase::nAxisIndex_ * BkBase::nOutputInner_ + nIndex;
    int64_t gmOffset = absN * hInput * wInput * cOutput + hOrigin * wInput * cOutput + wOrigin * cOutput +
                       BkBase::cInputOffset_ + cOffset;

    LocalTensor<T1> xLocal = inputQue_.AllocTensor<T1>();
    DataCopyPadExtParams<T1> padParams = {false, 0, 0, 0};
    LoopModeParams loopParams;
    loopParams.loop1Size = curkH;
    loopParams.loop1SrcStride = wInput * cOutput * sizeof(T1);
    loopParams.loop1DstStride = curkW * cAlign * sizeof(T1);
    SetLoopModePara(loopParams, DataCopyMVType::OUT_TO_UB);
    DataCopyExtParams extParams;
    extParams.blockCount = static_cast<uint16_t>(curkW);
    extParams.blockLen = static_cast<uint32_t>(cCopyLen * sizeof(T1));
    extParams.srcStride = static_cast<uint32_t>((cOutput - cCopyLen) * sizeof(T1));
    extParams.dstStride = 0;
    DataCopyPad(xLocal, xGm_[gmOffset], extParams, padParams);
    ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
    inputQue_.EnQue(xLocal);
}

template <typename T1, typename T2, const uint32_t IS_PAD>
__aicore__ inline void PoolGradNHWCBigCKernel<T1, T2, IS_PAD>::BigKernelProcessChunkBigC(
    int64_t nIndex, int64_t chunkHOrigin, int64_t chunkWOrigin, int64_t chunkH, int64_t chunkW, int64_t cOffset,
    uint32_t cLoopCount, __local_mem__ T1* mergeMaxAddr, __local_mem__ T2* mergeArgmaxAddr)
{
    ForwardCopyInBigKernel(nIndex, chunkHOrigin, chunkWOrigin, chunkH, chunkW, cOffset, cLoopCount);

    LocalTensor<T1> xIn = inputQue_.DeQue<T1>();
    __local_mem__ T1* xAddr = (__local_mem__ T1*)xIn.GetPhyAddr();

    int64_t cAlign = BkBase::cOutputActualAlign_;
    int32_t wInput = static_cast<int32_t>(BkBase::wOutput_);

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<T1> maxVal;
        MicroAPI::RegTensor<T1> curVal;
        MicroAPI::RegTensor<T2> argmaxUpdate;
        MicroAPI::RegTensor<T2> argmaxRes;
        MicroAPI::MaskReg gtMask;
        MicroAPI::MaskReg neMask;

        uint32_t countT1 = cLoopCount;
        uint32_t countT2 = cLoopCount;
        MicroAPI::MaskReg computeT1 = MicroAPI::UpdateMask<T1>(countT1);
        MicroAPI::MaskReg computeT2 = MicroAPI::UpdateMask<T2>(countT2);

        MicroAPI::DataCopy(maxVal, mergeMaxAddr);
        MicroAPI::DataCopy(argmaxRes, mergeArgmaxAddr);

        for (uint16_t kh = 0; kh < static_cast<uint16_t>(chunkH); ++kh) {
            for (uint16_t kw = 0; kw < static_cast<uint16_t>(chunkW); ++kw) {
                int64_t ubOffset = (kh * chunkW + kw) * cAlign;
                MicroAPI::DataCopy(curVal, xAddr + ubOffset);

                MicroAPI::Compare<T1, CMPMODE::GT>(gtMask, curVal, maxVal, computeT1);
                MicroAPI::Compare<T1, CMPMODE::NE>(neMask, curVal, curVal, computeT1);
                MicroAPI::MaskOr(gtMask, gtMask, neMask, computeT1);

                MicroAPI::Duplicate(argmaxUpdate, static_cast<T2>((chunkHOrigin + kh) * wInput + chunkWOrigin + kw));

                if constexpr (sizeof(T2) / sizeof(T1) == DIGIT_1) {
                    MicroAPI::Select(argmaxRes, argmaxUpdate, argmaxRes, gtMask);
                } else if constexpr (sizeof(T2) / sizeof(T1) == DIGIT_2) {
                    MicroAPI::MaskReg gtMaskT2;
                    MicroAPI::MaskUnPack(gtMaskT2, gtMask);
                    MicroAPI::Select(argmaxRes, argmaxUpdate, argmaxRes, gtMaskT2);
                } else {
                    MicroAPI::MaskReg gtMaskT2;
                    MicroAPI::MaskReg gtMaskT4;
                    MicroAPI::MaskUnPack(gtMaskT2, gtMask);
                    MicroAPI::MaskUnPack(gtMaskT4, gtMaskT2);
                    MicroAPI::Select(argmaxRes, argmaxUpdate, argmaxRes, gtMaskT4);
                }

                MicroAPI::Max(maxVal, maxVal, curVal, computeT1);
            }
        }

        MicroAPI::DataCopy(mergeMaxAddr, maxVal, computeT1);
        MicroAPI::DataCopy(mergeArgmaxAddr, argmaxRes, computeT2);
    }

    inputQue_.FreeTensor(xIn);
}

template <typename T1, typename T2, const uint32_t IS_PAD>
__aicore__ inline void PoolGradNHWCBigCKernel<T1, T2, IS_PAD>::ForwardComputeBigKernelBigC()
{
    int64_t kH = BkBase::kernelH_;
    int64_t kW = BkBase::kernelW_;
    int64_t hStride = BkBase::strideH_;
    int64_t wStride = BkBase::strideW_;
    int32_t wInput = static_cast<int32_t>(BkBase::wOutput_);
    int64_t hInput = BkBase::hOutput_;
    uint16_t hArgmaxActual = static_cast<uint16_t>(BkBase::hArgmaxActual_);
    uint16_t wArgmaxActual = static_cast<uint16_t>(BkBase::wArgmaxActual_);
    uint16_t nOutputActual = static_cast<uint16_t>(BkBase::nOutputActual_);
    int64_t cOutputActual = BkBase::cOutputActual_;
    int64_t cAlign = BkBase::cOutputActualAlign_;
    int64_t padH = BkBase::padH_;
    int64_t padW = BkBase::padW_;

    int64_t cLoop = (cOutputActual + vlT2_ - 1) / vlT2_;
    int64_t cOutputTail = (cOutputActual % vlT2_) == 0 ? vlT2_ : (cOutputActual % vlT2_);

    int64_t inUbElements = inputBufferSize_ / sizeof(T1);
    int64_t maxChunkHW = inUbElements / cAlign;

    LocalTensor<T2> argmaxLocal = BkBase::argmaxBuf_.template Get<T2>();
    __local_mem__ T2* argmaxAddr = (__local_mem__ T2*)argmaxLocal.GetPhyAddr();

    LocalTensor<uint8_t> mergeRaw = mergeBuf_.template Get<uint8_t>();
    __local_mem__ uint8_t* mergeBase = (__local_mem__ uint8_t*)mergeRaw.GetPhyAddr();
    __local_mem__ T1* mergeMaxAddr = (__local_mem__ T1*)mergeBase;
    __local_mem__ T2* mergeArgmaxAddr = (__local_mem__ T2*)(mergeBase + mergeMaxBytes_);

    for (uint16_t nIndex = 0; nIndex < nOutputActual; ++nIndex) {
        for (uint16_t cIndex = 0; cIndex < static_cast<uint16_t>(cLoop); ++cIndex) {
            uint32_t cLoopCount = cIndex == (cLoop - 1) ? static_cast<uint32_t>(cOutputTail) : vlT2_;
            int64_t cOffset = cIndex * vlT2_;

            for (uint16_t hIndex = 0; hIndex < hArgmaxActual; ++hIndex) {
                for (uint16_t wIndex = 0; wIndex < wArgmaxActual; ++wIndex) {
                    int64_t hOutGlobal = BkBase::hArgmaxActualStart_ + hIndex;
                    int64_t wOutGlobal = BkBase::wArgmaxActualStart_ + wIndex;

                    int64_t hOrigin = hOutGlobal * hStride - padH;
                    int64_t wOrigin = wOutGlobal * wStride - padW;

                    int64_t curkH = kH;
                    int64_t curkW = kW;
                    if (hOrigin < 0) {
                        curkH += hOrigin;
                        hOrigin = 0;
                    }
                    if (hOrigin + curkH > hInput) {
                        curkH = hInput - hOrigin;
                    }
                    if (wOrigin < 0) {
                        curkW += wOrigin;
                        wOrigin = 0;
                    }
                    if (wOrigin + curkW > BkBase::wOutput_) {
                        curkW = BkBase::wOutput_ - wOrigin;
                    }

                    __VEC_SCOPE__
                    {
                        MicroAPI::RegTensor<T1> initMax;
                        MicroAPI::RegTensor<T2> initArgmax;
                        MicroAPI::MaskReg computeT1 = MicroAPI::UpdateMask<T1>(cLoopCount);
                        MicroAPI::MaskReg computeT2 = MicroAPI::UpdateMask<T2>(cLoopCount);

                        DuplicateNegInfReg<T1>(initMax);
                        MicroAPI::Duplicate(initArgmax, static_cast<T2>(0));
                        MicroAPI::DataCopy(mergeMaxAddr, initMax, computeT1);
                        MicroAPI::DataCopy(mergeArgmaxAddr, initArgmax, computeT2);
                    }

                    if (curkH <= 0 || curkW <= 0) {
                        __VEC_SCOPE__
                        {
                            MicroAPI::RegTensor<T2> zeroArgmax;
                            MicroAPI::MaskReg computeT2 = MicroAPI::UpdateMask<T2>(cLoopCount);
                            MicroAPI::Duplicate(zeroArgmax, static_cast<T2>(0));
                            int64_t argmaxOffset =
                                static_cast<int64_t>(nIndex) * hArgmaxActual * wArgmaxActual * cAlign +
                                static_cast<int64_t>(hIndex) * wArgmaxActual * cAlign +
                                static_cast<int64_t>(wIndex) * cAlign + cOffset;
                            MicroAPI::DataCopy(argmaxAddr + argmaxOffset, zeroArgmax, computeT2);
                        }
                        continue;
                    }

                    int64_t neededHW = curkH * curkW;
                    if (neededHW <= maxChunkHW) {
                        BigKernelProcessChunkBigC(
                            nIndex, hOrigin, wOrigin, curkH, curkW, cOffset, cLoopCount, mergeMaxAddr, mergeArgmaxAddr);
                    } else if (curkW <= maxChunkHW) {
                        int64_t hFactor = maxChunkHW / curkW;
                        int64_t hLoops = (curkH + hFactor - 1) / hFactor;
                        int64_t hTail = curkH - (hLoops - 1) * hFactor;
                        for (int64_t hLoop = 0; hLoop < hLoops; ++hLoop) {
                            int64_t curhFactor = (hLoop == hLoops - 1) ? hTail : hFactor;
                            BigKernelProcessChunkBigC(
                                nIndex, hOrigin + hLoop * hFactor, wOrigin, curhFactor, curkW, cOffset, cLoopCount,
                                mergeMaxAddr, mergeArgmaxAddr);
                        }
                    } else {
                        int64_t wFactor = maxChunkHW;
                        int64_t wLoops = (curkW + wFactor - 1) / wFactor;
                        int64_t wTail = curkW - (wLoops - 1) * wFactor;
                        for (int64_t hLoop = 0; hLoop < curkH; ++hLoop) {
                            for (int64_t wLoop = 0; wLoop < wLoops; ++wLoop) {
                                int64_t curwFactor = (wLoop == wLoops - 1) ? wTail : wFactor;
                                BigKernelProcessChunkBigC(
                                    nIndex, hOrigin + hLoop, wOrigin + wLoop * wFactor, 1, curwFactor, cOffset,
                                    cLoopCount, mergeMaxAddr, mergeArgmaxAddr);
                            }
                        }
                    }

                    __VEC_SCOPE__
                    {
                        MicroAPI::RegTensor<T2> argmaxRes;
                        MicroAPI::MaskReg computeT2 = MicroAPI::UpdateMask<T2>(cLoopCount);

                        MicroAPI::DataCopy(argmaxRes, mergeArgmaxAddr);

                        if constexpr (IS_PAD == 1) {
                            MicroAPI::RegTensor<T2> padHReg;
                            MicroAPI::Duplicate(padHReg, static_cast<T2>(padH));
                            MicroAPI::RegTensor<T2> wInputReg;
                            MicroAPI::Duplicate(wInputReg, static_cast<T2>(wInput));
                            MicroAPI::RegTensor<T2> tmp;

                            MicroAPI::Div(tmp, argmaxRes, wInputReg, computeT2);
                            MicroAPI::RegTensor<T2> argmaxH;
                            MicroAPI::Duplicate(argmaxH, static_cast<T2>(0));
                            MicroAPI::Sub(argmaxH, tmp, padHReg, computeT2);

                            MicroAPI::RegTensor<T2> argmaxW;
                            MicroAPI::Muls(argmaxW, argmaxH, wInput, computeT2);
                            MicroAPI::Sub(argmaxW, argmaxRes, argmaxW, computeT2);
                            MicroAPI::Sub(argmaxW, argmaxW, padHReg, computeT2);

                            MicroAPI::RegTensor<T2> zeroReg;
                            MicroAPI::Duplicate(zeroReg, static_cast<T2>(0));
                            MicroAPI::MaskReg hMask;
                            MicroAPI::Compare<T2, CMPMODE::GE>(hMask, argmaxH, zeroReg, computeT2);
                            MicroAPI::Select(argmaxH, argmaxH, zeroReg, hMask);
                            MicroAPI::MaskReg wMask;
                            MicroAPI::Compare<T2, CMPMODE::GE>(wMask, argmaxW, zeroReg, computeT2);
                            MicroAPI::Select(argmaxW, argmaxW, zeroReg, wMask);

                            MicroAPI::Muls(argmaxRes, argmaxH, wInput, computeT2);
                            MicroAPI::Add(argmaxRes, argmaxRes, argmaxW, computeT2);
                        }

                        int64_t argmaxOffset = static_cast<int64_t>(nIndex) * hArgmaxActual * wArgmaxActual * cAlign +
                                               static_cast<int64_t>(hIndex) * wArgmaxActual * cAlign +
                                               static_cast<int64_t>(wIndex) * cAlign + cOffset;
                        MicroAPI::DataCopy(argmaxAddr + argmaxOffset, argmaxRes, computeT2);
                    }
                }
            }
        }
    }
}

template <typename T1, typename T2, const uint32_t IS_PAD>
__aicore__ inline void PoolGradNHWCBigCKernel<T1, T2, IS_PAD>::SmallKernelForward()
{
    ForwardCopyInSmall();

    LocalTensor<T1> xLocal = inputQue_.DeQue<T1>();
    LocalTensor<T2> argmaxLocal = BkBase::argmaxBuf_.template Get<T2>();

    __local_mem__ T1* xAddr = (__local_mem__ T1*)xLocal.GetPhyAddr();
    __local_mem__ T2* argmaxAddr = (__local_mem__ T2*)argmaxLocal.GetPhyAddr();

    Duplicate(argmaxLocal, T2(0), BkBase::argmaxBufferSize_ / sizeof(T2));
    ForwardComputeBigC(xAddr, argmaxAddr);

    inputQue_.FreeTensor(xLocal);
}

template <typename T1, typename T2, const uint32_t IS_PAD>
__aicore__ inline void PoolGradNHWCBigCKernel<T1, T2, IS_PAD>::BigKernelForward()
{
    LocalTensor<T2> argmaxLocal = BkBase::argmaxBuf_.template Get<T2>();
    Duplicate(argmaxLocal, T2(0), BkBase::argmaxBufferSize_ / sizeof(T2));
    ForwardComputeBigKernelBigC();
}

template <typename T1, typename T2, const uint32_t IS_PAD>
__aicore__ inline void PoolGradNHWCBigCKernel<T1, T2, IS_PAD>::Backward()
{
    BackwardCopyIn();

    LocalTensor<T1> gradLocal = BkBase::gradQue_.template DeQue<T1>();
    LocalTensor<T2> argmaxLocal = BkBase::argmaxBuf_.template Get<T2>();

    __local_mem__ T1* gradAddr = (__local_mem__ T1*)gradLocal.GetPhyAddr();
    __local_mem__ T2* argmaxAddr = (__local_mem__ T2*)argmaxLocal.GetPhyAddr();

    uint32_t calCount = BkBase::outputBufferSize_ / sizeof(computeType);
    LocalTensor<computeType> yLocal = BkBase::outputQue_.template AllocTensor<computeType>();
    Duplicate(yLocal, computeType(0), calCount);
    __local_mem__ computeType* yAddr = (__local_mem__ computeType*)yLocal.GetPhyAddr();

    BkBase::BackwardCompute(yAddr, gradAddr, argmaxAddr);

    if constexpr (std::negation<std::is_same<T1, float>>::value) {
        Cast(yLocal.ReinterpretCast<T1>(), yLocal, RoundMode::CAST_RINT, calCount);
    }
    BkBase::outputQue_.EnQue(yLocal);
    BkBase::gradQue_.FreeTensor(gradLocal);
}

template <typename T1, typename T2, const uint32_t IS_PAD>
__aicore__ inline void PoolGradNHWCBigCKernel<T1, T2, IS_PAD>::Process()
{
    if (BkBase::blockIdx_ >= BkBase::usedCoreNum_) {
        return;
    }
    BkBase::curCoreProcessNum_ =
        (BkBase::blockIdx_ + 1 == BkBase::usedCoreNum_) ? BkBase::tailCoreProcessNum_ : BkBase::normalCoreProcessNum_;

    for (int64_t loopNum = 0; loopNum < BkBase::curCoreProcessNum_; loopNum++) {
        BkBase::ScalarCompute(loopNum);
        if (BkBase::hArgmaxActual_ <= 0 || BkBase::wArgmaxActual_ <= 0) {
            BkBase::ProcessNoArgmaxBlock();
            continue;
        }

        hInputActual_ = BkBase::hInputActual_;
        wInputActual_ = BkBase::wInputActual_;
        cOutputActualAlign_ = BkBase::cOutputActualAlign_;

        int64_t kernelSize = BkBase::kernelH_ * BkBase::kernelW_ * BkBase::cOutputActual_;
        if (kernelSize > BIG_KERNEL_THRESHOLD) {
            BigKernelForward();
        } else {
            SmallKernelForward();
        }

        Backward();
        BkBase::CopyOut();
    }
};

} // namespace MaxPoolGradNHWCBigCKernelNameSpace
#endif // MAX_POOL_GRAD_NHWC_BIG_C_KERNEL_H_
