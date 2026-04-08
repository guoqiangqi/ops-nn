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
#include "../../../pool_grad_common/op_kernel/arch35/max_pool_grad_with_argmax_base_common.h"
#include "max_pool_grad_nhwc_backward_base.h"
#include "../../max_pool_with_argmax_v3/op_kernel/arch35/max_pool_with_argmax_v3_base.h"

namespace MaxPoolGradNHWCBigCKernelNameSpace {
using namespace AscendC;
using Base = MaxPoolGradNHWCBackwardBaseNameSpace::MaxPoolGradNHWCBackwardBase;
using NHWCTilingData = MaxPoolGradWithArgmaxNHWCNameSpace::MaxPoolGradWithArgmaxNHWCTilingCommonData;
using MaxPoolGradNHWCBackwardBaseNameSpace::HELP_BUFFER;

constexpr int32_t BK_BUFFER_NUM = 2;
constexpr int64_t DIGIT_1 = 1;
constexpr int64_t DIGIT_2 = 2;

template <typename T1, typename T2, const uint32_t IS_PAD>
class PoolGradNHWCBigCKernel : public MaxPoolGradNHWCBackwardBaseNameSpace::MaxPoolGradNHWCBackwardBase<T1, T2, T2, 0> {
    using BkBase = MaxPoolGradNHWCBackwardBaseNameSpace::MaxPoolGradNHWCBackwardBase<T1, T2, T2, 0>;

public:
    __aicore__ inline PoolGradNHWCBigCKernel(TPipe& pipeIn, const NHWCTilingData& tilingData)
        : pipe_(pipeIn), tilingData_(tilingData)
    {}

    __aicore__ inline void Init(GM_ADDR orig_x, GM_ADDR orig_y, GM_ADDR grads, GM_ADDR y);
    __aicore__ inline void Process();
    __aicore__ inline void Forward();
    __aicore__ inline void Backward();

    __aicore__ inline void ForwardCopyIn();
    __aicore__ inline void BackwardCopyIn();
    __aicore__ inline void ForwardComputeBigC(__local_mem__ T1* xAddr, __local_mem__ T2* argmaxAddr);

    TPipe& pipe_;
    const NHWCTilingData& tilingData_;
    TQue<QuePosition::VECIN, BK_BUFFER_NUM> inputQue_;

    GlobalTensor<T1> xGm_;

    int64_t hInputActual_ = 0;
    int64_t wInputActual_ = 0;
    int64_t cOutputActualAlign_ = 0;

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
    int64_t inputBufferSize = BkBase::nOutputInner_ * hInputInner * wInputInner * cOutputInnerAligned * sizeof(T1);
    pipe_.InitBuffer(inputQue_, BK_BUFFER_NUM, inputBufferSize);
    pipe_.InitBuffer(BkBase::outputQue_, BK_BUFFER_NUM, BkBase::outputBufferSize_);
    pipe_.InitBuffer(BkBase::gradQue_, BK_BUFFER_NUM, BkBase::gradBufferSize_);
    pipe_.InitBuffer(BkBase::argmaxBuf_, BkBase::argmaxBufferSize_);
    pipe_.InitBuffer(BkBase::helpBuf_, HELP_BUFFER);
}

template <typename T1, typename T2, const uint32_t IS_PAD>
__aicore__ inline void PoolGradNHWCBigCKernel<T1, T2, IS_PAD>::ForwardCopyIn()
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
    LocalTensor<T1> gradLocal = BkBase::gradQue_.AllocTensor<T1>();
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
__aicore__ inline void PoolGradNHWCBigCKernel<T1, T2, IS_PAD>::Forward()
{
    ForwardCopyIn();

    LocalTensor<T1> xLocal = inputQue_.DeQue<T1>();
    LocalTensor<T2> argmaxLocal = BkBase::argmaxBuf_.Get<T2>();

    __local_mem__ T1* xAddr = (__local_mem__ T1*)xLocal.GetPhyAddr();
    __local_mem__ T2* argmaxAddr = (__local_mem__ T2*)argmaxLocal.GetPhyAddr();

    Duplicate(argmaxLocal, T2(0), BkBase::argmaxBufferSize_ / sizeof(T2));
    ForwardComputeBigC(xAddr, argmaxAddr);

    inputQue_.FreeTensor(xLocal);
}

template <typename T1, typename T2, const uint32_t IS_PAD>
__aicore__ inline void PoolGradNHWCBigCKernel<T1, T2, IS_PAD>::Backward()
{
    BackwardCopyIn();

    LocalTensor<T1> gradLocal = BkBase::gradQue_.DeQue<T1>();
    LocalTensor<T2> argmaxLocal = BkBase::argmaxBuf_.Get<T2>();

    __local_mem__ T1* gradAddr = (__local_mem__ T1*)gradLocal.GetPhyAddr();
    __local_mem__ T2* argmaxAddr = (__local_mem__ T2*)argmaxLocal.GetPhyAddr();

    uint32_t calCount = BkBase::outputBufferSize_ / sizeof(computeType);
    LocalTensor<computeType> yLocal = BkBase::outputQue_.AllocTensor<computeType>();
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

        Forward();
        Backward();
        BkBase::CopyOut();
    }
}

} // namespace MaxPoolGradNHWCBigCKernelNameSpace
#endif // MAX_POOL_GRAD_NHWC_BIG_C_KERNEL_H_
