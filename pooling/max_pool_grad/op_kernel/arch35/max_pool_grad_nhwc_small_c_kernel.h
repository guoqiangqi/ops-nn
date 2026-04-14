/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MAX_POOL_GRAD_NHWC_SMALL_C_KERNEL_H_
#define MAX_POOL_GRAD_NHWC_SMALL_C_KERNEL_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "max_pool_grad_struct.h"
#include "../inc/platform.h"
#include "../pool_grad_common/arch35/max_pool_grad_with_argmax_base_common.h"
#include "../pool_grad_common/arch35/max_pool_grad_with_argmax_nhwc_kernel_common.h"
#include "max_pool_grad_nhwc_backward_base.h"
#include "../max_pool_with_argmax_v3/arch35/max_pool_with_argmax_v3_base.h"

namespace MaxPoolGradNHWCSmallCKernelNameSpace {
using namespace AscendC;
using NHWCTilingData = MaxPoolGradWithArgmaxNHWCNameSpace::MaxPoolGradWithArgmaxNHWCTilingCommonData;
using MaxPoolGradNHWCBackwardBaseNameSpace::HELP_BUFFER;
using MaxPoolGradWithArgmaxNHWCNameSpace::DoMulCNhwc;
using MaxPoolGradWithArgmaxNHWCNameSpace::DoSingleCNhwc;
using MaxPoolGradWithArgmaxNHWCNameSpace::Gen3DIndexOne;
using MaxPoolGradWithArgmaxNHWCNameSpace::GenInitial3DIndices;

constexpr int32_t BK_BUFFER_NUM = 2;
constexpr int64_t RATIO = 2;
constexpr int64_t DOUBLE = 2;
constexpr int64_t BIG_KERNEL_THRESHOLD = 512;

constexpr AscendC::MicroAPI::CastTrait castTraitU32U16 = {
    AscendC::MicroAPI::RegLayout::ZERO,
    AscendC::MicroAPI::SatMode::NO_SAT,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    RoundMode::CAST_RINT,
};

template <typename T1, typename T2, const uint32_t IS_PAD>
__aicore__ inline void NHWCForwardGatherImpl(
    __local_mem__ T1* xAddr, __local_mem__ T2* argmaxAddr, uint16_t kH, uint16_t kW, uint32_t rowStrideInUb,
    uint16_t alignedC, int32_t gatterIndexOffset, MicroAPI::RegTensor<uint32_t>& gatterStartIdx, int32_t count,
    MicroAPI::RegTensor<T2>& argmaxHStart, MicroAPI::RegTensor<T2>& argmaxWStart, T2 argmaxHOffset, T2 argmaxWOffset,
    MicroAPI::RegTensor<uint32_t>& scatterStartIdx, int32_t scatterOffset, int32_t padH, int32_t padW, int32_t wInput)
{
    MicroAPI::RegTensor<T1> vd0;
    MicroAPI::RegTensor<T1> vd1;
    MicroAPI::RegTensor<uint32_t> gatterIndexReg;
    MicroAPI::RegTensor<uint32_t> scatterIndexReg;
    MicroAPI::RegTensor<uint16_t> gatterIdxU16Reg;
    MicroAPI::RegTensor<uint16_t> scatterIdxU16Reg;

    MicroAPI::RegTensor<T2> argmaxUpdateHVreg;
    MicroAPI::RegTensor<T2> argmaxUpdateWVreg;
    MicroAPI::RegTensor<T2> argmaxHRes;
    MicroAPI::RegTensor<T2> argmaxWRes;

    MicroAPI::MaskReg neMask;
    MicroAPI::MaskReg gtMask;
    MicroAPI::MaskReg gtMaskT2;
    MicroAPI::MaskReg gtMaskT4;

    DuplicateNegInfReg<T1>(vd0);

    uint32_t numT1 = count;
    uint32_t numT2 = count;

    MicroAPI::MaskReg computeT1 = MicroAPI::UpdateMask<T1>(numT1);
    MicroAPI::MaskReg computeT2 = MicroAPI::UpdateMask<T2>(numT2);
    uint32_t numU32 = static_cast<uint32_t>(count);
    MicroAPI::MaskReg computeU32 = MicroAPI::UpdateMask<uint32_t>(numU32);
    MicroAPI::MaskReg maskAllU32 = MicroAPI::CreateMask<uint32_t, MicroAPI::MaskPattern::ALL>();

    MicroAPI::Adds(argmaxHRes, argmaxHStart, argmaxHOffset, computeT2);
    MicroAPI::Adds(argmaxWRes, argmaxWStart, argmaxWOffset, computeT2);

    for (uint16_t hIdx = 0; hIdx < kH; hIdx++) {
        int32_t hKernelOffset = hIdx * rowStrideInUb;
        T2 argmaxHKernelOffset = hIdx + argmaxHOffset;

        for (uint16_t wIdx = 0; wIdx < kW; wIdx++) {
            int32_t wKernelOffset = wIdx * alignedC;
            T2 argmaxWKernelOffset = wIdx + argmaxWOffset;

            int32_t gatterIndexOffsetTotal = gatterIndexOffset + hKernelOffset + wKernelOffset;
            MicroAPI::Adds(gatterIndexReg, gatterStartIdx, gatterIndexOffsetTotal, computeU32);

            if constexpr (std::is_same<T1, float>::value) {
                static_assert(std::is_same_v<MicroAPI::RegTensor<uint32_t>::ActualT, uint32_t>, "index type check");
                MicroAPI::DataCopyGather<
                    float, float, MicroAPI::DefaultType, MicroAPI::RegTensor<T1>, MicroAPI::RegTensor<uint32_t>>(
                    vd1, xAddr, gatterIndexReg, computeT1);
            } else {
                AscendC::MicroAPI::Cast<uint16_t, uint32_t, castTraitU32U16>(
                    gatterIdxU16Reg, gatterIndexReg, computeU32);
                AscendC::MicroAPI::Pack(gatterIdxU16Reg, (AscendC::MicroAPI::RegTensor<uint32_t>&)gatterIdxU16Reg);
                AscendC::MicroAPI::DataCopyGather(vd1, xAddr, gatterIdxU16Reg, computeT1);
            }

            AscendC::MicroAPI::Compare<T1, CMPMODE::GT>(gtMask, vd1, vd0, computeT1);
            AscendC::MicroAPI::Compare<T1, CMPMODE::NE>(neMask, vd1, vd1, computeT1);
            AscendC::MicroAPI::MaskOr(gtMask, gtMask, neMask, computeT1);

            MicroAPI::Adds(argmaxUpdateHVreg, argmaxHStart, argmaxHKernelOffset, computeT2);
            MicroAPI::Adds(argmaxUpdateWVreg, argmaxWStart, argmaxWKernelOffset, computeT2);
            if constexpr (sizeof(T2) / sizeof(T1) == 1) {
                AscendC::MicroAPI::Select(argmaxHRes, argmaxUpdateHVreg, argmaxHRes, gtMask);
                AscendC::MicroAPI::Select(argmaxWRes, argmaxUpdateWVreg, argmaxWRes, gtMask);
            } else if constexpr (sizeof(T2) / sizeof(T1) == DOUBLE) {
                AscendC::MicroAPI::MaskUnPack(gtMaskT2, gtMask);
                AscendC::MicroAPI::Select(argmaxHRes, argmaxUpdateHVreg, argmaxHRes, gtMaskT2);
                AscendC::MicroAPI::Select(argmaxWRes, argmaxUpdateWVreg, argmaxWRes, gtMaskT2);
            } else {
                AscendC::MicroAPI::MaskUnPack(gtMaskT2, gtMask);
                AscendC::MicroAPI::MaskUnPack(gtMaskT4, gtMaskT2);
                AscendC::MicroAPI::Select(argmaxHRes, argmaxUpdateHVreg, argmaxHRes, gtMaskT4);
                AscendC::MicroAPI::Select(argmaxWRes, argmaxUpdateWVreg, argmaxWRes, gtMaskT4);
            }

            // MicroAPI::Max(vd0, vd0, vd1, computeT1);
            MicroAPI::Max(vd0, vd1, vd0, computeT1); // wsunmoon
        }
    }

    if constexpr (IS_PAD == 1) {
        MicroAPI::Adds(argmaxHRes, argmaxHRes, -padH, computeT2);
        MicroAPI::Adds(argmaxWRes, argmaxWRes, -padW, computeT2);

        MicroAPI::MaskReg hMask;
        MicroAPI::MaskReg wMask;
        MicroAPI::RegTensor<T2> argmaxZero;
        AscendC::MicroAPI::Duplicate(argmaxZero, 0);

        AscendC::MicroAPI::Compare<T2, CMPMODE::GE>(hMask, argmaxHRes, argmaxZero, computeT2);
        AscendC::MicroAPI::Select(argmaxHRes, argmaxHRes, argmaxZero, hMask);
        AscendC::MicroAPI::Compare<T2, CMPMODE::GE>(wMask, argmaxWRes, argmaxZero, computeT2);
        AscendC::MicroAPI::Select(argmaxWRes, argmaxWRes, argmaxZero, wMask);
    }

    MicroAPI::RegTensor<T2> argmaxRes;
    MicroAPI::Muls(argmaxRes, argmaxHRes, wInput, computeT2);
    MicroAPI::Add(argmaxRes, argmaxRes, argmaxWRes, computeT2);

    MicroAPI::Adds(scatterIndexReg, scatterStartIdx, scatterOffset, computeU32);
    AscendC::MicroAPI::DataCopyScatter(argmaxAddr, argmaxRes, scatterIndexReg, computeT2);
}

template <typename T1, typename T2, const uint32_t IS_PAD = 0>
class PoolGradNHWCSmallCKernel
    : public MaxPoolGradNHWCBackwardBaseNameSpace::MaxPoolGradNHWCBackwardBase<T1, T2, T2, 0> {
    using BkBase = MaxPoolGradNHWCBackwardBaseNameSpace::MaxPoolGradNHWCBackwardBase<T1, T2, T2, 0>;

public:
    __aicore__ inline PoolGradNHWCSmallCKernel(TPipe& pipeIn, const NHWCTilingData& tilingData)
        : pipe_(pipeIn), tilingData_(tilingData)
    {}

    __aicore__ inline void Init(GM_ADDR orig_x, GM_ADDR orig_y, GM_ADDR grads, GM_ADDR y);
    __aicore__ inline void Process();
    __aicore__ inline void SmallKernelForward();
    __aicore__ inline void BigKernelForward();
    __aicore__ inline void Backward();

    __aicore__ inline void ForwardCopyInSmall();
    __aicore__ inline void BackwardCopyIn();
    __aicore__ inline void ForwardComputeSmallKernel();

    __aicore__ inline void ForwardCopyInBigKernel(
        int64_t nIndex, int64_t hOrigin, int64_t wOrigin, int64_t curkH, int64_t curkW);
    __aicore__ inline void BigKernelProcessChunk(
        int64_t nIndex, int64_t chunkHOrigin, int64_t chunkWOrigin, int64_t chunkH, int64_t chunkW,
        __local_mem__ T1* mergeMaxAddr, __local_mem__ T2* mergeArgmaxHAddr, __local_mem__ T2* mergeArgmaxWAddr);
    __aicore__ inline void ForwardComputeBigKernel();

    __aicore__ inline void ForwardComputeSingleRow(__local_mem__ T1* xAddr, __local_mem__ T2* argmaxAddr);
    __aicore__ inline void ForwardComputeMultiRow(__local_mem__ T1* xAddr, __local_mem__ T2* argmaxAddr);
    __aicore__ inline void ForwardComputeMultiBatch(__local_mem__ T1* xAddr, __local_mem__ T2* argmaxAddr);
    __aicore__ inline void ForwardComputeMultiRowForInt64(__local_mem__ T1* xAddr, __local_mem__ T2* argmaxAddr,  __local_mem__ uint32_t* helpAddr);
    __aicore__ inline void ForwardComputeMultiBatchForInt64(__local_mem__ T1* xAddr, __local_mem__ T2* argmaxAddr,  __local_mem__ uint32_t* helpAddr);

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
    int64_t mergeArgmaxHBytes_ = 0;

    constexpr static int32_t BLOCK_SIZE = platform::GetUbBlockSize();
    constexpr static int32_t V_REG_SIZE = platform::GetVRegSize();
    constexpr static int64_t MAX_DATA_NUM_IN_ONE_BLOCK = BLOCK_SIZE / sizeof(T1);
    constexpr static uint16_t vlT2_ = platform::GetVRegSize() / sizeof(T2);
};

template <typename T1, typename T2, const uint32_t IS_PAD>
__aicore__ inline void PoolGradNHWCSmallCKernel<T1, T2, IS_PAD>::Init(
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

    int64_t bigKernelBufSize = BkBase::kernelH_ * BkBase::kernelW_ * cOutputInnerAligned * sizeof(T1);
    int64_t smallKernelBufSize = BkBase::nOutputInner_ * hInputInner * wInputInner * cOutputInnerAligned * sizeof(T1);
    inputBufferSize_ = (bigKernelBufSize > smallKernelBufSize) ? bigKernelBufSize : smallKernelBufSize;

    constexpr int64_t VREG_BYTES = platform::GetVRegSize();
    mergeMaxBytes_ = ((cOutputInnerAligned * sizeof(T1) + VREG_BYTES - 1) / VREG_BYTES) * VREG_BYTES;
    mergeArgmaxHBytes_ = ((cOutputInnerAligned * sizeof(T2) + VREG_BYTES - 1) / VREG_BYTES) * VREG_BYTES;

    pipe_.InitBuffer(inputQue_, BK_BUFFER_NUM, inputBufferSize_);
    pipe_.InitBuffer(mergeBuf_, mergeMaxBytes_ + 2 * mergeArgmaxHBytes_);
    pipe_.InitBuffer(BkBase::outputQue_, BK_BUFFER_NUM, BkBase::outputBufferSize_);
    pipe_.InitBuffer(BkBase::gradQue_, BK_BUFFER_NUM, BkBase::gradBufferSize_);
    pipe_.InitBuffer(BkBase::argmaxBuf_, BkBase::argmaxBufferSize_);
    pipe_.InitBuffer(BkBase::helpBuf_, HELP_BUFFER);
}

template <typename T1, typename T2, const uint32_t IS_PAD>
__aicore__ inline void PoolGradNHWCSmallCKernel<T1, T2, IS_PAD>::ForwardCopyInSmall()
{
    hInputActual_ = BkBase::hInputActual_;
    wInputActual_ = BkBase::wInputActual_;
    cOutputActualAlign_ = BkBase::cOutputActualAlign_;

    LocalTensor<T1> xLocal = inputQue_.AllocTensor<T1>();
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
    DataCopyExtParams copyInParam = {
        static_cast<uint16_t>(wInputActual_), static_cast<uint32_t>(BkBase::cOutputActual_ * sizeof(T1)),
        static_cast<uint32_t>((cOutput - BkBase::cOutputActual_) * sizeof(T1)), 0, 0};
    DataCopyPad(xLocal, xGm_[xGmOffset], copyInParam, paramsT1);
    ResetLoopModePara(DataCopyMVType::OUT_TO_UB);

    inputQue_.EnQue(xLocal);
}

template <typename T1, typename T2, const uint32_t IS_PAD>
__aicore__ inline void PoolGradNHWCSmallCKernel<T1, T2, IS_PAD>::BackwardCopyIn()
{
    LocalTensor<T1> gradLocal = BkBase::gradQue_.template AllocTensor<T1>();
    int64_t cOutputActual = BkBase::cOutputActual_;
    int64_t nOutputActual = BkBase::nOutputActual_;
    int64_t hArgmaxActual = BkBase::hArgmaxActual_;
    int64_t wArgmaxActual = BkBase::wArgmaxActual_;
    int64_t cOutput = BkBase::cOutput_;
    int64_t argmaxPlaneSize = BkBase::hArgmax_ * BkBase::wArgmax_;
    int64_t gradGmOffset = BkBase::nOutputArgmaxOffset_ + BkBase::hAxisArgmaxOffset_ + BkBase::wAxisArgmaxOffset_ +
                           BkBase::cAxisArgmaxOffset_;

    DataCopyPadExtParams<T1> paramsT1 = {false, 0, 0, 0};
    LoopModeParams loopParamsGrad;
    loopParamsGrad.loop2Size = nOutputActual;
    loopParamsGrad.loop2SrcStride = argmaxPlaneSize * cOutput * sizeof(T1);
    loopParamsGrad.loop2DstStride = hArgmaxActual * wArgmaxActual * cOutputActualAlign_ * sizeof(T1);
    loopParamsGrad.loop1Size = hArgmaxActual;
    loopParamsGrad.loop1SrcStride = BkBase::wArgmax_ * cOutput * sizeof(T1);
    loopParamsGrad.loop1DstStride = wArgmaxActual * cOutputActualAlign_ * sizeof(T1);
    SetLoopModePara(loopParamsGrad, DataCopyMVType::OUT_TO_UB);
    DataCopyExtParams copyGradParam = {
        static_cast<uint16_t>(wArgmaxActual), static_cast<uint32_t>(cOutputActual * sizeof(T1)),
        static_cast<uint32_t>((cOutput - cOutputActual) * sizeof(T1)), 0, 0};
    DataCopyPad(gradLocal, BkBase::gradGm_[gradGmOffset], copyGradParam, paramsT1);
    ResetLoopModePara(DataCopyMVType::OUT_TO_UB);

    BkBase::gradQue_.EnQue(gradLocal);
}

template <typename T1, typename T2, const uint32_t IS_PAD>
__aicore__ inline void PoolGradNHWCSmallCKernel<T1, T2, IS_PAD>::ForwardComputeSingleRow(
    __local_mem__ T1* xAddr, __local_mem__ T2* argmaxAddr)
{
    uint16_t kH = static_cast<uint16_t>(BkBase::kernelH_);
    uint16_t kW = static_cast<uint16_t>(BkBase::kernelW_);
    uint16_t hStride = static_cast<uint16_t>(BkBase::strideH_);
    uint16_t wStride = static_cast<uint16_t>(BkBase::strideW_);
    int32_t wInput = static_cast<int32_t>(BkBase::wOutput_);
    uint16_t wArgmaxActual = static_cast<uint16_t>(BkBase::wArgmaxActual_);
    uint16_t alignedC = static_cast<uint16_t>(cOutputActualAlign_);
    uint16_t loopN = static_cast<uint16_t>(BkBase::nOutputActual_);
    uint16_t loopH = static_cast<uint16_t>(BkBase::hArgmaxActual_);

    constexpr uint32_t repeatElm = platform::GetVRegSize() / sizeof(T2);
    uint16_t wFactor = repeatElm / BkBase::cOutputActual_;
    wFactor = wFactor > wArgmaxActual ? wArgmaxActual : wFactor;
    uint16_t loopW = wArgmaxActual / wFactor;
    uint16_t tailW = wArgmaxActual - loopW * wFactor;

    int32_t ubNumHWC = static_cast<int32_t>(hInputActual_ * wInputActual_ * cOutputActualAlign_);

    int64_t wBlockArgmaxOffset = BkBase::wArgmaxActualStart_ * BkBase::strideW_;
    int64_t hBlockArgmaxOffset = BkBase::hArgmaxActualStart_ * BkBase::strideH_;

    uint32_t oneLoopStrideH = static_cast<uint32_t>(BkBase::strideH_ * wInputActual_ * cOutputActualAlign_);
    uint32_t oneLoopStrideW = static_cast<uint32_t>(BkBase::strideW_ * wFactor * cOutputActualAlign_);
    uint32_t oneLoopElements = static_cast<uint32_t>(wFactor * BkBase::cOutputActual_);
    uint32_t tailLoopElements = tailW * BkBase::cOutputActual_;
    uint32_t rowStrideInUb = static_cast<uint32_t>(wInputActual_ * cOutputActualAlign_);
    uint32_t oneNOutScatterElements =
        static_cast<uint32_t>(BkBase::hArgmaxActual_ * wArgmaxActual * cOutputActualAlign_);

    int32_t num1D = BkBase::cOutputActual_;
    int32_t rate2D = BkBase::strideW_ * cOutputActualAlign_;
    T2 argmaxNum1D = BkBase::cOutputActual_;
    T2 argmaxRate2D = BkBase::strideW_;
    int32_t scatterIdxNum1D = BkBase::cOutputActual_;
    int32_t scatterIdxRate2D = cOutputActualAlign_;

    for (uint16_t nIdex = 0; nIdex < loopN; nIdex++) {
        __VEC_SCOPE__
        {
            MicroAPI::RegTensor<uint32_t> gatterStartIdx;
            MicroAPI::RegTensor<T2> argmaxHStart;
            MicroAPI::RegTensor<T2> argmaxWStart;
            MicroAPI::RegTensor<uint32_t> scatterStartIdx;
            MicroAPI::MaskReg maskAllU32 = MicroAPI::CreateMask<uint32_t, MicroAPI::MaskPattern::ALL>();

            GenGatterIndex2D<int32_t>((MicroAPI::RegTensor<int32_t>&)gatterStartIdx, rate2D, num1D);
            GenGatterIndex2D<T2>(argmaxWStart, argmaxRate2D, argmaxNum1D, 0);
            AscendC::MicroAPI::Duplicate(argmaxHStart, T2(0));
            GenGatterIndex2D<int32_t>(
                (MicroAPI::RegTensor<int32_t>&)scatterStartIdx, scatterIdxRate2D, scatterIdxNum1D);

            MicroAPI::Adds(gatterStartIdx, gatterStartIdx, nIdex * ubNumHWC, maskAllU32);
            MicroAPI::Adds(scatterStartIdx, scatterStartIdx, nIdex * oneNOutScatterElements, maskAllU32);

            for (uint16_t i = 0; i < loopH; i++) {
                int32_t hOffset = i * oneLoopStrideH;
                T2 argmaxHOffset = i * hStride + hBlockArgmaxOffset;

                for (uint16_t j = 0; j < loopW; j++) {
                    int32_t wOffset = j * oneLoopStrideW;
                    T2 argmaxWOffset = j * wStride * wFactor + wBlockArgmaxOffset;
                    int32_t gatterIndexOffset = hOffset + wOffset;
                    int32_t scatterOffset = (j * wFactor + i * wArgmaxActual) * alignedC;

                    NHWCForwardGatherImpl<T1, T2, IS_PAD>(
                        xAddr, argmaxAddr, kH, kW, rowStrideInUb, alignedC, gatterIndexOffset, gatterStartIdx,
                        oneLoopElements, argmaxHStart, argmaxWStart, argmaxHOffset, argmaxWOffset, scatterStartIdx,
                        scatterOffset, 0, 0, wInput);
                }

                int32_t wOffset = loopW * oneLoopStrideW;
                T2 argmaxWOffset = loopW * wStride * wFactor + wBlockArgmaxOffset;
                int32_t gatterIndexOffset = hOffset + wOffset;
                int32_t scatterOffset = (loopW * wFactor + i * wArgmaxActual) * alignedC;

                NHWCForwardGatherImpl<T1, T2, IS_PAD>(
                    xAddr, argmaxAddr, kH, kW, rowStrideInUb, alignedC, gatterIndexOffset, gatterStartIdx,
                    tailLoopElements, argmaxHStart, argmaxWStart, argmaxHOffset, argmaxWOffset, scatterStartIdx,
                    scatterOffset, 0, 0, wInput);
            }
        }
    }
}

template <typename T1, typename T2, const uint32_t IS_PAD>
__aicore__ inline void PoolGradNHWCSmallCKernel<T1, T2, IS_PAD>::ForwardComputeMultiRow(
    __local_mem__ T1* xAddr, __local_mem__ T2* argmaxAddr)
{
    uint16_t kH = static_cast<uint16_t>(BkBase::kernelH_);
    uint16_t kW = static_cast<uint16_t>(BkBase::kernelW_);
    uint16_t hStride = static_cast<uint16_t>(BkBase::strideH_);
    int32_t wInput = static_cast<int32_t>(BkBase::wOutput_);
    uint16_t wArgmaxActual = static_cast<uint16_t>(BkBase::wArgmaxActual_);
    uint16_t alignedC = static_cast<uint16_t>(cOutputActualAlign_);

    uint16_t loopN = static_cast<uint16_t>(BkBase::nOutputActual_);
    constexpr uint32_t repeatElm = platform::GetVRegSize() / sizeof(T2);
    uint16_t hFactor = static_cast<uint16_t>(repeatElm / (wArgmaxActual * BkBase::cOutputActual_));
    hFactor = hFactor > BkBase::hArgmaxActual_ ? BkBase::hArgmaxActual_ : hFactor;
    uint16_t loopH = BkBase::hArgmaxActual_ / hFactor;
    uint16_t tailH = BkBase::hArgmaxActual_ - loopH * hFactor;

    int32_t ubNumHWC = static_cast<int32_t>(hInputActual_ * wInputActual_ * cOutputActualAlign_);

    int64_t wBlockArgmaxOffset = BkBase::wArgmaxActualStart_ * BkBase::strideW_;
    int64_t hBlockArgmaxOffset = BkBase::hArgmaxActualStart_ * BkBase::strideH_;

    uint32_t oneLoopStrideH = static_cast<uint32_t>(hFactor * BkBase::strideH_ * wInputActual_ * cOutputActualAlign_);
    uint32_t oneLoopElements = static_cast<uint32_t>(hFactor * wArgmaxActual * BkBase::cOutputActual_);
    uint32_t tailLoopElements = static_cast<uint32_t>(tailH * wArgmaxActual * BkBase::cOutputActual_);
    uint32_t rowStrideInUb = static_cast<uint32_t>(wInputActual_ * cOutputActualAlign_);
    uint32_t oneNOutScatterElements =
        static_cast<uint32_t>(BkBase::hArgmaxActual_ * wArgmaxActual * cOutputActualAlign_);

    int32_t num1D = BkBase::cOutputActual_;
    int32_t rate2D = BkBase::strideW_ * cOutputActualAlign_;
    int32_t num2D = wArgmaxActual * BkBase::cOutputActual_;
    int32_t rate3D = BkBase::strideH_ * wInputActual_ * cOutputActualAlign_;
    T2 argmaxNum1D = BkBase::cOutputActual_;
    T2 argMaxRate2D = BkBase::strideW_;
    T2 argMaxNum2D = wArgmaxActual * BkBase::cOutputActual_;
    T2 argHRate3D = BkBase::strideH_;
    int32_t scatterIdxNum1D = BkBase::cOutputActual_;
    int32_t scatterIdxRate2D = cOutputActualAlign_;

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<uint32_t> gatterStartIdx;
        MicroAPI::RegTensor<T2> argmaxHStart;
        MicroAPI::RegTensor<T2> argmaxWStart;
        MicroAPI::RegTensor<uint32_t> scatterStartIdx;
        MicroAPI::MaskReg maskAllU32 = MicroAPI::CreateMask<uint32_t, MicroAPI::MaskPattern::ALL>();

        GenGatterIndex3D<int32_t>((MicroAPI::RegTensor<int32_t>&)gatterStartIdx, rate3D, num2D, rate2D, num1D);
        GenGatterIndex3D<T2>(argmaxWStart, 0, argMaxNum2D, argMaxRate2D, argmaxNum1D, 0);
        GenGatterIndex2D<T2>(argmaxHStart, argHRate3D, argMaxNum2D, 0);
        GenGatterIndex2D<int32_t>((MicroAPI::RegTensor<int32_t>&)scatterStartIdx, scatterIdxRate2D, scatterIdxNum1D);

        for (uint16_t nIdex = 0; nIdex < loopN; nIdex++) {
            MicroAPI::RegTensor<uint32_t> gatterNStartIdx;
            MicroAPI::RegTensor<uint32_t> scatterNStartIdx;
            MicroAPI::Adds(gatterNStartIdx, gatterStartIdx, nIdex * ubNumHWC, maskAllU32);
            MicroAPI::Adds(scatterNStartIdx, scatterStartIdx, nIdex * oneNOutScatterElements, maskAllU32);

            for (uint16_t j = 0; j < loopH; j++) {
                int32_t gatterIndexOffset = j * oneLoopStrideH;
                T2 argmaxHOffset = j * hStride * hFactor + hBlockArgmaxOffset;
                T2 argmaxWOffset = wBlockArgmaxOffset;
                int32_t scatterOffset = j * hFactor * wArgmaxActual * alignedC;

                NHWCForwardGatherImpl<T1, T2, IS_PAD>(
                    xAddr, argmaxAddr, kH, kW, rowStrideInUb, alignedC, gatterIndexOffset, gatterNStartIdx,
                    oneLoopElements, argmaxHStart, argmaxWStart, argmaxHOffset, argmaxWOffset, scatterNStartIdx,
                    scatterOffset, 0, 0, wInput);
            }

            int32_t gatterIndexOffset = loopH * oneLoopStrideH;
            T2 argmaxHOffset = loopH * hStride * hFactor + hBlockArgmaxOffset;
            T2 argmaxWOffset = wBlockArgmaxOffset;
            int32_t scatterOffset = loopH * hFactor * wArgmaxActual * alignedC;

            NHWCForwardGatherImpl<T1, T2, IS_PAD>(
                xAddr, argmaxAddr, kH, kW, rowStrideInUb, alignedC, gatterIndexOffset, gatterNStartIdx,
                tailLoopElements, argmaxHStart, argmaxWStart, argmaxHOffset, argmaxWOffset, scatterNStartIdx,
                scatterOffset, 0, 0, wInput);
        }
    }
}

template <typename T1, typename T2, const uint32_t IS_PAD>
__aicore__ inline void PoolGradNHWCSmallCKernel<T1, T2, IS_PAD>::ForwardComputeMultiBatch(
    __local_mem__ T1* xAddr, __local_mem__ T2* argmaxAddr)
{
    uint16_t kH = static_cast<uint16_t>(BkBase::kernelH_);
    uint16_t kW = static_cast<uint16_t>(BkBase::kernelW_);
    uint16_t hStride = static_cast<uint16_t>(BkBase::strideH_);
    int32_t wInput = static_cast<int32_t>(BkBase::wOutput_);
    uint16_t wArgmaxActual = static_cast<uint16_t>(BkBase::wArgmaxActual_);
    uint16_t hArgmaxActual = static_cast<uint16_t>(BkBase::hArgmaxActual_);
    uint16_t alignedC = static_cast<uint16_t>(cOutputActualAlign_);

    constexpr uint16_t repeatElm = platform::GetVRegSize() / sizeof(T2);
    uint16_t nFactor = static_cast<uint16_t>(repeatElm / (hArgmaxActual * wArgmaxActual * BkBase::cOutputActual_));
    nFactor = nFactor > BkBase::nOutputActual_ ? BkBase::nOutputActual_ : nFactor;
    uint16_t loopN = BkBase::nOutputActual_ / nFactor;
    uint16_t tailN = BkBase::nOutputActual_ - loopN * nFactor;

    int32_t ubNumHWC = static_cast<int32_t>(hInputActual_ * wInputActual_ * cOutputActualAlign_);

    int64_t wBlockArgmaxOffset = BkBase::wArgmaxActualStart_ * BkBase::strideW_;
    int64_t hBlockArgmaxOffset = BkBase::hArgmaxActualStart_ * BkBase::strideH_;

    uint32_t oneLoopElements = static_cast<uint32_t>(nFactor * hArgmaxActual * wArgmaxActual * BkBase::cOutputActual_);
    uint32_t tailLoopElements = static_cast<uint32_t>(tailN * hArgmaxActual * wArgmaxActual * BkBase::cOutputActual_);
    uint32_t rowStrideInUb = static_cast<uint32_t>(wInputActual_ * cOutputActualAlign_);
    uint32_t oneNOutScatterElements = static_cast<uint32_t>(hArgmaxActual * wArgmaxActual * cOutputActualAlign_);

    int32_t num1D = BkBase::cOutputActual_;
    int32_t rate2D = BkBase::strideW_ * cOutputActualAlign_;
    int32_t num2D = wArgmaxActual * BkBase::cOutputActual_;
    int32_t rate3D = BkBase::strideH_ * wInputActual_ * cOutputActualAlign_;
    int32_t num3D = hArgmaxActual * wArgmaxActual * BkBase::cOutputActual_;
    int32_t rate4D = hInputActual_ * wInputActual_ * cOutputActualAlign_;

    T2 argNum1D = BkBase::cOutputActual_;
    T2 argRate2D = BkBase::strideW_;
    T2 argNum2D = wArgmaxActual * BkBase::cOutputActual_;
    T2 argNum3D = hArgmaxActual * wArgmaxActual * BkBase::cOutputActual_;
    int32_t scatterIdxNum1D = BkBase::cOutputActual_;
    int32_t scatterIdxRate2D = cOutputActualAlign_;

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<uint32_t> gatterStartIdx;
        MicroAPI::RegTensor<uint32_t> gatterNStartIdx;
        MicroAPI::RegTensor<T2> argmaxHStart;
        MicroAPI::RegTensor<T2> argmaxWStart;
        MicroAPI::RegTensor<uint32_t> scatterStartIdx;
        MicroAPI::RegTensor<uint32_t> scatterNStartIdx;
        MicroAPI::MaskReg maskAllU32 = MicroAPI::CreateMask<uint32_t, MicroAPI::MaskPattern::ALL>();

        GenGatterIndex4D<int32_t>(
            (MicroAPI::RegTensor<int32_t>&)gatterStartIdx, rate4D, num3D, rate3D, num2D, rate2D, num1D);
        GenGatterIndex4D<T2>(argmaxWStart, 0, argNum3D, 0, argNum2D, argRate2D, argNum1D, 0);
        GenGatterIndex3D<T2>(argmaxHStart, 0, argNum3D, static_cast<T2>(hStride), argNum2D, 0);
        GenGatterIndex2D<int32_t>((MicroAPI::RegTensor<int32_t>&)scatterStartIdx, scatterIdxRate2D, scatterIdxNum1D);

        for (uint16_t nIdex = 0; nIdex < loopN; nIdex++) {
            MicroAPI::Adds(gatterNStartIdx, gatterStartIdx, nIdex * nFactor * ubNumHWC, maskAllU32);
            MicroAPI::Adds(scatterNStartIdx, scatterStartIdx, nIdex * nFactor * oneNOutScatterElements, maskAllU32);

            NHWCForwardGatherImpl<T1, T2, IS_PAD>(
                xAddr, argmaxAddr, kH, kW, rowStrideInUb, alignedC, 0, gatterNStartIdx, oneLoopElements, argmaxHStart,
                argmaxWStart, static_cast<T2>(hBlockArgmaxOffset), static_cast<T2>(wBlockArgmaxOffset),
                scatterNStartIdx, 0, 0, 0, wInput);
        }

        MicroAPI::Adds(gatterNStartIdx, gatterStartIdx, loopN * nFactor * ubNumHWC, maskAllU32);
        MicroAPI::Adds(scatterNStartIdx, scatterStartIdx, loopN * nFactor * oneNOutScatterElements, maskAllU32);

        NHWCForwardGatherImpl<T1, T2, IS_PAD>(
            xAddr, argmaxAddr, kH, kW, rowStrideInUb, alignedC, 0, gatterNStartIdx, tailLoopElements, argmaxHStart,
            argmaxWStart, static_cast<T2>(hBlockArgmaxOffset), static_cast<T2>(wBlockArgmaxOffset), scatterNStartIdx, 0,
            0, 0, wInput);
    }
}

template <typename T1, typename T2, const uint32_t IS_PAD>
__aicore__ inline void PoolGradNHWCSmallCKernel<T1, T2, IS_PAD>::ForwardComputeMultiBatchForInt64(
    __local_mem__ T1* xAddr, __local_mem__ T2* argmaxAddr, __local_mem__ uint32_t* helpAddr)
{
    uint16_t kH = static_cast<uint16_t>(BkBase::kernelH_);
    uint16_t kW = static_cast<uint16_t>(BkBase::kernelW_);
    uint16_t hStride = static_cast<uint16_t>(BkBase::strideH_);
    int32_t wInput = static_cast<int32_t>(BkBase::wOutput_);
    uint16_t wArgmaxActual = static_cast<uint16_t>(BkBase::wArgmaxActual_);
    uint16_t hArgmaxActual = static_cast<uint16_t>(BkBase::hArgmaxActual_);
    uint16_t alignedC = static_cast<uint16_t>(cOutputActualAlign_);

    constexpr uint16_t repeatElm = platform::GetVRegSize() / sizeof(T2);
    uint16_t nFactor =
        static_cast<uint16_t>(repeatElm / (hArgmaxActual * wArgmaxActual * BkBase::cOutputActual_));
    nFactor = nFactor > BkBase::nOutputActual_ ? BkBase::nOutputActual_ : nFactor;
    uint16_t loopN = static_cast<uint16_t>(BkBase::nOutputActual_ / nFactor);
    uint16_t tailN = static_cast<uint16_t>(BkBase::nOutputActual_ - loopN * nFactor);

    int32_t ubNumHWC = static_cast<int32_t>(hInputActual_ * wInputActual_ * cOutputActualAlign_);

    int64_t wBlockArgmaxOffset = BkBase::wArgmaxActualStart_ * BkBase::strideW_;
    int64_t hBlockArgmaxOffset = BkBase::hArgmaxActualStart_ * BkBase::strideH_;

    uint32_t oneLoopElements =
        static_cast<uint32_t>(nFactor * hArgmaxActual * wArgmaxActual * BkBase::cOutputActual_);
    uint32_t tailLoopElements =
        static_cast<uint32_t>(tailN * hArgmaxActual * wArgmaxActual * BkBase::cOutputActual_);
    uint32_t rowStrideInUb = static_cast<uint32_t>(wInputActual_ * cOutputActualAlign_);
    uint32_t oneNOutScatterElements = static_cast<uint32_t>(hArgmaxActual * wArgmaxActual * cOutputActualAlign_);

    int32_t num1D = BkBase::cOutputActual_;
    int32_t rate2D = BkBase::strideW_ * cOutputActualAlign_;
    int32_t num2D = wArgmaxActual * BkBase::cOutputActual_;
    int32_t rate3D = BkBase::strideH_ * wInputActual_ * cOutputActualAlign_;
    int32_t num3D = hArgmaxActual * wArgmaxActual * BkBase::cOutputActual_;
    int32_t rate4D = hInputActual_ * wInputActual_ * cOutputActualAlign_;

    T2 argNum1D = BkBase::cOutputActual_;
    T2 argRate2D = BkBase::strideW_;
    T2 argNum2D = wArgmaxActual * BkBase::cOutputActual_;
    T2 argNum3D = hArgmaxActual * wArgmaxActual * BkBase::cOutputActual_;
    int32_t scatterIdxNum1D = BkBase::cOutputActual_;
    int32_t scatterIdxRate2D = cOutputActualAlign_;

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<uint32_t> gatterStartIdx;
        MicroAPI::RegTensor<T2> argmaxHStart;
        MicroAPI::MaskReg maskAllU32 = MicroAPI::CreateMask<uint32_t, MicroAPI::MaskPattern::ALL>();

        GenGatterIndex4D<int32_t>(
            (MicroAPI::RegTensor<int32_t>&)gatterStartIdx, rate4D, num3D, rate3D, num2D, rate2D, num1D);
        GenGatterIndex3D<T2>(argmaxHStart, 0, argNum3D, static_cast<T2>(hStride), argNum2D, 0);

        AscendC::MicroAPI::DataCopy(helpAddr, gatterStartIdx, maskAllU32);
        AscendC::MicroAPI::DataCopy(
            helpAddr + V_REG_SIZE / sizeof(uint32_t), (MicroAPI::RegTensor<uint32_t>&)argmaxHStart, maskAllU32);
    }

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<T2> argmaxWStart;
        MicroAPI::RegTensor<uint32_t> scatterStartIdx;
        MicroAPI::MaskReg maskAllU32 = MicroAPI::CreateMask<uint32_t, MicroAPI::MaskPattern::ALL>();

        GenGatterIndex4D<T2>(argmaxWStart, 0, argNum3D, 0, argNum2D, argRate2D, argNum1D, 0);
        GenGatterIndex2D<int32_t>((MicroAPI::RegTensor<int32_t>&)scatterStartIdx, scatterIdxRate2D, scatterIdxNum1D);

        AscendC::MicroAPI::DataCopy(
            helpAddr + V_REG_SIZE / sizeof(uint32_t) * DOUBLE, (MicroAPI::RegTensor<uint32_t>&)argmaxWStart,
            maskAllU32);
        AscendC::MicroAPI::DataCopy(helpAddr + V_REG_SIZE / sizeof(uint32_t) * THREE, scatterStartIdx, maskAllU32);
    }

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<uint32_t> gatterStartIdx;
        MicroAPI::RegTensor<uint32_t> gatterNStartIdx;
        MicroAPI::RegTensor<T2> argmaxHStart;
        MicroAPI::RegTensor<T2> argmaxWStart;
        MicroAPI::RegTensor<uint32_t> scatterStartIdx;
        MicroAPI::RegTensor<uint32_t> scatterNStartIdx;
        MicroAPI::MaskReg maskAllU32 = MicroAPI::CreateMask<uint32_t, MicroAPI::MaskPattern::ALL>();
        MicroAPI::MaskReg maskAllT2 = MicroAPI::CreateMask<T2, MicroAPI::MaskPattern::ALL>();

        AscendC::MicroAPI::DataCopy(gatterStartIdx, helpAddr);
        AscendC::MicroAPI::DataCopy(
            (MicroAPI::RegTensor<uint32_t>&)argmaxHStart, helpAddr + V_REG_SIZE / sizeof(uint32_t));
        AscendC::MicroAPI::DataCopy(
            (MicroAPI::RegTensor<uint32_t>&)argmaxWStart, helpAddr + V_REG_SIZE / sizeof(uint32_t) * DOUBLE);
        AscendC::MicroAPI::DataCopy(scatterStartIdx, helpAddr + V_REG_SIZE / sizeof(uint32_t) * THREE);

        for (uint16_t nIdex = 0; nIdex < loopN; nIdex++) {
            MicroAPI::Adds(gatterNStartIdx, gatterStartIdx, nIdex * nFactor * ubNumHWC, maskAllU32);
            MicroAPI::Adds(scatterNStartIdx, scatterStartIdx, nIdex * nFactor * oneNOutScatterElements, maskAllU32);

            int32_t gatterIndexOffset = 0;
            T2 argmaxHOffset = hBlockArgmaxOffset;
            T2 argmaxWOffset = wBlockArgmaxOffset;
            int32_t scatterOffset = 0;

            NHWCForwardGatherImpl<T1, T2, IS_PAD>(
                xAddr, argmaxAddr, kH, kW, rowStrideInUb, alignedC, gatterIndexOffset, gatterNStartIdx,
                oneLoopElements, argmaxHStart, argmaxWStart, argmaxHOffset, argmaxWOffset, scatterNStartIdx,
                scatterOffset, 0, 0, wInput);
        }

        MicroAPI::Adds(gatterNStartIdx, gatterStartIdx, loopN * nFactor * ubNumHWC, maskAllU32);
        MicroAPI::Adds(scatterNStartIdx, scatterStartIdx, loopN * nFactor * oneNOutScatterElements, maskAllU32);

        int32_t gatterIndexOffset = 0;
        T2 argmaxHOffset = hBlockArgmaxOffset;
        T2 argmaxWOffset = wBlockArgmaxOffset;
        int32_t scatterOffset = 0;

        NHWCForwardGatherImpl<T1, T2, IS_PAD>(
            xAddr, argmaxAddr, kH, kW, rowStrideInUb, alignedC, gatterIndexOffset, gatterNStartIdx, tailLoopElements,
            argmaxHStart, argmaxWStart, argmaxHOffset, argmaxWOffset, scatterNStartIdx, scatterOffset, 0, 0, wInput);
    }
}

template <typename T1, typename T2, const uint32_t IS_PAD>
__aicore__ inline void PoolGradNHWCSmallCKernel<T1, T2, IS_PAD>::ForwardComputeMultiRowForInt64(
    __local_mem__ T1* xAddr, __local_mem__ T2* argmaxAddr, __local_mem__ uint32_t* helpAddr)
{
    uint16_t kH = static_cast<uint16_t>(BkBase::kernelH_);
    uint16_t kW = static_cast<uint16_t>(BkBase::kernelW_);
    uint16_t hStride = static_cast<uint16_t>(BkBase::strideH_);
    int32_t wInput = static_cast<int32_t>(BkBase::wOutput_);
    uint16_t wArgmaxActual = static_cast<uint16_t>(BkBase::wArgmaxActual_);
    uint16_t alignedC = static_cast<uint16_t>(cOutputActualAlign_);

    uint16_t loopN = static_cast<uint16_t>(BkBase::nOutputActual_);
    constexpr uint32_t repeatElm = platform::GetVRegSize() / sizeof(T2);
    uint16_t hFactor = static_cast<uint16_t>(repeatElm / (wArgmaxActual * BkBase::cOutputActual_));
    hFactor = hFactor > BkBase::hArgmaxActual_ ? BkBase::hArgmaxActual_ : hFactor;
    uint16_t loopH = static_cast<uint16_t>(BkBase::hArgmaxActual_ / hFactor);
    uint16_t tailH = static_cast<uint16_t>(BkBase::hArgmaxActual_ - loopH * hFactor);

    int32_t ubNumHWC = static_cast<int32_t>(hInputActual_ * wInputActual_ * cOutputActualAlign_);

    int64_t wBlockArgmaxOffset = BkBase::wArgmaxActualStart_ * BkBase::strideW_;
    int64_t hBlockArgmaxOffset = BkBase::hArgmaxActualStart_ * BkBase::strideH_;

    uint32_t oneLoopStrideH =
        static_cast<uint32_t>(hFactor * BkBase::strideH_ * wInputActual_ * cOutputActualAlign_);
    uint32_t oneLoopElements = static_cast<uint32_t>(hFactor * wArgmaxActual * BkBase::cOutputActual_);
    uint32_t tailLoopElements = static_cast<uint32_t>(tailH * wArgmaxActual * BkBase::cOutputActual_);
    uint32_t rowStrideInUb = static_cast<uint32_t>(wInputActual_ * cOutputActualAlign_);
    uint32_t oneNOutScatterElements =
        static_cast<uint32_t>(BkBase::hArgmaxActual_ * wArgmaxActual * cOutputActualAlign_);

    int32_t num1D = BkBase::cOutputActual_;
    int32_t rate2D = BkBase::strideW_ * cOutputActualAlign_;
    int32_t num2D = wArgmaxActual * BkBase::cOutputActual_;
    int32_t rate3D = BkBase::strideH_ * wInputActual_ * cOutputActualAlign_;
    T2 argmaxNum1D = BkBase::cOutputActual_;
    T2 argMaxRate2D = BkBase::strideW_;
    T2 argMaxNum2D = wArgmaxActual * BkBase::cOutputActual_;
    T2 argHRate3D = BkBase::strideH_;
    int32_t scatterIdxNum1D = BkBase::cOutputActual_;
    int32_t scatterIdxRate2D = cOutputActualAlign_;

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<uint32_t> gatterStartIdx;
        MicroAPI::RegTensor<uint32_t> scatterStartIdx;
        MicroAPI::MaskReg maskAllU32 = MicroAPI::CreateMask<uint32_t, MicroAPI::MaskPattern::ALL>();

        GenGatterIndex3D<int32_t>((MicroAPI::RegTensor<int32_t>&)gatterStartIdx, rate3D, num2D, rate2D, num1D);
        GenGatterIndex2D<int32_t>((MicroAPI::RegTensor<int32_t>&)scatterStartIdx, scatterIdxRate2D, scatterIdxNum1D);

        AscendC::MicroAPI::DataCopy(helpAddr, gatterStartIdx, maskAllU32);
        AscendC::MicroAPI::DataCopy(helpAddr + V_REG_SIZE / sizeof(uint32_t), scatterStartIdx, maskAllU32);
    }

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<T2> argmaxHStart;
        MicroAPI::RegTensor<T2> argmaxWStart;
        MicroAPI::MaskReg maskAllU32 = MicroAPI::CreateMask<uint32_t, MicroAPI::MaskPattern::ALL>();

        GenGatterIndex3D<T2>(argmaxWStart, 0, argMaxNum2D, argMaxRate2D, argmaxNum1D, 0);
        GenGatterIndex2D<T2>(argmaxHStart, argHRate3D, argMaxNum2D, 0);

        AscendC::MicroAPI::DataCopy(
            helpAddr + V_REG_SIZE / sizeof(uint32_t) * DOUBLE, (MicroAPI::RegTensor<uint32_t>&)argmaxHStart,
            maskAllU32);
        AscendC::MicroAPI::DataCopy(
            helpAddr + V_REG_SIZE / sizeof(uint32_t) * THREE, (MicroAPI::RegTensor<uint32_t>&)argmaxWStart, maskAllU32);
    }

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<uint32_t> gatterStartIdx;
        MicroAPI::RegTensor<uint32_t> gatterNStartIdx;
        MicroAPI::RegTensor<T2> argmaxHStart;
        MicroAPI::RegTensor<T2> argmaxWStart;
        MicroAPI::RegTensor<uint32_t> scatterStartIdx;
        MicroAPI::RegTensor<uint32_t> scatterNStartIdx;
        MicroAPI::MaskReg maskAllU32 = MicroAPI::CreateMask<uint32_t, MicroAPI::MaskPattern::ALL>();
        MicroAPI::MaskReg maskAllT2 = MicroAPI::CreateMask<T2, MicroAPI::MaskPattern::ALL>();

        AscendC::MicroAPI::DataCopy(gatterStartIdx, helpAddr);
        AscendC::MicroAPI::DataCopy(scatterStartIdx, helpAddr + V_REG_SIZE / sizeof(uint32_t));
        AscendC::MicroAPI::DataCopy(
            (MicroAPI::RegTensor<uint32_t>&)argmaxHStart, helpAddr + V_REG_SIZE / sizeof(uint32_t) * DOUBLE);
        AscendC::MicroAPI::DataCopy(
            (MicroAPI::RegTensor<uint32_t>&)argmaxWStart, helpAddr + V_REG_SIZE / sizeof(uint32_t) * THREE);

        for (uint16_t nIdex = 0; nIdex < loopN; nIdex++) {
            MicroAPI::Adds(gatterNStartIdx, gatterStartIdx, nIdex * ubNumHWC, maskAllU32);
            MicroAPI::Adds(scatterNStartIdx, scatterStartIdx, nIdex * oneNOutScatterElements, maskAllU32);

            for (uint16_t j = 0; j < loopH; j++) {
                int32_t gatterIndexOffset = j * oneLoopStrideH;
                T2 argmaxHOffset = j * hStride * hFactor + hBlockArgmaxOffset;
                T2 argmaxWOffset = wBlockArgmaxOffset;
                int32_t scatterOffset = j * hFactor * wArgmaxActual * alignedC;

                NHWCForwardGatherImpl<T1, T2, IS_PAD>(
                    xAddr, argmaxAddr, kH, kW, rowStrideInUb, alignedC, gatterIndexOffset, gatterNStartIdx,
                    oneLoopElements, argmaxHStart, argmaxWStart, argmaxHOffset, argmaxWOffset, scatterNStartIdx,
                    scatterOffset, 0, 0, wInput);
            }

            int32_t gatterIndexOffset = loopH * oneLoopStrideH;
            T2 argmaxHOffset = loopH * hStride * hFactor + hBlockArgmaxOffset;
            T2 argmaxWOffset = wBlockArgmaxOffset;
            int32_t scatterOffset = loopH * hFactor * wArgmaxActual * alignedC;

            NHWCForwardGatherImpl<T1, T2, IS_PAD>(
                xAddr, argmaxAddr, kH, kW, rowStrideInUb, alignedC, gatterIndexOffset, gatterNStartIdx,
                tailLoopElements, argmaxHStart, argmaxWStart, argmaxHOffset, argmaxWOffset, scatterNStartIdx,
                scatterOffset, 0, 0, wInput);
        }
    }
}


template <typename T1, typename T2, const uint32_t IS_PAD>
__aicore__ inline void PoolGradNHWCSmallCKernel<T1, T2, IS_PAD>::ForwardCopyInBigKernel(
    int64_t nIndex, int64_t hOrigin, int64_t wOrigin, int64_t curkH, int64_t curkW)
{
    int64_t cOutput = BkBase::cOutput_;
    int64_t cAlign = BkBase::cOutputActualAlign_;
    uint32_t cActual = static_cast<uint32_t>(BkBase::cOutputActual_);
    int32_t wInput = static_cast<int32_t>(BkBase::wOutput_);
    int64_t hInput = BkBase::hOutput_;

    int64_t absN = BkBase::nAxisIndex_ * BkBase::nOutputInner_ + nIndex;
    int64_t gmOffset =
        absN * hInput * wInput * cOutput + hOrigin * wInput * cOutput + wOrigin * cOutput + BkBase::cInputOffset_;

    LocalTensor<T1> xLocal = inputQue_.AllocTensor<T1>();
    DataCopyPadExtParams<T1> padParams = {false, 0, 0, 0};
    LoopModeParams loopParams;
    loopParams.loop1Size = curkH;
    loopParams.loop1SrcStride = wInput * cOutput * sizeof(T1);
    loopParams.loop1DstStride = curkW * cAlign * sizeof(T1);
    SetLoopModePara(loopParams, DataCopyMVType::OUT_TO_UB);
    DataCopyExtParams extParams;
    extParams.blockCount = static_cast<uint16_t>(curkW);
    extParams.blockLen = static_cast<uint32_t>(cActual * sizeof(T1));
    extParams.srcStride = static_cast<uint32_t>((cOutput - cActual) * sizeof(T1));
    extParams.dstStride = 0;
    DataCopyPad(xLocal, xGm_[gmOffset], extParams, padParams);
    ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
    inputQue_.EnQue(xLocal);
}

template <typename T1, typename T2, const uint32_t IS_PAD>
__aicore__ inline void PoolGradNHWCSmallCKernel<T1, T2, IS_PAD>::BigKernelProcessChunk(
    int64_t nIndex, int64_t chunkHOrigin, int64_t chunkWOrigin, int64_t chunkH, int64_t chunkW,
    __local_mem__ T1* mergeMaxAddr, __local_mem__ T2* mergeArgmaxHAddr, __local_mem__ T2* mergeArgmaxWAddr)
{
    ForwardCopyInBigKernel(nIndex, chunkHOrigin, chunkWOrigin, chunkH, chunkW);

    LocalTensor<T1> xIn = inputQue_.DeQue<T1>();
    __local_mem__ T1* xAddr = (__local_mem__ T1*)xIn.GetPhyAddr();

    uint32_t cActual = static_cast<uint32_t>(BkBase::cOutputActual_);
    int64_t cAlign = BkBase::cOutputActualAlign_;

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<T1> maxVal;
        MicroAPI::RegTensor<T1> curVal;
        MicroAPI::RegTensor<T2> argmaxHRes;
        MicroAPI::RegTensor<T2> argmaxWRes;
        MicroAPI::RegTensor<T2> argmaxUpdateH;
        MicroAPI::RegTensor<T2> argmaxUpdateW;
        MicroAPI::MaskReg gtMask;
        MicroAPI::MaskReg neMask;

        uint32_t countT1 = cActual;
        uint32_t countT2 = cActual;
        MicroAPI::MaskReg computeT1 = MicroAPI::UpdateMask<T1>(countT1);
        MicroAPI::MaskReg computeT2 = MicroAPI::UpdateMask<T2>(countT2);

        MicroAPI::DataCopy(maxVal, mergeMaxAddr);
        MicroAPI::DataCopy(argmaxHRes, mergeArgmaxHAddr);
        MicroAPI::DataCopy(argmaxWRes, mergeArgmaxWAddr);

        for (uint16_t kh = 0; kh < static_cast<uint16_t>(chunkH); ++kh) {
            for (uint16_t kw = 0; kw < static_cast<uint16_t>(chunkW); ++kw) {
                int64_t ubOffset = (int64_t(kh) * chunkW + kw) * cAlign;
                MicroAPI::DataCopy(curVal, xAddr + ubOffset);

                MicroAPI::Compare<T1, CMPMODE::GT>(gtMask, curVal, maxVal, computeT1);
                MicroAPI::Compare<T1, CMPMODE::NE>(neMask, curVal, curVal, computeT1);
                MicroAPI::MaskOr(gtMask, gtMask, neMask, computeT1);

                MicroAPI::Duplicate(argmaxUpdateH, T2(chunkHOrigin + kh));
                MicroAPI::Duplicate(argmaxUpdateW, T2(chunkWOrigin + kw));

                if constexpr (sizeof(T2) / sizeof(T1) == 1) {
                    MicroAPI::Select(argmaxHRes, argmaxUpdateH, argmaxHRes, gtMask);
                    MicroAPI::Select(argmaxWRes, argmaxUpdateW, argmaxWRes, gtMask);
                } else if constexpr (sizeof(T2) / sizeof(T1) == RATIO) {
                    MicroAPI::MaskReg gtMaskT2;
                    MicroAPI::MaskUnPack(gtMaskT2, gtMask);
                    MicroAPI::Select(argmaxHRes, argmaxUpdateH, argmaxHRes, gtMaskT2);
                    MicroAPI::Select(argmaxWRes, argmaxUpdateW, argmaxWRes, gtMaskT2);
                } else {
                    MicroAPI::MaskReg gtMaskT2;
                    MicroAPI::MaskReg gtMaskT4;
                    MicroAPI::MaskUnPack(gtMaskT2, gtMask);
                    MicroAPI::MaskUnPack(gtMaskT4, gtMaskT2);
                    MicroAPI::Select(argmaxHRes, argmaxUpdateH, argmaxHRes, gtMaskT4);
                    MicroAPI::Select(argmaxWRes, argmaxUpdateW, argmaxWRes, gtMaskT4);
                }

                MicroAPI::Max(maxVal, maxVal, curVal, computeT1);
            }
        }

        MicroAPI::DataCopy(mergeMaxAddr, maxVal, computeT1);
        MicroAPI::DataCopy(mergeArgmaxHAddr, argmaxHRes, computeT2);
        MicroAPI::DataCopy(mergeArgmaxWAddr, argmaxWRes, computeT2);
    }

    inputQue_.FreeTensor(xIn);
}

template <typename T1, typename T2, const uint32_t IS_PAD>
__aicore__ inline void PoolGradNHWCSmallCKernel<T1, T2, IS_PAD>::ForwardComputeBigKernel()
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
    uint32_t cActual = static_cast<uint32_t>(BkBase::cOutputActual_);
    int64_t cAlign = BkBase::cOutputActualAlign_;
    int64_t padH = BkBase::padH_;
    int64_t padW = BkBase::padW_;

    int64_t inUbElements = inputBufferSize_ / sizeof(T1);
    int64_t maxChunkHW = inUbElements / cAlign;

    LocalTensor<T2> argmaxLocal = BkBase::argmaxBuf_.template Get<T2>();
    __local_mem__ T2* argmaxAddr = (__local_mem__ T2*)argmaxLocal.GetPhyAddr();

    LocalTensor<uint8_t> mergeRaw = mergeBuf_.template Get<uint8_t>();
    __local_mem__ uint8_t* mergeBase = (__local_mem__ uint8_t*)mergeRaw.GetPhyAddr();
    __local_mem__ T1* mergeMaxAddr = (__local_mem__ T1*)mergeBase;
    __local_mem__ T2* mergeArgmaxHAddr = (__local_mem__ T2*)(mergeBase + mergeMaxBytes_);
    __local_mem__ T2* mergeArgmaxWAddr = (__local_mem__ T2*)(mergeBase + mergeMaxBytes_ + mergeArgmaxHBytes_);

    for (uint16_t nIndex = 0; nIndex < nOutputActual; ++nIndex) {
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

                if (curkH <= 0 || curkW <= 0) {
                    continue;
                }

                __VEC_SCOPE__
                {
                    MicroAPI::RegTensor<T1> initMax;
                    MicroAPI::RegTensor<T2> initArgmaxH;
                    MicroAPI::RegTensor<T2> initArgmaxW;
                    MicroAPI::MaskReg computeT1 = MicroAPI::UpdateMask<T1>(cActual);
                    MicroAPI::MaskReg computeT2 = MicroAPI::UpdateMask<T2>(cActual);

                    DuplicateNegInfReg<T1>(initMax);
                    MicroAPI::Duplicate(initArgmaxH, T2(hOrigin));
                    MicroAPI::Duplicate(initArgmaxW, T2(wOrigin));
                    MicroAPI::DataCopy(mergeMaxAddr, initMax, computeT1);
                    MicroAPI::DataCopy(mergeArgmaxHAddr, initArgmaxH, computeT2);
                    MicroAPI::DataCopy(mergeArgmaxWAddr, initArgmaxW, computeT2);
                }

                int64_t neededHW = curkH * curkW;
                if (neededHW <= maxChunkHW) {
                    BigKernelProcessChunk(
                        nIndex, hOrigin, wOrigin, curkH, curkW, mergeMaxAddr, mergeArgmaxHAddr, mergeArgmaxWAddr);
                } else if (curkW <= maxChunkHW) {
                    int64_t hFactor = maxChunkHW / curkW;
                    int64_t hLoops = (curkH + hFactor - 1) / hFactor;
                    int64_t hTail = curkH - (hLoops - 1) * hFactor;
                    for (int64_t hLoop = 0; hLoop < hLoops; ++hLoop) {
                        int64_t curhFactor = (hLoop == hLoops - 1) ? hTail : hFactor;
                        BigKernelProcessChunk(
                            nIndex, hOrigin + hLoop * hFactor, wOrigin, curhFactor, curkW, mergeMaxAddr,
                            mergeArgmaxHAddr, mergeArgmaxWAddr);
                    }
                } else {
                    int64_t wFactor = maxChunkHW;
                    int64_t wLoops = (curkW + wFactor - 1) / wFactor;
                    int64_t wTail = curkW - (wLoops - 1) * wFactor;
                    for (int64_t hLoop = 0; hLoop < curkH; ++hLoop) {
                        for (int64_t wLoop = 0; wLoop < wLoops; ++wLoop) {
                            int64_t curwFactor = (wLoop == wLoops - 1) ? wTail : wFactor;
                            BigKernelProcessChunk(
                                nIndex, hOrigin + hLoop, wOrigin + wLoop * wFactor, 1, curwFactor, mergeMaxAddr,
                                mergeArgmaxHAddr, mergeArgmaxWAddr);
                        }
                    }
                }

                __VEC_SCOPE__
                {
                    MicroAPI::RegTensor<T2> argmaxHRes;
                    MicroAPI::RegTensor<T2> argmaxWRes;
                    MicroAPI::RegTensor<T2> argmaxRes;
                    MicroAPI::MaskReg computeT2 = MicroAPI::UpdateMask<T2>(cActual);

                    MicroAPI::DataCopy(argmaxHRes, mergeArgmaxHAddr);
                    MicroAPI::DataCopy(argmaxWRes, mergeArgmaxWAddr);

                    if constexpr (IS_PAD == 1) {
                        MicroAPI::Adds(argmaxHRes, argmaxHRes, T2(-padH), computeT2);
                        MicroAPI::Adds(argmaxWRes, argmaxWRes, T2(-padW), computeT2);

                        MicroAPI::RegTensor<T2> zeroReg;
                        MicroAPI::Duplicate(zeroReg, T2(0));

                        MicroAPI::MaskReg hMask;
                        MicroAPI::MaskReg wMask;
                        MicroAPI::Compare<T2, CMPMODE::GE>(hMask, argmaxHRes, zeroReg, computeT2);
                        MicroAPI::Select(argmaxHRes, argmaxHRes, zeroReg, hMask);
                        MicroAPI::Compare<T2, CMPMODE::GE>(wMask, argmaxWRes, zeroReg, computeT2);
                        MicroAPI::Select(argmaxWRes, argmaxWRes, zeroReg, wMask);
                    }

                    MicroAPI::Muls(argmaxRes, argmaxHRes, wInput, computeT2);
                    MicroAPI::Add(argmaxRes, argmaxRes, argmaxWRes, computeT2);

                    int64_t argmaxOffset = static_cast<int64_t>(nIndex) * hArgmaxActual * wArgmaxActual * cAlign +
                                           static_cast<int64_t>(hIndex) * wArgmaxActual * cAlign +
                                           static_cast<int64_t>(wIndex) * cAlign;
                    MicroAPI::DataCopy(argmaxAddr + argmaxOffset, argmaxRes, computeT2);
                }
            }
        }
    }
}

template <typename T1, typename T2, const uint32_t IS_PAD>
__aicore__ inline void PoolGradNHWCSmallCKernel<T1, T2, IS_PAD>::ForwardComputeSmallKernel()
{
    LocalTensor<T2> argmaxLocal = BkBase::argmaxBuf_.template Get<T2>();
    Duplicate(argmaxLocal, T2(0), BkBase::argmaxBufferSize_ / sizeof(T2));

    LocalTensor<T1> xLocal = inputQue_.DeQue<T1>();
    __local_mem__ T1* xAddr = (__local_mem__ T1*)xLocal.GetPhyAddr();
    __local_mem__ T2* argmaxAddr = (__local_mem__ T2*)argmaxLocal.GetPhyAddr();

    uint16_t repeatElm = platform::GetVRegSize() / sizeof(T2);
    if (repeatElm >=
        DOUBLE * BkBase::hArgmaxActual_ * BkBase::wArgmaxActual_ * BkBase::cOutputActual_) {
        if constexpr (std::is_same<T2, int64_t>::value) {
            LocalTensor<uint32_t> helpTensor = BkBase::helpBuf_.template Get<uint32_t>();
            __local_mem__ uint32_t* helpAddr = (__local_mem__ uint32_t*)helpTensor.GetPhyAddr();
            ForwardComputeMultiBatchForInt64(xAddr, argmaxAddr, helpAddr);
            BkBase::helpBuf_.template FreeTensor(helpTensor);
        } else {
            ForwardComputeMultiBatch(xAddr, argmaxAddr);
        }
    } else if (repeatElm >= DOUBLE * BkBase::wArgmaxActual_ * BkBase::cOutputActual_) {
        if constexpr (std::is_same<T2, int64_t>::value) {
            LocalTensor<uint32_t> helpTensor = BkBase::helpBuf_.template Get<uint32_t>();
            __local_mem__ uint32_t* helpAddr = (__local_mem__ uint32_t*)helpTensor.GetPhyAddr();
            ForwardComputeMultiRowForInt64(xAddr, argmaxAddr, helpAddr);
            BkBase::helpBuf_.template FreeTensor(helpTensor);
        } else {
            ForwardComputeMultiRow(xAddr, argmaxAddr);
        }
    } else {
        ForwardComputeSingleRow(xAddr, argmaxAddr);
    }


    inputQue_.FreeTensor(xLocal);
}

template <typename T1, typename T2, const uint32_t IS_PAD>
__aicore__ inline void PoolGradNHWCSmallCKernel<T1, T2, IS_PAD>::SmallKernelForward()
{
    ForwardCopyInSmall();
    ForwardComputeSmallKernel();
}

template <typename T1, typename T2, const uint32_t IS_PAD>
__aicore__ inline void PoolGradNHWCSmallCKernel<T1, T2, IS_PAD>::BigKernelForward()
{
    LocalTensor<T2> argmaxLocal = BkBase::argmaxBuf_.template Get<T2>();
    Duplicate(argmaxLocal, T2(0), BkBase::argmaxBufferSize_ / sizeof(T2));
    ForwardComputeBigKernel();
}

template <typename T1, typename T2, const uint32_t IS_PAD>
__aicore__ inline void PoolGradNHWCSmallCKernel<T1, T2, IS_PAD>::Backward()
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
__aicore__ inline void PoolGradNHWCSmallCKernel<T1, T2, IS_PAD>::Process()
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

} // namespace MaxPoolGradNHWCSmallCKernelNameSpace
#endif // MAX_POOL_GRAD_NHWC_SMALL_C_KERNEL_H_
