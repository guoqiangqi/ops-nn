/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file avg_pool_v2_grad_nhwc_kernel.h
 * \brief
 */

#ifndef AVG_POOL_V2_GRAD_NHWC_KERNEL_H_
#define AVG_POOL_V2_GRAD_NHWC_KERNEL_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "../inc/platform.h"
#include "avg_pool_v2_grad_base.h"
#include "avg_pool_v2_grad_tiling_data.h"

namespace AvgPoolV2GradNHWCNameSpace
{
using namespace AscendC;
using namespace AvgPoolV2Grad;

template <typename T1, typename T3, const uint32_t IS_PAD, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE, const uint32_t COUNT_PAD>
class AvgPoolV2GradKernelNHWC
{
public:
    __aicore__ inline AvgPoolV2GradKernelNHWC(TPipe* pipe, const AvgPoolV2GradNHWCTilingData* __restrict tilingData)
        : pipe_(pipe),tilingData_(tilingData){};
    __aicore__ inline void Init(GM_ADDR grad, GM_ADDR y);
    // __aicore__ inline void ParseTilingData(const AvgPoolV2GradNHWCTilingData& tilingData);
    __aicore__ inline void Process();
    __aicore__ inline void ScalarCompute(int64_t loopNum);
    __aicore__ inline void ProcessPerLoop();
    __aicore__ inline void CopyIn();
    __aicore__ inline void Compute();
    template <const MicroAPI::RegTrait& Trait>
    __aicore__ inline void ConCProcVF(__local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr);
    // __aicore__ inline void ConCMergeWProcVF(__local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr);
    // __aicore__ inline void ConCMergeHWProcVF(__local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ uint32_t* helpAddr);
    // __aicore__ inline void ConCMergeHWProcVFInt64(__local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ uint32_t* helpAddr);
    __aicore__ inline void ProcessNoGradBlock();
    __aicore__ inline void CopyOut();

    TPipe* pipe_ = nullptr;
    TQue<QuePosition::VECIN, BUFFER_NUM> gradQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQue_;
    TBuf<QuePosition::VECCALC> helpBuf_;

    GlobalTensor<T1> yGm_;
    GlobalTensor<T1> gradGm_;
    const AvgPoolV2GradNHWCTilingData* tilingData_;

    uint32_t blockIdx_ = 0;

    int64_t nOutputActual_ = 1;
    int64_t hOutputActual_ = 1;
    int64_t wOutputActual_ = 1;
    int64_t cOutputActual_ = 1;
    int64_t cOutputAligned_ = 1;

    int64_t nAxisIndex_ = 0;
    int64_t hAxisIndex_ = 0;
    int64_t wAxisIndex_ = 0;
    int64_t cAxisIndex_ = 0;

    int64_t hGradActual_ = 0;
    int64_t wGradActual_ = 0;

    int64_t nOutputGradOffset_ = 0;
    int64_t hAxisGradOffset_ = 0;
    int64_t wAxisGradOffset_ = 0;
    int64_t cAxisGradOffset_ = 0;
    int64_t hGradActualStart_ = 0;
    int64_t wGradActualStart_ = 0;

    int64_t gradPlaneSize_ = 1;
    int64_t curHProBatchSize_ = 1;
    int64_t curWProBatchSize_ = 1;
    int64_t curCoreProcessNum_ = 1;

    constexpr static int32_t BLOCK_SIZE = platform::GetUbBlockSize();
    constexpr static int32_t V_REG_SIZE = platform::GetVRegSize();

    constexpr static int64_t MAX_DATA_NUM_IN_ONE_BLOCK = BLOCK_SIZE / sizeof(T1);
    constexpr static int64_t VREG_LENGTH_DATA_NUM_T1 = platform::GetVRegSize() / sizeof(T1);
};

template <typename T1, typename T3, const uint32_t IS_PAD, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE, const uint32_t COUNT_PAD>
__aicore__ inline void AvgPoolV2GradKernelNHWC<T1, T3, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>::Init(
    GM_ADDR grad, GM_ADDR y)
{
    blockIdx_ = GetBlockIdx();
    gradPlaneSize_ = tilingData_->hGrad * tilingData_->wGrad;

    if (blockIdx_ >= tilingData_->usedCoreNum) {
        return;
    }

    curCoreProcessNum_ = (blockIdx_ + 1 == tilingData_->usedCoreNum) ? tilingData_->tailCoreProcessNum : tilingData_->normalCoreProcessNum;
    gradGm_.SetGlobalBuffer((__gm__ T1*)grad);
    yGm_.SetGlobalBuffer((__gm__ T1*)y);

    pipe_->InitBuffer(outputQue_, BUFFER_NUM, tilingData_->outputBufferSize);
    pipe_->InitBuffer(gradQue_, BUFFER_NUM, tilingData_->inputGradBufferSize);
    pipe_->InitBuffer(helpBuf_, HELP_BUFFER);
}

template <typename T1, typename T3, const uint32_t IS_PAD, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE, const uint32_t COUNT_PAD>
__aicore__ inline void AvgPoolV2GradKernelNHWC<T1, T3, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>::Process()  // 核入口
{
    if (blockIdx_ >= tilingData_->usedCoreNum) {
        return;
    }

    for (int64_t loopNum = 0; loopNum < curCoreProcessNum_; loopNum++) {  // 每个loop
        ScalarCompute(loopNum);  // 参数准备
        ProcessPerLoop(); // 处理每个loop
    }
}

template <typename T1, typename T3, const uint32_t IS_PAD, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE, const uint32_t COUNT_PAD>
__aicore__ inline void AvgPoolV2GradKernelNHWC<T1, T3, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>::ScalarCompute(int64_t loopNum)
{
    int64_t baseBlockIdx = blockIdx_ * tilingData_->normalCoreProcessNum + loopNum;  // 总loop索引
    nAxisIndex_ = baseBlockIdx / (tilingData_->hOutputOuter * tilingData_->wOutputOuter * tilingData_->cOutputOuter);  //loop的全局loop n轴索引
    nOutputActual_ = nAxisIndex_ == (tilingData_->nOutputOuter - 1) ? tilingData_->nOutputTail : tilingData_->nOutputInner;  // loop中n维数量

    int64_t tempNTail = baseBlockIdx % (tilingData_->hOutputOuter * tilingData_->wOutputOuter * tilingData_->cOutputOuter);
    cAxisIndex_ = tempNTail / (tilingData_->hOutputOuter * tilingData_->wOutputOuter);  //loop的全局loop c轴索引
    cOutputActual_ = cAxisIndex_ == (tilingData_->cOutputOuter - 1) ? tilingData_->cOutputTail : tilingData_->cOutputInner;  // loop中c维数量
    cOutputAligned_ =
        (cOutputActual_ + MAX_DATA_NUM_IN_ONE_BLOCK - 1) / MAX_DATA_NUM_IN_ONE_BLOCK * MAX_DATA_NUM_IN_ONE_BLOCK;  // ub向上取整c的个数

    int64_t tempCTail = tempNTail % (tilingData_->hOutputOuter * tilingData_->wOutputOuter);
    hAxisIndex_ = tempCTail / (tilingData_->wOutputOuter);
    hOutputActual_ = hAxisIndex_ == (tilingData_->hOutputOuter - 1) ? tilingData_->hOutputTail : tilingData_->hOutputInner;  // loop中h维数量

    wAxisIndex_ = tempCTail % tilingData_->wOutputOuter;
    wOutputActual_ = wAxisIndex_ == (tilingData_->wOutputOuter - 1) ? tilingData_->wOutputTail : tilingData_->wOutputInner;  // loop中w维数量

    hGradActualStart_ = PStart(hAxisIndex_ * tilingData_->hOutputInner, tilingData_->padTop, tilingData_->hKernel, tilingData_->hStride);
    int64_t hGradActualEnd = PEnd(hAxisIndex_ * tilingData_->hOutputInner + hOutputActual_ - 1, tilingData_->padBottom, tilingData_->hStride, tilingData_->hGrad);
    wGradActualStart_ = PStart(wAxisIndex_ * tilingData_->wOutputInner, tilingData_->padLeft, tilingData_->wKernel, tilingData_->wStride);
    int64_t wGradActualEnd = PEnd(wAxisIndex_ * tilingData_->wOutputInner + wOutputActual_ - 1, tilingData_->padRight, tilingData_->wStride, tilingData_->wGrad);
    hGradActual_ = hGradActualEnd - hGradActualStart_;
    wGradActual_ = wGradActualEnd - wGradActualStart_;

    curHProBatchSize_ = tilingData_->hProBatchSize > hGradActual_ ? hGradActual_ : tilingData_->hProBatchSize;
    curWProBatchSize_ = tilingData_->wProBatchSize > wGradActual_ ? wGradActual_ : tilingData_->wProBatchSize;

    nOutputGradOffset_ = nAxisIndex_ * tilingData_->nOutputInner * gradPlaneSize_ * tilingData_->cOutput;
    hAxisGradOffset_ = hGradActualStart_ * tilingData_->wGrad * tilingData_->cOutput;
    wAxisGradOffset_ = wGradActualStart_ * tilingData_->cOutput;
    cAxisGradOffset_ = cAxisIndex_ * tilingData_->cOutputInner;
}

template <typename T1, typename T3, const uint32_t IS_PAD, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE, const uint32_t COUNT_PAD>
__aicore__ inline void AvgPoolV2GradKernelNHWC<T1, T3, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>::ProcessPerLoop()
{
    if (hGradActual_ <= 0 || wGradActual_ <= 0) {
        ProcessNoGradBlock();  // ceilMode为false时，最后的尾块可能是这种情况
        return;
    }

    CopyIn();
    Compute();
    CopyOut();
}

template <typename T1, typename T3, const uint32_t IS_PAD, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE, const uint32_t COUNT_PAD>
__aicore__ inline void AvgPoolV2GradKernelNHWC<T1, T3, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>::CopyIn()
{
    LocalTensor<T1> gradLocal = gradQue_.AllocTensor<T1>();

    int64_t gradGmOffset = nOutputGradOffset_ + hAxisGradOffset_ + wAxisGradOffset_ + cAxisGradOffset_;

    DataCopyPadExtParams<T1> paramsT1 = {false, 0, 0, 0};
    LoopModeParams loopModeParamsT1;
    loopModeParamsT1.loop1Size = hGradActual_;
    loopModeParamsT1.loop2Size = nOutputActual_;
    loopModeParamsT1.loop1SrcStride = tilingData_->wGrad * tilingData_->cOutput * sizeof(T1);
    loopModeParamsT1.loop2SrcStride = gradPlaneSize_ * tilingData_->cOutput * sizeof(T1);
    loopModeParamsT1.loop1DstStride = wGradActual_ * cOutputAligned_ * sizeof(T1);
    loopModeParamsT1.loop2DstStride = hGradActual_ * wGradActual_ * cOutputAligned_ * sizeof(T1);

    SetLoopModePara(loopModeParamsT1, DataCopyMVType::OUT_TO_UB);
    DataCopyExtParams copyOutParamT1 = {
        static_cast<uint16_t>(wGradActual_),
        static_cast<uint32_t>(cOutputActual_ * sizeof(T1)),
        static_cast<uint32_t>((tilingData_->cOutput - cOutputActual_) * sizeof(T1)),
        static_cast<uint32_t>(0), static_cast<uint32_t>(0)};
    DataCopyPad(gradLocal, gradGm_[gradGmOffset], copyOutParamT1, paramsT1);

    ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
    gradQue_.EnQue(gradLocal);
}

template <typename T1, typename T3, const uint32_t IS_PAD, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE, const uint32_t COUNT_PAD>
__aicore__ inline void AvgPoolV2GradKernelNHWC<T1, T3, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>::Compute()
{
    uint32_t calCount = tilingData_->outputBufferSize / sizeof(computeType);
    LocalTensor<computeType> yLocal = outputQue_.AllocTensor<computeType>();
    Duplicate(yLocal, computeType(0), calCount);

    LocalTensor<T1> gradLocal = gradQue_.DeQue<T1>();

    __local_mem__ computeType* yAddr = (__local_mem__ computeType*)yLocal.GetPhyAddr();
    __local_mem__ T1* gradAddr = (__local_mem__ T1*)gradLocal.GetPhyAddr();

    uint16_t computeSize = V_REG_SIZE / sizeof(float);
    uint16_t concurrencyCount = computeSize / cOutputActual_;
    if (concurrencyCount < 2) {
        ConCProcVF<AscendC::MicroAPI::RegTraitNumOne>(yAddr, gradAddr);
    } else {
        uint32_t wFullBatchCount = wGradActual_ / curWProBatchSize_;
        uint16_t hConcurrentCount = concurrencyCount / wFullBatchCount;
        // if (hConcurrentCount < 2) {
        //     ConCMergeWProcVF(yAddr, gradAddr);
        // } else {
        //     LocalTensor<uint32_t> helpTensor = helpBuf_.Get<uint32_t>();
        //     __local_mem__ uint32_t* helpAddr = (__local_mem__ uint32_t*)helpTensor.GetPhyAddr();
        //     if constexpr (std::is_same<T3, int64_t>::value) {
        //         ConCMergeHWProcVFInt64(yAddr, gradAddr, helpAddr);
        //     } else {
        //         ConCMergeHWProcVF(yAddr, gradAddr, helpAddr);
        //     }
        // }
    }

    if constexpr (std::negation<std::is_same<T1, float>>::value) {
        Cast(yLocal.ReinterpretCast<T1>(), yLocal, RoundMode::CAST_RINT, calCount);
    }

    outputQue_.EnQue(yLocal);
    gradQue_.FreeTensor(gradLocal);
}

template <typename T1, typename T3, const uint32_t IS_PAD, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE, const uint32_t COUNT_PAD>
__aicore__ inline void AvgPoolV2GradKernelNHWC<T1, T3, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>::CopyOut()
{
    LocalTensor<T1> yLocal = outputQue_.DeQue<T1>();

    int64_t outputPlaneSize = tilingData_->hOutput * tilingData_->wOutput * tilingData_->cOutput;
    int64_t nOutputAxisOffset = nAxisIndex_ * tilingData_->nOutputInner * outputPlaneSize;
    int64_t hOutputAxisOffset = hAxisIndex_ * tilingData_->hOutputInner * tilingData_->wOutput * tilingData_->cOutput;
    int64_t wOutputAxisOffset = wAxisIndex_ * tilingData_->wOutputInner * tilingData_->cOutput;
    int64_t cOutputAxisOffset = cAxisIndex_ * tilingData_->cOutputInner;
    int64_t outputGmOffset = nOutputAxisOffset + hOutputAxisOffset + wOutputAxisOffset + cOutputAxisOffset;

    LoopModeParams loopModeParamsT1;
    loopModeParamsT1.loop1Size = hOutputActual_;
    loopModeParamsT1.loop2Size = nOutputActual_;
    loopModeParamsT1.loop1SrcStride = wOutputActual_ * cOutputAligned_ * sizeof(T1);
    loopModeParamsT1.loop2SrcStride = hOutputActual_ * wOutputActual_ * cOutputAligned_ * sizeof(T1);
    loopModeParamsT1.loop1DstStride = tilingData_->wOutput * tilingData_->cOutput * sizeof(T1);
    loopModeParamsT1.loop2DstStride = outputPlaneSize * sizeof(T1);

    SetLoopModePara(loopModeParamsT1, DataCopyMVType::UB_TO_OUT);
    DataCopyExtParams copyOutParamT1 = {static_cast<uint16_t>(wOutputActual_),
                                        static_cast<uint32_t>(cOutputActual_ * sizeof(T1)), static_cast<uint32_t>(0),
                                        static_cast<uint32_t>((tilingData_->cOutput - cOutputActual_) * sizeof(T1)),
                                        static_cast<uint32_t>(0)};

    DataCopyPad(yGm_[outputGmOffset], yLocal, copyOutParamT1);
    ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
    outputQue_.FreeTensor(yLocal);
}

template <typename T1>
__aicore__ inline void GetContinuousInput(MicroAPI::RegTensor<computeType>& gradReg, __local_mem__ T1* gradAddr,
                                          uint32_t gradOffset)
{
    if constexpr (std::negation<std::is_same<T1, float>>::value) {
        AscendC::MicroAPI::RegTensor<T1> gradRegT1;
        AscendC::MicroAPI::MaskReg allMaskU32 =
            AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();

        AscendC::MicroAPI::DataCopy(gradRegT1, gradAddr + gradOffset);
        AscendC::MicroAPI::UnPack((AscendC::MicroAPI::RegTensor<uint32_t>&)gradRegT1,
                                  (AscendC::MicroAPI::RegTensor<uint16_t>&)gradRegT1);  // 拆成32
        AscendC::MicroAPI::Cast<computeType, T1, castTraitT1ComputeType>(gradReg, gradRegT1, allMaskU32);
    } else {
        AscendC::MicroAPI::DataCopy(gradReg, gradAddr + gradOffset);
    }
}

template <typename T, const MicroAPI::RegTrait& Trait, const uint32_t COUNT_PAD>
__aicore__ inline void ComputeDivisor(
    MicroAPI::RegTensor<int32_t>& divisorW, MicroAPI::RegTensor<T, Trait>& outWStart,
    MicroAPI::RegTensor<T, Trait>& zeroConstRegT, int32_t wOutput, uint16_t padW, uint16_t padRightW, uint16_t kW,
    uint32_t count)
{
    uint32_t numT = count;
    AscendC::MicroAPI::MaskReg maskT = AscendC::MicroAPI::UpdateMask<T, Trait>(numT);
    AscendC::MicroAPI::RegTensor<T, Trait> wStartReg;
    AscendC::MicroAPI::RegTensor<T, Trait> wEndReg;

    AscendC::MicroAPI::Adds(wStartReg, outWStart, T(-padW), maskT);
    AscendC::MicroAPI::Adds(wEndReg, wStartReg, T(kW), maskT);
    AscendC::MicroAPI::Mins(wEndReg, wEndReg, T(wOutput + padRightW), maskT);

    if constexpr (COUNT_PAD == 0) {
        AscendC::MicroAPI::Max(wStartReg, wStartReg, zeroConstRegT, maskT);
        AscendC::MicroAPI::Mins(wEndReg, wEndReg, wOutput, maskT);
    }

    AscendC::MicroAPI::Sub(
        divisorW, (AscendC::MicroAPI::RegTensor<int32_t>&)wEndReg, (AscendC::MicroAPI::RegTensor<int32_t>&)wStartReg,
        maskT);
}

template <typename T, const MicroAPI::RegTrait& Trait, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE,
    const uint32_t COUNT_PAD>
__aicore__ inline void GenDivisor(
    MicroAPI::RegTensor<int32_t>& divisorReg, MicroAPI::RegTensor<T, Trait>& outWStart,
    MicroAPI::RegTensor<T, Trait>& outHStart, MicroAPI::RegTensor<T, Trait>& zeroConstRegT, int32_t hOutput,
    int32_t wOutput, uint16_t padH, uint16_t padW, uint16_t padDownH, uint16_t padRightW, uint16_t kH, uint16_t kW,
    int32_t divisorOverride, uint32_t count)
{
    if constexpr (HAS_DIVISOR == 1) {
        AscendC::MicroAPI::Duplicate(divisorReg, divisorOverride);
    } else if constexpr (IS_CHECK_RANGE == 1) {
        AscendC::MicroAPI::RegTensor<int32_t> divisorW;
        AscendC::MicroAPI::RegTensor<int32_t> divisorH;
        uint32_t numI32 = count;
        AscendC::MicroAPI::MaskReg maskI32 = AscendC::MicroAPI::UpdateMask<int32_t>(numI32);
        ComputeDivisor<T, Trait, COUNT_PAD>(divisorW, outWStart, zeroConstRegT, wOutput, padW, padRightW, kW, count);
        ComputeDivisor<T, Trait, COUNT_PAD>(divisorH, outHStart, zeroConstRegT, hOutput, padH, padDownH, kH, count);
        AscendC::MicroAPI::Mul(divisorReg, divisorW, divisorH, maskI32);
    } else {
        AscendC::MicroAPI::Duplicate(divisorReg, int32_t(kH * kW));
    }
}

template <typename T1, typename T3, const uint32_t IS_PAD, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE, const uint32_t COUNT_PAD>
__aicore__ inline void DoSingleCNhwc(__local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr,
                                        uint32_t gradOffset, uint32_t gradMaskCount,
                                        int64_t curHIndex, int64_t curWIndex, int32_t hOutputActual, int32_t wOutputActual,
                                        int32_t cOutputAligned, int32_t cOffset, int32_t nOffset, int32_t cOutputActual,
                                        MicroAPI::RegTensor<int32_t>& zeroConstReg,
                                        int32_t hMax, int32_t wMax,
                                        uint16_t kH, uint16_t kW, MicroAPI::RegTensor<int32_t>& divisorReg,
                                        int32_t hIndex, int32_t wIndex)
{

    int32_t scatterStartIndex;
    AscendC::MicroAPI::RegTensor<int32_t> scatterIndexReg;
    AscendC::MicroAPI::RegTensor<int32_t> scatterStartIndexReg;
    AscendC::MicroAPI::RegTensor<int32_t> hIndexReg;
    AscendC::MicroAPI::RegTensor<int32_t> wIndexReg;
    AscendC::MicroAPI::RegTensor<int32_t> cIndexReg;
    AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
    AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
    AscendC::MicroAPI::RegTensor<computeType> gradReg;

    AscendC::MicroAPI::Arange(cIndexReg, cOffset);

    uint32_t maskI32 = gradMaskCount;
    AscendC::MicroAPI::MaskReg maskI32_ = AscendC::MicroAPI::UpdateMask<int32_t>(maskI32);

    GetContinuousInput(gradReg, gradAddr, gradOffset);
    scatterStartIndex = hIndex * wOutputActual * cOutputAligned + wIndex * cOutputAligned;
    AscendC::MicroAPI::Adds(scatterStartIndexReg, cIndexReg, scatterStartIndex, maskI32_);

    for (uint16_t hIdx = 0; hIdx < kH; hIdx++) {
        int32_t hKernelOffset = hIdx * wOutputActual * cOutputAligned;
        for (uint16_t wIdx = 0; wIdx < kW; wIdx++) {
            T3 wOutIndex = wIdx + wIndex;
            T3 hOutIndex = hIdx + hIndex;
            if (wOutIndex >= wMax || wOutIndex < 0 || hOutIndex >= hMax || hOutIndex < 0) {
                continue;
            }
            uint32_t num1 = gradMaskCount;
            AscendC::MicroAPI::MaskReg computeI32 = AscendC::MicroAPI::UpdateMask<int32_t>(num1);

            int32_t scatterIndexOffsetTotal = nOffset + hKernelOffset + wIdx * cOutputAligned;
            AscendC::MicroAPI::Adds(scatterIndexReg, scatterStartIndexReg, scatterIndexOffsetTotal, computeI32);

            uint32_t gradMask = gradMaskCount;
            AscendC::MicroAPI::MaskReg pregRes = AscendC::MicroAPI::UpdateMask<int32_t>(gradMask);
            GradientAcc(yAddr, gradReg, scatterIndexReg, divisorReg, pregRes);
        }
    }
}


template <typename T1, typename T3, const uint32_t IS_PAD, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE, const uint32_t COUNT_PAD>
__aicore__ inline void AvgPoolV2GradKernelNHWC<T1, T3, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>::ProcessNoGradBlock()
{
    uint32_t calcCount = static_cast<uint32_t>(tilingData_->outputBufferSize) / sizeof(T1);
    LocalTensor<T1> yLocal = outputQue_.AllocTensor<T1>();
    Duplicate(yLocal, T1(0), calcCount);
    outputQue_.EnQue(yLocal);
    CopyOut();
    return;
}

template <typename T1, typename T3, const uint32_t IS_PAD, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE, const uint32_t COUNT_PAD>
template <const MicroAPI::RegTrait& Trait>
__aicore__ inline void AvgPoolV2GradKernelNHWC<T1, T3, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>::ConCProcVF(
    __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr)
{
    int64_t wOutput = tilingData_->wOutput;
    int64_t hOutput = tilingData_->hOutput;

    uint16_t nOutputActual = static_cast<uint16_t>(nOutputActual_);
    int64_t hOutputActual = hOutputActual_;
    int64_t wOutputActual = wOutputActual_;

    int64_t curHIndex = hAxisIndex_ * tilingData_->hOutputInner;
    int64_t curWIndex = wAxisIndex_ * tilingData_->wOutputInner;

    uint16_t hGradActual = hGradActual_;
    uint16_t wGradActual = wGradActual_;
    uint16_t cOutputAligned = cOutputAligned_;
    uint16_t cOutputActual = cOutputActual_;
    uint16_t kH = static_cast<uint16_t>(tilingData_->hKernel);
    uint16_t kW = static_cast<uint16_t>(tilingData_->wKernel);
    uint16_t padH = static_cast<uint16_t>(tilingData_->padTop);
    uint16_t padDownH = static_cast<uint16_t>(tilingData_->padBottom);
    uint16_t padW = static_cast<uint16_t>(tilingData_->padLeft);
    uint16_t padRightW = static_cast<uint16_t>(tilingData_->padRight);
    int32_t divisorOverride = static_cast<int32_t>(tilingData_->divisorOverride);
    uint32_t hGradActualStart = static_cast<uint32_t>(hGradActualStart_);
    uint32_t wGradActualStart = static_cast<uint32_t>(wGradActualStart_);
    uint32_t strideH = static_cast<uint32_t>(tilingData_->hStride);
    uint32_t strideW = static_cast<uint32_t>(tilingData_->wStride);

    uint16_t computeSizeFP32 = V_REG_SIZE / sizeof(float);
    uint16_t cRepeatimes = cOutputActual / computeSizeFP32;
    uint16_t cRemain = cOutputActual - cRepeatimes * computeSizeFP32;
    uint16_t cRemainLoopTimes = cRemain == 0 ? 0 : 1;

    for (uint16_t nIdx = 0; nIdx < nOutputActual; ++nIdx) {
        uint32_t nOffset = nIdx * hOutputActual * wOutputActual * cOutputAligned;
        for (uint16_t hIdx = 0; hIdx < hGradActual; ++hIdx) {
            T3 hGradOffset = hIdx + hGradActualStart;
            for (uint16_t wIdx = 0; wIdx < wGradActual; ++wIdx) {
                T3 wGradOffset = wIdx + wGradActualStart;
                __VEC_SCOPE__
                {
                    AscendC::MicroAPI::RegTensor<T3, Trait> outWStart;
                    AscendC::MicroAPI::RegTensor<T3, Trait> outHStart;
                    AscendC::MicroAPI::RegTensor<int32_t> divisorReg;
                    AscendC::MicroAPI::Duplicate(outHStart, T3(hGradOffset * strideH));
                    AscendC::MicroAPI::Duplicate(outWStart, T3(wGradOffset * strideW));
                    AscendC::MicroAPI::RegTensor<int32_t> zeroConstReg;
                    AscendC::MicroAPI::Duplicate(zeroConstReg, int32_t(0));
                    AscendC::MicroAPI::RegTensor<T3, Trait> zeroConstRegT;
                    AscendC::MicroAPI::Duplicate(zeroConstRegT, T3(0));

                    for (uint16_t cIdx = 0; cIdx < cRepeatimes; ++cIdx) {
                        uint32_t cOffset = cIdx * computeSizeFP32;
                        uint32_t gradOffset = ((nIdx * hGradActual + hIdx) * wGradActual + wIdx) * cOutputAligned + cOffset;  // 当前grad的一维索引
                        T3 hIndex = hGradOffset * strideH - curHIndex;
                        T3 wIndex = wGradOffset * strideW - curWIndex;
                        if constexpr (IS_PAD == 1) {
                            hIndex = hIndex - padH;
                            wIndex = wIndex - padW;
                        }

                        GenDivisor<T3, Trait, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>(
                            divisorReg, outWStart, outHStart, zeroConstRegT, hOutput, wOutput, padH, padW, padDownH,
                            padRightW, kH, kW, divisorOverride, uint32_t(computeSizeFP32)
                        );

                        DoSingleCNhwc<T1, T3, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>(yAddr, gradAddr, gradOffset, computeSizeFP32,
                                                                    curHIndex, curWIndex, hOutputActual, wOutputActual, cOutputAligned,
                                                                    cOffset, nOffset, cOutputActual, zeroConstReg,
                                                                    int32_t(hOutputActual), int32_t(wOutputActual), kH, kW, divisorReg, hIndex, wIndex);
                    }

                    // cRemain
                    for (uint16_t cIdx = 0; cIdx < cRemainLoopTimes; ++cIdx) {
                        uint32_t cOffset = cRepeatimes * computeSizeFP32;
                        uint32_t gradOffset =
                            ((nIdx * hGradActual + hIdx) * wGradActual + wIdx) * cOutputAligned + cOffset;

                        T3 hIndex = hGradOffset * strideH - curHIndex;
                        T3 wIndex = wGradOffset * strideW - curWIndex;
                        if constexpr (IS_PAD == 1) {
                            hIndex = hIndex - padH;
                            wIndex = wIndex - padW;
                        }

                        GenDivisor<T3, Trait, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>(
                            divisorReg, outWStart, outHStart, zeroConstRegT, hOutput, wOutput, padH, padW, padDownH,
                            padRightW, kH, kW, divisorOverride, uint32_t(cRemain)
                        );

                        DoSingleCNhwc<T1, T3, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>(yAddr, gradAddr, gradOffset, cRemain,
                                                                    curHIndex, curWIndex, hOutputActual, wOutputActual, cOutputAligned,
                                                                    cOffset, nOffset, cOutputActual, zeroConstReg,
                                                                    int32_t(hOutputActual), int32_t(wOutputActual), kH, kW, divisorReg, hIndex, wIndex);
                    }
                }
            }
        }
    }
}

}  // namespace AvgPoolV2GradNHWCNameSpace
#endif  // AVG_POOL_V2_GRAD_NHWC_KERNEL_H_
