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

namespace AvgPoolV2GradNHWCNameSpace {

using namespace AscendC;
using namespace AvgPoolV2Grad;

// template <typename T1, typename T2, typename T3>
// __aicore__ inline void GetContinuousInput(
//     MicroAPI::RegTensor<T3>& argmaxReg, MicroAPI::RegTensor<computeType>& gradReg, __local_mem__ T1* gradAddr,
//     __local_mem__ T2* argmaxAddr, uint32_t argmaxOffset)
// {
//     if constexpr (std::negation<std::is_same<T1, float>>::value) {
//         AscendC::MicroAPI::RegTensor<T1> gradRegT1;
//         AscendC::MicroAPI::MaskReg allMaskU32 =
//             AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();

//         AscendC::MicroAPI::DataCopy(gradRegT1, gradAddr + argmaxOffset);
//         AscendC::MicroAPI::UnPack(
//             (AscendC::MicroAPI::RegTensor<uint32_t>&)gradRegT1, (AscendC::MicroAPI::RegTensor<uint16_t>&)gradRegT1);
//         AscendC::MicroAPI::Cast<computeType, T1, castTraitT1ComputeType>(gradReg, gradRegT1, allMaskU32);
//     } else {
//         AscendC::MicroAPI::DataCopy(gradReg, gradAddr + argmaxOffset);
//     }

//     if constexpr (std::is_same<T3, int32_t>::value && std::is_same<T2, int32_t>::value) {
//         AscendC::MicroAPI::DataCopy(argmaxReg, argmaxAddr + argmaxOffset);
//     } else if constexpr (std::is_same<T3, int32_t>::value && std::is_same<T2, int64_t>::value) {
//         AscendC::MicroAPI::RegTensor<T2, AscendC::MicroAPI::RegTraitNumTwo> argmaxRegTwo;
//         AscendC::MicroAPI::DataCopy(argmaxRegTwo, argmaxAddr + argmaxOffset);
//         argmaxReg = (AscendC::MicroAPI::RegTensor<T3>&)argmaxRegTwo.reg[0];
//     } else if constexpr (std::is_same<T3, int64_t>::value && std::is_same<T2, int64_t>::value) {
//         AscendC::MicroAPI::DataCopy(argmaxReg, argmaxAddr + argmaxOffset);
//     }
// }

// template <typename T1, typename T2, typename T3, const uint32_t IS_CHECK_RANGE>
// __aicore__ inline void DoSingleCNhwc(
//     __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ T2* argmaxAddr, uint32_t
//     argmaxOffset, uint32_t argmaxMaskCount, int64_t curHIndex, int64_t curWIndex, int32_t wOutputActual, int32_t
//     cOutputAligned, int32_t cOffset, int32_t nOffset, int32_t cOutputActual, MicroAPI::RegTensor<int32_t>&
//     zeroConstReg, MicroAPI::RegTensor<int32_t>& wMaxReg, MicroAPI::RegTensor<int32_t>& hMaxReg,
//     MicroAPI::RegTensor<T3>& wOutputConstReg)
// {
//     AscendC::MicroAPI::RegTensor<computeType> gradReg;
//     AscendC::MicroAPI::RegTensor<T3> argmaxReg;
//     // 相对索引
//     AscendC::MicroAPI::RegTensor<int32_t> hIndexReg;
//     AscendC::MicroAPI::RegTensor<int32_t> wIndexReg;

//     GetContinuousInput(argmaxReg, gradReg, gradAddr, argmaxAddr, argmaxOffset);
//     IndexConvNhwc<T3, 0>(
//         argmaxReg, hIndexReg, wIndexReg, wOutputConstReg, curHIndex, curWIndex, wOutputActual, cOutputAligned,
//         cOffset, nOffset, cOutputActual);
//     uint32_t argmaxMask = argmaxMaskCount;
//     AscendC::MicroAPI::MaskReg pregArgmax = AscendC::MicroAPI::UpdateMask<int32_t>(argmaxMask);
//     if constexpr (IS_CHECK_RANGE == 1) {
//         FilterMask(pregArgmax, hIndexReg, wIndexReg, zeroConstReg, wMaxReg, hMaxReg);
//     }

//     GradientAcc<T3>(yAddr, gradReg, argmaxReg, pregArgmax);
// }

template <
    typename T1, const uint32_t IS_PAD, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE,
    const uint32_t COUNT_PAD>
__aicore__ inline void DoMulCNhwc(
    __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, MicroAPI::RegTensor<uint32_t>& parallelRegIndex,
    uint32_t gradMaskCount, int32_t nOffset, int32_t wOutputActual, int32_t cOutputAligned,
    MicroAPI::RegTensor<int32_t>& zeroConstReg, MicroAPI::RegTensor<int32_t>& wMaxReg,
    MicroAPI::RegTensor<int32_t>& hMaxReg, uint16_t kH, uint16_t kW, int32_t divisorOverride,
    MicroAPI::RegTensor<int32_t>& wIndexReg, MicroAPI::RegTensor<int32_t>& hIndexReg)
{
    AscendC::MicroAPI::RegTensor<computeType> gradReg;
    AscendC::MicroAPI::RegTensor<int32_t> divisorReg;
    AscendC::MicroAPI::RegTensor<int32_t> scatterIndexReg;
    AscendC::MicroAPI::RegTensor<int32_t> tmpReg;

    uint32_t maskT1 = gradMaskCount;
    AscendC::MicroAPI::MaskReg pregT1 = AscendC::MicroAPI::UpdateMask<T1>(maskT1);
    uint32_t maskI32 = gradMaskCount;
    AscendC::MicroAPI::MaskReg pregI32 = AscendC::MicroAPI::UpdateMask<int32_t>(maskI32);
    GetConCurrentInput<T1>(gradReg, gradAddr, parallelRegIndex, pregT1);

    if constexpr (HAS_DIVISOR == 1) {
        AscendC::MicroAPI::Duplicate(divisorReg, divisorOverride);
    } else if constexpr (COUNT_PAD == 1 || IS_PAD == 0) {
        AscendC::MicroAPI::Duplicate(divisorReg, int32_t(kH * kW));
    } else {
        ComputeDivisor(divisorReg, wIndexReg, hIndexReg, zeroConstReg, wMaxReg, hMaxReg, kH, kW, pregI32);
    }

    uint32_t num1 = gradMaskCount;
    AscendC::MicroAPI::MaskReg computeI32 = AscendC::MicroAPI::UpdateMask<int32_t>(num1);
    AscendC::MicroAPI::Muls(scatterIndexReg, hIndexReg, wOutputActual * cOutputAligned, computeI32);
    AscendC::MicroAPI::Muls(tmpReg, wIndexReg, cOutputAligned, computeI32);
    AscendC::MicroAPI::Add(scatterIndexReg, scatterIndexReg, tmpReg, computeI32);

    for (uint16_t hIdx = 0; hIdx < kH; hIdx++) {
        int32_t hKernelOffset = hIdx * wOutputActual * cOutputAligned;
        for (uint16_t wIdx = 0; wIdx < kW; wIdx++) {
            int32_t scatterIndexOffsetTotal = nOffset + hKernelOffset + wIdx * cOutputAligned;
            AscendC::MicroAPI::Adds(scatterIndexReg, scatterIndexReg, scatterIndexOffsetTotal, computeI32);

            AscendC::MicroAPI::Adds(wIndexReg, wIndexReg, int32_t(wIdx), computeI32);
            AscendC::MicroAPI::Adds(hIndexReg, hIndexReg, int32_t(hIdx), computeI32);

            uint32_t gradMask = gradMaskCount;
            AscendC::MicroAPI::MaskReg pregRes = AscendC::MicroAPI::UpdateMask<int32_t>(gradMask);
            if constexpr (IS_CHECK_RANGE == 1) {
                FilterMask(pregRes, hIndexReg, wIndexReg, zeroConstReg, wMaxReg, hMaxReg);
            }

            GradientAcc(yAddr, gradReg, scatterIndexReg, divisorReg, pregRes);
        }
    }
}

template <typename T, const MicroAPI::RegTrait& Trait = MicroAPI::RegTraitNumOne>
__aicore__ inline void ComputeOutRegStart(
    MicroAPI::RegTensor<T, Trait>& outRegStart, MicroAPI::RegTensor<T, Trait>& initialRegIndex, T wGradOffset,
    T strideW)
{
    AscendC::MicroAPI::MaskReg allMask = AscendC::MicroAPI::CreateMask<T, AscendC::MicroAPI::MaskPattern::ALL, Trait>();
    AscendC::MicroAPI::Adds(outRegStart, initialRegIndex, wGradOffset, allMask);
    AscendC::MicroAPI::Muls(outRegStart, outRegStart, strideW, allMask);
}

template <typename T, const uint32_t IS_PAD, const MicroAPI::RegTrait& Trait = MicroAPI::RegTraitNumOne>
__aicore__ inline void ComputeOutWHIndex(
    MicroAPI::RegTensor<int32_t>& wIndexReg, MicroAPI::RegTensor<int32_t>& hIndexReg,
    MicroAPI::RegTensor<T, Trait>& outWStart, MicroAPI::RegTensor<T, Trait>& outHStart, T curWIndex, T curHIndex,
    uint16_t padH, uint16_t padW, uint32_t count)
{
    AscendC::MicroAPI::RegTensor<T, Trait> wIndexRegTwo;
    AscendC::MicroAPI::RegTensor<T, Trait> hIndexRegTwo;
    uint32_t numT = count;
    uint32_t numI32 = count;
    AscendC::MicroAPI::MaskReg maskT = AscendC::MicroAPI::UpdateMask<T, Trait>(numT);
    AscendC::MicroAPI::MaskReg maskI32 = AscendC::MicroAPI::UpdateMask<int32_t>(numI32);
    AscendC::MicroAPI::Adds(wIndexRegTwo, outWStart, T(-curWIndex), maskT);
    AscendC::MicroAPI::Adds(hIndexRegTwo, outHStart, T(-curHIndex), maskT);
    wIndexReg = (AscendC::MicroAPI::RegTensor<int32_t>&)wIndexRegTwo.reg[0];
    hIndexReg = (AscendC::MicroAPI::RegTensor<int32_t>&)hIndexRegTwo.reg[0];
    if constexpr (IS_PAD == 1) {
        AscendC::MicroAPI::Adds(wIndexReg, wIndexReg, int32_t(-padW), maskI32);
        AscendC::MicroAPI::Adds(hIndexReg, hIndexReg, int32_t(-padH), maskI32);
    }
}

template <typename T, const MicroAPI::RegTrait& Trait = MicroAPI::RegTraitNumOne>
__aicore__ inline void GenInitial1DIndices(MicroAPI::RegTensor<T, Trait>& indexReg, int64_t colGenRate)
{
    AscendC::MicroAPI::Arange(indexReg, 0);
    AscendC::MicroAPI::MaskReg preg = AscendC::MicroAPI::CreateMask<T, AscendC::MicroAPI::MaskPattern::ALL, Trait>();
    AscendC::MicroAPI::Muls(indexReg, indexReg, T(colGenRate), preg);
}

template <typename T>
__aicore__ inline void GenInitial3DIndices(
    MicroAPI::RegTensor<T>& indexReg, int64_t colGenRate, int64_t rowGenRate, int64_t colNum, int64_t fullBatchColNum,
    int64_t cOutputActual, int64_t cOutputAligned)
{
    AscendC::MicroAPI::Arange(indexReg, 0);
    AscendC::MicroAPI::RegTensor<T> segmentScalarReg;
    AscendC::MicroAPI::RegTensor<T> segmentIncReg;
    AscendC::MicroAPI::RegTensor<T> segmentScalarReg2;
    AscendC::MicroAPI::RegTensor<T> segmentIncReg2;
    AscendC::MicroAPI::RegTensor<T> constReg;
    AscendC::MicroAPI::MaskReg preg = AscendC::MicroAPI::CreateMask<T, AscendC::MicroAPI::MaskPattern::ALL>();
    AscendC::MicroAPI::Duplicate(constReg, T(fullBatchColNum * cOutputActual));

    AscendC::MicroAPI::Div(segmentScalarReg, indexReg, constReg, preg);

    AscendC::MicroAPI::Muls(segmentIncReg, segmentScalarReg, T(fullBatchColNum * cOutputActual), preg);
    AscendC::MicroAPI::Sub(segmentIncReg, indexReg, segmentIncReg, preg);

    AscendC::MicroAPI::Muls(segmentScalarReg, segmentScalarReg, T(rowGenRate * colNum * cOutputAligned), preg);

    AscendC::MicroAPI::Duplicate(constReg, T(cOutputActual));
    AscendC::MicroAPI::Div(segmentScalarReg2, segmentIncReg, constReg, preg);

    AscendC::MicroAPI::Muls(segmentIncReg2, segmentScalarReg2, T(cOutputActual), preg);
    AscendC::MicroAPI::Sub(segmentIncReg2, segmentIncReg, segmentIncReg2, preg);

    AscendC::MicroAPI::Muls(segmentScalarReg2, segmentScalarReg2, T(colGenRate * cOutputAligned), preg);

    AscendC::MicroAPI::Add(indexReg, segmentIncReg2, segmentScalarReg2, preg);
    AscendC::MicroAPI::Add(indexReg, indexReg, segmentScalarReg, preg);
}

template <typename T>
__aicore__ inline void Gen3DIndexOne(
    MicroAPI::RegTensor<T>& indexReg, int64_t rowGenRate, int64_t colNum, int64_t cOutputActual, int64_t cOutputAligned)
{
    AscendC::MicroAPI::Arange(indexReg, 0);
    AscendC::MicroAPI::RegTensor<T> segmentScalarReg;
    AscendC::MicroAPI::RegTensor<T> segmentIncReg;
    AscendC::MicroAPI::RegTensor<T> constReg;
    AscendC::MicroAPI::MaskReg preg = AscendC::MicroAPI::CreateMask<T, AscendC::MicroAPI::MaskPattern::ALL>();
    AscendC::MicroAPI::Duplicate(constReg, T(cOutputActual));

    AscendC::MicroAPI::Div(segmentScalarReg, indexReg, constReg, preg);

    AscendC::MicroAPI::Muls(segmentIncReg, segmentScalarReg, T(cOutputActual), preg);
    AscendC::MicroAPI::Sub(segmentIncReg, indexReg, segmentIncReg, preg);

    AscendC::MicroAPI::Muls(segmentScalarReg, segmentScalarReg, T(rowGenRate * colNum * cOutputAligned), preg);
    AscendC::MicroAPI::Add(indexReg, segmentScalarReg, segmentIncReg, preg);
}

template <
    typename T1, typename T3, const uint32_t IS_PAD, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE,
    const uint32_t COUNT_PAD>
class AvgPoolV2GradKernelNHWC {
public:
    __aicore__ inline AvgPoolV2GradKernelNHWC(TPipe* pipe, const AvgPoolV2GradNHWCTilingData* __restrict tilingData)
        : pipe_(pipe), tilingData_(tilingData){};
    __aicore__ inline void Init(GM_ADDR grad, GM_ADDR y);
    __aicore__ inline void Process();
    __aicore__ inline void ScalarCompute(int64_t loopNum);
    __aicore__ inline void ProcessPerLoop();
    __aicore__ inline void CopyIn();
    __aicore__ inline void Compute();
    // __aicore__ inline void ConCProcVF(
    //     __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ T2* argmaxAddr);
    template <const MicroAPI::RegTrait& Trait>
    __aicore__ inline void ConCMergeWProcVF(__local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr);
    template <const MicroAPI::RegTrait& Trait>
    __aicore__ inline void ConCMergeHWProcVF(__local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr);
    // __aicore__ inline void ConCMergeHWProcVFInt64(
    //     __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ T2* argmaxAddr,
    //     __local_mem__ uint32_t* helpAddr);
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
    int64_t curCoreProcessNum_ = 1;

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
    int64_t hGradActualStart_ = 0;
    int64_t wGradActualStart_ = 0;

    int64_t nOutputGradOffset_ = 0;
    int64_t hAxisGradOffset_ = 0;
    int64_t wAxisGradOffset_ = 0;
    int64_t cAxisGradOffset_ = 0;

    int64_t gradPlaneSize_ = 1;
    int64_t curHProBatchSize_ = 1;
    int64_t curWProBatchSize_ = 1;

    constexpr static int32_t BLOCK_SIZE = platform::GetUbBlockSize();
    constexpr static int32_t V_REG_SIZE = platform::GetVRegSize();

    constexpr static int64_t MAX_DATA_NUM_IN_ONE_BLOCK = BLOCK_SIZE / sizeof(T1);
    constexpr static int64_t VREG_LENGTH_DATA_NUM_T1 = platform::GetVRegSize() / sizeof(T1);
};

template <
    typename T1, typename T3, const uint32_t IS_PAD, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE,
    const uint32_t COUNT_PAD>
__aicore__ inline void AvgPoolV2GradKernelNHWC<T1, T3, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>::Init(
    GM_ADDR grad, GM_ADDR y)
{
    blockIdx_ = GetBlockIdx();
    gradPlaneSize_ = tilingData_->hGrad * tilingData_->wGrad;

    if (blockIdx_ >= tilingData_->usedCoreNum) {
        return;
    }

    curCoreProcessNum_ = (blockIdx_ + 1 == tilingData_->usedCoreNum) ? tilingData_->tailCoreProcessNum :
                                                                       tilingData_->normalCoreProcessNum;
    gradGm_.SetGlobalBuffer((__gm__ T1*)grad);
    yGm_.SetGlobalBuffer((__gm__ T1*)y);

    pipe_->InitBuffer(outputQue_, BUFFER_NUM, tilingData_->outputBufferSize);
    pipe_->InitBuffer(gradQue_, BUFFER_NUM, tilingData_->inputGradBufferSize);
    pipe_->InitBuffer(helpBuf_, HELP_BUFFER);
}

template <
    typename T1, typename T3, const uint32_t IS_PAD, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE,
    const uint32_t COUNT_PAD>
__aicore__ inline void AvgPoolV2GradKernelNHWC<T1, T3, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>::ScalarCompute(
    int64_t loopNum)
{
    int64_t baseBlockIdx = blockIdx_ * tilingData_->normalCoreProcessNum + loopNum;
    nAxisIndex_ = baseBlockIdx / (tilingData_->hOutputOuter * tilingData_->wOutputOuter * tilingData_->cOutputOuter);
    nOutputActual_ =
        nAxisIndex_ == (tilingData_->nOutputOuter - 1) ? tilingData_->nOutputTail : tilingData_->nOutputInner;

    int64_t tempNTail =
        baseBlockIdx % (tilingData_->hOutputOuter * tilingData_->wOutputOuter * tilingData_->cOutputOuter);
    cAxisIndex_ = tempNTail / (tilingData_->hOutputOuter * tilingData_->wOutputOuter);
    cOutputActual_ =
        cAxisIndex_ == (tilingData_->cOutputOuter - 1) ? tilingData_->cOutputTail : tilingData_->cOutputInner;
    cOutputAligned_ =
        (cOutputActual_ + MAX_DATA_NUM_IN_ONE_BLOCK - 1) / MAX_DATA_NUM_IN_ONE_BLOCK * MAX_DATA_NUM_IN_ONE_BLOCK;

    int64_t tempCTail = tempNTail % (tilingData_->hOutputOuter * tilingData_->wOutputOuter);
    hAxisIndex_ = tempCTail / (tilingData_->wOutputOuter);
    hOutputActual_ =
        hAxisIndex_ == (tilingData_->hOutputOuter - 1) ? tilingData_->hOutputTail : tilingData_->hOutputInner;

    wAxisIndex_ = tempCTail % tilingData_->wOutputOuter;
    wOutputActual_ =
        wAxisIndex_ == (tilingData_->wOutputOuter - 1) ? tilingData_->wOutputTail : tilingData_->wOutputInner;

    hGradActualStart_ = PStart(
        hAxisIndex_ * tilingData_->hOutputInner, tilingData_->padTop, tilingData_->hKernel, tilingData_->hStride);
    int64_t hGradActualEnd = PEnd(
        hAxisIndex_ * tilingData_->hOutputInner + hOutputActual_ - 1, tilingData_->padTop, tilingData_->hStride,
        tilingData_->hGrad);
    wGradActualStart_ = PStart(
        wAxisIndex_ * tilingData_->wOutputInner, tilingData_->padLeft, tilingData_->wKernel, tilingData_->wStride);
    int64_t wGradActualEnd = PEnd(
        wAxisIndex_ * tilingData_->wOutputInner + wOutputActual_ - 1, tilingData_->padLeft, tilingData_->wStride,
        tilingData_->wGrad);
    hGradActual_ = hGradActualEnd - hGradActualStart_;
    wGradActual_ = wGradActualEnd - wGradActualStart_;

    curHProBatchSize_ = tilingData_->hProBatchSize > hGradActual_ ? hGradActual_ : tilingData_->hProBatchSize;
    curWProBatchSize_ = tilingData_->wProBatchSize > wGradActual_ ? wGradActual_ : tilingData_->wProBatchSize;

    nOutputGradOffset_ = nAxisIndex_ * tilingData_->nOutputInner * gradPlaneSize_ * tilingData_->cOutput;
    hAxisGradOffset_ = hGradActualStart_ * tilingData_->wGrad * tilingData_->cOutput;
    wAxisGradOffset_ = wGradActualStart_ * tilingData_->cOutput;
    cAxisGradOffset_ = cAxisIndex_ * tilingData_->cOutputInner;
}

template <
    typename T1, typename T3, const uint32_t IS_PAD, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE,
    const uint32_t COUNT_PAD>
__aicore__ inline void AvgPoolV2GradKernelNHWC<T1, T3, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>::Process()
{
    if (blockIdx_ >= tilingData_->usedCoreNum) {
        return;
    }

    for (int64_t loopNum = 0; loopNum < curCoreProcessNum_; loopNum++) {
        ScalarCompute(loopNum);
        ProcessPerLoop();
    }
}

template <
    typename T1, typename T3, const uint32_t IS_PAD, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE,
    const uint32_t COUNT_PAD>
__aicore__ inline void AvgPoolV2GradKernelNHWC<T1, T3, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>::Compute()
{
    uint32_t calCount = tilingData_->outputBufferSize / sizeof(computeType);
    LocalTensor<computeType> yLocal = outputQue_.AllocTensor<computeType>();
    Duplicate(yLocal, computeType(0), calCount);

    LocalTensor<T1> gradLocal = gradQue_.DeQue<T1>();
    __local_mem__ computeType* yAddr = (__local_mem__ computeType*)yLocal.GetPhyAddr();
    __local_mem__ T1* gradAddr = (__local_mem__ T1*)gradLocal.GetPhyAddr();

    uint16_t computeSizeT2 = V_REG_SIZE / sizeof(T1);
    uint16_t concurrencyCount = computeSizeT2 / cOutputActual_;
    if (concurrencyCount < 2) {
        // ConCProcVF(yAddr, gradAddr, argmaxAddr);
    } else {
        AscendC::printf("=======-=============-======");
        uint32_t wFullBatchCount = wGradActual_ / curWProBatchSize_;
        uint16_t hConcurrentCount = concurrencyCount / wFullBatchCount;
        if (hConcurrentCount < 2) {
            AscendC::printf("merge WC ");
            if constexpr (std::is_same<T3, int64_t>::value) {
                AscendC::printf("merge WC int64.");
                ConCMergeWProcVF<AscendC::MicroAPI::RegTraitNumTwo>(yAddr, gradAddr);
            } else {
                AscendC::printf("merge WC int32.");
                ConCMergeWProcVF<AscendC::MicroAPI::RegTraitNumOne>(yAddr, gradAddr);
            }
        } else {
            AscendC::printf("merge HWC ");
            // LocalTensor<uint32_t> helpTensor = helpBuf_.Get<uint32_t>();
            // __local_mem__ uint32_t* helpAddr = (__local_mem__ uint32_t*)helpTensor.GetPhyAddr();
            if constexpr (std::is_same<T3, int64_t>::value) {
                AscendC::printf("merge HWC int64.");
                ConCMergeHWProcVF<AscendC::MicroAPI::RegTraitNumTwo>(yAddr, gradAddr);
            } else {
                AscendC::printf("merge HWC int32.");
                ConCMergeHWProcVF<AscendC::MicroAPI::RegTraitNumOne>(yAddr, gradAddr);
            }
        }
    }

    if constexpr (std::negation<std::is_same<T1, float>>::value) {
        Cast(yLocal.ReinterpretCast<T1>(), yLocal, RoundMode::CAST_RINT, calCount);
    }

    outputQue_.EnQue(yLocal);
    gradQue_.FreeTensor(gradLocal);
}

template <
    typename T1, typename T3, const uint32_t IS_PAD, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE,
    const uint32_t COUNT_PAD>
__aicore__ inline void
AvgPoolV2GradKernelNHWC<T1, T3, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>::ProcessNoGradBlock()
{
    uint32_t calcCount = static_cast<uint32_t>(tilingData_->outputBufferSize) / sizeof(T1);
    LocalTensor<T1> yLocal = outputQue_.AllocTensor<T1>();
    Duplicate(yLocal, T1(0), calcCount);
    outputQue_.EnQue(yLocal);
    CopyOut();
    return;
}

template <
    typename T1, typename T3, const uint32_t IS_PAD, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE,
    const uint32_t COUNT_PAD>
__aicore__ inline void AvgPoolV2GradKernelNHWC<T1, T3, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>::ProcessPerLoop()
{
    if (hGradActual_ <= 0 || wGradActual_ <= 0) {
        ProcessNoGradBlock(); // ceilMode为false时，最后的尾块可能是这种情况
        return;
    }

    CopyIn();
    Compute();
    CopyOut();
}

template <
    typename T1, typename T3, const uint32_t IS_PAD, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE,
    const uint32_t COUNT_PAD>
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
        static_cast<uint16_t>(wGradActual_), static_cast<uint32_t>(cOutputActual_ * sizeof(T1)),
        static_cast<uint32_t>((tilingData_->cOutput - cOutputActual_) * sizeof(T1)), static_cast<uint32_t>(0),
        static_cast<uint32_t>(0)};
    DataCopyPad(gradLocal, gradGm_[gradGmOffset], copyOutParamT1, paramsT1);

    ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
    gradQue_.EnQue(gradLocal);
}

// template <typename T1, typename T2, typename T3, const uint32_t IS_CHECK_RANGE>
// __aicore__ inline void AvgPoolV2GradKernelNHWC<T1, T2, T3, IS_CHECK_RANGE>::ConCProcVF(
//     __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ T2* argmaxAddr)
// {
//     int64_t wOutput = tilingData_->wOutput;

//     uint16_t nOutputActual = static_cast<uint16_t>(nOutputActual_);
//     int64_t hOutputActual = hOutputActual_;
//     int64_t wOutputActual = wOutputActual_;

//     int64_t curHIndex = hAxisIndex_ * tilingData_->hOutputInner;
//     int64_t curWIndex = wAxisIndex_ * tilingData_->wOutputInner;

//     uint16_t hGradActual = hGradActual_;
//     uint16_t wArgmaxActual = wGradActual_;
//     uint16_t cOutputAligned = cOutputAligned_;
//     uint16_t cOutputActual = cOutputActual_;

//     uint16_t computeSizeT2 = V_REG_SIZE / sizeof(T2);
//     uint16_t cRepeatimes = cOutputActual / computeSizeT2;
//     uint16_t cRemain = cOutputActual - cRepeatimes * computeSizeT2;
//     uint16_t cRemainLoopTimes = cRemain == 0 ? 0 : 1;
//     __VEC_SCOPE__
//     {
//         AscendC::MicroAPI::RegTensor<int32_t> zeroConstReg;
//         AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
//         AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
//         if constexpr (IS_CHECK_RANGE == 1) {
//             AscendC::MicroAPI::Duplicate(zeroConstReg, T2(0));
//             AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wOutputActual));
//             AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hOutputActual));
//         }

//         AscendC::MicroAPI::RegTensor<T3> wOutputConstReg;
//         AscendC::MicroAPI::Duplicate(wOutputConstReg, T3(wOutput));

//         for (uint16_t cIdx = 0; cIdx < cRepeatimes; ++cIdx) {
//             uint32_t cOffset = cIdx * computeSizeT2;
//             for (uint16_t nIdx = 0; nIdx < nOutputActual; ++nIdx) {
//                 uint32_t nOffset = nIdx * hOutputActual * wOutputActual * cOutputAligned;
//                 for (uint16_t hIdx = 0; hIdx < hGradActual; ++hIdx) {
//                     for (uint16_t wIdx = 0; wIdx < wArgmaxActual; ++wIdx) {
//                         uint32_t argmaxOffset =
//                             ((nIdx * hGradActual + hIdx) * wArgmaxActual + wIdx) * cOutputAligned + cOffset;
//                         DoSingleCNhwc<T1, T2, T3, IS_CHECK_RANGE>(
//                             yAddr, gradAddr, argmaxAddr, argmaxOffset, computeSizeT2, curHIndex, curWIndex,
//                             wOutputActual, cOutputAligned, cOffset, nOffset, cOutputActual, zeroConstReg, wMaxReg,
//                             hMaxReg, wOutputConstReg);
//                     }
//                 }
//             }
//         }

//         // cRemain
//         for (uint16_t cIdx = 0; cIdx < cRemainLoopTimes; ++cIdx) {
//             uint32_t cOffset = cRepeatimes * computeSizeT2;
//             for (uint16_t nIdx = 0; nIdx < nOutputActual; ++nIdx) {
//                 uint32_t nOffset = nIdx * hOutputActual * wOutputActual * cOutputAligned;
//                 for (uint16_t hIdx = 0; hIdx < hGradActual; ++hIdx) {
//                     for (uint16_t wIdx = 0; wIdx < wArgmaxActual; ++wIdx) {
//                         uint32_t argmaxOffset =
//                             ((nIdx * hGradActual + hIdx) * wArgmaxActual + wIdx) * cOutputAligned + cOffset;
//                         DoSingleCNhwc<T1, T2, T3, IS_CHECK_RANGE>(
//                             yAddr, gradAddr, argmaxAddr, argmaxOffset, cRemain, curHIndex, curWIndex, wOutputActual,
//                             cOutputAligned, cOffset, nOffset, cOutputActual, zeroConstReg, wMaxReg, hMaxReg,
//                             wOutputConstReg);
//                     }
//                 }
//             }
//         }
//     }
// }

template <
    typename T1, typename T3, const uint32_t IS_PAD, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE,
    const uint32_t COUNT_PAD>
template <const MicroAPI::RegTrait& Trait>
__aicore__ inline void
AvgPoolV2GradKernelNHWC<T1, T3, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>::ConCMergeWProcVF(
    __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr)
{
    int64_t wOutput = tilingData_->wOutput;
    uint16_t cOutputActual = cOutputActual_;
    uint16_t cOutputAligned = cOutputAligned_;

    uint16_t nOutputActual = static_cast<uint16_t>(nOutputActual_);
    int64_t wOutputActual = wOutputActual_;
    int64_t hOutputActual = hOutputActual_;

    int64_t curHIndex = hAxisIndex_ * tilingData_->hOutputInner;
    int64_t curWIndex = wAxisIndex_ * tilingData_->wOutputInner;
    int64_t wGradActual = wGradActual_;
    uint16_t hGradActual = static_cast<uint16_t>(hGradActual_);
    uint32_t hGradActualStart = static_cast<uint32_t>(hGradActualStart_);
    uint32_t wGradActualStart = static_cast<uint32_t>(wGradActualStart_);

    uint16_t kH = static_cast<uint16_t>(tilingData_->hKernel);
    uint16_t kW = static_cast<uint16_t>(tilingData_->wKernel);
    uint16_t padH = static_cast<uint16_t>(tilingData_->padTop);
    uint16_t padW = static_cast<uint16_t>(tilingData_->padLeft);
    uint32_t strideH = static_cast<uint32_t>(tilingData_->hStride);
    uint32_t strideW = static_cast<uint32_t>(tilingData_->wStride);

    uint16_t hProBatchSize = curHProBatchSize_;
    uint16_t wProBatchSize = curWProBatchSize_;
    uint32_t wFullBatchCount = wGradActual / wProBatchSize;

    uint16_t computeSizeFp32 = V_REG_SIZE / sizeof(float);
    uint16_t concurrencyCount = computeSizeFp32 / cOutputActual;

    uint16_t repeatimes = wFullBatchCount / concurrencyCount;
    uint16_t wRemain = wGradActual - repeatimes * wProBatchSize * concurrencyCount;
    uint32_t wRemainBatch = wRemain / wProBatchSize;
    uint16_t wRemainTail = wRemain % wProBatchSize;

    uint32_t mask0 = concurrencyCount * cOutputActual;
    uint32_t mask1 = wRemainBatch * cOutputActual;
    uint32_t mask2 = 1 * cOutputActual;
    uint32_t one = 1;

    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<int32_t> zeroConstReg;
        AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
        AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
        if constexpr (IS_CHECK_RANGE == 1) {
            AscendC::MicroAPI::Duplicate(zeroConstReg, int32_t(0));
            AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wOutputActual));
            AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hOutputActual));
        }

        AscendC::MicroAPI::RegTensor<T3> wOutputConstReg;
        AscendC::MicroAPI::Duplicate(wOutputConstReg, T3(wOutput));

        AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
        AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
        AscendC::MicroAPI::RegTensor<int32_t> wIndexReg;
        AscendC::MicroAPI::RegTensor<int32_t> hIndexReg;

        AscendC::MicroAPI::RegTensor<T3, Trait> initialWRegIdx;
        AscendC::MicroAPI::RegTensor<T3, Trait> outWStart;
        AscendC::MicroAPI::RegTensor<T3, Trait> outHStart;

        AscendC::MicroAPI::MaskReg allMaskU32 =
            AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
        GenInitial3DIndices<int32_t>(
            (AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndex, wProBatchSize, 1, wGradActual, wFullBatchCount,
            cOutputActual, cOutputAligned);
        GenInitial1DIndices<T3, Trait>(initialWRegIdx, wProBatchSize);

        for (uint16_t nIdx = 0; nIdx < nOutputActual; ++nIdx) {
            uint32_t nOffset = nIdx * hOutputActual * wOutputActual * cOutputAligned;
            uint32_t nGradOffset = nIdx * hGradActual * wGradActual * cOutputAligned;
            for (uint16_t hIdx = 0; hIdx < hGradActual; hIdx++) {
                T3 hGradOffset = hIdx + hGradActualStart;
                AscendC::MicroAPI::Duplicate(outHStart, T3(hGradOffset * strideH));
                for (uint16_t wRepeatIdx = 0; wRepeatIdx < repeatimes; wRepeatIdx++) {
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                        T3 wGradOffset = wBatchIdx + wRepeatIdx * concurrencyCount * wProBatchSize + wGradActualStart;
                        uint32_t offset =
                            (wBatchIdx + wRepeatIdx * concurrencyCount * wProBatchSize + hIdx * wGradActual) *
                                cOutputAligned +
                            nGradOffset;

                        AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
                        ComputeOutRegStart<T3, Trait>(outWStart, initialWRegIdx, wGradOffset, strideW);
                        ComputeOutWHIndex<T3, IS_PAD, Trait>(
                            wIndexReg, hIndexReg, outWStart, outHStart, curWIndex, curHIndex, padH, padW,
                            wFullBatchCount);

                        DoMulCNhwc<T1, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>(
                            yAddr, gradAddr, parallelRegIndex, mask0, nOffset, wOutputActual, cOutputAligned,
                            zeroConstReg, wMaxReg, hMaxReg, kH, kW, 0, wIndexReg, hIndexReg);
                    }
                }
                // 尾段整batch  用不满mask
                for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                    T3 wGradOffset = wBatchIdx + repeatimes * computeSizeFp32 * wProBatchSize + wGradActualStart;
                    uint32_t offset = (wBatchIdx + repeatimes * concurrencyCount * wProBatchSize + hIdx * wGradActual) *
                                          cOutputAligned +
                                      nGradOffset;

                    AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
                    ComputeOutRegStart<T3, Trait>(outWStart, initialWRegIdx, wGradOffset, strideW);
                    ComputeOutWHIndex<T3, IS_PAD, Trait>(
                        wIndexReg, hIndexReg, outWStart, outHStart, curWIndex, curHIndex, padH, padW, wRemainBatch);

                    DoMulCNhwc<T1, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>(
                        yAddr, gradAddr, parallelRegIndex, mask1, nOffset, wOutputActual, cOutputAligned, zeroConstReg,
                        wMaxReg, hMaxReg, kH, kW, 0, wIndexReg, hIndexReg);
                }

                // 尾段零散点
                for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                    uint32_t wGradOffset = wBatchIdx + wRemainBatch * wProBatchSize +
                                           repeatimes * computeSizeFp32 * wProBatchSize + wGradActualStart;
                    uint32_t offset = (wBatchIdx + wRemainBatch * wProBatchSize +
                                       repeatimes * concurrencyCount * wProBatchSize + hIdx * wGradActual) *
                                          cOutputAligned +
                                      nGradOffset;

                    AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
                    ComputeOutRegStart<T3, Trait>(outWStart, initialWRegIdx, wGradOffset, strideW);
                    ComputeOutWHIndex<T3, IS_PAD, Trait>(
                        wIndexReg, hIndexReg, outWStart, outHStart, curWIndex, curHIndex, padH, padW, one);

                    DoMulCNhwc<T1, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>(
                        yAddr, gradAddr, parallelRegIndex, mask2, nOffset, wOutputActual, cOutputAligned, zeroConstReg,
                        wMaxReg, hMaxReg, kH, kW, 0, wIndexReg, hIndexReg);
                }
            }
        }
    }
}

template <
    typename T1, typename T3, const uint32_t IS_PAD, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE,
    const uint32_t COUNT_PAD>
template <const MicroAPI::RegTrait& Trait>
__aicore__ inline void
AvgPoolV2GradKernelNHWC<T1, T3, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>::ConCMergeHWProcVF(
    __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr)
{
    uint16_t nOutputActual = static_cast<uint16_t>(nOutputActual_);
    int64_t hOutputActual = hOutputActual_;
    int64_t wOutputActual = wOutputActual_;

    int64_t curHIndex = hAxisIndex_ * tilingData_->hOutputInner;
    int64_t curWIndex = wAxisIndex_ * tilingData_->wOutputInner;

    uint16_t hGradActual = hGradActual_;
    uint16_t wGradActual = wGradActual_;
    uint16_t cOutputActual = cOutputActual_;
    uint16_t cOutputAligned = cOutputAligned_;
    uint32_t hGradActualStart = static_cast<uint32_t>(hGradActualStart_);
    uint32_t wGradActualStart = static_cast<uint32_t>(wGradActualStart_);

    uint16_t kH = static_cast<uint16_t>(tilingData_->hKernel);
    uint16_t kW = static_cast<uint16_t>(tilingData_->wKernel);
    uint16_t padH = static_cast<uint16_t>(tilingData_->padTop);
    uint16_t padW = static_cast<uint16_t>(tilingData_->padLeft);
    uint32_t strideH = static_cast<uint32_t>(tilingData_->hStride);
    uint32_t strideW = static_cast<uint32_t>(tilingData_->wStride);

    uint16_t computeSizeFp32 = V_REG_SIZE / sizeof(float);
    uint16_t concurrencyCount = computeSizeFp32 / cOutputActual;

    uint16_t hProBatchSize = curHProBatchSize_;
    uint16_t wProBatchSize = curWProBatchSize_;

    int64_t wOutput = tilingData_->wOutput;

    uint32_t wFullBatchCount = wGradActual / wProBatchSize;
    uint16_t hFullBatchCount = hGradActual / hProBatchSize;
    uint16_t wRemainTail = wGradActual % wProBatchSize;

    uint16_t hConcurrentCount = concurrencyCount / wFullBatchCount;

    uint16_t blockConcurrentCount = hFullBatchCount / hConcurrentCount;
    uint16_t hRemain = hGradActual - blockConcurrentCount * hConcurrentCount * hProBatchSize;

    uint16_t hRemainBatchCount = hRemain / hProBatchSize;
    uint16_t hRemainTail = hRemain - hRemainBatchCount * hProBatchSize;

    uint32_t mask0 = wFullBatchCount * hConcurrentCount * cOutputActual;
    uint32_t mask1 = 1 * hConcurrentCount * cOutputActual;
    uint32_t mask2 = wFullBatchCount * hRemainBatchCount * cOutputActual;
    uint32_t mask3 = 1 * hRemainBatchCount * cOutputActual;
    uint32_t mask4 = wFullBatchCount * cOutputActual;
    uint32_t mask5 = 1 * cOutputActual;

    for (uint16_t nIdx = 0; nIdx < nOutputActual; ++nIdx) {
        uint32_t nOffset = nIdx * hOutputActual * wOutputActual * cOutputAligned;
        uint32_t nGradOffset = nIdx * hGradActual * wGradActual * cOutputAligned;

        // 并发block处理
        for (uint16_t hIdx = 0; hIdx < blockConcurrentCount; hIdx++) {
            __VEC_SCOPE__
            {
                AscendC::MicroAPI::RegTensor<int32_t> zeroConstReg;
                AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
                AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
                if constexpr (IS_CHECK_RANGE == 1) {
                    AscendC::MicroAPI::Duplicate(zeroConstReg, int32_t(0));
                    AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wOutputActual));
                    AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hOutputActual));
                }

                AscendC::MicroAPI::RegTensor<T3> wOutputConstReg;
                AscendC::MicroAPI::Duplicate(wOutputConstReg, T3(wOutput));

                AscendC::MicroAPI::RegTensor<T3, Trait> initialWRegIdx;
                AscendC::MicroAPI::RegTensor<T3, Trait> initialHRegIdx;
                AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
                AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndexOne;
                AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                AscendC::MicroAPI::RegTensor<int32_t> wIndexReg;
                AscendC::MicroAPI::RegTensor<int32_t> hIndexReg;

                AscendC::MicroAPI::RegTensor<T3, Trait> initialHRegIndexOne;
                AscendC::MicroAPI::RegTensor<T3, Trait> outWStart;
                AscendC::MicroAPI::RegTensor<T3, Trait> outHStart;

                AscendC::MicroAPI::MaskReg allMaskU32 =
                    AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();

                GenInitial3DIndices(
                    (AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndex, wProBatchSize, hProBatchSize, wGradActual,
                    wFullBatchCount, cOutputActual, cOutputAligned);
                Gen3DIndexOne(
                    (AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndexOne, hProBatchSize, wGradActual,
                    cOutputActual, cOutputAligned);
                for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
                    T3 hGradOffset = hIdx * blockConcurrentCount * hProBatchSize + hProBatchIdx + hGradActualStart;
                    AscendC::MicroAPI::Duplicate(outHStart, T3(hGradOffset * strideH));
                    // 整batch
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                        T3 wGradOffset = wBatchIdx + wGradActualStart;
                        uint32_t offset = (wBatchIdx + hProBatchIdx * wGradActual +
                                           hIdx * wGradActual * hProBatchSize * hConcurrentCount) *
                                              cOutputAligned +
                                          nGradOffset;

                        AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
                        ComputeOutRegStart<T3, Trait>(outWStart, initialHRegIndexOne, wGradOffset, strideW);
                        ComputeOutWHIndex<T3, IS_PAD, Trait>(
                            wIndexReg, hIndexReg, outWStart, outHStart, curWIndex, curHIndex, padH, padW,
                            wFullBatchCount);

                        DoMulCNhwc<T1, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>(
                            yAddr, gradAddr, parallelRegIndex, mask0, nOffset, wOutputActual, cOutputAligned,
                            zeroConstReg, wMaxReg, hMaxReg, kH, kW, 0, wIndexReg, hIndexReg);
                    }

                    // 尾段零散点
                    // AscendC::MicroAPI::Duplicate(outHStart, T3(hGradOffset * strideH));
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                        T3 wGradOffset = wBatchIdx + wFullBatchCount * wProBatchSize + wGradActualStart;
                        uint32_t offset = (wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wGradActual +
                                           hIdx * wGradActual * hProBatchSize * hConcurrentCount) *
                                              cOutputAligned +
                                          nGradOffset;

                        AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndexOne, offset, allMaskU32);
                        ComputeOutRegStart<T3, Trait>(outWStart, initialHRegIndexOne, wGradOffset, strideW);
                        ComputeOutWHIndex<T3, IS_PAD, Trait>(
                            wIndexReg, hIndexReg, outWStart, outHStart, curWIndex, curHIndex, padH, padW,
                            wFullBatchCount);

                        DoMulCNhwc<T1, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>(
                            yAddr, gradAddr, parallelRegIndex, mask1, nOffset, wOutputActual, cOutputAligned,
                            zeroConstReg, wMaxReg, hMaxReg, kH, kW, 0, wIndexReg, hIndexReg);
                    }
                }
            }
        }

        __VEC_SCOPE__
        {
            AscendC::MicroAPI::RegTensor<int32_t> zeroConstReg;
            AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
            AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
            if constexpr (IS_CHECK_RANGE == 1) {
                AscendC::MicroAPI::Duplicate(zeroConstReg, int32_t(0));
                AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wOutputActual));
                AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hOutputActual));
            }

            AscendC::MicroAPI::RegTensor<T3> wOutputConstReg;
            AscendC::MicroAPI::Duplicate(wOutputConstReg, T3(wOutput));

            AscendC::MicroAPI::RegTensor<T3, Trait> initialWRegIdx;
            AscendC::MicroAPI::RegTensor<T3, Trait> initialHRegIdx;
            AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndexOne;
            AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
            AscendC::MicroAPI::RegTensor<int32_t> wIndexReg;
            AscendC::MicroAPI::RegTensor<int32_t> hIndexReg;

            AscendC::MicroAPI::RegTensor<T3, Trait> initialHRegIndexOne;
            AscendC::MicroAPI::RegTensor<T3, Trait> outWStart;
            AscendC::MicroAPI::RegTensor<T3, Trait> outHStart;

            AscendC::MicroAPI::MaskReg allMaskU32 =
                AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();

            GenInitial3DIndices(
                (AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndex, wProBatchSize, hProBatchSize, wGradActual,
                wFullBatchCount, cOutputActual, cOutputAligned);
            Gen3DIndexOne(
                (AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndexOne, hProBatchSize, wGradActual, cOutputActual,
                cOutputAligned);
            // 尾行  完整hProBatch
            for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
                T3 hGradOffset =
                    hProBatchIdx + blockConcurrentCount * hProBatchSize * hConcurrentCount + hGradActualStart;
                // ComputeOutRegStart<T3, Trait>(outHStart, initialHRegIdx, hGradOffset, strideH);
                AscendC::MicroAPI::Duplicate(outHStart, T3(hGradOffset * strideH));
                for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                    T3 wGradOffset = wBatchIdx + wGradActualStart;
                    uint32_t offset = (wBatchIdx + hProBatchIdx * wGradActual +
                                       blockConcurrentCount * hConcurrentCount * hProBatchSize * wGradActual) *
                                          cOutputAligned +
                                      nGradOffset;

                    AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);

                    ComputeOutRegStart<T3, Trait>(outWStart, initialHRegIndexOne, wGradOffset, strideW);
                    ComputeOutWHIndex<T3, IS_PAD, Trait>(
                        wIndexReg, hIndexReg, outWStart, outHStart, curWIndex, curHIndex, padH, padW, wFullBatchCount);

                    DoMulCNhwc<T1, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>(
                        yAddr, gradAddr, parallelRegIndex, mask2, nOffset, wOutputActual, cOutputAligned, zeroConstReg,
                        wMaxReg, hMaxReg, kH, kW, 0, wIndexReg, hIndexReg);
                }

                // 尾段零散点
                // ComputeOutRegStart<T3, Trait>(outHStart, initialHRegIdx, hGradOffset, strideH);
                for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                    T3 wGradOffset = wBatchIdx + wFullBatchCount * wProBatchSize + wGradActualStart;
                    uint32_t offset = (wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wGradActual +
                                       blockConcurrentCount * hConcurrentCount * hProBatchSize * wGradActual) *
                                          cOutputAligned +
                                      nGradOffset;

                    AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndexOne, offset, allMaskU32);
                    ComputeOutRegStart<T3, Trait>(outWStart, initialHRegIndexOne, wGradOffset, strideW);
                    ComputeOutWHIndex<T3, IS_PAD, Trait>(
                        wIndexReg, hIndexReg, outWStart, outHStart, curWIndex, curHIndex, padH, padW, wFullBatchCount);

                    DoMulCNhwc<T1, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>(
                        yAddr, gradAddr, parallelRegIndex, mask3, nOffset, wOutputActual, cOutputAligned, zeroConstReg,
                        wMaxReg, hMaxReg, kH, kW, 0, wIndexReg, hIndexReg);
                }
            }

            // 尾行  零散hProBatch
            for (uint16_t hProBatchIdx = 0; hProBatchIdx < hRemainTail; hProBatchIdx++) {
                T3 hGradOffset = hProBatchIdx + hRemainBatchCount * hProBatchSize +
                                 blockConcurrentCount * hProBatchSize * hConcurrentCount + hGradActualStart;
                AscendC::MicroAPI::Duplicate(outHStart, T3(hGradOffset * strideH));
                for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                    T3 wGradOffset = wBatchIdx + wGradActualStart;
                    uint32_t offset =
                        (wBatchIdx + hProBatchIdx * wGradActual + hRemainBatchCount * hProBatchSize * wGradActual +
                         blockConcurrentCount * hConcurrentCount * hProBatchSize * wGradActual) *
                            cOutputAligned +
                        nGradOffset;

                    AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
                    ComputeOutRegStart<T3, Trait>(outWStart, initialHRegIndexOne, wGradOffset, strideW);
                    ComputeOutWHIndex<T3, IS_PAD, Trait>(
                        wIndexReg, hIndexReg, outWStart, outHStart, curWIndex, curHIndex, padH, padW, wFullBatchCount);

                    DoMulCNhwc<T1, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>(
                        yAddr, gradAddr, parallelRegIndex, mask4, nOffset, wOutputActual, cOutputAligned, zeroConstReg,
                        wMaxReg, hMaxReg, kH, kW, 0, wIndexReg, hIndexReg);
                }

                // 尾段零散点
                for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                    T3 wGradOffset = wBatchIdx + wFullBatchCount * wProBatchSize + wGradActualStart;
                    uint32_t offset = (wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wGradActual +
                                       hRemainBatchCount * hProBatchSize * wGradActual +
                                       blockConcurrentCount * hConcurrentCount * hProBatchSize * wGradActual) *
                                          cOutputAligned +
                                      nGradOffset;

                    AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndexOne, offset, allMaskU32);
                    ComputeOutRegStart<T3, Trait>(outWStart, initialHRegIndexOne, wGradOffset, strideW);
                    ComputeOutWHIndex<T3, IS_PAD, Trait>(
                        wIndexReg, hIndexReg, outWStart, outHStart, curWIndex, curHIndex, padH, padW, wFullBatchCount);

                    DoMulCNhwc<T1, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>(
                        yAddr, gradAddr, parallelRegIndex, mask5, nOffset, wOutputActual, cOutputAligned, zeroConstReg,
                        wMaxReg, hMaxReg, kH, kW, 0, wIndexReg, hIndexReg);
                }
            }
        }
    }
}
// template <typename T1, typename T2, typename T3, const uint32_t IS_CHECK_RANGE>
// __aicore__ inline void AvgPoolV2GradNHWCKernel<T1, T2, T3, IS_CHECK_RANGE>::ConCMergeHWProcVFInt64(
//     __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ T2* argmaxAddr,
//     __local_mem__ uint32_t* helpAddr)
// {
//     uint16_t nOutputActual = static_cast<uint16_t>(nOutputActual_);
//     int64_t hOutputActual = hOutputActual_;
//     int64_t wOutputActual = wOutputActual_;

//     int64_t curHIndex = hAxisIndex_ * hOutputInner_;
//     int64_t curWIndex = wAxisIndex_ * wOutputInner_;

//     uint16_t hGradActual = hGradActual_;
//     uint16_t wArgmaxActual = wGradActual_;
//     uint16_t cOutputActual = cOutputActual_;
//     uint16_t cOutputAligned = cOutputAligned_;

//     uint16_t computeSizeT2 = V_REG_SIZE / sizeof(T2);
//     uint16_t concurrencyCount = computeSizeT2 / cOutputActual;

//     uint16_t hProBatchSize = curHProBatchSize_;
//     uint16_t wProBatchSize = curWProBatchSize_;

//     int64_t wOutput = wOutput_;

//     uint32_t wFullBatchCount = wArgmaxActual / wProBatchSize;
//     uint16_t hFullBatchCount = hGradActual / hProBatchSize;
//     uint16_t wRemainTail = wArgmaxActual % wProBatchSize;

//     uint16_t hConcurrentCount = concurrencyCount / wFullBatchCount;

//     uint16_t blockConcurrentCount = hFullBatchCount / hConcurrentCount;
//     uint16_t hRemain = hGradActual - blockConcurrentCount * hConcurrentCount * hProBatchSize;

//     uint16_t hRemainBatchCount = hRemain / hProBatchSize;
//     uint16_t hRemainTail = hRemain - hRemainBatchCount * hProBatchSize;

//     uint32_t mask0 = wFullBatchCount * hConcurrentCount * cOutputActual;
//     uint32_t mask1 = 1 * hConcurrentCount * cOutputActual;
//     uint32_t mask2 = wFullBatchCount * hRemainBatchCount * cOutputActual;
//     uint32_t mask3 = 1 * hRemainBatchCount * cOutputActual;
//     uint32_t mask4 = wFullBatchCount * cOutputActual;
//     uint32_t mask5 = 1 * cOutputActual;

//     __VEC_SCOPE__
//     {
//         AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
//         AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndexOne;
//         GenInitial3DIndices(
//             (AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndex, wProBatchSize, hProBatchSize, wArgmaxActual,
//             wFullBatchCount, cOutputActual, cOutputAligned);
//         Gen3DIndexOne(
//             (AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndexOne, hProBatchSize, wArgmaxActual,
//             cOutputActual, cOutputAligned);

//         AscendC::MicroAPI::MaskReg allMask =
//             AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
//         AscendC::MicroAPI::DataCopy(helpAddr, initialRegIndex, allMask);
//         AscendC::MicroAPI::DataCopy(helpAddr + V_REG_SIZE / sizeof(uint32_t), initialRegIndexOne, allMask);
//     }

//     __VEC_SCOPE__
//     {
//         AscendC::MicroAPI::RegTensor<int32_t> zeroConstReg;
//         AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
//         AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
//         if constexpr (IS_CHECK_RANGE == 1) {
//             AscendC::MicroAPI::Duplicate(zeroConstReg, T2(0));
//             AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wOutputActual));
//             AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hOutputActual));
//         }

//         AscendC::MicroAPI::RegTensor<T3> wOutputConstReg;
//         AscendC::MicroAPI::Duplicate(wOutputConstReg, T3(wOutput));

//         AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
//         AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndexOne;
//         AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;

//         AscendC::MicroAPI::MaskReg allMaskU32 =
//             AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();

//         AscendC::MicroAPI::DataCopy(initialRegIndex, helpAddr);
//         AscendC::MicroAPI::DataCopy(initialRegIndexOne, helpAddr + V_REG_SIZE / sizeof(uint32_t));

//         for (uint16_t nIdx = 0; nIdx < nOutputActual; ++nIdx) {
//             uint32_t nOffset = nIdx * hOutputActual * wOutputActual * cOutputAligned;
//             for (uint16_t hIdx = 0; hIdx < blockConcurrentCount; hIdx++) {
//                 for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
//                     // 整batch
//                     for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
//                         T2 offset = (wBatchIdx + hProBatchIdx * wArgmaxActual +
//                                      hIdx * wArgmaxActual * hProBatchSize * hConcurrentCount) *
//                                         cOutputAligned +
//                                     nOffset;
//                         AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
//                         DoMulCNhwc<T1, T2, T3, IS_CHECK_RANGE>(
//                             yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask0, curHIndex, curWIndex,
//                             wOutputActual, cOutputAligned, 0, nOffset, cOutputActual, zeroConstReg, wMaxReg,
//                             hMaxReg, wOutputConstReg);
//                     }

//                     // 尾段零散点
//                     for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
//                         T2 offset = (wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wArgmaxActual +
//                                      hIdx * wArgmaxActual * hProBatchSize * hConcurrentCount) *
//                                         cOutputAligned +
//                                     nOffset;

//                         AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndexOne, offset, allMaskU32);
//                         DoMulCNhwc<T1, T2, T3, IS_CHECK_RANGE>(
//                             yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask1, curHIndex, curWIndex,
//                             wOutputActual, cOutputAligned, 0, nOffset, cOutputActual, zeroConstReg, wMaxReg,
//                             hMaxReg, wOutputConstReg);
//                     }
//                 }
//             }
//         }
//     }

//     __VEC_SCOPE__
//     {
//         AscendC::MicroAPI::RegTensor<int32_t> zeroConstReg;
//         AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
//         AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
//         if constexpr (IS_CHECK_RANGE == 1) {
//             AscendC::MicroAPI::Duplicate(zeroConstReg, T2(0));
//             AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wOutputActual));
//             AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hOutputActual));
//         }

//         AscendC::MicroAPI::RegTensor<T3> wOutputConstReg;
//         AscendC::MicroAPI::Duplicate(wOutputConstReg, T3(wOutput));

//         AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
//         AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndexOne;
//         AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;

//         AscendC::MicroAPI::MaskReg allMaskU32 =
//             AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();

//         AscendC::MicroAPI::DataCopy(initialRegIndex, helpAddr);
//         AscendC::MicroAPI::DataCopy(initialRegIndexOne, helpAddr + V_REG_SIZE / sizeof(uint32_t));

//         for (uint16_t nIdx = 0; nIdx < nOutputActual; ++nIdx) {
//             uint32_t nOffset = nIdx * hOutputActual * wOutputActual * cOutputAligned;
//             // 尾行  完整hProBatch
//             for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
//                 for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
//                     T2 offset = (wBatchIdx + hProBatchIdx * wArgmaxActual +
//                                  blockConcurrentCount * hConcurrentCount * hProBatchSize * wArgmaxActual) *
//                                     cOutputAligned +
//                                 nOffset;

//                     AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);

//                     DoMulCNhwc<T1, T2, T3, IS_CHECK_RANGE>(
//                         yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask2, curHIndex, curWIndex,
//                         wOutputActual, cOutputAligned, 0, nOffset, cOutputActual, zeroConstReg, wMaxReg, hMaxReg,
//                         wOutputConstReg);
//                 }

//                 // 尾段零散点
//                 for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
//                     T2 offset = (wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wArgmaxActual +
//                                  blockConcurrentCount * hConcurrentCount * hProBatchSize * wArgmaxActual) *
//                                     cOutputAligned +
//                                 nOffset;

//                     AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndexOne, offset, allMaskU32);
//                     DoMulCNhwc<T1, T2, T3, IS_CHECK_RANGE>(
//                         yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask3, curHIndex, curWIndex,
//                         wOutputActual, cOutputAligned, 0, nOffset, cOutputActual, zeroConstReg, wMaxReg, hMaxReg,
//                         wOutputConstReg);
//                 }
//             }
//             // 尾行  零散hProBatch
//             for (uint16_t hProBatchIdx = 0; hProBatchIdx < hRemainTail; hProBatchIdx++) {
//                 for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
//                     T2 offset =
//                         (wBatchIdx + hProBatchIdx * wArgmaxActual + hRemainBatchCount * hProBatchSize *
//                         wArgmaxActual
//                         +
//                          blockConcurrentCount * hConcurrentCount * hProBatchSize * wArgmaxActual) *
//                             cOutputAligned +
//                         nOffset;

//                     AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
//                     DoMulCNhwc<T1, T2, T3, IS_CHECK_RANGE>(
//                         yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask4, curHIndex, curWIndex,
//                         wOutputActual, cOutputAligned, 0, nOffset, cOutputActual, zeroConstReg, wMaxReg, hMaxReg,
//                         wOutputConstReg);
//                 }

//                 // 尾段零散点
//                 for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
//                     T2 offset = (wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wArgmaxActual +
//                                  hRemainBatchCount * hProBatchSize * wArgmaxActual +
//                                  blockConcurrentCount * hConcurrentCount * hProBatchSize * wArgmaxActual) *
//                                     cOutputAligned +
//                                 nOffset;

//                     AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndexOne, offset, allMaskU32);
//                     DoMulCNhwc<T1, T2, T3, IS_CHECK_RANGE>(
//                         yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask5, curHIndex, curWIndex,
//                         wOutputActual, cOutputAligned, 0, nOffset, cOutputActual, zeroConstReg, wMaxReg, hMaxReg,
//                         wOutputConstReg);
//                 }
//             }
//         }
//     }
// }

template <
    typename T1, typename T3, const uint32_t IS_PAD, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE,
    const uint32_t COUNT_PAD>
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
    DataCopyExtParams copyOutParamT1 = {
        static_cast<uint16_t>(wOutputActual_), static_cast<uint32_t>(cOutputActual_ * sizeof(T1)),
        static_cast<uint32_t>(0), static_cast<uint32_t>((tilingData_->cOutput - cOutputActual_) * sizeof(T1)),
        static_cast<uint32_t>(0)};

    DataCopyPad(yGm_[outputGmOffset], yLocal, copyOutParamT1);
    ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
    outputQue_.FreeTensor(yLocal);
}
} // namespace AvgPoolV2GradNHWCNameSpace
#endif // AVG_POOL_V2_GRAD_NHWC_KERNEL_H_
