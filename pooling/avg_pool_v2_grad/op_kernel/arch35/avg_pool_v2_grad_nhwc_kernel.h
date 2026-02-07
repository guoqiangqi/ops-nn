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
    __aicore__ inline AvgPoolV2GradKernelNHWC(void){};
    __aicore__ inline void Init(GM_ADDR grad, GM_ADDR y, TPipe& pipeIn,
                                const AvgPoolV2GradNHWCTilingData& tilingData);
    __aicore__ inline void ParseTilingData(const AvgPoolV2GradNHWCTilingData& tilingData);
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

    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> gradQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQue_;
    TBuf<QuePosition::VECCALC> helpBuf_;

    GlobalTensor<T1> yGm_;
    GlobalTensor<T1> gradGm_;

    uint32_t blockIdx_ = 0;

    int64_t hGrad_ = 1;
    int64_t wGrad_ = 1;

    int64_t cOutput_ = 1;
    int64_t hOutput_ = 1;
    int64_t wOutput_ = 1;

    int64_t kernelH_ = 1;
    int64_t kernelW_ = 1;

    int64_t strideH_ = 1;
    int64_t strideW_ = 1;

    int64_t padTop_ = 0;
    int64_t padBottom_ = 0;
    int64_t padLeft_ = 0;
    int64_t padRight_ = 0;

    int64_t nOutputInner_ = 1;
    int64_t nOutputTail_ = 1;
    int64_t nOutputOuter_ = 1;
    int64_t nOutputActual_ = 1;

    int64_t hOutputInner_ = 1;
    int64_t hOutputTail_ = 1;
    int64_t hOutputOuter_ = 1;
    int64_t hOutputActual_ = 1;

    int64_t wOutputInner_ = 1;
    int64_t wOutputTail_ = 1;
    int64_t wOutputOuter_ = 1;
    int64_t wOutputActual_ = 1;

    int64_t cOutputInner_ = 1;
    int64_t cOutputTail_ = 1;
    int64_t cOutputOuter_ = 1;
    int64_t cOutputActual_ = 1;
    int64_t cOutputAligned_ = 1;

    int64_t normalCoreProcessNum_ = 1;
    int64_t tailCoreProcessNum_ = 1;
    int64_t curCoreProcessNum_ = 1;
    int64_t usedCoreNum_ = 1;

    int64_t outputBufferSize_ = 1;
    int64_t inputGradBufferSize_ = 1;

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
    int64_t hProBatchSize_ = 1;
    int64_t wProBatchSize_ = 1;
    int64_t curHProBatchSize_ = 1;
    int64_t curWProBatchSize_ = 1;
    constexpr static int32_t BLOCK_SIZE = platform::GetUbBlockSize();
    constexpr static int32_t V_REG_SIZE = platform::GetVRegSize();

    constexpr static int64_t MAX_DATA_NUM_IN_ONE_BLOCK = BLOCK_SIZE / sizeof(T1);
    constexpr static int64_t VREG_LENGTH_DATA_NUM_T1 = platform::GetVRegSize() / sizeof(T1);
};

template <typename T1, typename T3, const uint32_t IS_PAD, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE, const uint32_t COUNT_PAD>
__aicore__ inline void AvgPoolV2GradKernelNHWC<T1, T3, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>::Init(
    GM_ADDR grad, GM_ADDR y, TPipe& pipeIn, const AvgPoolV2GradNHWCTilingData& tilingData)
{
    ParseTilingData(tilingData);

    blockIdx_ = GetBlockIdx();
    gradPlaneSize_ = hGrad_ * wGrad_;

    if (blockIdx_ >= usedCoreNum_) {
        return;
    }

    curCoreProcessNum_ = (blockIdx_ + 1 == usedCoreNum_) ? tailCoreProcessNum_ : normalCoreProcessNum_;
    gradGm_.SetGlobalBuffer((__gm__ T1*)grad);
    yGm_.SetGlobalBuffer((__gm__ T1*)y);

    pipe_ = pipeIn;
    pipe_.InitBuffer(outputQue_, BUFFER_NUM, outputBufferSize_);
    pipe_.InitBuffer(gradQue_, BUFFER_NUM, inputGradBufferSize_);
    pipe_.InitBuffer(helpBuf_, HELP_BUFFER);
}

template <typename T1, typename T3, const uint32_t IS_PAD, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE, const uint32_t COUNT_PAD>
__aicore__ inline void AvgPoolV2GradKernelNHWC<T1, T3, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>::ParseTilingData(
    const AvgPoolV2GradNHWCTilingData& tilingData)
{
    hGrad_ = tilingData.hGrad;
    wGrad_ = tilingData.wGrad;

    cOutput_ = tilingData.cOutput;
    hOutput_ = tilingData.hOutput;
    wOutput_ = tilingData.wOutput;

    kernelH_ = tilingData.hKernel;
    kernelW_ = tilingData.wKernel;

    strideH_ = tilingData.hStride;
    strideW_ = tilingData.wStride;

    padTop_ = tilingData.padTop;
    padBottom_ = tilingData.padBottom;
    padLeft_ = tilingData.padLeft;
    padRight_ = tilingData.padRight;

    nOutputInner_ = tilingData.nOutputInner;
    nOutputTail_ = tilingData.nOutputTail;
    nOutputOuter_ = tilingData.nOutputOuter;

    hOutputInner_ = tilingData.hOutputInner;
    hOutputTail_ = tilingData.hOutputTail;
    hOutputOuter_ = tilingData.hOutputOuter;

    wOutputInner_ = tilingData.wOutputInner;
    wOutputTail_ = tilingData.wOutputTail;
    wOutputOuter_ = tilingData.wOutputOuter;

    cOutputInner_ = tilingData.cOutputInner;
    cOutputTail_ = tilingData.cOutputTail;
    cOutputOuter_ = tilingData.cOutputOuter;

    normalCoreProcessNum_ = tilingData.normalCoreProcessNum;
    tailCoreProcessNum_ = tilingData.tailCoreProcessNum;
    usedCoreNum_ = tilingData.usedCoreNum;

    outputBufferSize_ = tilingData.outputBufferSize;
    inputGradBufferSize_ = tilingData.inputGradBufferSize;

    hProBatchSize_ = tilingData.hProBatchSize;
    wProBatchSize_ = tilingData.wProBatchSize;
    curHProBatchSize_ = hProBatchSize_;
    curWProBatchSize_ = wProBatchSize_;
}

template <typename T1, typename T3, const uint32_t IS_PAD, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE, const uint32_t COUNT_PAD>
__aicore__ inline void AvgPoolV2GradKernelNHWC<T1, T3, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>::Process()  // 核入口
{
    if (blockIdx_ >= usedCoreNum_) {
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
    int64_t baseBlockIdx = blockIdx_ * normalCoreProcessNum_ + loopNum;  // 总loop索引
    nAxisIndex_ = baseBlockIdx / (hOutputOuter_ * wOutputOuter_ * cOutputOuter_);  //loop的全局loop n轴索引
    nOutputActual_ = nAxisIndex_ == (nOutputOuter_ - 1) ? nOutputTail_ : nOutputInner_;  // loop中n维数量

    int64_t tempNTail = baseBlockIdx % (hOutputOuter_ * wOutputOuter_ * cOutputOuter_);
    cAxisIndex_ = tempNTail / (hOutputOuter_ * wOutputOuter_);  //loop的全局loop c轴索引
    cOutputActual_ = cAxisIndex_ == (cOutputOuter_ - 1) ? cOutputTail_ : cOutputInner_;  // loop中c维数量
    cOutputAligned_ =
        (cOutputActual_ + MAX_DATA_NUM_IN_ONE_BLOCK - 1) / MAX_DATA_NUM_IN_ONE_BLOCK * MAX_DATA_NUM_IN_ONE_BLOCK;  // ub向上取整c的个数

    int64_t tempCTail = tempNTail % (hOutputOuter_ * wOutputOuter_);
    hAxisIndex_ = tempCTail / (wOutputOuter_);
    hOutputActual_ = hAxisIndex_ == (hOutputOuter_ - 1) ? hOutputTail_ : hOutputInner_;  // loop中h维数量

    wAxisIndex_ = tempCTail % wOutputOuter_;
    wOutputActual_ = wAxisIndex_ == (wOutputOuter_ - 1) ? wOutputTail_ : wOutputInner_;  // loop中w维数量

    hGradActualStart_ = PStart(hAxisIndex_ * hOutputInner_, padTop_, kernelH_, strideH_);
    int64_t hGradActualEnd = PEnd(hAxisIndex_ * hOutputInner_ + hOutputActual_ - 1, padBottom_, strideH_, hGrad_);
    wGradActualStart_ = PStart(wAxisIndex_ * wOutputInner_, padLeft_, kernelW_, strideW_);
    int64_t wGradActualEnd = PEnd(wAxisIndex_ * wOutputInner_ + wOutputActual_ - 1, padRight_, strideW_, wGrad_);
    hGradActual_ = hGradActualEnd - hGradActualStart_;
    wGradActual_ = wGradActualEnd - wGradActualStart_;

    curHProBatchSize_ = hProBatchSize_ > hGradActual_ ? hGradActual_ : hProBatchSize_;
    curWProBatchSize_ = wProBatchSize_ > wGradActual_ ? wGradActual_ : wProBatchSize_;

    nOutputGradOffset_ = nAxisIndex_ * nOutputInner_ * gradPlaneSize_ * cOutput_;
    hAxisGradOffset_ = hGradActualStart_ * wGrad_ * cOutput_;
    wAxisGradOffset_ = wGradActualStart_ * cOutput_;
    cAxisGradOffset_ = cAxisIndex_ * cOutputInner_;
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
    loopModeParamsT1.loop1SrcStride = wGrad_ * cOutput_ * sizeof(T1);
    loopModeParamsT1.loop2SrcStride = gradPlaneSize_ * cOutput_ * sizeof(T1);
    loopModeParamsT1.loop1DstStride = wGradActual_ * cOutputAligned_ * sizeof(T1);
    loopModeParamsT1.loop2DstStride = hGradActual_ * wGradActual_ * cOutputAligned_ * sizeof(T1);

    SetLoopModePara(loopModeParamsT1, DataCopyMVType::OUT_TO_UB);
    DataCopyExtParams copyOutParamT1 = {
        static_cast<uint16_t>(wGradActual_),
        static_cast<uint32_t>(cOutputActual_ * sizeof(T1)),
        static_cast<uint32_t>((cOutput_ - cOutputActual_) * sizeof(T1)),
        static_cast<uint32_t>(0), static_cast<uint32_t>(0)};
    DataCopyPad(gradLocal, gradGm_[gradGmOffset], copyOutParamT1, paramsT1);

    ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
    gradQue_.EnQue(gradLocal);
}

template <typename T1, typename T3, const uint32_t IS_PAD, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE, const uint32_t COUNT_PAD>
__aicore__ inline void AvgPoolV2GradKernelNHWC<T1, T3, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>::Compute()
{
    uint32_t calCount = outputBufferSize_ / sizeof(computeType);
    LocalTensor<computeType> yLocal = outputQue_.AllocTensor<computeType>();
    Duplicate(yLocal, computeType(0), calCount);

    LocalTensor<T1> gradLocal = gradQue_.DeQue<T1>();

    __local_mem__ computeType* yAddr = (__local_mem__ computeType*)yLocal.GetPhyAddr();
    __local_mem__ T1* gradAddr = (__local_mem__ T1*)gradLocal.GetPhyAddr();

    uint16_t computeSize = V_REG_SIZE / sizeof(T1);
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

    int64_t outputPlaneSize = hOutput_ * wOutput_ * cOutput_;
    int64_t nOutputAxisOffset = nAxisIndex_ * nOutputInner_ * outputPlaneSize;
    int64_t hOutputAxisOffset = hAxisIndex_ * hOutputInner_ * wOutput_ * cOutput_;
    int64_t wOutputAxisOffset = wAxisIndex_ * wOutputInner_ * cOutput_;
    int64_t cOutputAxisOffset = cAxisIndex_ * cOutputInner_;
    int64_t outputGmOffset = nOutputAxisOffset + hOutputAxisOffset + wOutputAxisOffset + cOutputAxisOffset;

    LoopModeParams loopModeParamsT1;
    loopModeParamsT1.loop1Size = hOutputActual_;
    loopModeParamsT1.loop2Size = nOutputActual_;
    loopModeParamsT1.loop1SrcStride = wOutputActual_ * cOutputAligned_ * sizeof(T1);
    loopModeParamsT1.loop2SrcStride = hOutputActual_ * wOutputActual_ * cOutputAligned_ * sizeof(T1);
    loopModeParamsT1.loop1DstStride = wOutput_ * cOutput_ * sizeof(T1);
    loopModeParamsT1.loop2DstStride = outputPlaneSize * sizeof(T1);

    SetLoopModePara(loopModeParamsT1, DataCopyMVType::UB_TO_OUT);
    DataCopyExtParams copyOutParamT1 = {static_cast<uint16_t>(wOutputActual_),
                                        static_cast<uint32_t>(cOutputActual_ * sizeof(T1)), static_cast<uint32_t>(0),
                                        static_cast<uint32_t>((cOutput_ - cOutputActual_) * sizeof(T1)),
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

template <typename T1, typename T3, const uint32_t IS_PAD, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE, const uint32_t COUNT_PAD>
__aicore__ inline void DoSingleCNhwc(__local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr,
                                        uint32_t gradOffset, uint32_t gradMaskCount,
                                        int64_t curHIndex, int64_t curWIndex, int32_t wOutputActual,
                                        int32_t cOutputAligned, int32_t cOffset, int32_t nOffset, int32_t cOutputActual,
                                        MicroAPI::RegTensor<int32_t>& zeroConstReg,
                                        MicroAPI::RegTensor<int32_t>& wMaxReg, MicroAPI::RegTensor<int32_t>& hMaxReg,
                                        uint16_t kH, uint16_t kW, int32_t divisorOverride,
                                        MicroAPI::RegTensor<int32_t>& hIndexReg, MicroAPI::RegTensor<int32_t>& wIndexReg)
{
    AscendC::MicroAPI::RegTensor<computeType> gradReg;
    AscendC::MicroAPI::RegTensor<int32_t> scatterIndexReg;
    AscendC::MicroAPI::RegTensor<int32_t> divisorReg;

    uint32_t maskI32 = gradMaskCount;
    AscendC::MicroAPI::MaskReg maskI32_ = AscendC::MicroAPI::UpdateMask<int32_t>(maskI32);

    GetContinuousInput(gradReg, gradAddr, gradOffset);
    if constexpr (HAS_DIVISOR == 1) {
        AscendC::MicroAPI::Duplicate(divisorReg, divisorOverride);
    } else if constexpr (COUNT_PAD == 1 || IS_PAD == 0){
        AscendC::MicroAPI::Duplicate(divisorReg, int32_t(kW * kH));
    } else {
        ComputeDivisor(divisorReg, wIndexReg, hIndexReg, zeroConstReg, wMaxReg, hMaxReg, kH, kW, maskI32_);
    }

    for (uint16_t hIdx = 0; hIdx < kH; hIdx ++) {
        int32_t hKernelOffset = hIdx * wOutputActual * cOutputAligned;
        for (uint16_t wIdx = 0; wIdx < kW; wIdx++) {
            uint32_t num1 = gradMaskCount;
            AscendC::MicroAPI::MaskReg computeI32 = AscendC::MicroAPI::UpdateMask<int32_t>(num1);
            int32_t scatterIndexOffsetTotal = gradOffset + hKernelOffset + wIdx* cOutputAligned;

            AscendC::MicroAPI::Muls(scatterIndexReg, hIndexReg, wOutputActual * cOutputActual, computeI32);  // y在ub的index
            AscendC::MicroAPI::Add(scatterIndexReg, scatterIndexReg, wIndexReg, computeI32);  // * cOutputActual
            AscendC::MicroAPI::Adds(scatterIndexReg, scatterIndexReg, cOffset, computeI32);
            AscendC::MicroAPI::Adds(scatterIndexReg, scatterIndexReg, scatterIndexOffsetTotal, computeI32);

            AscendC::MicroAPI::Adds(wIndexReg, wIndexReg, int32_t(wIdx), computeI32); // y在ub的二维w index
            AscendC::MicroAPI::Adds(hIndexReg, hIndexReg, int32_t(hIdx), computeI32); // y在ub的二维h index

            uint32_t gradMask = gradMaskCount;
            AscendC::MicroAPI::MaskReg pregRes = AscendC::MicroAPI::UpdateMask<int32_t>(gradMask);
            if constexpr (IS_CHECK_RANGE == 1) {
                FilterMask(pregRes, hIndexReg, wIndexReg, zeroConstReg, wMaxReg, hMaxReg);
            }
            GradientAcc(yAddr, gradReg, scatterIndexReg, divisorReg, pregRes);
        }
    }
}

// template <typename T1, typename T3, const uint32_t IS_PAD, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE, const uint32_t COUNT_PAD>
// __aicore__ inline void DoMulCNhwc(__local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr,
//                               __local_mem__ T2* argmaxAddr, MicroAPI::RegTensor<uint32_t>& parallelRegIndex,
//                               uint32_t argmaxMaskCount, int64_t curHIndex, int64_t curWIndex, int32_t wOutputActual, int32_t cOutputAligned,
//                               int32_t cOffset, int32_t nOffset, int32_t cOutputActual,
//                               MicroAPI::RegTensor<int32_t>& zeroConstReg, MicroAPI::RegTensor<int32_t>& wMaxReg,
//                               MicroAPI::RegTensor<int32_t>& hMaxReg, MicroAPI::RegTensor<T3>& wOutputConstReg)
// {
//     AscendC::MicroAPI::RegTensor<computeType> gradReg;
//     AscendC::MicroAPI::RegTensor<T3> argmaxReg;
//     // 相对索引
//     AscendC::MicroAPI::RegTensor<int32_t> hIndexReg;
//     AscendC::MicroAPI::RegTensor<int32_t> wIndexReg;

//     uint32_t maskT1 = argmaxMaskCount;
//     uint32_t maskT2 = argmaxMaskCount;
//     AscendC::MicroAPI::MaskReg pregT1 = AscendC::MicroAPI::UpdateMask<T1>(maskT1);
//     AscendC::MicroAPI::MaskReg pregT2 = GenT2Mask<T2, T3>(maskT2);

//     GetConCurrentInput<T1, T3>(gradReg, gradAddr, parallelRegIndex, pregT1, pregT2);
//     uint32_t argmaxMask = argmaxMaskCount;
//     AscendC::MicroAPI::MaskReg pregArgmax = AscendC::MicroAPI::UpdateMask<int32_t>(argmaxMask);
//     if constexpr (IS_CHECK_RANGE == 1) {
//         FilterMask(pregArgmax, hIndexReg, wIndexReg, zeroConstReg, wMaxReg, hMaxReg);
//     }

//     GradientAcc<T3>(yAddr, gradReg, argmaxReg, pregArgmax);
// }

template <typename T>
__aicore__ inline void GenInitial3DIndices(MicroAPI::RegTensor<T>& indexReg, int64_t colGenRate, int64_t rowGenRate,
                                           int64_t colNum, int64_t fullBatchColNum, int64_t cOutputActual,
                                           int64_t cOutputAligned)
{
    // 将3D张量（n,h,w,c）
    AscendC::MicroAPI::Arange(indexReg, 0);  // 0-255/size(T)
    AscendC::MicroAPI::RegTensor<T> segmentScalarReg;
    AscendC::MicroAPI::RegTensor<T> segmentIncReg;
    AscendC::MicroAPI::RegTensor<T> segmentScalarReg2;
    AscendC::MicroAPI::RegTensor<T> segmentIncReg2;
    AscendC::MicroAPI::RegTensor<T> constReg;
    AscendC::MicroAPI::MaskReg preg = AscendC::MicroAPI::CreateMask<T, AscendC::MicroAPI::MaskPattern::ALL>();
    AscendC::MicroAPI::Duplicate(constReg, T(fullBatchColNum * cOutputActual));  // w方向并发数*c方向满批次

    AscendC::MicroAPI::Div(segmentScalarReg, indexReg, constReg, preg);  //h方向索引

    AscendC::MicroAPI::Muls(segmentIncReg, segmentScalarReg, T(fullBatchColNum * cOutputActual), preg);  // 每个h方向起始索引
    AscendC::MicroAPI::Sub(segmentIncReg, indexReg, segmentIncReg, preg);  // tmp

    AscendC::MicroAPI::Muls(segmentScalarReg, segmentScalarReg, T(rowGenRate * colNum * cOutputAligned), preg);  // h方向间隔*w的个数*c的个数

    AscendC::MicroAPI::Duplicate(constReg, T(cOutputActual));  // c轴个数
    AscendC::MicroAPI::Div(segmentScalarReg2, segmentIncReg, constReg, preg);  //每个h面上 w的相对索引

    AscendC::MicroAPI::Muls(segmentIncReg2, segmentScalarReg2, T(cOutputActual), preg);  // 每个w柱上为w偏移
    AscendC::MicroAPI::Sub(segmentIncReg2, segmentIncReg, segmentIncReg2, preg);  // 每个w柱上 c的相对索引

    AscendC::MicroAPI::Muls(segmentScalarReg2, segmentScalarReg2, T(colGenRate * cOutputAligned), preg);  // w方向间隔*c的个数

    AscendC::MicroAPI::Add(indexReg, segmentIncReg2, segmentScalarReg2, preg);
    AscendC::MicroAPI::Add(indexReg, indexReg, segmentScalarReg, preg);
}

template <typename T>
__aicore__ inline void Gen3DIndexOne(MicroAPI::RegTensor<T>& indexReg, int64_t rowGenRate, int64_t colNum,
                                     int64_t cOutputActual, int64_t cOutputAligned)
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

template <typename T1, typename T3, const uint32_t IS_PAD, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE, const uint32_t COUNT_PAD>
__aicore__ inline void AvgPoolV2GradKernelNHWC<T1, T3, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>::ProcessNoGradBlock()
{
    uint32_t calcCount = static_cast<uint32_t>(outputBufferSize_) / sizeof(T1);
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
    int64_t wOutput = wOutput_;

    uint16_t nOutputActual = static_cast<uint16_t>(nOutputActual_);
    int64_t hOutputActual = hOutputActual_;
    int64_t wOutputActual = wOutputActual_;

    int64_t curHIndex = hAxisIndex_ * hOutputInner_;
    int64_t curWIndex = wAxisIndex_ * wOutputInner_;

    uint16_t hGradActual = hGradActual_;
    uint16_t wGradActual = wGradActual_;
    uint16_t cOutputAligned = cOutputAligned_;
    uint16_t cOutputActual = cOutputActual_;

    uint16_t computeSize = V_REG_SIZE / sizeof(T1);
    uint16_t computeSizeFP32 = V_REG_SIZE / sizeof(float);
    uint16_t cRepeatimes = cOutputActual / computeSize;
    uint16_t cRemain = cOutputActual - cRepeatimes * computeSize;
    uint16_t cRemainLoopTimes = cRemain == 0 ? 0 : 1;

    uint32_t all = computeSizeFP32;
    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<int32_t> zeroConstReg;
        AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
        AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
        if constexpr (IS_CHECK_RANGE == 1) {
            AscendC::MicroAPI::Duplicate(zeroConstReg, T1(0));
            AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wOutputActual));
            AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hOutputActual));
        }

        AscendC::MicroAPI::RegTensor<T3> wOutputConstReg;
        AscendC::MicroAPI::Duplicate(wOutputConstReg, T3(wOutput));
        AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
        AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
        AscendC::MicroAPI::RegTensor<int32_t> wIndexReg;
        AscendC::MicroAPI::RegTensor<int32_t> hIndexReg;

        AscendC::MicroAPI::RegTensor<T3, Trait> outWStart;
        AscendC::MicroAPI::RegTensor<T3, Trait> outHStart;
        // AscendC::MicroAPI::RegTensor<T3, Trait> hIndexReg;

        for (uint16_t nIdx = 0; nIdx < nOutputActual; ++nIdx) {
            uint32_t nOffset = nIdx * hOutputActual * wOutputActual * cOutputAligned;
            for (uint16_t hIdx = 0; hIdx < hGradActual; ++hIdx) {
                T3 hGradOffset = hIdx + hGradActualStart_;
                AscendC::MicroAPI::Duplicate(outHStart, T3(hGradOffset * strideH_));
                for (uint16_t wIdx = 0; wIdx < wGradActual; ++wIdx) {
                    T3 wGradOffset = wIdx + wGradActualStart_;
                    for (uint16_t cIdx = 0; cIdx < cRepeatimes; ++cIdx) {
                        uint32_t cOffset = cIdx * computeSize;
                        uint32_t gradOffset = ((nIdx * hGradActual + hIdx) * wGradActual + wIdx) * cOutputAligned + cOffset;  // 当前y的一维索引
                        AscendC::MicroAPI::MaskReg allMask = AscendC::MicroAPI::CreateMask<T3, AscendC::MicroAPI::MaskPattern::ALL, Trait>();
                        // grad绝对索引
                        AscendC::MicroAPI::Adds(outWStart, initialRegIndex, gradOffset, allMask);
                        // 输出绝对索引
                        AscendC::MicroAPI::Muls(outWStart, outWStart, strideW_, allMask);
                        uint32_t numT = all; // todo
                        uint32_t numI32 = all;
                        AscendC::MicroAPI::MaskReg maskT = AscendC::MicroAPI::UpdateMask<T3, Trait>(numT);
                        AscendC::MicroAPI::MaskReg maskI32 = AscendC::MicroAPI::UpdateMask<int32_t>(numI32);
                        AscendC::MicroAPI::Adds(wIndexReg, outWStart, T3(-curWIndex), maskT);  // y的w轴相对索引
                        AscendC::MicroAPI::Adds(hIndexReg, outHStart, T3(-curHIndex), maskT);  // y的h轴相对索引
                        if constexpr (IS_PAD == 1) {
                            AscendC::MicroAPI::Adds(wIndexReg, wIndexReg, int32_t(-padTop_), maskI32);
                            AscendC::MicroAPI::Adds(hIndexReg, hIndexReg, int32_t(-padLeft_), maskI32);
                        }
                        DoSingleCNhwc<T1, T3, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>(yAddr, gradAddr, gradOffset, computeSize,
                                                                    curHIndex, curWIndex, wOutputActual, cOutputAligned,
                                                                    cOffset, nOffset, cOutputActual, zeroConstReg,
                                                                    wMaxReg, hMaxReg, wOutputConstReg, wIndexReg, hIndexReg);
                    }
                }
            }
        }

        // cRemain
        for (uint16_t nIdx = 0; nIdx < nOutputActual; ++nIdx) {
            uint32_t nOffset = nIdx * hOutputActual * wOutputActual * cOutputAligned;
            for (uint16_t hIdx = 0; hIdx < hGradActual; ++hIdx) {
                for (uint16_t wIdx = 0; wIdx < wGradActual; ++wIdx) {
                    for (uint16_t cIdx = 0; cIdx < cRemainLoopTimes; ++cIdx) {
                        uint32_t cOffset = cRepeatimes * computeSize;
                        uint32_t gradOffset =
                            ((nIdx * hGradActual + hIdx) * wGradActual + wIdx) * cOutputAligned + cOffset;
                        DoSingleCNhwc<T1, T3, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>(yAddr, gradAddr, gradOffset, cRemain,
                                                                curHIndex, curWIndex, wOutputActual, cOutputAligned,
                                                                cOffset, nOffset, cOutputActual, zeroConstReg,
                                                                wMaxReg, hMaxReg, wOutputConstReg);
                    }
                }
            }
        }
    }
}

// template <typename T1, typename T3, const uint32_t IS_PAD, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE, const uint32_t COUNT_PAD>
// __aicore__ inline void AvgPoolV2GradKernelNHWC<T1, T3, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>::ConCMergeWProcVF(
//     __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr)
// {
//     int64_t wOutput = wOutput_;
//     uint16_t cOutputActual = cOutputActual_;
//     uint16_t cOutputAligned = cOutputAligned_;

//     uint16_t nOutputActual = static_cast<uint16_t>(nOutputActual_);
//     int64_t wOutputActual = wOutputActual_;
//     int64_t hOutputActual = hOutputActual_;

//     int64_t curHIndex = hAxisIndex_ * hOutputInner_;
//     int64_t curWIndex = wAxisIndex_ * wOutputInner_;
//     int64_t wGradActual = wGradActual_;
//     uint16_t hGradActual = hGradActual_;

//     uint16_t hProBatchSize = curHProBatchSize_;
//     uint16_t wProBatchSize = curWProBatchSize_;
//     uint32_t wFullBatchCount = wGradActual / wProBatchSize;

//     uint16_t computeSize = V_REG_SIZE / sizeof(T1);
//     uint16_t concurrencyCount = computeSize / cOutputActual;

//     uint16_t repeatimes = wFullBatchCount / concurrencyCount;
//     uint16_t wRemain = wGradActual - repeatimes * wProBatchSize * concurrencyCount;
//     uint32_t wRemainBatch = wRemain / wProBatchSize;
//     uint16_t wRemainTail = wRemain % wProBatchSize;

//     uint32_t mask0 = concurrencyCount * cOutputActual;
//     uint32_t mask1 = wRemainBatch * cOutputActual;
//     uint32_t mask2 = 1 * cOutputActual;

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
//         AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;

//         AscendC::MicroAPI::MaskReg allMaskU32 =
//             AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
//         GenInitial3DIndices((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndex, wProBatchSize, hProBatchSize,
//                             wGradActual, wFullBatchCount, cOutputActual, cOutputAligned);

//         for (uint16_t nIdx = 0; nIdx < nOutputActual; ++nIdx) {
//             uint32_t nOffset = nIdx * hOutputActual * wOutputActual * cOutputAligned;
//             uint32_t nGradOffset = nIdx * hGradActual * wGradActual * cOutputAligned;
//             for (uint16_t hIdx = 0; hIdx < hGradActual; hIdx++) {
//                 for (uint16_t wRepeatIdx = 0; wRepeatIdx < repeatimes; wRepeatIdx++) {
//                     for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
//                         T2 offset = (wBatchIdx + wRepeatIdx * concurrencyCount * wProBatchSize + hIdx * wGradActual) *
//                                         cOutputAligned +
//                                     nGradOffset;

//                         AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
//                         DoMulCNhwc<T1, T3, IS_CHECK_RANGE>(
//                             yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask0, curHIndex, curWIndex, wOutputActual,
//                             cOutputAligned, 0, nOffset, cOutputActual, zeroConstReg, wMaxReg, hMaxReg, wOutputConstReg);
//                     }
//                 }
//                 // 尾段整batch  用不满mask
//                 for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
//                     T2 offset = (wBatchIdx + repeatimes * concurrencyCount * wProBatchSize + hIdx * wGradActual) *
//                                     cOutputAligned +
//                                 nGradOffset;

//                     AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
//                     DoMulCNhwc<T1, T3, IS_CHECK_RANGE>(
//                         yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask1, curHIndex, curWIndex, wOutputActual,
//                         cOutputAligned, 0, nOffset, cOutputActual, zeroConstReg, wMaxReg, hMaxReg, wOutputConstReg);
//                 }

//                 // 尾段零散点
//                 for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
//                     T2 offset = (wBatchIdx + wRemainBatch * wProBatchSize +
//                                  repeatimes * concurrencyCount * wProBatchSize + hIdx * wGradActual) *
//                                     cOutputAligned +
//                                 nGradOffset;

//                     AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
//                     DoMulCNhwc<T1, T3, IS_CHECK_RANGE>(
//                         yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask2, curHIndex, curWIndex, wOutputActual,
//                         cOutputAligned, 0, nOffset, cOutputActual, zeroConstReg, wMaxReg, hMaxReg, wOutputConstReg);
//                 }
//             }
//         }
//     }
// }

// template <typename T1, typename T3, const uint32_t IS_PAD, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE, const uint32_t COUNT_PAD>
// __aicore__ inline void AvgPoolV2GradKernelNHWC<T1, T3, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>::ConCMergeHWProcVF(
//     __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ uint32_t* helpAddr)
// {
//     uint16_t nOutputActual = static_cast<uint16_t>(nOutputActual_);
//     int64_t hOutputActual = hOutputActual_;
//     int64_t wOutputActual = wOutputActual_;

//     int64_t curHIndex = hAxisIndex_ * hOutputInner_;
//     int64_t curWIndex = wAxisIndex_ * wOutputInner_;

//     uint16_t hGradActual = hGradActual_;
//     uint16_t wGradActual = wGradActual_;
//     uint16_t cOutputActual = cOutputActual_;
//     uint16_t cOutputAligned = cOutputAligned_;

//     uint16_t computeSize = V_REG_SIZE / sizeof(T1);
//     uint16_t concurrencyCount = computeSize / cOutputActual;

//     uint16_t hProBatchSize = curHProBatchSize_;
//     uint16_t wProBatchSize = curWProBatchSize_;

//     int64_t wOutput = wOutput_;

//     uint32_t wFullBatchCount = wGradActual / wProBatchSize;
//     uint16_t hFullBatchCount = hGradActual / hProBatchSize;
//     uint16_t wRemainTail = wGradActual % wProBatchSize;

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

//         GenInitial3DIndices((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndex, wProBatchSize, hProBatchSize,
//                             wGradActual, wFullBatchCount, cOutputActual, cOutputAligned);
//         Gen3DIndexOne((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndexOne, hProBatchSize, wGradActual,
//                       cOutputActual, cOutputAligned);

//         for (uint16_t nIdx = 0; nIdx < nOutputActual; ++nIdx) {
//             uint32_t nOffset = nIdx * hOutputActual * wOutputActual * cOutputAligned;
//             uint32_t nGradOffset = nIdx * hGradActual * wGradActual * cOutputAligned;
//             for (uint16_t hIdx = 0; hIdx < blockConcurrentCount; hIdx++) {
//                 for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
//                     // 整batch
//                     for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
//                         T2 offset = (wBatchIdx + hProBatchIdx * wGradActual +
//                                      hIdx * wGradActual * hProBatchSize * hConcurrentCount) *
//                                         cOutputAligned +
//                                     nGradOffset;
//                         AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
//                         DoMulCNhwc<T1, T3, IS_CHECK_RANGE>(
//                             yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask0, curHIndex, curWIndex, wOutputActual,
//                             cOutputAligned, 0, nOffset, cOutputActual, zeroConstReg, wMaxReg, hMaxReg, wOutputConstReg);
//                     }

//                     // 尾段零散点
//                     for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
//                         T2 offset = (wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wGradActual +
//                                      hIdx * wGradActual * hProBatchSize * hConcurrentCount) *
//                                         cOutputAligned +
//                                     nGradOffset;

//                         AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndexOne, offset, allMaskU32);
//                         DoMulCNhwc<T1, T3, IS_CHECK_RANGE>(
//                             yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask1, curHIndex, curWIndex, wOutputActual,
//                             cOutputAligned, 0, nOffset, cOutputActual, zeroConstReg, wMaxReg, hMaxReg, wOutputConstReg);
//                     }
//                 }
//             }

//             // 尾行  完整hProBatch
//             for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
//                 for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
//                     T2 offset = (wBatchIdx + hProBatchIdx * wGradActual +
//                                  blockConcurrentCount * hConcurrentCount * hProBatchSize * wGradActual) *
//                                     cOutputAligned +
//                                 nGradOffset;

//                     AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);

//                     DoMulCNhwc<T1, T3, IS_CHECK_RANGE>(
//                         yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask2, curHIndex, curWIndex, wOutputActual,
//                         cOutputAligned, 0, nOffset, cOutputActual, zeroConstReg, wMaxReg, hMaxReg, wOutputConstReg);
//                 }

//                 // 尾段零散点
//                 for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
//                     T2 offset = (wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wGradActual +
//                                  blockConcurrentCount * hConcurrentCount * hProBatchSize * wGradActual) *
//                                     cOutputAligned +
//                                 nGradOffset;

//                     AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndexOne, offset, allMaskU32);
//                     DoMulCNhwc<T1, T3, IS_CHECK_RANGE>(
//                         yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask3, curHIndex, curWIndex, wOutputActual,
//                         cOutputAligned, 0, nOffset, cOutputActual, zeroConstReg, wMaxReg, hMaxReg, wOutputConstReg);
//                 }
//             }
//             // 尾行  零散hProBatch
//             for (uint16_t hProBatchIdx = 0; hProBatchIdx < hRemainTail; hProBatchIdx++) {
//                 for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
//                     T2 offset =
//                         (wBatchIdx + hProBatchIdx * wGradActual + hRemainBatchCount * hProBatchSize * wGradActual +
//                          blockConcurrentCount * hConcurrentCount * hProBatchSize * wGradActual) *
//                             cOutputAligned +
//                         nGradOffset;

//                     AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
//                     DoMulCNhwc<T1, T3, IS_CHECK_RANGE>(
//                         yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask4, curHIndex, curWIndex, wOutputActual,
//                         cOutputAligned, 0, nOffset, cOutputActual, zeroConstReg, wMaxReg, hMaxReg, wOutputConstReg);
//                 }

//                 // 尾段零散点
//                 for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
//                     T2 offset = (wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wGradActual +
//                                  hRemainBatchCount * hProBatchSize * wGradActual +
//                                  blockConcurrentCount * hConcurrentCount * hProBatchSize * wGradActual) *
//                                     cOutputAligned +
//                                 nGradOffset;

//                     AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndexOne, offset, allMaskU32);
//                     DoMulCNhwc<T1, T3, IS_CHECK_RANGE>(
//                         yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask5, curHIndex, curWIndex, wOutputActual,
//                         cOutputAligned, 0, nOffset, cOutputActual, zeroConstReg, wMaxReg, hMaxReg, wOutputConstReg);
//                 }
//             }
//         }
//     }
// }

// template <typename T1, typename T3, const uint32_t IS_PAD, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE, const uint32_t COUNT_PAD>
// __aicore__ inline void AvgPoolV2GradKernelNHWC<T1, T3, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>::ConCMergeHWProcVFInt64(
//     __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ uint32_t* helpAddr)
// {
//     uint16_t nOutputActual = static_cast<uint16_t>(nOutputActual_);
//     int64_t hOutputActual = hOutputActual_;
//     int64_t wOutputActual = wOutputActual_;

//     int64_t curHIndex = hAxisIndex_ * hOutputInner_;
//     int64_t curWIndex = wAxisIndex_ * wOutputInner_;

//     uint16_t hGradActual = hGradActual_;
//     uint16_t wGradActual = wGradActual_;
//     uint16_t cOutputActual = cOutputActual_;
//     uint16_t cOutputAligned = cOutputAligned_;

//     uint16_t computeSize = V_REG_SIZE / sizeof(T1);
//     uint16_t concurrencyCount = computeSize / cOutputActual;

//     uint16_t hProBatchSize = curHProBatchSize_;
//     uint16_t wProBatchSize = curWProBatchSize_;

//     int64_t wOutput = wOutput_;

//     uint32_t wFullBatchCount = wGradActual / wProBatchSize;
//     uint16_t hFullBatchCount = hGradActual / hProBatchSize;
//     uint16_t wRemainTail = wGradActual % wProBatchSize;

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

//         __VEC_SCOPE__
//     {
//         AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
//         AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndexOne;
//         GenInitial3DIndices((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndex, wProBatchSize, hProBatchSize,
//                             wGradActual, wFullBatchCount, cOutputActual, cOutputAligned);
//         Gen3DIndexOne((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndexOne, hProBatchSize, wGradActual,
//                       cOutputActual, cOutputAligned);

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
//                         T2 offset = (wBatchIdx + hProBatchIdx * wGradActual +
//                                      hIdx * wGradActual * hProBatchSize * hConcurrentCount) *
//                                         cOutputAligned +
//                                     nOffset;
//                         AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
//                         DoMulCNhwc<T1, T3, IS_CHECK_RANGE>(
//                             yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask0, curHIndex, curWIndex, wOutputActual,
//                             cOutputAligned, 0, nOffset, cOutputActual, zeroConstReg, wMaxReg, hMaxReg, wOutputConstReg);
//                     }

//                     // 尾段零散点
//                     for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
//                         T2 offset = (wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wGradActual +
//                                      hIdx * wGradActual * hProBatchSize * hConcurrentCount) *
//                                         cOutputAligned +
//                                     nOffset;

//                         AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndexOne, offset, allMaskU32);
//                         DoMulCNhwc<T1, T3, IS_CHECK_RANGE>(
//                             yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask1, curHIndex, curWIndex, wOutputActual,
//                             cOutputAligned, 0, nOffset, cOutputActual, zeroConstReg, wMaxReg, hMaxReg, wOutputConstReg);
//                     }
//                 }
//             }
//         }
//     }

//         __VEC_SCOPE__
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
//                     T2 offset = (wBatchIdx + hProBatchIdx * wGradActual +
//                                  blockConcurrentCount * hConcurrentCount * hProBatchSize * wGradActual) *
//                                     cOutputAligned +
//                                 nOffset;

//                     AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);

//                     DoMulCNhwc<T1, T3, IS_CHECK_RANGE>(
//                         yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask2, curHIndex, curWIndex, wOutputActual,
//                         cOutputAligned, 0, nOffset, cOutputActual, zeroConstReg, wMaxReg, hMaxReg, wOutputConstReg);
//                 }

//                 // 尾段零散点
//                 for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
//                     T2 offset = (wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wGradActual +
//                                  blockConcurrentCount * hConcurrentCount * hProBatchSize * wGradActual) *
//                                     cOutputAligned +
//                                 nOffset;

//                     AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndexOne, offset, allMaskU32);
//                     DoMulCNhwc<T1, T3, IS_CHECK_RANGE>(
//                         yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask3, curHIndex, curWIndex, wOutputActual,
//                         cOutputAligned, 0, nOffset, cOutputActual, zeroConstReg, wMaxReg, hMaxReg, wOutputConstReg);
//                 }
//             }
//             // 尾行  零散hProBatch
//             for (uint16_t hProBatchIdx = 0; hProBatchIdx < hRemainTail; hProBatchIdx++) {
//                 for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
//                     T2 offset =
//                         (wBatchIdx + hProBatchIdx * wGradActual + hRemainBatchCount * hProBatchSize * wGradActual +
//                          blockConcurrentCount * hConcurrentCount * hProBatchSize * wGradActual) *
//                             cOutputAligned +
//                         nOffset;

//                     AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
//                     DoMulCNhwc<T1, T3, IS_CHECK_RANGE>(
//                         yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask4, curHIndex, curWIndex, wOutputActual,
//                         cOutputAligned, 0, nOffset, cOutputActual, zeroConstReg, wMaxReg, hMaxReg, wOutputConstReg);
//                 }

//                 // 尾段零散点
//                 for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
//                     T2 offset = (wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wGradActual +
//                                  hRemainBatchCount * hProBatchSize * wGradActual +
//                                  blockConcurrentCount * hConcurrentCount * hProBatchSize * wGradActual) *
//                                     cOutputAligned +
//                                 nOffset;

//                     AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndexOne, offset, allMaskU32);
//                     DoMulCNhwc<T1, T3, IS_CHECK_RANGE>(
//                         yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask5, curHIndex, curWIndex, wOutputActual,
//                         cOutputAligned, 0, nOffset, cOutputActual, zeroConstReg, wMaxReg, hMaxReg, wOutputConstReg);
//                 }
//             }
//         }
//     }
// }

}  // namespace AvgPoolV2GradNHWCNameSpace
#endif  // AVG_POOL_V2_GRAD_NHWC_KERNEL_H_
