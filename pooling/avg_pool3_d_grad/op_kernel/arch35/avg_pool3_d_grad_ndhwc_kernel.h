/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file avg_pool3_d_grad_ndhwc_kernel.h
 * \brief NDHWC kernel for 3D average pooling backward (arch35).
 *        Modeled on avg_pool_v2_grad_nhwc_kernel.h, extended to D (N x D x H x W x C).
 */

#ifndef AVG_POOL3_D_GRAD_NDHWC_KERNEL_H_
#define AVG_POOL3_D_GRAD_NDHWC_KERNEL_H_

#include "kernel_operator.h"
#include "avg_pool3_d_grad_base.h"
#include "avg_pool3_d_grad_tiling_data.h"

namespace AvgPool3DGradNDHWCNameSpace {
using namespace AscendC;
constexpr static int64_t V_REG_SIZE = platform::GetVRegSize();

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
                                  (AscendC::MicroAPI::RegTensor<uint16_t>&)gradRegT1);
        AscendC::MicroAPI::Cast<computeType, T1, castTraitT1ComputeType>(gradReg, gradRegT1, allMaskU32);
    } else {
        AscendC::MicroAPI::DataCopy(gradReg, gradAddr + gradOffset);
    }
}

template <typename T>
__aicore__ inline void GradientAccBigC(__local_mem__ computeType* yAddr, MicroAPI::RegTensor<computeType>& gradReg,
                                       T scatterIndex, MicroAPI::RegTensor<int32_t> divisorReg,
                                       MicroAPI::MaskReg& pregRes)
{
    AscendC::MicroAPI::RegTensor<computeType> scatterAccResReg;
    AscendC::MicroAPI::RegTensor<computeType> divisorCastReg;
    AscendC::MicroAPI::RegTensor<computeType> divisorResReg;
    AscendC::MicroAPI::DataCopy(scatterAccResReg, yAddr + scatterIndex);
    AscendC::MicroAPI::Cast<computeType, int32_t, castTraitI32F32>(divisorCastReg, divisorReg, pregRes);
    AscendC::MicroAPI::Div(divisorResReg, gradReg, divisorCastReg, pregRes);
    AscendC::MicroAPI::Add(scatterAccResReg, scatterAccResReg, divisorResReg, pregRes);
    AscendC::MicroAPI::DataCopy(yAddr + scatterIndex, scatterAccResReg, pregRes);
}

// 3D NDHWC per-point blocker: C-channel contiguous load, scalar scatter over kD x kH x kW.
template <typename T1, typename T3, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE, const uint32_t COUNT_PAD>
__aicore__ inline void DoSingleCNhwc(__local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, uint32_t gradOffset,
                                     uint32_t gradMaskCount, int32_t dOutputActual, int32_t hOutputActual,
                                     int32_t wOutputActual, int32_t cOutputAligned, int32_t cOffset, int32_t nOffset,
                                     int32_t dkStart, int32_t dkEnd, int32_t hkStart, int32_t hkEnd, int32_t wkStart,
                                     int32_t wkEnd, MicroAPI::RegTensor<int32_t>& divisorReg, int32_t dIndex,
                                     int32_t hIndex, int32_t wIndex)
{
    AscendC::MicroAPI::RegTensor<computeType> gradReg;
    uint32_t gradMask = gradMaskCount;
    AscendC::MicroAPI::MaskReg pregRes = AscendC::MicroAPI::UpdateMask<int32_t>(gradMask);
    GetContinuousInput(gradReg, gradAddr, gradOffset);
    int32_t scatterStartIndex =
        nOffset +
        dIndex * hOutputActual * wOutputActual * cOutputAligned + hIndex * wOutputActual * cOutputAligned +
        wIndex * cOutputAligned + cOffset;

    for (int32_t dIdx = dkStart; dIdx < dkEnd; dIdx++) {
        int32_t dKernelOffset = dIdx * hOutputActual * wOutputActual * cOutputAligned;
        for (int32_t hIdx = hkStart; hIdx < hkEnd; hIdx++) {
            int32_t hKernelOffset = dKernelOffset + hIdx * wOutputActual * cOutputAligned;
            for (int32_t wIdx = wkStart; wIdx < wkEnd; wIdx++) {
                int32_t scatterIndex = hKernelOffset + wIdx * cOutputAligned + scatterStartIndex;
                GradientAccBigC(yAddr, gradReg, scatterIndex, divisorReg, pregRes);
            }
        }
    }
}

template <typename T>
__aicore__ inline void GenRepeatIndices(MicroAPI::RegTensor<T>& indexReg, uint16_t repeatCount, uint16_t repeatSize)
{
    AscendC::MicroAPI::Arange(indexReg, 0);
    AscendC::MicroAPI::RegTensor<T> constReg;
    AscendC::MicroAPI::MaskReg preg = AscendC::MicroAPI::CreateMask<T, AscendC::MicroAPI::MaskPattern::ALL>();
    AscendC::MicroAPI::Duplicate(constReg, static_cast<T>(repeatSize));
    AscendC::MicroAPI::Div(indexReg, indexReg, constReg, preg);
    AscendC::MicroAPI::Muls(indexReg, indexReg, static_cast<T>(repeatCount), preg);
}

// W x C (or D x W x C) concurrency scatter: gather grad, scatter-accumulate into y.
template <typename T1, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void DoMulCNhwc(__local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr,
                                  MicroAPI::RegTensor<uint32_t>& parallelRegIndex, uint32_t gradMaskCount,
                                  int32_t nOffset, int32_t dOutputActual, int32_t hOutputActual, int32_t wOutputActual,
                                  int32_t cOutputAligned, MicroAPI::RegTensor<int32_t>& zeroConstReg,
                                  MicroAPI::RegTensor<int32_t>& wMaxReg, MicroAPI::RegTensor<int32_t>& hMaxReg,
                                  MicroAPI::RegTensor<int32_t>& dMaxReg, uint16_t kD, uint16_t kH, uint16_t kW,
                                  MicroAPI::RegTensor<int32_t>& divisorReg, MicroAPI::RegTensor<int32_t>& wIndexReg,
                                  MicroAPI::RegTensor<int32_t>& hIndexReg, MicroAPI::RegTensor<int32_t>& dIndexReg,
                                  AscendC::MicroAPI::RegTensor<int32_t>& tmplWRegIdx)
{
    AscendC::MicroAPI::RegTensor<computeType> gradReg;
    AscendC::MicroAPI::RegTensor<int32_t> scatterStartIdxReg;
    AscendC::MicroAPI::RegTensor<int32_t> scatterIndexReg;
    uint32_t maskT1 = gradMaskCount;
    AscendC::MicroAPI::MaskReg pregT1 = AscendC::MicroAPI::UpdateMask<T1>(maskT1);
    uint32_t maskI32 = gradMaskCount;
    AscendC::MicroAPI::MaskReg pregI32 = AscendC::MicroAPI::UpdateMask<int32_t>(maskI32);
    GetConCurrentInput<T1>(gradReg, gradAddr, parallelRegIndex, pregT1);

    AscendC::MicroAPI::Muls(scatterStartIdxReg, dIndexReg, hOutputActual * wOutputActual * cOutputAligned, pregI32);
    AscendC::MicroAPI::Muls(scatterStartIdxReg, scatterStartIdxReg, cOutputAligned, pregI32);
    AscendC::MicroAPI::Add(scatterStartIdxReg, scatterStartIdxReg, hIndexReg, pregI32);
    AscendC::MicroAPI::Add(scatterStartIdxReg, scatterStartIdxReg, wIndexReg, pregI32);

    for (uint16_t dIdx = 0; dIdx < kD; dIdx++) {
        int32_t dKernelOffset = dIdx * hOutputActual * wOutputActual * cOutputAligned;
        for (uint16_t hIdx = 0; hIdx < kH; hIdx++) {
            int32_t hKernelOffset = hIdx * wOutputActual * cOutputAligned;
            for (uint16_t wIdx = 0; wIdx < kW; wIdx++) {
                uint32_t gradMask = gradMaskCount;
                AscendC::MicroAPI::MaskReg pregRes = AscendC::MicroAPI::UpdateMask<int32_t>(gradMask);
                int32_t scatterIndexOffsetTotal = nOffset + dKernelOffset + hKernelOffset + wIdx * cOutputAligned;
                AscendC::MicroAPI::Adds(scatterIndexReg, scatterStartIdxReg, scatterIndexOffsetTotal, pregRes);
                if constexpr (IS_CHECK_RANGE == 1) {
                    AscendC::MicroAPI::RegTensor<int32_t> wCurIndexReg;
                    AscendC::MicroAPI::RegTensor<int32_t> hCurIndexReg;
                    AscendC::MicroAPI::RegTensor<int32_t> dCurIndexReg;
                    AscendC::MicroAPI::Adds(wCurIndexReg, tmplWRegIdx, static_cast<int32_t>(wIdx), pregRes);
                    AscendC::MicroAPI::Adds(hCurIndexReg, hIndexReg, static_cast<int32_t>(hIdx), pregRes);
                    AscendC::MicroAPI::Adds(dCurIndexReg, dIndexReg, static_cast<int32_t>(dIdx), pregRes);
                    FilterMask3D(pregRes, dCurIndexReg, hCurIndexReg, wCurIndexReg, zeroConstReg, dMaxReg, hMaxReg,
                                 wMaxReg);
                }
                GradientAcc(yAddr, gradReg, scatterIndexReg, divisorReg, pregRes);
            }
        }
    }
    MicroAPI::LocalMemBar<MicroAPI::MemType::VEC_STORE, MicroAPI::MemType::VEC_LOAD>();
}

// NHWC-style W index: wIndex = (outWStart - (curWIndex+padW)*cOutputAligned)
template <typename T, const MicroAPI::RegTrait& Trait = MicroAPI::RegTraitNumOne>
__aicore__ inline void ComputeOutWHIndex(MicroAPI::RegTensor<int32_t>& wIndexReg,
                                         MicroAPI::RegTensor<T, Trait>& outWStart, T curWIndex, uint16_t padW,
                                         int32_t cOutputAligned, uint32_t count)
{
    AscendC::MicroAPI::RegTensor<T, Trait> wIndexRegTwo;
    uint32_t numT = count;
    AscendC::MicroAPI::MaskReg maskT = AscendC::MicroAPI::UpdateMask<T, Trait>(numT);
    AscendC::MicroAPI::Adds(wIndexRegTwo, outWStart, static_cast<T>(-(curWIndex + padW) * cOutputAligned), maskT);
    wIndexReg = (AscendC::MicroAPI::RegTensor<int32_t>&)wIndexRegTwo.reg[0];
}

template <typename T1, typename T3, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE, const uint32_t COUNT_PAD>
class AvgPool3DGradNDHWC {
public:
    __aicore__ inline AvgPool3DGradNDHWC(TPipe* pipe, const AvgPool3DGradNDHWCTilingData* __restrict tilingData)
        : pipe_(pipe), tilingData_(tilingData)
    {}
    ~AvgPool3DGradNDHWC() {}
    __aicore__ inline void Init(GM_ADDR grads, GM_ADDR output);
    __aicore__ inline void Process();
    __aicore__ inline void ScalarCompute(int64_t loopNum);
    __aicore__ inline void ProcessPerLoop();
    __aicore__ inline void CopyIn();
    __aicore__ inline void Compute();
    __aicore__ inline void CopyOut();
    __aicore__ inline void ProcessNoGradBlock();

    template <const MicroAPI::RegTrait& Trait>
    __aicore__ inline void ConCProcVF(__local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr);
    template <const MicroAPI::RegTrait& Trait>
    __aicore__ inline void ConCMergeWProcVF(__local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr,
                                            __local_mem__ uint32_t* helpAddr, __local_mem__ T3* helpAddrT3);
    template <const MicroAPI::RegTrait& Trait>
    __aicore__ inline void ConCMergeDWProcVF(__local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr,
                                             __local_mem__ uint32_t* helpAddr, __local_mem__ T3* helpAddrT3);
    template <const MicroAPI::RegTrait& Trait>
    __aicore__ inline void ConCMergeHWProcVF(__local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr,
                                             __local_mem__ uint32_t* helpAddr, __local_mem__ T3* helpAddrT3);

private:
    TPipe* pipe_ = nullptr;
    TQue<QuePosition::VECIN, BUFFER_NUM> gradQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQue_;
    TBuf<QuePosition::VECCALC> helpBuf_;
    TBuf<QuePosition::VECCALC> helpBufT3_;
    GlobalTensor<T1> gradGm_;
    GlobalTensor<T1> yGm_;
    const AvgPool3DGradNDHWCTilingData* tilingData_;

    uint32_t blockIdx_ = 0;
    int64_t curCoreProcessNum_ = 1;
    int64_t nOutputActual_ = 1;
    int64_t dOutputActual_ = 1;
    int64_t hOutputActual_ = 1;
    int64_t wOutputActual_ = 1;
    int64_t cOutputActual_ = 1;
    int64_t cOutputAligned_ = 1;
    int64_t nAxisIndex_ = 0;
    int64_t dAxisIndex_ = 0;
    int64_t hAxisIndex_ = 0;
    int64_t wAxisIndex_ = 0;
    int64_t cAxisIndex_ = 0;
    int64_t dGradStart_ = 0;
    int64_t hGradStart_ = 0;
    int64_t wGradStart_ = 0;
    int64_t dGradActual_ = 0;
    int64_t hGradActual_ = 0;
    int64_t wGradActual_ = 0;
    int64_t nOutputGradOffset_ = 0;
    int64_t gradPlaneSize_ = 1;
    int64_t outputPlaneSize_ = 1;
    int64_t curDProBatchSize_ = 1;
    int64_t curHProBatchSize_ = 1;
    int64_t curWProBatchSize_ = 1;
    constexpr static int64_t MAX_DATA_NUM_IN_ONE_BLOCK = BLOCK_SIZE / sizeof(T1);
};

template <typename T1, typename T3, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE, const uint32_t COUNT_PAD>
__aicore__ inline void AvgPool3DGradNDHWC<T1, T3, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>::Init(GM_ADDR grads,
                                                                                                  GM_ADDR output)
{
    blockIdx_ = GetBlockIdx();
    gradPlaneSize_ = tilingData_->dGrad * tilingData_->hGrad * tilingData_->wGrad;
    outputPlaneSize_ = tilingData_->dOutput * tilingData_->hOutput * tilingData_->wOutput;
    if (blockIdx_ >= tilingData_->usedCoreNum) {
        return;
    }
    curCoreProcessNum_ = (blockIdx_ + 1 == tilingData_->usedCoreNum) ? tilingData_->tailCoreProcessNum :
                                                                       tilingData_->normalCoreProcessNum;
    gradGm_.SetGlobalBuffer((__gm__ T1*)grads);
    yGm_.SetGlobalBuffer((__gm__ T1*)output);
    pipe_->InitBuffer(gradQue_, BUFFER_NUM, tilingData_->inputGradBufferSize);
    pipe_->InitBuffer(outputQue_, BUFFER_NUM, tilingData_->outputBufferSize);
    pipe_->InitBuffer(helpBuf_, HELP_BUFFER);
    pipe_->InitBuffer(helpBufT3_, HELP_BUFFER_T3);
}

template <typename T1, typename T3, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE, const uint32_t COUNT_PAD>
__aicore__ inline void AvgPool3DGradNDHWC<T1, T3, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>::Process()
{
    if (blockIdx_ >= tilingData_->usedCoreNum) {
        return;
    }
    for (int64_t loopNum = 0; loopNum < curCoreProcessNum_; loopNum++) {
        ScalarCompute(loopNum);
        ProcessPerLoop();
    }
}

template <typename T1, typename T3, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE, const uint32_t COUNT_PAD>
__aicore__ inline void AvgPool3DGradNDHWC<T1, T3, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>::ScalarCompute(int64_t loopNum)
{
    int64_t baseBlockIdx = blockIdx_ * tilingData_->normalCoreProcessNum + loopNum;
    nAxisIndex_ = baseBlockIdx /
                  (tilingData_->dOutputOuter * tilingData_->hOutputOuter * tilingData_->wOutputOuter *
                   tilingData_->cOutputOuter);
    nOutputActual_ = (nAxisIndex_ == tilingData_->nOutputOuter - 1) ? tilingData_->nOutputTail :
                                                                      tilingData_->nOutputInner;

    int64_t tempNTail = baseBlockIdx %
                        (tilingData_->dOutputOuter * tilingData_->hOutputOuter * tilingData_->wOutputOuter *
                         tilingData_->cOutputOuter);
    cAxisIndex_ = tempNTail / (tilingData_->dOutputOuter * tilingData_->hOutputOuter * tilingData_->wOutputOuter);
    cOutputActual_ = (cAxisIndex_ == tilingData_->cOutputOuter - 1) ? tilingData_->cOutputTail :
                                                                      tilingData_->cOutputInner;
    cOutputAligned_ = (cOutputActual_ + MAX_DATA_NUM_IN_ONE_BLOCK - 1) / MAX_DATA_NUM_IN_ONE_BLOCK *
                      MAX_DATA_NUM_IN_ONE_BLOCK;

    int64_t tempCTail = tempNTail %
                        (tilingData_->dOutputOuter * tilingData_->hOutputOuter * tilingData_->wOutputOuter);
    dAxisIndex_ = tempCTail / (tilingData_->hOutputOuter * tilingData_->wOutputOuter);
    dOutputActual_ = (dAxisIndex_ == tilingData_->dOutputOuter - 1) ? tilingData_->dOutputTail :
                                                                      tilingData_->dOutputInner;

    int64_t tempDTail = tempCTail % (tilingData_->hOutputOuter * tilingData_->wOutputOuter);
    hAxisIndex_ = tempDTail / tilingData_->wOutputOuter;
    hOutputActual_ = (hAxisIndex_ == tilingData_->hOutputOuter - 1) ? tilingData_->hOutputTail :
                                                                      tilingData_->hOutputInner;

    wAxisIndex_ = tempDTail % tilingData_->wOutputOuter;
    wOutputActual_ = (wAxisIndex_ == tilingData_->wOutputOuter - 1) ? tilingData_->wOutputTail :
                                                                      tilingData_->wOutputInner;

    dGradStart_ = PStart(dAxisIndex_ * tilingData_->dOutputInner, tilingData_->padFront, tilingData_->dKernel,
                         tilingData_->dStride);
    int64_t dGradEnd = PEnd(dAxisIndex_ * tilingData_->dOutputInner + dOutputActual_ - 1, tilingData_->padFront,
                            tilingData_->dStride, tilingData_->dGrad);
    hGradStart_ = PStart(hAxisIndex_ * tilingData_->hOutputInner, tilingData_->padTop, tilingData_->hKernel,
                         tilingData_->hStride);
    int64_t hGradEnd = PEnd(hAxisIndex_ * tilingData_->hOutputInner + hOutputActual_ - 1, tilingData_->padTop,
                            tilingData_->hStride, tilingData_->hGrad);
    wGradStart_ = PStart(wAxisIndex_ * tilingData_->wOutputInner, tilingData_->padLeft, tilingData_->wKernel,
                         tilingData_->wStride);
    int64_t wGradEnd = PEnd(wAxisIndex_ * tilingData_->wOutputInner + wOutputActual_ - 1, tilingData_->padLeft,
                            tilingData_->wStride, tilingData_->wGrad);

    dGradActual_ = dGradEnd - dGradStart_;
    hGradActual_ = hGradEnd - hGradStart_;
    wGradActual_ = wGradEnd - wGradStart_;

    curDProBatchSize_ = tilingData_->dProBatchSize > dGradActual_ ? dGradActual_ : tilingData_->dProBatchSize;
    curHProBatchSize_ = tilingData_->hProBatchSize > hGradActual_ ? hGradActual_ : tilingData_->hProBatchSize;
    curWProBatchSize_ = tilingData_->wProBatchSize > wGradActual_ ? wGradActual_ : tilingData_->wProBatchSize;

    nOutputGradOffset_ = nAxisIndex_ * tilingData_->nOutputInner * gradPlaneSize_ * tilingData_->cOutput;
}

template <typename T1, typename T3, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE, const uint32_t COUNT_PAD>
__aicore__ inline void AvgPool3DGradNDHWC<T1, T3, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>::ProcessPerLoop()
{
    if (dGradActual_ <= 0 || hGradActual_ <= 0 || wGradActual_ <= 0) {
        ProcessNoGradBlock();
        return;
    }
    CopyIn();
    Compute();
    CopyOut();
}

template <typename T1, typename T3, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE, const uint32_t COUNT_PAD>
__aicore__ inline void AvgPool3DGradNDHWC<T1, T3, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>::CopyIn()
{
    LocalTensor<T1> gradLocal = gradQue_.AllocTensor<T1>();
    int64_t gradGmOffset = nOutputGradOffset_ +
                           (dGradStart_ * tilingData_->hGrad * tilingData_->wGrad +
                            hGradStart_ * tilingData_->wGrad + wGradStart_) * tilingData_->cOutput +
                           cAxisIndex_ * tilingData_->cOutputInner;

    // Copy [nOutput x dGrad x hGrad x wGradAligned x cOutputAligned] grad block.
    LoopModeParams loopModeParams;
    loopModeParams.loop1Size = dGradActual_ * hGradActual_;
    loopModeParams.loop2Size = nOutputActual_;
    loopModeParams.loop1SrcStride = tilingData_->wGrad * tilingData_->cOutput * sizeof(T1);
    loopModeParams.loop2SrcStride = gradPlaneSize_ * tilingData_->cOutput * sizeof(T1);
    loopModeParams.loop1DstStride = wGradActual_ * cOutputAligned_ * sizeof(T1);
    loopModeParams.loop2DstStride = dGradActual_ * hGradActual_ * wGradActual_ * cOutputAligned_ * sizeof(T1);
    SetLoopModePara(loopModeParams, DataCopyMVType::OUT_TO_UB);

    DataCopyExtParams copyParams = {static_cast<uint16_t>(wGradActual_),
                                    static_cast<uint32_t>(cOutputActual_ * sizeof(T1)),
                                    static_cast<uint32_t>((tilingData_->cOutput - cOutputActual_) * sizeof(T1)),
                                    static_cast<uint32_t>(0), static_cast<uint32_t>(0)};
    DataCopyPad(gradLocal, gradGm_[gradGmOffset], copyParams, {false, 0, 0, 0});
    ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
    gradQue_.EnQue(gradLocal);
}

template <typename T1, typename T3, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE, const uint32_t COUNT_PAD>
__aicore__ inline void AvgPool3DGradNDHWC<T1, T3, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>::Compute()
{
    uint32_t calCount = static_cast<uint32_t>(tilingData_->outputBufferSize) / sizeof(computeType);
    LocalTensor<computeType> yLocal = outputQue_.AllocTensor<computeType>();
    Duplicate(yLocal, computeType(0), calCount);

    LocalTensor<T1> gradLocal = gradQue_.DeQue<T1>();
    __local_mem__ computeType* yAddr = (__local_mem__ computeType*)yLocal.GetPhyAddr();
    __local_mem__ T1* gradAddr = (__local_mem__ T1*)gradLocal.GetPhyAddr();
    LocalTensor<uint32_t> helpTensor = helpBuf_.Get<uint32_t>();
    __local_mem__ uint32_t* helpAddr = (__local_mem__ uint32_t*)helpTensor.GetPhyAddr();
    LocalTensor<T3> helpTensorT3 = helpBufT3_.Get<T3>();
    __local_mem__ T3* helpAddrT3 = (__local_mem__ T3*)helpTensorT3.GetPhyAddr();

    uint16_t computeSize = static_cast<uint16_t>(V_REG_SIZE) / sizeof(float);
    uint16_t concurrencyCount = computeSize / static_cast<uint16_t>(cOutputAligned_);
    if (concurrencyCount < 2) {
        ConCProcVF<AscendC::MicroAPI::RegTraitNumOne>(yAddr, gradAddr);
    } else {
        uint32_t wFullBatchCount = wGradActual_ / curWProBatchSize_;
        uint16_t dConcurrentCount = concurrencyCount / static_cast<uint16_t>(wFullBatchCount);
        if (dConcurrentCount < 2) {
            if constexpr (std::is_same<T3, int64_t>::value) {
                ConCMergeWProcVF<AscendC::MicroAPI::RegTraitNumTwo>(yAddr, gradAddr, helpAddr, helpAddrT3);
            } else {
                ConCMergeWProcVF<AscendC::MicroAPI::RegTraitNumOne>(yAddr, gradAddr, helpAddr, helpAddrT3);
            }
        } else {
            uint16_t hFullBatchCount = static_cast<uint16_t>(hGradActual_) / curHProBatchSize_;
            uint16_t hConcurrentCount = dConcurrentCount / hFullBatchCount;
            if (hConcurrentCount < 2) {
                if constexpr (std::is_same<T3, int64_t>::value) {
                    ConCMergeDWProcVF<AscendC::MicroAPI::RegTraitNumTwo>(yAddr, gradAddr, helpAddr, helpAddrT3);
                } else {
                    ConCMergeDWProcVF<AscendC::MicroAPI::RegTraitNumOne>(yAddr, gradAddr, helpAddr, helpAddrT3);
                }
            } else {
                if constexpr (std::is_same<T3, int64_t>::value) {
                    ConCMergeHWProcVF<AscendC::MicroAPI::RegTraitNumTwo>(yAddr, gradAddr, helpAddr, helpAddrT3);
                } else {
                    ConCMergeHWProcVF<AscendC::MicroAPI::RegTraitNumOne>(yAddr, gradAddr, helpAddr, helpAddrT3);
                }
            }
        }
    }

    if constexpr (std::negation<std::is_same<T1, float>>::value) {
        Cast(yLocal.ReinterpretCast<T1>(), yLocal, RoundMode::CAST_RINT, calCount);
    }
    outputQue_.EnQue(yLocal);
    gradQue_.FreeTensor(gradLocal);
}

template <typename T1, typename T3, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE, const uint32_t COUNT_PAD>
__aicore__ inline void AvgPool3DGradNDHWC<T1, T3, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>::CopyOut()
{
    LocalTensor<computeType> yLocal = outputQue_.DeQue<computeType>();
    LocalTensor<T1> yOut = yLocal.ReinterpretCast<T1>();

    int64_t outputGmOffset = (nAxisIndex_ * tilingData_->nOutputInner * outputPlaneSize_ * tilingData_->cOutput) +
                             (dAxisIndex_ * tilingData_->dOutputInner * tilingData_->hOutput * tilingData_->wOutput *
                              tilingData_->cOutput) +
                             (hAxisIndex_ * tilingData_->hOutputInner * tilingData_->wOutput * tilingData_->cOutput) +
                             (wAxisIndex_ * tilingData_->wOutputInner * tilingData_->cOutput) +
                             (cAxisIndex_ * tilingData_->cOutputInner);

    LoopModeParams loopModeParams;
    loopModeParams.loop1Size = dOutputActual_ * hOutputActual_;
    loopModeParams.loop2Size = nOutputActual_;
    loopModeParams.loop1SrcStride = wOutputActual_ * cOutputAligned_ * sizeof(T1);
    loopModeParams.loop2SrcStride = dOutputActual_ * hOutputActual_ * wOutputActual_ * cOutputAligned_ * sizeof(T1);
    loopModeParams.loop1DstStride = tilingData_->wOutput * tilingData_->cOutput * sizeof(T1);
    loopModeParams.loop2DstStride = tilingData_->dOutput * tilingData_->hOutput * tilingData_->wOutput *
                                    tilingData_->cOutput * sizeof(T1);
    SetLoopModePara(loopModeParams, DataCopyMVType::UB_TO_OUT);

    DataCopyExtParams copyParams = {static_cast<uint16_t>(wOutputActual_),
                                    static_cast<uint32_t>(cOutputActual_ * sizeof(T1)),
                                    static_cast<uint32_t>(0),
                                    static_cast<uint32_t>((tilingData_->cOutput - cOutputActual_) * sizeof(T1)),
                                    static_cast<uint32_t>(0)};
    DataCopyPad(yGm_[outputGmOffset], yOut, copyParams, {false, 0, 0, 0});
    ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
    outputQue_.FreeTensor(yLocal);
}

template <typename T1, typename T3, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE, const uint32_t COUNT_PAD>
__aicore__ inline void AvgPool3DGradNDHWC<T1, T3, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>::ProcessNoGradBlock()
{
    uint32_t calcCount = static_cast<uint32_t>(tilingData_->outputBufferSize) / sizeof(T1);
    LocalTensor<T1> yLocal = outputQue_.AllocTensor<T1>();
    Duplicate(yLocal, static_cast<T1>(0), calcCount);
    outputQue_.EnQue(yLocal);
    CopyOut();
}

// ConCProcVF: per-point path, C-channel contiguous (C too wide for vector concurrency).
template <typename T1, typename T3, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE, const uint32_t COUNT_PAD>
template <const MicroAPI::RegTrait& Trait>
__aicore__ inline void AvgPool3DGradNDHWC<T1, T3, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>::ConCProcVF(
    __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr)
{
    int64_t dOutput = tilingData_->dOutput;
    int64_t hOutput = tilingData_->hOutput;
    int64_t wOutput = tilingData_->wOutput;
    uint16_t nOutputActual = static_cast<uint16_t>(nOutputActual_);
    int64_t dOutputActual = dOutputActual_;
    int64_t hOutputActual = hOutputActual_;
    int64_t wOutputActual = wOutputActual_;
    int64_t curDIndex = dAxisIndex_ * tilingData_->dOutputInner;
    int64_t curHIndex = hAxisIndex_ * tilingData_->hOutputInner;
    int64_t curWIndex = wAxisIndex_ * tilingData_->wOutputInner;
    uint16_t dGradActual = static_cast<uint16_t>(dGradActual_);
    uint16_t hGradActual = static_cast<uint16_t>(hGradActual_);
    uint16_t wGradActual = static_cast<uint16_t>(wGradActual_);
    uint16_t cOutputAligned = static_cast<uint16_t>(cOutputAligned_);
    uint16_t cOutputActual = static_cast<uint16_t>(cOutputActual_);
    uint16_t kD = static_cast<uint16_t>(tilingData_->dKernel);
    uint16_t kH = static_cast<uint16_t>(tilingData_->hKernel);
    uint16_t kW = static_cast<uint16_t>(tilingData_->wKernel);
    uint16_t padD = static_cast<uint16_t>(tilingData_->padFront);
    uint16_t padH = static_cast<uint16_t>(tilingData_->padTop);
    uint16_t padW = static_cast<uint16_t>(tilingData_->padLeft);
    uint16_t padBackD = static_cast<uint16_t>(tilingData_->padBack);
    uint16_t padDownH = static_cast<uint16_t>(tilingData_->padBottom);
    uint16_t padRightW = static_cast<uint16_t>(tilingData_->padRight);
    int32_t divisorOverride = static_cast<int32_t>(tilingData_->divisorOverride);
    uint32_t dGradActualStart = static_cast<uint32_t>(dGradStart_);
    uint32_t hGradActualStart = static_cast<uint32_t>(hGradStart_);
    uint32_t wGradActualStart = static_cast<uint32_t>(wGradStart_);
    uint32_t strideD = static_cast<uint32_t>(tilingData_->dStride);
    uint32_t strideH = static_cast<uint32_t>(tilingData_->hStride);
    uint32_t strideW = static_cast<uint32_t>(tilingData_->wStride);

    uint16_t computeSizeFP32 = V_REG_SIZE / sizeof(float);
    uint16_t cRepeatimes = cOutputActual / computeSizeFP32;
    uint16_t cRemain = cOutputActual - cRepeatimes * computeSizeFP32;
    uint16_t cRemainLoopTimes = cRemain == 0 ? 0 : 1;

    for (uint16_t nIdx = 0; nIdx < nOutputActual; ++nIdx) {
        uint32_t nOffset = nIdx * dOutputActual * hOutputActual * wOutputActual * cOutputAligned;
        for (uint16_t dIdx = 0; dIdx < dGradActual; ++dIdx) {
            T3 dGradOffsetT = dIdx + dGradActualStart;
            int32_t dIndex = static_cast<int32_t>(dGradOffsetT * strideD - curDIndex - padD);
            int32_t dkStart = dIndex > 0 ? 0 : (-dIndex);
            int32_t dkEnd = (dOutputActual - dIndex) > kD ? kD : (dOutputActual - dIndex);
            for (uint16_t hIdx = 0; hIdx < hGradActual; ++hIdx) {
                T3 hGradOffsetT = hIdx + hGradActualStart;
                int32_t hIndex = static_cast<int32_t>(hGradOffsetT * strideH - curHIndex - padH);
                int32_t hkStart = hIndex > 0 ? 0 : (-hIndex);
                int32_t hkEnd = (hOutputActual - hIndex) > kH ? kH : (hOutputActual - hIndex);
                for (uint16_t wIdx = 0; wIdx < wGradActual; ++wIdx) {
                    T3 wGradOffsetT = wIdx + wGradActualStart;
                    int32_t wIndex = static_cast<int32_t>(wGradOffsetT * strideW - curWIndex - padW);
                    int32_t wkStart = wIndex > 0 ? 0 : (-wIndex);
                    int32_t wkEnd = (wOutputActual - wIndex) > kW ? kW : (wOutputActual - wIndex);

                    __VEC_SCOPE__
                    {
                        AscendC::MicroAPI::RegTensor<T3, Trait> outWStart;
                        AscendC::MicroAPI::RegTensor<T3, Trait> outHStart;
                        AscendC::MicroAPI::RegTensor<T3, Trait> outDStart;
                        AscendC::MicroAPI::RegTensor<int32_t> divisorReg;
                        AscendC::MicroAPI::Duplicate(outDStart, T3(dGradOffsetT * strideD));
                        AscendC::MicroAPI::Duplicate(outHStart, T3(hGradOffsetT * strideH));
                        AscendC::MicroAPI::Duplicate(outWStart, T3(wGradOffsetT * strideW));
                        AscendC::MicroAPI::RegTensor<T3, Trait> zeroConstRegT;
                        AscendC::MicroAPI::Duplicate(zeroConstRegT, T3(0));

                        for (uint16_t cIdx = 0; cIdx < cRepeatimes; ++cIdx) {
                            uint32_t cOffset = cIdx * computeSizeFP32;
                            uint32_t gradOffset =
                                ((nIdx * dGradActual + dIdx) * hGradActual + hIdx) * wGradActual * cOutputAligned +
                                wIdx * cOutputAligned + cOffset;
                            GenDivisor3D<T3, Trait, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>(
                                divisorReg, outDStart, outHStart, outWStart, zeroConstRegT, dOutput, hOutput, wOutput,
                                padD, padH, padW, padBackD, padDownH, padRightW, kD, kH, kW, divisorOverride,
                                uint32_t(computeSizeFP32));
                            DoSingleCNhwc<T1, T3, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>(
                                yAddr, gradAddr, gradOffset, computeSizeFP32, dOutputActual, hOutputActual,
                                wOutputActual, cOutputAligned, cOffset, nOffset, dkStart, dkEnd, hkStart, hkEnd,
                                wkStart, wkEnd, divisorReg, dIndex, hIndex, wIndex);
                        }
                        for (uint16_t cIdx = 0; cIdx < cRemainLoopTimes; ++cIdx) {
                            uint32_t cOffset = cRepeatimes * computeSizeFP32;
                            uint32_t gradOffset =
                                ((nIdx * dGradActual + dIdx) * hGradActual + hIdx) * wGradActual * cOutputAligned +
                                wIdx * cOutputAligned + cOffset;
                            GenDivisor3D<T3, Trait, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>(
                                divisorReg, outDStart, outHStart, outWStart, zeroConstRegT, dOutput, hOutput, wOutput,
                                padD, padH, padW, padBackD, padDownH, padRightW, kD, kH, kW, divisorOverride,
                                uint32_t(cRemain));
                            DoSingleCNhwc<T1, T3, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>(
                                yAddr, gradAddr, gradOffset, cRemain, dOutputActual, hOutputActual, wOutputActual,
                                cOutputAligned, cOffset, nOffset, dkStart, dkEnd, hkStart, hkEnd, wkStart, wkEnd,
                                divisorReg, dIndex, hIndex, wIndex);
                        }
                    }
                }
            }
        }
    }
}

// ConCMergeWProcVF: W x C concurrency (D/H scalar), modeled on v2 NHWC ConCMergeWProcVF + D loop.
template <typename T1, typename T3, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE, const uint32_t COUNT_PAD>
template <const MicroAPI::RegTrait& Trait>
__aicore__ inline void AvgPool3DGradNDHWC<T1, T3, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>::ConCMergeWProcVF(
    __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ uint32_t* helpAddr,
    __local_mem__ T3* helpAddrT3)
{
    int64_t dOutput = tilingData_->dOutput;
    int64_t hOutput = tilingData_->hOutput;
    int64_t wOutput = tilingData_->wOutput;
    uint16_t cOutputActual = static_cast<uint16_t>(cOutputActual_);
    uint16_t cOutputAligned = static_cast<uint16_t>(cOutputAligned_);
    uint16_t nOutputActual = static_cast<uint16_t>(nOutputActual_);
    int64_t dOutputActual = dOutputActual_;
    int64_t hOutputActual = hOutputActual_;
    int64_t wOutputActual = wOutputActual_;
    int64_t curDIndex = dAxisIndex_ * tilingData_->dOutputInner;
    int64_t curHIndex = hAxisIndex_ * tilingData_->hOutputInner;
    int64_t curWIndex = wAxisIndex_ * tilingData_->wOutputInner;
    uint16_t dGradActual = static_cast<uint16_t>(dGradActual_);
    uint16_t hGradActual = static_cast<uint16_t>(hGradActual_);
    uint16_t wGradActual = static_cast<uint16_t>(wGradActual_);
    uint32_t dGradActualStart = static_cast<uint32_t>(dGradStart_);
    uint32_t hGradActualStart = static_cast<uint32_t>(hGradStart_);
    uint32_t wGradActualStart = static_cast<uint32_t>(wGradStart_);
    int32_t divisorOverride = static_cast<int32_t>(tilingData_->divisorOverride);

    uint16_t kD = static_cast<uint16_t>(tilingData_->dKernel);
    uint16_t kH = static_cast<uint16_t>(tilingData_->hKernel);
    uint16_t kW = static_cast<uint16_t>(tilingData_->wKernel);
    uint16_t padD = static_cast<uint16_t>(tilingData_->padFront);
    uint16_t padH = static_cast<uint16_t>(tilingData_->padTop);
    uint16_t padW = static_cast<uint16_t>(tilingData_->padLeft);
    uint16_t padBackD = static_cast<uint16_t>(tilingData_->padBack);
    uint16_t padDownH = static_cast<uint16_t>(tilingData_->padBottom);
    uint16_t padRightW = static_cast<uint16_t>(tilingData_->padRight);
    uint32_t strideD = static_cast<uint32_t>(tilingData_->dStride);
    uint32_t strideH = static_cast<uint32_t>(tilingData_->hStride);
    uint32_t strideW = static_cast<uint32_t>(tilingData_->wStride);
    uint16_t wProBatchSize = curWProBatchSize_;
    uint16_t dProBatchSize = curDProBatchSize_;
    uint32_t wFullBatchCount = wGradActual / wProBatchSize;

    uint16_t computeSizeFp32 = static_cast<uint16_t>(V_REG_SIZE) / sizeof(float);
    uint16_t concurrencyCount = computeSizeFp32 / cOutputActual;
    uint16_t repeatimes = wFullBatchCount / concurrencyCount;
    uint32_t wRemain = wGradActual - repeatimes * wProBatchSize * concurrencyCount;
    uint32_t wRemainBatch = wRemain / wProBatchSize;
    uint16_t wRemainTail = wRemain % wProBatchSize;
    uint32_t mask0 = concurrencyCount * cOutputActual;
    uint32_t mask1 = wRemainBatch * cOutputActual;
    uint32_t mask2 = 1 * cOutputActual;

    for (uint16_t nIdx = 0; nIdx < nOutputActual; ++nIdx) {
        uint32_t nOffset = nIdx * dOutputActual * hOutputActual * wOutputActual * cOutputAligned;
        uint32_t nGradOffset = nIdx * dGradActual * hGradActual * wGradActual * cOutputAligned;
        for (uint16_t dIdx = 0; dIdx < dGradActual; ++dIdx) {
            T3 dGradOffsetT = dIdx + dGradActualStart;
            int32_t dIndex = static_cast<int32_t>(dGradOffsetT * strideD - curDIndex - padD);
            int32_t dkStart = dIndex > 0 ? 0 : (-dIndex);
            int32_t dkEnd = (dOutputActual - dIndex) > kD ? kD : (dOutputActual - dIndex);
            for (uint16_t hIdx = 0; hIdx < hGradActual; ++hIdx) {
                T3 hGradOffsetT = hIdx + hGradActualStart;
                int32_t hIndex = static_cast<int32_t>(hGradOffsetT * strideH - curHIndex - padH);
                int32_t hkStart = hIndex > 0 ? 0 : (-hIndex);
                int32_t hkEnd = (hOutputActual - hIndex) > kH ? kH : (hOutputActual - hIndex);

                __VEC_SCOPE__
                {
                    AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
                    AscendC::MicroAPI::RegTensor<T3, Trait> initialWRegIdx;
                    AscendC::MicroAPI::MaskReg allMask =
                        AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                    AscendC::MicroAPI::MaskReg allMaskT3 =
                        AscendC::MicroAPI::CreateMask<T3, AscendC::MicroAPI::MaskPattern::ALL, Trait>();
                    GenInitial3DIndices((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndex, wProBatchSize, 1,
                                        wGradActual, wFullBatchCount, cOutputActual, cOutputAligned);
                    GenRepeatIndices<T3, Trait>(initialWRegIdx, wProBatchSize, cOutputActual);
                    AscendC::MicroAPI::DataCopy(helpAddr, initialRegIndex, allMask);
                    AscendC::MicroAPI::DataCopy(helpAddrT3, initialWRegIdx, allMaskT3);
                }

                for (uint16_t wRepeatIdx = 0; wRepeatIdx < repeatimes; wRepeatIdx++) {
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                        __VEC_SCOPE__
                        {
                            AscendC::MicroAPI::RegTensor<int32_t> zeroConstReg;
                            AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
                            AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
                            AscendC::MicroAPI::RegTensor<int32_t> dMaxReg;
                            if constexpr (IS_CHECK_RANGE == 1) {
                                AscendC::MicroAPI::Duplicate(zeroConstReg, int32_t(0));
                                AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wOutputActual));
                                AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hOutputActual));
                                AscendC::MicroAPI::Duplicate(dMaxReg, int32_t(dOutputActual));
                            }
                            AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
                            AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                            AscendC::MicroAPI::RegTensor<int32_t> wIndexReg;
                            AscendC::MicroAPI::RegTensor<int32_t> hIndexReg;
                            AscendC::MicroAPI::RegTensor<int32_t> dIndexReg;
                            AscendC::MicroAPI::RegTensor<int32_t> divisorReg;
                            AscendC::MicroAPI::RegTensor<T3, Trait> initialWRegIdx;
                            AscendC::MicroAPI::RegTensor<T3, Trait> tmplWRegIdx;
                            AscendC::MicroAPI::RegTensor<T3, Trait> outWStart;
                            AscendC::MicroAPI::RegTensor<T3, Trait> outHStart;
                            AscendC::MicroAPI::RegTensor<T3, Trait> outDStart;
                            AscendC::MicroAPI::RegTensor<T3, Trait> zeroConstRegT;
                            if constexpr (COUNT_PAD == 0) {
                                AscendC::MicroAPI::Duplicate(zeroConstRegT, T3(0));
                            }
                            AscendC::MicroAPI::MaskReg allMask =
                                AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                            AscendC::MicroAPI::MaskReg allMaskT3 =
                                AscendC::MicroAPI::CreateMask<T3, AscendC::MicroAPI::MaskPattern::ALL, Trait>();
                            AscendC::MicroAPI::DataCopy(initialRegIndex, helpAddr);
                            AscendC::MicroAPI::DataCopy(initialWRegIdx, helpAddrT3);

                            T3 wGradOffset = wBatchIdx + wRepeatIdx * concurrencyCount * wProBatchSize + wGradActualStart;
                            uint32_t offset = (wBatchIdx + wRepeatIdx * concurrencyCount * wProBatchSize +
                                               (dIdx * hGradActual + hIdx) * wGradActual) *
                                                  cOutputAligned +
                                              nGradOffset;
                            AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMask);
                            ComputeOutRegStart<T3, Trait>(outWStart, initialWRegIdx, wGradOffset, strideW);
                            AscendC::MicroAPI::Adds(tmplWRegIdx, initialWRegIdx, wGradOffset, allMaskT3);
                            ComputeOutWHIndex<T3, Trait>(wIndexReg, outWStart, curWIndex, padW, cOutputAligned, mask0);
                            AscendC::MicroAPI::Duplicate(outHStart, static_cast<T3>(hGradOffsetT * strideH));
                            AscendC::MicroAPI::Duplicate(outDStart, static_cast<T3>(dGradOffsetT * strideD));
                            AscendC::MicroAPI::Duplicate((AscendC::MicroAPI::RegTensor<int32_t>&)hIndexReg,
                                                         static_cast<int32_t>(hIndex));
                            AscendC::MicroAPI::Duplicate((AscendC::MicroAPI::RegTensor<int32_t>&)dIndexReg,
                                                         static_cast<int32_t>(dIndex));
                            GenDivisor3D<T3, Trait, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>(
                                divisorReg, outDStart, outHStart, outWStart, zeroConstRegT, dOutput, hOutput, wOutput,
                                padD, padH, padW, padBackD, padDownH, padRightW, kD, kH, kW, divisorOverride, mask0);
                            DoMulCNhwc<T1, IS_CHECK_RANGE>(
                                yAddr, gradAddr, parallelRegIndex, mask0, nOffset, dOutputActual, hOutputActual,
                                wOutputActual, cOutputAligned, zeroConstReg, wMaxReg, hMaxReg, dMaxReg, kD, kH, kW,
                                divisorReg, wIndexReg, hIndexReg, dIndexReg, tmplWRegIdx);
                        }
                    }
                }

                // wRemainBatch
                for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                    __VEC_SCOPE__
                    {
                        AscendC::MicroAPI::RegTensor<int32_t> zeroConstReg;
                        AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
                        AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
                        AscendC::MicroAPI::RegTensor<int32_t> dMaxReg;
                        if constexpr (IS_CHECK_RANGE == 1) {
                            AscendC::MicroAPI::Duplicate(zeroConstReg, int32_t(0));
                            AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wOutputActual));
                            AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hOutputActual));
                            AscendC::MicroAPI::Duplicate(dMaxReg, int32_t(dOutputActual));
                        }
                        AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
                        AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                        AscendC::MicroAPI::RegTensor<int32_t> wIndexReg;
                        AscendC::MicroAPI::RegTensor<int32_t> hIndexReg;
                        AscendC::MicroAPI::RegTensor<int32_t> dIndexReg;
                        AscendC::MicroAPI::RegTensor<int32_t> divisorReg;
                        AscendC::MicroAPI::RegTensor<T3, Trait> initialWRegIdx;
                        AscendC::MicroAPI::RegTensor<T3, Trait> tmplWRegIdx;
                        AscendC::MicroAPI::RegTensor<T3, Trait> outWStart;
                        AscendC::MicroAPI::RegTensor<T3, Trait> outHStart;
                        AscendC::MicroAPI::RegTensor<T3, Trait> outDStart;
                        AscendC::MicroAPI::RegTensor<T3, Trait> zeroConstRegT;
                        if constexpr (COUNT_PAD == 0) {
                            AscendC::MicroAPI::Duplicate(zeroConstRegT, T3(0));
                        }
                        AscendC::MicroAPI::MaskReg allMask =
                            AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                        AscendC::MicroAPI::MaskReg allMaskT3 =
                            AscendC::MicroAPI::CreateMask<T3, AscendC::MicroAPI::MaskPattern::ALL, Trait>();
                        AscendC::MicroAPI::DataCopy(initialRegIndex, helpAddr);
                        AscendC::MicroAPI::DataCopy(initialWRegIdx, helpAddrT3);
                        T3 wGradOffset = wBatchIdx + repeatimes * concurrencyCount * wProBatchSize + wGradActualStart;
                        uint32_t offset = (wBatchIdx + repeatimes * concurrencyCount * wProBatchSize +
                                           (dIdx * hGradActual + hIdx) * wGradActual) *
                                              cOutputAligned +
                                          nGradOffset;
                        AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMask);
                        AscendC::MicroAPI::Adds(tmplWRegIdx, initialWRegIdx, wGradOffset, allMaskT3);
                        AscendC::MicroAPI::Duplicate(outWStart, static_cast<T3>(wGradOffset * strideW));
                        ComputeOutWHIndex<T3, Trait>(wIndexReg, outWStart, curWIndex, padW, cOutputAligned, mask1);
                        AscendC::MicroAPI::Duplicate(outHStart, static_cast<T3>(hGradOffsetT * strideH));
                        AscendC::MicroAPI::Duplicate(outDStart, static_cast<T3>(dGradOffsetT * strideD));
                        AscendC::MicroAPI::Duplicate((AscendC::MicroAPI::RegTensor<int32_t>&)hIndexReg,
                                                     static_cast<int32_t>(hIndex));
                        AscendC::MicroAPI::Duplicate((AscendC::MicroAPI::RegTensor<int32_t>&)dIndexReg,
                                                     static_cast<int32_t>(dIndex));
                        GenDivisor3D<T3, Trait, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>(
                            divisorReg, outDStart, outHStart, outWStart, zeroConstRegT, dOutput, hOutput, wOutput,
                            padD, padH, padW, padBackD, padDownH, padRightW, kD, kH, kW, divisorOverride, mask1);
                        DoMulCNhwc<T1, IS_CHECK_RANGE>(
                            yAddr, gradAddr, parallelRegIndex, mask1, nOffset, dOutputActual, hOutputActual,
                            wOutputActual, cOutputAligned, zeroConstReg, wMaxReg, hMaxReg, dMaxReg, kD, kH, kW,
                            divisorReg, wIndexReg, hIndexReg, dIndexReg, tmplWRegIdx);
                    }
                }
                // wRemainTail
                for (uint16_t wTailIdx = 0; wTailIdx < wRemainTail; wTailIdx++) {
                    __VEC_SCOPE__
                    {
                        AscendC::MicroAPI::RegTensor<int32_t> zeroConstReg;
                        AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
                        AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
                        AscendC::MicroAPI::RegTensor<int32_t> dMaxReg;
                        if constexpr (IS_CHECK_RANGE == 1) {
                            AscendC::MicroAPI::Duplicate(zeroConstReg, int32_t(0));
                            AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wOutputActual));
                            AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hOutputActual));
                            AscendC::MicroAPI::Duplicate(dMaxReg, int32_t(dOutputActual));
                        }
                        AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
                        AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                        AscendC::MicroAPI::RegTensor<int32_t> wIndexReg;
                        AscendC::MicroAPI::RegTensor<int32_t> hIndexReg;
                        AscendC::MicroAPI::RegTensor<int32_t> dIndexReg;
                        AscendC::MicroAPI::RegTensor<int32_t> divisorReg;
                        AscendC::MicroAPI::RegTensor<T3, Trait> tmplWRegIdx;
                        AscendC::MicroAPI::RegTensor<T3, Trait> outWStart;
                        AscendC::MicroAPI::RegTensor<T3, Trait> outHStart;
                        AscendC::MicroAPI::RegTensor<T3, Trait> outDStart;
                        AscendC::MicroAPI::RegTensor<T3, Trait> zeroConstRegT;
                        if constexpr (COUNT_PAD == 0) {
                            AscendC::MicroAPI::Duplicate(zeroConstRegT, T3(0));
                        }
                        AscendC::MicroAPI::MaskReg allMask =
                            AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                        AscendC::MicroAPI::DataCopy(initialRegIndex, helpAddr);
                        T3 wGradOffset = wTailIdx + wRemainBatch * wProBatchSize +
                                         repeatimes * concurrencyCount * wProBatchSize + wGradActualStart;
                        uint32_t offset = (wTailIdx + wRemainBatch * wProBatchSize +
                                           repeatimes * concurrencyCount * wProBatchSize +
                                           (dIdx * hGradActual + hIdx) * wGradActual) *
                                              cOutputAligned +
                                          nGradOffset;
                        AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMask);
                        AscendC::MicroAPI::Duplicate(outWStart, static_cast<T3>(wGradOffset * strideW));
                        ComputeOutWHIndex<T3, Trait>(wIndexReg, outWStart, curWIndex, padW, cOutputAligned, mask2);
                        AscendC::MicroAPI::Duplicate(outHStart, static_cast<T3>(hGradOffsetT * strideH));
                        AscendC::MicroAPI::Duplicate(outDStart, static_cast<T3>(dGradOffsetT * strideD));
                        AscendC::MicroAPI::Duplicate((AscendC::MicroAPI::RegTensor<int32_t>&)hIndexReg,
                                                     static_cast<int32_t>(hIndex));
                        AscendC::MicroAPI::Duplicate((AscendC::MicroAPI::RegTensor<int32_t>&)dIndexReg,
                                                     static_cast<int32_t>(dIndex));
                        AscendC::MicroAPI::Duplicate((AscendC::MicroAPI::RegTensor<int32_t>&)tmplWRegIdx,
                                                     static_cast<int32_t>(wGradOffset));
                        GenDivisor3D<T3, Trait, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>(
                            divisorReg, outDStart, outHStart, outWStart, zeroConstRegT, dOutput, hOutput, wOutput,
                            padD, padH, padW, padBackD, padDownH, padRightW, kD, kH, kW, divisorOverride, mask2);
                        DoMulCNhwc<T1, IS_CHECK_RANGE>(
                            yAddr, gradAddr, parallelRegIndex, mask2, nOffset, dOutputActual, hOutputActual,
                            wOutputActual, cOutputAligned, zeroConstReg, wMaxReg, hMaxReg, dMaxReg, kD, kH, kW,
                            divisorReg, wIndexReg, hIndexReg, dIndexReg, tmplWRegIdx);
                    }
                }
            }
        }
    }
}

// ConCMergeDWProcVF: D x W x C concurrency (N/H scalar), the extra 3D branch.
template <typename T1, typename T3, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE, const uint32_t COUNT_PAD>
template <const MicroAPI::RegTrait& Trait>
__aicore__ inline void AvgPool3DGradNDHWC<T1, T3, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>::ConCMergeDWProcVF(
    __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ uint32_t* helpAddr,
    __local_mem__ T3* helpAddrT3)
{
    int64_t dOutput = tilingData_->dOutput;
    int64_t hOutput = tilingData_->hOutput;
    int64_t wOutput = tilingData_->wOutput;
    uint16_t cOutputActual = static_cast<uint16_t>(cOutputActual_);
    uint16_t cOutputAligned = static_cast<uint16_t>(cOutputAligned_);
    uint16_t nOutputActual = static_cast<uint16_t>(nOutputActual_);
    int64_t dOutputActual = dOutputActual_;
    int64_t hOutputActual = hOutputActual_;
    int64_t wOutputActual = wOutputActual_;
    int64_t curDIndex = dAxisIndex_ * tilingData_->dOutputInner;
    int64_t curHIndex = hAxisIndex_ * tilingData_->hOutputInner;
    int64_t curWIndex = wAxisIndex_ * tilingData_->wOutputInner;
    uint16_t dGradActual = static_cast<uint16_t>(dGradActual_);
    uint16_t hGradActual = static_cast<uint16_t>(hGradActual_);
    uint16_t wGradActual = static_cast<uint16_t>(wGradActual_);
    uint32_t dGradActualStart = static_cast<uint32_t>(dGradStart_);
    uint32_t hGradActualStart = static_cast<uint32_t>(hGradStart_);
    uint32_t wGradActualStart = static_cast<uint32_t>(wGradStart_);
    int32_t divisorOverride = static_cast<int32_t>(tilingData_->divisorOverride);

    uint16_t kD = static_cast<uint16_t>(tilingData_->dKernel);
    uint16_t kH = static_cast<uint16_t>(tilingData_->hKernel);
    uint16_t kW = static_cast<uint16_t>(tilingData_->wKernel);
    uint16_t padD = static_cast<uint16_t>(tilingData_->padFront);
    uint16_t padH = static_cast<uint16_t>(tilingData_->padTop);
    uint16_t padW = static_cast<uint16_t>(tilingData_->padLeft);
    uint16_t padBackD = static_cast<uint16_t>(tilingData_->padBack);
    uint16_t padDownH = static_cast<uint16_t>(tilingData_->padBottom);
    uint16_t padRightW = static_cast<uint16_t>(tilingData_->padRight);
    uint32_t strideD = static_cast<uint32_t>(tilingData_->dStride);
    uint32_t strideH = static_cast<uint32_t>(tilingData_->hStride);
    uint32_t strideW = static_cast<uint32_t>(tilingData_->wStride);
    uint16_t wProBatchSize = curWProBatchSize_;
    uint16_t dProBatchSize = curDProBatchSize_;
    uint16_t hProBatchSize = curHProBatchSize_;
    uint32_t wFullBatchCount = wGradActual / wProBatchSize;
    uint16_t dFullBatchCount = dGradActual / dProBatchSize;

    uint16_t computeSizeFp32 = static_cast<uint16_t>(V_REG_SIZE) / sizeof(float);
    uint16_t concurrencyCount = computeSizeFp32 / cOutputActual;
    uint16_t dConcurrentCount = concurrencyCount / wFullBatchCount;
    uint16_t blockConcurrentCount = dFullBatchCount / dConcurrentCount;
    uint16_t dRemain = dGradActual - blockConcurrentCount * dConcurrentCount * dProBatchSize;
    uint16_t dRemainBatchCount = dRemain / dProBatchSize;
    uint16_t dRemainTail = dRemain - dRemainBatchCount * dProBatchSize;
    uint32_t mask0 = wFullBatchCount * dConcurrentCount * cOutputActual;
    uint32_t mask1 = wFullBatchCount * dRemainBatchCount * cOutputActual;
    uint32_t mask2 = wFullBatchCount * 1 * cOutputActual;

    for (uint16_t nIdx = 0; nIdx < nOutputActual; ++nIdx) {
        uint32_t nOffset = nIdx * dOutputActual * hOutputActual * wOutputActual * cOutputAligned;
        uint32_t nGradOffset = nIdx * dGradActual * hGradActual * wGradActual * cOutputAligned;
        for (uint16_t hIdx = 0; hIdx < hGradActual; ++hIdx) {
            T3 hGradOffsetT = hIdx + hGradActualStart;
            int32_t hIndex = static_cast<int32_t>(hGradOffsetT * strideH - curHIndex - padH);
            int32_t hkStart = hIndex > 0 ? 0 : (-hIndex);
            int32_t hkEnd = (hOutputActual - hIndex) > kH ? kH : (hOutputActual - hIndex);

            __VEC_SCOPE__
            {
                AscendC::MicroAPI::RegTensor<uint32_t> initial3DRegIndex;
                AscendC::MicroAPI::RegTensor<T3, Trait> initial3DRegWIdx;
                AscendC::MicroAPI::RegTensor<T3, Trait> initial3DRegDIdx;
                AscendC::MicroAPI::MaskReg allMask =
                    AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                AscendC::MicroAPI::MaskReg allMaskT3 =
                    AscendC::MicroAPI::CreateMask<T3, AscendC::MicroAPI::MaskPattern::ALL, Trait>();
                GenInitial3DIndices((AscendC::MicroAPI::RegTensor<int32_t>&)initial3DRegIndex, wProBatchSize, dProBatchSize,
                                    wGradActual, wFullBatchCount, dConcurrentCount, cOutputAligned);
                GenGatterIndex3D<T3, Trait>(initial3DRegWIdx, 0, wFullBatchCount, 0, dConcurrentCount, wProBatchSize);
                GenGatterIndex3D<T3, Trait>(initial3DRegDIdx, dProBatchSize, wFullBatchCount, 0, dConcurrentCount, 0);
                AscendC::MicroAPI::DataCopy(helpAddr, initial3DRegIndex, allMask);
                AscendC::MicroAPI::DataCopy(helpAddrT3, initial3DRegWIdx, allMaskT3);
                AscendC::MicroAPI::DataCopy(helpAddrT3 + INDEX_TWO * V_REG_SIZE / sizeof(T3), initial3DRegDIdx, allMaskT3);
            }

            for (uint16_t dBlockIdx = 0; dBlockIdx < blockConcurrentCount; ++dBlockIdx) {
                for (uint16_t dProBatchIdx = 0; dProBatchIdx < dProBatchSize; ++dProBatchIdx) {
                    __VEC_SCOPE__
                    {
                        AscendC::MicroAPI::RegTensor<int32_t> zeroConstReg;
                        AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
                        AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
                        AscendC::MicroAPI::RegTensor<int32_t> dMaxReg;
                        if constexpr (IS_CHECK_RANGE == 1) {
                            AscendC::MicroAPI::Duplicate(zeroConstReg, int32_t(0));
                            AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wOutputActual));
                            AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hOutputActual));
                            AscendC::MicroAPI::Duplicate(dMaxReg, int32_t(dOutputActual));
                        }
                        AscendC::MicroAPI::RegTensor<uint32_t> initial3DRegIndex;
                        AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                        AscendC::MicroAPI::RegTensor<int32_t> wIndexReg;
                        AscendC::MicroAPI::RegTensor<int32_t> hIndexReg;
                        AscendC::MicroAPI::RegTensor<int32_t> dIndexReg;
                        AscendC::MicroAPI::RegTensor<int32_t> divisorReg;
                        AscendC::MicroAPI::RegTensor<T3, Trait> initial3DRegWIdx;
                        AscendC::MicroAPI::RegTensor<T3, Trait> initial3DRegDIdx;
                        AscendC::MicroAPI::RegTensor<T3, Trait> tmplWRegIdx;
                        AscendC::MicroAPI::RegTensor<T3, Trait> outWStart;
                        AscendC::MicroAPI::RegTensor<T3, Trait> outHStart;
                        AscendC::MicroAPI::RegTensor<T3, Trait> outDStart;
                        AscendC::MicroAPI::RegTensor<T3, Trait> zeroConstRegT;
                        if constexpr (COUNT_PAD == 0) {
                            AscendC::MicroAPI::Duplicate(zeroConstRegT, T3(0));
                        }
                        AscendC::MicroAPI::MaskReg allMask =
                            AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                        AscendC::MicroAPI::MaskReg allMaskT3 =
                            AscendC::MicroAPI::CreateMask<T3, AscendC::MicroAPI::MaskPattern::ALL, Trait>();
                        AscendC::MicroAPI::DataCopy(initial3DRegIndex, helpAddr);
                        AscendC::MicroAPI::DataCopy(initial3DRegWIdx, helpAddrT3);
                        AscendC::MicroAPI::DataCopy(initial3DRegDIdx,
                                                    helpAddrT3 + INDEX_TWO * V_REG_SIZE / sizeof(T3));

                        T3 dGradOffset = dProBatchIdx + dBlockIdx * dProBatchSize * dConcurrentCount + dGradActualStart;
                        for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; ++wBatchIdx) {
                            T3 wGradOffset = wBatchIdx + wGradActualStart;
                            uint32_t offset = (wBatchIdx + dProBatchIdx * wGradActual +
                                               dBlockIdx * dConcurrentCount * dProBatchSize * wGradActual +
                                               hIdx * dGradActual * wGradActual) *
                                                  cOutputAligned +
                                              nGradOffset;
                            AscendC::MicroAPI::Adds(parallelRegIndex, initial3DRegIndex, offset, allMask);
                            ComputeOutRegStart<T3, Trait>(outWStart, initial3DRegWIdx, wGradOffset, strideW);
                            AscendC::MicroAPI::Adds(tmplWRegIdx, initial3DRegWIdx, wGradOffset, allMaskT3);
                            ComputeOutWHIndex<T3, Trait>(wIndexReg, outWStart, curWIndex, padW, cOutputAligned, mask0);
                            ComputeOutRegStart<T3, Trait>(outDStart, initial3DRegDIdx, dGradOffset, strideD);
                            ComputeOutAxIndex<T3, Trait>(dIndexReg, outDStart, curDIndex, padD, mask0);
                            AscendC::MicroAPI::Duplicate(outHStart, static_cast<T3>(hGradOffsetT * strideH));
                            AscendC::MicroAPI::Duplicate((AscendC::MicroAPI::RegTensor<int32_t>&)hIndexReg,
                                                         static_cast<int32_t>(hIndex));
                            GenDivisor3D<T3, Trait, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>(
                                divisorReg, outDStart, outHStart, outWStart, zeroConstRegT, dOutput, hOutput, wOutput,
                                padD, padH, padW, padBackD, padDownH, padRightW, kD, kH, kW, divisorOverride, mask0);
                            DoMulCNhwc<T1, IS_CHECK_RANGE>(
                                yAddr, gradAddr, parallelRegIndex, mask0, nOffset, dOutputActual, hOutputActual,
                                wOutputActual, cOutputAligned, zeroConstReg, wMaxReg, hMaxReg, dMaxReg, kD, kH, kW,
                                divisorReg, wIndexReg, hIndexReg, dIndexReg, tmplWRegIdx);
                        }
                    }
                }
            }
            // dRemainBatch
            for (uint16_t dRemainIdx = 0; dRemainIdx < dRemainBatchCount; ++dRemainIdx) {
                __VEC_SCOPE__
                {
                    AscendC::MicroAPI::RegTensor<uint32_t> initial3DRegIndex;
                    AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                    AscendC::MicroAPI::RegTensor<int32_t> wIndexReg;
                    AscendC::MicroAPI::RegTensor<int32_t> hIndexReg;
                    AscendC::MicroAPI::RegTensor<int32_t> dIndexReg;
                    AscendC::MicroAPI::RegTensor<int32_t> divisorReg;
                    AscendC::MicroAPI::RegTensor<T3, Trait> initial3DRegWIdx;
                    AscendC::MicroAPI::RegTensor<T3, Trait> tmplWRegIdx;
                    AscendC::MicroAPI::RegTensor<T3, Trait> outWStart;
                    AscendC::MicroAPI::RegTensor<T3, Trait> outHStart;
                    AscendC::MicroAPI::RegTensor<T3, Trait> outDStart;
                    AscendC::MicroAPI::RegTensor<T3, Trait> zeroConstRegT;
                    AscendC::MicroAPI::RegTensor<int32_t> zeroConstReg;
                    AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
                    AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
                    AscendC::MicroAPI::RegTensor<int32_t> dMaxReg;
                    AscendC::MicroAPI::Duplicate(zeroConstReg, int32_t(0));
                    if constexpr (IS_CHECK_RANGE == 1) {
                        AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wOutputActual));
                        AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hOutputActual));
                        AscendC::MicroAPI::Duplicate(dMaxReg, int32_t(dOutputActual));
                    }
                    AscendC::MicroAPI::MaskReg allMask =
                        AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                    AscendC::MicroAPI::MaskReg allMaskT3 =
                        AscendC::MicroAPI::CreateMask<T3, AscendC::MicroAPI::MaskPattern::ALL, Trait>();
                    AscendC::MicroAPI::DataCopy(initial3DRegIndex, helpAddr);
                    AscendC::MicroAPI::DataCopy(initial3DRegWIdx, helpAddrT3);
                    T3 dGradOff = dRemainIdx + blockConcurrentCount * dConcurrentCount * dProBatchSize + dGradActualStart;
                    int64_t dTailOffset = dRemainIdx + blockConcurrentCount * dConcurrentCount * dProBatchSize;
                    AscendC::MicroAPI::Duplicate(outDStart, static_cast<T3>(dGradOff * strideD));
                    ComputeOutAxIndex<T3, Trait>(dIndexReg, outDStart, curDIndex, padD, mask1);
                    AscendC::MicroAPI::Duplicate(outHStart, static_cast<T3>(hGradOffsetT * strideH));
                    AscendC::MicroAPI::Duplicate((AscendC::MicroAPI::RegTensor<int32_t>&)hIndexReg,
                                                 static_cast<int32_t>(hIndex));
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; ++wBatchIdx) {
                        T3 wGradOffset = wBatchIdx + wGradActualStart;
                        uint32_t offset = (wBatchIdx + dTailOffset * wGradActual + hIdx * dGradActual * wGradActual) *
                                              cOutputAligned +
                                          nGradOffset;
                        AscendC::MicroAPI::Adds(parallelRegIndex, initial3DRegIndex, offset, allMask);
                        AscendC::MicroAPI::Adds(tmplWRegIdx, initial3DRegWIdx, wGradOffset, allMaskT3);
                        ComputeOutRegStart<T3, Trait>(outWStart, initial3DRegWIdx, wGradOffset, strideW);
                        ComputeOutWHIndex<T3, Trait>(wIndexReg, outWStart, curWIndex, padW, cOutputAligned, mask1);
                        GenDivisor3D<T3, Trait, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>(
                            divisorReg, outDStart, outHStart, outWStart, zeroConstRegT, dOutput, hOutput, wOutput,
                            padD, padH, padW, padBackD, padDownH, padRightW, kD, kH, kW, divisorOverride, mask1);
                        DoMulCNhwc<T1, IS_CHECK_RANGE>(
                            yAddr, gradAddr, parallelRegIndex, mask1, nOffset, dOutputActual, hOutputActual,
                            wOutputActual, cOutputAligned, zeroConstReg, wMaxReg, hMaxReg, dMaxReg, kD, kH, kW,
                            divisorReg, wIndexReg, hIndexReg, dIndexReg, tmplWRegIdx);
                    }
                }
            }
            // dRemainTail
            for (uint16_t dTailIdx = 0; dTailIdx < dRemainTail; ++dTailIdx) {
                __VEC_SCOPE__
                {
                    AscendC::MicroAPI::RegTensor<uint32_t> initial3DRegIndex;
                    AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                    AscendC::MicroAPI::RegTensor<int32_t> wIndexReg;
                    AscendC::MicroAPI::RegTensor<int32_t> hIndexReg;
                    AscendC::MicroAPI::RegTensor<int32_t> dIndexReg;
                    AscendC::MicroAPI::RegTensor<int32_t> divisorReg;
                    AscendC::MicroAPI::RegTensor<T3, Trait> tmplWRegIdx;
                    AscendC::MicroAPI::RegTensor<T3, Trait> outWStart;
                    AscendC::MicroAPI::RegTensor<T3, Trait> outHStart;
                    AscendC::MicroAPI::RegTensor<T3, Trait> outDStart;
                    AscendC::MicroAPI::RegTensor<T3, Trait> zeroConstRegT;
                    AscendC::MicroAPI::RegTensor<int32_t> zeroConstReg;
                    AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
                    AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
                    AscendC::MicroAPI::RegTensor<int32_t> dMaxReg;
                    AscendC::MicroAPI::Duplicate(zeroConstReg, int32_t(0));
                    if constexpr (IS_CHECK_RANGE == 1) {
                        AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wOutputActual));
                        AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hOutputActual));
                        AscendC::MicroAPI::Duplicate(dMaxReg, int32_t(dOutputActual));
                    }
                    AscendC::MicroAPI::MaskReg allMask =
                        AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                    AscendC::MicroAPI::DataCopy(initial3DRegIndex, helpAddr);
                    int64_t dTailOffset = dRemainBatchCount * dProBatchSize + blockConcurrentCount * dConcurrentCount * dProBatchSize + dTailIdx;
                    T3 dGradOff = static_cast<T3>(dTailOffset + dGradActualStart);
                    AscendC::MicroAPI::Duplicate(outDStart, static_cast<T3>(dGradOff * strideD));
                    ComputeOutAxIndex<T3, Trait>(dIndexReg, outDStart, curDIndex, padD, mask2);
                    AscendC::MicroAPI::Duplicate(outHStart, static_cast<T3>(hGradOffsetT * strideH));
                    AscendC::MicroAPI::Duplicate((AscendC::MicroAPI::RegTensor<int32_t>&)hIndexReg,
                                                 static_cast<int32_t>(hIndex));
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; ++wBatchIdx) {
                        T3 wGradOffset = wBatchIdx + wGradActualStart;
                        uint32_t offset = (wBatchIdx + dTailOffset * wGradActual + hIdx * dGradActual * wGradActual) *
                                              cOutputAligned +
                                          nGradOffset;
                        AscendC::MicroAPI::Adds(parallelRegIndex, initial3DRegIndex, offset, allMask);
                        AscendC::MicroAPI::Duplicate(outWStart, static_cast<T3>(wGradOffset * strideW));
                        ComputeOutWHIndex<T3, Trait>(wIndexReg, outWStart, curWIndex, padW, cOutputAligned, mask2);
                        AscendC::MicroAPI::Duplicate((AscendC::MicroAPI::RegTensor<int32_t>&)tmplWRegIdx,
                                                     static_cast<int32_t>(wGradOffset));
                        GenDivisor3D<T3, Trait, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>(
                            divisorReg, outDStart, outHStart, outWStart, zeroConstRegT, dOutput, hOutput, wOutput,
                            padD, padH, padW, padBackD, padDownH, padRightW, kD, kH, kW, divisorOverride, mask2);
                        DoMulCNhwc<T1, IS_CHECK_RANGE>(
                            yAddr, gradAddr, parallelRegIndex, mask2, nOffset, dOutputActual, hOutputActual,
                            wOutputActual, cOutputAligned, zeroConstReg, wMaxReg, hMaxReg, dMaxReg, kD, kH, kW,
                            divisorReg, wIndexReg, hIndexReg, dIndexReg, tmplWRegIdx);
                    }
                }
            }
        }
    }
}

// ConCMergeHWProcVF: full D x H x W x C four-way concurrency (N scalar).
// Modeled on v2 ConCMergeHWProcVF (H x W x C) extended with the D axis as the
// outermost concurrency dimension; C is the innermost contiguous channel.
template <typename T1, typename T3, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE, const uint32_t COUNT_PAD>
template <const MicroAPI::RegTrait& Trait>
__aicore__ inline void AvgPool3DGradNDHWC<T1, T3, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>::ConCMergeHWProcVF(
    __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ uint32_t* helpAddr,
    __local_mem__ T3* helpAddrT3)
{
    uint16_t nOutputActual = static_cast<uint16_t>(nOutputActual_);
    int64_t dOutputActual = dOutputActual_;
    int64_t hOutputActual = hOutputActual_;
    int64_t wOutputActual = wOutputActual_;
    int64_t curDIndex = dAxisIndex_ * tilingData_->dOutputInner;
    int64_t curHIndex = hAxisIndex_ * tilingData_->hOutputInner;
    int64_t curWIndex = wAxisIndex_ * tilingData_->wOutputInner;
    uint16_t cOutputActual = static_cast<uint16_t>(cOutputActual_);
    uint16_t cOutputAligned = static_cast<uint16_t>(cOutputAligned_);
    uint16_t dGradActual = static_cast<uint16_t>(dGradActual_);
    uint16_t hGradActual = static_cast<uint16_t>(hGradActual_);
    uint16_t wGradActual = static_cast<uint16_t>(wGradActual_);
    uint32_t dGradActualStart = static_cast<uint32_t>(dGradStart_);
    uint32_t hGradActualStart = static_cast<uint32_t>(hGradStart_);
    uint32_t wGradActualStart = static_cast<uint32_t>(wGradStart_);
    int32_t divisorOverride = static_cast<int32_t>(tilingData_->divisorOverride);
    int64_t dOutput = tilingData_->dOutput;
    int64_t hOutput = tilingData_->hOutput;
    int64_t wOutput = tilingData_->wOutput;

    uint16_t kD = static_cast<uint16_t>(tilingData_->dKernel);
    uint16_t kH = static_cast<uint16_t>(tilingData_->hKernel);
    uint16_t kW = static_cast<uint16_t>(tilingData_->wKernel);
    uint16_t padD = static_cast<uint16_t>(tilingData_->padFront);
    uint16_t padH = static_cast<uint16_t>(tilingData_->padTop);
    uint16_t padW = static_cast<uint16_t>(tilingData_->padLeft);
    uint16_t padBackD = static_cast<uint16_t>(tilingData_->padBack);
    uint16_t padDownH = static_cast<uint16_t>(tilingData_->padBottom);
    uint16_t padRightW = static_cast<uint16_t>(tilingData_->padRight);
    uint32_t strideD = static_cast<uint32_t>(tilingData_->dStride);
    uint32_t strideH = static_cast<uint32_t>(tilingData_->hStride);
    uint32_t strideW = static_cast<uint32_t>(tilingData_->wStride);

    uint16_t computeSize = static_cast<uint16_t>(V_REG_SIZE) / sizeof(float);
    uint16_t concurrencyCount = computeSize / cOutputActual;
    uint16_t dProBatchSize = curDProBatchSize_;
    uint16_t hProBatchSize = curHProBatchSize_;
    uint16_t wProBatchSize = curWProBatchSize_;
    uint32_t wFullBatchCount = wGradActual / wProBatchSize;
    uint16_t hFullBatchCount = hGradActual / hProBatchSize;
    uint16_t dFullBatchCount = dGradActual / dProBatchSize;
    uint16_t wRemainTail = wGradActual - (wGradActual / wProBatchSize) * wProBatchSize;
    uint16_t hRemainTail = hGradActual - hFullBatchCount * hProBatchSize;
    uint16_t dRemainTail = dGradActual - dFullBatchCount * dProBatchSize;
    uint32_t whFullBatchCount = wFullBatchCount * hFullBatchCount;

    // D outermost concurrency: each VEC carries dConcurrent x H batch x W batch x C.
    uint16_t dConcurrentCount = concurrencyCount / whFullBatchCount;
    dConcurrentCount = dConcurrentCount > 0 ? dConcurrentCount : 1;
    uint16_t blockConcurrentCount = dFullBatchCount / dConcurrentCount;
    uint16_t dRemain = dGradActual - blockConcurrentCount * dConcurrentCount * dProBatchSize;
    uint16_t dRemainBatchCount = dRemain / dProBatchSize;
    uint16_t dRemainTail2 = dRemain - dRemainBatchCount * dProBatchSize;
    (void)dRemainTail2;

    uint16_t vecElemCountU32 = static_cast<uint16_t>(V_REG_SIZE) / sizeof(uint32_t);
    uint16_t vecElemCountT3 = static_cast<uint16_t>(V_REG_SIZE) / sizeof(T3);

    uint32_t mask0 = whFullBatchCount * dConcurrentCount * cOutputActual;
    uint32_t mask1 = whFullBatchCount * dRemainBatchCount * cOutputActual;
    uint32_t mask2 = whFullBatchCount * cOutputActual;

    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
        AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndexOne;
        AscendC::MicroAPI::RegTensor<T3, Trait> initialWRegIdx;
        AscendC::MicroAPI::RegTensor<T3, Trait> initialHRegIdx;
        AscendC::MicroAPI::RegTensor<T3, Trait> initialDRegIdx;
        AscendC::MicroAPI::MaskReg allMaskU32 =
            AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
        AscendC::MicroAPI::MaskReg allMaskT3 =
            AscendC::MicroAPI::CreateMask<T3, AscendC::MicroAPI::MaskPattern::ALL, Trait>();
        // D x H x W grad-plane index (uint32) and H/W/D output coords (T3).
        GenInitial4DIndices((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndex, wProBatchSize, hProBatchSize,
                            dProBatchSize, wGradActual, wFullBatchCount, hFullBatchCount, hGradActual, dConcurrentCount);
        Gen3DIndexOne((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndexOne, hProBatchSize, wGradActual,
                      cOutputActual, cOutputAligned);
        GenGatterIndex3D<T3, Trait>(initialWRegIdx, 0, whFullBatchCount, 0, dConcurrentCount, wProBatchSize);
        GenGatterIndex3D<T3, Trait>(initialHRegIdx, 0, whFullBatchCount, hProBatchSize, dConcurrentCount, 0);
        GenGatterIndex3D<T3, Trait>(initialDRegIdx, dProBatchSize, whFullBatchCount, 0, dConcurrentCount, 0);
        AscendC::MicroAPI::DataCopy(helpAddr, initialRegIndex, allMaskU32);
        AscendC::MicroAPI::DataCopy(helpAddr + vecElemCountU32, initialRegIndexOne, allMaskU32);
        AscendC::MicroAPI::DataCopy(helpAddrT3, initialWRegIdx, allMaskT3);
        AscendC::MicroAPI::DataCopy(helpAddrT3 + INDEX_TWO * vecElemCountT3, initialHRegIdx, allMaskT3);
        AscendC::MicroAPI::DataCopy(helpAddrT3 + INDEX_TWO * INDEX_TWO * vecElemCountT3, initialDRegIdx, allMaskT3);
    }

    for (uint16_t nIdx = 0; nIdx < nOutputActual; ++nIdx) {
        uint32_t nOffset = nIdx * dOutputActual * hOutputActual * wOutputActual * cOutputAligned;
        uint32_t nGradOffset = nIdx * dGradActual * hGradActual * wGradActual * cOutputAligned;
        for (uint16_t dBlockIdx = 0; dBlockIdx < blockConcurrentCount; ++dBlockIdx) {
            for (uint16_t dProBatchIdx = 0; dProBatchIdx < dProBatchSize; dProBatchIdx++) {
                T3 dGradOffset = dBlockIdx * dConcurrentCount * dProBatchSize + dProBatchIdx + dGradActualStart;
                for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
                    T3 hGradOffset = hProBatchIdx + hGradActualStart;
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                        T3 wGradOffset = wBatchIdx + wGradActualStart;
                        uint32_t offset =
                            (wBatchIdx + hProBatchIdx * wGradActual +
                             dProBatchIdx * hGradActual * wGradActual +
                             dBlockIdx * dConcurrentCount * dProBatchSize * hGradActual * wGradActual) *
                                cOutputAligned +
                            nGradOffset;
                        __VEC_SCOPE__
                        {
                            AscendC::MicroAPI::RegTensor<int32_t> zeroConstReg;
                            AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
                            AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
                            AscendC::MicroAPI::RegTensor<int32_t> dMaxReg;
                            if constexpr (IS_CHECK_RANGE == 1) {
                                AscendC::MicroAPI::Duplicate(zeroConstReg, static_cast<int32_t>(0));
                                AscendC::MicroAPI::Duplicate(wMaxReg, static_cast<int32_t>(wOutputActual));
                                AscendC::MicroAPI::Duplicate(hMaxReg, static_cast<int32_t>(hOutputActual));
                                AscendC::MicroAPI::Duplicate(dMaxReg, static_cast<int32_t>(dOutputActual));
                            }
                            AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
                            AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                            AscendC::MicroAPI::RegTensor<int32_t> wIndexReg;
                            AscendC::MicroAPI::RegTensor<int32_t> hIndexReg;
                            AscendC::MicroAPI::RegTensor<int32_t> dIndexReg;
                            AscendC::MicroAPI::RegTensor<int32_t> divisorReg;
                            AscendC::MicroAPI::RegTensor<T3, Trait> initialWRegIdx;
                            AscendC::MicroAPI::RegTensor<T3, Trait> initialHRegIdx;
                            AscendC::MicroAPI::RegTensor<T3, Trait> initialDRegIdx;
                            AscendC::MicroAPI::RegTensor<T3, Trait> tmplWRegIdx;
                            AscendC::MicroAPI::RegTensor<T3, Trait> outWStart;
                            AscendC::MicroAPI::RegTensor<T3, Trait> outHStart;
                            AscendC::MicroAPI::RegTensor<T3, Trait> outDStart;
                            AscendC::MicroAPI::RegTensor<T3, Trait> zeroConstRegT;
                            if constexpr (COUNT_PAD == 0) {
                                AscendC::MicroAPI::Duplicate(zeroConstRegT, T3(0));
                            }
                            AscendC::MicroAPI::MaskReg allMask =
                                AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                            AscendC::MicroAPI::MaskReg allMaskT3 =
                                AscendC::MicroAPI::CreateMask<T3, AscendC::MicroAPI::MaskPattern::ALL, Trait>();
                            AscendC::MicroAPI::DataCopy(initialRegIndex, helpAddr);
                            AscendC::MicroAPI::DataCopy(initialWRegIdx, helpAddrT3);
                            AscendC::MicroAPI::DataCopy(initialHRegIdx, helpAddrT3 + INDEX_TWO * vecElemCountT3);
                            AscendC::MicroAPI::DataCopy(initialDRegIdx,
                                                        helpAddrT3 + INDEX_TWO * INDEX_TWO * vecElemCountT3);
                            AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMask);
                            ComputeOutRegStart<T3, Trait>(outWStart, initialWRegIdx, wGradOffset, strideW);
                            AscendC::MicroAPI::Adds(tmplWRegIdx, initialWRegIdx, wGradOffset, allMaskT3);
                            ComputeOutWHIndex<T3, Trait>(wIndexReg, outWStart, curWIndex, padW, cOutputAligned, mask0);
                            ComputeOutRegStart<T3, Trait>(outHStart, initialHRegIdx, hGradOffset, strideH);
                            ComputeOutAxIndex<T3, Trait>(hIndexReg, outHStart, curHIndex, padH, mask0);
                            ComputeOutRegStart<T3, Trait>(outDStart, initialDRegIdx, dGradOffset, strideD);
                            ComputeOutAxIndex<T3, Trait>(dIndexReg, outDStart, curDIndex, padD, mask0);
                            GenDivisor3D<T3, Trait, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>(
                                divisorReg, outDStart, outHStart, outWStart, zeroConstRegT, dOutput, hOutput, wOutput,
                                padD, padH, padW, padBackD, padDownH, padRightW, kD, kH, kW, divisorOverride, mask0);
                            DoMulCNhwc<T1, IS_CHECK_RANGE>(
                                yAddr, gradAddr, parallelRegIndex, mask0, nOffset, dOutputActual, hOutputActual,
                                wOutputActual, cOutputAligned, zeroConstReg, wMaxReg, hMaxReg, dMaxReg, kD, kH, kW,
                                divisorReg, wIndexReg, hIndexReg, dIndexReg, tmplWRegIdx);
                        }
                    }
                }
            }
        }
        // dRemainBatch + dRemainTail: scalar D loop, H x W x C concurrency.
        for (uint16_t dRemainIdx = 0; dRemainIdx < dRemainBatchCount; ++dRemainIdx) {
            T3 dGradOff = dRemainIdx + blockConcurrentCount * dConcurrentCount * dProBatchSize + dGradActualStart;
            int64_t dTailOffset = dRemainIdx + blockConcurrentCount * dConcurrentCount * dProBatchSize;
            __VEC_SCOPE__
            {
                AscendC::MicroAPI::RegTensor<int32_t> zeroConstReg;
                AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
                AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
                AscendC::MicroAPI::RegTensor<int32_t> dMaxReg;
                if constexpr (IS_CHECK_RANGE == 1) {
                    AscendC::MicroAPI::Duplicate(zeroConstReg, int32_t(0));
                    AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wOutputActual));
                    AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hOutputActual));
                    AscendC::MicroAPI::Duplicate(dMaxReg, int32_t(dOutputActual));
                }
                AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndexOne;
                AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                AscendC::MicroAPI::RegTensor<int32_t> wIndexReg;
                AscendC::MicroAPI::RegTensor<int32_t> hIndexReg;
                AscendC::MicroAPI::RegTensor<int32_t> dIndexReg;
                AscendC::MicroAPI::RegTensor<int32_t> divisorReg;
                AscendC::MicroAPI::RegTensor<T3, Trait> tmplWRegIdx;
                AscendC::MicroAPI::RegTensor<T3, Trait> outWStart;
                AscendC::MicroAPI::RegTensor<T3, Trait> outHStart;
                AscendC::MicroAPI::RegTensor<T3, Trait> outDStart;
                AscendC::MicroAPI::RegTensor<T3, Trait> zeroConstRegT;
                if constexpr (COUNT_PAD == 0) {
                    AscendC::MicroAPI::Duplicate(zeroConstRegT, T3(0));
                }
                AscendC::MicroAPI::MaskReg allMask =
                    AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                AscendC::MicroAPI::DataCopy(initialRegIndexOne, helpAddr + vecElemCountU32);
                AscendC::MicroAPI::Duplicate(outDStart, static_cast<T3>(dGradOff * strideD));
                ComputeOutAxIndex<T3, Trait>(dIndexReg, outDStart, curDIndex, padD, mask1);
                AscendC::MicroAPI::Duplicate(outHStart, static_cast<T3>(hGradActualStart * strideH));
                ComputeOutAxIndex<T3, Trait>(hIndexReg, outHStart, curHIndex, padH, mask1);
                for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
                    T3 hGradOffRow = hProBatchIdx + hGradActualStart;
                    AscendC::MicroAPI::Duplicate(outHStart, static_cast<T3>(hGradOffRow * strideH));
                    ComputeOutAxIndex<T3, Trait>(hIndexReg, outHStart, curHIndex, padH, mask1);
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                        T3 wGradOffset = wBatchIdx + wGradActualStart;
                        uint32_t offset =
                            (wBatchIdx + hProBatchIdx * wGradActual + dTailOffset * hGradActual * wGradActual) *
                                cOutputAligned +
                            nGradOffset;
                        AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndexOne, offset, allMask);
                        AscendC::MicroAPI::Duplicate(outWStart, static_cast<T3>(wGradOffset * strideW));
                        ComputeOutWHIndex<T3, Trait>(wIndexReg, outWStart, curWIndex, padW, cOutputAligned, mask1);
                        AscendC::MicroAPI::Duplicate((AscendC::MicroAPI::RegTensor<int32_t>&)tmplWRegIdx,
                                                     static_cast<int32_t>(wGradOffset));
                        GenDivisor3D<T3, Trait, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>(
                            divisorReg, outDStart, outHStart, outWStart, zeroConstRegT, dOutput, hOutput, wOutput,
                            padD, padH, padW, padBackD, padDownH, padRightW, kD, kH, kW, divisorOverride, mask1);
                        DoMulCNhwc<T1, IS_CHECK_RANGE>(
                            yAddr, gradAddr, parallelRegIndex, mask1, nOffset, dOutputActual, hOutputActual,
                            wOutputActual, cOutputAligned, zeroConstReg, wMaxReg, hMaxReg, dMaxReg, kD, kH, kW,
                            divisorReg, wIndexReg, hIndexReg, dIndexReg, tmplWRegIdx);
                    }
                }
            }
        }
    }
}

} // namespace AvgPool3DGradNDHWCNameSpace
#endif // AVG_POOL3_D_GRAD_NDHWC_KERNEL_H_