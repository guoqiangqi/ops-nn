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
 * \file avg_pool3_d_grad_ncdhw_kernel.h
 * \brief NCDHW kernel for 3D average pooling backward (arch35).
 *        Modeled on avg_pool_v2_grad_nchw_kernel.h, extended to the D axis
 *        (highAxis x D x H x W four-way concurrency).
 */

#ifndef AVG_POOL3_D_GRAD_NCDHW_KERNEL_H_
#define AVG_POOL3_D_GRAD_NCDHW_KERNEL_H_

#include "kernel_operator.h"
#include "avg_pool3_d_grad_base.h"
#include "avg_pool3_d_grad_tiling_data.h"

namespace AvgPool3DGradNCDHWNameSpace {
using namespace AscendC;
constexpr static int64_t V_REG_SIZE = platform::GetVRegSize();

template <typename T>
__aicore__ inline void Gen3DIndexOne(MicroAPI::RegTensor<T>& indexReg, int64_t rowGenRate, int64_t colNumAligned,
                                     int64_t fullBatchRowNum, int64_t rowNumCount)
{
    AscendC::MicroAPI::Arange(indexReg, 0);
    AscendC::MicroAPI::RegTensor<T> segmentScalarReg;
    AscendC::MicroAPI::RegTensor<T> segmentIncReg;
    AscendC::MicroAPI::RegTensor<T> constReg;
    AscendC::MicroAPI::MaskReg preg = AscendC::MicroAPI::CreateMask<T, AscendC::MicroAPI::MaskPattern::ALL>();

    AscendC::MicroAPI::Duplicate(constReg, static_cast<T>(1 * fullBatchRowNum));
    AscendC::MicroAPI::Div(segmentScalarReg, indexReg, constReg, preg);
    AscendC::MicroAPI::Muls(segmentIncReg, segmentScalarReg, static_cast<T>(1 * fullBatchRowNum), preg);
    AscendC::MicroAPI::Sub(segmentIncReg, indexReg, segmentIncReg, preg);
    AscendC::MicroAPI::Muls(segmentScalarReg, segmentScalarReg, static_cast<T>(rowNumCount * colNumAligned), preg);
    AscendC::MicroAPI::Muls(segmentIncReg, segmentIncReg, static_cast<T>(rowGenRate * colNumAligned), preg);
    AscendC::MicroAPI::Add(indexReg, segmentIncReg, segmentScalarReg, preg);
}

// Single-NCDHW scatter primitive: accumulate grad/divisor into yAddr for the
// covering (kD x kH x kW) window.
template <typename T1, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void DoSingleNCDHW(
    __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, MicroAPI::RegTensor<uint32_t>& parallelRegIndex,
    uint32_t gradMaskCount, int32_t wOutputAligned, int32_t highOutputOffset,
    MicroAPI::RegTensor<int32_t>& zeroConstReg, MicroAPI::RegTensor<int32_t>& dMaxReg,
    MicroAPI::RegTensor<int32_t>& hMaxReg, MicroAPI::RegTensor<int32_t>& wMaxReg, uint16_t kD, uint16_t kH,
    uint16_t kW, MicroAPI::RegTensor<int32_t>& divisorReg, MicroAPI::RegTensor<int32_t>& dIndexReg,
    MicroAPI::RegTensor<int32_t>& hIndexReg, MicroAPI::RegTensor<int32_t>& wIndexReg,
    MicroAPI::RegTensor<int32_t>& highIdxReg)
{
    AscendC::MicroAPI::RegTensor<computeType> gradReg;
    AscendC::MicroAPI::RegTensor<int32_t> scatterStartIdxReg;
    AscendC::MicroAPI::RegTensor<int32_t> scatterIndexReg;

    uint32_t maskT1 = gradMaskCount;
    AscendC::MicroAPI::MaskReg pregT1 = AscendC::MicroAPI::UpdateMask<T1>(maskT1);
    uint32_t maskI32 = gradMaskCount;
    AscendC::MicroAPI::MaskReg pregI32 = AscendC::MicroAPI::UpdateMask<int32_t>(maskI32);
    GetConCurrentInput<T1>(gradReg, gradAddr, parallelRegIndex, pregT1);

    // scatterStartIdx = d*hwAlign + h*wAlign + w + high*highOutStride
    AscendC::MicroAPI::Muls(scatterStartIdxReg, dIndexReg, wOutputAligned * wOutputAligned, pregI32);
    AscendC::MicroAPI::Add(scatterStartIdxReg, scatterStartIdxReg, hIndexReg, pregI32);
    AscendC::MicroAPI::Add(scatterStartIdxReg, scatterStartIdxReg, wIndexReg, pregI32);
    AscendC::MicroAPI::Add(scatterStartIdxReg, scatterStartIdxReg, highIdxReg, pregI32);

    for (uint16_t dIdx = 0; dIdx < kD; dIdx++) {
        int32_t dKernelOffset = dIdx * wOutputAligned * wOutputAligned;
        for (uint16_t hIdx = 0; hIdx < kH; hIdx++) {
            int32_t hKernelOffset = hIdx * wOutputAligned;
            for (uint16_t wIdx = 0; wIdx < kW; wIdx++) {
                uint32_t gradMask = gradMaskCount;
                AscendC::MicroAPI::MaskReg pregRes = AscendC::MicroAPI::UpdateMask<int32_t>(gradMask);
                int32_t scatterIndexOffsetTotal = highOutputOffset + dKernelOffset + hKernelOffset + wIdx;
                AscendC::MicroAPI::Adds(scatterIndexReg, scatterStartIdxReg, scatterIndexOffsetTotal, pregRes);

                if constexpr (IS_CHECK_RANGE == 1) {
                    AscendC::MicroAPI::RegTensor<int32_t> dCurIndexReg;
                    AscendC::MicroAPI::RegTensor<int32_t> hCurIndexReg;
                    AscendC::MicroAPI::RegTensor<int32_t> wCurIndexReg;
                    AscendC::MicroAPI::Adds(dCurIndexReg, dIndexReg, static_cast<int32_t>(dIdx), pregRes);
                    AscendC::MicroAPI::Adds(hCurIndexReg, hIndexReg, static_cast<int32_t>(hIdx), pregRes);
                    AscendC::MicroAPI::Adds(wCurIndexReg, wIndexReg, static_cast<int32_t>(wIdx), pregRes);
                    FilterMask3D(pregRes, dCurIndexReg, hCurIndexReg, wCurIndexReg, zeroConstReg, dMaxReg, hMaxReg,
                                 wMaxReg);
                }
                GradientAcc(yAddr, gradReg, scatterIndexReg, divisorReg, pregRes);
            }
        }
    }
    MicroAPI::LocalMemBar<MicroAPI::MemType::VEC_STORE, MicroAPI::MemType::VEC_LOAD>();
}

template <typename T, const MicroAPI::RegTrait& Trait = MicroAPI::RegTraitNumOne>
__aicore__ inline void ComputeOutAxIndex(MicroAPI::RegTensor<int32_t>& axisIndexReg,
                                         MicroAPI::RegTensor<T, Trait>& outAxisStart, T curAxisIndex, uint16_t padAxis,
                                         uint32_t count)
{
    AscendC::MicroAPI::RegTensor<T, Trait> axisIndexRegTwo;
    uint32_t numT = count;
    AscendC::MicroAPI::MaskReg maskT = AscendC::MicroAPI::UpdateMask<T, Trait>(numT);
    AscendC::MicroAPI::Adds(axisIndexRegTwo, outAxisStart, static_cast<T>(-curAxisIndex - padAxis), maskT);
    axisIndexReg = (AscendC::MicroAPI::RegTensor<int32_t>&)axisIndexRegTwo.reg[0];
}

template <typename T, typename T3, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE, const uint32_t COUNT_PAD>
class AvgPool3DGradNCDHW {
public:
    __aicore__ inline AvgPool3DGradNCDHW(TPipe* pipe, const AvgPool3DGradNCDHWTilingData* __restrict tilingData)
        : pipe_(pipe), tilingData_(tilingData)
    {}
    ~AvgPool3DGradNCDHW() {}
    __aicore__ inline void Init(GM_ADDR grads, GM_ADDR output);
    __aicore__ inline void Process();
    __aicore__ inline void ScalarCompute(int64_t loopNum);
    __aicore__ inline void ProcessPerLoop();
    __aicore__ inline void CopyIn();
    __aicore__ inline void Compute();
    __aicore__ inline void CopyOut();
    __aicore__ inline void ProcessNoArgmaxBlock();

    template <const MicroAPI::RegTrait& Trait>
    __aicore__ inline void singleLineProcessVF(__local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr,
                                               __local_mem__ uint32_t* helpAddr, __local_mem__ T3* helpAddrT3);
    template <const MicroAPI::RegTrait& Trait>
    __aicore__ inline void multipleLineProcessVF1(__local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr,
                                                  __local_mem__ uint32_t* helpAddr, __local_mem__ T3* helpAddrT3);
    template <const MicroAPI::RegTrait& Trait>
    __aicore__ inline void multipleLineProcessVF1D(__local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr,
                                                   __local_mem__ uint32_t* helpAddr, __local_mem__ T3* helpAddrT3);
    template <const MicroAPI::RegTrait& Trait>
    __aicore__ inline void multipleLineProcessVF2(__local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr,
                                                  __local_mem__ uint32_t* helpAddr, __local_mem__ T3* helpAddrT3);
    template <const MicroAPI::RegTrait& Trait>
    __aicore__ inline void multipleLineProcessVF2Int64(__local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr,
                                                       __local_mem__ uint32_t* helpAddr, __local_mem__ T3* helpAddrT3);

private:
    TPipe* pipe_ = nullptr;
    TQue<QuePosition::VECIN, BUFFER_NUM> gradQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQue_;
    TBuf<QuePosition::VECCALC> helpBuf_;
    TBuf<QuePosition::VECCALC> helpBufT3_;
    GlobalTensor<T1> gradGm_;
    GlobalTensor<T1> yGm_;
    const AvgPool3DGradNCDHWTilingData* tilingData_;

    uint32_t blockIdx_ = 0;
    int64_t curCoreProcessNum_ = 1;
    int64_t highAxisActual_ = 1;
    int64_t dOutputActual_ = 1;
    int64_t hOutputActual_ = 1;
    int64_t wOutputActual_ = 1;
    int64_t wOutputAligned_ = 1;
    int64_t highAxisIndex_ = 0;
    int64_t dAxisIndex_ = 0;
    int64_t hAxisIndex_ = 0;
    int64_t wAxisIndex_ = 0;
    int64_t dGradStart_ = 0;
    int64_t hGradStart_ = 0;
    int64_t wGradStart_ = 0;
    int64_t dGradActual_ = 0;
    int64_t hGradActual_ = 0;
    int64_t wGradActual_ = 0;
    int64_t wGradAligned_ = 0;
    int64_t highAxisGradOffset_ = 0;
    int64_t gradPlaneSize_ = 1;
    int64_t outputPlaneSize_ = 1;
    int64_t curDProBatchSize_ = 1;
    int64_t curHProBatchSize_ = 1;
    int64_t curWProBatchSize_ = 1;
    constexpr static int64_t DATA_NUM_IN_ONE_BLOCK = BLOCK_SIZE / sizeof(T1);
};

template <typename T1, typename T3, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE, const uint32_t COUNT_PAD>
__aicore__ inline void AvgPool3DGradNCDHW<T1, T3, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>::Init(GM_ADDR grads,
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
    pipe_->InitBuffer(gradQue_, BUFFER_NUM, tilingData_->gradBufferSize);
    pipe_->InitBuffer(outputQue_, BUFFER_NUM, tilingData_->outputBufferSize);
    pipe_->InitBuffer(helpBuf_, HELP_BUFFER);
    pipe_->InitBuffer(helpBufT3_, HELP_BUFFER_T3);
}

template <typename T1, typename T3, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE, const uint32_t COUNT_PAD>
__aicore__ inline void AvgPool3DGradNCDHW<T1, T3, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>::Process()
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
__aicore__ inline void AvgPool3DGradNCDHW<T1, T3, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>::ScalarCompute(int64_t loopNum)
{
    int64_t baseBlockIdx = blockIdx_ * tilingData_->normalCoreProcessNum + loopNum;
    highAxisIndex_ =
        baseBlockIdx / (tilingData_->dOutputOuter * tilingData_->hOutputOuter * tilingData_->wOutputOuter);
    highAxisActual_ = (highAxisIndex_ == tilingData_->highAxisOuter - 1) ? tilingData_->highAxisTail :
                                                                           tilingData_->highAxisInner;

    int64_t tempTail =
        baseBlockIdx % (tilingData_->dOutputOuter * tilingData_->hOutputOuter * tilingData_->wOutputOuter);
    dAxisIndex_ = tempTail / (tilingData_->hOutputOuter * tilingData_->wOutputOuter);
    dOutputActual_ = (dAxisIndex_ == tilingData_->dOutputOuter - 1) ? tilingData_->dOutputTail :
                                                                      tilingData_->dOutputInner;

    int64_t tempTail2 = tempTail % (tilingData_->hOutputOuter * tilingData_->wOutputOuter);
    hAxisIndex_ = tempTail2 / tilingData_->wOutputOuter;
    hOutputActual_ = (hAxisIndex_ == tilingData_->hOutputOuter - 1) ? tilingData_->hOutputTail :
                                                                      tilingData_->hOutputInner;

    wAxisIndex_ = tempTail2 % tilingData_->wOutputOuter;
    wOutputActual_ = (wAxisIndex_ == tilingData_->wOutputOuter - 1) ? tilingData_->wOutputTail :
                                                                      tilingData_->wOutputInner;
    wOutputAligned_ = (wOutputActual_ + DATA_NUM_IN_ONE_BLOCK - 1) / DATA_NUM_IN_ONE_BLOCK * DATA_NUM_IN_ONE_BLOCK;

    dGradStart_ = PStart(dAxisIndex_ * tilingData_->dOutputInner, tilingData_->padFrontD, tilingData_->dKernel,
                         tilingData_->dStride);
    int64_t dGradEnd = PEnd(dAxisIndex_ * tilingData_->dOutputInner + dOutputActual_ - 1, tilingData_->padFrontD,
                            tilingData_->dStride, tilingData_->dGrad);
    hGradStart_ = PStart(hAxisIndex_ * tilingData_->hOutputInner, tilingData_->padTopH, tilingData_->hKernel,
                         tilingData_->hStride);
    int64_t hGradEnd = PEnd(hAxisIndex_ * tilingData_->hOutputInner + hOutputActual_ - 1, tilingData_->padTopH,
                            tilingData_->hStride, tilingData_->hGrad);
    wGradStart_ = PStart(wAxisIndex_ * tilingData_->wOutputInner, tilingData_->padLeftW, tilingData_->wKernel,
                         tilingData_->wStride);
    int64_t wGradEnd = PEnd(wAxisIndex_ * tilingData_->wOutputInner + wOutputActual_ - 1, tilingData_->padLeftW,
                            tilingData_->wStride, tilingData_->wGrad);

    dGradActual_ = dGradEnd - dGradStart_;
    hGradActual_ = hGradEnd - hGradStart_;
    wGradActual_ = wGradEnd - wGradStart_;
    wGradAligned_ = (wGradActual_ + DATA_NUM_IN_ONE_BLOCK - 1) / DATA_NUM_IN_ONE_BLOCK * DATA_NUM_IN_ONE_BLOCK;

    curDProBatchSize_ = tilingData_->dProBatchSize > dGradActual_ ? dGradActual_ : tilingData_->dProBatchSize;
    curHProBatchSize_ = tilingData_->hProBatchSize > hGradActual_ ? hGradActual_ : tilingData_->hProBatchSize;
    curWProBatchSize_ = tilingData_->wProBatchSize > wGradActual_ ? wGradActual_ : tilingData_->wProBatchSize;

    highAxisGradOffset_ = highAxisIndex_ * tilingData_->highAxisInner * gradPlaneSize_;
}

template <typename T1, typename T3, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE, const uint32_t COUNT_PAD>
__aicore__ inline void AvgPool3DGradNCDHW<T1, T3, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>::ProcessPerLoop()
{
    if (dGradActual_ <= 0 || hGradActual_ <= 0 || wGradActual_ <= 0) {
        ProcessNoArgmaxBlock();
        return;
    }
    CopyIn();
    Compute();
    CopyOut();
}

template <typename T1, typename T3, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE, const uint32_t COUNT_PAD>
__aicore__ inline void AvgPool3DGradNCDHW<T1, T3, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>::CopyIn()
{
    LocalTensor<T1> gradLocal = gradQue_.AllocTensor<T1>();
    int64_t gradGmOffset = highAxisGradOffset_ + dGradStart_ * tilingData_->hGrad * tilingData_->wGrad +
                           hGradStart_ * tilingData_->wGrad + wGradStart_;

    // Copy [highAxisActual_ x dGradActual_ x hGradActual_ x wGradAligned_] grad block.
    LoopModeParams loopModeParams;
    loopModeParams.loop1Size = dGradActual_;
    loopModeParams.loop2Size = highAxisActual_;
    loopModeParams.loop1SrcStride = tilingData_->hGrad * tilingData_->wGrad * sizeof(T1);
    loopModeParams.loop2SrcStride = gradPlaneSize_ * sizeof(T1);
    loopModeParams.loop1DstStride = hGradActual_ * wGradAligned_ * sizeof(T1);
    loopModeParams.loop2DstStride = dGradActual_ * hGradActual_ * wGradAligned_ * sizeof(T1);
    SetLoopModePara(loopModeParams, DataCopyMVType::OUT_TO_UB);

    DataCopyExtParams copyParams = {static_cast<uint16_t>(hGradActual_),
                                    static_cast<uint32_t>(wGradActual_ * sizeof(T1)),
                                    static_cast<uint32_t>((tilingData_->wGrad - wGradActual_) * sizeof(T1)),
                                    static_cast<uint32_t>(0), static_cast<uint32_t>(0)};
    DataCopyPad(gradLocal, gradGm_[gradGmOffset], copyParams, {false, 0, 0, 0});
    ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
    gradQue_.EnQue(gradLocal);
}

template <typename T1, typename T3, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE, const uint32_t COUNT_PAD>
__aicore__ inline void AvgPool3DGradNCDHW<T1, T3, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>::Compute()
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

    uint32_t wConcurrentCount = wGradActual_ / curWProBatchSize_;
    uint32_t hConcurrentCount = hGradActual_ / curHProBatchSize_;
    uint32_t dConcurrentCount = dGradActual_ / curDProBatchSize_;
    if (wConcurrentCount * DOUBLE * sizeof(float) > V_REG_SIZE) {
        if constexpr (std::is_same<T3, int64_t>::value) {
            singleLineProcessVF<MicroAPI::RegTraitNumTwo>(yAddr, gradAddr, helpAddr, helpAddrT3);
        } else {
            singleLineProcessVF<MicroAPI::RegTraitNumOne>(yAddr, gradAddr, helpAddr, helpAddrT3);
        }
    } else if (wConcurrentCount * hConcurrentCount * DOUBLE * sizeof(float) > V_REG_SIZE) {
        if constexpr (std::is_same<T3, int64_t>::value) {
            multipleLineProcessVF1<MicroAPI::RegTraitNumTwo>(yAddr, gradAddr, helpAddr, helpAddrT3);
        } else {
            multipleLineProcessVF1<MicroAPI::RegTraitNumOne>(yAddr, gradAddr, helpAddr, helpAddrT3);
        }
    } else if (wConcurrentCount * hConcurrentCount * dConcurrentCount * DOUBLE * sizeof(float) > V_REG_SIZE) {
        if constexpr (std::is_same<T3, int64_t>::value) {
            multipleLineProcessVF1D<MicroAPI::RegTraitNumTwo>(yAddr, gradAddr, helpAddr, helpAddrT3);
        } else {
            multipleLineProcessVF1D<MicroAPI::RegTraitNumOne>(yAddr, gradAddr, helpAddr, helpAddrT3);
        }
    } else {
        if constexpr (std::is_same<T3, int64_t>::value) {
            multipleLineProcessVF2Int64<MicroAPI::RegTraitNumTwo>(yAddr, gradAddr, helpAddr, helpAddrT3);
        } else {
            multipleLineProcessVF2<MicroAPI::RegTraitNumOne>(yAddr, gradAddr, helpAddr, helpAddrT3);
        }
    }

    if constexpr (std::negation<std::is_same<T1, float>>::value) {
        Cast(yLocal.ReinterpretCast<T1>(), yLocal, RoundMode::CAST_RINT, calCount);
    }
    outputQue_.EnQue(yLocal);
    gradQue_.FreeTensor(gradLocal);
}

template <typename T1, typename T3, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE, const uint32_t COUNT_PAD>
__aicore__ inline void AvgPool3DGradNCDHW<T1, T3, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>::CopyOut()
{
    LocalTensor<computeType> yLocal = outputQue_.DeQue<computeType>();
    LocalTensor<T1> yOut = yLocal.ReinterpretCast<T1>();

    int64_t outputGmOffset = (highAxisIndex_ * tilingData_->highAxisInner * outputPlaneSize_) +
                             (dAxisIndex_ * tilingData_->dOutputInner * tilingData_->hOutput * tilingData_->wOutput) +
                             (hAxisIndex_ * tilingData_->hOutputInner * tilingData_->wOutput) +
                             (wAxisIndex_ * tilingData_->wOutputInner);

    LoopModeParams loopModeParams;
    loopModeParams.loop1Size = hOutputActual_;
    loopModeParams.loop2Size = highAxisActual_;
    loopModeParams.loop1SrcStride = wOutputAligned_ * sizeof(T1);
    loopModeParams.loop2SrcStride = dOutputActual_ * hOutputActual_ * wOutputAligned_ * sizeof(T1);
    loopModeParams.loop1DstStride = tilingData_->wOutput * sizeof(T1);
    loopModeParams.loop2DstStride = tilingData_->dOutput * tilingData_->hOutput * tilingData_->wOutput * sizeof(T1);
    SetLoopModePara(loopModeParams, DataCopyMVType::UB_TO_OUT);

    DataCopyExtParams copyParams = {static_cast<uint16_t>(1),
                                    static_cast<uint32_t>(wOutputActual_ * sizeof(T1)),
                                    static_cast<uint32_t>(0),
                                    static_cast<uint32_t>((tilingData_->wOutput - wOutputActual_) * sizeof(T1)),
                                    static_cast<uint32_t>(0)};
    DataCopyPad(yGm_[outputGmOffset], yOut, copyParams, {false, 0, 0, 0});
    ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
    outputQue_.FreeTensor(yLocal);
}

template <typename T1, typename T3, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE, const uint32_t COUNT_PAD>
__aicore__ inline void AvgPool3DGradNCDHW<T1, T3, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>::ProcessNoArgmaxBlock()
{
    uint32_t calcCount = static_cast<uint32_t>(tilingData_->outputBufferSize) / sizeof(T1);
    LocalTensor<T1> yLocal = outputQue_.AllocTensor<T1>();
    Duplicate(yLocal, static_cast<T1>(0), calcCount);
    outputQue_.EnQue(yLocal);
    CopyOut();
}

// singleLineProcessVF: outer D/H loops, inner W concurrency.
template <typename T1, typename T3, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE, const uint32_t COUNT_PAD>
template <const MicroAPI::RegTrait& Trait>
__aicore__ inline void AvgPool3DGradNCDHW<T1, T3, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>::singleLineProcessVF(
    __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ uint32_t* helpAddr,
    __local_mem__ T3* helpAddrT3)
{
    int64_t wOutput = tilingData_->wOutput;
    int64_t hOutput = tilingData_->hOutput;
    int64_t dOutput = tilingData_->dOutput;
    int64_t wOutputActual = wOutputActual_;
    int64_t wOutputAligned = wOutputAligned_;
    int64_t hOutputActual = hOutputActual_;
    int64_t dOutputActual = dOutputActual_;
    uint16_t highAxisActual = static_cast<uint16_t>(highAxisActual_);
    int64_t curDIndex = dAxisIndex_ * tilingData_->dOutputInner;
    int64_t curHIndex = hAxisIndex_ * tilingData_->hOutputInner;
    int64_t curWIndex = wAxisIndex_ * tilingData_->wOutputInner;
    int64_t wGradActual = wGradActual_;
    int64_t wGradAligned = wGradAligned_;
    uint16_t dGradActual = static_cast<uint16_t>(dGradActual_);
    uint16_t hGradActual = static_cast<uint16_t>(hGradActual_);
    uint32_t dGradActualStart = static_cast<uint32_t>(dGradStart_);
    uint32_t hGradActualStart = static_cast<uint32_t>(hGradStart_);
    uint32_t wGradActualStart = static_cast<uint32_t>(wGradStart_);
    int32_t divisorOverride = static_cast<int32_t>(tilingData_->divisorOverride);

    uint16_t kD = static_cast<uint16_t>(tilingData_->dKernel);
    uint16_t kH = static_cast<uint16_t>(tilingData_->hKernel);
    uint16_t kW = static_cast<uint16_t>(tilingData_->wKernel);
    uint16_t padD = static_cast<uint16_t>(tilingData_->padFrontD);
    uint16_t padH = static_cast<uint16_t>(tilingData_->padTopH);
    uint16_t padW = static_cast<uint16_t>(tilingData_->padLeftW);
    uint16_t padBackD = static_cast<uint16_t>(tilingData_->padBackD);
    uint16_t padDownH = static_cast<uint16_t>(tilingData_->padDownH);
    uint16_t padRightW = static_cast<uint16_t>(tilingData_->padRightW);
    uint32_t strideD = static_cast<uint32_t>(tilingData_->dStride);
    uint32_t strideH = static_cast<uint32_t>(tilingData_->hStride);
    uint32_t strideW = static_cast<uint32_t>(tilingData_->wStride);
    uint16_t wProBatchSize = curWProBatchSize_;

    uint32_t wFullBatchCount = wGradActual / wProBatchSize;
    uint16_t computeSizeFp32 = V_REG_SIZE / sizeof(float);
    uint16_t repeatimes = wFullBatchCount / computeSizeFp32;
    uint16_t wRemain = wGradActual - repeatimes * wProBatchSize * computeSizeFp32;
    uint32_t wRemainBatchCount = wRemain / wProBatchSize;
    uint16_t wRemainTail = wRemain % wProBatchSize;
    uint32_t one = 1;
    uint32_t all = computeSizeFp32;

    for (uint16_t highIdx = 0; highIdx < highAxisActual; ++highIdx) {
        uint32_t highGradOffset = highIdx * dGradActual * hGradActual * wGradAligned;
        uint32_t highOutputOffset = highIdx * dOutputActual * hOutputActual * wOutputAligned;
        for (uint16_t dIdx = 0; dIdx < dGradActual; dIdx++) {
            for (uint16_t hIdx = 0; hIdx < hGradActual; hIdx++) {
                __VEC_SCOPE__
                {
                    AscendC::MicroAPI::RegTensor<int32_t> zeroConstReg;
                    AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
                    AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
                    AscendC::MicroAPI::RegTensor<int32_t> dMaxReg;
                    AscendC::MicroAPI::Duplicate(zeroConstReg, static_cast<int32_t>(0));
                    if constexpr (IS_CHECK_RANGE == 1) {
                        AscendC::MicroAPI::Duplicate(wMaxReg, static_cast<int32_t>(wOutputActual));
                        AscendC::MicroAPI::Duplicate(hMaxReg, static_cast<int32_t>(hOutputActual));
                        AscendC::MicroAPI::Duplicate(dMaxReg, static_cast<int32_t>(dOutputActual));
                    }

                    AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
                    AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                    AscendC::MicroAPI::RegTensor<int32_t> wIndexReg;
                    AscendC::MicroAPI::RegTensor<int32_t> divisorReg;

                    AscendC::MicroAPI::RegTensor<T3, Trait> initialWRegIdx;
                    AscendC::MicroAPI::RegTensor<T3, Trait> outWStart;
                    AscendC::MicroAPI::RegTensor<T3, Trait> zeroConstRegT;
                    if constexpr (COUNT_PAD == 0) {
                        AscendC::MicroAPI::Duplicate(zeroConstRegT, static_cast<T3>(0));
                    }

                    AscendC::MicroAPI::MaskReg allMaskU32 =
                        AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                    GenInitial1DIndices<int32_t>((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndex,
                                                 wProBatchSize);
                    GenInitial1DIndices<T3, Trait>(initialWRegIdx, wProBatchSize);

                    T3 hGradOffsetT = hIdx + hGradActualStart;
                    T3 dGradOffsetT = dIdx + dGradActualStart;
                    int32_t hIndex = static_cast<int32_t>(hGradOffsetT * strideH - curHIndex - padH);
                    int32_t dIndex = static_cast<int32_t>(dGradOffsetT * strideD - curDIndex - padD);
                    int32_t hkStart = hIndex >= 0 ? 0 : (-hIndex);
                    int32_t hkEnd = (hOutputActual - hIndex) > kH ? kH : (hOutputActual - hIndex);
                    int32_t dkStart = dIndex >= 0 ? 0 : (-dIndex);
                    int32_t dkEnd = (dOutputActual - dIndex) > kD ? kD : (dOutputActual - dIndex);

                    for (uint16_t wRepeatIdx = 0; wRepeatIdx < repeatimes; wRepeatIdx++) {
                        for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                            T3 wGradOffset = wBatchIdx + wRepeatIdx * computeSizeFp32 * wProBatchSize + wGradActualStart;
                            uint32_t offset = wBatchIdx + wRepeatIdx * computeSizeFp32 * wProBatchSize +
                                              (dIdx * hGradActual + hIdx) * wGradAligned + highGradOffset;
                            AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);

                            ComputeOutRegStart<T3, Trait>(outWStart, initialWRegIdx, wGradOffset, strideW);
                            ComputeOutAxIndex<T3, Trait>(wIndexReg, outWStart, curWIndex, padW, all);
                            AscendC::MicroAPI::RegTensor<T3, Trait> outHStart;
                            AscendC::MicroAPI::RegTensor<T3, Trait> outDStart;
                            AscendC::MicroAPI::Duplicate(outHStart, static_cast<T3>(hGradOffsetT * strideH));
                            AscendC::MicroAPI::Duplicate(outDStart, static_cast<T3>(dGradOffsetT * strideD));
                            GenDivisor3D<T3, Trait, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>(
                                divisorReg, outDStart, outHStart, outWStart, zeroConstRegT, dOutput, hOutput, wOutput,
                                padD, padH, padW, padBackD, padDownH, padRightW, kD, kH, kW, divisorOverride, all);
                            AscendC::MicroAPI::RegTensor<int32_t> dIndexReg;
                            AscendC::MicroAPI::RegTensor<int32_t> hIndexReg;
                            AscendC::MicroAPI::RegTensor<int32_t> highIdxReg;
                            AscendC::MicroAPI::Duplicate((AscendC::MicroAPI::RegTensor<int32_t>&)dIndexReg,
                                                         static_cast<int32_t>(dIndex));
                            AscendC::MicroAPI::Duplicate((AscendC::MicroAPI::RegTensor<int32_t>&)hIndexReg,
                                                         static_cast<int32_t>(hIndex));
                            AscendC::MicroAPI::Duplicate((AscendC::MicroAPI::RegTensor<int32_t>&)highIdxReg,
                                                         static_cast<int32_t>(0));
                            DoSingleNCDHW<T1, IS_CHECK_RANGE>(
                                yAddr, gradAddr, parallelRegIndex, all, wOutputAligned, highOutputOffset, zeroConstReg,
                                dMaxReg, hMaxReg, wMaxReg, kD, kH, kW, divisorReg, dIndexReg, hIndexReg, wIndexReg,
                                highIdxReg);
                        }
                    }
                    // tail partial batch
                    AscendC::MicroAPI::RegTensor<T3, Trait> outHStart;
                    AscendC::MicroAPI::RegTensor<T3, Trait> outDStart;
                    AscendC::MicroAPI::Duplicate(outHStart, static_cast<T3>(hGradOffsetT * strideH));
                    AscendC::MicroAPI::Duplicate(outDStart, static_cast<T3>(dGradOffsetT * strideD));
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                        T3 wGradOffset = wBatchIdx + wRemainBatchCount * wProBatchSize +
                                         repeatimes * computeSizeFp32 * wProBatchSize + wGradActualStart;
                        uint32_t offset = wBatchIdx + wRemainBatchCount * wProBatchSize +
                                          repeatimes * computeSizeFp32 * wProBatchSize +
                                          (dIdx * hGradActual + hIdx) * wGradAligned + highGradOffset;
                        AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
                        AscendC::MicroAPI::Duplicate(outWStart, static_cast<T3>(wGradOffset * strideW));
                        ComputeOutAxIndex<T3, Trait>(wIndexReg, outWStart, curWIndex, padW, one);
                        GenDivisor3D<T3, Trait, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>(
                            divisorReg, outDStart, outHStart, outWStart, zeroConstRegT, dOutput, hOutput, wOutput,
                            padD, padH, padW, padBackD, padDownH, padRightW, kD, kH, kW, divisorOverride, one);
                        AscendC::MicroAPI::RegTensor<int32_t> dIndexReg;
                        AscendC::MicroAPI::RegTensor<int32_t> hIndexReg;
                        AscendC::MicroAPI::RegTensor<int32_t> highIdxReg;
                        AscendC::MicroAPI::Duplicate((AscendC::MicroAPI::RegTensor<int32_t>&)dIndexReg,
                                                     static_cast<int32_t>(dIndex));
                        AscendC::MicroAPI::Duplicate((AscendC::MicroAPI::RegTensor<int32_t>&)hIndexReg,
                                                     static_cast<int32_t>(hIndex));
                        AscendC::MicroAPI::Duplicate((AscendC::MicroAPI::RegTensor<int32_t>&)highIdxReg,
                                                     static_cast<int32_t>(0));
                        DoSingleNCDHW<T1, IS_CHECK_RANGE>(
                            yAddr, gradAddr, parallelRegIndex, one, wOutputAligned, highOutputOffset, zeroConstReg,
                            dMaxReg, hMaxReg, wMaxReg, kD, kH, kW, divisorReg, dIndexReg, hIndexReg, wIndexReg,
                            highIdxReg);
                    }
                }
            }
        }
    }
}

// multipleLineProcessVF1: outer D loop, inner H x W concurrency.
template <typename T1, typename T3, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE, const uint32_t COUNT_PAD>
template <const MicroAPI::RegTrait& Trait>
__aicore__ inline void AvgPool3DGradNCDHW<T1, T3, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>::multipleLineProcessVF1(
    __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ uint32_t* helpAddr,
    __local_mem__ T3* helpAddrT3)
{
    int64_t dOutput = tilingData_->dOutput;
    int64_t hOutput = tilingData_->hOutput;
    int64_t wOutput = tilingData_->wOutput;
    int64_t dOutputActual = dOutputActual_;
    int64_t hOutputActual = hOutputActual_;
    int64_t wOutputActual = wOutputActual_;
    int64_t wOutputAligned = wOutputAligned_;
    uint16_t highAxisActual = static_cast<uint16_t>(highAxisActual_);
    int64_t curDIndex = dAxisIndex_ * tilingData_->dOutputInner;
    int64_t curHIndex = hAxisIndex_ * tilingData_->hOutputInner;
    int64_t curWIndex = wAxisIndex_ * tilingData_->wOutputInner;
    int64_t wGradActual = wGradActual_;
    int64_t wGradAligned = wGradAligned_;
    uint16_t dGradActual = static_cast<uint16_t>(dGradActual_);
    uint16_t hGradActual = static_cast<uint16_t>(hGradActual_);
    uint32_t dGradActualStart = static_cast<uint32_t>(dGradStart_);
    uint32_t hGradActualStart = static_cast<uint32_t>(hGradStart_);
    uint32_t wGradActualStart = static_cast<uint32_t>(wGradActualStart_);
    int32_t divisorOverride = static_cast<int32_t>(tilingData_->divisorOverride);

    uint16_t kD = static_cast<uint16_t>(tilingData_->dKernel);
    uint16_t kH = static_cast<uint16_t>(tilingData_->hKernel);
    uint16_t kW = static_cast<uint16_t>(tilingData_->wKernel);
    uint16_t padD = static_cast<uint16_t>(tilingData_->padFrontD);
    uint16_t padH = static_cast<uint16_t>(tilingData_->padTopH);
    uint16_t padW = static_cast<uint16_t>(tilingData_->padLeftW);
    uint16_t padBackD = static_cast<uint16_t>(tilingData_->padBackD);
    uint16_t padDownH = static_cast<uint16_t>(tilingData_->padDownH);
    uint16_t padRightW = static_cast<uint16_t>(tilingData_->padRightW);
    uint32_t strideD = static_cast<uint32_t>(tilingData_->dStride);
    uint32_t strideH = static_cast<uint32_t>(tilingData_->hStride);
    uint32_t strideW = static_cast<uint32_t>(tilingData_->wStride);
    uint16_t hProBatchSize = curHProBatchSize_;
    uint16_t wProBatchSize = curWProBatchSize_;

    uint32_t wFullBatchCount = wGradActual / wProBatchSize;
    uint16_t hFullBatchCount = hGradActual / hProBatchSize;
    uint16_t wRemainTail = wGradActual % wProBatchSize;
    uint16_t hConcurrentCount = V_REG_SIZE / (wFullBatchCount * sizeof(float));
    uint16_t blockConcurrentCount = hFullBatchCount / hConcurrentCount;
    uint16_t hRemain = hGradActual - blockConcurrentCount * hConcurrentCount * hProBatchSize;
    uint16_t hRemainBatchCount = hRemain / hProBatchSize;
    uint16_t hRemainTail = hRemain - hRemainBatchCount * hProBatchSize;
    uint32_t maskBlock = wFullBatchCount * hConcurrentCount;
    uint32_t maskRemainBatch = wFullBatchCount * hRemainBatchCount;
    uint32_t maskRemainTail = wFullBatchCount;

    for (uint16_t highIdx = 0; highIdx < highAxisActual; ++highIdx) {
        uint32_t highGradOffset = highIdx * dGradActual * hGradActual * wGradAligned;
        uint32_t highOutputOffset = highIdx * dOutputActual * hOutputActual * wOutputAligned;
        for (uint16_t dIdx = 0; dIdx < dGradActual; dIdx++) {
            T3 dGradOffsetT = dIdx + dGradActualStart;
            int32_t dIndex = static_cast<int32_t>(dGradOffsetT * strideD - curDIndex - padD);
            int32_t dkStart = dIndex >= 0 ? 0 : (-dIndex);
            int32_t dkEnd = (dOutputActual - dIndex) > kD ? kD : (dOutputActual - dIndex);

            __VEC_SCOPE__
            {
                AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
                AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndexOne;
                GenInitial2DIndices((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndex, wProBatchSize,
                                    hProBatchSize, wGradAligned, wFullBatchCount);
                Gen2DIndexOne((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndexOne, hProBatchSize, wGradAligned);
                AscendC::MicroAPI::MaskReg allMask =
                    AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                AscendC::MicroAPI::DataCopy(helpAddr, initialRegIndex, allMask);
                AscendC::MicroAPI::DataCopy(helpAddr + V_REG_SIZE / sizeof(uint32_t), initialRegIndexOne, allMask);
            }
            __VEC_SCOPE__
            {
                AscendC::MicroAPI::RegTensor<T3, Trait> initialWRegIdx;
                AscendC::MicroAPI::RegTensor<T3, Trait> initialHRegIdx;
                AscendC::MicroAPI::RegTensor<T3, Trait> initialHRegIdxOne;
                GenGatterIndex2D<T3, Trait>(initialWRegIdx, 0, wFullBatchCount, wProBatchSize);
                GenGatterIndex2D<T3, Trait>(initialHRegIdx, hProBatchSize, wFullBatchCount, 0);
                GenInitial1DIndices<T3, Trait>(initialHRegIdxOne, hProBatchSize);
                AscendC::MicroAPI::MaskReg allMaskT3 =
                    AscendC::MicroAPI::CreateMask<T3, AscendC::MicroAPI::MaskPattern::ALL, Trait>();
                AscendC::MicroAPI::DataCopy(helpAddrT3, initialWRegIdx, allMaskT3);
                AscendC::MicroAPI::DataCopy(helpAddrT3 + INDEX_TWO * V_REG_SIZE / sizeof(T3), initialHRegIdx, allMaskT3);
                AscendC::MicroAPI::DataCopy(helpAddrT3 + INDEX_TWO * INDEX_TWO * V_REG_SIZE / sizeof(T3),
                                            initialHRegIdxOne, allMaskT3);
            }

            for (uint16_t hIdx = 0; hIdx < blockConcurrentCount; hIdx++) {
                for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
                    __VEC_SCOPE__
                    {
                        AscendC::MicroAPI::RegTensor<int32_t> zeroConstReg;
                        AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
                        AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
                        AscendC::MicroAPI::RegTensor<int32_t> dMaxReg;
                        AscendC::MicroAPI::Duplicate(zeroConstReg, static_cast<int32_t>(0));
                        if constexpr (IS_CHECK_RANGE == 1) {
                            AscendC::MicroAPI::Duplicate(wMaxReg, static_cast<int32_t>(wOutputActual));
                            AscendC::MicroAPI::Duplicate(hMaxReg, static_cast<int32_t>(hOutputActual));
                            AscendC::MicroAPI::Duplicate(dMaxReg, static_cast<int32_t>(dOutputActual));
                        }
                        AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
                        AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndexOne;
                        AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                        AscendC::MicroAPI::RegTensor<int32_t> wIndexReg;
                        AscendC::MicroAPI::RegTensor<int32_t> hIndexReg;
                        AscendC::MicroAPI::RegTensor<int32_t> divisorReg;
                        AscendC::MicroAPI::RegTensor<T3, Trait> initialWRegIdx;
                        AscendC::MicroAPI::RegTensor<T3, Trait> initialHRegIdx;
                        AscendC::MicroAPI::RegTensor<T3, Trait> initialHRegIdxOne;
                        AscendC::MicroAPI::RegTensor<T3, Trait> outWStart;
                        AscendC::MicroAPI::RegTensor<T3, Trait> outHStart;
                        AscendC::MicroAPI::RegTensor<T3, Trait> outDStart;
                        AscendC::MicroAPI::RegTensor<T3, Trait> zeroConstRegT;
                        if constexpr (COUNT_PAD == 0) {
                            AscendC::MicroAPI::Duplicate(zeroConstRegT, static_cast<T3>(0));
                        }
                        AscendC::MicroAPI::MaskReg allMaskU32 =
                            AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();

                        AscendC::MicroAPI::DataCopy(initialRegIndex, helpAddr);
                        AscendC::MicroAPI::DataCopy(initialRegIndexOne, helpAddr + V_REG_SIZE / sizeof(uint32_t));
                        AscendC::MicroAPI::DataCopy(initialWRegIdx, helpAddrT3);
                        AscendC::MicroAPI::DataCopy(initialHRegIdx, helpAddrT3 + INDEX_TWO * V_REG_SIZE / sizeof(T3));
                        AscendC::MicroAPI::DataCopy(initialHRegIdxOne,
                                                    helpAddrT3 + INDEX_TWO * INDEX_TWO * V_REG_SIZE / sizeof(T3));

                        T3 hGradOffset = hProBatchIdx + hIdx * hProBatchSize * hConcurrentCount + hGradActualStart;
                        ComputeOutRegStart<T3, Trait>(outHStart, initialHRegIdx, hGradOffset, strideH);
                        AscendC::MicroAPI::Duplicate(outDStart, static_cast<T3>(dGradOffsetT * strideD));
                        int32_t hIndex = static_cast<int32_t>(hGradOffset * strideH - curHIndex - padH);
                        int32_t hkStart = hIndex >= 0 ? 0 : (-hIndex);
                        int32_t hkEnd = (hOutputActual - hIndex) > kH ? kH : (hOutputActual - hIndex);

                        for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                            T3 wGradOffset = wBatchIdx + wGradActualStart;
                            uint32_t offset = wBatchIdx + hProBatchIdx * wGradAligned +
                                              hIdx * wGradAligned * hProBatchSize * hConcurrentCount + highGradOffset;
                            AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
                            ComputeOutRegStart<T3, Trait>(outWStart, initialWRegIdx, wGradOffset, strideW);
                            ComputeOutAxIndex<T3, Trait>(wIndexReg, outWStart, curWIndex, padW, maskBlock);
                            AscendC::MicroAPI::Duplicate((AscendC::MicroAPI::RegTensor<int32_t>&)hIndexReg,
                                                         static_cast<int32_t>(hIndex));
                            GenDivisor3D<T3, Trait, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>(
                                divisorReg, outDStart, outHStart, outWStart, zeroConstRegT, dOutput, hOutput, wOutput,
                                padD, padH, padW, padBackD, padDownH, padRightW, kD, kH, kW, divisorOverride, maskBlock);
                            AscendC::MicroAPI::RegTensor<int32_t> dIndexReg;
                            AscendC::MicroAPI::RegTensor<int32_t> highIdxReg;
                            AscendC::MicroAPI::Duplicate((AscendC::MicroAPI::RegTensor<int32_t>&)dIndexReg,
                                                         static_cast<int32_t>(dIndex));
                            AscendC::MicroAPI::Duplicate((AscendC::MicroAPI::RegTensor<int32_t>&)highIdxReg,
                                                         static_cast<int32_t>(0));
                            DoSingleNCDHW<T1, IS_CHECK_RANGE>(
                                yAddr, gradAddr, parallelRegIndex, maskBlock, wOutputAligned, highOutputOffset,
                                zeroConstReg, dMaxReg, hMaxReg, wMaxReg, kD, kH, kW, divisorReg, dIndexReg, hIndexReg,
                                wIndexReg, highIdxReg);
                        }
                    }
                }
            }
        }
    }
}

// multipleLineProcessVF1D: outer highAxis scalar loop, inner D x H x W concurrency.
template <typename T1, typename T3, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE, const uint32_t COUNT_PAD>
template <const MicroAPI::RegTrait& Trait>
__aicore__ inline void AvgPool3DGradNCDHW<T1, T3, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>::multipleLineProcessVF1D(
    __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ uint32_t* helpAddr,
    __local_mem__ T3* helpAddrT3)
{
    int64_t dOutput = tilingData_->dOutput;
    int64_t hOutput = tilingData_->hOutput;
    int64_t wOutput = tilingData_->wOutput;
    int64_t dOutputActual = dOutputActual_;
    int64_t hOutputActual = hOutputActual_;
    int64_t wOutputActual = wOutputActual_;
    int64_t wOutputAligned = wOutputAligned_;
    uint16_t highAxisActual = static_cast<uint16_t>(highAxisActual_);
    int64_t curDIndex = dAxisIndex_ * tilingData_->dOutputInner;
    int64_t curHIndex = hAxisIndex_ * tilingData_->hOutputInner;
    int64_t curWIndex = wAxisIndex_ * tilingData_->wOutputInner;
    int64_t wGradActual = wGradActual_;
    int64_t wGradAligned = wGradAligned_;
    uint16_t dGradActual = static_cast<uint16_t>(dGradActual_);
    uint16_t hGradActual = static_cast<uint16_t>(hGradActual_);
    uint32_t dGradActualStart = static_cast<uint32_t>(dGradStart_);
    uint32_t hGradActualStart = static_cast<uint32_t>(hGradStart_);
    uint32_t wGradActualStart = static_cast<uint32_t>(wGradStart_);
    int32_t divisorOverride = static_cast<int32_t>(tilingData_->divisorOverride);

    uint16_t kD = static_cast<uint16_t>(tilingData_->dKernel);
    uint16_t kH = static_cast<uint16_t>(tilingData_->hKernel);
    uint16_t kW = static_cast<uint16_t>(tilingData_->wKernel);
    uint16_t padD = static_cast<uint16_t>(tilingData_->padFrontD);
    uint16_t padH = static_cast<uint16_t>(tilingData_->padTopH);
    uint16_t padW = static_cast<uint16_t>(tilingData_->padLeftW);
    uint16_t padBackD = static_cast<uint16_t>(tilingData_->padBackD);
    uint16_t padDownH = static_cast<uint16_t>(tilingData_->padDownH);
    uint16_t padRightW = static_cast<uint16_t>(tilingData_->padRightW);
    uint32_t strideD = static_cast<uint32_t>(tilingData_->dStride);
    uint32_t strideH = static_cast<uint32_t>(tilingData_->hStride);
    uint32_t strideW = static_cast<uint32_t>(tilingData_->wStride);
    uint16_t dProBatchSize = curDProBatchSize_;
    uint16_t hProBatchSize = curHProBatchSize_;
    uint16_t wProBatchSize = curWProBatchSize_;

    uint32_t wFullBatchCount = wGradActual / wProBatchSize;
    uint16_t hFullBatchCount = hGradActual / hProBatchSize;
    uint16_t dFullBatchCount = dGradActual / dProBatchSize;
    uint16_t wRemainTail = wGradActual % wProBatchSize;
    uint16_t hRemainTail = hGradActual - hFullBatchCount * hProBatchSize;
    uint16_t whFullBatchCount = wFullBatchCount * hFullBatchCount;

    uint16_t dConcurrentCount = V_REG_SIZE / (whFullBatchCount * sizeof(float));
    uint16_t blockConcurrentCount = dFullBatchCount / dConcurrentCount;
    uint16_t dRemain = dGradActual - blockConcurrentCount * dConcurrentCount * dProBatchSize;
    uint16_t dRemainBatchCount = dRemain / dProBatchSize;
    uint16_t dRemainTail = dRemain - dRemainBatchCount * dProBatchSize;

    uint32_t maskBlock = whFullBatchCount * dConcurrentCount;
    uint32_t maskRemainBatch = whFullBatchCount * dRemainBatchCount;
    uint32_t maskRemainTail = whFullBatchCount;

    for (uint16_t highIdx = 0; highIdx < highAxisActual; ++highIdx) {
        uint32_t highGradOffset = highIdx * dGradActual * hGradActual * wGradAligned;
        uint32_t highOutputOffset = highIdx * dOutputActual * hOutputActual * wOutputAligned;

        __VEC_SCOPE__
        {
            AscendC::MicroAPI::RegTensor<uint32_t> initial3DRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> initial3DRegIndexOne;
            AscendC::MicroAPI::RegTensor<uint32_t> initial2DRegIndex;
            GenInitial3DIndices((AscendC::MicroAPI::RegTensor<int32_t>&)initial3DRegIndex, wProBatchSize, hProBatchSize,
                                wGradAligned, wFullBatchCount, hFullBatchCount, hGradActual);
            Gen3DIndexOne((AscendC::MicroAPI::RegTensor<int32_t>&)initial3DRegIndexOne, hProBatchSize, wGradAligned,
                          hFullBatchCount, hGradActual);
            GenInitial2DIndices((AscendC::MicroAPI::RegTensor<int32_t>&)initial2DRegIndex, wProBatchSize, hProBatchSize,
                                wGradAligned, wFullBatchCount);
            AscendC::MicroAPI::MaskReg allMask =
                AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
            AscendC::MicroAPI::DataCopy(helpAddr, initial3DRegIndex, allMask);
            AscendC::MicroAPI::DataCopy(helpAddr + V_REG_SIZE / sizeof(uint32_t), initial3DRegIndexOne, allMask);
            AscendC::MicroAPI::DataCopy(helpAddr + INDEX_TWO * V_REG_SIZE / sizeof(uint32_t), initial2DRegIndex,
                                        allMask);
        }
        __VEC_SCOPE__
        {
            AscendC::MicroAPI::RegTensor<T3, Trait> initial3DRegWIdx;
            AscendC::MicroAPI::RegTensor<T3, Trait> initial3DRegHIdx;
            AscendC::MicroAPI::RegTensor<T3, Trait> initial3DRegDIdx;
            AscendC::MicroAPI::RegTensor<T3, Trait> initial3DRegDIdxOne;
            GenGatterIndex3D<T3, Trait>(initial3DRegWIdx, 0, whFullBatchCount, 0, wFullBatchCount, wProBatchSize);
            GenGatterIndex3D<T3, Trait>(initial3DRegHIdx, 0, whFullBatchCount, hProBatchSize, wFullBatchCount, 0);
            GenGatterIndex3D<T3, Trait>(initial3DRegDIdx, dProBatchSize, whFullBatchCount, 0, hFullBatchCount, 0);
            GenInitial1DIndices<T3, Trait>(initial3DRegDIdxOne, dProBatchSize);
            AscendC::MicroAPI::MaskReg allMaskT3 =
                AscendC::MicroAPI::CreateMask<T3, AscendC::MicroAPI::MaskPattern::ALL, Trait>();
            AscendC::MicroAPI::DataCopy(helpAddrT3, initial3DRegWIdx, allMaskT3);
            AscendC::MicroAPI::DataCopy(helpAddrT3 + INDEX_TWO * V_REG_SIZE / sizeof(T3), initial3DRegHIdx, allMaskT3);
            AscendC::MicroAPI::DataCopy(helpAddrT3 + INDEX_TWO * INDEX_TWO * V_REG_SIZE / sizeof(T3), initial3DRegDIdx,
                                        allMaskT3);
            AscendC::MicroAPI::DataCopy(helpAddrT3 + INDEX_THREE * INDEX_TWO * V_REG_SIZE / sizeof(T3),
                                        initial3DRegDIdxOne, allMaskT3);
        }

        for (uint16_t dIdx = 0; dIdx < blockConcurrentCount; dIdx++) {
            for (uint16_t dProBatchIdx = 0; dProBatchIdx < dProBatchSize; dProBatchIdx++) {
                __VEC_SCOPE__
                {
                    AscendC::MicroAPI::RegTensor<int32_t> zeroConstReg;
                    AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
                    AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
                    AscendC::MicroAPI::RegTensor<int32_t> dMaxReg;
                    AscendC::MicroAPI::Duplicate(zeroConstReg, static_cast<int32_t>(0));
                    if constexpr (IS_CHECK_RANGE == 1) {
                        AscendC::MicroAPI::Duplicate(wMaxReg, static_cast<int32_t>(wOutputActual));
                        AscendC::MicroAPI::Duplicate(hMaxReg, static_cast<int32_t>(hOutputActual));
                        AscendC::MicroAPI::Duplicate(dMaxReg, static_cast<int32_t>(dOutputActual));
                    }

                    AscendC::MicroAPI::RegTensor<uint32_t> initial3DRegIndex;
                    AscendC::MicroAPI::RegTensor<uint32_t> initial3DRegIndexOne;
                    AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                    AscendC::MicroAPI::RegTensor<int32_t> wIndexReg;
                    AscendC::MicroAPI::RegTensor<int32_t> hIndexReg;
                    AscendC::MicroAPI::RegTensor<int32_t> dIndexReg;
                    AscendC::MicroAPI::RegTensor<int32_t> divisorReg;

                    AscendC::MicroAPI::RegTensor<T3, Trait> initialWRegIdx;
                    AscendC::MicroAPI::RegTensor<T3, Trait> initialHRegIdx;
                    AscendC::MicroAPI::RegTensor<T3, Trait> initialDRegIdx;
                    AscendC::MicroAPI::RegTensor<T3, Trait> initialDRegIdxOne;
                    AscendC::MicroAPI::RegTensor<T3, Trait> outWStart;
                    AscendC::MicroAPI::RegTensor<T3, Trait> outHStart;
                    AscendC::MicroAPI::RegTensor<T3, Trait> outDStart;
                    AscendC::MicroAPI::RegTensor<T3, Trait> zeroConstRegT;
                    if constexpr (COUNT_PAD == 0) {
                        AscendC::MicroAPI::Duplicate(zeroConstRegT, static_cast<T3>(0));
                    }
                    AscendC::MicroAPI::MaskReg allMaskU32 =
                        AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();

                    AscendC::MicroAPI::DataCopy(initial3DRegIndex, helpAddr);
                    AscendC::MicroAPI::DataCopy(initial3DRegIndexOne, helpAddr + V_REG_SIZE / sizeof(uint32_t));
                    AscendC::MicroAPI::DataCopy(initialWRegIdx, helpAddrT3);
                    AscendC::MicroAPI::DataCopy(initialHRegIdx, helpAddrT3 + INDEX_TWO * V_REG_SIZE / sizeof(T3));
                    AscendC::MicroAPI::DataCopy(initialDRegIdx, helpAddrT3 + INDEX_TWO * INDEX_TWO * V_REG_SIZE / sizeof(T3));
                    AscendC::MicroAPI::DataCopy(initialDRegIdxOne, helpAddrT3 + INDEX_THREE * INDEX_TWO * V_REG_SIZE / sizeof(T3));

                    T3 dGradOffset = dProBatchIdx + dIdx * dProBatchSize * dConcurrentCount + dGradActualStart;
                    ComputeOutRegStart<T3, Trait>(outDStart, initialDRegIdx, dGradOffset, strideD);

                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                        T3 wGradOffset = wBatchIdx + wGradActualStart;
                        uint32_t offset = wBatchIdx + dProBatchIdx * wGradAligned * hFullBatchCount +
                                          dIdx * wGradAligned * hFullBatchCount * dProBatchSize * dConcurrentCount +
                                          highGradOffset;
                        AscendC::MicroAPI::Adds(parallelRegIndex, initial3DRegIndex, offset, allMaskU32);
                        ComputeOutRegStart<T3, Trait>(outWStart, initialWRegIdx, wGradOffset, strideW);
                        ComputeOutAxIndex<T3, Trait>(wIndexReg, outWStart, curWIndex, padW, maskBlock);
                        ComputeOutRegStart<T3, Trait>(outHStart, initialHRegIdx, hGradActualStart, strideH);
                        ComputeOutAxIndex<T3, Trait>(hIndexReg, outHStart, curHIndex, padH, maskBlock);
                        ComputeOutAxIndex<T3, Trait>(dIndexReg, outDStart, curDIndex, padD, maskBlock);
                        GenDivisor3D<T3, Trait, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>(
                            divisorReg, outDStart, outHStart, outWStart, zeroConstRegT, dOutput, hOutput, wOutput,
                            padD, padH, padW, padBackD, padDownH, padRightW, kD, kH, kW, divisorOverride, maskBlock);
                        AscendC::MicroAPI::RegTensor<int32_t> highIdxReg;
                        AscendC::MicroAPI::Duplicate((AscendC::MicroAPI::RegTensor<int32_t>&)highIdxReg,
                                                     static_cast<int32_t>(0));
                        DoSingleNCDHW<T1, IS_CHECK_RANGE>(
                            yAddr, gradAddr, parallelRegIndex, maskBlock, wOutputAligned, highOutputOffset,
                            zeroConstReg, dMaxReg, hMaxReg, wMaxReg, kD, kH, kW, divisorReg, dIndexReg, hIndexReg,
                            wIndexReg, highIdxReg);
                    }
                }
            }
        }

        // D remaining whole batches (scalar D loop, H x W vector concurrency).
        for (uint16_t dRemainIdx = 0; dRemainIdx < dRemainBatchCount; dRemainIdx++) {
            int64_t dStartBase = dIdx * dProBatchSize * dConcurrentCount + dProBatchSize;
            (void)dStartBase;
            T3 dGradOff = dRemainIdx + blockConcurrentCount * dConcurrentCount * dProBatchSize + dGradActualStart;
            int64_t dIndexOfs = static_cast<int64_t>(dRemainIdx + blockConcurrentCount * dConcurrentCount * dProBatchSize);
            int32_t dIndexScalar = static_cast<int32_t>((dRemainIdx + blockConcurrentCount * dConcurrentCount * dProBatchSize) * strideD - curDIndex - padD);
            int32_t dkStart = dIndexScalar > 0 ? 0 : (-dIndexScalar);
            int32_t dkEnd = (dOutputActual - dIndexScalar) > kD ? kD : (dOutputActual - dIndexScalar);
            __VEC_SCOPE__
            {
                AscendC::MicroAPI::RegTensor<uint32_t> initial2DRegIndex;
                AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                AscendC::MicroAPI::RegTensor<int32_t> wIndexReg;
                AscendC::MicroAPI::RegTensor<int32_t> hIndexReg;
                AscendC::MicroAPI::RegTensor<int32_t> dIndexReg;
                AscendC::MicroAPI::RegTensor<int32_t> divisorReg;
                AscendC::MicroAPI::RegTensor<T3, Trait> initialWRegIdx;
                AscendC::MicroAPI::RegTensor<T3, Trait> initialHRegIdx;
                AscendC::MicroAPI::RegTensor<T3, Trait> outWStart;
                AscendC::MicroAPI::RegTensor<T3, Trait> outHStart;
                AscendC::MicroAPI::RegTensor<T3, Trait> outDStart;
                AscendC::MicroAPI::RegTensor<T3, Trait> zeroConstRegT;
                AscendC::MicroAPI::RegTensor<int32_t> zeroConstReg;
                AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
                AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
                AscendC::MicroAPI::RegTensor<int32_t> dMaxReg;
                AscendC::MicroAPI::Duplicate(zeroConstReg, static_cast<int32_t>(0));
                if constexpr (IS_CHECK_RANGE == 1) {
                    AscendC::MicroAPI::Duplicate(wMaxReg, static_cast<int32_t>(wOutputActual));
                    AscendC::MicroAPI::Duplicate(hMaxReg, static_cast<int32_t>(hOutputActual));
                    AscendC::MicroAPI::Duplicate(dMaxReg, static_cast<int32_t>(dOutputActual));
                }
                if constexpr (COUNT_PAD == 0) {
                    AscendC::MicroAPI::Duplicate(zeroConstRegT, static_cast<T3>(0));
                }
                AscendC::MicroAPI::MaskReg allMaskU32 =
                    AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                AscendC::MicroAPI::DataCopy(initial2DRegIndex, helpAddr + INDEX_TWO * V_REG_SIZE / sizeof(uint32_t));
                AscendC::MicroAPI::DataCopy(initialWRegIdx, helpAddrT3);
                AscendC::MicroAPI::DataCopy(initialHRegIdx, helpAddrT3 + INDEX_TWO * V_REG_SIZE / sizeof(T3));
                AscendC::MicroAPI::Duplicate(outDStart, static_cast<T3>(dGradOff * strideD));
                ComputeOutAxIndex<T3, Trait>(dIndexReg, outDStart, curDIndex, padD, maskRemainBatch);
                for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                    T3 wGradOffset = wBatchIdx + wGradActualStart;
                    uint32_t offset = wBatchIdx + dIndexOfs * hGradActual * wGradAligned + highGradOffset;
                    AscendC::MicroAPI::Adds(parallelRegIndex, initial2DRegIndex, offset, allMaskU32);
                    ComputeOutRegStart<T3, Trait>(outWStart, initialWRegIdx, wGradOffset, strideW);
                    ComputeOutAxIndex<T3, Trait>(wIndexReg, outWStart, curWIndex, padW, maskRemainBatch);
                    ComputeOutRegStart<T3, Trait>(outHStart, initialHRegIdx, hGradActualStart, strideH);
                    ComputeOutAxIndex<T3, Trait>(hIndexReg, outHStart, curHIndex, padH, maskRemainBatch);
                    GenDivisor3D<T3, Trait, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>(
                        divisorReg, outDStart, outHStart, outWStart, zeroConstRegT, dOutput, hOutput, wOutput, padD,
                        padH, padW, padBackD, padDownH, padRightW, kD, kH, kW, divisorOverride, maskRemainBatch);
                    AscendC::MicroAPI::RegTensor<int32_t> highIdxReg;
                    AscendC::MicroAPI::Duplicate((AscendC::MicroAPI::RegTensor<int32_t>&)highIdxReg,
                                                 static_cast<int32_t>(0));
                    DoSingleNCDHW<T1, IS_CHECK_RANGE>(
                        yAddr, gradAddr, parallelRegIndex, maskRemainBatch, wOutputAligned, highOutputOffset,
                        zeroConstReg, dMaxReg, hMaxReg, wMaxReg, kD, kH, kW, divisorReg, dIndexReg, hIndexReg,
                        wIndexReg, highIdxReg);
                }
            }
        }
        (void)dkStart;
        (void)dkEnd;
        // D remaining tail (scalar D points, H x W vector concurrency).
        for (uint16_t dRemainTailIdx = 0; dRemainTailIdx < dRemainTail; dRemainTailIdx++) {
            int64_t dTailOffset = dRemainBatchCount * dProBatchSize + blockConcurrentCount * dConcurrentCount * dProBatchSize + dRemainTailIdx;
            T3 dGradOff = static_cast<T3>(dTailOffset + dGradActualStart);
            int32_t dIndexScalar = static_cast<int32_t>(dTailOffset * strideD - curDIndex - padD);
            int32_t dkStart = dIndexScalar > 0 ? 0 : (-dIndexScalar);
            int32_t dkEnd = (dOutputActual - dIndexScalar) > kD ? kD : (dOutputActual - dIndexScalar);
            __VEC_SCOPE__
            {
                AscendC::MicroAPI::RegTensor<uint32_t> initial2DRegIndex;
                AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                AscendC::MicroAPI::RegTensor<int32_t> wIndexReg;
                AscendC::MicroAPI::RegTensor<int32_t> hIndexReg;
                AscendC::MicroAPI::RegTensor<int32_t> dIndexReg;
                AscendC::MicroAPI::RegTensor<int32_t> divisorReg;
                AscendC::MicroAPI::RegTensor<int32_t> zeroConstReg;
                AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
                AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
                AscendC::MicroAPI::RegTensor<int32_t> dMaxReg;
                AscendC::MicroAPI::RegTensor<T3, Trait> initialWRegIdx;
                AscendC::MicroAPI::RegTensor<T3, Trait> initialHRegIdx;
                AscendC::MicroAPI::RegTensor<T3, Trait> outWStart;
                AscendC::MicroAPI::RegTensor<T3, Trait> outHStart;
                AscendC::MicroAPI::RegTensor<T3, Trait> outDStart;
                AscendC::MicroAPI::RegTensor<T3, Trait> zeroConstRegT;
                AscendC::MicroAPI::Duplicate(zeroConstReg, static_cast<int32_t>(0));
                if constexpr (IS_CHECK_RANGE == 1) {
                    AscendC::MicroAPI::Duplicate(wMaxReg, static_cast<int32_t>(wOutputActual));
                    AscendC::MicroAPI::Duplicate(hMaxReg, static_cast<int32_t>(hOutputActual));
                    AscendC::MicroAPI::Duplicate(dMaxReg, static_cast<int32_t>(dOutputActual));
                }
                if constexpr (COUNT_PAD == 0) {
                    AscendC::MicroAPI::Duplicate(zeroConstRegT, static_cast<T3>(0));
                }
                AscendC::MicroAPI::MaskReg allMaskU32 =
                    AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                AscendC::MicroAPI::DataCopy(initial2DRegIndex, helpAddr + INDEX_TWO * V_REG_SIZE / sizeof(uint32_t));
                AscendC::MicroAPI::DataCopy(initialWRegIdx, helpAddrT3);
                AscendC::MicroAPI::DataCopy(initialHRegIdx, helpAddrT3 + INDEX_TWO * V_REG_SIZE / sizeof(T3));
                AscendC::MicroAPI::Duplicate(outDStart, static_cast<T3>(dGradOff * strideD));
                ComputeOutAxIndex<T3, Trait>(dIndexReg, outDStart, curDIndex, padD, maskRemainTail);
                for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                    T3 wGradOffset = wBatchIdx + wGradActualStart;
                    uint32_t offset = wBatchIdx + dTailOffset * hGradActual * wGradAligned + highGradOffset;
                    AscendC::MicroAPI::Adds(parallelRegIndex, initial2DRegIndex, offset, allMaskU32);
                    ComputeOutRegStart<T3, Trait>(outWStart, initialWRegIdx, wGradOffset, strideW);
                    ComputeOutAxIndex<T3, Trait>(wIndexReg, outWStart, curWIndex, padW, maskRemainTail);
                    ComputeOutRegStart<T3, Trait>(outHStart, initialHRegIdx, hGradActualStart, strideH);
                    ComputeOutAxIndex<T3, Trait>(hIndexReg, outHStart, curHIndex, padH, maskRemainTail);
                    GenDivisor3D<T3, Trait, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>(
                        divisorReg, outDStart, outHStart, outWStart, zeroConstRegT, dOutput, hOutput, wOutput, padD,
                        padH, padW, padBackD, padDownH, padRightW, kD, kH, kW, divisorOverride, maskRemainTail);
                    AscendC::MicroAPI::RegTensor<int32_t> highIdxReg;
                    AscendC::MicroAPI::Duplicate((AscendC::MicroAPI::RegTensor<int32_t>&)highIdxReg,
                                                 static_cast<int32_t>(0));
                    DoSingleNCDHW<T1, IS_CHECK_RANGE>(
                        yAddr, gradAddr, parallelRegIndex, maskRemainTail, wOutputAligned, highOutputOffset,
                        zeroConstReg, dMaxReg, hMaxReg, wMaxReg, kD, kH, kW, divisorReg, dIndexReg, hIndexReg,
                        wIndexReg, highIdxReg);
                }
            }
            (void)dkStart;
            (void)dkEnd;
        }
    }
}

// multipleLineProcessVF2: highAxis x D x H x W four-way concurrency (full).
template <typename T1, typename T3, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE, const uint32_t COUNT_PAD>
template <const MicroAPI::RegTrait& Trait>
__aicore__ inline void AvgPool3DGradNCDHW<T1, T3, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>::multipleLineProcessVF2(
    __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ uint32_t* helpAddr,
    __local_mem__ T3* helpAddrT3)
{
    int64_t dOutput = tilingData_->dOutput;
    int64_t hOutput = tilingData_->hOutput;
    int64_t wOutput = tilingData_->wOutput;
    int64_t dOutputActual = dOutputActual_;
    int64_t hOutputActual = hOutputActual_;
    int64_t wOutputActual = wOutputActual_;
    int64_t wOutputAligned = wOutputAligned_;
    int64_t highAxisActual = highAxisActual_;
    int64_t curDIndex = dAxisIndex_ * tilingData_->dOutputInner;
    int64_t curHIndex = hAxisIndex_ * tilingData_->hOutputInner;
    int64_t curWIndex = wAxisIndex_ * tilingData_->wOutputInner;
    int64_t dGradActual = dGradActual_;
    int64_t hGradActual = hGradActual_;
    int64_t wGradActual = wGradActual_;
    int64_t wGradAligned = wGradAligned_;
    uint32_t dGradActualStart = static_cast<uint32_t>(dGradStart_);
    uint32_t hGradActualStart = static_cast<uint32_t>(hGradStart_);
    uint32_t wGradActualStart = static_cast<uint32_t>(wGradStart_);
    int32_t divisorOverride = static_cast<int32_t>(tilingData_->divisorOverride);
    int64_t highOutStride = wOutputAligned * hOutputActual * dOutputActual;

    uint16_t kD = static_cast<uint16_t>(tilingData_->dKernel);
    uint16_t kH = static_cast<uint16_t>(tilingData_->hKernel);
    uint16_t kW = static_cast<uint16_t>(tilingData_->wKernel);
    uint16_t padD = static_cast<uint16_t>(tilingData_->padFrontD);
    uint16_t padH = static_cast<uint16_t>(tilingData_->padTopH);
    uint16_t padW = static_cast<uint16_t>(tilingData_->padLeftW);
    uint16_t padBackD = static_cast<uint16_t>(tilingData_->padBackD);
    uint16_t padDownH = static_cast<uint16_t>(tilingData_->padDownH);
    uint16_t padRightW = static_cast<uint16_t>(tilingData_->padRightW);
    uint32_t strideD = static_cast<uint32_t>(tilingData_->dStride);
    uint32_t strideH = static_cast<uint32_t>(tilingData_->hStride);
    uint32_t strideW = static_cast<uint32_t>(tilingData_->wStride);
    uint16_t dProBatchSize = curDProBatchSize_;
    uint16_t hProBatchSize = curHProBatchSize_;
    uint16_t wProBatchSize = curWProBatchSize_;

    uint32_t wFullBatchCount = wGradActual / wProBatchSize;
    uint16_t hFullBatchCount = hGradActual / hProBatchSize;
    uint16_t dFullBatchCount = dGradActual / dProBatchSize;
    uint16_t wRemainTail = wGradActual % wProBatchSize;
    uint16_t hRemainTail = hGradActual - hFullBatchCount * hProBatchSize;
    uint16_t dRemainTail = dGradActual - dFullBatchCount * dProBatchSize;
    uint32_t whFullBatchCount = wFullBatchCount * hFullBatchCount;
    uint32_t whdFullBatchCount = whFullBatchCount * dFullBatchCount;

    // Concurrency: iterate high internally; a VEC carries dFullBatch x hFullBatch x wFullBatch.
    uint16_t highConcurrentCount = V_REG_SIZE / (whFullBatchCount * sizeof(float));
    highConcurrentCount = highConcurrentCount > 0 ? highConcurrentCount : 1;
    uint16_t highBlockConcurrentCount = highAxisActual / highConcurrentCount;
    uint16_t highBlockRemainTail = highAxisActual - highBlockConcurrentCount * highConcurrentCount;

    uint32_t mask0 = highConcurrentCount * whFullBatchCount;
    uint32_t mask1 = highConcurrentCount * whFullBatchCount; // not used distinctly in 3D (kept symmetry)
    uint32_t mask2 = highConcurrentCount * hFullBatchCount;
    uint32_t mask3 = highConcurrentCount;
    uint32_t mask4 = highBlockRemainTail * whFullBatchCount;
    uint32_t mask5 = highBlockRemainTail * hFullBatchCount;
    uint32_t mask6 = highBlockRemainTail;

    // Pre-generate 4D grad-plane index (uint32) and D/H/W output coords (T3) into help buffers.
    {
        AscendC::MicroAPI::RegTensor<uint32_t> initial4DRegIndex;
        AscendC::MicroAPI::RegTensor<uint32_t> initial3DRegIndex;
        AscendC::MicroAPI::RegTensor<uint32_t> initial2DRegIndex;
        GenInitial4DIndices((AscendC::MicroAPI::RegTensor<int32_t>&)initial4DRegIndex, wProBatchSize, hProBatchSize,
                            dProBatchSize, wGradAligned, wFullBatchCount, hFullBatchCount, hGradActual, dGradActual);
        GenInitial3DIndices((AscendC::MicroAPI::RegTensor<int32_t>&)initial3DRegIndex, wProBatchSize, hProBatchSize,
                            wGradAligned, wFullBatchCount, hFullBatchCount, hGradActual);
        GenInitial2DIndices((AscendC::MicroAPI::RegTensor<int32_t>&)initial2DRegIndex, wProBatchSize, hProBatchSize,
                            wGradAligned, wFullBatchCount);
        AscendC::MicroAPI::MaskReg allMask =
            AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
        AscendC::MicroAPI::DataCopy(helpAddr, initial4DRegIndex, allMask);
        AscendC::MicroAPI::DataCopy(helpAddr + V_REG_SIZE / sizeof(uint32_t), initial3DRegIndex, allMask);
        AscendC::MicroAPI::DataCopy(helpAddr + INDEX_TWO * V_REG_SIZE / sizeof(uint32_t), initial2DRegIndex, allMask);
    }
    {
        AscendC::MicroAPI::RegTensor<T3, Trait> initial4DRegWIdx;
        AscendC::MicroAPI::RegTensor<T3, Trait> initial4DRegHIdx;
        AscendC::MicroAPI::RegTensor<T3, Trait> initial4DRegDIdx;
        AscendC::MicroAPI::RegTensor<T3, Trait> initial3DRegWIdx;
        AscendC::MicroAPI::RegTensor<T3, Trait> initial3DRegHIdx;
        AscendC::MicroAPI::RegTensor<T3, Trait> initial2DRegWIdx;
        GenGatterIndex4D<T3, Trait>(initial4DRegWIdx, 0, whFullBatchCount, 0, hFullBatchCount, 0, wFullBatchCount,
                                    wProBatchSize);
        GenGatterIndex4D<T3, Trait>(initial4DRegHIdx, 0, whFullBatchCount, hProBatchSize, hFullBatchCount, 0,
                                    wFullBatchCount, 0);
        GenGatterIndex4D<T3, Trait>(initial4DRegDIdx, dProBatchSize, whFullBatchCount, 0, hFullBatchCount, 0,
                                    wFullBatchCount, 0);
        GenGatterIndex3D<T3, Trait>(initial3DRegWIdx, 0, hFullBatchCount, 0, wFullBatchCount, wProBatchSize);
        GenGatterIndex3D<T3, Trait>(initial3DRegHIdx, 0, hFullBatchCount, hProBatchSize, wFullBatchCount, 0);
        GenGatterIndex2D<T3, Trait>(initial2DRegWIdx, 0, wFullBatchCount, wProBatchSize);
        AscendC::MicroAPI::MaskReg allMaskT3 =
            AscendC::MicroAPI::CreateMask<T3, AscendC::MicroAPI::MaskPattern::ALL, Trait>();
        AscendC::MicroAPI::DataCopy(helpAddrT3, initial4DRegWIdx, allMaskT3);
        AscendC::MicroAPI::DataCopy(helpAddrT3 + INDEX_TWO * V_REG_SIZE / sizeof(T3), initial4DRegHIdx, allMaskT3);
        AscendC::MicroAPI::DataCopy(helpAddrT3 + INDEX_TWO * INDEX_TWO * V_REG_SIZE / sizeof(T3), initial4DRegDIdx,
                                    allMaskT3);
        AscendC::MicroAPI::DataCopy(helpAddrT3 + INDEX_THREE * INDEX_TWO * V_REG_SIZE / sizeof(T3), initial3DRegWIdx,
                                    allMaskT3);
        AscendC::MicroAPI::DataCopy(helpAddrT3 + INDEX_FOUR * INDEX_TWO * V_REG_SIZE / sizeof(T3), initial3DRegHIdx,
                                    allMaskT3);
        AscendC::MicroAPI::DataCopy(helpAddrT3 + INDEX_FOUR * INDEX_TWO * V_REG_SIZE / sizeof(T3) +
                                        INDEX_TWO * V_REG_SIZE / sizeof(T3),
                                    initial2DRegWIdx, allMaskT3);
    }

    for (uint16_t highBlockIdx = 0; highBlockIdx < highBlockConcurrentCount; ++highBlockIdx) {
        uint32_t highGradOffset = highBlockIdx * highConcurrentCount * dGradActual * hGradActual * wGradAligned;
        uint32_t highOutputOffset = highBlockIdx * highConcurrentCount * dOutputActual * hOutputActual * wOutputAligned;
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

            AscendC::MicroAPI::RegTensor<uint32_t> initial4DRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> initial3DRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> initial2DRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
            AscendC::MicroAPI::RegTensor<int32_t> wIndexReg;
            AscendC::MicroAPI::RegTensor<int32_t> hIndexReg;
            AscendC::MicroAPI::RegTensor<int32_t> highIdxReg;
            AscendC::MicroAPI::RegTensor<int32_t> divisorReg;

            AscendC::MicroAPI::RegTensor<T3, Trait> initial4DRegWIdx;
            AscendC::MicroAPI::RegTensor<T3, Trait> initial4DRegHIdx;
            AscendC::MicroAPI::RegTensor<T3, Trait> initial4DRegDIdx;
            AscendC::MicroAPI::RegTensor<T3, Trait> initial3DRegWIdx;
            AscendC::MicroAPI::RegTensor<T3, Trait> initial3DRegHIdx;
            AscendC::MicroAPI::RegTensor<T3, Trait> initial2DRegWIdx;
            AscendC::MicroAPI::RegTensor<T3, Trait> outWStart;
            AscendC::MicroAPI::RegTensor<T3, Trait> outHStart;
            AscendC::MicroAPI::RegTensor<T3, Trait> outDStart;
            AscendC::MicroAPI::RegTensor<T3, Trait> zeroConstRegT;
            if constexpr (COUNT_PAD == 0) {
                AscendC::MicroAPI::Duplicate(zeroConstRegT, static_cast<T3>(0));
            }

            AscendC::MicroAPI::MaskReg allMaskU32 =
                AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();

            AscendC::MicroAPI::DataCopy(initial4DRegIndex, helpAddr);
            AscendC::MicroAPI::DataCopy(initial3DRegIndex, helpAddr + V_REG_SIZE / sizeof(uint32_t));
            AscendC::MicroAPI::DataCopy(initial2DRegIndex, helpAddr + INDEX_TWO * V_REG_SIZE / sizeof(uint32_t));
            AscendC::MicroAPI::DataCopy(initial4DRegWIdx, helpAddrT3);
            AscendC::MicroAPI::DataCopy(initial4DRegHIdx, helpAddrT3 + INDEX_TWO * V_REG_SIZE / sizeof(T3));
            AscendC::MicroAPI::DataCopy(initial4DRegDIdx, helpAddrT3 + INDEX_TWO * INDEX_TWO * V_REG_SIZE / sizeof(T3));
            AscendC::MicroAPI::DataCopy(initial3DRegWIdx, helpAddrT3 + INDEX_THREE * INDEX_TWO * V_REG_SIZE / sizeof(T3));
            AscendC::MicroAPI::DataCopy(initial3DRegHIdx, helpAddrT3 + INDEX_FOUR * INDEX_TWO * V_REG_SIZE / sizeof(T3));
            AscendC::MicroAPI::DataCopy(initial2DRegWIdx,
                                        helpAddrT3 + INDEX_FOUR * INDEX_TWO * V_REG_SIZE / sizeof(T3) +
                                            INDEX_TWO * V_REG_SIZE / sizeof(T3));

            for (uint16_t dProBatchIdx = 0; dProBatchIdx < dProBatchSize; dProBatchIdx++) {
                T3 dGradOffset = dProBatchIdx + dGradActualStart;
                ComputeOutRegStart<T3, Trait>(outDStart, initial4DRegDIdx, dGradOffset, strideD);
                for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
                    T3 hGradOffset = hProBatchIdx + hGradActualStart;
                    ComputeOutRegStart<T3, Trait>(outHStart, initial4DRegHIdx, hGradOffset, strideH);
                    GenGatterIndex2D<int32_t>(highIdxReg, highOutStride, whFullBatchCount, 0);
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                        T3 wGradOffset = wBatchIdx + wGradActualStart;
                        uint32_t offset = wBatchIdx + hProBatchIdx * wGradAligned +
                                          dProBatchIdx * hGradActual * wGradAligned + highGradOffset;
                        AscendC::MicroAPI::Adds(parallelRegIndex, initial4DRegIndex, offset, allMaskU32);
                        ComputeOutRegStart<T3, Trait>(outWStart, initial4DRegWIdx, wGradOffset, strideW);
                        ComputeOutAxIndex<T3, Trait>(wIndexReg, outWStart, curWIndex, padW, mask0);
                        ComputeOutAxIndex<T3, Trait>(hIndexReg, outHStart, curHIndex, padH, mask0);
                        AscendC::MicroAPI::RegTensor<int32_t> dIndexReg;
                        ComputeOutAxIndex<T3, Trait>(dIndexReg, outDStart, curDIndex, padD, mask0);
                        GenDivisor3D<T3, Trait, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>(
                            divisorReg, outDStart, outHStart, outWStart, zeroConstRegT, dOutput, hOutput, wOutput,
                            padD, padH, padW, padBackD, padDownH, padRightW, kD, kH, kW, divisorOverride, mask0);
                        DoSingleNCDHW<T1, IS_CHECK_RANGE>(yAddr, gradAddr, parallelRegIndex, mask0, wOutputAligned,
                                                          highOutputOffset, zeroConstReg, dMaxReg, hMaxReg, wMaxReg,
                                                          kD, kH, kW, divisorReg, dIndexReg, hIndexReg, wIndexReg,
                                                          highIdxReg);
                    }
                }
            }
        }
    }

    // highBlockRemainTail: repeat the above for the remaining high planes.
    if (highBlockRemainTail > 0) {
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
            AscendC::MicroAPI::RegTensor<uint32_t> initial3DRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> initial2DRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
            AscendC::MicroAPI::RegTensor<int32_t> wIndexReg;
            AscendC::MicroAPI::RegTensor<int32_t> hIndexReg;
            AscendC::MicroAPI::RegTensor<int32_t> highIdxReg;
            AscendC::MicroAPI::RegTensor<int32_t> divisorReg;
            AscendC::MicroAPI::RegTensor<T3, Trait> initial3DRegWIdx;
            AscendC::MicroAPI::RegTensor<T3, Trait> initial3DRegHIdx;
            AscendC::MicroAPI::RegTensor<T3, Trait> initial2DRegWIdx;
            AscendC::MicroAPI::RegTensor<T3, Trait> outWStart;
            AscendC::MicroAPI::RegTensor<T3, Trait> outHStart;
            AscendC::MicroAPI::RegTensor<T3, Trait> outDStart;
            AscendC::MicroAPI::RegTensor<T3, Trait> zeroConstRegT;
            if constexpr (COUNT_PAD == 0) {
                AscendC::MicroAPI::Duplicate(zeroConstRegT, static_cast<T3>(0));
            }
            AscendC::MicroAPI::MaskReg allMaskU32 =
                AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
            AscendC::MicroAPI::DataCopy(initial3DRegIndex, helpAddr + V_REG_SIZE / sizeof(uint32_t));
            AscendC::MicroAPI::DataCopy(initial2DRegIndex, helpAddr + INDEX_TWO * V_REG_SIZE / sizeof(uint32_t));
            AscendC::MicroAPI::DataCopy(initial3DRegWIdx, helpAddrT3 + INDEX_THREE * INDEX_TWO * V_REG_SIZE / sizeof(T3));
            AscendC::MicroAPI::DataCopy(initial3DRegHIdx, helpAddrT3 + INDEX_FOUR * INDEX_TWO * V_REG_SIZE / sizeof(T3));
            AscendC::MicroAPI::DataCopy(initial2DRegWIdx,
                                        helpAddrT3 + INDEX_FOUR * INDEX_TWO * V_REG_SIZE / sizeof(T3) +
                                            INDEX_TWO * V_REG_SIZE / sizeof(T3));
            uint32_t highGradOffset = highBlockConcurrentCount * highConcurrentCount * dGradActual * hGradActual * wGradAligned;
            uint32_t highOutputOffset = highBlockConcurrentCount * highConcurrentCount * dOutputActual * hOutputActual * wOutputAligned;
            for (uint16_t dProBatchIdx = 0; dProBatchIdx < dProBatchSize; dProBatchIdx++) {
                T3 dGradOffset = dProBatchIdx + dGradActualStart;
                AscendC::MicroAPI::Duplicate(outDStart, static_cast<T3>(dGradOffset * strideD));
                for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
                    T3 hGradOffset = hProBatchIdx + hGradActualStart;
                    AscendC::MicroAPI::Duplicate(outHStart, static_cast<T3>(hGradOffset * strideH));
                    GenGatterIndex2D<int32_t>(highIdxReg, highOutStride, whFullBatchCount, 0);
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                        T3 wGradOffset = wBatchIdx + wGradActualStart;
                        uint32_t offset = wBatchIdx + hProBatchIdx * wGradAligned +
                                          dProBatchIdx * hGradActual * wGradAligned + highGradOffset;
                        AscendC::MicroAPI::Adds(parallelRegIndex, initial3DRegIndex, offset, allMaskU32);
                        ComputeOutRegStart<T3, Trait>(outWStart, initial3DRegWIdx, wGradOffset, strideW);
                        ComputeOutAxIndex<T3, Trait>(wIndexReg, outWStart, curWIndex, padW, mask4);
                        ComputeOutAxIndex<T3, Trait>(hIndexReg, outHStart, curHIndex, padH, mask4);
                        AscendC::MicroAPI::RegTensor<int32_t> dIndexReg;
                        ComputeOutAxIndex<T3, Trait>(dIndexReg, outDStart, curDIndex, padD, mask4);
                        GenDivisor3D<T3, Trait, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>(
                            divisorReg, outDStart, outHStart, outWStart, zeroConstRegT, dOutput, hOutput, wOutput,
                            padD, padH, padW, padBackD, padDownH, padRightW, kD, kH, kW, divisorOverride, mask4);
                        DoSingleNCDHW<T1, IS_CHECK_RANGE>(yAddr, gradAddr, parallelRegIndex, mask4, wOutputAligned,
                                                          highOutputOffset, zeroConstReg, dMaxReg, hMaxReg, wMaxReg,
                                                          kD, kH, kW, divisorReg, dIndexReg, hIndexReg, wIndexReg,
                                                          highIdxReg);
                    }
                }
            }
        }
    }
}

// multipleLineProcessVF2Int64: int64-index variant of multipleLineProcessVF2.
// int64_t index (T3=int64_t) is carried by RegTraitNumTwo to avoid overflow on
// large tensors. The full four-way concurrency logic is identical to VF2; the
// int64 index arithmetic is handled by instantiating T3=int64_t with RegTraitNumTwo.
template <typename T1, typename T3, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE, const uint32_t COUNT_PAD>
template <const MicroAPI::RegTrait& Trait>
__aicore__ inline void AvgPool3DGradNCDHW<T1, T3, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>::multipleLineProcessVF2Int64(
    __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ uint32_t* helpAddr,
    __local_mem__ T3* helpAddrT3)
{
    multipleLineProcessVF2<Trait>(yAddr, gradAddr, helpAddr, helpAddrT3);
}

} // namespace AvgPool3DGradNCDHWNameSpace
#endif // AVG_POOL3_D_GRAD_NCDHW_KERNEL_H_