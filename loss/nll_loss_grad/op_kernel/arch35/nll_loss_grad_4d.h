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
 * \file nll_loss_grad.h
 * \brief nll_loss_grad kernel
 */

#ifndef ASCENDC_NLL_LOSS_GRAD_4D_H_
#define ASCENDC_NLL_LOSS_GRAD_4D_H_

#include "kernel_operator.h"
#include "../../inc/platform.h"

#include "nll_loss_grad_base.h"

namespace NLLLossGrad
{

using namespace AscendC;

template <typename T, typename F, typename T_IDX>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_DIM) inline void SimtComputeNoReduce4d(uint64_t classNum, __gm__ F* target,
                                                                                int32_t ignoreIdx, __gm__ T* outputGm,
                                                                                __gm__ T* yGrad, __gm__ T* weight,
                                                                                T_IDX blockLength, T_IDX blockOffset,
                                                                                T_IDX productOfHW, T_IDX magicHW, T_IDX shiftHW)
{
    for (T_IDX i = Simt::GetThreadIdx(); i < blockLength; i += Simt::GetThreadNum()) {
        T_IDX indexOfTarget = blockOffset + i;
        T_IDX chosenClass = target[indexOfTarget];
        if (chosenClass == ignoreIdx) {
            continue;
        }
        T_IDX n = Simt::UintDiv(indexOfTarget, magicHW, shiftHW);
        T_IDX rem = indexOfTarget - n * productOfHW;
        TargetCheck(chosenClass, classNum);
        
        uint64_t gmOffset = static_cast<uint64_t>(n * classNum * productOfHW + chosenClass * productOfHW + rem);
        outputGm[gmOffset] = -static_cast<T>(static_cast<float>(yGrad[indexOfTarget]) * static_cast<float>(weight[chosenClass]));
    }
}

template <typename T, typename F, typename T_IDX>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_DIM) inline void SimtComputeReduce4d(uint64_t classNum,  __gm__ F* target,
                                                                                int32_t ignoreIdx, __gm__ T* outputGm,
                                                                                __ubuf__ float* singleGrad, __gm__ T* weight,
                                                                                T_IDX blockLength, T_IDX blockOffset,
                                                                                T_IDX productOfHW, T_IDX magicHW, T_IDX shiftHW)
{
    for (T_IDX i = Simt::GetThreadIdx(); i < blockLength; i += Simt::GetThreadNum()) {
        T_IDX indexOfTarget = blockOffset + i;
        int64_t chosenClass = target[indexOfTarget];
        if (chosenClass == ignoreIdx) {
            continue;
        }
        T_IDX n = Simt::UintDiv(indexOfTarget, magicHW, shiftHW);
        T_IDX rem = indexOfTarget - n * productOfHW;
        TargetCheck(chosenClass, classNum);

        uint64_t gmOffset = static_cast<uint64_t>(n * classNum * productOfHW + chosenClass * productOfHW + rem);
        outputGm[gmOffset] = -static_cast<T>(singleGrad[0] * static_cast<float>(weight[chosenClass]));
    }
}

template <typename T, typename F, uint64_t reduction, typename T_IDX>
class KernelNLLLossGrad4d : public KernelNLLLossGrad<T, F>
{
public:
    __aicore__ inline KernelNLLLossGrad4d(){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y_grad, GM_ADDR target, GM_ADDR weight, GM_ADDR total_weight,
                                GM_ADDR x_grad, NLLLossGradSimtTilingData tilingData);
    __aicore__ inline void Process();

private:
    uint64_t height_{1};
    uint64_t width_{1};

    uint64_t productOfHW_{0};
};

template <typename T, typename F, uint64_t reduction, typename T_IDX>
__aicore__ inline void KernelNLLLossGrad4d<T, F, reduction, T_IDX>::Init(GM_ADDR x, GM_ADDR y_grad, GM_ADDR target, GM_ADDR weight,
                                                     GM_ADDR total_weight, GM_ADDR x_grad,
                                                     NLLLossGradSimtTilingData tilingData)
{
    this->BaseInit(x, y_grad, target, weight, total_weight, x_grad, tilingData);
    height_ = tilingData.height;
    width_ = tilingData.width;

    productOfHW_ = height_ * width_;
}

template <typename T, typename F, uint64_t reduction, typename T_IDX>
__aicore__ inline void KernelNLLLossGrad4d<T, F, reduction, T_IDX>::Process()
{
    // 不参与计算的输入进行归零处理
    this->ClearZero();

    // 根据NHW分核，判断是否需要计算NHW
    if (!this->isComputeCore_) {
        return;
    }

    // 快速除法计算n索引的magic和shift
    T_IDX magicHW = 1;
    T_IDX shiftHw = 1;
    GetUintDivMagicAndShift(magicHW, shiftHw, static_cast<T_IDX>(productOfHW_));

    uint64_t blockLength = this->computeBlockPerCore_;
    uint64_t blockOffset = blockLength * this->blockId_;
    if (this->blockId_ < this->computeBlockTailCore_) {
        blockLength += 1;
        blockOffset += this->blockId_;
    }else {
        blockOffset += this->computeBlockTailCore_;
    }

    // None模式下不需要在UB内计算单个正向的输出Grad，因此提前处理，减少后面的UB计算，提升性能
    if constexpr (reduction == NONE_MODE) {
        AscendC::Simt::VF_CALL<SimtComputeNoReduce4d<T, F, T_IDX>>(AscendC::Simt::Dim3{THREAD_DIM}, this->classNum_, (__gm__ F*)this->target_.GetPhyAddr(),
                                                            this->ignoreIdx_, (__gm__ T*)this->outputGm_.GetPhyAddr(),
                                                            (__gm__ T*)this->yGrad_.GetPhyAddr(), (__gm__ T*)this->weight_.GetPhyAddr(),
                                                            static_cast<T_IDX>(blockLength), static_cast<T_IDX>(blockOffset),
                                                            static_cast<T_IDX>(productOfHW_), magicHW, shiftHw);
        return;
    }

    // Sum模式和Mean模式只有一个正向输出，将这一个输出作为常量搬入UB，参与计算
    this->pipe.InitBuffer(this->singleGradBuf_, 1 * sizeof(float));
    this->singleGrad_ = this->singleGradBuf_.template Get<float>();
    AscendC::Simt::VF_CALL<ComputeSetValue<T, F>>(
            AscendC::Simt::Dim3{THREAD_DIM}, (__ubuf__ float*)this->singleGrad_.GetPhyAddr(), (__gm__ T*)this->yGrad_.GetPhyAddr());
    if constexpr (reduction == SUM_MODE) {
        AscendC::Simt::VF_CALL<SimtComputeReduce4d<T, F, T_IDX>>(AscendC::Simt::Dim3{THREAD_DIM}, this->classNum_, (__gm__ F*)this->target_.GetPhyAddr(),
                                                            this->ignoreIdx_, (__gm__ T*)this->outputGm_.GetPhyAddr(),
                                                            (__ubuf__ float*)this->singleGrad_.GetPhyAddr(), (__gm__ T*)this->weight_.GetPhyAddr(),
                                                            static_cast<T_IDX>(blockLength), static_cast<T_IDX>(blockOffset),
                                                            static_cast<T_IDX>(productOfHW_), magicHW, shiftHw);
    } else {
        // Mean模式下除以TotalWeight，将TotalWeight作为常量搬入UB,参与计算
        this->pipe.InitBuffer(this->localTotalWeightBuf_, 1 * sizeof(float));
        this->localTotalWeight_ = this->localTotalWeightBuf_.template Get<float>();
        AscendC::Simt::VF_CALL<ComputeSetValue<T, F>>(
            AscendC::Simt::Dim3{THREAD_DIM}, (__ubuf__ float*)this->localTotalWeight_.GetPhyAddr(), (__gm__ T*)this->total_weight_.GetPhyAddr());
        event_t eventID = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(eventID);
        WaitFlag<HardEvent::V_S>(eventID);
        this->pipe.InitBuffer(this->tmpOutBuf_, 1 * sizeof(float));
        this->tmpOut_ = this->tmpOutBuf_.template Get<float>();
        this->tmpOut_(0) = this->singleGrad_(0) / this->localTotalWeight_(0);
        AscendC::Simt::VF_CALL<SimtComputeReduce4d<T, F, T_IDX>>(AscendC::Simt::Dim3{THREAD_DIM}, this->classNum_, (__gm__ F*)this->target_.GetPhyAddr(),
                                                                this->ignoreIdx_, (__gm__ T*)this->outputGm_.GetPhyAddr(),
                                                                (__ubuf__ float*)this->tmpOut_.GetPhyAddr(), (__gm__ T*)this->weight_.GetPhyAddr(),
                                                                static_cast<T_IDX>(blockLength), static_cast<T_IDX>(blockOffset),
                                                                static_cast<T_IDX>(productOfHW_), magicHW, shiftHw);
    }
}
}  // namespace NLLLossGrad

#endif