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

#ifndef ASCENDC_NLL_LOSS_GRAD_BASE_H_
#define ASCENDC_NLL_LOSS_GRAD_BASE_H_

#include "kernel_operator.h"
#include "../../inc/platform.h"

namespace NLLLossGrad
{

using namespace AscendC;

constexpr uint32_t THREAD_DIM = 1024;
constexpr uint32_t NONE_MODE = 0;
constexpr uint32_t MEAN_MODE = 1;
constexpr uint32_t SUM_MODE = 2;

template <typename T, typename F>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_DIM) inline void ComputeSetValue(__ubuf__ float* valueLocal, __gm__ T* valueGm)
{
    if (Simt::GetThreadIdx() == 0) {
       valueLocal[0] = static_cast<float>(valueGm[0]);
    }
}

__aicore__ __attribute__((always_inline)) inline void TargetCheck(const int64_t idx, const int64_t classNum)
{
    ASSERT((0 <= idx) &&
           ("Currert target is %ld, which should be in range [0, classNum:%ld)", idx, classNum));
    ASSERT((idx < classNum) &&
           ("Currert target is %ld, which should be in range [0, classNum:%ld)", idx, classNum));
}


template <typename T, typename F>
class KernelNLLLossGrad
{
public:
    __aicore__ inline KernelNLLLossGrad(){};
    __aicore__ inline void BaseInit(GM_ADDR x, GM_ADDR y_grad, GM_ADDR target, GM_ADDR weight, GM_ADDR total_weight,
                                GM_ADDR x_grad, NLLLossGradSimtTilingData tilingData);
    __aicore__ inline void ClearZero();
    __aicore__ inline void SetValue(__ubuf__ float* valueLocal, __gm__ T* valueGm);

protected:
    TPipe pipe;
    AscendC::GlobalTensor<T> outputGm_;
    AscendC::GlobalTensor<T> inputXGm_;
    AscendC::GlobalTensor<T> yGrad_;
    AscendC::GlobalTensor<F> target_;
    AscendC::GlobalTensor<T> weight_;
    AscendC::GlobalTensor<T> total_weight_;

    TBuf<TPosition::VECCALC> localTotalWeightBuf_;
    TBuf<TPosition::VECCALC> singleGradBuf_;
    TBuf<TPosition::VECCALC> tmpOutBuf_;

    LocalTensor<float> localTotalWeight_;
    LocalTensor<float> singleGrad_;
    LocalTensor<float> tmpOut_;

    uint64_t batchNum_{1};
    uint64_t classNum_{1};
    int32_t ignoreIdx_{-100};

    uint32_t blockId_;
    uint32_t blockNums_;

    bool isMemsetCore_;
    bool isComputeCore_;

    uint64_t blockPerCore_;
    uint64_t blockTailCore_;

    uint64_t computeBlockPerCore_;
    uint64_t computeBlockTailCore_;
};

template <typename T, typename F>
__aicore__ inline void KernelNLLLossGrad<T, F>::BaseInit(GM_ADDR x, GM_ADDR y_grad, GM_ADDR target, GM_ADDR weight,
                                                     GM_ADDR total_weight, GM_ADDR x_grad,
                                                     NLLLossGradSimtTilingData tilingData)
{
    inputXGm_.SetGlobalBuffer((__gm__ T*)(x));
    outputGm_.SetGlobalBuffer((__gm__ T*)(x_grad));
    yGrad_.SetGlobalBuffer((__gm__ T*)(y_grad));
    target_.SetGlobalBuffer((__gm__ F*)(target));
    weight_.SetGlobalBuffer((__gm__ T*)(weight));
    total_weight_.SetGlobalBuffer((__gm__ T*)(total_weight));

    batchNum_ = tilingData.batchNum;
    classNum_ = tilingData.classNum;
    ignoreIdx_ = tilingData.ignoreIdx;

    blockId_ = GetBlockIdx();
    blockNums_ = GetBlockNum();

    isMemsetCore_ = blockId_ < tilingData.notVeryImportantProcessCoreNums;
    isComputeCore_ = blockId_ < tilingData.veryImportantProcessCoreNums;

    blockPerCore_ = tilingData.blockPerCore;
    blockTailCore_ = tilingData.blockTailCore;
    computeBlockPerCore_ = tilingData.computeBlockPerCore;
    computeBlockTailCore_ = tilingData.computeBlockTailCore;
}


template <typename T, typename F>
__aicore__ inline void KernelNLLLossGrad<T, F>::ClearZero()
{
    if(isMemsetCore_){
        uint64_t initCoreNum = blockPerCore_;
        uint64_t initOffset = initCoreNum * blockId_;
        if(blockId_ < blockTailCore_){
            initCoreNum += 1;
            initOffset += blockId_;
        }else {
            initOffset += blockTailCore_;
        }
        InitOutput<T>(outputGm_[initOffset], initCoreNum, static_cast<T>(0));
        SyncAll();
    }
}
}  // namespace NLLLossGrad

#endif