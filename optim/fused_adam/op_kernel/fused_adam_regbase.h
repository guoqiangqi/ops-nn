/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file fused_adam_regbase.h
 * \brief unified fused_adam regbase kernel for FP32/FP16/BF16
 */

#ifndef _FUSED_ADAM_KERNEL_REGBASE_H_
#define _FUSED_ADAM_KERNEL_REGBASE_H_

#include "kernel_operator.h"

namespace FusedAdam {
using namespace AscendC;

constexpr int32_t BYTE_ONE_BLOCK = 32;
constexpr int32_t BUFFER_NUM = 2;
constexpr int32_t INDEX_PARAMS = 0;
constexpr int32_t INDEX_GRADS = 1;
constexpr int32_t INDEX_EXP_AVG = 2;
constexpr int32_t INDEX_EXP_AVG_SQ = 3;
constexpr int32_t INDEX_MAX_EXP_AVG_SQ = 4;
constexpr int32_t INDEX_STEP = 5;
constexpr int32_t BLOCK_SIZE_FOR_FLOAT32 = 8;

template <typename T>
class FusedAdamKernelRegbase {
public:
    __aicore__ inline void Init();
    __aicore__ inline void Process();
private:
    // global param
    float lr_{0.0f};
    float beta1_{0.0f};
    float beta2_{0.0f};
    float weightDecay_{0.0f};
    float eps_{0.0f};
    uint64_t amsgrad_{0};
    uint64_t maximize_{0};
    uint64_t useGradScale_{0};
    uint64_t useFoundInf_{0};
    uint64_t tensorNum_{0};
    const uint64_t* tensorDataCountList_ = nullptr;
    // single tensor param
    uint64_t tensorsStart_{0};
    uint64_t tensorsEnd_{0};
    uint64_t tensorsStartOffset_{0};
    uint64_t tensorsEndOffset_{0};
    float stepCount{0.0f};
    GlobalTensor<T> gmParams_;
    GlobalTensor<T> gmGrads_;
    GlobalTensor<T> gmExpAvg_;
    GlobalTensor<T> gmExpAvgSq_;
    GlobalTensor<T> gmMaxExpAvgSq_;
    GlobalTensor<T> gmMaxExpAvgSqOut_;
    GlobalTensor<float> gmStateSteps_;
    GlobalTensor<float> gmGradScale_;
    GlobalTensor<float> gmFoundInf_;
    GlobalTensor<T> gmParamsOut_;
    GlobalTensor<T> gmGradsOut_;
    GlobalTensor<T> gmExpAvgOut_;
    GlobalTensor<T> gmExpAvgSqOut_;

    ListTensorDesc paramsList_;
    ListTensorDesc gradsList_;
    ListTensorDesc expAvgsList_;
    ListTensorDesc expAvgSqsList_;
    ListTensorDesc maxExpAvgSqsList_;
    ListTensorDesc stateStepsList_;
    ListTensorDesc paramsOutList_;
    ListTensorDesc expAvgsOutList_;
    ListTensorDesc expAvgSqsOutList_;
    ListTensorDesc maxExpAvgSqsOutList_;
};

template <typename T>
__aicore__ inline void FusedAdamKernelRegBase<T>::InitCoreHyperParam(const FusedAdamWTilingData& tiling) {
    blockIdx = GetBlockIdx();
    lr_ = tiling.lr;
    beta1_ = tiling.beta1;
    beta2_ = tiling.beta2;
    weightDecay_ = tiling.weightDecay;
    eps_ = tiling.eps;
    amsgrad_ = tiling.amsgrad;
    maximize_ = tiling.maximize;
    useGradScale_ = tiling.useGradScale;
    useFoundInf_ = tiling.useFoundInf;
    usedCoreNum_ = tiling.usedCoreNum;
    tensorDataCountList_ = tilingData->tensorDataCountList;
    tensorStart_ = tiling.tensorStartList[blockIdx];
    tensorEnd_ = tiling.tensorEndList[blockIdx];
    tensorStartOffset_ = tiling.tensorStartOffsetList[blockIdx];
    tensorEndOffset_ = tiling.tensorEndOffsetList[blockIdx];

    paramsList_ = ListTensorDesc(reinterpret_cast<__gm__ void*>(params));
    gradsList_ = ListTensorDesc(reinterpret_cast<__gm__ void*>(grads));
    expAvgsList_ = ListTensorDesc(reinterpret_cast<__gm__ void*>(exp_avgs));
    expAvgSqsList_ = ListTensorDesc(reinterpret_cast<__gm__ void*>(exp_avg_sqs));
    stateStepsList_ = ListTensorDesc(reinterpret_cast<__gm__ void*>(state_steps));
    paramsOutList_ = ListTensorDesc(reinterpret_cast<__gm__ void*>(params_ref));
    gradsOutList_ = ListTensorDesc(reinterpret_cast<__gm__ void*>(grads_ref));
    expAvgsOutList_ = ListTensorDesc(reinterpret_cast<__gm__ void*>(exp_avgs_ref));
    expAvgSqsOutList_ = ListTensorDesc(reinterpret_cast<__gm__ void*>(exp_avg_sqs_ref));
    if (amsgrad_) {
        maxExpAvgSqsList_ = ListTensorDesc(reinterpret_cast<__gm__ void*>(max_exp_avg_sqs));
        maxExpAvgSqsOutList_ = ListTensorDesc(reinterpret_cast<__gm__ void*>(max_exp_avg_sqs_ref));
    }
    if (useGradScale_) {
        gmGradScale.SetGlobalBuffer((__gm__ float*)grad_scale, 1);
        gradScaleValue = static_cast<float>(gmGradScale.GetValue(0));
    }
    if (useFoundInf_) {
        gmFoundInf.SetGlobalBuffer((__gm__ float*)found_inf, 1);
    }
}

template <typename T>
__aicore__ inline void FusedAdamKernelRegbase<T>::Init() {
    // ExtractTilingData();
    InitCoreHyperParam();
}

template <typename T>
__aicore__ inline void FusedAdamKernelRegbase<T>::InitSingleTensorParam(uint32_t tensorIndex, uint64_t tensorStartOffset, uint64_t tensorEndOffset) {
    uint64_t tensorDataNum = tiling->tensorDataCountList_[tensorIndex];
    gmParams.SetGlobalBuffer(paramsList_.GetDataPtr<T>(idx), tensorDataNum);
    gmGrads.SetGlobalBuffer(gradsList_.GetDataPtr<T>(idx), tensorDataNum);
    gmExpAvg.SetGlobalBuffer(expAvgsList_.GetDataPtr<T>(idx), tensorDataNum);
    gmExpAvgSq.SetGlobalBuffer(expAvgSqsList_.GetDataPtr<T>(idx), tensorDataNum);
    gmParamsOut.SetGlobalBuffer(paramsOutList_.GetDataPtr<T>(idx), tensorDataNum);
    gmExpAvgOut.SetGlobalBuffer(expAvgsOutList_.GetDataPtr<T>(idx), tensorDataNum);
    gmExpAvgSqOut.SetGlobalBuffer(expAvgSqsOutList_.GetDataPtr<T>(idx), tensorDataNum);
    if (this->amsgrad) {
        gmMaxExpAvgSq.SetGlobalBuffer(maxExpAvgSqsList_.GetDataPtr<T>(idx), tensorDataNum);
        gmMaxExpAvgSqOut.SetGlobalBuffer(maxExpAvgSqsOutList_.GetDataPtr<T>(idx), tensorDataNum);
    }

    gmStateSteps.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(stateStepsList_.GetDataPtr<float>(idx)), 1);
    this->stepCount = static_cast<float>(gmStateSteps.GetValue(0));
    this->stepCount += 1;
    float biasCorrection1 = 1.0f - ScalarPow(this->beta1, this->stepCount);
    float biasCorrection2 = 1.0f - ScalarPow(this->beta2, this->stepCount);
    stepSize = static_cast<float>(this->lr / biasCorrection1);
    biasCorrection2Sqrt = static_cast<float>(sqrt(biasCorrection2));
}

// template <typename T, bool amsgrad, bool gradScale, bool maximize, bool weightDecay>
template <typename T>
__aicore__ inline void FusedAdamKernelRegbase<T>::Process() {
    if (this->useFoundInf_) {
        float foundInfValue = static_cast<float>(gmFoundInf.GetValue(0));
        if (foundInfValue == 1.0f) {
            return;
        }
    }
    if (tensorStart == tensorEnd) {
        ProcessSingle(idx, tensorStartOffset, tensorEndOffset - tensorStartOffset);
    } else {
        ProcessSingle(tensorStart, tensorStartOffset, tensorElemCount[idx] - tensorStartOffset);
        for(idx = tensorStart+1; idx < tensorEnd; i++) {
            ProcessSingle(idx, 0, tensorElemCount[idx]);
        }
        ProcessSingle(tensorEnd, 0, tensorEndOffset);
    }
}

__aicore__ inline void ProcessSingle(uint32_t tensorIndex, uint64_t tensorStartOffset, uint64_t tensorEndOffset) {
    // Init Single Tensor HyperData
    InitSingleTensorParam(tensorIndex,tensorStartOffset,tensorEndOffset);
    CopyIn();
    // generalized cp in
    if (amsgrad) {
        // add cpin max_v
    }
    if (gradScale) {
        grad = grad / Scale ? // why not use mul 1/scale instead
        // cp out newgrad
        save(grad)
    }

    if (maximize) {
        neg_grad = 0 - grad
    }

    if (weightDecay) {
        grad = grad + param * weightDecay
    }

    if constexpr (maximize && weightDecay) {
        grad = -grad + param * weightDecay;
    } else if constexpr (!maximize && weightDecay) {
        grad = grad + param * weightDecay
    } else if (maximize && !weightDecay) {
        grad = -grad
    }

    if (weightDecay) {
        grad = grad + param * weightDecay
    }

    m = beta1*m + -beta1*grad + grad

    gSquare = grad * grad

    v = beta2*v + -beta2*gSquare + gSquare

    if (ams_grad) {
        maxV = max(maxV,v)
        // cp out maxV
        demon = div(sqrt(maxV),bc2)+eps
    } else {
        demon = div(sqrt(v),bc2)+eps
    }

    param = param - stepSize * m /demon
    CopyOut();
}

template <typename T>
__aicore__ inline __gm__ T* GetTensorAddr(uint16_t index, GM_ADDR tensorPtr)
{
    __gm__ uint64_t* dataAddr = reinterpret_cast<__gm__ uint64_t*>(tensorPtr);
    uint64_t tensorPtrOffset = *dataAddr; // The offset of the data address from the first address.
    // Moving 3 bits to the right means dividing by sizeof(uint64 t).
    __gm__ uint64_t* retPtr = dataAddr + (tensorPtrOffset >> 3);
    return reinterpret_cast<__gm__ T*>(*(retPtr + index));
}

}
#endif // _FUSED_ADAM_KERNEL_REGBASE_H_