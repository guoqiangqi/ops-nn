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
#include "fused_adam_utils.h"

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

constexpr int32_t SINGLE_BUFFER_COUNT = 12*1024/4;
// constexpr int32_t SINGLE_BUFFER_COUNT_B16 = 10*1024/2;

template <typename T>
class FusedAdamKernelRegbase {
    static constexpr bool isFloat = std::is_same_v<T, float>;
public:
    __aicore__ inline FusedAdamWKernel(TPipe* pipe) : pipe_(pipe){};
    __aicore__ inline void Init(GM_ADDR params, GM_ADDR grads, GM_ADDR exp_avgs, GM_ADDR exp_avg_sqs, GM_ADDR max_exp_avg_sqs, GM_ADDR state_steps, GM_ADDR grad_scale, GM_ADDR found_inf, GM_ADDR params_ref, GM_ADDR grads_ref, GM_ADDR exp_avgs_ref, GM_ADDR exp_avg_sqs_ref, GM_ADDR max_exp_avg_sqs_ref, const FusedAdamWTilingData& tiling);
    __aicore__ inline void Process();
    __aicore__ inline void InitCoreData();
    __aicore__ inline void ProcessSingleFP32(uint32_t tensorIndex, uint64_t tensorStartOffset, uint64_t tensorEndOffset);
    __aicore__ inline void ProcessSingleFP16BF16(uint32_t tensorIndex, uint64_t tensorStartOffset, uint64_t tensorEndOffset);
private:
    // param from tiling
    float lr_{0.0f};
    float beta1_{0.0f};
    float beta2_{0.0f};
    float weightDecay_{0.0f};
    float eps_{0.0f};
    uint64_t amsgrad_{0};
    uint64_t maximize_{0};
    uint64_t useGradScale_{0};
    uint64_t useFoundInf_{0};
    uint64_t usedCoreNum_{0};
    const uint64_t* tensorDataCountList_ = nullptr;
    uint64_t tensorsStart_{0};
    uint64_t tensorsEnd_{0};
    uint64_t tensorsStartOffset_{0};
    uint64_t tensorsEndOffset_{0};
    // group2
    float stepCount_{0.0f};
    float invGradScaleValue_{1.0f};
    float stepSize_{0.0f};
    float biasCorrection2Sqrt_{1.0f};
    // GlobalTensor Group
    GlobalTensor<T> gmParams_;
    GlobalTensor<T> gmGrads_;
    GlobalTensor<T> gmExpAvg_;
    GlobalTensor<T> gmExpAvgSqs_;
    GlobalTensor<T> gmMaxExpAvgSqs_;
    GlobalTensor<float> gmStateSteps_;
    GlobalTensor<float> gmGradScale_;
    GlobalTensor<float> gmFoundInf_;
    GlobalTensor<T> gmParamsOut_;
    GlobalTensor<T> gmGradsOut_;
    GlobalTensor<T> gmExpAvgOut_;
    GlobalTensor<T> gmExpAvgSqsOut_;
    GlobalTensor<T> gmMaxExpAvgSqsOut_;
    // ListTensorDesc Group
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

    TPipe* pipe_;
    // buf group normal
    TBuf<QuePosition::VECCALC> paramBuf1_;
    TBuf<QuePosition::VECCALC> paramBuf2_;
    TBuf<QuePosition::VECCALC> gradBuf1_;
    TBuf<QuePosition::VECCALC> gradBuf2_;
    TBuf<QuePosition::VECCALC> mBuf1_;
    TBuf<QuePosition::VECCALC> mBuf2_;
    TBuf<QuePosition::VECCALC> vBuf1_;
    TBuf<QuePosition::VECCALC> vBuf2_;
    TBuf<QuePosition::VECCALC> maxvBuf1_;
    TBuf<QuePosition::VECCALC> maxvBuf2_;
    TBuf<QuePosition::VECCALC> grad2Buf1_;
    TBuf<QuePosition::VECCALC> grad2Buf2_;
    TBuf<QuePosition::VECCALC> powBuf1_;
    TBuf<QuePosition::VECCALC> powBuf2_;
    // buf group special for b16 dtype
    TBuf<QuePosition::VECCALC> paramB16Buf1_;
    TBuf<QuePosition::VECCALC> paramB16Buf2_;
    TBuf<QuePosition::VECCALC> gradB16Buf1_;
    TBuf<QuePosition::VECCALC> gradB16Buf2_;
    TBuf<QuePosition::VECCALC> mB16Buf1_;
    TBuf<QuePosition::VECCALC> mB16Buf2_;
    TBuf<QuePosition::VECCALC> vB16Buf1_;
    TBuf<QuePosition::VECCALC> vB16Buf2_;
    TBuf<QuePosition::VECCALC> maxvB16Buf1_;
    TBuf<QuePosition::VECCALC> maxvB16Buf2_;
};

template <typename T>
__aicore__ inline void FusedAdamKernelRegBase<T>::Init(GM_ADDR params, GM_ADDR grads, GM_ADDR exp_avgs, GM_ADDR exp_avg_sqs, GM_ADDR max_exp_avg_sqs, GM_ADDR state_steps, GM_ADDR grad_scale, GM_ADDR found_inf, GM_ADDR params_ref, GM_ADDR grads_ref, GM_ADDR exp_avgs_ref, GM_ADDR exp_avg_sqs_ref, GM_ADDR max_exp_avg_sqs_ref, const FusedAdamWTilingData& tiling) {
    InitCoreData(tiling);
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
        invGradScaleValue_ = 1.0f / static_cast<float>(gmGradScale.GetValue(0));
    }
    if (useFoundInf_) {
        gmFoundInf.SetGlobalBuffer((__gm__ float*)found_inf, 1);
    }
    // FP32: 直接使用float类型，无需额外的cast区域
    pipe_->InitBuffer(paramBuf1_, BUFFER_NUM, SINGLE_BUFFER_COUNT * sizeof(float));
    pipe_->InitBuffer(paramBuf2_, BUFFER_NUM, SINGLE_BUFFER_COUNT * sizeof(float));
    pipe_->InitBuffer(gradBuf1_, BUFFER_NUM, SINGLE_BUFFER_COUNT * sizeof(float));
    pipe_->InitBuffer(gradBuf2_, BUFFER_NUM, SINGLE_BUFFER_COUNT * sizeof(float));
    pipe_->InitBuffer(mBuf1_, BUFFER_NUM, SINGLE_BUFFER_COUNT * sizeof(float));
    pipe_->InitBuffer(mBuf2_, BUFFER_NUM, SINGLE_BUFFER_COUNT * sizeof(float));
    pipe_->InitBuffer(vBuf1_, BUFFER_NUM, SINGLE_BUFFER_COUNT * sizeof(float));
    pipe_->InitBuffer(vBuf2_, BUFFER_NUM, SINGLE_BUFFER_COUNT * sizeof(float));
    if (amsgrad_) {
        pipe_->InitBuffer(maxvBuf1_, BUFFER_NUM, SINGLE_BUFFER_COUNT * sizeof(float));
        pipe_->InitBuffer(maxvBuf2_, BUFFER_NUM, SINGLE_BUFFER_COUNT * sizeof(float));
    }
    if constexpr (!isFloat) {
        // FP32: 直接使用float类型，无需额外的cast区域
        pipe_->InitBuffer(paramB16Buf1_, BUFFER_NUM, SINGLE_BUFFER_COUNT * sizeof(T));
        pipe_->InitBuffer(paramB16Buf2_, BUFFER_NUM, SINGLE_BUFFER_COUNT * sizeof(T));
        pipe_->InitBuffer(gradB16Buf1_, BUFFER_NUM, SINGLE_BUFFER_COUNT * sizeof(T));
        pipe_->InitBuffer(gradB16Buf2_, BUFFER_NUM, SINGLE_BUFFER_COUNT * sizeof(T));
        pipe_->InitBuffer(mBufB161_, BUFFER_NUM, SINGLE_BUFFER_COUNT * sizeof(T));
        pipe_->InitBuffer(mBufB162_, BUFFER_NUM, SINGLE_BUFFER_COUNT * sizeof(T));
        pipe_->InitBuffer(vBufB161_, BUFFER_NUM, SINGLE_BUFFER_COUNT * sizeof(T));
        pipe_->InitBuffer(vBufB162_, BUFFER_NUM, SINGLE_BUFFER_COUNT * sizeof(T));
        if (amsgrad_) {
            pipe_->InitBuffer(maxvB16Buf1_, BUFFER_NUM, SINGLE_BUFFER_COUNT * sizeof(T));
            pipe_->InitBuffer(maxvB16Buf2_, BUFFER_NUM, SINGLE_BUFFER_COUNT * sizeof(T));
        }
    }
    pipe_->InitBuffer(powBuf1_, 32);
    pipe_->InitBuffer(powBuf2_, 32);
}

template <typename T>
__aicore__ inline void FusedAdamKernelRegBase<T>::InitCoreData(const FusedAdamWTilingData& tiling) {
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
}

template <typename T>
__aicore__ inline void FusedAdamKernelRegBase<T>::InitSingleTensorParam(uint32_t idx, uint64_t start, uint64_t end) {
    uint64_t count = end - start;
    gmParams_.SetGlobalBuffer(paramsList_.GetDataPtr<T>(idx)+start, count);
    gmGrads_.SetGlobalBuffer(gradsList_.GetDataPtr<T>(idx)+start, count);
    gmExpAvg_.SetGlobalBuffer(expAvgsList_.GetDataPtr<T>(idx)+start, count);
    gmExpAvgSqs_.SetGlobalBuffer(expAvgSqsList_.GetDataPtr<T>(idx)+start, count);
    gmParamsOut_.SetGlobalBuffer(paramsOutList_.GetDataPtr<T>(idx)+start, count);
    gmGradsOut_.SetGlobalBuffer(gradsOutList_.GetDataPtr<T>(idx)+start, count);
    gmExpAvgOut_.SetGlobalBuffer(expAvgsOutList_.GetDataPtr<T>(idx)+start, count);
    gmExpAvgSqsOut.SetGlobalBuffer(expAvgSqsOutList_.GetDataPtr<T>(idx)+start, count);
    if (amsgrad_) {
        gmMaxExpAvgSqs.SetGlobalBuffer(maxExpAvgSqsList_.GetDataPtr<T>(idx)+start, count);
        gmMaxExpAvgSqsOut.SetGlobalBuffer(maxExpAvgSqsOutList_.GetDataPtr<T>(idx)+start, count);
    }

    gmStateSteps.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(stateStepsList_.GetDataPtr<float>(idx)), 1);
    stepCount_ = static_cast<float>(gmStateSteps.GetValue(0));
    stepCount_ += 1;
    float biasCorrection1 = 1.0f - ScalarPow(beta1_, stepCount_);
    float biasCorrection2 = 1.0f - ScalarPow(beta2_, stepCount_);
    stepSize_ = static_cast<float>(lr_ / biasCorrection1);
    biasCorrection2Sqrt_ = static_cast<float>(sqrt(biasCorrection2));
}

template <typename T>
__aicore__ inline float FusedAdamKernelRegBase<T>::ScalarPow(float x, float y)
{
    LocalTensor<float> baseLocal = tempBuf_.Get<float>();
    LocalTensor<float> outLocal = tempBuf2_.Get<float>();
    PipeBarrier<PIPE_V>();
    Duplicate(baseLocal, x, BLOCK_SIZE_FOR_FLOAT32);
    PipeBarrier<PIPE_V>();
    Power<float, false>(outLocal, baseLocal, y, BLOCK_SIZE_FOR_FLOAT32);
    event_t eventIdVToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(eventIdVToS);
    WaitFlag<HardEvent::V_S>(eventIdVToS);
    float result = outLocal.GetValue(0);
    return result;
}

template <typename T>
__aicore__ inline void FusedAdamKernelRegBase<T>::Process() {
    if (GetBlockIdx() >= usedCoreNum_) {
        return;
    }
    if (this->useFoundInf_) {
        float foundInfValue = static_cast<float>(gmFoundInf.GetValue(0));
        if (foundInfValue == 1.0f) {
            return;
        }
    }
    if constexpr (std::is_same_v<T, float>) {
        if (tensorStart_ == tensorEnd_) {
            ProcessSingleFP32(tensorStart_, tensorStartOffset_, tensorEndOffset_ - tensorStartOffset_);
        } else {
            ProcessSingleFP32(tensorStart_, tensorStartOffset_, tensorDataCountList_[idx] - tensorStartOffset_);
            for (idx = tensorStart_ + 1; idx < tensorEnd_; i++) {
                ProcessSingleFP32(idx, 0, tensorDataCountList_[idx]);
            }
            ProcessSingleFP32(tensorEnd_, 0, tensorEndOffset_);
        }
    } else {
        if (tensorStart_ == tensorEnd_) {
            ProcessSingleFP16BF16(tensorStart_, tensorStartOffset_, tensorEndOffset_ - tensorStartOffset_);
        } else {
            ProcessSingleFP16BF16(tensorStart_, tensorStartOffset_, tensorDataCountList_[idx] - tensorStartOffset_);
            for (idx = tensorStart_ + 1; idx < tensorEnd_; i++) {
                ProcessSingleFP16BF16(idx, 0, tensorDataCountList_[idx]);
            }
            ProcessSingleFP16BF16(tensorEnd_, 0, tensorEndOffset_);
        }
    }
}

template <typename T>
__aicore__ inline void FusedAdamKernelRegBase<T>::ProcessSingleFP32(uint32_t idx, uint64_t start, uint64_t end) {
    // Init Single Tensor HyperData
    InitSingleTensorParam(idx, start, end);
    uint64_t count = end - start;
    uint64_t loopNum = (count + SINGLE_BUFFER_COUNT -1) / SINGLE_BUFFER_COUNT;
    uint64_t lastLoopCount = count % SINGLE_BUFFER_COUNT;
    // param
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    // grad
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
    // m v maxv
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID5);
    bool pingpongflag = 0;
    auto paramSyncID = pingpongflag ? EVENT_ID0 : EVENT_ID1;
    auto gradSyncID = pingpongflag ? EVENT_ID2 : EVENT_ID3;
    auto mvmaxvSyncID = pingpongflag ? EVENT_ID4 : EVENT_ID5;
    LocalTensor<float> paramBuf = pingpongflag ? paramBuf1_.Get() : paramBuf2_.Get();
    LocalTensor<float> gradBuf = pingpongflag ? gradBuf1_.Get() : gradBuf2_.Get();
    LocalTensor<float> mBuf = pingpongflag ? mBuf1_.Get() : mBuf2_.Get();
    LocalTensor<float> vBuf = pingpongflag ? paramBuf1_.Get() : paramBuf2_.Get();
    if (amsgrad_) {
        LocalTensor<float> maxvBuf = pingpongflag ? maxvBuf1_.Get() : maxvBuf2_.Get();
    }
    uint32_t oneRepeatSize = AscendC::GetVecLen() / sizeof(float);
    for (uint64_t i=0; i<LoopNum; i++) {
        uint64_t offset = i*SINGLE_BUFFER_COUNT;
        uint64_t dataCount = (i==LoopNum-1) ? lastLoopCount : SINGLE_BUFFER_COUNT;
        uint16_t repeatTimes = AscendC::CeilDivision(static_cast<uint32_t>(len), oneRepeatSize);
        DataCopyParams copyParams = {1, static_cast<uint16_t>(dataCount * sizeof(float)), 0, 0};
        DataCopyPadParams padParams = {false, 0, 0, 0};

        // init
        paramSyncID = pingpongflag ? EVENT_ID0 : EVENT_ID1;
        gradSyncID = pingpongflag ? EVENT_ID2 : EVENT_ID3;
        mvmaxvSyncID = pingpongflag ? EVENT_ID4 : EVENT_ID5;
        paramBuf = pingpongflag ? paramBuf1_.Get() : paramBuf2_.Get();
        gradBuf = pingpongflag ? gradBuf1_.Get() : gradBuf2_.Get();
        grad2Buf = pingpongflag ? grad2Buf1_.Get() : grad2Buf2_.Get();
        mBuf = pingpongflag ? mBuf1_.Get() : mBuf2_.Get();
        vBuf = pingpongflag ? paramBuf1_.Get() : paramBuf2_.Get();
        if (amsgrad_) {
            maxvBuf = pingpongflag ? maxvBuf1_.Get() : maxvBuf2_.Get();
        }

        // COMPUTE
        WaitFlag<HardEvent::MTE3_MTE2>(gradSyncID);
        DataCopyPad(gradBuf, gmGrads_[offset], copyParams, padParams);
        SetFlag<HardEvent::MTE2_V>(gradSyncID);

        WaitFlag<HardEvent::MTE2_V>(gradSyncID);
        if (useGradScale_) {
            Muls(gradBuf, gradBuf, invGradScaleValue_, dataCount);
        }

        WaitFlag<HardEvent::MTE3_MTE2>(paramSyncID);
        DataCopyPad(paramBuf, gmParams_[offset], copyParams, padParams);
        SetFlag<HardEvent::MTE2_V>(paramSyncID);

        PipeBarrier<PIPE_V>();
        WaitFlag<HardEvent::MTE2_V>(paramSyncID);
        if (maximize) {
            asc_vf_call<MaximizeAndWeightDecayFP32>(grad2Buf.GetPhyAddr(), paramBuf.GetPhyAddr(), gradBuf.GetPhyAddr(), weightDecay_, dataCount, oneRepeatSize, repeatTimes);
        } else {
            asc_vf_call<WeightDecayFP32>(grad2Buf.GetPhyAddr(), paramBuf.GetPhyAddr(), gradBuf.GetPhyAddr(), weightDecay_, dataCount, oneRepeatSize, repeatTimes);
        }
        SetFlag<HardEvent::V_MTE3>(gradSyncID);

        WaitFlag<HardEvent::V_MTE3>(gradSyncID);
        if (useGradScale_) {
            DataCopyPad(gmGradsOut_[offset], gradBuf, copyParams, padParams);
        }
        SetFlag<HardEvent::MTE3_MTE2>(gradSyncID);

        WaitFlag<HardEvent::MTE3_MTE2>(mvmaxvSyncID);
        DataCopyPad(mBuf, gmExpAvg_[offset], copyParams, padParams);
        DataCopyPad(vBuf, gmExpAvgSqs_[offset], copyParams, padParams);
        if (amsgrad_) {
            DataCopyPad(maxvBuf, gmMaxExpAvgSqs_[offset], copyParams, padParams);
        }
        SetFlag<HardEvent::MTE2_V>(mvmaxvSyncID);

        WaitFlag<HardEvent::MTE2_V>(mvmaxvSyncID);
        if (amsgrad_) {
            asc_vf_call<UpdateMVMaxV>(mBuf.GetPhyAddr(), vBuf.GetPhyAddr(), maxvBuf.GetPhyAddr(), grad2Buf.GetPhyAddr(), beta1_, beta2_, 1.0f - beta1_, 1.0f - beta2_, dataCount, oneRepeatSize, repeatTimes);
        } else {
            asc_vf_call<UpdateMV>(mBuf.GetPhyAddr(), vBuf.GetPhyAddr(), grad2Buf.GetPhyAddr(), beta1_, beta2_, 1.0f - beta1_, 1.0f - beta2_, dataCount, oneRepeatSize, repeatTimes);
        }

        PipeBarrier<PIPE_V>();

        if (amsgrad_) {
            asc_vf_call<UpdateParamFP32>(paramBuf.GetPhyAddr(), mBuf.GetPhyAddr(), maxvBuf.GetPhyAddr(), -stepSize_, biasCorrection2Sqrt_, dataCount, oneRepeatSize, repeatTimes);
        } else {
            asc_vf_call<UpdateParamFP32>(paramBuf.GetPhyAddr(), mBuf.GetPhyAddr(), vBuf.GetPhyAddr(), -stepSize_, biasCorrection2Sqrt_, dataCount, oneRepeatSize, repeatTimes);
        }
        SetFlag<HardEvent::V_MTE3>(mvmaxvSyncID);
        SetFlag<HardEvent::V_MTE3>(paramSyncID);

        WaitFlag<HardEvent::V_MTE3>(mvmaxvSyncID);
        DataCopyPad(gmExpAvgOut_[offset], mBuf, copyParams, padParams);
        DataCopyPad(gmExpAvgSqsOut_[offset], vBuf, copyParams, padParams);
        if (amsgrad_) {
            DataCopyPad(gmMaxExpAvgSqsOut_[offset], maxvBuf, copyParams, padParams);
        }
        SetFlag<HardEvent::MTE3_MTE2>(mvmaxvSyncID);

        WaitFlag<HardEvent::V_MTE3>(paramSyncID);
        DataCopyPad(gmParamsOut_[offset], paramBuf, copyParams, padParams);
        SetFlag<HardEvent::MTE3_MTE2>(paramSyncID);

        pingpongflag = !pingpongflag;
    }
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID5);
}

template <typename T>
__aicore__ inline void FusedAdamKernelRegBase<T>::ProcessSingleFP16BF16(uint32_t idx, uint64_t start, uint64_t end) {
    // Init Single Tensor HyperData
    InitSingleTensorParam(idx, start, end);
    uint64_t count = end - start;
    uint64_t loopNum = (count + SINGLE_BUFFER_COUNT -1) / SINGLE_BUFFER_COUNT;
    uint64_t lastLoopCount = count % SINGLE_BUFFER_COUNT;
    // param
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    // grad
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
    // m v maxv
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID5);
    bool pingpongflag = 0;
    auto paramSyncID = pingpongflag ? EVENT_ID0 : EVENT_ID1;
    auto gradSyncID = pingpongflag ? EVENT_ID2 : EVENT_ID3;
    auto mvmaxvSyncID = pingpongflag ? EVENT_ID4 : EVENT_ID5;
    LocalTensor<float> paramB16Buf = pingpongflag ? paramB16Buf1_.Get() : paramB16Buf2_.Get();
    LocalTensor<float> gradB16Buf = pingpongflag ? gradB16Buf1_.Get() : gradB16Buf2_.Get();
    LocalTensor<float> mB16Buf = pingpongflag ? mB16Buf1_.Get() : mB16Buf2_.Get();
    LocalTensor<float> vB16Buf = pingpongflag ? paramB16Buf1_.Get() : paramB16Buf2_.Get();
    if (amsgrad_) {
        LocalTensor<float> maxvB16Buf = pingpongflag ? maxvB16Buf1_.Get() : maxvB16Buf2_.Get();
    }
    LocalTensor<float> paramBuf = pingpongflag ? paramBuf1_.Get() : paramBuf2_.Get();
    LocalTensor<float> gradBuf = pingpongflag ? gradBuf1_.Get() : gradBuf2_.Get();
    LocalTensor<float> mBuf = pingpongflag ? mBuf1_.Get() : mBuf2_.Get();
    LocalTensor<float> vBuf = pingpongflag ? paramBuf1_.Get() : paramBuf2_.Get();
    if (amsgrad_) {
        LocalTensor<float> maxvBuf = pingpongflag ? maxvBuf1_.Get() : maxvBuf2_.Get();
    }
    uint32_t oneRepeatSize = AscendC::GetVecLen() / sizeof(float);
    for (uint64_t i=0; i<LoopNum; i++) {
        uint64_t offset = i*SINGLE_BUFFER_COUNT;
        uint64_t dataCount = (i==LoopNum-1) ? lastLoopCount : SINGLE_BUFFER_COUNT;
        uint16_t repeatTimes = AscendC::CeilDivision(static_cast<uint32_t>(len), oneRepeatSize);
        DataCopyParams copyParams = {1, static_cast<uint16_t>(dataCount * sizeof(T)), 0, 0};
        DataCopyPadParams padParams = {false, 0, 0, 0};

        // init fp16
        paramB16Buf = pingpongflag ? paramB16Buf1_.Get() : paramB16Buf2_.Get();
        gradB16Buf = pingpongflag ? gradB16Buf1_.Get() : gradB16Buf2_.Get();
        mB16Buf = pingpongflag ? mB16Buf1_.Get() : mB16Buf2_.Get();
        vB16Buf = pingpongflag ? paramB16Buf1_.Get() : paramB16Buf2_.Get();
        if (amsgrad_) {
            maxvB16Buf = pingpongflag ? maxvB16Buf1_.Get() : maxvB16Buf2_.Get();
        }
        // init fp32
        paramSyncID = pingpongflag ? EVENT_ID0 : EVENT_ID1;
        gradSyncID = pingpongflag ? EVENT_ID2 : EVENT_ID3;
        mvmaxvSyncID = pingpongflag ? EVENT_ID4 : EVENT_ID5;
        paramBuf = pingpongflag ? paramBuf1_.Get() : paramBuf2_.Get();
        gradBuf = pingpongflag ? gradBuf1_.Get() : gradBuf2_.Get();
        grad2Buf = pingpongflag ? grad2Buf1_.Get() : grad2Buf2_.Get();
        mBuf = pingpongflag ? mBuf1_.Get() : mBuf2_.Get();
        vBuf = pingpongflag ? paramBuf1_.Get() : paramBuf2_.Get();
        if (amsgrad_) {
            maxvBuf = pingpongflag ? maxvBuf1_.Get() : maxvBuf2_.Get();
        }

        // COMPUTE
        WaitFlag<HardEvent::MTE3_MTE2>(gradSyncID);
        DataCopyPad(gradB16Buf, gmGrads_[offset], copyParams, padParams);
        SetFlag<HardEvent::MTE2_V>(gradSyncID);

        WaitFlag<HardEvent::MTE2_V>(gradSyncID);
        Cast(gradBuf, gradB16Buf, RoundMode::CAST_NONE, dataCount);
        if (useGradScale_) {
            Muls(gradBuf, gradBuf, invGradScaleValue_, dataCount);
        }
        PipeBarrier<PIPE_V>();

        WaitFlag<HardEvent::MTE3_MTE2>(paramSyncID);
        DataCopyPad(paramB16Buf, gmParams_[offset], copyParams, padParams);
        SetFlag<HardEvent::MTE2_V>(paramSyncID);

        PipeBarrier<PIPE_V>();
        WaitFlag<HardEvent::MTE2_V>(paramSyncID);
        Cast(paramBuf, paramB16Buf, RoundMode::CAST_NONE, dataCount);
        PipeBarrier<PIPE_V>();
        if (maximize) {
            asc_vf_call<MaximizeAndWeightDecayFP32>(grad2Buf.GetPhyAddr(), paramBuf.GetPhyAddr(), gradBuf.GetPhyAddr(), weightDecay_, dataCount, oneRepeatSize, repeatTimes);
        } else {
            asc_vf_call<WeightDecayFP32>(grad2Buf.GetPhyAddr(), paramBuf.GetPhyAddr(), gradBuf.GetPhyAddr(), weightDecay_, dataCount, oneRepeatSize, repeatTimes);
        }
        PipeBarrier<PIPE_V>();
        Cast(gradB16Buf, gradBuf, RoundMode::CAST_RINT, dataCount);
        SetFlag<HardEvent::V_MTE3>(gradSyncID);

        WaitFlag<HardEvent::V_MTE3>(gradSyncID);
        if (useGradScale_) {
            DataCopyPad(gmGradsOut_[offset], gradB16Buf, copyParams, padParams);
        }
        SetFlag<HardEvent::MTE3_MTE2>(gradSyncID);

        WaitFlag<HardEvent::MTE3_MTE2>(mvmaxvSyncID);
        DataCopyPad(mB16Buf, gmExpAvg_[offset], copyParams, padParams);
        DataCopyPad(vB16Buf, gmExpAvgSqs_[offset], copyParams, padParams);
        if (amsgrad_) {
            DataCopyPad(maxvB16Buf, gmMaxExpAvgSqs_[offset], copyParams, padParams);
        }
        SetFlag<HardEvent::MTE2_V>(mvmaxvSyncID);

        WaitFlag<HardEvent::MTE2_V>(mvmaxvSyncID);
        Cast(mBuf, mB16Buf, RoundMode::CAST_NONE, dataCount);
        Cast(vBuf, vB16Buf, RoundMode::CAST_NONE, dataCount);
        Cast(maxvBuf, maxvB16Buf, RoundMode::CAST_NONE, dataCount);
        PipeBarrier<PIPE_V>();
        if (amsgrad_) {
            asc_vf_call<UpdateMVMaxV>(mBuf.GetPhyAddr(), vBuf.GetPhyAddr(), maxvBuf.GetPhyAddr(), grad2Buf.GetPhyAddr(), beta1_, beta2_, 1.0f - beta1_, 1.0f - beta2_, dataCount, oneRepeatSize, repeatTimes);
        } else {
            asc_vf_call<UpdateMV>(mBuf.GetPhyAddr(), vBuf.GetPhyAddr(), grad2Buf.GetPhyAddr(), beta1_, beta2_, 1.0f - beta1_, 1.0f - beta2_, dataCount, oneRepeatSize, repeatTimes);
        }

        PipeBarrier<PIPE_V>();

        if (amsgrad_) {
            asc_vf_call<UpdateParamFP32>(paramBuf.GetPhyAddr(), mBuf.GetPhyAddr(), maxvBuf.GetPhyAddr(), -stepSize_, biasCorrection2Sqrt_, dataCount, oneRepeatSize, repeatTimes);
        } else {
            asc_vf_call<UpdateParamFP32>(paramBuf.GetPhyAddr(), mBuf.GetPhyAddr(), vBuf.GetPhyAddr(), -stepSize_, biasCorrection2Sqrt_, dataCount, oneRepeatSize, repeatTimes);
        }
        PipeBarrier<PIPE_V>();
        Cast(mBuf, mBuf, RoundMode::CAST_RINT, dataCount);
        Cast(vB16Buf, vBuf, RoundMode::CAST_RINT, dataCount);
        if (amsgrad_) {
            Cast(maxvB16Buf, maxvBuf, RoundMode::CAST_RINT, dataCount);
        }
        SetFlag<HardEvent::V_MTE3>(mvmaxvSyncID);
        Cast(paramB16Buf, paramBuf, RoundMode::CAST_RINT, dataCount);
        SetFlag<HardEvent::V_MTE3>(paramSyncID);

        WaitFlag<HardEvent::V_MTE3>(mvmaxvSyncID);
        DataCopyPad(gmExpAvgOut_[offset], mB16Buf, copyParams, padParams);
        DataCopyPad(gmExpAvgSqsOut_[offset], vB16Buf, copyParams, padParams);
        if (amsgrad_) {
            DataCopyPad(gmMaxExpAvgSqsOut_[offset], maxvB16Buf, copyParams, padParams);
        }
        SetFlag<HardEvent::MTE3_MTE2>(mvmaxvSyncID);

        WaitFlag<HardEvent::V_MTE3>(paramSyncID);
        DataCopyPad(gmParamsOut_[offset], paramB16Buf, copyParams, padParams);
        SetFlag<HardEvent::MTE3_MTE2>(paramSyncID);

        pingpongflag = !pingpongflag;
    }
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID3);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID4);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID5);
}

} // namespace FusedAdam
#endif // _FUSED_ADAM_KERNEL_REGBASE_H_