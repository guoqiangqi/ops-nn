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
 * \file group_norm_swish_grad_channel_fit_ub.h
 * \brief
 */

#ifndef GROUP_NORM_SWISH_GRAD_CHANNEL_FIT_UB_H
#define GROUP_NORM_SWISH_GRAD_CHANNEL_FIT_UB_H

template <typename T, bool isDeterministic>
__aicore__ inline void GroupNormSwishGrad<T, isDeterministic>::InitChannelFitUbBuffer()
{
    if constexpr (IsSameType<T, float>::value) {
        uint32_t hxwAllocSpace = Ceil(this->eleNumPerChannel, tPerBlock) * sizeof(float);
        uint32_t cGAllocSpace = Ceil(this->cG, tPerBlock) * sizeof(float);
        pipe.InitBuffer(inQueueDy, 1, hxwAllocSpace);
        pipe.InitBuffer(inQueueX, 1, hxwAllocSpace);
        pipe.InitBuffer(inQueueGamma, 1, cGAllocSpace);
        pipe.InitBuffer(inQueueBeta, 1, cGAllocSpace);
        pipe.InitBuffer(outTbufDyNew, hxwAllocSpace);
        pipe.InitBuffer(outTbufDswish, hxwAllocSpace);
        pipe.InitBuffer(outQueueDgamma, 1, cGAllocSpace);
        pipe.InitBuffer(outQueueDbeta, 1, cGAllocSpace);
        pipe.InitBuffer(tempQueueHxw, 1, hxwAllocSpace);
    } else if constexpr (IsSameType<T, half>::value || IsSameType<T, bfloat16_t>::value) {
        uint32_t hxwAllocSpace = Ceil(this->eleNumPerChannel, tPerBlock);
        uint32_t cGAllocSpace = Ceil(this->cG, tPerBlock);
        pipe.InitBuffer(inQueueDy, 1, hxwAllocSpace * sizeof(float));
        pipe.InitBuffer(inTbufDyT, hxwAllocSpace * sizeof(T));
        pipe.InitBuffer(inQueueX, 1, hxwAllocSpace * sizeof(float));
        pipe.InitBuffer(inTbufXT, hxwAllocSpace * sizeof(T));
        pipe.InitBuffer(inQueueGamma, 1, cGAllocSpace * sizeof(float));
        pipe.InitBuffer(inTbufGammaT, cGAllocSpace * sizeof(T));
        pipe.InitBuffer(inQueueBeta, 1, cGAllocSpace * sizeof(float));
        pipe.InitBuffer(inTbufBetaT, cGAllocSpace * sizeof(T));
        pipe.InitBuffer(outTbufDyNew, hxwAllocSpace * sizeof(float));
        pipe.InitBuffer(outTbufDswish, hxwAllocSpace * sizeof(float));
        pipe.InitBuffer(outTbufDgammaT, cGAllocSpace * sizeof(T));
        pipe.InitBuffer(outTbufDbetaT, cGAllocSpace * sizeof(T));
        pipe.InitBuffer(outQueueDgamma, 1, cGAllocSpace * sizeof(float));
        pipe.InitBuffer(outQueueDbeta, 1, cGAllocSpace * sizeof(float));
        pipe.InitBuffer(tempQueueHxw, 1, hxwAllocSpace * sizeof(float));
    }
}

// UB can hold one channel HxW, while the full group does not.
// Each channel is copied, normalized, reduced, and later revisited for dx.
template <typename T, bool isDeterministic>
__aicore__ inline void GroupNormSwishGrad<T, isDeterministic>::ComputeChannelFitUb(int32_t taskIdx)
{
    LocalTensor<float> temp1Local = outQueueDbeta.AllocTensor<float>();
    LocalTensor<float> temp2Local = outQueueDgamma.AllocTensor<float>();
    uint32_t baseOffset = taskIdx * this->eleNumPerGroup;
    uint32_t onceProcessEleNum = this->eleNumPerChannel;
    uint32_t channelIdx = (taskIdx % this->g) * this->cG;

    LocalTensor<T> dyTLocal;
    LocalTensor<T> xTLocal;
    LocalTensor<float> dyLocal;
    LocalTensor<float> xLocal;
    LocalTensor<float> tempHxwLocal;
    LocalTensor<float> dyNew = outTbufDyNew.Get<float>(this->eleNumPerChannel);
    LocalTensor<float> dswishRes = outTbufDswish.Get<float>(this->eleNumPerChannel);
    LocalTensor<float> gammaLocal = inQueueGamma.AllocTensor<float>();
    LocalTensor<float> betaLocal = inQueueBeta.AllocTensor<float>();
    Duplicate(temp1Local, 0.0f, this->cG);
    Duplicate(temp2Local, 0.0f, this->cG);
    PipeBarrier<PIPE_V>();
    CustomDataCopyIn(gammaLocal, inTbufGammaT, gammaGm, channelIdx, this->cG);
    CustomDataCopyIn(betaLocal, inTbufBetaT, betaGm, channelIdx, this->cG);
    float gamma = 0;
    float beta = 0;
    float scaleFactor = this->swishScale * float(-1.0);
    for (int32_t cGIdx = 0; cGIdx < this->cG; cGIdx++) {
        uint32_t offset = baseOffset + cGIdx * this->eleNumPerChannel;
        xLocal = inQueueX.AllocTensor<float>();
        dyLocal = inQueueDy.AllocTensor<float>();
        CustomDataCopyIn(xLocal, inTbufXT, xGm, offset, onceProcessEleNum);
        CustomDataCopyIn(dyLocal, inTbufDyT, dyGm, offset, onceProcessEleNum);
        event_t eventIdMte2ToV0 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(eventIdMte2ToV0);
        WaitFlag<HardEvent::MTE2_V>(eventIdMte2ToV0);
        MulsAddsTemplate(xLocal, this->rstdScalar, (-1.0f * this->meanScalar * this->rstdScalar),
            this->eleNumPerChannel);
        gamma = gammaLocal.GetValue(cGIdx);
        beta = betaLocal.GetValue(cGIdx);
        event_t eventIdSToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
        SetFlag<HardEvent::S_V>(eventIdSToV);
        WaitFlag<HardEvent::S_V>(eventIdSToV);
        SwishGradMulXReduceTemplate(temp1Local, temp2Local, dyNew, dswishRes, xLocal, dyLocal,
            static_cast<uint32_t>(cGIdx), gamma, beta, scaleFactor, this->eleNumPerChannel);
        inQueueX.FreeTensor(xLocal);
        inQueueDy.FreeTensor(dyLocal);
    }
    event_t eventIdVToMTE3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(eventIdVToMTE3);
    WaitFlag<HardEvent::V_MTE3>(eventIdVToMTE3);
    ModeSelection(taskIdx, temp2Local, temp1Local);
    float c1 = 0;
    float c2 = 0;
    MulReduceSumTemplate(temp1Local, temp2Local, gammaLocal, cG, c1, c2);
    outQueueDbeta.FreeTensor(temp1Local);
    outQueueDgamma.FreeTensor(temp2Local);
    for (int32_t cGIdx = 0; cGIdx < this->cG; cGIdx++) {
        uint32_t offset = baseOffset + cGIdx * this->eleNumPerChannel;
        xLocal = inQueueX.AllocTensor<float>();
        dyLocal = inQueueDy.AllocTensor<float>();
        tempHxwLocal = tempQueueHxw.AllocTensor<float>();
        CustomDataCopyIn(xLocal, inTbufXT, xGm, offset, onceProcessEleNum);
        CustomDataCopyIn(dyLocal, inTbufDyT, dyGm, offset, onceProcessEleNum);
        event_t eventIdMte2ToV0 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(eventIdMte2ToV0);
        WaitFlag<HardEvent::MTE2_V>(eventIdMte2ToV0);
        MulsAddsTemplate(xLocal, this->rstdScalar, (-1.0f * this->meanScalar * this->rstdScalar),
            this->eleNumPerChannel);
        gamma = (float)gammaLocal.GetValue(cGIdx);
        beta = (float)betaLocal.GetValue(cGIdx);
        event_t eventIdSToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
        SetFlag<HardEvent::S_V>(eventIdSToV);
        WaitFlag<HardEvent::S_V>(eventIdSToV);
        SwishDxTemplate(tempHxwLocal, xLocal, dyLocal, gamma, beta, scaleFactor,
            this->rstdScalar * gamma, this->rstdScalar * c1, this->rstdScalar * c2,
            this->eleNumPerChannel);
        inQueueX.FreeTensor(xLocal);
        inQueueDy.FreeTensor(dyLocal);
        event_t eventIdVToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(eventIdVToMte3);
        WaitFlag<HardEvent::V_MTE3>(eventIdVToMte3);
        CustomDataCopyOut(tempHxwLocal, offset, inTbufDyT, eleNumPerChannel);
        tempQueueHxw.FreeTensor(tempHxwLocal);
    }
    inQueueGamma.FreeTensor(gammaLocal);
    inQueueBeta.FreeTensor(betaLocal);
}

#endif // GROUP_NORM_SWISH_GRAD_CHANNEL_FIT_UB_H
