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
 * \file conv_bp_bias_ub_vec_impl.h
 * \brief AIV侧Vector计算实现：Bias搬运、Add计算、UB→GM输出
 */

#ifndef CONV_BP_BIAS_UB_VEC_IMPL_H
#define CONV_BP_BIAS_UB_VEC_IMPL_H

#include "conv_bp_bias_ub_tools.h"

namespace Convolution3DBackpropFunc {

template <class Intf>
class BiasUbLoadParamsTools {
public:
    __aicore__ inline BiasUbLoadParamsTools() {}
    
    __aicore__ inline void SetParams(Intf *self) {
        self_ = self;
    }
    
    __aicore__ inline void LoadBiasParams()
    {
        const uint32_t alignN = DivCeil16(self_->ctx.tiling_->baseN);
        
        DataCopyParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = self_->ctx.currentNUb_ * sizeof(float);
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        
        DataCopyPadParams padParams;
        padParams.isPad = true;
        uint32_t rightPadding = alignN - self_->ctx.currentNUb_;
        padParams.rightPadding = static_cast<uint8_t>(rightPadding);
        padParams.leftPadding = 0;
        
        uint64_t biasOffset = self_->ctx.curNL0Idx_ * self_->ctx.tiling_->baseN;
        
        DataCopyPad<float>(self_->ctx.biasUbTensor_, 
            self_->ctx.biasGlobal_[biasOffset], copyParams, padParams);
        
        event_t eventId = static_cast<event_t>(
            self_->ctx.pipe_.FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(eventId);
        WaitFlag<HardEvent::MTE2_V>(eventId);
        PipeBarrier<PIPE_V>();
    }

private:
    Intf *self_ = nullptr;
};

template <class Intf>
class BiasUbCalcTools {
public:
    __aicore__ inline BiasUbCalcTools() {}
    
    __aicore__ inline void SetParams(Intf *self) {
        self_ = self;
        alignN = DivCeil16(self->ctx.tiling_->baseN);
        
        uint32_t repStride = alignN / COUNT_ONE_BLK_B32;
        repeatParams.dstBlkStride = 1;
        repeatParams.src0BlkStride = 1;
        repeatParams.src1BlkStride = 1;
        repeatParams.dstRepStride = static_cast<uint16_t>(repStride);
        repeatParams.src0RepStride = static_cast<uint16_t>(repStride);
        repeatParams.src1RepStride = 0;
    }
    
    __aicore__ inline void AddBiasInUb()
    {
        uint32_t maxMIter = DivCeil(self_->ctx.currentMUb_, UB_MAX_REPEAT_TIMES);
        if (maxMIter > 0) maxMIter--;
        uint32_t maxNIter = DivCeil(self_->ctx.currentNUb_, UB_CALC_ONE_REPEAT);
        if (maxNIter > 0) maxNIter--;
        
        uint32_t repeatTimeTail = self_->ctx.currentMUb_ % UB_MAX_REPEAT_TIMES;
        if (repeatTimeTail == 0) repeatTimeTail = UB_MAX_REPEAT_TIMES;
        
        uint32_t calcCountTail = self_->ctx.currentNUb_ % UB_CALC_ONE_REPEAT;
        if (calcCountTail == 0) calcCountTail = UB_CALC_ONE_REPEAT;
        
        for (uint32_t mIter = 0; mIter <= maxMIter; ++mIter) {
            uint32_t repeatTime = (mIter == maxMIter) ? repeatTimeTail : UB_MAX_REPEAT_TIMES;
            uint32_t mOffset = mIter * UB_MAX_REPEAT_TIMES * alignN;
            
            for (uint32_t nIter = 0; nIter <= maxNIter; ++nIter) {
                uint32_t calcCount = (nIter == maxNIter) ? calcCountTail : UB_CALC_ONE_REPEAT;
                uint32_t nOffset = nIter * UB_CALC_ONE_REPEAT;
                uint32_t offset = mOffset + nOffset;
                
                Add<float>(self_->ctx.biasUbOutTensor_[offset],
                    self_->ctx.biasUbOutTensor_[offset],
                    self_->ctx.biasUbTensor_[nOffset],
                    calcCount, repeatTime, repeatParams);
            }
        }
        
        PipeBarrier<PIPE_V>();
    }

private:
    Intf *self_ = nullptr;
    uint32_t alignN = 0;
    BinaryRepeatParams repeatParams;
};

template <class Intf>
class BiasUbCopyOutTools {
public:
    __aicore__ inline BiasUbCopyOutTools() {}
    
    __aicore__ inline void SetParams(Intf *self) {
        self_ = self;
    }
    
    __aicore__ inline void CopyUbToGm(const GlobalTensor<typename Intf::DstT> &output)
    {
        const uint32_t alignM = DivCeil16(self_->ctx.tiling_->baseM);
        
        uint64_t dstOffset = 
            self_->ctx.curNL0Idx_ * self_->ctx.tiling_->baseN * self_->ctx.diHiWi_ +
            self_->ctx.curDinIdx_ * self_->ctx.hiWi_ +
            self_->ctx.curML0Idx_ * self_->ctx.tiling_->baseM;
        
        DataCopyParams copyParams;
        copyParams.blockCount = self_->ctx.currentNUb_;
        copyParams.blockLen = self_->ctx.currentMUb_ * sizeof(float);
        uint32_t srcStrideVal = (alignM - self_->ctx.currentMUb_) * sizeof(float) >> ONE_BLK_SHIFT_SIZE;
        copyParams.srcStride = static_cast<uint16_t>(srcStrideVal);
        uint32_t dstStrideVal = (self_->ctx.diHiWi_ - self_->ctx.currentMUb_) * sizeof(float);
        copyParams.dstStride = static_cast<uint16_t>(dstStrideVal);
        
        event_t eventId = static_cast<event_t>(
            self_->ctx.pipe_.FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(eventId);
        WaitFlag<HardEvent::V_MTE3>(eventId);
        
        DataCopyPad<float>(output[dstOffset], 
            self_->ctx.biasUbOutTensor_, copyParams);
    }

private:
    Intf *self_ = nullptr;
};

template <class Intf>
__aicore__ inline bool BiasUbVecImpl(Intf *self)
{
    if ASCEND_IS_AIC_SHOULD_RETURN {
        return false;
    }
    
    bool loadBiasFlag = false;
    BiasUbIterInit<Intf>(self);
    
    while (BiasUbIterUpdate<Intf>(self)) {
        BiasUbParamsUpdate<Intf>(self);
        
        CrossCoreWaitFlag<SYNC_MODE_UB_BIAS, PIPE_V>(
            self->ctx.vecId * VEC_ID_MAX_UB_BIAS + FLAG_UB_BIAS_FIXP_V);
        
        if (loadBiasFlag) {
            self->ctx.biasUbLoadParamsTools.LoadBiasParams();
            loadBiasFlag = false;
        }
        
        self->ctx.biasUbCalcTools.AddBiasInUb();
        
        self->ctx.biasUbCopyOutTools.CopyUbToGm(self->ctx.outputGm_);
        
        if (self->ctx.fixpTimesUbBias_ < self->ctx.fixpTimesTotalUbBias_) {
            CrossCoreSetFlag<SYNC_MODE_UB_BIAS, PIPE_MTE3>(FLAG_UB_BIAS_MTE3_FIXP);
        }
        
        self->ctx.isFirstIterateUbBias_ = false;
    }
    
    return false;
}

}

#endif