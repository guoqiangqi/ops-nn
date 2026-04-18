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
    }
    
    __aicore__ inline void AddBiasInUb()
    {
        uint64_t baseOffset = self_->ctx.curDinIdx_ * self_->ctx.hiWi_ + 
            self_->ctx.curML0Idx_ * self_->ctx.tiling_->baseM;
        
        for (uint32_t nIdx = 0; nIdx < self_->ctx.currentNUb_; ++nIdx) {
            uint64_t cinOffset = nIdx * self_->ctx.diHiWi_ + baseOffset;
            
            float biasVal = self_->ctx.biasUbTensor_.GetValue(nIdx);
            Adds<float>(self_->ctx.biasUbOutTensor_[cinOffset],
                self_->ctx.biasUbOutTensor_[cinOffset],
                biasVal,
                self_->ctx.currentMUb_);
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
        uint64_t dstOffset = 
            self_->ctx.curNL0Idx_ * self_->ctx.tiling_->baseN * self_->ctx.diHiWi_ +
            self_->ctx.curDinIdx_ * self_->ctx.hiWi_ +
            self_->ctx.curML0Idx_ * self_->ctx.tiling_->baseM;
        
        uint64_t srcOffset = 
            self_->ctx.curDinIdx_ * self_->ctx.hiWi_ +
            self_->ctx.curML0Idx_ * self_->ctx.tiling_->baseM;
        
        DataCopyParams copyParams;
        copyParams.blockCount = self_->ctx.currentNUb_;
        copyParams.blockLen = self_->ctx.currentMUb_ * sizeof(float);
        uint32_t srcStrideVal = (self_->ctx.diHiWi_ - self_->ctx.currentMUb_) * sizeof(float) >> ONE_BLK_SHIFT_SIZE;
        uint32_t dstStrideVal = (self_->ctx.diHiWi_ - self_->ctx.currentMUb_) * sizeof(float);
        copyParams.srcStride = static_cast<uint16_t>(srcStrideVal);
        copyParams.dstStride = static_cast<uint16_t>(dstStrideVal);
        
        event_t eventId = static_cast<event_t>(
            self_->ctx.pipe_.FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(eventId);
        WaitFlag<HardEvent::V_MTE3>(eventId);
        
        DataCopyPad<float>(output[dstOffset], 
            self_->ctx.biasUbOutTensor_[srcOffset], copyParams);
    }

private:
    Intf *self_ = nullptr;
};

template <class Intf>
__aicore__ inline bool BiasUbVecImpl(Intf *self, const GlobalTensor<typename Intf::DstT> &output)
{
    if ASCEND_IS_AIC_SHOULD_RETURN {
        return false;
    }
    
    bool loadBiasFlag = false;
    BiasUbParamsUpdate<Intf>(self);
    
    CrossCoreWaitFlag<SYNC_MODE, PIPE_V>(
        self->ctx.vecId_ * VEC_ID_MAX_UB_BIAS + FLAG_UB_BIAS_FIXP_V);
    
    if (self->ctx.loadBiasFlag_) {
        self->ctx.biasUbLoadParamsTools.LoadBiasParams();
    }
    
    self->ctx.biasUbCalcTools.AddBiasInUb();
    
    self->ctx.biasUbCopyOutTools.CopyUbToGm(output);
    
    CrossCoreSetFlag<SYNC_MODE, PIPE_MTE3>(FLAG_UB_BIAS_MTE3_FIXP);
    
    return false;
}

}

#endif