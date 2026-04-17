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
 * \file conv_bp_bias_ub_tools.h
 * \brief UB Bias场景工具类：同步定义、Buffer初始化、迭代管理
 */

#ifndef CONV_BP_BIAS_UB_TOOLS_H
#define CONV_BP_BIAS_UB_TOOLS_H

#include "conv_bp_sub_func_mix.h"

namespace Convolution3DBackpropFunc {

constexpr uint8_t FLAG_UB_BIAS_FIXP_V = 10;
constexpr uint8_t FLAG_UB_BIAS_V_MTE3 = 11;
constexpr uint8_t FLAG_UB_BIAS_MTE3_FIXP = 12;

constexpr uint8_t SYNC_MODE_UB_BIAS = CV_ENHANCE_MODE;
constexpr uint8_t VEC_ID_MAX_UB_BIAS = 16;

constexpr uint32_t UB_ALIGN_SIZE = 16;
constexpr uint32_t UB_MAX_REPEAT_TIMES = 255;
constexpr uint32_t UB_CALC_ONE_REPEAT = 64;
constexpr uint32_t COUNT_ONE_BLK_B32 = 8;

constexpr uint32_t ONE_BLK_SIZE = 32;
constexpr uint32_t ONE_BLK_SHIFT_SIZE = 5;

template <class Intf>
__aicore__ inline void BiasUbInitBuf(Intf *self)
{
    const uint32_t alignM = DivCeil16(self->ctx.tiling_->baseM);
    const uint32_t alignN = DivCeil16(self->ctx.tiling_->baseN);
    
    self->ctx.pipe_.InitBuffer(self->ctx.biasUbOutBuf_, 
        alignM * alignN * sizeof(float));
    self->ctx.biasUbOutTensor_ = self->ctx.biasUbOutBuf_.template Get<float>();
    
    self->ctx.pipe_.InitBuffer(self->ctx.biasUbBuf_, 
        alignN * sizeof(float));
    self->ctx.biasUbTensor_ = self->ctx.biasUbBuf_.template Get<float>();
}

template <class Intf>
__aicore__ inline void BiasUbVecInit(Intf *self)
{
    if ASCEND_IS_AIC_SHOULD_RETURN {
        return;
    }
    
    self->ctx.vecId = GetSubBlockIdx();
    
    BiasUbInitBuf<Intf>(self);
    
    self->ctx.biasUbFixpipeTools.SetParams(self);
    self->ctx.biasUbLoadParamsTools.SetParams(self);
    self->ctx.biasUbCalcTools.SetParams(self);
    self->ctx.biasUbCopyOutTools.SetParams(self);
    
    self->ctx.isFirstIterateUbBias_ = true;
    self->ctx.fixpTimesUbBias_ = 0;
}

template <class Intf>
__aicore__ inline void BiasUbCalcFixpTimes(Intf *self)
{
    self->ctx.fixpTimesTotalUbBias_ = self->ctx.ddr2l1LoopBatch_ * 
        self->ctx.ddr2l1LoopN_ * self->ctx.l12l0LoopN_ * self->ctx.ddr2l1LoopD_;
    self->ctx.fixpTimesTotalUbBias_ *= self->ctx.singleCoreHo_ * 
        DivCeil(self->ctx.singleCoreWo_, self->ctx.tiling_->baseM);
}

template <class Intf>
__aicore__ inline void BiasUbParamsUpdate(Intf *self)
{
    const uint32_t alignN = DivCeil16(self->ctx.tiling_->baseN);
    
    self->ctx.currentMUb_ = self->ctx.baseUseM_;
    self->ctx.currentNUb_ = self->ctx.baseUseN_;
    
    self->ctx.loadBiasFlag_ = self->ctx.isFirstIterateUbBias_ || 
        (self->ctx.mUbIter_ == 0 && self->ctx.nL0Iter_ == 0);
}

template <class Intf>
__aicore__ inline bool BiasUbIterUpdate(Intf *self)
{
    self->ctx.fixpTimesUbBias_++;
    
    if (unlikely(self->ctx.isFirstIterateUbBias_)) {
        return true;
    }
    
    self->ctx.mUbIter_++;
    if (self->ctx.mUbIter_ == self->ctx.l0C2UbLoopM_) {
        self->ctx.mUbIter_ = 0;
        
        self->ctx.woL0Iter_++;
        if (self->ctx.woL0Iter_ == self->ctx.maxWoL0Iter_) {
            self->ctx.woL0Iter_ = 0;
            
            self->ctx.hoL0Iter_++;
            if (self->ctx.hoL0Iter_ == self->ctx.maxHoL0Iter_) {
                self->ctx.hoL0Iter_ = 0;
                
                self->ctx.nL0Iter_++;
                if (self->ctx.nL0Iter_ == self->ctx.maxNL0Iter_) {
                    self->ctx.nL0Iter_ = 0;
                    
                    return false;
                }
            }
        }
    }
    
    return true;
}

template <class Intf>
__aicore__ inline void BiasUbIterInit(Intf *self)
{
    self->ctx.mUbIter_ = 0;
    self->ctx.woL0Iter_ = 0;
    self->ctx.hoL0Iter_ = 0;
    self->ctx.nL0Iter_ = 0;
    
    self->ctx.l0C2UbLoopM_ = DivCeil(self->ctx.baseUseM_, self->ctx.tiling_->baseM);
    self->ctx.maxWoL0Iter_ = DivCeil(self->ctx.singleCoreWo_, self->ctx.tiling_->woL0);
    self->ctx.maxHoL0Iter_ = DivCeil(self->ctx.singleCoreHo_, self->ctx.tiling_->hoL0);
    self->ctx.maxNL0Iter_ = DivCeil(self->ctx.singleCoreCin_, self->ctx.tiling_->baseN);
    
    BiasUbCalcFixpTimes<Intf>(self);
    self->ctx.fixpTimesUbBias_ = 0;
    self->ctx.isFirstIterateUbBias_ = true;
}

}

#endif