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
 * \file conv_bp_bias_ub_fixpipe_impl.h
 * \brief AIC侧Fixpipe实现：L0C→UB搬运
 */

#ifndef CONV_BP_BIAS_UB_FIXPIPE_IMPL_H
#define CONV_BP_BIAS_UB_FIXPIPE_IMPL_H

#include "conv_bp_bias_ub_tools.h"

namespace Convolution3DBackpropFunc {

constexpr FixpipeConfig CFG_COLUMN_MAJOR_UB_BIAS = {CO2Layout::COLUMN_MAJOR, true};

template <class Intf>
class BiasUbFixpipeTools {
public:
    __aicore__ inline BiasUbFixpipeTools() {}
    
    __aicore__ inline void SetParams(Intf *self) {
        self_ = self;
        alignM = DivCeil16(self->ctx.tiling_->baseM);
        alignN = DivCeil16(self->ctx.tiling_->baseN);
        subBlockId = 0;
    }
    
    __aicore__ inline void CopyOut(const LocalTensor<typename Intf::L0cT> &l0cBuf)
    {
        FixpipeParamsC310<CFG_COLUMN_MAJOR_UB_BIAS.format> fixPipeParams;
        
        fixPipeParams.mSize = self_->ctx.baseUseM_;
        fixPipeParams.nSize = self_->ctx.baseUseN_;
        fixPipeParams.srcStride = alignM;
        fixPipeParams.dstStride = alignM;
        fixPipeParams.quantPre = QuantMode_t::NoQuant;
        
        Fixpipe<float, typename Intf::L0cT, CFG_COLUMN_MAJOR_UB_BIAS>(
            self_->ctx.biasUbOutTensor_, l0cBuf, fixPipeParams);
        
        CrossCoreSetFlag<SYNC_MODE_UB_BIAS, PIPE_FIX>(
            subBlockId * VEC_ID_MAX_UB_BIAS + FLAG_UB_BIAS_FIXP_V);
        
        subBlockId ^= 1;
    }

private:
    Intf *self_ = nullptr;
    uint32_t alignM = 0;
    uint32_t alignN = 0;
    uint8_t subBlockId = 0;
};

template <class Intf>
__aicore__ inline void BiasUbAicImpl(Intf *self, 
    const LocalTensor<typename Intf::L0cT> &useC1Buf)
{
    if ASCEND_IS_AIV_SHOULD_RETURN {
        return;
    }
    
    self->ctx.biasUbFixpipeTools.CopyOut(useC1Buf);
    
    if (!self->ctx.isFirstIterateUbBias_) {
        CrossCoreWaitFlag<SYNC_MODE_UB_BIAS, PIPE_FIX>(FLAG_UB_BIAS_MTE3_FIXP);
    }
    
    FreeTensorC1Buf<Intf>(self, useC1Buf);
}

}

#endif