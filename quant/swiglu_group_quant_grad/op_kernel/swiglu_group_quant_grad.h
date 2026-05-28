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
 * \file swiglu_group_quant_grad.h
 * \brief SwiGLU Group Dynamic Quant Backward kernel header
 */

#ifndef SWIGLU_GROUP_QUANT_GRAD_H
#define SWIGLU_GROUP_QUANT_GRAD_H

#include "swiglu_group_quant_grad_base.h"

namespace SwigluGroupQuantGradOpt {
using namespace AscendC;

template <typename inType>
class SwigluGroupQuantGrad : public SwigluGroupQuantGradBase {
public:
    __aicore__ inline SwigluGroupQuantGrad(TPipe *pipe)
    {
        pPipe = pipe;
    }

    __aicore__ inline void Init(GM_ADDR gradYGm, GM_ADDR xGm, GM_ADDR topkWeightGm, GM_ADDR yOriginGm,
        GM_ADDR groupIndexGm, GM_ADDR gradXGm, GM_ADDR gradWeightGm, GM_ADDR workspace,
        const SwigluGroupQuantGradTilingData *__restrict tilingData);

    __aicore__ inline void Process();

private:
    __aicore__ inline void InitBuffer();
    
    __aicore__ inline void InitParams();
    
    __aicore__ inline void CopyInGradY(uint32_t tokenOffset, uint32_t hOffset, uint32_t tileTokensLocal, uint32_t tileHLocal);
    
    __aicore__ inline void CopyInX(uint32_t tokenOffset, uint32_t hOffset, uint32_t tileTokensLocal, uint32_t tileHLocal);
    
    __aicore__ inline void ComputeSiLUGrad(LocalTensor<float> &x0Local, LocalTensor<float> &sigmoidX0Local,
        LocalTensor<float> &siluGradX0Local, uint32_t computeSize);
    
    __aicore__ inline void ComputeGradX(LocalTensor<float> &gradY0Local, LocalTensor<float> &x1Local,
        LocalTensor<float> &siluGradX0Local, LocalTensor<float> &gradX0Local,
        LocalTensor<float> &siluX0Local, LocalTensor<float> &gradX1Local, uint32_t computeSize);
    
    __aicore__ inline void ApplyClampMask(LocalTensor<float> &x0TruncatedLocal, LocalTensor<float> &x1TruncatedLocal,
        LocalTensor<float> &gradX0Local, LocalTensor<float> &gradX1Local, uint32_t computeSize);
    
    __aicore__ inline void ComputeGradWeight(LocalTensor<float> &gradYLocal, LocalTensor<float> &yOriginLocal,
        LocalTensor<float> &gradWeightLocal, uint32_t computeSize);
    
    __aicore__ inline void CopyOutGradX(uint32_t tokenOffset, uint32_t hOffset, uint32_t tileTokensLocal, uint32_t tileHLocal);
    
    __aicore__ inline void CopyOutGradWeight(uint32_t tokenOffset, uint32_t tileTokensLocal);

    GlobalTensor<inType> gradYGm_;
    GlobalTensor<inType> xGm_;
    GlobalTensor<float> topkWeightGm_;
    GlobalTensor<inType> yOriginGm_;
    GlobalTensor<int64_t> groupIndexGm_;
    GlobalTensor<inType> gradXGm_;
    GlobalTensor<float> gradWeightGm_;
    
    TQue<QuePosition::VECIN, DB_BUFFER_NUM> gradYQueue_;
    TQue<QuePosition::VECIN, DB_BUFFER_NUM> xQueue_;
    TQue<QuePosition::VECIN, BUFFER_NUM> topkQueue_;
    TQue<QuePosition::VECIN, BUFFER_NUM> yOriginQueue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> gradX0Queue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> gradX1Queue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> gradWeightQueue_;
    
    TBuf<QuePosition::VECCALC> x0Buf_;
    TBuf<QuePosition::VECCALC> x1Buf_;
    TBuf<QuePosition::VECCALC> x0TruncatedBuf_;
    TBuf<QuePosition::VECCALC> x1TruncatedBuf_;
    TBuf<QuePosition::VECCALC> sigmoidX0Buf_;
    TBuf<QuePosition::VECCALC> siluX0Buf_;
    TBuf<QuePosition::VECCALC> siluGradX0Buf_;
    TBuf<QuePosition::VECCALC> gradY0Buf_;
    TBuf<QuePosition::VECCALC> tmpBuf_;
};

}

#endif // SWIGLU_GROUP_QUANT_GRAD_H