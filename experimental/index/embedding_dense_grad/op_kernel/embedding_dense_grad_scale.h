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
 * \file embedding_dense_grad_scale.h
 * \brief key 1（SCALE 频次缩放）第二阶段成员函数实现（被 embedding_dense_grad_kernel.h 在类声明后 include）。
 */

#ifndef __EMBEDDING_DENSE_GRAD_SCALE_H__
#define __EMBEDDING_DENSE_GRAD_SCALE_H__

#include "embedding_dense_grad_kernel.h"

namespace NsEmbeddingDenseGrad {
using namespace AscendC;

template <bool SCALE, bool UNIQUE>
__aicore__ inline void EmbeddingDenseGradKernel<SCALE, UNIQUE>::ScalePhase()
{
    const uint64_t w0 = blockIdx_ * t_->scaleWeightPerCore;
    uint64_t w1 = w0 + t_->scaleWeightPerCore;
    if (w1 > t_->numWeights) {
        w1 = t_->numWeights;
    }
    if (w0 >= w1) {
        return;
    }
    LocalTensor<float> cnt = cntBuf_.Get<float>();
    LocalTensor<float> row = rowBuf_.Get<float>();
    uint64_t base = w0;
    while (base < w1) {
        uint64_t n = w1 - base;
        if (n > EDG_CNT_CHUNK) {
            n = EDG_CNT_CHUNK;
        }
        const uint64_t copyLen = (n + EDG_BLOCK_FP32 - 1) / EDG_BLOCK_FP32 * EDG_BLOCK_FP32;
        DataCopy(cnt, cntGm_[base], copyLen); // base 8 对齐（scaleWeightPerCore 为 8 倍数）
        PipeBarrier<PIPE_ALL>();
        for (uint64_t i = 0; i < n; ++i) {
            const float c = cnt.GetValue(i);
            if (c <= 1.0f) {
                continue;
            }
            // c > 1.0f is guaranteed by the guard above; the explicit positive
            // check keeps the divide provably non-zero for static analysis.
            const float recip = (c > 0.0f) ? (1.0f / c) : 0.0f;
            const uint64_t wRow = base + i;
            if (t_->tailDim == 0) {
                for (uint64_t ck = 0; ck < chunkCnt_; ++ck) {
                    const uint64_t cOff = ck * t_->formerEmbeddingDim;
                    const uint64_t w = (ck == t_->formerDimRepTime) ? t_->tailEmbeddingDim : t_->formerEmbeddingDim;
                    DataCopy(row, outGm_[wRow * dim_ + cOff], w);
                    PipeBarrier<PIPE_ALL>();
                    Muls(row, row, recip, w);
                    PipeBarrier<PIPE_ALL>();
                    DataCopy(outGm_[wRow * dim_ + cOff], row, w);
                    PipeBarrier<PIPE_ALL>();
                }
            } else {
                for (uint64_t j = 0; j < dim_; ++j) {
                    outGm_.SetValue(wRow * dim_ + j, outGm_.GetValue(wRow * dim_ + j) * recip);
                }
                PipeBarrier<PIPE_ALL>();
            }
        }
        base += n;
    }
}

} // namespace NsEmbeddingDenseGrad

#endif // __EMBEDDING_DENSE_GRAD_SCALE_H__
