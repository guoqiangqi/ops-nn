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
 * \file cosine_embedding_loss.h
 * \brief CosineEmbeddingLoss arch35 (DAV_3510) RegBase kernel.
 *
 * Generic scalar path matching legacy canndev semantics:
 *
 *   - x1/x2 are broadcast to a common ND shape.
 *   - dimension 1 of that common shape is reduced.
 *   - target is broadcast with the reduced x shape.
 *   - target == 1 selects 1 - cos; target == -1 selects max(0, cos - margin);
 *     any other target value contributes 0.
 *
 * This path favors correctness and broad shape coverage over peak throughput. A contiguous 2-D
 * fast path can be added later without changing the public tiling contract.
 */
#ifndef OPS_LOSS_COSINE_EMBEDDING_LOSS_H_
#define OPS_LOSS_COSINE_EMBEDDING_LOSS_H_

#include <math.h>

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "cosine_embedding_loss_tiling_data.h"

namespace NsCosineEmbeddingLoss {
using namespace AscendC;

template <typename X1T, typename X2T, typename TargetT>
class CosineEmbeddingLossKernel {
public:
    __aicore__ inline CosineEmbeddingLossKernel() {}

    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR target, GM_ADDR y, GM_ADDR workspace,
                                const CosineEmbeddingLossTilingData* td, TPipe* pipe)
    {
        td_ = td;
        blockIdx_ = static_cast<int64_t>(GetBlockIdx());

        // per-core row range
        rowBase_ = blockIdx_ * td_->rowsPerCore;
        if (blockIdx_ >= td_->usedCoreNum) {
            rows_ = 0;
        } else if (blockIdx_ == td_->usedCoreNum - 1) {
            rows_ = td_->tailRows;
        } else {
            rows_ = td_->rowsPerCore;
        }

        x1Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ X1T*>(x1));
        x2Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ X2T*>(x2));
        tgtGm_.SetGlobalBuffer(reinterpret_cast<__gm__ TargetT*>(target));
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y));
        (void)workspace;
        (void)pipe;
    }

    __aicore__ inline void Process()
    {
        float accum = 0.0f;
        for (int64_t row = 0; row < rows_; ++row) {
            const int64_t outputIndex = rowBase_ + row;
            const float loss = ComputeLoss(outputIndex);
            if (td_->reduction == 0) {
                yGm_.SetValue(outputIndex, loss);
            } else {
                accum += loss * td_->meanCoef;
            }
        }
        if (td_->reduction != 0) {
            yGm_.SetValue(0, accum);
        }
    }

private:
    template <typename T>
    __aicore__ inline float ReadAsFloat(GlobalTensor<T>& gm, int64_t offset)
    {
        return static_cast<float>(gm.GetValue(static_cast<uint64_t>(offset)));
    }

    __aicore__ inline void LinearToOutputCoords(int64_t index, int64_t coords[COSINE_EMBEDDING_LOSS_MAX_RANK]) const
    {
        for (int64_t axis = static_cast<int64_t>(td_->outputRank) - 1; axis >= 0; --axis) {
            const int64_t dim = td_->outputShape[static_cast<uint32_t>(axis)];
            coords[static_cast<uint32_t>(axis)] = index % dim;
            index /= dim;
        }
    }

    __aicore__ inline int64_t OffsetFromStrides(const int64_t coords[COSINE_EMBEDDING_LOSS_MAX_RANK],
                                                const int64_t strides[COSINE_EMBEDDING_LOSS_MAX_RANK]) const
    {
        int64_t offset = 0;
        for (uint32_t axis = 0; axis < td_->outputRank; ++axis) {
            offset += coords[axis] * strides[axis];
        }
        return offset;
    }

    __aicore__ inline float ComputeLoss(int64_t outputIndex)
    {
        int64_t coords[COSINE_EMBEDDING_LOSS_MAX_RANK] = {};
        LinearToOutputCoords(outputIndex, coords);
        const int64_t x1Base = OffsetFromStrides(coords, td_->x1OutStrides);
        const int64_t x2Base = OffsetFromStrides(coords, td_->x2OutStrides);
        const int64_t targetOffset = OffsetFromStrides(coords, td_->targetOutStrides);

        float dot = 0.0f;
        float s1 = 0.0f;
        float s2 = 0.0f;
        for (int64_t c = 0; c < td_->d; ++c) {
            const float a = ReadAsFloat(x1Gm_, x1Base + c * td_->x1ReduceStride);
            const float b = ReadAsFloat(x2Gm_, x2Base + c * td_->x2ReduceStride);
            dot += a * b;
            s1 += a * a;
            s2 += b * b;
        }

        const float denom = sqrtf(s1 + td_->eps) * sqrtf(s2 + td_->eps);
        const float cos = dot / denom;
        const float target = ReadAsFloat(tgtGm_, targetOffset);
        if (target == 1.0f) {
            return 1.0f - cos;
        }
        if (target == -1.0f) {
            const float neg = cos - td_->margin;
            return neg > 0.0f ? neg : 0.0f;
        }

        return 0.0f;
    }

    const CosineEmbeddingLossTilingData* td_ = nullptr;
    int64_t blockIdx_ = 0;
    int64_t rowBase_ = 0;
    int64_t rows_ = 0;

    GlobalTensor<X1T> x1Gm_;
    GlobalTensor<X2T> x2Gm_;
    GlobalTensor<TargetT> tgtGm_;
    GlobalTensor<float> yGm_;
};

} // namespace NsCosineEmbeddingLoss

#endif // OPS_LOSS_COSINE_EMBEDDING_LOSS_H_
