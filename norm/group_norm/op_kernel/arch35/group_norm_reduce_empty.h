/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GROUP_NORM_REDUCE_EMPTY_H_
#define GROUP_NORM_REDUCE_EMPTY_H_

#include "kernel_operator.h"

namespace GroupNorm {
using namespace AscendC;

template <typename T>
class GroupNormReduceEmpty {
public:
    __aicore__ inline void Init(GM_ADDR mean, GM_ADDR variance, const GroupNormTilingData* tilingData)
    {
        tiling_ = tilingData;
        blockIdx_ = GetBlockIdx();
        blockNum_ = GetBlockNum();
        currentElements_ = blockIdx_ == blockNum_ - 1 ? tiling_->numLastCore : tiling_->numPerCore;
        gmOffset_ = blockIdx_ * tiling_->numPerCore;
        meanGm_.SetGlobalBuffer((__gm__ T*)mean + gmOffset_, currentElements_);
        varianceGm_.SetGlobalBuffer((__gm__ T*)variance + gmOffset_, currentElements_);
        if (currentElements_ > 0) {
            pipe_.InitBuffer(outputBuffer_, tiling_->processSize * sizeof(T));
        }
    }

    __aicore__ inline void Process()
    {
        if (currentElements_ == 0) {
            return;
        }
        LocalTensor<T> output = outputBuffer_.Get<T>();
        Duplicate(output, AscendC::NumericLimits<T>::QuietNaN(), tiling_->processSize);
        PipeBarrier<PIPE_ALL>();
        int64_t loopCount = (currentElements_ + tiling_->processSize - 1) / tiling_->processSize;
        for (int64_t i = 0; i < loopCount; ++i) {
            int64_t current = i == loopCount - 1 ? currentElements_ - (loopCount - 1) * tiling_->processSize :
                                                   tiling_->processSize;
            DataCopyExtParams params{1, static_cast<uint32_t>(current * sizeof(T)), 0, 0, 0};
            DataCopyPad(meanGm_[i * tiling_->processSize], output, params);
            DataCopyPad(varianceGm_[i * tiling_->processSize], output, params);
        }
    }

private:
    const GroupNormTilingData* tiling_{nullptr};
    TPipe pipe_;
    TBuf<> outputBuffer_;
    GlobalTensor<T> meanGm_;
    GlobalTensor<T> varianceGm_;
    int64_t blockIdx_{0};
    int64_t blockNum_{0};
    int64_t currentElements_{0};
    int64_t gmOffset_{0};
};
} // namespace GroupNorm

#endif // GROUP_NORM_REDUCE_EMPTY_H_
