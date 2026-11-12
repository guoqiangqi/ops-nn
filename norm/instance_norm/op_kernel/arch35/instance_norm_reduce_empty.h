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
 * \file instance_norm_reduce_empty.h
 * \brief 空张量(reduce empty)兜底 kernel:R==0 且 N*C>0 时,mean 填 0、variance 填 NaN,
 *        与 add_layer_norm_regbase_reduce_empty 的空归约填充约定(以及 PyTorch CUDA welford
 *        空归约行为 save_mean=0/save_invstd=NaN)保持一致。mean/variance 各占一个独立队列,
 *        循环搬出;tiling 侧 perLoopMaxIndicesElements 已按 OUTPUT_NUM=2 减半预留 UB。
 */

#ifndef INSTANCE_NORM_REDUCE_EMPTY_H_
#define INSTANCE_NORM_REDUCE_EMPTY_H_

#include "instance_norm_common.h"

namespace InstanceNormOps {
using namespace AscendC;

template <typename T_MEAN>
class InstanceNormReduceEmpty {
public:
    __aicore__ inline InstanceNormReduceEmpty(const InstanceNormReduceEmptyTilingData* tilingDataIn)
    {
        tilingData_ = tilingDataIn;
    }

    __aicore__ inline void Init(GM_ADDR mean, GM_ADDR variance)
    {
        // Init
        blockIdx_ = GetBlockIdx();
        usedCoreNum_ = GetBlockNum();
        ASSERT(usedCoreNum_ != 0 && "block dim can not be zero!");
        if (blockIdx_ >= usedCoreNum_) {
            return;
        }

        perCoreElements_ = tilingData_->perCoreElements;
        if (blockIdx_ < usedCoreNum_ - 1) {
            curCoreElements_ = tilingData_->perCoreElements;
            coreLoopsNum_ = tilingData_->perCoreLoops;
            perCorePerLoopElements_ = tilingData_->perCorePerLoopElements;
            perCoreLastLoopElements_ = tilingData_->perCoreLastLoopElements;
        } else if (blockIdx_ == usedCoreNum_ - 1) {
            curCoreElements_ = tilingData_->lastCoreElements;
            coreLoopsNum_ = tilingData_->lastCoreLoops;
            perCorePerLoopElements_ = tilingData_->lastCorePerLoopElements;
            perCoreLastLoopElements_ = tilingData_->lastCoreLastLoopElements;
        }

        meanGm_.SetGlobalBuffer((__gm__ T_MEAN*)mean + this->perCoreElements_ * blockIdx_, this->curCoreElements_);
        varianceGm_.SetGlobalBuffer((__gm__ T_MEAN*)variance + this->perCoreElements_ * blockIdx_,
                                    this->curCoreElements_);

        // init local memory: mean 与 variance 各占一个独立队列 buffer
        pipe_.InitBuffer(outQueueMean_, BUFFER_NUM, perCorePerLoopElements_ * sizeof(T_MEAN));
        pipe_.InitBuffer(outQueueVariance_, BUFFER_NUM, perCorePerLoopElements_ * sizeof(T_MEAN));
    }

    __aicore__ inline void Process()
    {
        // Process
        if (blockIdx_ >= usedCoreNum_) {
            return;
        }

        LocalTensor<T_MEAN> meanLocal = outQueueMean_.AllocTensor<T_MEAN>();
        LocalTensor<T_MEAN> varianceLocal = outQueueVariance_.AllocTensor<T_MEAN>();

        T_MEAN t_nan = AscendC::NumericLimits<T_MEAN>::QuietNaN();
        Duplicate(meanLocal, static_cast<T_MEAN>(0), perCorePerLoopElements_);
        Duplicate(varianceLocal, t_nan, perCorePerLoopElements_);

        outQueueMean_.EnQue(meanLocal);
        outQueueVariance_.EnQue(varianceLocal);
        meanLocal = outQueueMean_.DeQue<T_MEAN>();
        varianceLocal = outQueueVariance_.DeQue<T_MEAN>();

        for (uint64_t i = 0; i < coreLoopsNum_; i++) {
            uint64_t perLoopElements = (i == (coreLoopsNum_ - 1)) ? perCoreLastLoopElements_ : perCorePerLoopElements_;
            CopyOut(i, perLoopElements, meanLocal, varianceLocal);
        }
        outQueueMean_.FreeTensor(meanLocal);
        outQueueVariance_.FreeTensor(varianceLocal);
    }

private:
    __aicore__ inline void CopyOut(uint64_t process, uint64_t curLoopElements, LocalTensor<T_MEAN>& meanLocal,
                                   LocalTensor<T_MEAN>& varianceLocal)
    {
        DataCopyExtParams copyInParams;
        copyInParams.blockCount = 1;
        copyInParams.blockLen = curLoopElements * sizeof(T_MEAN);
        copyInParams.srcStride = 0;
        copyInParams.dstStride = 0;
        DataCopyPad(meanGm_[process * this->perCorePerLoopElements_], meanLocal, copyInParams);
        DataCopyPad(varianceGm_[process * this->perCorePerLoopElements_], varianceLocal, copyInParams);
    }

    // Constants
    constexpr static int64_t BUFFER_NUM = 1;

    TPipe pipe_;
    const InstanceNormReduceEmptyTilingData* tilingData_;

    // Global memory address
    GlobalTensor<T_MEAN> meanGm_;
    GlobalTensor<T_MEAN> varianceGm_;

    // TQue
    TQue<QuePosition::VECOUT, 1> outQueueMean_;
    TQue<QuePosition::VECOUT, 1> outQueueVariance_;

    // Variable
    uint64_t usedCoreNum_{0};
    uint64_t blockIdx_{0};
    uint64_t perCoreElements_{0};
    uint64_t curCoreElements_{0};
    uint64_t coreLoopsNum_{0};
    uint64_t tilesPerCore_{0};
    uint64_t perCorePerLoopElements_{0};
    uint64_t perCoreLastLoopElements_{0};
};
} // namespace InstanceNormOps
#endif // INSTANCE_NORM_REDUCE_EMPTY_H_
