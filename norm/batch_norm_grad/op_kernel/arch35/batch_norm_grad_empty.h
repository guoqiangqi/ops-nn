/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file batch_norm_grad_empty.h
 * \brief 空进空模板 kernel: dy/x 任一维为 0 且 aDim > 0(空进非空出)时, 输入数据无意义,
 *        仅向 (aDim,) 的 scale_backprop/offset_backprop 输出 duplicate 0(反向算子固定值,
 *        空批次的规约和), dx/reserve_space_4/5 为空不写; aDim == 0(空进空出)时无非空输出,
 *        不写任何数据。
 *        把 2 个一维 fp32 输出按 aDim 切多核, host 侧定每核元素数与每循环元素数,
 *        kernel Duplicate 0 一次、循环复用 buffer 搬出。
 */

#ifndef BATCH_NORM_GRAD_EMPTY_H
#define BATCH_NORM_GRAD_EMPTY_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"

namespace BatchNormGrad {
using namespace AscendC;

class BatchNormGradEmpty {
public:
    __aicore__ inline BatchNormGradEmpty() {}

    __aicore__ inline void Init(GM_ADDR scaleBackprop, GM_ADDR offsetBackprop,
                                const BatchNormGradEmptyTilingData* tilingData)
    {
        tiling_ = tilingData;
        usedCoreNum_ = tiling_->usedCoreNum;
        rowsPerLoop_ = tiling_->rowsPerLoop;
        int64_t coreIdx = GetBlockIdx();
        if (coreIdx >= usedCoreNum_) {
            return;
        }
        int64_t rowsPerCore = tiling_->rowsPerCore;
        int64_t rowsPerTailCore = tiling_->rowsPerTailCore;
        int64_t tailCoreStartIndex = tiling_->tailCoreStartIndex;
        rowsThisCore_ = (coreIdx < tailCoreStartIndex) ? rowsPerCore : rowsPerTailCore;
        rowOffset_ = coreIdx * rowsPerCore;
        // rowsPerLoop_ >= 1 由 tiling 侧保证, 此处除法安全(aDim == 0 时 rowsThisCore_ == 0, 循环数为 0)
        loopCount_ = (rowsThisCore_ + rowsPerLoop_ - 1) / rowsPerLoop_;
        tailLen_ = rowsThisCore_ - (loopCount_ - 1) * rowsPerLoop_;
        dweightGm_.SetGlobalBuffer((__gm__ float*)scaleBackprop + rowOffset_, rowsThisCore_);
        dbiasGm_.SetGlobalBuffer((__gm__ float*)offsetBackprop + rowOffset_, rowsThisCore_);
        pipe_.InitBuffer(zeroQueue_, 1, rowsPerLoop_ * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        if (GetBlockIdx() >= usedCoreNum_ || rowsThisCore_ <= 0) {
            return;
        }

        LocalTensor<float> zeroLocal = zeroQueue_.AllocTensor<float>();
        Duplicate(zeroLocal, 0.0f, static_cast<int32_t>(rowsPerLoop_));
        zeroQueue_.EnQue(zeroLocal);
        zeroLocal = zeroQueue_.DeQue<float>();

        for (int64_t i = 0; i < loopCount_; i++) {
            int64_t curLen = (i == loopCount_ - 1) ? tailLen_ : rowsPerLoop_;
            DataCopyExtParams copyParams;
            copyParams.blockCount = 1;
            copyParams.blockLen = static_cast<uint32_t>(curLen * sizeof(float));
            copyParams.srcStride = 0;
            copyParams.dstStride = 0;
            DataCopyPad(dweightGm_[i * rowsPerLoop_], zeroLocal, copyParams);
            DataCopyPad(dbiasGm_[i * rowsPerLoop_], zeroLocal, copyParams);
        }

        zeroQueue_.FreeTensor(zeroLocal);
    }

private:
    TPipe pipe_;
    const BatchNormGradEmptyTilingData* tiling_{nullptr};
    GlobalTensor<float> dweightGm_;
    GlobalTensor<float> dbiasGm_;
    TQue<QuePosition::VECOUT, 1> zeroQueue_;
    int64_t usedCoreNum_{0};
    int64_t rowsThisCore_{0};
    int64_t rowOffset_{0};
    int64_t rowsPerLoop_{0};
    int64_t loopCount_{0};
    int64_t tailLen_{0};
};
} // namespace BatchNormGrad

#endif // BATCH_NORM_GRAD_EMPTY_H
