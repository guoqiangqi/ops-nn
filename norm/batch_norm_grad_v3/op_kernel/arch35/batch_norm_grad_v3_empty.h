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
 * \file batch_norm_grad_v3_empty.h
 * \brief 空进空模板 kernel: dy/x 任一维为 0 且 aDim > 0(空进非空出)时, 输入数据无意义,
 *        仅向 (aDim,) 的 dweight/dbias 输出 duplicate 0(反向算子固定值, 空批次的规约和), dx 为空不写;
 *        aDim == 0(空进空出)时无非空输出, 不写任何数据。
 *        把 2 个一维输出按 aDim 切多核, host 侧定每核元素数与每循环元素数,
 *        kernel Duplicate 0 一次、循环复用 buffer 搬出。
 */

#ifndef BATCH_NORM_GRAD_V3_EMPTY_REGBASE_H
#define BATCH_NORM_GRAD_V3_EMPTY_REGBASE_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"

namespace BatchNormGradV3 {
using namespace AscendC;

template <typename T_WEIGHT>
class BatchNormGradV3Empty {
public:
    __aicore__ inline BatchNormGradV3Empty() {}

    __aicore__ inline void Init(GM_ADDR dy, GM_ADDR x, GM_ADDR save_mean, GM_ADDR save_rstd, GM_ADDR weight,
                                GM_ADDR dx, GM_ADDR dweight, GM_ADDR dbias, GM_ADDR workspace,
                                const BatchNormGradV3EmptyTilingData* tilingData)
    {
        (void)dy;
        (void)x;
        (void)save_mean;
        (void)save_rstd;
        (void)weight;
        (void)dx;
        (void)workspace;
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
        loopCount_ = (rowsThisCore_ + rowsPerLoop_ - 1) / rowsPerLoop_;
        tailLen_ = rowsThisCore_ - (loopCount_ - 1) * rowsPerLoop_;
        dweightGm_.SetGlobalBuffer((__gm__ T_WEIGHT*)dweight + rowOffset_, rowsThisCore_);
        dbiasGm_.SetGlobalBuffer((__gm__ T_WEIGHT*)dbias + rowOffset_, rowsThisCore_);
        pipe_.InitBuffer(zeroQueue_, 1, rowsPerLoop_ * sizeof(T_WEIGHT));
    }

    __aicore__ inline void Process()
    {
        int64_t coreIdx = GetBlockIdx();
        if (coreIdx >= usedCoreNum_ || rowsThisCore_ <= 0) {
            return;
        }

        LocalTensor<T_WEIGHT> zeroLocal = zeroQueue_.AllocTensor<T_WEIGHT>();
        T_WEIGHT zeroVal = static_cast<T_WEIGHT>(0);
        Duplicate(zeroLocal, zeroVal, static_cast<int32_t>(rowsPerLoop_));
        zeroQueue_.EnQue(zeroLocal);
        zeroLocal = zeroQueue_.DeQue<T_WEIGHT>();

        for (int64_t i = 0; i < loopCount_; i++) {
            int64_t curLen = (i == loopCount_ - 1) ? tailLen_ : rowsPerLoop_;
            DataCopyExtParams copyParams;
            copyParams.blockCount = 1;
            copyParams.blockLen = static_cast<uint32_t>(curLen * sizeof(T_WEIGHT));
            copyParams.srcStride = 0;
            copyParams.dstStride = 0;
            DataCopyPad(dweightGm_[i * rowsPerLoop_], zeroLocal, copyParams);
            DataCopyPad(dbiasGm_[i * rowsPerLoop_], zeroLocal, copyParams);
        }

        zeroQueue_.FreeTensor(zeroLocal);
    }

private:
    TPipe pipe_;
    const BatchNormGradV3EmptyTilingData* tiling_{nullptr};
    GlobalTensor<T_WEIGHT> dweightGm_;
    GlobalTensor<T_WEIGHT> dbiasGm_;
    TQue<QuePosition::VECOUT, 1> zeroQueue_;
    int64_t usedCoreNum_{0};
    int64_t rowsThisCore_{0};
    int64_t rowOffset_{0};
    int64_t rowsPerLoop_{0};
    int64_t loopCount_{0};
    int64_t tailLen_{0};
};
} // namespace BatchNormGradV3

#endif // BATCH_NORM_GRAD_V3_EMPTY_REGBASE_H
