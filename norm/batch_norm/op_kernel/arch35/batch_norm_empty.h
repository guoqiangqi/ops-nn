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
 * \file batch_norm_empty.h
 * \brief 空进空模板 kernel: x 任一维为 0 且 a_ > 0(空进非空出)时, 输入数据无意义,
 *        仅向 (a_,) 的 batch_mean/batch_variance/reserve_space_1/reserve_space_2 输出 duplicate NaN
 *        (正向算子固定值), y 为空不写; reserve_space_3 为 TF 兼容占位输出({1}), 与其它 kernel
 *        保持一致不写; a_ == 0(空进空出)时无非空输出, 不写任何数据。
 *        把 4 个一维 fp32 输出按 a_ 切多核, host 侧定每核元素数与每循环元素数,
 *        kernel Duplicate NaN 一次、循环复用 buffer 搬出。
 */

#ifndef BATCH_NORM_EMPTY_H
#define BATCH_NORM_EMPTY_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"

namespace BatchNormOps {
using namespace AscendC;

class BatchNormEmpty {
public:
    __aicore__ inline BatchNormEmpty(TPipe* pipe, const BatchNormEmptyTilingData* tilingData)
        : pipe_(pipe), tiling_(tilingData)
    {}

    __aicore__ inline void Init(GM_ADDR y, GM_ADDR batchMean, GM_ADDR batchVariance, GM_ADDR reserveSpace1,
                                GM_ADDR reserveSpace2)
    {
        // 空进时输入与空输出无意义, 仅需 4 个一维统计输出
        (void)y;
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
        // rowsPerLoop_ >= 1 由 tiling 侧保证, 此处除法安全(a_ == 0 时 rowsThisCore_ == 0, 循环数为 0)
        loopCount_ = (rowsThisCore_ + rowsPerLoop_ - 1) / rowsPerLoop_;
        tailLen_ = rowsThisCore_ - (loopCount_ - 1) * rowsPerLoop_;
        batchMeanGm_.SetGlobalBuffer((__gm__ float*)batchMean + rowOffset_, rowsThisCore_);
        batchVarianceGm_.SetGlobalBuffer((__gm__ float*)batchVariance + rowOffset_, rowsThisCore_);
        reserveSpace1Gm_.SetGlobalBuffer((__gm__ float*)reserveSpace1 + rowOffset_, rowsThisCore_);
        reserveSpace2Gm_.SetGlobalBuffer((__gm__ float*)reserveSpace2 + rowOffset_, rowsThisCore_);
        pipe_->InitBuffer(nanQueue_, 1, rowsPerLoop_ * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        int64_t coreIdx = GetBlockIdx();
        if (coreIdx >= usedCoreNum_ || rowsThisCore_ <= 0) {
            return;
        }

        LocalTensor<float> nanLocal = nanQueue_.AllocTensor<float>();
        float nanVal = AscendC::NumericLimits<float>::QuietNaN();
        Duplicate(nanLocal, nanVal, static_cast<int32_t>(rowsPerLoop_));
        nanQueue_.EnQue(nanLocal);
        nanLocal = nanQueue_.DeQue<float>();

        for (int64_t i = 0; i < loopCount_; i++) {
            int64_t curLen = (i == loopCount_ - 1) ? tailLen_ : rowsPerLoop_;
            DataCopyExtParams copyParams;
            copyParams.blockCount = 1;
            copyParams.blockLen = static_cast<uint32_t>(curLen * sizeof(float));
            copyParams.srcStride = 0;
            copyParams.dstStride = 0;
            DataCopyPad(batchMeanGm_[i * rowsPerLoop_], nanLocal, copyParams);
            DataCopyPad(batchVarianceGm_[i * rowsPerLoop_], nanLocal, copyParams);
            DataCopyPad(reserveSpace1Gm_[i * rowsPerLoop_], nanLocal, copyParams);
            DataCopyPad(reserveSpace2Gm_[i * rowsPerLoop_], nanLocal, copyParams);
        }

        nanQueue_.FreeTensor(nanLocal);
    }

private:
    TPipe* pipe_;
    const BatchNormEmptyTilingData* tiling_;
    GlobalTensor<float> batchMeanGm_;
    GlobalTensor<float> batchVarianceGm_;
    GlobalTensor<float> reserveSpace1Gm_;
    GlobalTensor<float> reserveSpace2Gm_;
    TQue<QuePosition::VECOUT, 1> nanQueue_;
    int64_t usedCoreNum_{0};
    int64_t rowsThisCore_{0};
    int64_t rowOffset_{0};
    int64_t rowsPerLoop_{0};
    int64_t loopCount_{0};
    int64_t tailLen_{0};
};
} // namespace BatchNormOps

#endif // BATCH_NORM_EMPTY_H
