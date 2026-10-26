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
 * \file batch_norm_v3_empty.h
 * \brief 空进空模板 kernel: x 任一维为 0 且 a > 0(空进非空出)时, 输入数据无意义,
 *        仅向 (a,) 的 running_mean_out/running_var_out/save_mean/save_rstd 输出 duplicate NaN
 *        (正向算子固定值), y 为空不写; a == 0(空进空出)时无非空输出, 不写任何数据。
 *        把 4 个一维输出按 a 切多核, host 侧定每核元素数与每循环元素数,
 *        kernel Duplicate NaN 一次、循环复用 buffer 搬出。
 */

#ifndef BATCH_NORM_V3_EMPTY_REGBASE_H
#define BATCH_NORM_V3_EMPTY_REGBASE_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"

namespace BatchNormV3Ops {
using namespace AscendC;

template <typename T_RUNNING_MEAN>
class BatchNormV3Empty {
public:
    __aicore__ inline BatchNormV3Empty(const BatchNormV3EmptyTilingData* tilingData) : tiling_(tilingData) {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR weight, GM_ADDR bias, GM_ADDR mean, GM_ADDR variance, GM_ADDR y,
                                GM_ADDR mean_out, GM_ADDR variance_out, GM_ADDR batch_mean, GM_ADDR batch_rstd)
    {
        // 空进时输入数据无意义, 仅需 4 个一维统计输出
        (void)x;
        (void)weight;
        (void)bias;
        (void)mean;
        (void)variance;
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
        loopCount_ = (rowsThisCore_ + rowsPerLoop_ - 1) / rowsPerLoop_;
        tailLen_ = rowsThisCore_ - (loopCount_ - 1) * rowsPerLoop_;
        runningMeanOutGm_.SetGlobalBuffer((__gm__ T_RUNNING_MEAN*)mean_out + rowOffset_, rowsThisCore_);
        runningVarOutGm_.SetGlobalBuffer((__gm__ T_RUNNING_MEAN*)variance_out + rowOffset_, rowsThisCore_);
        batchMeanGm_.SetGlobalBuffer((__gm__ float*)batch_mean + rowOffset_, rowsThisCore_);
        batchRstdGm_.SetGlobalBuffer((__gm__ float*)batch_rstd + rowOffset_, rowsThisCore_);
        pipe_.InitBuffer(runningNanQueue_, 1, rowsPerLoop_ * sizeof(T_RUNNING_MEAN));
        pipe_.InitBuffer(fp32NanQueue_, 1, rowsPerLoop_ * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        int64_t coreIdx = GetBlockIdx();
        if (coreIdx >= usedCoreNum_ || rowsThisCore_ <= 0) {
            return;
        }

        LocalTensor<T_RUNNING_MEAN> runningNanLocal = runningNanQueue_.AllocTensor<T_RUNNING_MEAN>();
        T_RUNNING_MEAN runningNanVal = static_cast<T_RUNNING_MEAN>(AscendC::NumericLimits<float>::QuietNaN());
        Duplicate(runningNanLocal, runningNanVal, static_cast<int32_t>(rowsPerLoop_));
        runningNanQueue_.EnQue(runningNanLocal);
        runningNanLocal = runningNanQueue_.DeQue<T_RUNNING_MEAN>();

        LocalTensor<float> fp32NanLocal = fp32NanQueue_.AllocTensor<float>();
        float nanVal = AscendC::NumericLimits<float>::QuietNaN();
        Duplicate(fp32NanLocal, nanVal, static_cast<int32_t>(rowsPerLoop_));
        fp32NanQueue_.EnQue(fp32NanLocal);
        fp32NanLocal = fp32NanQueue_.DeQue<float>();

        for (int64_t i = 0; i < loopCount_; i++) {
            int64_t curLen = (i == loopCount_ - 1) ? tailLen_ : rowsPerLoop_;
            DataCopyExtParams copyParams;
            copyParams.blockCount = 1;
            copyParams.blockLen = static_cast<uint32_t>(curLen * sizeof(T_RUNNING_MEAN));
            copyParams.srcStride = 0;
            copyParams.dstStride = 0;
            DataCopyPad(runningMeanOutGm_[i * rowsPerLoop_], runningNanLocal, copyParams);
            DataCopyPad(runningVarOutGm_[i * rowsPerLoop_], runningNanLocal, copyParams);

            copyParams.blockLen = static_cast<uint32_t>(curLen * sizeof(float));
            DataCopyPad(batchMeanGm_[i * rowsPerLoop_], fp32NanLocal, copyParams);
            DataCopyPad(batchRstdGm_[i * rowsPerLoop_], fp32NanLocal, copyParams);
        }

        runningNanQueue_.FreeTensor(runningNanLocal);
        fp32NanQueue_.FreeTensor(fp32NanLocal);
    }

private:
    TPipe pipe_;
    const BatchNormV3EmptyTilingData* tiling_;
    GlobalTensor<T_RUNNING_MEAN> runningMeanOutGm_;
    GlobalTensor<T_RUNNING_MEAN> runningVarOutGm_;
    GlobalTensor<float> batchMeanGm_;
    GlobalTensor<float> batchRstdGm_;
    TQue<QuePosition::VECOUT, 1> runningNanQueue_;
    TQue<QuePosition::VECOUT, 1> fp32NanQueue_;
    int64_t usedCoreNum_{0};
    int64_t rowsThisCore_{0};
    int64_t rowOffset_{0};
    int64_t rowsPerLoop_{0};
    int64_t loopCount_{0};
    int64_t tailLen_{0};
};
} // namespace BatchNormV3Ops

#endif // BATCH_NORM_V3_EMPTY_REGBASE_H
