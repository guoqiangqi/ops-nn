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
 * \file sync_batch_norm_gather_stats_n_empty.h
 * \brief 空进(N==0)非空出兜底 kernel：total_sum/total_square_sum/sample_count 为空、
 *        4 个 (C,) 输出非空时，输入无意义，非空输出统一 duplicate 固定值 NaN(正向算子)。
 *        把 4 个输出当一维 C 个 T 处理，host 多核切分+定每循环元素数，
 *        kernel Duplicate NaN 一次、循环复用 buffer 搬出。
 */

#ifndef SYNC_BATCH_NORM_GATHER_STATS_N_EMPTY_H
#define SYNC_BATCH_NORM_GATHER_STATS_N_EMPTY_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"

namespace SyncBatchNormGatherStats {
using namespace AscendC;

template <typename T>
class SyncBatchNormGatherStatsNEmpty {
public:
    __aicore__ inline SyncBatchNormGatherStatsNEmpty(const SyncBatchNormGatherStatsNEmptyTilingData* tilingData,
                                                     TPipe* pipeIn)
    {
        this->pipe = pipeIn;
        this->usedCoreNum = tilingData->usedCoreNum;
        this->cPerCore = tilingData->cPerCore;
        this->cPerTailCore = tilingData->cPerTailCore;
        this->tailCoreStartIndex = tilingData->tailCoreStartIndex;
        this->cPerLoop = tilingData->cPerLoop;
    }

    __aicore__ inline void Init(GM_ADDR batch_mean, GM_ADDR batch_invstd, GM_ADDR running_mean_update,
                                GM_ADDR running_var_update)
    {
        int64_t coreIdx = GetBlockIdx();
        if (coreIdx >= usedCoreNum) {
            return;
        }
        this->cThisCore = (coreIdx < tailCoreStartIndex) ? cPerCore : cPerTailCore;
        this->cOffset = coreIdx * cPerCore;
        this->loopCount = (cThisCore + cPerLoop - 1) / cPerLoop;
        this->tailLen = cThisCore - (loopCount - 1) * cPerLoop;
        batchMeanGm.SetGlobalBuffer((__gm__ T*)batch_mean + cOffset, cThisCore);
        batchInvstdGm.SetGlobalBuffer((__gm__ T*)batch_invstd + cOffset, cThisCore);
        runningMeanOutGm.SetGlobalBuffer((__gm__ T*)running_mean_update + cOffset, cThisCore);
        runningVarOutGm.SetGlobalBuffer((__gm__ T*)running_var_update + cOffset, cThisCore);
        pipe->InitBuffer(outNanQueue, 1, cPerLoop * sizeof(T));
    }

    __aicore__ inline void Process()
    {
        int64_t coreIdx = GetBlockIdx();
        if (coreIdx >= usedCoreNum || cThisCore <= 0) {
            return;
        }

        LocalTensor<T> nanLocal = outNanQueue.AllocTensor<T>();
        T nanVal = AscendC::NumericLimits<T>::QuietNaN();
        Duplicate(nanLocal, nanVal, static_cast<int32_t>(cPerLoop));
        outNanQueue.EnQue(nanLocal);
        nanLocal = outNanQueue.DeQue<T>();

        for (int64_t i = 0; i < loopCount; i++) {
            int64_t curLen = (i == loopCount - 1) ? tailLen : cPerLoop;
            DataCopyExtParams copyParams;
            copyParams.blockCount = 1;
            copyParams.blockLen = static_cast<uint32_t>(curLen * sizeof(T));
            copyParams.srcStride = 0;
            copyParams.dstStride = 0;
            DataCopyPad(batchMeanGm[i * cPerLoop], nanLocal, copyParams);
            DataCopyPad(batchInvstdGm[i * cPerLoop], nanLocal, copyParams);
            DataCopyPad(runningMeanOutGm[i * cPerLoop], nanLocal, copyParams);
            DataCopyPad(runningVarOutGm[i * cPerLoop], nanLocal, copyParams);
        }

        outNanQueue.FreeTensor(nanLocal);
    }

private:
    TPipe* pipe;
    GlobalTensor<T> batchMeanGm;
    GlobalTensor<T> batchInvstdGm;
    GlobalTensor<T> runningMeanOutGm;
    GlobalTensor<T> runningVarOutGm;
    TQue<QuePosition::VECOUT, 1> outNanQueue;

    int64_t usedCoreNum = 0;
    int64_t cPerCore = 0;
    int64_t cPerTailCore = 0;
    int64_t tailCoreStartIndex = 0;
    int64_t cPerLoop = 0;
    int64_t cThisCore = 0;
    int64_t cOffset = 0;
    int64_t loopCount = 0;
    int64_t tailLen = 0;
};
} // namespace SyncBatchNormGatherStats

#endif // SYNC_BATCH_NORM_GATHER_STATS_N_EMPTY_H
