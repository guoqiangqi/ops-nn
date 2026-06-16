/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file sync_batch_norm_gather_stats_kernel.h
 * \brief 310P/m200(__CCE_AICORE__ == 200) 标量实现：AICORE 200 不支持 DataCopyPad GM->UB，
 *        全程用 GetValue/SetValue + fp32 标量公式，按 C 分核。仅在 apt 入口的 AICORE 200
 *        分支被 include；910B 向量实现见 op_kernel 顶层。
 */

#include "kernel_operator.h"
#include "../common/sync_batch_norm_gather_stats_common.h"

using namespace AscendC;

namespace SyncBatchNormGatherStats {
constexpr uint64_t SCALAR_COUNT_N_MAX = 32;
constexpr uint64_t SCALAR_C_CHUNK = 8;

template <typename T, typename CountT>
class SyncBatchNormGatherStatsScalar {
public:
    __aicore__ inline SyncBatchNormGatherStatsScalar(TPipe* pipeIn)
    {
        (void)pipeIn;
    }

    __aicore__ inline void InitGm(GM_ADDR totalSumAddr, GM_ADDR totalSquareSumAddr, GM_ADDR sampleCountAddr,
        GM_ADDR runningMeanAddr, GM_ADDR runningVarAddr, GM_ADDR batchMeanAddr, GM_ADDR batchInvstdAddr,
        GM_ADDR runningMeanUpdateAddr, GM_ADDR runningVarUpdateAddr)
    {
        totalSumGm.SetGlobalBuffer((__gm__ T*)totalSumAddr);
        totalSquareSumGm.SetGlobalBuffer((__gm__ T*)totalSquareSumAddr);
        sampleCountGm.SetGlobalBuffer((__gm__ CountT*)sampleCountAddr);
        runningMeanGm.SetGlobalBuffer((__gm__ T*)runningMeanAddr);
        runningVarGm.SetGlobalBuffer((__gm__ T*)runningVarAddr);
        batchMeanGm.SetGlobalBuffer((__gm__ T*)batchMeanAddr);
        batchInvstdGm.SetGlobalBuffer((__gm__ T*)batchInvstdAddr);
        runningMeanUpdateGm.SetGlobalBuffer((__gm__ T*)runningMeanUpdateAddr);
        runningVarUpdateGm.SetGlobalBuffer((__gm__ T*)runningVarUpdateAddr);
    }

    __aicore__ inline void InitFull(const SyncBatchNormGatherStatsTilingData* tilingData)
    {
        blockDim = tilingData->blockDim;
        nTotal = tilingData->nLen;
        cLen = tilingData->cLen;
        cFactor = tilingData->ubFormer;
        nFactor = tilingData->nLen;
        momentum = tilingData->momentum;
        eps = tilingData->eps;

        const uint64_t blockIdx = GetBlockIdx();
        cBase = tilingData->blockFormer * tilingData->ubFormer * blockIdx;
        if (blockIdx == blockDim - 1) {
            cLoop = tilingData->blockTail;
            cTail = tilingData->ubTail;
        } else {
            cLoop = tilingData->blockFormer;
            cTail = tilingData->ubFormer;
        }
    }

    __aicore__ inline void InitNotFull(const SyncBatchNormGatherStatsNNotFullLoadTilingData* tilingData)
    {
        blockDim = static_cast<uint64_t>(tilingData->blockDim);
        cLen = static_cast<uint64_t>(tilingData->cLen);
        cFactor = static_cast<uint64_t>(tilingData->cFactor);
        nFactor = static_cast<uint64_t>(tilingData->nFactor);
        nTotal = (static_cast<uint64_t>(tilingData->nLoop) +
                     static_cast<uint64_t>(tilingData->nMainFoldCount)) *
                     nFactor +
                 static_cast<uint64_t>(tilingData->nTail);
        momentum = tilingData->momentum;
        eps = tilingData->eps;

        const uint64_t blockIdx = GetBlockIdx();
        cBase = ((static_cast<uint64_t>(tilingData->cLoopMainBlock) - 1) * cFactor +
                    static_cast<uint64_t>(tilingData->cTileMainBlock)) *
                blockIdx;
        if (blockIdx == blockDim - 1) {
            cLoop = static_cast<uint64_t>(tilingData->cLoopTailBlock);
            cTail = static_cast<uint64_t>(tilingData->cTailTailBlock);
        } else {
            cLoop = static_cast<uint64_t>(tilingData->cLoopMainBlock);
            cTail = static_cast<uint64_t>(tilingData->cTileMainBlock);
        }
    }

    __aicore__ inline void Process()
    {
        if (GetBlockIdx() >= blockDim || nTotal == 0 || cLen == 0 || cLoop == 0) {
            return;
        }
        ProcessScalarGeneric();
    }

private:
    __aicore__ inline void ProcessScalarGeneric()
    {
        float countAll = 0.0f;
        for (uint64_t i = 0; i < nTotal; ++i) {
            countAll += static_cast<float>(sampleCountGm.GetValue(i));
        }
        const float reciprocalCount = 1.0f / countAll;
        const float oneSubMomentum = 1.0f - momentum;
        const float unbiasedMomentum = countAll / (countAll - 1.0f) * momentum;
        uint64_t cCount = (cLoop - 1) * cFactor + cTail;
        if (cBase + cCount > cLen) {
            cCount = cLen - cBase;
        }
        if (nTotal < SCALAR_COUNT_N_MAX) {
            constexpr uint64_t elementsPerCacheLine = 32 / sizeof(T);
            for (uint64_t i = 0; i < cCount; ++i) {
                const uint64_t c = cBase + i;
                float sum = 0.0f;
                float squareSum = 0.0f;
                for (uint64_t n = 0; n < nTotal; ++n) {
                    sum += static_cast<float>(totalSumGm.GetValue(n * cLen + c));
                    squareSum += static_cast<float>(totalSquareSumGm.GetValue(n * cLen + c));
                }
                const float bMean = sum * reciprocalCount;
                const float bVar = squareSum * reciprocalCount - bMean * bMean;
                const float bInvstd = 1.0f / sqrt(bVar + eps);
                const float rMean = static_cast<float>(runningMeanGm.GetValue(c)) * oneSubMomentum + momentum * bMean;
                const float rVar =
                    static_cast<float>(runningVarGm.GetValue(c)) * oneSubMomentum + unbiasedMomentum * bVar;
                batchMeanGm.SetValue(c, static_cast<T>(bMean));
                batchInvstdGm.SetValue(c, static_cast<T>(bInvstd));
                runningMeanUpdateGm.SetValue(c, static_cast<T>(rMean));
                runningVarUpdateGm.SetValue(c, static_cast<T>(rVar));
                if ((i + 1) % elementsPerCacheLine == 0) {
                    FlushOutputs();
                }
            }
            FlushOutputs();
            return;
        }

        for (uint64_t cOffset = 0; cOffset < cCount; cOffset += SCALAR_C_CHUNK) {
            const uint64_t currentC = Min(SCALAR_C_CHUNK, cCount - cOffset);
            float sum[SCALAR_C_CHUNK] = {0.0f};
            float squareSum[SCALAR_C_CHUNK] = {0.0f};

            for (uint64_t n = 0; n < nTotal; ++n) {
                const uint64_t gmBase = n * cLen + cBase + cOffset;
                for (uint64_t j = 0; j < currentC; ++j) {
                    sum[j] += static_cast<float>(totalSumGm.GetValue(gmBase + j));
                    squareSum[j] += static_cast<float>(totalSquareSumGm.GetValue(gmBase + j));
                }
            }

            for (uint64_t j = 0; j < currentC; ++j) {
                const uint64_t c = cBase + cOffset + j;
                const float bMean = sum[j] * reciprocalCount;
                const float bVar = squareSum[j] * reciprocalCount - bMean * bMean;
                const float bInvstd = 1.0f / sqrt(bVar + eps);
                const float rMean = static_cast<float>(runningMeanGm.GetValue(c)) * oneSubMomentum + momentum * bMean;
                const float rVar =
                    static_cast<float>(runningVarGm.GetValue(c)) * oneSubMomentum + unbiasedMomentum * bVar;
                batchMeanGm.SetValue(c, static_cast<T>(bMean));
                batchInvstdGm.SetValue(c, static_cast<T>(bInvstd));
                runningMeanUpdateGm.SetValue(c, static_cast<T>(rMean));
                runningVarUpdateGm.SetValue(c, static_cast<T>(rVar));
            }
        }
        FlushOutputs();
    }

    // 310P/m200 scalar writes go through GM cache. Flush all four outputs after
    // scalar SetValue writes become visible, otherwise dirty output cache lines
    // can be left behind on 310P tail-channel cases.
    __aicore__ inline void FlushOutputs()
    {
        PipeBarrier<PIPE_ALL>();
        DataCacheCleanAndInvalid<T, CacheLine::ENTIRE_DATA_CACHE>(batchMeanGm);
        DataCacheCleanAndInvalid<T, CacheLine::ENTIRE_DATA_CACHE>(batchInvstdGm);
        DataCacheCleanAndInvalid<T, CacheLine::ENTIRE_DATA_CACHE>(runningMeanUpdateGm);
        DataCacheCleanAndInvalid<T, CacheLine::ENTIRE_DATA_CACHE>(runningVarUpdateGm);
    }

    __aicore__ inline uint64_t Min(uint64_t a, uint64_t b) const
    {
        return a < b ? a : b;
    }

private:
    GlobalTensor<T> totalSumGm;
    GlobalTensor<T> totalSquareSumGm;
    GlobalTensor<CountT> sampleCountGm;
    GlobalTensor<T> runningMeanGm;
    GlobalTensor<T> runningVarGm;
    GlobalTensor<T> batchMeanGm;
    GlobalTensor<T> batchInvstdGm;
    GlobalTensor<T> runningMeanUpdateGm;
    GlobalTensor<T> runningVarUpdateGm;

    uint64_t blockDim = 0;
    uint64_t nTotal = 0;
    uint64_t nFactor = 0;
    uint64_t cLen = 0;
    uint64_t cFactor = 0;
    uint64_t cBase = 0;
    uint64_t cLoop = 0;
    uint64_t cTail = 0;
    float momentum = 0.0f;
    float eps = 0.0f;
};
} // namespace SyncBatchNormGatherStats

using namespace SyncBatchNormGatherStats;

extern "C" __global__ __aicore__ void sync_batch_norm_gather_stats(GM_ADDR total_sum, GM_ADDR total_square_sum,
    GM_ADDR sample_count, GM_ADDR running_mean, GM_ADDR running_var, GM_ADDR batch_mean, GM_ADDR batch_invstd,
    GM_ADDR running_mean_update, GM_ADDR running_var_update, GM_ADDR workspace, GM_ADDR tiling)
{
    TPipe pipe;
    SyncBatchNormGatherStatsScalar<DTYPE_TOTAL_SUM, DTYPE_SAMPLE_COUNT> op(&pipe);
    op.InitGm(total_sum, total_square_sum, sample_count, running_mean, running_var, batch_mean, batch_invstd,
        running_mean_update, running_var_update);

    if (TILING_KEY_IS(SYNC_BATCH_NORM_GATHER_STATS_N_FULL_LOAD)) {
        GET_TILING_DATA_WITH_STRUCT(SyncBatchNormGatherStatsTilingData, tilingData, tiling);
        op.InitFull(&tilingData);
        op.Process();
    } else if (TILING_KEY_IS(SYNC_BATCH_NORM_GATHER_STATS_N_NOT_FULL_LOAD)) {
        GET_TILING_DATA_WITH_STRUCT(SyncBatchNormGatherStatsNNotFullLoadTilingData, tilingData, tiling);
        op.InitNotFull(&tilingData);
        op.Process();
    }
}
