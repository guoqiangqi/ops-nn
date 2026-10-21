/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 */

#ifndef UNION_SPARSE_META_SIMT_H
#define UNION_SPARSE_META_SIMT_H

#include "kernel_operator.h"
#include "simt_api/asc_simt.h"
#include "../union_sparse_meta_tiling_data.h"

namespace UnionSparseMetaNs {
using namespace AscendC;

constexpr int32_t kThreadNum = 512;
constexpr int64_t kOutputRank = 3;

__simt_callee__ __aicore__ inline int32_t PopCount(uint32_t value)
{
    int32_t count = 0;
    while (value != 0U) {
        value &= value - 1U;
        ++count;
    }
    return count;
}

__simt_callee__ __aicore__ inline int32_t LowestBit(uint32_t value)
{
    int32_t bit = 0;
    while ((value & 1U) == 0U) {
        value >>= 1U;
        ++bit;
    }
    return bit;
}

__simt_vf__ __aicore__ LAUNCH_BOUND(kThreadNum) inline void UnionSparseMetaGroup(
    __gm__ int32_t* sparseIdx, __gm__ int32_t* sparseCount, __gm__ int32_t* cuSqlenQ,
    __gm__ int32_t* cuSqlenKv, __gm__ uint32_t* bitset, __gm__ int32_t* unionIdx,
    __gm__ int32_t* unionCount, __gm__ int32_t* exactMask, int64_t workId, int64_t numGroups,
    int64_t batchSize, int64_t totalQ, int64_t topK, int64_t maxLogicalBlocks, int64_t bitsetWords,
    int64_t unionCapacity, int64_t unionSize, int64_t blockY)
{
    const int64_t head = workId / numGroups;
    const int64_t globalGroup = workId - head * numGroups;
    int64_t remaining = globalGroup;
    int64_t request = 0;
    int64_t qStart = 0;
    int64_t qLen = 0;
    int64_t localGroup = 0;
    for (int64_t batch = 0; batch < batchSize; ++batch) {
        qStart = static_cast<int64_t>(cuSqlenQ[batch]);
        qLen = static_cast<int64_t>(cuSqlenQ[batch + 1]) - qStart;
        const int64_t groups = (qLen + unionSize - 1) / unionSize;
        if (remaining < groups) {
            request = batch;
            localGroup = remaining;
            break;
        }
        remaining -= groups;
    }
    const int64_t kvLen = static_cast<int64_t>(cuSqlenKv[request + 1]) - static_cast<int64_t>(cuSqlenKv[request]);
    const int64_t qLocalStart = localGroup * unionSize;
    const int64_t rows = (qLen - qLocalStart) < unionSize ? (qLen - qLocalStart) : unionSize;
    const int64_t groupLinear = head * numGroups + globalGroup;
    const int64_t unionBase = groupLinear * unionCapacity;
    const int64_t maskBase = groupLinear * unionCapacity * blockY;

    for (int64_t i = threadIdx.x; i < bitsetWords; i += blockDim.x) {
        bitset[i] = 0U;
    }
    for (int64_t i = threadIdx.x; i < unionCapacity; i += blockDim.x) {
        unionIdx[unionBase + i] = -1;
    }
    for (int64_t i = threadIdx.x; i < unionCapacity * blockY; i += blockDim.x) {
        exactMask[maskBase + i] = 0;
    }
    if (threadIdx.x == 0) {
        unionCount[groupLinear] = 0;
    }
    asc_syncthreads();

    const int64_t entries = rows * topK;
    for (int64_t entry = threadIdx.x; entry < entries; entry += blockDim.x) {
        const int64_t qSlot = entry / topK;
        const int64_t slot = entry - qSlot * topK;
        const int64_t qPos = qStart + qLocalStart + qSlot;
        const int32_t count = sparseCount[head * totalQ + qPos];
        const int32_t block = sparseIdx[(head * totalQ + qPos) * topK + slot];
        if (slot < static_cast<int64_t>(count) && block >= 0 && block < maxLogicalBlocks) {
            const uint32_t bit = static_cast<uint32_t>(block) & 31U;
            const int64_t word = static_cast<int64_t>(block) >> 5;
            asc_atomic_or(bitset + word, 1U << bit);
        }
    }
    asc_syncthreads();

    if (threadIdx.x == 0) {
        int64_t outRank = 0;
        for (int64_t wordIdx = 0; wordIdx < bitsetWords; ++wordIdx) {
            uint32_t word = bitset[wordIdx];
            while (word != 0U && outRank < unionCapacity) {
                const int64_t bit = LowestBit(word);
                const int64_t block = wordIdx * 32 + bit;
                if (block < maxLogicalBlocks) {
                    unionIdx[unionBase + outRank] = static_cast<int32_t>(block);
                    ++outRank;
                }
                word &= word - 1U;
            }
        }
        unionCount[groupLinear] = static_cast<int32_t>(outRank);
    }
    asc_syncthreads();

    for (int64_t entry = threadIdx.x; entry < entries; entry += blockDim.x) {
        const int64_t qSlot = entry / topK;
        const int64_t slot = entry - qSlot * topK;
        const int64_t qPos = qStart + qLocalStart + qSlot;
        const int32_t count = sparseCount[head * totalQ + qPos];
        const int32_t block = sparseIdx[(head * totalQ + qPos) * topK + slot];
        if (slot >= static_cast<int64_t>(count) || block < 0 || block >= maxLogicalBlocks) {
            continue;
        }
        int64_t rank = 0;
        const int64_t blockWord = static_cast<int64_t>(block) >> 5;
        for (int64_t wordIdx = 0; wordIdx < blockWord; ++wordIdx) {
            rank += PopCount(bitset[wordIdx]);
        }
        const int64_t bit = static_cast<int64_t>(block) & 31;
        const uint32_t lowerMask = bit == 0 ? 0U : ((1U << bit) - 1U);
        rank += PopCount(bitset[blockWord] & lowerMask);
        if (rank >= unionCapacity) {
            continue;
        }
        const uint32_t queryBit = 1U << static_cast<uint32_t>(qSlot);
        const int64_t causalLimit = kvLen - qLen + qLocalStart + qSlot;
        for (int64_t lane = 0; lane < blockY; ++lane) {
            const int64_t kvPos = static_cast<int64_t>(block) * blockY + lane;
            if (kvPos < kvLen && kvPos <= causalLimit) {
                asc_atomic_or(reinterpret_cast<__gm__ uint32_t*>(exactMask + maskBase + rank * blockY + lane),
                              queryBit);
            }
        }
    }
    asc_syncthreads();
}

class UnionSparseMeta {
public:
    __aicore__ inline void Init(GM_ADDR sparseIdx, GM_ADDR sparseCount, GM_ADDR cuSqlenQ, GM_ADDR cuSqlenKv,
                                GM_ADDR unionIdx, GM_ADDR unionCount, GM_ADDR exactMask, GM_ADDR workspace,
                                const UnionSparseMetaTilingData& tiling)
    {
        sparseIdx_ = reinterpret_cast<__gm__ int32_t*>(sparseIdx);
        sparseCount_ = reinterpret_cast<__gm__ int32_t*>(sparseCount);
        cuSqlenQ_ = reinterpret_cast<__gm__ int32_t*>(cuSqlenQ);
        cuSqlenKv_ = reinterpret_cast<__gm__ int32_t*>(cuSqlenKv);
        unionIdx_ = reinterpret_cast<__gm__ int32_t*>(unionIdx);
        unionCount_ = reinterpret_cast<__gm__ int32_t*>(unionCount);
        exactMask_ = reinterpret_cast<__gm__ int32_t*>(exactMask);
        userWorkspace_ = reinterpret_cast<__gm__ uint32_t*>(GetUserWorkspace(workspace));
        tiling_ = &tiling;
    }

    __aicore__ inline void Process()
    {
        const int64_t core = GetBlockIdx();
        if (core >= tiling_->usedCoreNum || tiling_->numGroups == 0) {
            return;
        }
        const int64_t extra = core < tiling_->workTail ? 1 : 0;
        const int64_t start = core * tiling_->workPerCore + (core < tiling_->workTail ? core : tiling_->workTail);
        const int64_t count = tiling_->workPerCore + extra;
        auto* bitset = userWorkspace_ + core * tiling_->bitsetWords;
        for (int64_t i = 0; i < count; ++i) {
            const int64_t workId = start + i;
            asc_vf_call<UnionSparseMetaGroup>(
                dim3(kThreadNum), sparseIdx_, sparseCount_, cuSqlenQ_, cuSqlenKv_, bitset, unionIdx_, unionCount_,
                exactMask_, workId, tiling_->numGroups, tiling_->batchSize, tiling_->totalQ, tiling_->topK,
                tiling_->maxLogicalBlocks, tiling_->bitsetWords, tiling_->unionCapacity, tiling_->unionSize,
                tiling_->blockY);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    __gm__ int32_t* sparseIdx_ = nullptr;
    __gm__ int32_t* sparseCount_ = nullptr;
    __gm__ int32_t* cuSqlenQ_ = nullptr;
    __gm__ int32_t* cuSqlenKv_ = nullptr;
    __gm__ int32_t* unionIdx_ = nullptr;
    __gm__ int32_t* unionCount_ = nullptr;
    __gm__ int32_t* exactMask_ = nullptr;
    __gm__ uint32_t* userWorkspace_ = nullptr;
    const UnionSparseMetaTilingData* tiling_ = nullptr;
};
} // namespace UnionSparseMetaNs

#endif
