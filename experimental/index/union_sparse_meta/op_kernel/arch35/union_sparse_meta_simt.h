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
constexpr int32_t kThreadNum256 = 256;
constexpr int32_t kThreadNum1024 = 1024;
constexpr int64_t kMaxFastChunks = 8;

template <typename OffsetT>
__simt_callee__ __aicore__ inline uint32_t BuildCausalQueryMask(
    int32_t block, int32_t lane, OffsetT kvLen, OffsetT qLen, OffsetT qLocalStart, int32_t rows, int32_t blockY)
{
    const OffsetT kvPos = static_cast<OffsetT>(block) * blockY + lane;
    if (kvPos >= kvLen) {
        return 0U;
    }
    const OffsetT causalBase = kvLen - qLen + qLocalStart;
    OffsetT firstSlot = kvPos - causalBase;
    if (firstSlot < 0) {
        firstSlot = 0;
    }
    if (firstSlot >= rows) {
        return 0U;
    }
    const uint32_t rowMask =
        rows == 32 ? 0xFFFFFFFFU : ((static_cast<uint32_t>(1) << static_cast<uint32_t>(rows)) - 1U);
    return rowMask & (0xFFFFFFFFU << static_cast<uint32_t>(firstSlot));
}

template <typename OffsetT, int32_t ThreadNum, bool HasAnySeqUsed, int32_t GroupWidth, int32_t BlockY>
__simt_vf__ __aicore__ __launch_bounds__(ThreadNum) inline void UnionSparseMetaWarpMergeCore(
    __gm__ int32_t* sparseIdx, __gm__ int32_t* sparseCount, __gm__ int32_t* cuSqlenQ,
    __gm__ int32_t* cuSqlenKv, __gm__ int32_t* seqUsedQ, __gm__ int32_t* seqUsedKv, __gm__ int32_t* unionIdx,
    __gm__ int32_t* unionCount, __gm__ int32_t* exactMask, OffsetT workStart, OffsetT workCount,
    OffsetT numGroups, OffsetT batchSize, OffsetT totalQ, OffsetT topK, OffsetT maxLogicalBlocks,
    OffsetT unionCapacity, OffsetT unionSize, OffsetT /*blockY*/, bool hasSeqUsedQ, bool hasSeqUsedKv)
{
    constexpr OffsetT blockY = BlockY;
    // One lane maps to one query row. A warp is split into 1, 2, or 4
    // independent 32-, 16-, or 8-lane merge subgroups.
    constexpr int32_t kInactiveBlock = 0x7FFFFFFF;
    constexpr int32_t kGroupsPerWarp = 32 / GroupWidth;
    const OffsetT tid = static_cast<OffsetT>(threadIdx.x);
    const int32_t lane = static_cast<int32_t>(tid & 31);
    const OffsetT warp = tid >> 5;
    const int32_t subgroup = lane / GroupWidth;
    const int32_t subgroupLane = lane - subgroup * GroupWidth;
    const OffsetT subgroupId = warp * kGroupsPerWarp + static_cast<OffsetT>(subgroup);
    const OffsetT subgroupStride =
        static_cast<OffsetT>((ThreadNum / 32) * kGroupsPerWarp);
    __gm__ uint32_t* exactMaskWords = reinterpret_cast<__gm__ uint32_t*>(exactMask);

    for (OffsetT workId = workStart + subgroupId; workId < workStart + workCount;
         workId += subgroupStride) {
        const OffsetT head = workId / numGroups;
        const OffsetT globalGroup = workId - head * numGroups;
        OffsetT remaining = globalGroup;
        OffsetT request = 0;
        OffsetT qStart = 0;
        OffsetT qLen = 0;
        OffsetT localGroup = 0;
        for (OffsetT batch = 0; batch < batchSize; ++batch) {
            qStart = static_cast<OffsetT>(cuSqlenQ[batch]);
            const OffsetT qCapacity = static_cast<OffsetT>(cuSqlenQ[batch + 1]) - qStart;
            if constexpr (HasAnySeqUsed) {
                qLen = hasSeqUsedQ ? static_cast<OffsetT>(seqUsedQ[batch]) : qCapacity;
            } else {
                qLen = qCapacity;
            }
            const OffsetT groups = (qLen + unionSize - 1) / unionSize;
            if (remaining < groups) {
                request = batch;
                localGroup = remaining;
                break;
            }
            remaining -= groups;
        }

        const OffsetT kvCapacity =
            static_cast<OffsetT>(cuSqlenKv[request + 1]) - static_cast<OffsetT>(cuSqlenKv[request]);
        OffsetT kvLen = kvCapacity;
        if constexpr (HasAnySeqUsed) {
            if (hasSeqUsedKv) {
                kvLen = static_cast<OffsetT>(seqUsedKv[request]);
            }
        }
        const OffsetT requestLogicalBlocks = (kvLen + blockY - 1) / blockY;
        const OffsetT effectiveLogicalBlocks =
            requestLogicalBlocks < maxLogicalBlocks ? requestLogicalBlocks : maxLogicalBlocks;
        const OffsetT qLocalStart = localGroup * unionSize;
        const OffsetT remainingRows = qLen - qLocalStart;
        const int32_t rows = static_cast<int32_t>(remainingRows < unionSize ? remainingRows : unionSize);
        const OffsetT groupLinear = head * numGroups + globalGroup;
        const OffsetT unionBase = groupLinear * unionCapacity;
        const OffsetT maskBase = unionBase * blockY;
        const OffsetT rowLinear = head * totalQ + qStart + qLocalStart + subgroupLane;
        const OffsetT rowSparseBase = rowLinear * topK;
        const bool activeLane = subgroupLane < rows;
        int32_t count = 0;
        OffsetT slot = 0;
        if (activeLane) {
            count = sparseCount[rowLinear];
        }

        int32_t current = kInactiveBlock;
        OffsetT rank = 0;
        while (true) {
            int32_t next = kInactiveBlock;
            if (activeLane) {
                while (slot < static_cast<OffsetT>(count)) {
                    const int32_t value = sparseIdx[rowSparseBase + slot];
                    if (value >= 0 && static_cast<OffsetT>(value) < effectiveLogicalBlocks) {
                        next = value;
                        break;
                    }
                    ++slot;
                }
            }
            current = next;

            int32_t block = current;
            int32_t other = asc_shfl_xor(block, 1, GroupWidth);
            block = other < block ? other : block;
            other = asc_shfl_xor(block, 2, GroupWidth);
            block = other < block ? other : block;
            other = asc_shfl_xor(block, 4, GroupWidth);
            block = other < block ? other : block;
            if constexpr (GroupWidth >= 16) {
                other = asc_shfl_xor(block, 8, GroupWidth);
                block = other < block ? other : block;
            }
            if constexpr (GroupWidth == 32) {
                other = asc_shfl_xor(block, 16, GroupWidth);
                block = other < block ? other : block;
            }
            if (block == kInactiveBlock) {
                break;
            }
            const uint32_t warpBallot = asc_ballot(current == block);
            uint32_t blockMask = 0U;
            if constexpr (GroupWidth == 32) {
                blockMask = warpBallot;
            } else {
                blockMask =
                    (warpBallot >> static_cast<uint32_t>(subgroup * GroupWidth)) &
                    ((static_cast<uint32_t>(1) << static_cast<uint32_t>(GroupWidth)) - 1U);
            }
            if (subgroupLane == 0) {
                unionIdx[unionBase + rank] = block;
            }
            if constexpr (BlockY == 8) {
                if (subgroupLane < BlockY) {
                    const uint32_t causalMask = BuildCausalQueryMask(
                        block, subgroupLane, kvLen, qLen, qLocalStart, rows, BlockY);
                    exactMaskWords[maskBase + rank * blockY + subgroupLane] = blockMask & causalMask;
                }
            } else if constexpr (BlockY == 16) {
                // A block-wide branch costs more than the short scalar writer here.
                for (int32_t token = subgroupLane; token < BlockY; token += GroupWidth) {
                    const uint32_t causalMask = BuildCausalQueryMask(
                        block, token, kvLen, qLen, qLocalStart, rows, BlockY);
                    exactMaskWords[maskBase + rank * blockY + token] = blockMask & causalMask;
                }
            } else {
                const OffsetT firstToken = static_cast<OffsetT>(block) * blockY;
                const OffsetT causalBase = kvLen - qLen + qLocalStart;
                const bool allAllowed = firstToken + blockY - 1 <= causalBase &&
                                        firstToken + blockY - 1 < kvLen;
                const bool allMasked = firstToken >= kvLen || firstToken >= causalBase + rows;
                if (allAllowed || allMasked) {
                    // All lanes agree: keep merge membership, expand only at writeback.
                    const uint32_t value = allAllowed ? blockMask : 0U;
                    const uint4 fill = make_uint4(value, value, value, value);
                    auto* blockOutput = reinterpret_cast<__gm__ uint4*>(
                        exactMaskWords + maskBase + rank * blockY);
                    for (int32_t vector = subgroupLane; vector < BlockY / 4; vector += GroupWidth) {
                        blockOutput[vector] = fill;
                    }
                } else {
                    for (int32_t token = subgroupLane; token < BlockY; token += GroupWidth) {
                        const uint32_t causalMask = BuildCausalQueryMask(
                            block, token, kvLen, qLen, qLocalStart, rows, BlockY);
                        exactMaskWords[maskBase + rank * blockY + token] = blockMask & causalMask;
                    }
                }
            }
            ++rank;
            if (current == block) {
                ++slot;
                while (slot < static_cast<OffsetT>(count) &&
                       sparseIdx[rowSparseBase + slot] == block) {
                    ++slot;
                }
            }
        }

        if (subgroupLane == 0) {
            unionCount[groupLinear] = static_cast<int32_t>(rank);
        }
        const OffsetT tailRanks = unionCapacity - rank;
        for (OffsetT i = subgroupLane; i < tailRanks; i += GroupWidth) {
            unionIdx[unionBase + rank + i] = -1;
        }
        const OffsetT tailMaskElements = tailRanks * blockY;
        const OffsetT activeMaskElements = rank * blockY;
        const OffsetT tailMaskVectors = tailMaskElements >> 2;
        __gm__ uint4* tailMask =
            reinterpret_cast<__gm__ uint4*>(exactMaskWords + maskBase + activeMaskElements);
        const uint4 zero = make_uint4(0U, 0U, 0U, 0U);
        for (OffsetT i = subgroupLane; i < tailMaskVectors; i += GroupWidth) {
            tailMask[i] = zero;
        }
    }
}

template <typename OffsetT, int32_t ThreadNum, bool HasAnySeqUsed>
__simt_vf__ __aicore__ __launch_bounds__(ThreadNum) inline void UnionSparseMetaFastCore(
    __gm__ int32_t* sparseIdx, __gm__ int32_t* sparseCount, __gm__ int32_t* cuSqlenQ,
    __gm__ int32_t* cuSqlenKv, __gm__ int32_t* seqUsedQ, __gm__ int32_t* seqUsedKv, __gm__ int32_t* unionIdx,
    __gm__ int32_t* unionCount, __gm__ int32_t* exactMask,
    __ubuf__ uint32_t* blockMasks, __ubuf__ int32_t* selectedBlocks, __ubuf__ int32_t* rankState,
    OffsetT workStart, OffsetT workCount, OffsetT numGroups, OffsetT batchSize, OffsetT totalQ, OffsetT topK,
    OffsetT maxLogicalBlocks, OffsetT blockMaskCapacity, OffsetT blockMaskChunks, OffsetT unionCapacity,
    OffsetT unionSize, OffsetT blockY, uint32_t topKMagic, uint32_t topKShift, bool hasSeqUsedQ,
    bool hasSeqUsedKv)
{
    const OffsetT tid = static_cast<OffsetT>(threadIdx.x);
    const OffsetT threadStride = static_cast<OffsetT>(blockDim.x);
    const int32_t blockYShift = blockY == 8 ? 3 : (blockY == 16 ? 4 : 7);
    __gm__ uint32_t* exactMaskWords = reinterpret_cast<__gm__ uint32_t*>(exactMask);

    for (OffsetT workId = workStart; workId < workStart + workCount; ++workId) {
        const OffsetT head = workId / numGroups;
        const OffsetT globalGroup = workId - head * numGroups;
        OffsetT remaining = globalGroup;
        OffsetT request = 0;
        OffsetT qStart = 0;
        OffsetT qLen = 0;
        OffsetT localGroup = 0;
        for (OffsetT batch = 0; batch < batchSize; ++batch) {
            qStart = static_cast<OffsetT>(cuSqlenQ[batch]);
            const OffsetT qCapacity = static_cast<OffsetT>(cuSqlenQ[batch + 1]) - qStart;
            if constexpr (HasAnySeqUsed) {
                qLen = hasSeqUsedQ ? static_cast<OffsetT>(seqUsedQ[batch]) : qCapacity;
            } else {
                qLen = qCapacity;
            }
            const OffsetT groups = (qLen + unionSize - 1) / unionSize;
            if (remaining < groups) {
                request = batch;
                localGroup = remaining;
                break;
            }
            remaining -= groups;
        }

        const OffsetT kvCapacity =
            static_cast<OffsetT>(cuSqlenKv[request + 1]) - static_cast<OffsetT>(cuSqlenKv[request]);
        OffsetT kvLen = kvCapacity;
        if constexpr (HasAnySeqUsed) {
            if (hasSeqUsedKv) {
                kvLen = static_cast<OffsetT>(seqUsedKv[request]);
            }
        }
        const OffsetT requestLogicalBlocks = (kvLen + blockY - 1) / blockY;
        const OffsetT effectiveLogicalBlocks =
            requestLogicalBlocks < maxLogicalBlocks ? requestLogicalBlocks : maxLogicalBlocks;
        const OffsetT qLocalStart = localGroup * unionSize;
        const OffsetT remainingRows = qLen - qLocalStart;
        const int32_t rows = static_cast<int32_t>(remainingRows < unionSize ? remainingRows : unionSize);
        const OffsetT groupLinear = head * numGroups + globalGroup;
        const OffsetT unionBase = groupLinear * unionCapacity;
        const OffsetT maskBase = unionBase * blockY;
        const OffsetT sparseHeadBase = head * totalQ;
        const OffsetT entries = static_cast<OffsetT>(rows) * topK;
        const bool oneChunk = blockMaskChunks == 1;

        for (OffsetT i = tid; i < unionCapacity; i += threadStride) {
            unionIdx[unionBase + i] = -1;
        }
        if (!oneChunk) {
            const OffsetT maskElements = unionCapacity * blockY;
            for (OffsetT i = tid; i < maskElements; i += threadStride) {
                exactMaskWords[maskBase + i] = 0U;
            }
        }
        asc_syncthreads();

        const bool wideOnePass = maxLogicalBlocks <= 1024 && blockMaskChunks > 1;
        if (wideOnePass) {
            constexpr OffsetT kHalfMaskBlocks = 512;
            const OffsetT firstHalfLength = maxLogicalBlocks < kHalfMaskBlocks ? maxLogicalBlocks : kHalfMaskBlocks;
            const OffsetT secondHalfLength = maxLogicalBlocks - firstHalfLength;
            __ubuf__ uint32_t* secondMasks = reinterpret_cast<__ubuf__ uint32_t*>(selectedBlocks);

            for (OffsetT i = tid; i < firstHalfLength; i += threadStride) {
                blockMasks[i] = 0U;
            }
            for (OffsetT i = tid; i < secondHalfLength; i += threadStride) {
                secondMasks[i] = 0U;
            }
            asc_syncthreads();

            for (OffsetT entry = tid; entry < entries; entry += threadStride) {
                OffsetT qSlot = 0;
                if constexpr (sizeof(OffsetT) == sizeof(int32_t)) {
                    qSlot = static_cast<OffsetT>(
                        Simt::UintDiv(static_cast<uint32_t>(entry), topKMagic, topKShift));
                } else {
                    qSlot = entry / topK;
                }
                const OffsetT slot = entry - qSlot * topK;
                const OffsetT qPos = qStart + qLocalStart + qSlot;
                const OffsetT rowLinear = sparseHeadBase + qPos;
                const int32_t count = sparseCount[rowLinear];
                if (slot >= static_cast<OffsetT>(count)) {
                    continue;
                }
                const int32_t block = sparseIdx[rowLinear * topK + slot];
                if (block < 0 || static_cast<OffsetT>(block) >= effectiveLogicalBlocks) {
                    continue;
                }
                const uint32_t queryBit = static_cast<uint32_t>(1) << static_cast<uint32_t>(qSlot);
                const OffsetT blockOffset = static_cast<OffsetT>(block);
                if (blockOffset < firstHalfLength) {
                    asc_atomic_or(blockMasks + blockOffset, queryBit);
                } else {
                    asc_atomic_or(secondMasks + (blockOffset - firstHalfLength), queryBit);
                }
            }
            asc_syncthreads();

            if (threadIdx.x == 0) {
                OffsetT rank = 0;
                for (OffsetT localBlock = 0; localBlock < firstHalfLength; ++localBlock) {
                    if (blockMasks[localBlock] != 0U) {
                        unionIdx[unionBase + rank] = static_cast<int32_t>(localBlock);
                        ++rank;
                    }
                }
                for (OffsetT localBlock = 0; localBlock < secondHalfLength; ++localBlock) {
                    if (secondMasks[localBlock] != 0U) {
                        unionIdx[unionBase + rank] = static_cast<int32_t>(firstHalfLength + localBlock);
                        ++rank;
                    }
                }
                rankState[0] = static_cast<int32_t>(rank);
            }
            asc_syncthreads();

            const OffsetT rankCount = static_cast<OffsetT>(rankState[0]);
            const OffsetT maskElements = unionCapacity * blockY;
            for (OffsetT i = tid; i < maskElements; i += threadStride) {
                const OffsetT rank = i >> blockYShift;
                uint32_t value = 0U;
                if (rank < rankCount) {
                    const OffsetT block = static_cast<OffsetT>(unionIdx[unionBase + rank]);
                    const int32_t lane = static_cast<int32_t>(i & (blockY - 1));
                    const uint32_t causalMask = BuildCausalQueryMask(
                        static_cast<int32_t>(block), lane, kvLen, qLen, qLocalStart, rows,
                        static_cast<int32_t>(blockY));
                    const uint32_t blockMask = block < firstHalfLength ? blockMasks[block]
                                                                      : secondMasks[block - firstHalfLength];
                    value = blockMask & causalMask;
                }
                exactMaskWords[maskBase + i] = value;
            }
            if (threadIdx.x == 0) {
                unionCount[groupLinear] = static_cast<int32_t>(rankCount);
            }
            asc_syncthreads();
            continue;
        }

        OffsetT rankBase = 0;
        for (OffsetT chunk = 0; chunk < blockMaskChunks; ++chunk) {
            const OffsetT chunkStart = chunk * blockMaskCapacity;
            const OffsetT remainingBlocks = maxLogicalBlocks - chunkStart;
            const OffsetT chunkLength = remainingBlocks < blockMaskCapacity ? remainingBlocks : blockMaskCapacity;
            const OffsetT chunkEnd = chunkStart + chunkLength;

            for (OffsetT i = tid; i < chunkLength; i += threadStride) {
                blockMasks[i] = 0U;
            }
            asc_syncthreads();

            for (OffsetT entry = tid; entry < entries; entry += threadStride) {
                OffsetT qSlot = 0;
                if constexpr (sizeof(OffsetT) == sizeof(int32_t)) {
                    qSlot = static_cast<OffsetT>(
                        Simt::UintDiv(static_cast<uint32_t>(entry), topKMagic, topKShift));
                } else {
                    qSlot = entry / topK;
                }
                const OffsetT slot = entry - qSlot * topK;
                const OffsetT qPos = qStart + qLocalStart + qSlot;
                const OffsetT rowLinear = sparseHeadBase + qPos;
                const int32_t count = sparseCount[rowLinear];
                if (slot >= static_cast<OffsetT>(count)) {
                    continue;
                }
                const OffsetT sparseOffset = rowLinear * topK + slot;
                const int32_t block = sparseIdx[sparseOffset];
                if (block < 0 || static_cast<OffsetT>(block) >= effectiveLogicalBlocks) {
                    continue;
                }
                if (static_cast<OffsetT>(block) < chunkStart || static_cast<OffsetT>(block) >= chunkEnd) {
                    continue;
                }
                const uint32_t queryBit = static_cast<uint32_t>(1) << static_cast<uint32_t>(qSlot);
                asc_atomic_or(blockMasks + (static_cast<OffsetT>(block) - chunkStart), queryBit);
            }
            asc_syncthreads();

            if (threadIdx.x == 0) {
                OffsetT localRank = 0;
                for (OffsetT localBlock = 0; localBlock < chunkLength; ++localBlock) {
                    if (blockMasks[localBlock] == 0U) {
                        continue;
                    }
                    const int32_t block = static_cast<int32_t>(chunkStart + localBlock);
                    selectedBlocks[localRank] = block;
                    unionIdx[unionBase + rankBase + localRank] = block;
                    ++localRank;
                }
                rankState[0] = static_cast<int32_t>(rankBase);
                rankState[1] = static_cast<int32_t>(localRank);
            }
            asc_syncthreads();

            const OffsetT rankStart = static_cast<OffsetT>(rankState[0]);
            const OffsetT rankEnd = rankStart + static_cast<OffsetT>(rankState[1]);
            if (oneChunk) {
                const OffsetT maskElements = unionCapacity * blockY;
                for (OffsetT i = tid; i < maskElements; i += threadStride) {
                    const OffsetT rank = i >> blockYShift;
                    uint32_t value = 0U;
                    if (rank < rankEnd) {
                        const int32_t block = selectedBlocks[rank];
                        const int32_t lane = static_cast<int32_t>(i & (blockY - 1));
                        const uint32_t causalMask = BuildCausalQueryMask(
                            block, lane, kvLen, qLen, qLocalStart, rows, static_cast<int32_t>(blockY));
                        value = blockMasks[static_cast<OffsetT>(block) - chunkStart] & causalMask;
                    }
                    exactMaskWords[maskBase + i] = value;
                }
            } else {
                const OffsetT selectedMaskElements = (rankEnd - rankStart) * blockY;
                for (OffsetT i = tid; i < selectedMaskElements; i += threadStride) {
                    const OffsetT localRank = i >> blockYShift;
                    const OffsetT rank = rankStart + localRank;
                    const int32_t block = selectedBlocks[localRank];
                    const int32_t lane = static_cast<int32_t>(i & (blockY - 1));
                    const uint32_t causalMask =
                        BuildCausalQueryMask(block, lane, kvLen, qLen, qLocalStart, rows, static_cast<int32_t>(blockY));
                    exactMaskWords[maskBase + rank * blockY + static_cast<OffsetT>(lane)] =
                        blockMasks[static_cast<OffsetT>(block) - chunkStart] & causalMask;
                }
            }
            asc_syncthreads();
            rankBase = rankEnd;
        }

        if (threadIdx.x == 0) {
            unionCount[groupLinear] = static_cast<int32_t>(rankBase);
        }
        asc_syncthreads();
    }
}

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

__simt_vf__ __aicore__ __launch_bounds__(kThreadNum) inline void UnionSparseMetaLegacyGroup(
    __gm__ int32_t* sparseIdx, __gm__ int32_t* sparseCount, __gm__ int32_t* cuSqlenQ,
    __gm__ int32_t* cuSqlenKv, __gm__ int32_t* seqUsedQ, __gm__ int32_t* seqUsedKv, __gm__ uint32_t* bitset,
    __gm__ int32_t* unionIdx, __gm__ int32_t* unionCount, __gm__ int32_t* exactMask, int64_t workId,
    int64_t numGroups, int64_t batchSize, int64_t totalQ, int64_t topK, int64_t maxLogicalBlocks,
    int64_t bitsetWords, int64_t unionCapacity, int64_t unionSize, int64_t blockY, bool hasSeqUsedQ,
    bool hasSeqUsedKv)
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
        const int64_t qCapacity = static_cast<int64_t>(cuSqlenQ[batch + 1]) - qStart;
        qLen = hasSeqUsedQ ? static_cast<int64_t>(seqUsedQ[batch]) : qCapacity;
        const int64_t groups = (qLen + unionSize - 1) / unionSize;
        if (remaining < groups) {
            request = batch;
            localGroup = remaining;
            break;
        }
        remaining -= groups;
    }
    const int64_t kvCapacity =
        static_cast<int64_t>(cuSqlenKv[request + 1]) - static_cast<int64_t>(cuSqlenKv[request]);
    const int64_t kvLen = hasSeqUsedKv ? static_cast<int64_t>(seqUsedKv[request]) : kvCapacity;
    const int64_t requestLogicalBlocks = (kvLen + blockY - 1) / blockY;
    const int64_t effectiveLogicalBlocks =
        requestLogicalBlocks < maxLogicalBlocks ? requestLogicalBlocks : maxLogicalBlocks;
    const int64_t qLocalStart = localGroup * unionSize;
    const int64_t rows = (qLen - qLocalStart) < unionSize ? (qLen - qLocalStart) : unionSize;
    const int64_t groupLinear = head * numGroups + globalGroup;
    const int64_t unionBase = groupLinear * unionCapacity;
    const int64_t maskBase = unionBase * blockY;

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
        if (slot < static_cast<int64_t>(count) && block >= 0 && block < effectiveLogicalBlocks) {
            const uint32_t bit = static_cast<uint32_t>(block) & 31U;
            const int64_t word = static_cast<int64_t>(block) >> 5;
            asc_atomic_or(bitset + word, static_cast<uint32_t>(1) << bit);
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
        if (slot >= static_cast<int64_t>(count) || block < 0 || block >= effectiveLogicalBlocks) {
            continue;
        }
        int64_t rank = 0;
        const int64_t blockWord = static_cast<int64_t>(block) >> 5;
        for (int64_t wordIdx = 0; wordIdx < blockWord; ++wordIdx) {
            rank += PopCount(bitset[wordIdx]);
        }
        const int64_t bit = static_cast<int64_t>(block) & 31;
        const uint32_t lowerMask = bit == 0 ? 0U : ((static_cast<uint32_t>(1) << bit) - 1U);
        rank += PopCount(bitset[blockWord] & lowerMask);
        if (rank >= unionCapacity) {
            continue;
        }
        const uint32_t queryBit = static_cast<uint32_t>(1) << static_cast<uint32_t>(qSlot);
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
                                GM_ADDR seqUsedQ, GM_ADDR seqUsedKv, GM_ADDR unionIdx, GM_ADDR unionCount,
                                GM_ADDR exactMask, GM_ADDR workspace, const UnionSparseMetaTilingData& tiling)
    {
        sparseIdx_ = reinterpret_cast<__gm__ int32_t*>(sparseIdx);
        sparseCount_ = reinterpret_cast<__gm__ int32_t*>(sparseCount);
        cuSqlenQ_ = reinterpret_cast<__gm__ int32_t*>(cuSqlenQ);
        cuSqlenKv_ = reinterpret_cast<__gm__ int32_t*>(cuSqlenKv);
        seqUsedQ_ = reinterpret_cast<__gm__ int32_t*>(seqUsedQ);
        seqUsedKv_ = reinterpret_cast<__gm__ int32_t*>(seqUsedKv);
        unionIdx_ = reinterpret_cast<__gm__ int32_t*>(unionIdx);
        unionCount_ = reinterpret_cast<__gm__ int32_t*>(unionCount);
        exactMask_ = reinterpret_cast<__gm__ int32_t*>(exactMask);
        userWorkspace_ = reinterpret_cast<__gm__ uint32_t*>(GetUserWorkspace(workspace));
        tiling_ = &tiling;
        pipe_.InitBuffer(blockMaskBuffer_, static_cast<int32_t>(tiling.blockMaskCapacity * sizeof(uint32_t)));
        pipe_.InitBuffer(selectedBlocksBuffer_, static_cast<int32_t>(tiling.blockMaskCapacity * sizeof(int32_t)));
        pipe_.InitBuffer(rankStateBuffer_, static_cast<int32_t>(2 * sizeof(int32_t)));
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

        if (tiling_->blockY == 8 || tiling_->blockY == 16 || tiling_->blockY == 128) {
            LaunchWarpMerge(start, count);
        } else if (tiling_->blockMaskChunks <= kMaxFastChunks) {
            LaunchFast(start, count);
        } else {
            auto* bitset = userWorkspace_ + core * tiling_->bitsetWords;
            for (int64_t i = 0; i < count; ++i) {
                asc_vf_call<UnionSparseMetaLegacyGroup>(
                    dim3(kThreadNum), sparseIdx_, sparseCount_, cuSqlenQ_, cuSqlenKv_, seqUsedQ_, seqUsedKv_, bitset,
                    unionIdx_, unionCount_, exactMask_, start + i, tiling_->numGroups, tiling_->batchSize,
                    tiling_->totalQ, tiling_->topK, tiling_->maxLogicalBlocks, tiling_->bitsetWords,
                    tiling_->unionCapacity, tiling_->unionSize, tiling_->blockY, seqUsedQ_ != nullptr,
                    seqUsedKv_ != nullptr);
                PipeBarrier<PIPE_ALL>();
            }
        }
        PipeBarrier<PIPE_ALL>();
    }

private:
    __aicore__ inline void LaunchWarpMerge(int64_t start, int64_t count)
    {
        if (tiling_->unionSize == 8) {
            LaunchWarpMergeWidth<8>(start, count);
        } else if (tiling_->unionSize == 16) {
            LaunchWarpMergeWidth<16>(start, count);
        } else {
            LaunchWarpMergeWidth<32>(start, count);
        }
    }

    template <int32_t GroupWidth>
    __aicore__ inline void LaunchWarpMergeWidth(int64_t start, int64_t count)
    {
        constexpr int32_t WarpThreadNum = kThreadNum;
        const bool hasAnySeqUsed = seqUsedQ_ != nullptr || seqUsedKv_ != nullptr;
        if (tiling_->useInt32 != 0) {
            if (hasAnySeqUsed) {
                LaunchWarpMergeTyped<int32_t, WarpThreadNum, true, GroupWidth>(start, count);
            } else {
                LaunchWarpMergeTyped<int32_t, WarpThreadNum, false, GroupWidth>(start, count);
            }
        } else if (hasAnySeqUsed) {
            LaunchWarpMergeTyped<int64_t, WarpThreadNum, true, GroupWidth>(start, count);
        } else {
            LaunchWarpMergeTyped<int64_t, WarpThreadNum, false, GroupWidth>(start, count);
        }
    }

    template <typename OffsetT, int32_t ThreadNum, bool HasAnySeqUsed, int32_t GroupWidth>
    __aicore__ inline void LaunchWarpMergeTyped(int64_t start, int64_t count)
    {
        if (tiling_->blockY == 8) {
            LaunchWarpMergeBlockY<OffsetT, ThreadNum, HasAnySeqUsed, GroupWidth, 8>(start, count);
        } else if (tiling_->blockY == 16) {
            LaunchWarpMergeBlockY<OffsetT, ThreadNum, HasAnySeqUsed, GroupWidth, 16>(start, count);
        } else {
            LaunchWarpMergeBlockY<OffsetT, ThreadNum, HasAnySeqUsed, GroupWidth, 128>(start, count);
        }
    }

    template <typename OffsetT, int32_t ThreadNum, bool HasAnySeqUsed, int32_t GroupWidth, int32_t BlockY>
    __aicore__ inline void LaunchWarpMergeBlockY(int64_t start, int64_t count)
    {
        asc_vf_call<UnionSparseMetaWarpMergeCore<OffsetT, ThreadNum, HasAnySeqUsed, GroupWidth, BlockY>>(
            dim3(ThreadNum), sparseIdx_, sparseCount_, cuSqlenQ_, cuSqlenKv_, seqUsedQ_, seqUsedKv_, unionIdx_,
            unionCount_, exactMask_, static_cast<OffsetT>(start), static_cast<OffsetT>(count),
            static_cast<OffsetT>(tiling_->numGroups), static_cast<OffsetT>(tiling_->batchSize),
            static_cast<OffsetT>(tiling_->totalQ), static_cast<OffsetT>(tiling_->topK),
            static_cast<OffsetT>(tiling_->maxLogicalBlocks), static_cast<OffsetT>(tiling_->unionCapacity),
            static_cast<OffsetT>(tiling_->unionSize), static_cast<OffsetT>(tiling_->blockY),
            seqUsedQ_ != nullptr, seqUsedKv_ != nullptr);
    }

    __aicore__ inline void LaunchFast(int64_t start, int64_t count)
    {
        const bool hasAnySeqUsed = seqUsedQ_ != nullptr || seqUsedKv_ != nullptr;
        if (tiling_->useInt32 != 0) {
            if (hasAnySeqUsed && tiling_->threadNum == kThreadNum256) {
                LaunchFastTyped<int32_t, kThreadNum256, true>(start, count);
            } else if (hasAnySeqUsed && tiling_->threadNum == kThreadNum1024) {
                LaunchFastTyped<int32_t, kThreadNum1024, true>(start, count);
            } else if (hasAnySeqUsed) {
                LaunchFastTyped<int32_t, kThreadNum, true>(start, count);
            } else if (tiling_->threadNum == kThreadNum256) {
                LaunchFastTyped<int32_t, kThreadNum256, false>(start, count);
            } else if (tiling_->threadNum == kThreadNum1024) {
                LaunchFastTyped<int32_t, kThreadNum1024, false>(start, count);
            } else {
                LaunchFastTyped<int32_t, kThreadNum, false>(start, count);
            }
        } else {
            if (hasAnySeqUsed) {
                LaunchFastTyped<int64_t, kThreadNum, true>(start, count);
            } else {
                LaunchFastTyped<int64_t, kThreadNum, false>(start, count);
            }
        }
    }

    template <typename OffsetT, int32_t ThreadNum, bool HasAnySeqUsed>
    __aicore__ inline void LaunchFastTyped(int64_t start, int64_t count)
    {
        auto blockMasks = blockMaskBuffer_.template Get<uint32_t>();
        auto selectedBlocks = selectedBlocksBuffer_.template Get<int32_t>();
        auto rankState = rankStateBuffer_.template Get<int32_t>();
        uint32_t topKMagic = 0;
        uint32_t topKShift = 0;
        GetUintDivMagicAndShift(topKMagic, topKShift, static_cast<uint32_t>(tiling_->topK));
        asc_vf_call<UnionSparseMetaFastCore<OffsetT, ThreadNum, HasAnySeqUsed>>(
            dim3(ThreadNum), sparseIdx_, sparseCount_, cuSqlenQ_, cuSqlenKv_, seqUsedQ_, seqUsedKv_, unionIdx_,
            unionCount_, exactMask_, reinterpret_cast<__ubuf__ uint32_t*>(blockMasks.GetPhyAddr()),
            reinterpret_cast<__ubuf__ int32_t*>(selectedBlocks.GetPhyAddr()),
            reinterpret_cast<__ubuf__ int32_t*>(rankState.GetPhyAddr()), static_cast<OffsetT>(start),
            static_cast<OffsetT>(count), static_cast<OffsetT>(tiling_->numGroups),
            static_cast<OffsetT>(tiling_->batchSize), static_cast<OffsetT>(tiling_->totalQ),
            static_cast<OffsetT>(tiling_->topK), static_cast<OffsetT>(tiling_->maxLogicalBlocks),
            static_cast<OffsetT>(tiling_->blockMaskCapacity), static_cast<OffsetT>(tiling_->blockMaskChunks),
            static_cast<OffsetT>(tiling_->unionCapacity), static_cast<OffsetT>(tiling_->unionSize),
            static_cast<OffsetT>(tiling_->blockY), topKMagic, topKShift, seqUsedQ_ != nullptr,
            seqUsedKv_ != nullptr);
    }

private:
    __gm__ int32_t* sparseIdx_ = nullptr;
    __gm__ int32_t* sparseCount_ = nullptr;
    __gm__ int32_t* cuSqlenQ_ = nullptr;
    __gm__ int32_t* cuSqlenKv_ = nullptr;
    __gm__ int32_t* seqUsedQ_ = nullptr;
    __gm__ int32_t* seqUsedKv_ = nullptr;
    __gm__ int32_t* unionIdx_ = nullptr;
    __gm__ int32_t* unionCount_ = nullptr;
    __gm__ int32_t* exactMask_ = nullptr;
    __gm__ uint32_t* userWorkspace_ = nullptr;
    const UnionSparseMetaTilingData* tiling_ = nullptr;
    TPipe pipe_;
    TBuf<TPosition::VECCALC> blockMaskBuffer_;
    TBuf<TPosition::VECCALC> selectedBlocksBuffer_;
    TBuf<TPosition::VECCALC> rankStateBuffer_;
};
} // namespace UnionSparseMetaNs

#endif
