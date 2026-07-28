/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this compliance with the License.
 * THIS FILE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See LICENSE in the root directory of this software repository for the full text of the License.
 */

/*!
 * \file grouped_dynamic_block_quant_split.h
 * \brief GroupedDynamicBlockQuant 切分基类。
 *        将 (batch × group × 行块 × 列块) 展平为单一索引空间，跨核统一分配，
 *        消除逐 group 独立分配导致的核空闲与负载不均衡。
 *        groupList 边界仅读取一次（每 group 一次 GM 读），idle 核在 Phase 1 后即返回。
 */

#ifndef GROUPED_DYNAMIC_BLOCK_QUANT_SPLIT_H
#define GROUPED_DYNAMIC_BLOCK_QUANT_SPLIT_H

namespace GroupedDynamicBlockQuant {
template <typename Derived>
class GroupedSplitLocal {
public:
    __aicore__ inline GroupedSplitLocal(){};
    __aicore__ inline void ProcessBase(const int64_t totalCoreNum, const int64_t blockIdx, const int64_t groupNum,
                                       const int64_t blockColSize, const int64_t blockRowSize,
                                       const int64_t blockRowTailSize, const int64_t blockRowCount,
                                       const int64_t batchNum);

protected:
    static constexpr int64_t DEFAULT_BATCH_NUM = 1;
    static constexpr int64_t MAX_LOCAL_GROUPS = 64;
    __aicore__ inline void InitGroup(GM_ADDR groupIndex);
    __aicore__ inline void ProcessOneLoop(const int64_t bIdx, const int64_t curBlockRowSize,
                                          const int64_t curBlockColSize, const int64_t blockRowIdx,
                                          const int64_t blockColIdx, const int64_t groupStart,
                                          const int64_t groupIdx) {};

protected:
    AscendC::GlobalTensor<int32_t> groupIndexGm_;
};

template <typename Derived>
__aicore__ inline void GroupedSplitLocal<Derived>::InitGroup(GM_ADDR groupIndex)
{
    groupIndexGm_.SetGlobalBuffer((__gm__ int32_t*)(groupIndex));
}

template <typename Derived>
__aicore__ inline void GroupedSplitLocal<Derived>::ProcessBase(const int64_t totalCoreNum, const int64_t coreIdx,
                                                               const int64_t groupNum, const int64_t blockColSize,
                                                               const int64_t blockRowSize,
                                                               const int64_t blockRowTailSize,
                                                               const int64_t blockRowCount, const int64_t batchNum)
{
    int64_t realBatchNum = (batchNum > 0) ? batchNum : DEFAULT_BATCH_NUM;
    int64_t validGroupCount = (groupNum < MAX_LOCAL_GROUPS) ? groupNum : MAX_LOCAL_GROUPS;

    int64_t groupEnds[MAX_LOCAL_GROUPS];
    int64_t totalBlocks = 0;
    int64_t prevEnd = 0;

    for (int64_t g = 0; g < validGroupCount; g++) {
        groupEnds[g] = groupIndexGm_.GetValue(g);
        int64_t groupSize = groupEnds[g] - prevEnd;
        if (groupSize > 0) {
            int64_t blockColCount = ops::CeilDiv(groupSize, blockColSize);
            int64_t blockCount = blockColCount * blockRowCount;
            totalBlocks += blockCount * realBatchNum;
        }
        prevEnd = groupEnds[g];
    }

    if (totalBlocks <= 0) {
        return;
    }

    int64_t loopPerCore = ops::CeilDiv(totalBlocks, totalCoreNum);
    int64_t myStart = coreIdx * loopPerCore;
    if (myStart >= totalBlocks) {
        return;
    }
    int64_t myBlocks = loopPerCore;
    if (myStart + myBlocks > totalBlocks) {
        myBlocks = totalBlocks - myStart;
    }

    int64_t flatIdx = myStart;
    int64_t remaining = myBlocks;
    int64_t gIdx = 0;
    int64_t prevEnd2 = 0;
    int64_t cumulativeBlocks = 0;

    for (gIdx = 0; gIdx < validGroupCount; gIdx++) {
        int64_t groupSize = groupEnds[gIdx] - prevEnd2;
        if (groupSize <= 0) {
            prevEnd2 = groupEnds[gIdx];
            continue;
        }
        int64_t blockColCount = ops::CeilDiv(groupSize, blockColSize);
        int64_t blockCount = blockColCount * blockRowCount;
        int64_t groupTotalBlocks = blockCount * realBatchNum;
        if (cumulativeBlocks + groupTotalBlocks > myStart) {
            break;
        }
        cumulativeBlocks += groupTotalBlocks;
        prevEnd2 = groupEnds[gIdx];
    }

    while (remaining > 0 && gIdx < validGroupCount) {
        int64_t groupStart = prevEnd2;
        int64_t groupSize = groupEnds[gIdx] - prevEnd2;
        if (groupSize <= 0) {
            prevEnd2 = groupEnds[gIdx];
            gIdx++;
            continue;
        }

        int64_t blockColCount = ops::CeilDiv(groupSize, blockColSize);
        int64_t blockCount = blockColCount * blockRowCount;
        int64_t groupTotalBlocks = blockCount * realBatchNum;
        int64_t localIdx = flatIdx - cumulativeBlocks;
        int64_t blocksLeft = groupTotalBlocks - localIdx;
        int64_t blocksNow = (remaining < blocksLeft) ? remaining : blocksLeft;

        int64_t blockColTailSize = (groupSize % blockColSize == 0) ? blockColSize : (groupSize % blockColSize);

        for (int64_t i = 0; i < blocksNow; i++) {
            int64_t bIdx = localIdx / blockCount;
            int64_t blockInBatchGroup = localIdx % blockCount;
            int64_t blockRowIdx = blockInBatchGroup % blockRowCount;
            int64_t blockColIdx = blockInBatchGroup / blockRowCount;

            int64_t curBlockRowSize = (blockRowIdx == blockRowCount - 1) ? blockRowTailSize : blockRowSize;
            int64_t curBlockColSize = (blockColIdx == blockColCount - 1) ? blockColTailSize : blockColSize;

            static_cast<Derived*>(this)->ProcessOneLoop(bIdx, curBlockRowSize, curBlockColSize, blockRowIdx,
                                                        blockColIdx, groupStart, gIdx);
            localIdx++;
        }

        flatIdx += blocksNow;
        remaining -= blocksNow;
        cumulativeBlocks += groupTotalBlocks;
        prevEnd2 = groupEnds[gIdx];
        gIdx++;
    }
}

} // namespace GroupedDynamicBlockQuant

#endif // GROUPED_DYNAMIC_BLOCK_QUANT_SPLIT_H
