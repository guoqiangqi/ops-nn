/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of
 * the software repository for the full text of the License.
 */

/*!
 * \file grouped_dynamic_block_quant_split.h
 * \brief GroupedDynamicBlockQuant 本地使用的切分基类。
 *        相对 quant_common 的 GroupedSplit，本实现把 batch 维也折叠进基本块空间，
 *        使得 (batch × group × 行块 × 列块) 整体跨核并行，避免 batch 维在核内串行导致
 *        batch 大而单 batch 块数少的场景并行度骤降。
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
    __aicore__ inline void InitGroup(GM_ADDR groupIndex);
    // 具体算子具体实现
    __aicore__ inline void ProcessOneLoop(const int64_t bIdx, const int64_t curBlockRowSize,
                                          const int64_t curBlockColSize, const int64_t blockRowIdx,
                                          const int64_t blockColIdx, const int64_t groupStart,
                                          const int64_t groupIdx) {};

protected:
    AscendC::GlobalTensor<int32_t> groupIndexGm_;
    int64_t blockOrdering_ = 0; // 0=N轴变化最快(默认)，1=M轴变化最快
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
    // batchNum<=0按单batch处理，兼容无需batch维的调用
    int64_t realBatchNum = (batchNum > 0) ? batchNum : DEFAULT_BATCH_NUM;
    int64_t coreRotateOffset = 0;
    for (int64_t groupIdx = 0; groupIdx < groupNum; groupIdx++) {
        int64_t groupStart = (groupIdx > 0) ? groupIndexGm_.GetValue(groupIdx - 1) : 0;
        int64_t groupEnd = groupIndexGm_.GetValue(groupIdx);
        int64_t groupSize = groupEnd - groupStart;
        if (groupSize <= 0) {
            continue;
        }

        int64_t blockColCount = ops::CeilDiv(groupSize, blockColSize);
        int64_t blockCount = blockColCount * blockRowCount;
        // 该group叠加batch维后的总基本块数，使batch维也能跨核并行
        int64_t groupTotalBlocks = blockCount * realBatchNum;

        int64_t loopPerCore = 0;
        int64_t blockOffset = 0;

        // 当前group所用核数
        int64_t curUsedCoreNum = (groupTotalBlocks < totalCoreNum) ? groupTotalBlocks : totalCoreNum;
        // 当前是处理这个group的第几个核
        int64_t curCoreIdxInGroup = coreIdx - coreRotateOffset;
        if (curCoreIdxInGroup < 0) {
            curCoreIdxInGroup += totalCoreNum;
        }

        if (curCoreIdxInGroup < curUsedCoreNum) {
            int64_t headCoreNum = groupTotalBlocks % curUsedCoreNum;
            int64_t blockPerHeadCore = ops::CeilDiv(groupTotalBlocks, curUsedCoreNum);
            int64_t blockPerTailCore = groupTotalBlocks / curUsedCoreNum;
            if (curCoreIdxInGroup < headCoreNum) {
                loopPerCore = blockPerHeadCore;
                blockOffset = curCoreIdxInGroup * loopPerCore;
            } else {
                loopPerCore = blockPerTailCore;
                blockOffset = headCoreNum * blockPerHeadCore + (curCoreIdxInGroup - headCoreNum) * loopPerCore;
            }
        }

        coreRotateOffset = (coreRotateOffset + groupTotalBlocks) % totalCoreNum;
        if (loopPerCore == 0) {
            continue;
        }

        int64_t blockColTailSize = groupSize % blockColSize == 0 ? blockColSize : groupSize % blockColSize;

        for (int64_t i = 0; i < loopPerCore; i++) {
            int64_t blockInGroup = blockOffset + i;
            // 解码batch维与行列块
            int64_t bIdx = blockInGroup / blockCount;
            int64_t blockInBatchGroup = blockInGroup % blockCount;
            int64_t blockRowIdx;
            int64_t blockColIdx;
            if (blockOrdering_ == 1) {
                // M轴变化最快：M尾块分散到不同核，避免集中分配给末尾核
                blockColIdx = blockInBatchGroup % blockColCount;
                blockRowIdx = blockInBatchGroup / blockColCount;
            } else {
                // N轴变化最快（默认）：N尾块分散到不同核
                blockRowIdx = blockInBatchGroup % blockRowCount;
                blockColIdx = blockInBatchGroup / blockRowCount;
            }

            int64_t curBlockRowSize = (blockRowIdx == blockRowCount - 1) ? blockRowTailSize : blockRowSize;
            int64_t curBlockColSize = (blockColIdx == blockColCount - 1) ? blockColTailSize : blockColSize;

            static_cast<Derived*>(this)->ProcessOneLoop(bIdx, curBlockRowSize, curBlockColSize, blockRowIdx,
                                                        blockColIdx, groupStart, groupIdx);
        }
    }
}

} // namespace GroupedDynamicBlockQuant

#endif // GROUPED_DYNAMIC_BLOCK_QUANT_SPLIT_H
