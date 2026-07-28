/*!
 * \file grouped_split_local.h
 * \brief Local split base for grouped_dynamic_block_quant, supports colBatchFactor
 *        to batch multiple column blocks per ProcessOneLoop call.
 */

#ifndef GROUPED_SPLIT_LOCAL_H
#define GROUPED_SPLIT_LOCAL_H

namespace GroupedSplitLocal {
template <typename Derived>
class GroupedSplitLocal {
public:
    __aicore__ inline GroupedSplitLocal(){};
    __aicore__ inline void ProcessBase(const int64_t totalCoreNum, const int64_t blockIdx, const int64_t groupNum,
                                       const int64_t blockColSize, const int64_t blockRowSize,
                                       const int64_t blockRowTailSize, const int64_t blockRowCount,
                                       const int64_t colBatchFactor);

protected:
    __aicore__ inline void InitGroup(GM_ADDR groupIndex);
    __aicore__ inline void ProcessOneLoop(const int64_t curBlockRowSize, const int64_t curBlockColSize,
                                          const int64_t blockRowIdx, const int64_t blockColIdx,
                                          const int64_t groupStart, const int64_t groupIdx,
                                          const int64_t colBatchCount) {};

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
                                                               const int64_t blockRowCount,
                                                               const int64_t colBatchFactor)
{
    int64_t coreRotateOffset = 0;
    for (int64_t groupIdx = 0; groupIdx < groupNum; groupIdx++) {
        int64_t groupStart = (groupIdx > 0) ? groupIndexGm_.GetValue(groupIdx - 1) : 0;
        int64_t groupEnd = groupIndexGm_.GetValue(groupIdx);
        int64_t groupSize = groupEnd - groupStart;
        if (groupSize <= 0) {
            continue;
        }

        int64_t blockColCount = ops::CeilDiv(groupSize, blockColSize);
        int64_t blockColTailSize = groupSize % blockColSize == 0 ? blockColSize : groupSize % blockColSize;

        bool hasTail = (blockRowTailSize != blockRowSize);
        int64_t fullBlocks = hasTail ? (blockRowCount - 1) : blockRowCount;
        int64_t fullBatchLoopNum = ops::CeilDiv(fullBlocks, colBatchFactor);
        int64_t totalColTasks = fullBatchLoopNum + (hasTail ? 1 : 0);

        int64_t blockCount = blockColCount * totalColTasks;

        int64_t curUsedCoreNum = (blockCount < totalCoreNum) ? blockCount : totalCoreNum;
        int64_t curCoreIdxInGroup = coreIdx - coreRotateOffset;
        if (curCoreIdxInGroup < 0) {
            curCoreIdxInGroup += totalCoreNum;
        }

        int64_t loopPerCore = 0;
        int64_t blockOffset = 0;

        if (curCoreIdxInGroup < curUsedCoreNum) {
            int64_t headCoreNum = blockCount % curUsedCoreNum;
            int64_t blockPerHeadCore = ops::CeilDiv(blockCount, curUsedCoreNum);
            int64_t blockPerTailCore = blockCount / curUsedCoreNum;
            if (curCoreIdxInGroup < headCoreNum) {
                loopPerCore = blockPerHeadCore;
                blockOffset = curCoreIdxInGroup * loopPerCore;
            } else {
                loopPerCore = blockPerTailCore;
                blockOffset = headCoreNum * blockPerHeadCore + (curCoreIdxInGroup - headCoreNum) * loopPerCore;
            }
        }

        coreRotateOffset = (coreRotateOffset + blockCount) % totalCoreNum;
        if (loopPerCore == 0) {
            continue;
        }

        for (int64_t i = 0; i < loopPerCore; i++) {
            int64_t blockInGroup = blockOffset + i;
            int64_t blockColIdx = blockInGroup / totalColTasks;
            int64_t colTaskIdx = blockInGroup % totalColTasks;

            int64_t curBlockColSize = (blockColIdx == blockColCount - 1) ? blockColTailSize : blockColSize;

            int64_t curColBatchCount;
            int64_t curBlockRowSize;
            int64_t curBlockRowIdx;

            if (colTaskIdx < fullBatchLoopNum) {
                curColBatchCount = (colTaskIdx == fullBatchLoopNum - 1) ?
                    (fullBlocks - colTaskIdx * colBatchFactor) : colBatchFactor;
                curBlockRowSize = blockRowSize;
                curBlockRowIdx = colTaskIdx * colBatchFactor;
            } else {
                curColBatchCount = 1;
                curBlockRowSize = blockRowTailSize;
                curBlockRowIdx = fullBlocks;
            }

            static_cast<Derived*>(this)->ProcessOneLoop(curBlockRowSize, curBlockColSize, curBlockRowIdx, blockColIdx,
                                                        groupStart, groupIdx, curColBatchCount);
        }
    }
}

} // namespace GroupedSplitLocal

#endif // GROUPED_SPLIT_LOCAL_H
