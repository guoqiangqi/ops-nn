/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file block_scheduler_x2_pergroup.h
 * \brief MC62 per-group ASW traversal with tail-round resplitting and optional fixed-M A reuse.
 */
#pragma once
#include "block_scheduler_policy.h"
#include "block_scheduler_utils.h"
#include "../utils/qbmm_x2_pergroup_utils.h"

namespace Cmct {
namespace Gemm {
namespace Block {

template <class ProblemShape>
class BlockSchedulerX2PerGroup {
public:
    struct Params {
        uint32_t baseM;
        uint32_t baseN;
        QbmmX2PerGroupDataParams batch;
        QbmmX2PerGroupSlidingWindowParams slidingWindow;
        uint32_t nSplitAlign;
        bool aFullLoad{false};
    };

    __aicore__ inline BlockSchedulerX2PerGroup(const ProblemShape& problem, const Params& params)
        : problem_(problem), params_(params)
    {
        mCount_ = CeilDiv(problem.m, static_cast<uint64_t>(params.baseM));
        nCount_ = CeilDiv(problem.n, static_cast<uint64_t>(params.baseN));
        tilesPerBatch_ = mCount_ * nCount_;
        total_ = tilesPerBatch_ * problem.b;
        // One coupled MC62 scalar task drives both pipelines; no AIV sub-block division.
        next_ = AscendC::GetBlockIdx();
        step_ = AscendC::GetBlockNum();

        tailTileCount_ = total_ % step_;
        mainTaskCount_ = total_ - tailTileCount_;
#if QBMM_X2_PERGROUP_ASW_SCHEDULER
        mTailTile_ = QbmmX2PerGroupMax(params.slidingWindow.mTailTile, 1UL);
        nTailTile_ = QbmmX2PerGroupMax(params.slidingWindow.nTailTile, 1UL);
        if (params_.aFullLoad) {
            // Match the perchannel A-full-load scheduler: M stays pinned to a core and only N may split.
            mTailTile_ = 1UL;
        }
        tailFactor_ = mTailTile_ * nTailTile_;
        if (tailTileCount_ == 0UL || tailTileCount_ * tailFactor_ > step_) {
            mTailTile_ = 1UL;
            nTailTile_ = 1UL;
            tailFactor_ = 1UL;
        }
        scheduledTaskCount_ = mainTaskCount_ + tailTileCount_ * tailFactor_;

        mainWindow_ = QbmmX2PerGroupMin(WINDOW_LEN, mCount_);
        mainRow_ = mCount_ / mainWindow_ - 1UL;
        tailWindow_ = mCount_ - mainRow_ * mainWindow_;
#else
        // Restore the original task count exactly: no expanded tail tasks.
        mainTaskCount_ = total_;
        scheduledTaskCount_ = total_;
#endif
    }

    __aicore__ inline bool GetTile(QbmmX2PerGroupTile& tile)
    {
        while (next_ < scheduledTaskCount_) {
            const uint64_t taskIndex = next_;
            next_ += step_;

            uint64_t logicalIndex = taskIndex;
            uint64_t mSplitIndex = 0UL;
            uint64_t nSplitIndex = 0UL;
            const bool isTailRound = taskIndex >= mainTaskCount_ && tailFactor_ > 1UL;
            if (isTailRound) {
                DecodeTailTask(taskIndex - mainTaskCount_, logicalIndex, mSplitIndex, nSplitIndex);
            }

            const uint64_t batchC = logicalIndex / tilesPerBatch_;
            const uint64_t inBatch = logicalIndex % tilesPerBatch_;
            uint64_t mIndex = 0UL;
            uint64_t nIndex = 0UL;
            DecodeMnIndex(inBatch, mIndex, nIndex);

            uint64_t mOffset = mIndex * params_.baseM;
            uint64_t nOffset = nIndex * params_.baseN;
            uint64_t actualM = QbmmX2PerGroupMin(params_.baseM, problem_.m - mOffset);
            uint64_t actualN = QbmmX2PerGroupMin(params_.baseN, problem_.n - nOffset);
            if (isTailRound) {
                const uint64_t mSplitSize = CeilDiv(actualM, mTailTile_);
                const uint64_t rawNSplitSize = CeilDiv(actualN, nTailTile_);
                const uint64_t nSplitSize = CeilAlign(rawNSplitSize,
                    static_cast<uint64_t>(QbmmX2PerGroupMax(params_.nSplitAlign, 1UL)));
                const uint64_t mSplitOffset = mSplitIndex * mSplitSize;
                const uint64_t nSplitOffset = nSplitIndex * nSplitSize;
                // Aligned NZ splits can leave some expanded tail tasks empty.
                if (mSplitOffset >= actualM || nSplitOffset >= actualN) {
                    continue;
                }
                mOffset += mSplitOffset;
                nOffset += nSplitOffset;
                actualM = QbmmX2PerGroupMin(actualM - mSplitOffset, mSplitSize);
                actualN = QbmmX2PerGroupMin(actualN - nSplitOffset, nSplitSize);
            }

            tile = {QbmmX2PerGroupBatchOffset(batchC, params_.batch, true),
                    QbmmX2PerGroupBatchOffset(batchC, params_.batch, false), batchC, mOffset, nOffset,
                    static_cast<uint32_t>(actualM), static_cast<uint32_t>(actualN)};
            return true;
        }
        return false;
    }

    __aicore__ inline uint64_t GetTotalCnt() const { return scheduledTaskCount_; }

private:
    __aicore__ inline static uint64_t CeilDiv(uint64_t value, uint64_t divisor)
    {
        return (value + divisor - 1UL) / divisor;
    }

    __aicore__ inline static uint64_t CeilAlign(uint64_t value, uint64_t alignment)
    {
        return CeilDiv(value, alignment) * alignment;
    }

    __aicore__ inline void DecodeTailTask(uint64_t tailTaskIndex, uint64_t& logicalIndex,
                                          uint64_t& mSplitIndex, uint64_t& nSplitIndex) const
    {
#if QBMM_X2_PERGROUP_A_FULL_LOAD
        if (params_.aFullLoad) {
            // Perchannel A-full-load order is [N tile][N split][M tile]. This keeps
            // blockIdx % mCount fixed, so each core's resident A remains valid.
            const uint64_t mIndex = tailTaskIndex % mCount_;
            nSplitIndex = (tailTaskIndex / mCount_) % nTailTile_;
            const uint64_t nIndex = tailTaskIndex / (mCount_ * nTailTile_);
            logicalIndex = mainTaskCount_ + nIndex * mCount_ + mIndex;
            return;
        }
#endif
        const uint64_t splitIndex = tailTaskIndex % tailFactor_;
        logicalIndex = mainTaskCount_ + tailTaskIndex / tailFactor_;
        mSplitIndex = splitIndex % mTailTile_;
        nSplitIndex = splitIndex / mTailTile_;
    }

    __aicore__ inline void DecodeMnIndex(uint64_t inBatch, uint64_t& mIndex, uint64_t& nIndex) const
    {
#if QBMM_X2_PERGROUP_A_FULL_LOAD
        if (params_.aFullLoad) {
            mIndex = inBatch % mCount_;
            nIndex = (inBatch / mCount_) % nCount_;
            return;
        }
#endif
#if QBMM_X2_PERGROUP_ASW_SCHEDULER
        // Same four-row S-shaped adaptive sliding window as the perchannel scheduler.
        uint64_t rowIndex = inBatch / nCount_ / mainWindow_;
        if (rowIndex < mainRow_) {
            mIndex = rowIndex * mainWindow_ + inBatch % mainWindow_;
            nIndex = (inBatch / mainWindow_) % nCount_;
        } else {
            rowIndex = mainRow_;
            const uint64_t tailIndex = inBatch - mainRow_ * mainWindow_ * nCount_;
            mIndex = mainRow_ * mainWindow_ + tailIndex % tailWindow_;
            nIndex = (tailIndex / tailWindow_) % nCount_;
        }
        if ((rowIndex & 1UL) != 0UL) {
            nIndex = nCount_ - 1UL - nIndex;
        }
#else
        // Original X2 per-group traversal: N changes fastest within each M tile.
        mIndex = inBatch / nCount_;
        nIndex = inBatch % nCount_;
#endif
    }

    static constexpr uint64_t WINDOW_LEN = 4UL;
    ProblemShape problem_;
    Params params_;
    uint64_t mCount_{0};
    uint64_t nCount_{0};
    uint64_t tilesPerBatch_{0};
    uint64_t total_{0};
    uint64_t next_{0};
    uint64_t step_{0};
    uint64_t mTailTile_{1};
    uint64_t nTailTile_{1};
    uint64_t tailFactor_{1};
    uint64_t tailTileCount_{0};
    uint64_t mainTaskCount_{0};
    uint64_t scheduledTaskCount_{0};
    uint64_t mainWindow_{1};
    uint64_t mainRow_{0};
    uint64_t tailWindow_{1};
};

template <class ProblemShape, class L1TileShape, class L0TileShape, bool TransA, bool TransB, class AType>
struct BlockSchedulerSelector<ProblemShape, L1TileShape, L0TileShape,
                              X2PerGroupLinearScheduler, TransA, TransB, AType> {
    using SchedulerOp = BlockSchedulerX2PerGroup<ProblemShape>;
};

} // namespace Block
} // namespace Gemm
} // namespace Cmct

