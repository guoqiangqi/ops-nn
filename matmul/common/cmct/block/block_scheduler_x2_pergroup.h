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
 * \brief MC62 batch-aware linear and sliding-window serpentine tile schedules.
 */
#pragma once
#include "block_scheduler_policy.h"
#include "block_scheduler_utils.h"
#include "../utils/qbmm_x2_pergroup_utils.h"

namespace Cmct {
namespace Gemm {
namespace Block {

template <class ProblemShape, bool SlidingWindow = false>
class BlockSchedulerX2PerGroup {
public:
    struct Params {
        uint32_t baseM;
        uint32_t baseN;
        QbmmX2PerGroupDataParams batch;
        bool aFullLoad{false};
        bool broadcastReuse{false};
    };

    __aicore__ inline BlockSchedulerX2PerGroup(const ProblemShape& problem, const Params& params)
        : problem_(problem), params_(params)
    {
        mCount_ = (problem.m + params.baseM - 1) / params.baseM;
        nCount_ = (problem.n + params.baseN - 1) / params.baseN;
        tilesPerBatch_ = mCount_ * nCount_;
        total_ = tilesPerBatch_ * problem.b;
        // One coupled MC62 scalar task drives both pipelines; no AIV sub-block division.
        next_ = AscendC::GetBlockIdx();
        step_ = AscendC::GetBlockNum();
        if (params_.broadcastReuse) {
            groupsPerSpatial_ = QbmmX2PerGroupMin(problem.b,
                (step_ + tilesPerBatch_ - 1UL) / tilesPerBatch_);
            workGroupCount_ = tilesPerBatch_ * groupsPerSpatial_;
        }
        if constexpr (SlidingWindow) {
            // Reuse the non-full-load mapping from BlockSchedulerQuantBatchMatmulV3.
            // Keep its tail-window merge, but not its task-ratio division or tail resplit.
            // Each batch restarts the same window traversal independently.
            if (mCount_ != 0UL) {
                windowM_ = QbmmX2PerGroupMin(WINDOW_LEN, mCount_);
                fullWindows_ = mCount_ / windowM_ - 1UL;
                tailWindowM_ = mCount_ - fullWindows_ * windowM_;
            }
        }
    }

    __aicore__ inline bool GetTile(QbmmX2PerGroupTile& tile)
    {
        if (params_.broadcastReuse) {
            return GetBroadcastTile(tile);
        }
        if (next_ >= total_) {
            return false;
        }
        const uint64_t batchC = next_ / tilesPerBatch_;
        const uint64_t inBatch = next_ % tilesPerBatch_;
        uint64_t mIndex = inBatch / nCount_;
        uint64_t nIndex = inBatch % nCount_;
        if constexpr (SlidingWindow) {
            uint64_t windowIndex = inBatch / nCount_ / windowM_;
            if (windowIndex < fullWindows_) {
                mIndex = windowIndex * windowM_ + inBatch % windowM_;
                nIndex = (inBatch / windowM_) % nCount_;
            } else {
                windowIndex = fullWindows_;
                const uint64_t tailIndex = inBatch - fullWindows_ * windowM_ * nCount_;
                mIndex = fullWindows_ * windowM_ + tailIndex % tailWindowM_;
                nIndex = tailIndex / tailWindowM_;
            }
            if (windowIndex & 1UL) {
                nIndex = nCount_ - 1UL - nIndex;
            }
        }
#if QBMM_X2_PERGROUP_A_FULL_LOAD
        if (params_.aFullLoad) {
            // Full-load gate pins one M block per core across N rounds.
            mIndex = inBatch % mCount_;
            nIndex = inBatch / mCount_;
        }
#endif
        const uint64_t mOffset = mIndex * params_.baseM;
        const uint64_t nOffset = nIndex * params_.baseN;
        tile = {QbmmX2PerGroupBatchOffset(batchC, params_.batch, true),
                QbmmX2PerGroupBatchOffset(batchC, params_.batch, false), batchC, mOffset, nOffset,
                static_cast<uint32_t>(QbmmX2PerGroupMin(params_.baseM, problem_.m - mOffset)),
                static_cast<uint32_t>(QbmmX2PerGroupMin(params_.baseN, problem_.n - nOffset))};
        next_ += step_;
        return true;
    }

    __aicore__ inline uint64_t GetTotalCnt() const { return total_; }

private:
    __aicore__ inline bool GetBroadcastTile(QbmmX2PerGroupTile& tile)
    {
        if (next_ >= workGroupCount_) {
            return false;
        }
        // One spatial tile and one non-empty, contiguous batch range per group.
        // Spread the remainder over the first groups (b=5, H=4 -> 2/1/1/1).
        const uint64_t batchGroup = next_ % groupsPerSpatial_;
        const uint64_t batchPerGroup = problem_.b / groupsPerSpatial_;
        const uint64_t extraGroups = problem_.b % groupsPerSpatial_;
        const uint64_t batchBegin = batchGroup * batchPerGroup +
            QbmmX2PerGroupMin(batchGroup, extraGroups);
        const uint64_t batchEnd = batchBegin + batchPerGroup + (batchGroup < extraGroups ? 1UL : 0UL);
        const uint64_t batchC = batchBegin + broadcastBatch_;
        const uint64_t spatial = next_ / groupsPerSpatial_;
        const uint64_t mOffset = (spatial / nCount_) * params_.baseM;
        const uint64_t nOffset = (spatial % nCount_) * params_.baseN;
        tile = {QbmmX2PerGroupBatchOffset(batchC, params_.batch, true),
                QbmmX2PerGroupBatchOffset(batchC, params_.batch, false), batchC, mOffset, nOffset,
                static_cast<uint32_t>(QbmmX2PerGroupMin(params_.baseM, problem_.m - mOffset)),
                static_cast<uint32_t>(QbmmX2PerGroupMin(params_.baseN, problem_.n - nOffset))};
        if (++broadcastBatch_ == batchEnd - batchBegin) {
            broadcastBatch_ = 0UL;
            next_ += step_;
        }
        return true;
    }

    ProblemShape problem_;
    Params params_;
    uint64_t mCount_{0}, nCount_{0}, tilesPerBatch_{0}, total_{0}, next_{0}, step_{0};
    uint64_t broadcastBatch_{0}, groupsPerSpatial_{0}, workGroupCount_{0};
    uint64_t windowM_{1}, fullWindows_{0}, tailWindowM_{1};
};

template <class ProblemShape, class L1TileShape, class L0TileShape, bool TransA, bool TransB, class AType>
struct BlockSchedulerSelector<ProblemShape, L1TileShape, L0TileShape,
                              X2PerGroupLinearScheduler, TransA, TransB, AType> {
    using SchedulerOp = BlockSchedulerX2PerGroup<ProblemShape>;
};

template <class ProblemShape, class L1TileShape, class L0TileShape, bool TransA, bool TransB, class AType>
struct BlockSchedulerSelector<ProblemShape, L1TileShape, L0TileShape,
                              X2PerGroupSlidingWindowScheduler, TransA, TransB, AType> {
    using SchedulerOp = BlockSchedulerX2PerGroup<ProblemShape, true>;
};

} // namespace Block
} // namespace Gemm
} // namespace Cmct

