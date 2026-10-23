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
        bool fullKLoad{false};
        uint32_t residentWindowM{1U};
        uint64_t aPanelBytes{0};
        uint64_t bPanelBytes{0};
    };

    __aicore__ inline BlockSchedulerX2PerGroup(const ProblemShape& problem, const Params& params)
        : problem_(problem), params_(params)
    {
        mCount_ = (problem.m + params.baseM - 1) / params.baseM;
        nCount_ = (problem.n + params.baseN - 1) / params.baseN;
        tilesPerBatch_ = mCount_ * nCount_;
        total_ = tilesPerBatch_ * problem.b;
        if (params_.residentWindowM > 1U) {
            // Each task is a SAME-CORE spatial window, not a set of
            // individual tiles striped over different cores.
            tilesPerBatch_ = ((mCount_ + params_.residentWindowM - 1UL) /
                              params_.residentWindowM) * nCount_;
            total_ = tilesPerBatch_ * problem.b;
        }
        // One coupled MC62 scalar task drives both pipelines; no AIV sub-block division.
        next_ = AscendC::GetBlockIdx();
        step_ = AscendC::GetBlockNum();
        if (params_.broadcastReuse) {
            groupsPerSpatial_ = QbmmX2PerGroupMin(problem.b,
                (step_ + tilesPerBatch_ - 1UL) / tilesPerBatch_);
            workGroupCount_ = tilesPerBatch_ * groupsPerSpatial_;
            InitBroadcastOrder();
        }
        if constexpr (SlidingWindow) {
            // Reuse the non-full-load mapping from BlockSchedulerQuantBatchMatmulV3.
            // Keep its tail-window merge, but not its task-ratio division or tail resplit.
            // Each batch restarts the same window traversal independently.
            if (!params_.fullKLoad && mCount_ != 0UL) {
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
        if (params_.residentWindowM > 1U) {
            return GetResidentWindowTile(tile);
        }
        if (next_ >= total_) {
            return false;
        }
        const uint64_t batchC = next_ / tilesPerBatch_;
        const uint64_t inBatch = next_ % tilesPerBatch_;
        uint64_t mIndex = inBatch / nCount_;
        uint64_t nIndex = inBatch % nCount_;
        if constexpr (SlidingWindow) {
            // Only the streaming path changes traversal. Full-K and resident-A
            // paths retain their previous mappings and L1 reuse order.
            if (!params_.fullKLoad) {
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
        }
        if (params_.aFullLoad) {
            // Full-load gate pins one M block per core across N rounds.
            mIndex = inBatch % mCount_;
            nIndex = inBatch / mCount_;
        }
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
    __aicore__ inline bool GetResidentWindowTile(QbmmX2PerGroupTile& tile)
    {
        if (next_ >= total_) {
            return false;
        }
        const uint64_t batchC = next_ / tilesPerBatch_;
        const uint64_t inBatch = next_ % tilesPerBatch_;
        const uint64_t windowIndex = inBatch / nCount_;
        const uint64_t column = inBatch % nCount_;
        const uint64_t nIndex = (windowIndex & 1UL) ? nCount_ - 1UL - column : column;
        const uint64_t mOffset = windowIndex * params_.residentWindowM * params_.baseM;
        const uint64_t nOffset = nIndex * params_.baseN;
        tile = {QbmmX2PerGroupBatchOffset(batchC, params_.batch, true),
                QbmmX2PerGroupBatchOffset(batchC, params_.batch, false), batchC, mOffset, nOffset,
                static_cast<uint32_t>(QbmmX2PerGroupMin(params_.baseM, problem_.m - mOffset)),
                static_cast<uint32_t>(QbmmX2PerGroupMin(params_.baseN, problem_.n - nOffset))};
        next_ += step_;
        return true;
    }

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
        const uint64_t batchC = MapBroadcastBatch(batchBegin + broadcastBatch_);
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

    __aicore__ inline void InitBroadcastOrder()
    {
        // Keep sharded batch spans on their original mapping. Cost model is for a full span.
        if (groupsPerSpatial_ != 1UL || params_.aPanelBytes == 0UL || params_.bPanelBytes == 0UL) {
            return;
        }
        const uint64_t bytesLimit = UINT64_MAX / static_cast<uint64_t>(problem_.b);
        if (params_.aPanelBytes > bytesLimit || params_.bPanelBytes > bytesLimit - params_.aPanelBytes) {
            return;
        }
        const auto& p = params_.batch;
        const uint64_t a[4] = {p.batchA1,p.batchA2,p.batchA3,p.batchA4};
        const uint64_t b[4] = {p.batchB1,p.batchB2,p.batchB3,p.batchB4};
        const uint64_t c[4] = {p.batchC1,p.batchC2,p.batchC3,p.batchC4};
        uint32_t pos = 0;
        for (uint32_t i = 0; i < 4; ++i) {
            if (b[i] > 1UL) { broadcastOrder_[pos++] = i; }
        }
        for (uint32_t i = 0; i < 4; ++i) {
            if (b[i] == 1UL) { broadcastOrder_[pos++] = i; }
        }
        uint64_t oldATrailing = 1UL, oldBTrailing = 1UL;
        uint64_t newATrailing = 1UL, newBTrailing = 1UL;
        bool oldA = true, oldB = true, newA = true, newB = true;
        for (int32_t i = 3; i >= 0; --i) {
            const uint32_t j = broadcastOrder_[i];
            oldA = oldA && a[i] == 1UL; oldB = oldB && b[i] == 1UL;
            newA = newA && a[j] == 1UL; newB = newB && b[j] == 1UL;
            if (oldA) { oldATrailing *= c[i]; }
            if (oldB) { oldBTrailing *= c[i]; }
            if (newA) { newATrailing *= c[j]; }
            if (newB) { newBTrailing *= c[j]; }
        }
        const uint64_t oldCost = problem_.b / oldATrailing * params_.aPanelBytes +
                                problem_.b / oldBTrailing * params_.bPanelBytes;
        const uint64_t newCost = problem_.b / newATrailing * params_.aPanelBytes +
                                problem_.b / newBTrailing * params_.bPanelBytes;
        reorderBroadcast_ = newCost < oldCost;
    }

    __aicore__ inline uint64_t MapBroadcastBatch(uint64_t linear) const
    {
        if (!reorderBroadcast_) { return linear; }
        const auto& p = params_.batch;
        const uint64_t c[4] = {p.batchC1,p.batchC2,p.batchC3,p.batchC4};
        uint64_t coords[4] = {0UL,0UL,0UL,0UL};
        for (int32_t i = 3; i >= 0; --i) {
            const uint32_t j = broadcastOrder_[i];
            coords[j] = linear % c[j];
            linear /= c[j];
        }
        return ((coords[0] * c[1] + coords[1]) * c[2] + coords[2]) * c[3] + coords[3];
    }

    ProblemShape problem_;
    Params params_;
    uint64_t mCount_{0}, nCount_{0}, tilesPerBatch_{0}, total_{0}, next_{0}, step_{0};
    uint32_t broadcastOrder_[4] = {0U, 1U, 2U, 3U};
    bool reorderBroadcast_{false};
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

