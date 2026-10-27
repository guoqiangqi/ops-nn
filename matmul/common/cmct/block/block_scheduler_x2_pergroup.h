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
 * \brief MC62 batch-aware linear and serpentine M-window schedules, with fixed tail tiles.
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
    struct BatchParams {
        uint64_t batchA1{1}, batchA2{1}, batchA3{1}, batchA4{1};
        uint64_t batchB1{1}, batchB2{1}, batchB3{1}, batchB4{1};
        uint64_t batchC1{1}, batchC2{1}, batchC3{1}, batchC4{1};
    };

    struct Params {
        uint32_t baseM;
        uint32_t baseN;
        BatchParams batch;
        bool aFullLoad{false};
        bool broadcastReuse{false};
        bool fullKLoad{false};
        bool bFullLoad{false};
        uint64_t aPanelBytes{0};
        uint64_t bPanelBytes{0};
    };

    __aicore__ inline BlockSchedulerX2PerGroup(const ProblemShape& problem, const Params& params)
        : problem_(problem), params_(params)
    {
        // Empty outputs or zero tile sizes leave all work counters at zero.
        // Guard before broadcast setup can divide by tilesPerBatch_.
        if (problem.m <= 0 || problem.n <= 0 || problem.b <= 0 || params.baseM == 0U || params.baseN == 0U) {
            return;
        }
        mCount_ = (problem.m + params.baseM - 1) / params.baseM;
        nCount_ = (problem.n + params.baseN - 1) / params.baseN;
        tilesPerBatch_ = mCount_ * nCount_;
        total_ = tilesPerBatch_ * problem.b;
        // One coupled MC62 scalar task drives both pipelines; no AIV sub-block division.
        next_ = AscendC::GetBlockIdx();
        step_ = AscendC::GetBlockNum();
        if (params_.bFullLoad) {
            residentGroups_ = QbmmX2PerGroupMin(mCount_, (step_ + nCount_ - 1UL) / nCount_);
        }
        if (params_.broadcastReuse) {
            groupsPerSpatial_ = QbmmX2PerGroupMin(problem.b,
                (step_ + tilesPerBatch_ - 1UL) / tilesPerBatch_);
            workGroupCount_ = tilesPerBatch_ * groupsPerSpatial_;
            InitBroadcastOrder();
        }
        if constexpr (SlidingWindow) {
            // This policy owns its serpentine M-window order and tail-window merge.
            // Per-channel task-ratio division and tail resplit are outside this policy.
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
        // Apply the no-work check before dispatching resident/broadcast modes.
        if (next_ >= total_) {
            return false;
        }
        if (params_.bFullLoad) {
            return GetBFullLoadTile(tile);
        }
        if (params_.broadcastReuse) {
            return GetBroadcastTile(tile);
        }
        const uint64_t batchC = next_ / tilesPerBatch_;
        const uint64_t inBatch = next_ % tilesPerBatch_;
        uint64_t mIndex = inBatch / nCount_;
        uint64_t nIndex = inBatch % nCount_;
        if constexpr (SlidingWindow) {
            // Only the streaming path changes traversal. Full-K and resident-A
            // paths retain their previous mappings and L1 reuse order.
            if (!params_.fullKLoad) {
                GetMWindowTileIndex(inBatch, nCount_, windowM_, fullWindows_, tailWindowM_, mIndex, nIndex);
            }
        }
        if (params_.aFullLoad) {
            // Full-load gate pins one M block per core across N rounds.
            mIndex = inBatch % mCount_;
            nIndex = inBatch / mCount_;
        }
        const uint64_t mOffset = mIndex * params_.baseM;
        const uint64_t nOffset = nIndex * params_.baseN;
        tile = {BatchOffset(batchC, params_.batch, true),
                BatchOffset(batchC, params_.batch, false), batchC, mOffset, nOffset,
                static_cast<uint32_t>(QbmmX2PerGroupMin(params_.baseM, problem_.m - mOffset)),
                static_cast<uint32_t>(QbmmX2PerGroupMin(params_.baseN, problem_.n - nOffset))};
        next_ += step_;
        return true;
    }

    __aicore__ inline uint64_t GetTotalCnt() const { return total_; }

private:
    __aicore__ inline static uint64_t BatchOffset(
        uint64_t batchC, const BatchParams& p, bool isA)
    {
        const uint64_t c4 = batchC % p.batchC4;
        batchC /= p.batchC4;
        const uint64_t c3 = batchC % p.batchC3;
        batchC /= p.batchC3;
        const uint64_t c2 = batchC % p.batchC2;
        const uint64_t c1 = batchC / p.batchC2;
        const uint64_t dims[4] = {isA ? p.batchA1 : p.batchB1, isA ? p.batchA2 : p.batchB2,
                                  isA ? p.batchA3 : p.batchB3, isA ? p.batchA4 : p.batchB4};
        const uint64_t coords[4] = {c1, c2, c3, c4};
        uint64_t offset = 0;
        for (uint32_t i = 0; i < 4; ++i) {
            offset = offset * dims[i] + (dims[i] == 1 ? 0 : coords[i]);
        }
        return offset;
    }

    __aicore__ inline bool GetBFullLoadTile(QbmmX2PerGroupTile& tile)
    {
        const uint64_t workGroups = nCount_ * residentGroups_;
        if (next_ >= workGroups) {
            return false;
        }
        const uint64_t group = next_ % residentGroups_;
        const uint64_t count = mCount_ / residentGroups_;
        const uint64_t extra = mCount_ % residentGroups_;
        const uint64_t begin = group * count + QbmmX2PerGroupMin(group, extra);
        const uint64_t span = count + (group < extra ? 1UL : 0UL);
        const uint64_t mOffset = (begin + residentM_) * params_.baseM;
        const uint64_t nOffset = (next_ / residentGroups_) * params_.baseN;
        tile = {0UL, 0UL, 0UL, mOffset, nOffset,
                static_cast<uint32_t>(QbmmX2PerGroupMin(params_.baseM, problem_.m - mOffset)),
                static_cast<uint32_t>(QbmmX2PerGroupMin(params_.baseN, problem_.n - nOffset))};
        if (++residentM_ == span) {
            residentM_ = 0UL;
            next_ += step_;
        }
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
        tile = {BatchOffset(batchC, params_.batch, true),
                BatchOffset(batchC, params_.batch, false), batchC, mOffset, nOffset,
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
    uint64_t residentGroups_{1UL};
    uint64_t residentM_{0};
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
                              X2PerGroupFixedTileWindowScheduler, TransA, TransB, AType> {
    using SchedulerOp = BlockSchedulerX2PerGroup<ProblemShape, true>;
};

} // namespace Block
} // namespace Gemm
} // namespace Cmct
