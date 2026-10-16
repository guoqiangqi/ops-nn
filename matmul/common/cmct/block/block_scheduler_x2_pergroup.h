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
 * \brief CMCT selector specialization preserving the MC62 N-fast batch traversal.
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
    }

    __aicore__ inline bool GetTile(QbmmX2PerGroupTile& tile)
    {
        if (next_ >= total_) {
            return false;
        }
        const uint64_t batchC = next_ / tilesPerBatch_;
        const uint64_t inBatch = next_ % tilesPerBatch_;
        const uint64_t mOffset = (inBatch / nCount_) * params_.baseM;
        const uint64_t nOffset = (inBatch % nCount_) * params_.baseN;
        tile = {QbmmX2PerGroupBatchOffset(batchC, params_.batch, true),
                QbmmX2PerGroupBatchOffset(batchC, params_.batch, false), batchC, mOffset, nOffset,
                static_cast<uint32_t>(QbmmX2PerGroupMin(params_.baseM, problem_.m - mOffset)),
                static_cast<uint32_t>(QbmmX2PerGroupMin(params_.baseN, problem_.n - nOffset))};
        next_ += step_;
        return true;
    }

    __aicore__ inline uint64_t GetTotalCnt() const { return total_; }

private:
    ProblemShape problem_;
    Params params_;
    uint64_t mCount_{0}, nCount_{0}, tilesPerBatch_{0}, total_{0}, next_{0}, step_{0};
};

template <class ProblemShape, class L1TileShape, class L0TileShape, bool TransA, bool TransB, class AType>
struct BlockSchedulerSelector<ProblemShape, L1TileShape, L0TileShape,
                              X2PerGroupLinearScheduler, TransA, TransB, AType> {
    using SchedulerOp = BlockSchedulerX2PerGroup<ProblemShape>;
};

} // namespace Block
} // namespace Gemm
} // namespace Cmct

