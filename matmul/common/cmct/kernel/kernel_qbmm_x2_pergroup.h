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
 * \file kernel_qbmm_x2_pergroup.h
 * \brief Coupled MC62 per-group Kernel composed with CMCT block and scheduler interfaces.
 */
#pragma once
#include "../block/block_scheduler_x2_pergroup.h"

namespace Cmct {
namespace Gemm {
namespace Kernel {

// Same component composition as QuantMmBatchPertile. MC62 executes both stages
// in one scalar stream; a complete group is the producer/consumer boundary.
template <class ProblemShape, class BlockMmad, class BlockEpilogue, class BlockScheduler>
class QuantMmBatchX2PerGroup {
public:
    using BlockSchedulerOp = typename Block::BlockSchedulerSelector<
        ProblemShape, typename BlockMmad::L1TileShape, typename BlockMmad::L0TileShape,
        BlockScheduler, false, BlockMmad::TRANS_B, typename BlockMmad::AType>::SchedulerOp;
    struct Params {
        QbmmX2PerGroupArguments args;
        QbmmX2PerGroupTiling tilingData;
    };

    __aicore__ inline void operator()(const Params& params, AscendC::TPipe* pipe)
    {
        tilingData_ = &params.tilingData;
        pipe_ = pipe;
        blockIdx_ = AscendC::GetBlockIdx();
        blockNum_ = AscendC::GetBlockNum();
        const auto& mm = tilingData_->matmulTiling;
        m0_ = mm.baseM / QBMM_X2_PERGROUP_M_SPLIT;
        groupCount_ = (mm.k + tilingData_->params.groupSizeK - 1) / tilingData_->params.groupSizeK;
        ProblemShape shape{static_cast<int64_t>(mm.m), static_cast<int64_t>(mm.n),
                           static_cast<int64_t>(mm.k), static_cast<int64_t>(tilingData_->params.batchC)};
        typename BlockSchedulerOp::Params scheduleParams{mm.baseM, mm.baseN, tilingData_->params};
        BlockSchedulerOp scheduler(shape, scheduleParams);
        groupMmad_.Init(params.args, tilingData_, pipe);
        epilogue_.Init(params.args, tilingData_, pipe);
        Process(epilogue_, scheduler);
    }

private:
    __aicore__ inline void Process(BlockEpilogue& aiv, BlockSchedulerOp& scheduler)
    {
        // Idle cores also seed and drain both credits, without waiting for data.
        aiv.BeginProcess();
        const uint64_t groupSizeK = tilingData_->params.groupSizeK;
        QbmmX2PerGroupTile tile{};
        while (scheduler.GetTile(tile)) {
            const uint64_t secondHalfOffset = m0_;
            const bool hasTwoMHalves = secondHalfOffset < tile.actualM;
            if (hasTwoMHalves && groupMmad_.CanReuseWeightAcrossMHalves()) {
                ProcessTileWithWeightReuse(aiv, tile, groupSizeK);
                aiv.StoreTile(tile);
                continue;
            }
            for (uint64_t m0Index = 0; m0Index < QBMM_X2_PERGROUP_M_SPLIT; ++m0Index) {
                const uint64_t m0Offset = m0Index * m0_;
                if (m0Offset >= tile.actualM) {
                    continue;
                }
                QbmmX2PerGroupTile halfTile = tile;
                halfTile.mOffset += m0Offset;
                halfTile.actualM = static_cast<uint32_t>(QbmmX2PerGroupMin(
                    m0_, static_cast<uint64_t>(tile.actualM) - m0Offset));
                if (groupCount_ == 0UL) {
                    continue;
                }

                // Prologue: produce group 0 and launch its Vector reduction.
                // BeginConsumeGroup only publishes V completion; it does not
                // wait for the Vector pipe or return the UB slot credit.
                uint64_t group = 0UL;
                uint64_t kOffset = 0UL;
                uint32_t groupK = static_cast<uint32_t>(QbmmX2PerGroupMin(
                    groupSizeK, static_cast<uint64_t>(tilingData_->matmulTiling.k)));
                groupMmad_.ComputeGroup(halfTile, group, groupK, aiv.GetGroupOutput(0U));
                aiv.BeginConsumeGroup(m0Index, group, 0U, halfTile.actualM, halfTile.actualN);

                // Steady state: Cube/FixPipe of group g overlaps Vector of
                // group g-1. Finish the previous Vector task before launching
                // the next one because the epilogue intentionally owns one
                // V_MTE2 completion event id.
                for (group = 1UL; group < groupCount_; ++group) {
                    const uint8_t slot = static_cast<uint8_t>(group & 1UL);
                    kOffset = group * groupSizeK;
                    groupK = static_cast<uint32_t>(QbmmX2PerGroupMin(
                        groupSizeK, static_cast<uint64_t>(tilingData_->matmulTiling.k) - kOffset));
                    groupMmad_.ComputeGroup(halfTile, group, groupK, aiv.GetGroupOutput(slot));
                    aiv.EndConsumeGroup(static_cast<uint8_t>((group - 1UL) & 1UL));
                    aiv.BeginConsumeGroup(m0Index, group, slot, halfTile.actualM, halfTile.actualN);
                }

                // Epilogue: the final group has no following Cube work to hide
                // its Vector tail, but its slot must be returned before reuse.
                aiv.EndConsumeGroup(static_cast<uint8_t>((groupCount_ - 1UL) & 1UL));
            }
            aiv.StoreTile(tile);
        }
        // Confirm final GM output writes and Vector completion before draining.
        DrainRingCredits();
        groupMmad_.End();
    }

    __aicore__ inline void ProcessTileWithWeightReuse(BlockEpilogue& aiv, const QbmmX2PerGroupTile& tile,
                                                      uint64_t groupSizeK)
    {
        QbmmX2PerGroupTile halfTiles[QBMM_X2_PERGROUP_M_SPLIT] = {tile, tile};
        halfTiles[0].actualM = static_cast<uint32_t>(QbmmX2PerGroupMin(m0_, static_cast<uint64_t>(tile.actualM)));
        halfTiles[1].mOffset += m0_;
        halfTiles[1].actualM = static_cast<uint32_t>(static_cast<uint64_t>(tile.actualM) - m0_);

        bool hasPendingVector = false;
        uint8_t pendingSlot = 0U;
        uint64_t messageIndex = 0UL;
        for (uint64_t group = 0UL; group < groupCount_; ++group) {
            const uint64_t kOffset = group * groupSizeK;
            const uint32_t groupK = static_cast<uint32_t>(
                QbmmX2PerGroupMin(groupSizeK, static_cast<uint64_t>(tilingData_->matmulTiling.k) - kOffset));
            for (uint8_t m0Index = 0U; m0Index < QBMM_X2_PERGROUP_M_SPLIT; ++m0Index) {
                const uint8_t slot = static_cast<uint8_t>(messageIndex & 1UL);
                const bool lastHalf = m0Index + 1U == QBMM_X2_PERGROUP_M_SPLIT;
                groupMmad_.ComputeMHalfWithSharedWeight(halfTiles[m0Index], group, groupK, m0Index);
                groupMmad_.CopyMHalfResult(halfTiles[m0Index], group, m0Index, slot, lastHalf,
                                           aiv.GetGroupOutput(slot));
                if (hasPendingVector) {
                    aiv.EndConsumeGroup(pendingSlot);
                }
                aiv.BeginConsumeGroup(m0Index, group, slot, halfTiles[m0Index].actualM, halfTiles[m0Index].actualN);
                hasPendingVector = true;
                pendingSlot = slot;
                ++messageIndex;
            }
        }
        if (hasPendingVector) {
            aiv.EndConsumeGroup(pendingSlot);
        }
    }

    __aicore__ inline void WaitForRingCredit(uint8_t slot)
    {
        QbmmX2PerGroupWaitCvFlag<PIPE_MTE2, PIPE_FIX>(
            QBMM_X2_PERGROUP_VEC2CUBE_FLAG + slot);
    }

    __aicore__ inline void DrainRingCredits()
    {
        for (uint8_t slot = 0; slot < QBMM_X2_PERGROUP_RING_DEPTH; ++slot) {
            WaitForRingCredit(slot);
        }
    }

    const QbmmX2PerGroupTiling* tilingData_{nullptr};
    BlockMmad groupMmad_;
    BlockEpilogue epilogue_;
    AscendC::TPipe* pipe_{nullptr};
    uint64_t blockIdx_{0}, blockNum_{0}, groupCount_{0}, m0_{0};
};

} // namespace Kernel
} // namespace Gemm
} // namespace Cmct

