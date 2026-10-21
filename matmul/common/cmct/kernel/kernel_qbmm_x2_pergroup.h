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
        const auto& mm = tilingData_->matmulTiling;
        groupCount_ = (mm.k + tilingData_->params.groupSizeK - 1) / tilingData_->params.groupSizeK;
        ProblemShape shape{static_cast<int64_t>(mm.m), static_cast<int64_t>(mm.n),
                           static_cast<int64_t>(mm.k), static_cast<int64_t>(tilingData_->params.batchC)};
        groupMmad_.Init(params.args, tilingData_, pipe);
        typename BlockSchedulerOp::Params scheduleParams{
            mm.baseM, mm.baseN, tilingData_->params, groupMmad_.IsAFullLoad()};
        BlockSchedulerOp scheduler(shape, scheduleParams);
        epilogue_.Init(params.args, tilingData_, pipe);
        Process(epilogue_, scheduler);
    }

private:
    __aicore__ inline void Process(BlockEpilogue& aiv, BlockSchedulerOp& scheduler)
    {
        // Idle cores also seed and drain both credits, without waiting for data.
        aiv.BeginProcess();
        const uint64_t groupSizeK = tilingData_->params.groupSizeK;
#if QBMM_X2_PERGROUP_GROUP_PAIR_PIPELINE
        const bool useGroupPairPipeline = groupCount_ >= 2UL &&
            tilingData_->matmulTiling.dbL0C == 2U;
#endif
        QbmmX2PerGroupTile tile{};
        while (scheduler.GetTile(tile)) {
            if (groupCount_ == 0UL) {
                continue;
            }
#if QBMM_X2_PERGROUP_GROUP_PAIR_PIPELINE
            if (useGroupPairPipeline) {
                ProcessTileRollingGroupWindow(aiv, tile, groupSizeK);
            } else {
                ProcessTileGroupByGroup(aiv, tile, groupSizeK);
            }
#else
            ProcessTileGroupByGroup(aiv, tile, groupSizeK);
#endif
            aiv.StoreTile(tile);
        }
        DrainRingCredits();
        // Drain the final asynchronous MTE3 store and release dynamically
        // allocated per-slot events only after all ring credits have returned.
        aiv.EndProcess();
        groupMmad_.End();
    }

    __aicore__ inline uint32_t GetGroupK(uint64_t group, uint64_t groupSizeK) const
    {
        const uint64_t kOffset = group * groupSizeK;
        return static_cast<uint32_t>(QbmmX2PerGroupMin(
            groupSizeK, static_cast<uint64_t>(tilingData_->matmulTiling.k) - kOffset));
    }

    __aicore__ inline void ProcessTileGroupByGroup(BlockEpilogue& aiv,
                                                    const QbmmX2PerGroupTile& tile,
                                                    uint64_t groupSizeK)
    {
        // One full M tile per group. UB and L0C ping/pong by group.
        uint32_t groupK = GetGroupK(0UL, groupSizeK);
        groupMmad_.ComputeGroup(tile, 0UL, groupK, aiv.GetGroupOutput(0U));
        aiv.BeginConsumeGroup(0UL, 0U, tile.actualM, tile.actualN);

        // Cube/FixPipe of group g overlaps Vector of group g-1. With
        // EARLY_RING_RELEASE the previous slot was already returned after
        // Cast; EndConsumeGroup intentionally becomes a compatibility no-op.
        for (uint64_t group = 1UL; group < groupCount_; ++group) {
            const uint8_t slot = static_cast<uint8_t>(group % QBMM_X2_PERGROUP_RING_DEPTH);
            groupK = GetGroupK(group, groupSizeK);
            aiv.RecycleSlot(slot);
            groupMmad_.ComputeGroup(tile, group, groupK, aiv.GetGroupOutput(slot));
            aiv.EndConsumeGroup(static_cast<uint8_t>((group - 1UL) % QBMM_X2_PERGROUP_RING_DEPTH));
            aiv.BeginConsumeGroup(group, slot, tile.actualM, tile.actualN);
        }
        aiv.EndConsumeGroup(static_cast<uint8_t>((groupCount_ - 1UL) % QBMM_X2_PERGROUP_RING_DEPTH));
    }

#if QBMM_X2_PERGROUP_GROUP_PAIR_PIPELINE
    __aicore__ inline void ProcessTileRollingGroupWindow(BlockEpilogue& aiv,
                                                          const QbmmX2PerGroupTile& tile,
                                                          uint64_t groupSizeK)
    {
        // Prime up to the UB depth. L0C remains independently double buffered;
        // FIX_M protects its reuse even when three UB results are outstanding.
        // Leave one free UB slot: consumption may remain in flight while
        // the next producer writes to that spare slot, not its input slot.
#if QBMM_X2_PERGROUP_DEFER_UB_RECYCLE
        const uint64_t window = QbmmX2PerGroupMin(groupCount_, QBMM_X2_PERGROUP_RING_DEPTH - 1U);
#else
        const uint64_t window = QbmmX2PerGroupMin(groupCount_, QBMM_X2_PERGROUP_RING_DEPTH);
#endif
        for (uint64_t group = 0UL; group < window; ++group) {
            ProduceGroup(aiv, tile, group, groupSizeK);
        }

        // Consume in order and refill the released UB slot. UB modulo depth
        // and L0C modulo two are independent.
        uint64_t consumeGroup = 0UL;
        for (uint64_t produceGroup = window; produceGroup < groupCount_; ++produceGroup) {
            ConsumeGroup(aiv, tile, consumeGroup);
            ++consumeGroup;
            ProduceGroup(aiv, tile, produceGroup, groupSizeK);
        }

        // Drain all groups left in the rolling window. The accumulation
        // order remains 0, 1, ... groupCount-1, identical to the baseline.
        while (consumeGroup < groupCount_) {
            ConsumeGroup(aiv, tile, consumeGroup);
            ++consumeGroup;
        }
    }

    __aicore__ inline void ProduceGroup(BlockEpilogue& aiv, const QbmmX2PerGroupTile& tile,
                                         uint64_t group, uint64_t groupSizeK)
    {
        const uint8_t slot = static_cast<uint8_t>(group % QBMM_X2_PERGROUP_RING_DEPTH);
        const uint32_t groupK = GetGroupK(group, groupSizeK);
        aiv.RecycleSlot(slot);
        groupMmad_.ComputeGroup(tile, group, groupK, aiv.GetGroupOutput(slot));
    }

    __aicore__ inline void ConsumeGroup(BlockEpilogue& aiv, const QbmmX2PerGroupTile& tile,
                                         uint64_t group)
    {
        const uint8_t slot = static_cast<uint8_t>(group % QBMM_X2_PERGROUP_RING_DEPTH);
        aiv.BeginConsumeGroup(group, slot, tile.actualM, tile.actualN);
        // With EARLY_RING_RELEASE this is a no-op; otherwise it waits until
        // Vector has finished reading the slot before ProduceGroup reuses it.
        aiv.EndConsumeGroup(slot);
    }
#endif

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
    uint64_t groupCount_{0};
};

} // namespace Kernel
} // namespace Gemm
} // namespace Cmct

