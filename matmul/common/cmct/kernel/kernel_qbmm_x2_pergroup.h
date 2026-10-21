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
        using WeightTraits = X2PerGroupWeightTraits<typename BlockMmad::BType>;
        constexpr uint32_t nSplitAlign =
            BlockMmad::TRANS_B ? 16U : static_cast<uint32_t>(WeightTraits::C0);
        typename BlockSchedulerOp::Params scheduleParams{
            mm.baseM, mm.baseN, tilingData_->params, tilingData_->slidingWindow,
            nSplitAlign, groupMmad_.IsAFullLoad()};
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
        const bool useGroupPairPipeline = groupCount_ >= GROUP_PAIR_DEPTH &&
            tilingData_->matmulTiling.dbL0C == QBMM_X2_PERGROUP_RING_DEPTH;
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
            const uint8_t slot = static_cast<uint8_t>(group & 1UL);
            groupK = GetGroupK(group, groupSizeK);
            groupMmad_.ComputeGroup(tile, group, groupK, aiv.GetGroupOutput(slot));
            aiv.EndConsumeGroup(static_cast<uint8_t>((group - 1UL) & 1UL));
            aiv.BeginConsumeGroup(group, slot, tile.actualM, tile.actualN);
        }
        aiv.EndConsumeGroup(static_cast<uint8_t>((groupCount_ - 1UL) & 1UL));
    }

#if QBMM_X2_PERGROUP_GROUP_PAIR_PIPELINE
    __aicore__ inline void ProcessTileRollingGroupWindow(BlockEpilogue& aiv,
                                                          const QbmmX2PerGroupTile& tile,
                                                          uint64_t groupSizeK)
    {
        // Prime both L0C/UB slots. ComputeGroup includes MMAD and FixPipe, so
        // MMAD(1) can run on C1 while FixPipe(0) drains C0.
        for (uint64_t group = 0UL; group < GROUP_PAIR_DEPTH; ++group) {
            ProduceGroup(aiv, tile, group, groupSizeK);
        }

        // Keep exactly two produced groups in flight. With early release,
        // Cast of the oldest group overlaps MMAD(group+2) into the same L0C
        // phase. Only then do we wait for Cast, return the UB credit and issue
        // FixPipe(group+2), so Fix can start as soon as both inputs are ready.
        uint64_t consumeGroup = 0UL;
        for (uint64_t produceGroup = GROUP_PAIR_DEPTH; produceGroup < groupCount_; ++produceGroup) {
#if QBMM_X2_PERGROUP_EARLY_RING_RELEASE
            ConsumeGroupWhileComputeNext(aiv, tile, consumeGroup, produceGroup, groupSizeK);
#else
            ConsumeGroup(aiv, tile, consumeGroup);
            ProduceGroup(aiv, tile, produceGroup, groupSizeK);
#endif
            ++consumeGroup;
        }

        // Drain the two groups left in the rolling window. The accumulation
        // order remains 0, 1, ... groupCount-1, identical to the baseline.
        while (consumeGroup < groupCount_) {
            ConsumeGroup(aiv, tile, consumeGroup);
            ++consumeGroup;
        }
    }

    __aicore__ inline void ProduceGroup(BlockEpilogue& aiv, const QbmmX2PerGroupTile& tile,
                                         uint64_t group, uint64_t groupSizeK)
    {
        const uint8_t slot = static_cast<uint8_t>(group & 1UL);
        const uint32_t groupK = GetGroupK(group, groupSizeK);
        groupMmad_.ComputeGroup(tile, group, groupK, aiv.GetGroupOutput(slot));
    }

    __aicore__ inline void ConsumeGroup(BlockEpilogue& aiv, const QbmmX2PerGroupTile& tile,
                                         uint64_t group)
    {
        const uint8_t slot = static_cast<uint8_t>(group & 1UL);
        aiv.BeginConsumeGroup(group, slot, tile.actualM, tile.actualN);
        // With EARLY_RING_RELEASE this is a no-op; otherwise it waits until
        // Vector has finished reading the slot before ProduceGroup reuses it.
        aiv.EndConsumeGroup(slot);
    }

#if QBMM_X2_PERGROUP_EARLY_RING_RELEASE
    __aicore__ inline void ConsumeGroupWhileComputeNext(BlockEpilogue& aiv,
                                                         const QbmmX2PerGroupTile& tile,
                                                         uint64_t consumeGroup,
                                                         uint64_t produceGroup,
                                                         uint64_t groupSizeK)
    {
        // A two-deep ring guarantees consumeGroup and produceGroup use the
        // same UB/L0C slot. The previous Fix has already freed L0C when the
        // ready token reaches Vector, so MMAD may safely run during Cast.
        const uint8_t slot = static_cast<uint8_t>(consumeGroup & 1UL);
        aiv.BeginConsumeGroupCast(consumeGroup, slot, tile.actualM, tile.actualN);

        const uint32_t groupK = GetGroupK(produceGroup, groupSizeK);
        groupMmad_.ComputeGroupMmad(tile, produceGroup, groupK);

        // The Cast-read event is consumed only after MMAD has been issued.
        // Return the slot, issue the independent FP32 Add, then let FixPipe
        // drain the completed L0C result into that slot.
        aiv.FinishConsumeGroupCast(consumeGroup, slot, tile.actualM, tile.actualN);
        groupMmad_.FixGroupResult(tile, produceGroup, aiv.GetGroupOutput(slot));
    }
#endif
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
    static constexpr uint64_t GROUP_PAIR_DEPTH = 2UL;
};

} // namespace Kernel
} // namespace Gemm
} // namespace Cmct

