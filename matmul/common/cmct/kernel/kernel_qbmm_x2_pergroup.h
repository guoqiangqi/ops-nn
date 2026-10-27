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
#include "../utils/x2_pergroup_group_pipeline.h"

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
        BlockScheduler, BlockMmad::transA, BlockMmad::transB, typename BlockMmad::AType>::SchedulerOp;
    using BlockMmadOp = BlockMmad;
    using BlockMmadParams = typename BlockMmad::Params;
    using BlockEpilogueParams = typename BlockEpilogue::Params;
    using BlockSchedulerParams = typename BlockSchedulerOp::Params;

    struct GroupParams {
        uint64_t groupSizeK{0};
        uint8_t l0cBufferCount{1};
        bool pairReduction{false};
    };

    // Same typed composition contract as QuantMmBatchPertile.
    struct Params {
        ProblemShape problemShape;
        BlockMmadParams mmadParams;
        BlockEpilogueParams epilogueParams;
        BlockSchedulerParams schParams;
        GroupParams groupParams;
    };

    __aicore__ inline static bool UsePairReduction(uint64_t k, uint64_t groupSizeK, uint8_t l0cBufferCount)
    {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5102)
        return l0cBufferCount == QBMM_X2_PERGROUP_L0C_BUFFER_COUNT && groupSizeK != 0UL && k > groupSizeK;
#else
        return false;
#endif
    }

    __aicore__ inline void operator()(const Params& params, AscendC::TPipe* pipe)
    {
        Run(params, pipe);
    }

private:
    __aicore__ inline void Init(const Params& params)
    {
        params_ = &params;
        const uint64_t k = static_cast<uint64_t>(params.problemShape.k);
        groupCount_ = (k + params.groupParams.groupSizeK - 1) / params.groupParams.groupSizeK;
    }

    __aicore__ inline void Run(const Params& params, AscendC::TPipe* pipe)
    {
        Init(params);
        mmadOp_.Init(params.mmadParams, pipe, groupPipeline_);
        BlockSchedulerOp scheduler(params.problemShape, params.schParams);
        const X2PerGroupPipeline::Params pipelineParams{params.groupParams.pairReduction, groupCount_};
        groupPipeline_.Init(pipelineParams, pipe);
        epilogue_.Init(params.epilogueParams, pipe, groupPipeline_);
        Process(epilogue_, scheduler);
    }

    __aicore__ inline void Process(BlockEpilogue& aiv, BlockSchedulerOp& scheduler)
    {
        // Idle cores also seed and drain both credits, without waiting for data.
        groupPipeline_.Begin();
        const uint64_t groupSizeK = params_->groupParams.groupSizeK;
        const bool usePairReduction = params_->groupParams.pairReduction;
        const bool useGroupPairPipeline = groupCount_ >= GROUP_PAIR_DEPTH &&
            params_->groupParams.l0cBufferCount == QBMM_X2_PERGROUP_L0C_BUFFER_COUNT;
        QbmmX2PerGroupTile tile{};
        while (scheduler.GetTile(tile)) {
            if (groupCount_ == 0UL) {
                continue;
            }
            if (usePairReduction) {
                ProcessTilePairReduction(aiv, tile, groupSizeK);
            } else if (useGroupPairPipeline) {
                ProcessTileRollingGroupWindow(aiv, tile, groupSizeK);
            } else {
                ProcessTileGroupByGroup(aiv, tile, groupSizeK);
            }
            aiv.Process(tile);
        }
        groupPipeline_.Drain();
        // Drain the final asynchronous MTE3 store and release dynamically
        // allocated per-slot events only after all ring credits have returned.
        aiv.EndProcess();
        groupPipeline_.End();
        mmadOp_.End();
    }

    __aicore__ inline uint32_t GetGroupK(uint64_t group, uint64_t groupSizeK) const
    {
        const uint64_t kOffset = group * groupSizeK;
        return static_cast<uint32_t>(QbmmX2PerGroupMin(
            groupSizeK, static_cast<uint64_t>(params_->problemShape.k) - kOffset));
    }

    __aicore__ inline void ProcessTileGroupByGroup(BlockEpilogue& aiv,
                                                    const QbmmX2PerGroupTile& tile,
                                                    uint64_t groupSizeK)
    {
        // Cube/FixPipe of group g overlaps Vector of group g-1.
        // The previous UB slot is returned after Cast finishes reading it.
        for (uint64_t group = 0UL; group < groupCount_; ++group) {
            ProduceGroup(aiv, tile, group, groupSizeK);
            ConsumeGroup(aiv, tile, group);
        }
    }

    __aicore__ inline void ProcessTileRollingGroupWindow(BlockEpilogue& aiv,
                                                          const QbmmX2PerGroupTile& tile,
                                                          uint64_t groupSizeK)
    {
        // Prime both L0C/UB slots by submitting MMAD followed by FixPipe.
        // MMAD(1) can run on C1 while FixPipe(0) drains C0.
        for (uint64_t group = 0UL; group < GROUP_PAIR_DEPTH; ++group) {
            ProduceGroup(aiv, tile, group, groupSizeK);
        }

        // Keep exactly two produced groups in flight. Consuming the oldest
        // group returns its UB credit; group+2 immediately reuses the same
        // slot and L0C phase while Vector continues with ordered FP32 adds.
        uint64_t consumeGroup = 0UL;
        for (uint64_t produceGroup = GROUP_PAIR_DEPTH; produceGroup < groupCount_; ++produceGroup) {
            ConsumeGroupWhileComputeNext(aiv, tile, consumeGroup, produceGroup, groupSizeK);
            ++consumeGroup;
        }

        // Drain the two groups left in the rolling window. The accumulation
        // order remains 0, 1, ... groupCount-1, identical to the baseline.
        while (consumeGroup < groupCount_) {
            ConsumeGroup(aiv, tile, consumeGroup);
            ++consumeGroup;
        }
    }

    __aicore__ inline void ProcessTilePairReduction(BlockEpilogue& aiv,
                                                    const QbmmX2PerGroupTile& tile,
                                                    uint64_t groupSizeK)
    {
        // Two UB batches, each containing two independently quantized groups.
        // L0C/scale still alternate PER GROUP, not per batch.
        uint64_t produceGroup = 0UL;
        const uint64_t primeGroups = QbmmX2PerGroupMin(
            groupCount_, groupPipeline_.GetResultSlotCount());
        for (; produceGroup < primeGroups; ++produceGroup) {
            ProduceGroup(aiv, tile, produceGroup, groupSizeK);
        }
        for (uint64_t firstGroup = 0UL; firstGroup < groupCount_;
             firstGroup += X2PerGroupPipeline::GROUPS_PER_BATCH) {
            aiv.ConsumeGroupPair(firstGroup, firstGroup + 1UL < groupCount_, tile.actualM, tile.actualN);
            const uint64_t refillEnd = QbmmX2PerGroupMin(
                groupCount_, produceGroup + X2PerGroupPipeline::GROUPS_PER_BATCH);
            // V publishes the credit asynchronously. Refill the same batch
            // while it reduces, with FIX waiting before overwriting inputs.
            for (; produceGroup < refillEnd; ++produceGroup) {
                ProduceGroup(aiv, tile, produceGroup, groupSizeK);
            }
        }
    }

    __aicore__ inline void ProduceGroup(BlockEpilogue& aiv, const QbmmX2PerGroupTile& tile,
                                        uint64_t group, uint64_t groupSizeK)
    {
        // Preserve the common full-K / streaming / broadcast MMAD dispatch.
        // FIX always performs VDEQF16 separately for each group.
        const uint32_t groupK = GetGroupK(group, groupSizeK);
        mmadOp_(tile, group, groupK);
        mmadOp_.FixGroupResult(tile, group, aiv.GetGroupOutput(group));
    }

    __aicore__ inline void ConsumeGroupWhileComputeNext(BlockEpilogue& aiv,
                                                         const QbmmX2PerGroupTile& tile,
                                                         uint64_t consumeGroup, uint64_t produceGroup,
                                                         uint64_t groupSizeK)
    {
        aiv.BeginConsumeGroupCast(consumeGroup, tile.actualM, tile.actualN);
        // Submit MMAD only; all L1 iteration paths use the same operator dispatch.
        mmadOp_(tile, produceGroup, GetGroupK(produceGroup, groupSizeK));
        aiv.FinishConsumeGroupCast(consumeGroup, tile.actualM, tile.actualN);
        mmadOp_.FixGroupResult(tile, produceGroup, aiv.GetGroupOutput(produceGroup));
    }

    __aicore__ inline void ConsumeGroup(BlockEpilogue& aiv, const QbmmX2PerGroupTile& tile,
                                         uint64_t group)
    {
        aiv.BeginConsumeGroup(group, tile.actualM, tile.actualN);
    }

    const Params* params_{nullptr};
    X2PerGroupPipeline groupPipeline_;
    BlockMmad mmadOp_;
    BlockEpilogue epilogue_;
    uint64_t groupCount_{0};
    static constexpr uint64_t GROUP_PAIR_DEPTH = 2UL;
};

} // namespace Kernel
} // namespace Gemm
} // namespace Cmct
