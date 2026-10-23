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
        BlockScheduler, BlockMmad::transA, BlockMmad::transB, typename BlockMmad::AType>::SchedulerOp;
    struct Params {
        QbmmX2PerGroupArguments args;
        QbmmX2PerGroupTiling tilingData;
    };

    __aicore__ inline void operator()(const Params& params, AscendC::TPipe* pipe)
    {
        Run(params, pipe);
    }

private:
    __aicore__ inline void Init(const Params& params)
    {
        tilingData_ = &params.tilingData;
        const auto& mm = tilingData_->matmulTiling;
        groupCount_ = (mm.k + tilingData_->params.groupSizeK - 1) / tilingData_->params.groupSizeK;
    }

    __aicore__ inline void Run(const Params& params, AscendC::TPipe* pipe)
    {
        Init(params);
        const auto& mm = tilingData_->matmulTiling;
        ProblemShape shape{static_cast<int64_t>(mm.m), static_cast<int64_t>(mm.n),
                           static_cast<int64_t>(mm.k), static_cast<int64_t>(tilingData_->params.batchC)};
        mmadOp_.Init(params.args, tilingData_, pipe);
        windowM_ = SelectWindowM(params.args);
        mmadOp_.ConfigureWindowReuse(windowM_);
        typename BlockSchedulerOp::Params scheduleParams{
            mm.baseM, mm.baseN, tilingData_->params, mmadOp_.IsAFullLoad(),
            mmadOp_.IsBroadcastReuse(), mmadOp_.IsFullKLoad(), windowM_,
            mmadOp_.GetAPanelBytes(), mmadOp_.GetBPanelBytes()};
        BlockSchedulerOp scheduler(shape, scheduleParams);
        epilogue_.Init(params.args, tilingData_, pipe, windowM_);
        Process(epilogue_, scheduler);
    }

    __aicore__ inline uint32_t SelectWindowM(const QbmmX2PerGroupArguments& args) const
    {
        // Keep full-K, resident-A and batch/broadcast paths byte-for-byte
        // on their existing execution route. No Host/tiling ABI change.
        if (tilingData_->params.batchC != 1UL || mmadOp_.IsFullKLoad()) {
            return 1U;
        }
        const auto& mm = tilingData_->matmulTiling;
        const uint64_t mCount = (mm.m + mm.baseM - 1UL) / mm.baseM;
        const uint64_t nCount = (mm.n + mm.baseN - 1UL) / mm.baseN;
        const uint64_t tileElements = static_cast<uint64_t>(mm.baseM) * mm.baseN;
        const uint64_t ubLimit = QbmmX2PerGroupMin(AscendC::TOTAL_UB_SIZE,
                                                    QBMM_X2_PERGROUP_WINDOW_UB_BYTES);
        uint32_t candidate = static_cast<uint32_t>(QbmmX2PerGroupMin(
            mCount, QBMM_X2_PERGROUP_MAX_WINDOW_M));
        for (; candidate > 1U; --candidate) {
            const uint64_t windows = (mCount + candidate - 1UL) / candidate;
            if (windows * nCount >= AscendC::GetBlockNum() && mmadOp_.CanReuseWindow(candidate) &&
                QbmmX2PerGroupWindowUbBytes(tileElements, mm.baseN, candidate, args.bias != nullptr) <= ubLimit) {
                return candidate;
            }
        }
        return 1U;
    }

    __aicore__ inline void Process(BlockEpilogue& aiv, BlockSchedulerOp& scheduler)
    {
        // Idle cores also seed and drain both credits, without waiting for data.
        aiv.BeginProcess();
        const uint64_t groupSizeK = tilingData_->params.groupSizeK;
        const bool useGroupPairPipeline = groupCount_ >= GROUP_PAIR_DEPTH &&
            tilingData_->matmulTiling.dbL0C == QBMM_X2_PERGROUP_RING_DEPTH;
        QbmmX2PerGroupTile tile{};
        while (scheduler.GetTile(tile)) {
            if (groupCount_ == 0UL) {
                continue;
            }
            if (windowM_ > 1U) {
                ProcessResidentWindow(aiv, tile);
                continue;
            }
            if (useGroupPairPipeline) {
                ProcessTileRollingGroupWindow(aiv, tile, groupSizeK);
            } else {
                ProcessTileGroupByGroup(aiv, tile, groupSizeK);
            }
            aiv.Process(tile);
        }
        DrainRingCredits();
        // Drain the final asynchronous MTE3 store and release dynamically
        // allocated per-slot events only after all ring credits have returned.
        aiv.EndProcess();
        mmadOp_.End();
    }

    __aicore__ inline QbmmX2PerGroupTile GetWindowMember(const QbmmX2PerGroupTile& first,
                                                         uint32_t member) const
    {
        QbmmX2PerGroupTile tile = first;
        const auto& mm = tilingData_->matmulTiling;
        tile.mOffset += static_cast<uint64_t>(member) * mm.baseM;
        tile.actualM = static_cast<uint32_t>(QbmmX2PerGroupMin(mm.baseM, mm.m - tile.mOffset));
        return tile;
    }

    __aicore__ inline void ComputeWindowMessage(const QbmmX2PerGroupTile& first,
                                                 uint32_t members, uint64_t message)
    {
        const uint32_t member = static_cast<uint32_t>(message % members);
        mmadOp_.ComputeWindowMember(GetWindowMember(first, member), message / members, member, message);
    }

    __aicore__ inline void FixWindowMessage(BlockEpilogue& aiv, const QbmmX2PerGroupTile& first,
                                             uint32_t members, uint64_t message)
    {
        const uint32_t member = static_cast<uint32_t>(message % members);
        mmadOp_.FixWindowMember(GetWindowMember(first, member), message / members, member, message,
                                aiv.GetGroupOutput(static_cast<uint8_t>(message & 1UL)));
    }

    __aicore__ inline void BeginConsumeWindowMessage(BlockEpilogue& aiv, const QbmmX2PerGroupTile& first,
                                                      uint32_t members, uint64_t message)
    {
        const uint32_t member = static_cast<uint32_t>(message % members);
        const auto tile = GetWindowMember(first, member);
        aiv.BeginConsumeWindowGroupCast(message / members, static_cast<uint8_t>(message & 1UL), member,
                                        tile.actualM, tile.actualN);
    }

    __aicore__ inline void FinishConsumeWindowMessage(BlockEpilogue& aiv, const QbmmX2PerGroupTile& first,
                                                       uint32_t members, uint64_t message)
    {
        const auto tile = GetWindowMember(first, static_cast<uint32_t>(message % members));
        aiv.FinishConsumeWindowGroupCast(message / members, static_cast<uint8_t>(message & 1UL),
                                         tile.actualM, tile.actualN);
    }

    __aicore__ inline void ProcessResidentWindow(BlockEpilogue& aiv, const QbmmX2PerGroupTile& first)
    {
        const auto& mm = tilingData_->matmulTiling;
        const uint32_t members = static_cast<uint32_t>(QbmmX2PerGroupMin(
            windowM_, (mm.m - first.mOffset + mm.baseM - 1UL) / mm.baseM));
        mmadOp_.BeginResidentWindow(first, members);
        const uint64_t messages = groupCount_ * members;
        // A window has at least two messages (>=2 groups), even when its
        // final spatial tail contains only one M tile.
        for (uint64_t message = 0; message < GROUP_PAIR_DEPTH; ++message) {
            ComputeWindowMessage(first, members, message);
            FixWindowMessage(aiv, first, members, message);
        }
        uint64_t consume = 0UL;
        for (uint64_t produce = GROUP_PAIR_DEPTH; produce < messages; ++produce, ++consume) {
            BeginConsumeWindowMessage(aiv, first, members, consume);
            ComputeWindowMessage(first, members, produce);
            FinishConsumeWindowMessage(aiv, first, members, consume);
            FixWindowMessage(aiv, first, members, produce);
        }
        while (consume < messages) {
            BeginConsumeWindowMessage(aiv, first, members, consume);
            FinishConsumeWindowMessage(aiv, first, members, consume);
            ++consume;
        }
        for (uint32_t member = 0; member < members; ++member) {
            aiv.SelectWindowTile(member);
            aiv.Process(GetWindowMember(first, member));
        }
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
        mmadOp_(tile, 0UL, groupK);
        mmadOp_.FixGroupResult(tile, 0UL, aiv.GetGroupOutput(0U));
        aiv.BeginConsumeGroup(0UL, 0U, tile.actualM, tile.actualN);

        // Cube/FixPipe of group g overlaps Vector of group g-1.
        // The previous UB slot is returned after Cast finishes reading it.
        for (uint64_t group = 1UL; group < groupCount_; ++group) {
            const uint8_t slot = static_cast<uint8_t>(group & 1UL);
            groupK = GetGroupK(group, groupSizeK);
            mmadOp_(tile, group, groupK);
            mmadOp_.FixGroupResult(tile, group, aiv.GetGroupOutput(slot));
            aiv.BeginConsumeGroup(group, slot, tile.actualM, tile.actualN);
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

    __aicore__ inline void ProduceGroup(BlockEpilogue& aiv, const QbmmX2PerGroupTile& tile,
                                         uint64_t group, uint64_t groupSizeK)
    {
        const uint8_t slot = static_cast<uint8_t>(group & 1UL);
        const uint32_t groupK = GetGroupK(group, groupSizeK);
        mmadOp_(tile, group, groupK);
        mmadOp_.FixGroupResult(tile, group, aiv.GetGroupOutput(slot));
    }

    __aicore__ inline void ConsumeGroupWhileComputeNext(BlockEpilogue& aiv,
                                                         const QbmmX2PerGroupTile& tile,
                                                         uint64_t consumeGroup, uint64_t produceGroup,
                                                         uint64_t groupSizeK)
    {
        const uint8_t slot = static_cast<uint8_t>(consumeGroup & 1UL);
        aiv.BeginConsumeGroupCast(consumeGroup, slot, tile.actualM, tile.actualN);
        // Submit MMAD only; all L1 iteration paths use the same operator dispatch.
        mmadOp_(tile, produceGroup, GetGroupK(produceGroup, groupSizeK));
        aiv.FinishConsumeGroupCast(consumeGroup, slot, tile.actualM, tile.actualN);
        mmadOp_.FixGroupResult(tile, produceGroup, aiv.GetGroupOutput(slot));
    }

    __aicore__ inline void ConsumeGroup(BlockEpilogue& aiv, const QbmmX2PerGroupTile& tile,
                                         uint64_t group)
    {
        const uint8_t slot = static_cast<uint8_t>(group & 1UL);
        aiv.BeginConsumeGroup(group, slot, tile.actualM, tile.actualN);
    }

    __aicore__ inline void WaitForRingCredit(uint8_t slot)
    {
        QbmmX2PerGroupWaitCvFlag<QBMM_X2_PERGROUP_RING_VECTOR_PIPE, PIPE_FIX>(
            QBMM_X2_PERGROUP_VEC2CUBE_FLAG + slot);
    }

    __aicore__ inline void DrainRingCredits()
    {
        for (uint8_t slot = 0; slot < QBMM_X2_PERGROUP_RING_DEPTH; ++slot) {
            WaitForRingCredit(slot);
        }
    }

    const QbmmX2PerGroupTiling* tilingData_{nullptr};
    BlockMmad mmadOp_;
    BlockEpilogue epilogue_;
    uint64_t groupCount_{0};
    uint32_t windowM_{1U};
    static constexpr uint64_t GROUP_PAIR_DEPTH = 2UL;
};

} // namespace Kernel
} // namespace Gemm
} // namespace Cmct

