/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 */

/*!
 * \file kernel_qbmm_cube_pergroup.h
 * \brief Per-group variant of the 1952 per-channel low-level CMCT kernel.
 */
#pragma once
#include "kernel_operator_intf.h"

#include "../block/block_scheduler_qbmm.h"
#include "../utils/common_utils.h"
#include "../utils/coord_utils.h"
#include "../utils/layout_utils.h"
#include "../utils/qbmm_x2_pergroup_utils.h"
#include "../utils/quant_batch_matmul_constant.h"
#include "../utils/tuple_utils.h"

namespace Cmct {
namespace Gemm {
namespace Kernel {

template <class ProblemShape, class BlockMmad, class BlockEpilogue, class BlockScheduler>
class QuantMmBatchCubePerGroup {
public:
    static constexpr bool transA = BlockMmad::transA;
    static constexpr bool transB = BlockMmad::transB;
    using BlockMmadParams = typename BlockMmad::Params;
    using BlockEpilogueParams = typename BlockEpilogue::Params;
    using AType = typename BlockMmad::AType;
    using BType = typename BlockMmad::BType;
    using X2ScaleType = typename BlockMmad::X2ScaleType;
    using LayoutB = typename BlockMmad::LayoutB;
    static constexpr CubeFormat FormatB = TagToFormat<LayoutB>::format;
    using BlockSchedulerOp = typename Block::BlockSchedulerSelector<
        ProblemShape, typename BlockMmad::L1TileShape, typename BlockMmad::L0TileShape,
        BlockScheduler, transA, transB, AType>::SchedulerOp;
    using TupleShape = AscendC::Shape<int64_t, int64_t, int64_t>;
    using BlockShape = AscendC::Shape<int64_t, int64_t, int64_t, int64_t>;
    using BlockCoord = AscendC::Coord<int64_t, int64_t, int64_t, int64_t>;
    using BlockOffset = AscendC::Shape<int64_t, int64_t, int64_t, int64_t, int64_t, int64_t>;
    using CoordClass = Coordinate<transA, transB, CubeFormat::ND, FormatB, CubeFormat::ND>;
    using BlockSchedulerParams = typename BlockSchedulerOp::Params;

    struct QBMMTiling {
        uint32_t batchA1, batchA2, batchA3, batchA4;
        uint32_t batchB1, batchB2, batchB3, batchB4;
        uint32_t batchC1, batchC2, batchC3, batchC4;
        uint32_t biasThreeDim;
        uint32_t kAL1, kBL1, scaleKL1, nBufferNum;
        uint32_t baseM, baseN, baseK;
        uint32_t dbL0C;
        uint32_t groupSizeK;
    };

    struct Params {
        ProblemShape problemShape;
        BlockMmadParams mmadParams;
        BlockEpilogueParams epilogueParams;
        BlockSchedulerParams schParams;
        QBMMTiling qbmmParams;
    };

    __aicore__ inline void operator()(const Params& params, AscendC::TPipe* pipe)
    {
        Init(params);
#if !QBMM_X2_PERGROUP_PROFILE_VECTOR_ONLY
        TupleShape problemShape{params.problemShape.m, params.problemShape.n, params.problemShape.k};
        BlockShape l0TileShape{params.qbmmParams.baseM, params.qbmmParams.baseN,
                               params.qbmmParams.baseK, 0};
        mmadOp_.Init(problemShape, l0TileShape, params.qbmmParams.kAL1, params.qbmmParams.kBL1,
                      params.qbmmParams.scaleKL1, params.qbmmParams.nBufferNum,
                      QuantBatchMatmul::QuantMode::PERGROUP_MODE,
                     params.qbmmParams.dbL0C > 1U, params.qbmmParams.groupSizeK, pipe);
#endif
        BlockSchedulerOp scheduler(params.problemShape, params.schParams);
        epilogueOp_.Init(params.epilogueParams, &perGroupTiling_, pipe);
        epilogueOp_.BeginProcess();
        if (params.problemShape.b == 1) {
            ProcessSingleBatch(params, scheduler, 0UL, true);
        } else {
            ProcessWithBatch(params, scheduler);
        }
#if !QBMM_X2_PERGROUP_PROFILE_VECTOR_ONLY
        WaitAllRingCredits();
#endif
        epilogueOp_.EndProcess();
    }

private:
    __aicore__ inline void Init(const Params& params)
    {
        aGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ AType*>(params.mmadParams.aGmAddr));
        bGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ BType*>(params.mmadParams.bGmAddr));
        x2ScaleGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ X2ScaleType*>(params.mmadParams.x2ScaleGmAddr));
        perGroupTiling_.matmulTiling = {
            static_cast<uint64_t>(params.problemShape.m), static_cast<uint64_t>(params.problemShape.n),
            static_cast<uint64_t>(params.problemShape.k), params.qbmmParams.baseM, params.qbmmParams.baseN,
            params.qbmmParams.baseK, params.qbmmParams.kAL1, params.qbmmParams.kBL1,
            params.qbmmParams.scaleKL1, static_cast<uint8_t>(params.qbmmParams.dbL0C)};
        perGroupTiling_.params = {
            params.qbmmParams.batchA1, params.qbmmParams.batchA2,
            params.qbmmParams.batchA3, params.qbmmParams.batchA4,
            params.qbmmParams.batchB1, params.qbmmParams.batchB2,
            params.qbmmParams.batchB3, params.qbmmParams.batchB4,
            params.qbmmParams.batchC1, params.qbmmParams.batchC2,
            params.qbmmParams.batchC3, params.qbmmParams.batchC4,
            static_cast<uint64_t>(params.problemShape.b), params.qbmmParams.groupSizeK,
            params.qbmmParams.biasThreeDim};
        groupCount_ = CeilDiv(static_cast<uint64_t>(params.problemShape.k), params.qbmmParams.groupSizeK);
    }

    // This is intentionally kept structurally identical to QuantMmBatchCube's
    // broadcast-batch walk. Only the tile consumer differs.
    __aicore__ inline void ProcessWithBatch(const Params& params, BlockSchedulerOp& scheduler)
    {
        uint64_t c34 = static_cast<uint64_t>(params.qbmmParams.batchC3) * params.qbmmParams.batchC4;
        uint64_t c234 = params.qbmmParams.batchC2 * c34;
        uint64_t b34 = static_cast<uint64_t>(params.qbmmParams.batchB3) * params.qbmmParams.batchB4;
        uint64_t b234 = params.qbmmParams.batchB2 * b34;
        uint64_t a34 = static_cast<uint64_t>(params.qbmmParams.batchA3) * params.qbmmParams.batchA4;
        uint64_t a234 = params.qbmmParams.batchA2 * a34;
        uint32_t a1c1 = params.qbmmParams.batchA1 / params.qbmmParams.batchC1;
        uint32_t a2c2 = params.qbmmParams.batchA2 / params.qbmmParams.batchC2;
        uint32_t a3c3 = params.qbmmParams.batchA3 / params.qbmmParams.batchC3;
        uint32_t a4c4 = params.qbmmParams.batchA4 / params.qbmmParams.batchC4;
        uint32_t b1c1 = params.qbmmParams.batchB1 / params.qbmmParams.batchC1;
        uint32_t b2c2 = params.qbmmParams.batchB2 / params.qbmmParams.batchC2;
        uint32_t b3c3 = params.qbmmParams.batchB3 / params.qbmmParams.batchC3;
        uint32_t b4c4 = params.qbmmParams.batchB4 / params.qbmmParams.batchC4;
        uint64_t c1Offset = 0UL, a1Offset = 0UL, b1Offset = 0UL, currentBatch = 1UL;
        uint64_t total = scheduler.GetTotalCnt() * params.problemShape.b;
        uint64_t nonTail = total / AscendC::GetBlockNum() * AscendC::GetBlockNum();
        for (uint64_t c1 = 0; c1 < params.qbmmParams.batchC1; ++c1) {
            uint64_t c2Offset = c1Offset, a2Offset = a1Offset, b2Offset = b1Offset;
            for (uint64_t c2 = 0; c2 < params.qbmmParams.batchC2; ++c2) {
                uint64_t c3Offset = c2Offset, a3Offset = a2Offset, b3Offset = b2Offset;
                for (uint64_t c3 = 0; c3 < params.qbmmParams.batchC3; ++c3) {
                    batchCOffset_ = c3Offset;
                    batchAOffset_ = a3Offset;
                    batchBOffset_ = b3Offset;
                    for (uint64_t c4 = 0; c4 < params.qbmmParams.batchC4; ++c4) {
                        ProcessSingleBatch(params, scheduler, params.problemShape.b - currentBatch,
                                           currentBatch * scheduler.GetTotalCnt() > nonTail);
                        ++currentBatch;
                        ++batchCOffset_;
                        batchAOffset_ += a4c4;
                        batchBOffset_ += b4c4;
                    }
                    c3Offset += params.qbmmParams.batchC4;
                    a3Offset += params.qbmmParams.batchA4 * static_cast<uint64_t>(a3c3);
                    b3Offset += params.qbmmParams.batchB4 * static_cast<uint64_t>(b3c3);
                }
                c2Offset += c34;
                a2Offset += a34 * a2c2;
                b2Offset += b34 * b2c2;
            }
            c1Offset += c234;
            a1Offset += a234 * a1c1;
            b1Offset += b234 * b1c1;
        }
    }

    __aicore__ inline void ProcessSingleBatch(const Params& params, BlockSchedulerOp& scheduler,
                                               uint64_t restBatch, bool isTailRound)
    {
        CoordClass coord(params.problemShape.m, params.problemShape.n, params.problemShape.k,
                         params.qbmmParams.baseM, params.qbmmParams.baseN, params.qbmmParams.baseK);
        BlockCoord blockIdx;
        bool hasTailSplit = params.schParams.mTailTile > 1 || params.schParams.nTailTile > 1;
        if (hasTailSplit &&
            (needUpdateTail_ ||
             (isTailRound && ((scheduler.GetEndBlockIdx() + 1) + restBatch * scheduler.GetTotalCnt()) *
                                     params.schParams.mTailTile * params.schParams.nTailTile <=
                                 AscendC::GetBlockNum()))) {
            needUpdateTail_ = true;
            scheduler.UpdateTailTile(params.schParams.mTailTile, params.schParams.nTailTile);
        }
        while (scheduler.GetTileIdx(blockIdx)) {
            BlockShape shape = scheduler.template GetBlockShape<QuantBatchMatmul::QuantMode::DEFAULT,
                                                                   QuantBatchMatmul::QuantMode::DEFAULT,
                                                                   FormatB>(blockIdx);
            if (Get<MNK_M>(shape) <= 0 || Get<MNK_N>(shape) <= 0) {
                return;
            }
            auto loadBalanceInfo = scheduler.GetLoadBalanceInfo();
            BlockOffset offset = coord.template GetQuantOffset<QuantBatchMatmul::QuantMode::DEFAULT, AType, true>(
                Get<QuantBatchMatmul::IDX_M_TILEIDX>(blockIdx),
                Get<QuantBatchMatmul::IDX_N_TILEIDX>(blockIdx),
                Get<QuantBatchMatmul::IDX_M_TAIL_SPLIT_TILEIDX>(shape),
                Get<QuantBatchMatmul::IDX_N_TAIL_SPLIT_TILEIDX>(shape), loadBalanceInfo);
            uint64_t mOffset = Get<QuantBatchMatmul::IDX_A_OFFSET>(offset) /
                               static_cast<uint64_t>(params.problemShape.k);
            uint64_t nOffset = Get<QuantBatchMatmul::IDX_C_OFFSET>(offset) -
                               mOffset * static_cast<uint64_t>(params.problemShape.n);
            QbmmX2PerGroupTile tile{batchAOffset_, batchBOffset_, batchCOffset_, mOffset, nOffset,
                                    static_cast<uint32_t>(Get<MNK_M>(shape)),
                                    static_cast<uint32_t>(Get<MNK_N>(shape))};
            ProcessTile(tile, params.qbmmParams.groupSizeK);
        }
        scheduler.UpdateNextBatchBlockRoundParams();
    }

    __aicore__ inline void ProcessTile(const QbmmX2PerGroupTile& tile, uint64_t groupSizeK)
    {
#if QBMM_X2_PERGROUP_PROFILE_VECTOR_ONLY
        epilogueOp_.ProcessVectorOnlyTile(tile, groupCount_);
#else
#if QBMM_X2_PERGROUP_L0_M128
        if (epilogueOp_.UseSingleUbM128()) {
            ProcessTileSingleUbM128(tile, groupSizeK);
            return;
        }
        if (tile.actualM > MAX_FIX_M) {
            ProcessTileSplitM(tile, groupSizeK);
            return;
        }
#endif
#if QBMM_X2_PERGROUP_GROUP_PAIR_PIPELINE
        if (groupCount_ >= GROUP_PAIR_DEPTH &&
            perGroupTiling_.matmulTiling.dbL0C == QBMM_X2_PERGROUP_RING_DEPTH) {
            ProcessTileRollingGroupWindow(tile, groupSizeK);
            return;
        }
#endif
        ProcessTileGroupByGroup(tile, groupSizeK);
#endif
    }

#if !QBMM_X2_PERGROUP_PROFILE_VECTOR_ONLY
#if QBMM_X2_PERGROUP_L0_M128
    __aicore__ inline void ProcessTileSingleUbM128(const QbmmX2PerGroupTile& tile,
                                                   uint64_t groupSizeK)
    {
        if (groupCount_ == 0UL) {
            return;
        }
#if QBMM_X2_PERGROUP_SINGLE_UB_L0C_ROLLING
        if (perGroupTiling_.matmulTiling.dbL0C == GROUP_PAIR_DEPTH) {
            ProcessTileSingleUbM128Rolling(tile, groupSizeK);
            return;
        }
#endif
        typename BlockMmad::GroupContext previousContext;
        mmadOp_.ComputeGroupMmad(aGlobal_, bGlobal_, x2ScaleGlobal_, tile, 0UL,
                                 GetGroupK(0UL, groupSizeK), previousContext);
        mmadOp_.FixGroupResultSlice(epilogueOp_.GetGroupOutput(0U), tile, previousContext,
                                    0U, tile.actualM, 0U, true, true);
        for (uint64_t group = 1UL; group < groupCount_; ++group) {
            typename BlockMmad::GroupContext currentContext;
#if QBMM_X2_PERGROUP_EARLY_RING_RELEASE
            epilogueOp_.BeginConsumeGroupCast(group - 1UL, 0U, 0U,
                                               tile.actualM, tile.actualN);
#endif
            mmadOp_.ComputeGroupMmad(aGlobal_, bGlobal_, x2ScaleGlobal_, tile, group,
                                     GetGroupK(group, groupSizeK), currentContext);
#if QBMM_X2_PERGROUP_EARLY_RING_RELEASE
            epilogueOp_.FinishConsumeGroupCast(group - 1UL, 0U, 0U,
                                                tile.actualM, tile.actualN);
#else
            epilogueOp_.BeginConsumeGroup(group - 1UL, 0U, tile.actualM, tile.actualN);
            epilogueOp_.EndConsumeGroup(0U);
#endif
            mmadOp_.FixGroupResultSlice(epilogueOp_.GetGroupOutput(0U), tile, currentContext,
                                        0U, tile.actualM, 0U, true, true);
        }
        epilogueOp_.BeginConsumeGroup(groupCount_ - 1UL, 0U, tile.actualM, tile.actualN);
        epilogueOp_.EndConsumeGroup(0U);
        epilogueOp_.StoreTile(tile);
    }

#if QBMM_X2_PERGROUP_SINGLE_UB_L0C_ROLLING
    __aicore__ inline void ProcessTileSingleUbM128Rolling(const QbmmX2PerGroupTile& tile,
                                                          uint64_t groupSizeK)
    {
        typename BlockMmad::GroupContext contexts[GROUP_PAIR_DEPTH];

        // Prime group 0 into C1/UB. The enabled path below then fills the
        // alternate C1 half before consuming that UB result and keeps one
        // computed group between Cube and FixPipe. The two C1 halves make
        // MMAD(group) independent from FixPipe(group - 1).
        ComputeSingleUbGroup(tile, 0UL, groupSizeK, contexts[0]);
        FixSingleUbGroup(tile, contexts[0]);

#if QBMM_X2_PERGROUP_SINGLE_UB_EARLY_CONSUME
        if (groupCount_ == 1UL) {
            ConsumeSingleUbGroup(tile, 0UL);
            epilogueOp_.StoreTile(tile);
            return;
        }

        // Fill the alternate C1 half before consuming group 0. This is the
        // missing FixPipe/Cube overlap in the former schedule:
        //   MMAD(0) -> FIX(0) || MMAD(1)
        // Thereafter keep one computed-but-not-fixed group between Cube and
        // FixPipe. V(group - 2) releases the single UB slot while MMAD(group)
        // refills the C1 half released by FIX(group - 2); FIX(group - 1) then
        // drains the other C1 half into that UB slot.
        ComputeSingleUbGroup(tile, 1UL, groupSizeK, contexts[1]);
        for (uint64_t group = GROUP_PAIR_DEPTH; group < groupCount_; ++group) {
            const uint64_t consumeGroup = group - GROUP_PAIR_DEPTH;
            const uint64_t fixGroup = group - 1UL;
            const uint8_t computeContextId =
                static_cast<uint8_t>(group & (GROUP_PAIR_DEPTH - 1UL));
            const uint8_t fixContextId =
                static_cast<uint8_t>(fixGroup & (GROUP_PAIR_DEPTH - 1UL));
#if QBMM_X2_PERGROUP_EARLY_RING_RELEASE
            epilogueOp_.BeginConsumeGroupCast(consumeGroup, 0U, 0U,
                                               tile.actualM, tile.actualN);
#endif
            ComputeSingleUbGroup(tile, group, groupSizeK, contexts[computeContextId]);
#if QBMM_X2_PERGROUP_EARLY_RING_RELEASE
            epilogueOp_.FinishConsumeGroupCast(consumeGroup, 0U, 0U,
                                                tile.actualM, tile.actualN);
#else
            ConsumeSingleUbGroup(tile, consumeGroup);
#endif
            FixSingleUbGroup(tile, contexts[fixContextId]);
        }

        // Drain the one-group C1 lead. The Vector credit for the penultimate
        // group is queued before FIX(last), so their pipelines still overlap.
        ConsumeSingleUbGroup(tile, groupCount_ - GROUP_PAIR_DEPTH);
        FixSingleUbGroup(
            tile, contexts[(groupCount_ - 1UL) & (GROUP_PAIR_DEPTH - 1UL)]);
        ConsumeSingleUbGroup(tile, groupCount_ - 1UL);
#else
        uint64_t nextCompute = 1UL;
        for (; nextCompute < groupCount_ && nextCompute <= GROUP_PAIR_DEPTH; ++nextCompute) {
            ComputeSingleUbGroup(tile, nextCompute, groupSizeK,
                                 contexts[nextCompute & (GROUP_PAIR_DEPTH - 1UL)]);
        }

        uint64_t nextConsume = 0UL;
        uint64_t nextFix = 1UL;
        while (nextFix < groupCount_) {
            ConsumeSingleUbGroup(tile, nextConsume);
            FixSingleUbGroup(tile, contexts[nextFix & (GROUP_PAIR_DEPTH - 1UL)]);
            ++nextConsume;
            ++nextFix;
            if (nextCompute < groupCount_) {
                ComputeSingleUbGroup(tile, nextCompute, groupSizeK,
                                     contexts[nextCompute & (GROUP_PAIR_DEPTH - 1UL)]);
                ++nextCompute;
            }
        }
        ConsumeSingleUbGroup(tile, nextConsume);
#endif
        epilogueOp_.StoreTile(tile);
    }

    __aicore__ inline void ComputeSingleUbGroup(const QbmmX2PerGroupTile& tile,
                                                uint64_t group, uint64_t groupSizeK,
                                                typename BlockMmad::GroupContext& context)
    {
        mmadOp_.ComputeGroupMmad(aGlobal_, bGlobal_, x2ScaleGlobal_, tile, group,
                                 GetGroupK(group, groupSizeK), context);
    }

    __aicore__ inline void FixSingleUbGroup(
        const QbmmX2PerGroupTile& tile, const typename BlockMmad::GroupContext& context)
    {
        mmadOp_.FixGroupResultSlice(epilogueOp_.GetGroupOutput(0U), tile, context,
                                    0U, tile.actualM, 0U, true, true);
    }

    __aicore__ inline void ConsumeSingleUbGroup(const QbmmX2PerGroupTile& tile,
                                                uint64_t group)
    {
        epilogueOp_.BeginConsumeGroup(group, 0U, tile.actualM, tile.actualN);
        epilogueOp_.EndConsumeGroup(0U);
    }
#endif

    __aicore__ inline void FixGroupSlices(const QbmmX2PerGroupTile& tile,
                                          const typename BlockMmad::GroupContext& context)
    {
        const uint32_t processM = tile.actualM;
        // Balance the two FixPipe/Vector slots; processM is in (64, 128], so
        // both slices fit the 64-row UB slot and differ by at most one row.
        const uint32_t firstM = (processM + 1U) >> 1U;
        for (uint8_t slot = 0U; slot < QBMM_X2_PERGROUP_RING_DEPTH; ++slot) {
            const uint32_t mOffset = slot == 0U ? 0U : firstM;
            const uint32_t actualM = slot == 0U ? firstM : processM - firstM;
            const bool firstSlice = slot == 0U;
            const bool lastSlice = slot + 1U == QBMM_X2_PERGROUP_RING_DEPTH;
            mmadOp_.FixGroupResultSlice(epilogueOp_.GetGroupOutput(slot), tile, context,
                                        mOffset, actualM, slot, firstSlice, lastSlice);
        }
    }

    __aicore__ inline void ConsumeGroupSlices(const QbmmX2PerGroupTile& tile,
                                              uint64_t group)
    {
        const uint32_t processM = tile.actualM;
        // Mirror the producer partition exactly so each slot is accumulated
        // into the matching full-M destination rows.
        const uint32_t firstM = (processM + 1U) >> 1U;
        for (uint8_t slot = 0U; slot < QBMM_X2_PERGROUP_RING_DEPTH; ++slot) {
            const uint32_t mOffset = slot == 0U ? 0U : firstM;
            const uint32_t actualM = slot == 0U ? firstM : processM - firstM;
            epilogueOp_.BeginConsumeGroupSlice(group, slot, mOffset, actualM, tile.actualN);
            epilogueOp_.EndConsumeGroup(slot);
        }
    }

    __aicore__ inline void ProcessTileSplitM(const QbmmX2PerGroupTile& tile,
                                             uint64_t groupSizeK)
    {
        typename BlockMmad::GroupContext firstContext;
        if (groupCount_ == 0UL) {
            return;
        }
        // Fill both 64-row UB slots from one complete-M L0C result. With two
        // C1 halves, the next group's MMAD can run while the prior group's two
        // FixPipe slices drain; Vector then consumes the prior UB pair while
        // Cube continues on the alternate C1 half.
        mmadOp_.ComputeGroupMmad(aGlobal_, bGlobal_, x2ScaleGlobal_, tile, 0UL,
                                 GetGroupK(0UL, groupSizeK), firstContext);
        FixGroupSlices(tile, firstContext);
        for (uint64_t group = 1UL; group < groupCount_; ++group) {
            typename BlockMmad::GroupContext currentContext;
            mmadOp_.ComputeGroupMmad(aGlobal_, bGlobal_, x2ScaleGlobal_, tile, group,
                                     GetGroupK(group, groupSizeK), currentContext);
            ConsumeGroupSlices(tile, group - 1UL);
            FixGroupSlices(tile, currentContext);
        }
        ConsumeGroupSlices(tile, groupCount_ - 1UL);
        epilogueOp_.StoreTile(tile);
    }
#endif

    __aicore__ inline uint32_t GetGroupK(uint64_t group, uint64_t groupSizeK) const
    {
        const uint64_t kOffset = group * groupSizeK;
        return static_cast<uint32_t>(QbmmX2PerGroupMin(
            groupSizeK, perGroupTiling_.matmulTiling.k - kOffset));
    }

    __aicore__ inline void ProcessTileGroupByGroup(const QbmmX2PerGroupTile& tile,
                                                   uint64_t groupSizeK)
    {
        for (uint64_t group = 0; group < groupCount_; ++group) {
            uint8_t slot = static_cast<uint8_t>(group & 1UL);
            uint32_t groupK = GetGroupK(group, groupSizeK);
            mmadOp_(aGlobal_, bGlobal_, x2ScaleGlobal_, epilogueOp_.GetGroupOutput(slot),
                     tile, group, groupK);
            if (group != 0UL) {
                epilogueOp_.EndConsumeGroup(static_cast<uint8_t>((group - 1UL) & 1UL));
            }
            epilogueOp_.BeginConsumeGroup(group, slot, tile.actualM, tile.actualN);
        }
        if (groupCount_ != 0UL) {
            epilogueOp_.EndConsumeGroup(static_cast<uint8_t>((groupCount_ - 1UL) & 1UL));
            epilogueOp_.StoreTile(tile);
        }
    }

#if QBMM_X2_PERGROUP_GROUP_PAIR_PIPELINE
    __aicore__ inline void ProduceGroup(const QbmmX2PerGroupTile& tile, uint64_t group,
                                        uint64_t groupSizeK)
    {
        const uint8_t slot = static_cast<uint8_t>(group & 1UL);
        mmadOp_(aGlobal_, bGlobal_, x2ScaleGlobal_, epilogueOp_.GetGroupOutput(slot),
                 tile, group, GetGroupK(group, groupSizeK));
    }

    __aicore__ inline void ConsumeGroup(const QbmmX2PerGroupTile& tile, uint64_t group)
    {
        const uint8_t slot = static_cast<uint8_t>(group & 1UL);
        epilogueOp_.BeginConsumeGroup(group, slot, tile.actualM, tile.actualN);
        epilogueOp_.EndConsumeGroup(slot);
    }

#if QBMM_X2_PERGROUP_EARLY_RING_RELEASE
    __aicore__ inline void ConsumeGroupWhileComputeNext(const QbmmX2PerGroupTile& tile,
                                                        uint64_t consumeGroup,
                                                        uint64_t produceGroup,
                                                        uint64_t groupSizeK)
    {
        const uint8_t consumeSlot = static_cast<uint8_t>(consumeGroup & 1UL);
        const uint8_t produceSlot = static_cast<uint8_t>(produceGroup & 1UL);
        epilogueOp_.BeginConsumeGroupCast(
            consumeGroup, consumeSlot, 0U, tile.actualM, tile.actualN);
        typename BlockMmad::GroupContext context;
        mmadOp_.ComputeGroupMmad(aGlobal_, bGlobal_, x2ScaleGlobal_, tile,
                                 produceGroup, GetGroupK(produceGroup, groupSizeK), context);
        epilogueOp_.FinishConsumeGroupCast(
            consumeGroup, consumeSlot, 0U, tile.actualM, tile.actualN);
        mmadOp_.FixGroupResult(epilogueOp_.GetGroupOutput(produceSlot), tile, context);
    }
#endif

    __aicore__ inline void ProcessTileRollingGroupWindow(const QbmmX2PerGroupTile& tile,
                                                         uint64_t groupSizeK)
    {
        for (uint64_t group = 0UL; group < GROUP_PAIR_DEPTH; ++group) {
            ProduceGroup(tile, group, groupSizeK);
        }

        uint64_t consumeGroup = 0UL;
        for (uint64_t produceGroup = GROUP_PAIR_DEPTH; produceGroup < groupCount_; ++produceGroup) {
#if QBMM_X2_PERGROUP_EARLY_RING_RELEASE
            ConsumeGroupWhileComputeNext(tile, consumeGroup, produceGroup, groupSizeK);
#else
            ConsumeGroup(tile, consumeGroup);
            ProduceGroup(tile, produceGroup, groupSizeK);
#endif
            ++consumeGroup;
        }
        while (consumeGroup < groupCount_) {
            ConsumeGroup(tile, consumeGroup);
            ++consumeGroup;
        }
        epilogueOp_.StoreTile(tile);
    }
#endif

    __aicore__ inline void WaitAllRingCredits()
    {
        for (uint8_t slot = 0; slot < epilogueOp_.GetRingDepth(); ++slot) {
            QbmmX2PerGroupWaitCvFlag<QBMM_X2_PERGROUP_RING_VECTOR_PIPE, PIPE_FIX>(
                QBMM_X2_PERGROUP_VEC2CUBE_FLAG + slot);
        }
    }

    BlockMmad mmadOp_;
#endif
    BlockEpilogue epilogueOp_;
    QbmmX2PerGroupTiling perGroupTiling_{};
    AscendC::GlobalTensor<AType> aGlobal_;
    AscendC::GlobalTensor<BType> bGlobal_;
    AscendC::GlobalTensor<X2ScaleType> x2ScaleGlobal_;
    uint64_t groupCount_{0UL};
    uint64_t batchCOffset_{0UL}, batchAOffset_{0UL}, batchBOffset_{0UL};
    bool needUpdateTail_{false};
    static constexpr uint64_t GROUP_PAIR_DEPTH = 2UL;
    static constexpr uint64_t MAX_FIX_M = 64UL;
};

} // namespace Kernel
} // namespace Gemm
} // namespace Cmct
