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
#if QBMM_X2PG_DEBUG
        const uint64_t totalTileCount = scheduler.GetTotalCnt();
        AscendC::PRINTF("[X2PG][schedule] block=%u blocks=%u totalTiles=%lu idle=%u\n",
                        static_cast<uint32_t>(blockIdx_), static_cast<uint32_t>(blockNum_), totalTileCount,
                        static_cast<uint32_t>(blockIdx_ >= totalTileCount));
#endif
        QbmmX2PerGroupTile tile{};
        while (scheduler.GetTile(tile)) {
            for (uint64_t m0Index = 0; m0Index < QBMM_X2_PERGROUP_M_SPLIT; ++m0Index) {
                const uint64_t m0Offset = m0Index * m0_;
                if (m0Offset >= tile.actualM) {
                    continue;
                }
                QbmmX2PerGroupTile halfTile = tile;
                halfTile.mOffset += m0Offset;
                halfTile.actualM = static_cast<uint32_t>(QbmmX2PerGroupMin(
                    m0_, static_cast<uint64_t>(tile.actualM) - m0Offset));
                for (uint64_t group = 0; group < groupCount_; ++group) {
                    const uint8_t slot = static_cast<uint8_t>(group & 1UL);
                    const uint64_t kOffset = group * groupSizeK;
                    const uint32_t groupK = static_cast<uint32_t>(
                        QbmmX2PerGroupMin(groupSizeK, static_cast<uint64_t>(tilingData_->matmulTiling.k) - kOffset));
                    groupMmad_.ComputeGroup(halfTile, group, groupK, aiv.GetGroupOutput(slot));
                    aiv.ConsumeGroup(m0Index, group, halfTile.actualM, halfTile.actualN);
#if QBMM_X2PG_DEBUG
                    if (blockIdx_ == 0UL && tile.batchC == 0UL && tile.mOffset == 0UL &&
                        tile.nOffset == 0UL && m0Index == 0UL && group < 3UL) {
                        AscendC::PRINTF("[X2PG][MIX group] g=%u slot=%u K=%u M=%u N=%u\n",
                                        static_cast<uint32_t>(group), static_cast<uint32_t>(slot), groupK,
                                        halfTile.actualM, halfTile.actualN);
                    }
#endif
                }
            }
            aiv.StoreTile(tile);
        }
#if QBMM_X2PG_DEBUG
        AscendC::PRINTF("[X2PG][finish begin] block=%u\n", static_cast<uint32_t>(blockIdx_));
#endif
        // Confirm final GM output writes and Vector completion before draining.
        QbmmX2PerGroupDebugFinishFence<AscendC::HardEvent::MTE3_V>(pipe_, 40U);
        DrainRingCredits();
        groupMmad_.End();
#if QBMM_X2PG_DEBUG
        AscendC::PRINTF("[X2PG][MIX done] block=%u\n", static_cast<uint32_t>(blockIdx_));
#endif
    }

    __aicore__ inline void WaitForRingCredit(uint8_t slot)
    {
        QbmmX2PerGroupWaitCvFlag<PIPE_MTE2, PIPE_FIX>(
            QBMM_X2_PERGROUP_VEC2CUBE_FLAG + slot);
    }

    __aicore__ inline void DrainRingCredits()
    {
        for (uint8_t slot = 0; slot < QBMM_X2_PERGROUP_RING_DEPTH; ++slot) {
#if QBMM_X2PG_DEBUG
            AscendC::PRINTF("[X2PG][credit drain begin] block=%u slot=%u\n",
                            static_cast<uint32_t>(blockIdx_), static_cast<uint32_t>(slot));
#endif
            WaitForRingCredit(slot);
            QbmmX2PerGroupDebugFinishFence<AscendC::HardEvent::FIX_S>(pipe_, 41U, slot);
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

