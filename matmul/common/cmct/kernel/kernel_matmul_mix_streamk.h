/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root directory of the software repository for the full text of the License.
 */

/*!
 * \file kernel_matmul_mix_streamk.h
 * \brief Two-phase StreamK kernel for ADD/MUL + x3 (Mix path) covering both DP and SK tiles.
 *
 *        Phase 1 (AIC): every tile fixpipes its L0C fp32 result (NoQuant) into a workspace GM
 *        slot keyed by the tile coord. DP tiles write 1 slot, SK tiles write skKTileNum slots.
 *        The scheduler round-robin assignment (tileIdx = curBlockIdx + loop*usedCoreNum) and the
 *        SK-preload swap (tmpTileIdx) are inherited from the original SK kernel unchanged; only
 *        the CopyOut destination changes (coord-keyed workspace slot).
 *
 *        Barrier: all AIC CrossCoreSetFlag<AIC_SYNC_AIV_FLAG=8> after their loop; all AIV
 *        CrossCoreWaitFlag<8> + SyncAll before reading.
 *
 *        Phase 2 (AIV): enumerate mn tiles (mnIdx = aivBlockIdx + loop*aicNum). For each mn tile
 *        read its kCnt workspace slices, K-accumulate (SK has skKTileNum slices), fuse with x3
 *        (Add/Mul) once, and write the result to GM. DP tile kCnt=1, SK tile kCnt=skKTileNum.
 */

#pragma once


#define ASCENDC_CUBE_ONLY
#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif
#include "lib/matmul_intf.h"

#include "../utils/common_utils.h"
#include "../utils/layout_utils.h"
#include "../utils/tuple_utils.h"
#include "../utils/coord_utils.h"
#include "../utils/tensor_utils.h"
#include "../utils/status_utils.h"
#include "../block/block_mmad_mix_streamk.h"
#include "../block/block_mmad_builder.h"
#include "../epilogue/block_epilogue_streamk_mix_fusion.h"
#include "../epilogue/block_epilogue_empty.h"
#include "../epilogue/fusion/fusion_add.h"
#include "../epilogue/fusion/fusion_mul.h"
#include "../epilogue/fusion/default_fusion_op.h"
#include "../block/block_scheduler_utils.h"
#include "../block/block_scheduler_policy.h"

namespace Cmct {
namespace Gemm {
namespace Kernel {

template <class ProblemShape_, class BlockMmadBuilder_, class BlockEpilogue_, class BlockScheduler_,
          uint64_t FUSED_OP_TYPE_ = 0, class OutType_ = void, class MmOutType_ = OutType_,
          class FusedEpilogue_ = Block::BlockEpilogueEmpty, typename Enable_ = void>
class KernelMatmulMixStreamK {
    static_assert(AscendC::Std::always_false_v<BlockEpilogue_>,
                  "KernelMatmulMixStreamK is not implemented for this BlockEpilogue");
};

template <class ProblemShape_, class BlockMmadBuilder_, class BlockEpilogue_, class BlockScheduler_,
          uint64_t FUSED_OP_TYPE_, class OutType_, class MmOutType_, class FusedEpilogue_>
class KernelMatmulMixStreamK<
    ProblemShape_, BlockMmadBuilder_, BlockEpilogue_, BlockScheduler_, FUSED_OP_TYPE_, OutType_, MmOutType_,
    FusedEpilogue_,
    AscendC::Std::enable_if_t<
        AscendC::Std::is_base_of_v<Block::BlockEpilogueStreamKMixFusionBase, BlockEpilogue_>>> {
public:
    __aicore__ inline KernelMatmulMixStreamK() {}
    __aicore__ inline ~KernelMatmulMixStreamK() {}

    using BlockMmadBuilder = BlockMmadBuilder_;
    using ProblemShape = ProblemShape_;
    using BlockScheduler = BlockScheduler_;
    using BlockEpilogue = BlockEpilogue_;
    using FusedEpilogue = FusedEpilogue_;
    using OutType = OutType_;
    using MmOutType = MmOutType_;
    static constexpr uint64_t FUSED_OP_TYPE = FUSED_OP_TYPE_;

    static constexpr bool transA = BlockMmadBuilder::transA;
    static constexpr bool transB = BlockMmadBuilder::transB;
    using BlockSchedulerOp = typename Block::BlockSchedulerSelector<
        ProblemShape, typename BlockMmadBuilder::L1TileShape, typename BlockMmadBuilder::L0TileShape, BlockScheduler,
        transA, transB>::SchedulerOp;
    using BlockMmadOp = typename BlockMmadBuilder::BlockMmadOp;
    using BlockMmadArguments = typename BlockMmadBuilder::Arguments;
    using BlockMmadParams = typename BlockMmadBuilder::Params;
    using BlockSchedulerParams = typename BlockSchedulerOp::Params;
    using AType = typename BlockMmadBuilder::AType;
    using BType = typename BlockMmadBuilder::BType;
    using CType = typename BlockMmadBuilder::CType;
    using BiasType = typename BlockMmadBuilder::BiasType;
    using TupleShape = AscendC::Shape<int64_t, int64_t, int64_t, int64_t>;
    using BlockShape = AscendC::Shape<int64_t, int64_t, int64_t, int64_t>;
    using BlockCoord = AscendC::Coord<int64_t, int64_t, int64_t, int64_t>;

    AscendC::GlobalTensor<AType> aGlobal_;
    AscendC::GlobalTensor<BType> bGlobal_;
    AscendC::GlobalTensor<CType> cGlobal_;
    AscendC::GlobalTensor<BiasType> biasGlobal_;
    AscendC::GlobalTensor<float> workspaceGlobal_;

    int64_t m_ = 0;
    int64_t n_ = 0;
    int64_t k_ = 0;
    int64_t usedCoreNum_ = 0;

    TupleShape problemShape_{};
    bool isBias_ = false;

    constexpr static uint16_t AIC_SYNC_AIV_MODE_4 = 4;
    constexpr static uint16_t AIC_SYNC_AIV_FLAG = 8;
    constexpr static uint16_t FLAG_ID_MAX = 16;
    constexpr static uint16_t BLOCK_BASE_M = 256;
    constexpr static uint16_t BLOCK_BASE_N = 256;
    constexpr static uint64_t SLOT_ELEMS = static_cast<uint64_t>(BLOCK_BASE_M) * static_cast<uint64_t>(BLOCK_BASE_N);

    struct EpilogueArgs {
        GM_ADDR cGmAddr{nullptr};
        GM_ADDR x3GmAddr{nullptr};
        GM_ADDR workspaceGmAddr{nullptr};
        bool x3BatchBroadcast{false};
        uint64_t x3M{0};
    };

    struct Arguments {
        ProblemShape problemShape;
        BlockMmadArguments mmadArgs;
        EpilogueArgs epilogueArgs;
        Arguments() = default;
    };

    using BlockEpilogueParams = typename BlockEpilogue::Params;

    struct Params {
        ProblemShape problemShape;
        BlockMmadParams mmadParams;
        EpilogueArgs epilogueArgs;
        BlockSchedulerParams schParams;
        Params() = default;
    };

    __aicore__ inline static TupleShape ToShapeTuple(ProblemShape const& shape)
    {
        return {shape.m, shape.n, shape.k, shape.b};
    }

    __aicore__ inline void Init(Params const& params)
    {
        problemShape_ = ToShapeTuple(params.problemShape);
        BlockMmadParams blockMmadParams_ = params.mmadParams;
        m_ = Get<MNK_M>(problemShape_);
        n_ = Get<MNK_N>(problemShape_);
        k_ = Get<MNK_K>(problemShape_);
        usedCoreNum_ = params.schParams.tilingData->usedCoreNum;
        aGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ AType*>(blockMmadParams_.aGmAddr));
        bGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ BType*>(blockMmadParams_.bGmAddr));
        cGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ CType*>(blockMmadParams_.cGmAddr));
        workspaceGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(params.epilogueArgs.workspaceGmAddr));
        if (blockMmadParams_.biasGmAddr != nullptr) {
            isBias_ = true;
            biasGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ BiasType*>(blockMmadParams_.biasGmAddr));
        }
    }

    // Workspace slot (float element offset) for coord (m,n,b,k).
    __aicore__ inline uint64_t SlotOffset(int64_t mT, int64_t nT, int64_t bT, int64_t kT, int64_t mTileNum,
                                          int64_t nTileNum, int64_t skKTileNum)
    {
        uint64_t slot = (static_cast<uint64_t>(bT) * static_cast<uint64_t>(nTileNum) + static_cast<uint64_t>(nT)) *
                        static_cast<uint64_t>(mTileNum) + static_cast<uint64_t>(mT);
        slot = slot * static_cast<uint64_t>(skKTileNum) + static_cast<uint64_t>(kT);
        return slot * SLOT_ELEMS;
    }

    __aicore__ inline void Run(Params const& params)
    {
        Init(params);
        bool isFp32 = AscendC::IsSameType<CType, float>::value;
        bool isNdFormat = BlockMmadBuilder::formatB == CubeFormat::ND;
        BlockSchedulerOp bs(params.problemShape, params.schParams, isFp32, isNdFormat);
        TupleShape tileL1 = bs.GetTileL1Shape();
        int64_t mL1 = Get<MNK_M>(tileL1);
        int64_t nL1 = Get<MNK_N>(tileL1);
        int64_t mTileNum = Get<MNK_M>(bs.GetMNKTileNum());
        int64_t nTileNum = Get<MNK_N>(bs.GetMNKTileNum());
        int64_t skKTileNum = Get<MNK_K>(bs.GetMNKTileNum());
        int64_t batchNum = Get<MNK_B>(bs.GetMNKTileNum());
        int64_t tileNum = bs.GetTotalTileNum();
        int64_t mnTileNum = bs.GetMnTileNum();

        int64_t curBlockIdx = AscendC::GetBlockIdx();
        int64_t blockNum = AscendC::GetBlockNum();
        // AIC/AIV pairing: one block = 1 AIC + TaskRation AIV. We do NOT early-return AIV
        // sub-blocks here: AivPhase calls SyncAll(), which requires EVERY AIV core (including
        // sub-block > 0) to arrive. Returning early would deadlock SyncAll -> aicore timeout.
        // AivPhase itself gates the mn-tile loop on sub-block == 0.
        if ASCEND_IS_AIV {
            curBlockIdx /= AscendC::GetTaskRation();
        }

        TupleShape tileL0 = bs.GetTileL0Shape();
        int64_t isHf32 = bs.GetHf32Flag();
        if (isHf32) {
            AscendC::SetHF32Mode(1);
            AscendC::SetHF32TransMode(1);
        }
        SetMMLayoutTransform(true); // copy out with nfirst, cube fixpipe NZ2ND into workspace.

        if ASCEND_IS_AIC {
            AicPhase(bs, tileL1, tileL0, mTileNum, nTileNum, skKTileNum, mnTileNum);
        }
        if ASCEND_IS_AIV {
            AivPhase(params, bs, tileL1, mTileNum, nTileNum, skKTileNum, batchNum, mnTileNum);
        }

        SetMMLayoutTransform(false);
        if (isHf32) {
            AscendC::SetHF32Mode(0);
            AscendC::SetHF32TransMode(0);
        }
    }

    // Phase 1: AIC enumerates mn tiles (mnIdx = curBlockIdx + loop*usedCoreNum), the SAME
    // enumeration AIV uses. For each mn tile it produces kCnt K-slices (DP: kCnt=1 covers full K;
    // SK: kCnt=skKTileNum, each slice covers skSingleCoreK of K), fixpiping each slice's L0C result
    // into the coord-keyed workspace slot. This keeps AIC writes and AIV reads on the identical
    // slot set (validated by simulation: missing=0), which the prior tileIdx-round-robin AIC path
    // broke (210/320 slots missing -> AIV read garbage -> crash).
    __aicore__ inline void AicPhase(BlockSchedulerOp& bs, TupleShape tileL1, TupleShape tileL0, int64_t mTileNum,
                                    int64_t nTileNum, int64_t skKTileNum, int64_t mnTileNum)
    {
        BlockMmadOp blockMmadOp;
        int64_t curBlockIdx = AscendC::GetBlockIdx();
        blockMmadOp.Init(problemShape_, tileL1, tileL0, isBias_, false);

        int64_t skSingleCoreK = bs.GetSkKSingleCoreK();
        int64_t kFull = k_;
        for (int64_t mnIdx = curBlockIdx; mnIdx < mnTileNum; mnIdx += usedCoreNum_) {
            auto blkShape = bs.GetMnTileShape(mnIdx); // sets mTileIdx_/nTileIdx_/bTileIdx_, returns {blkM,blkN,0,0}
            auto coord = bs.GetMnTileCoord();         // {mT, nT, 0, bT}
            int64_t mT = Get<MNK_M>(coord);
            int64_t nT = Get<MNK_N>(coord);
            int64_t bT = Get<3>(coord);
            int64_t blkM = Get<MNK_M>(blkShape);
            int64_t blkN = Get<MNK_N>(blkShape);
            bool isSk = bs.IsMnTileSk(mnIdx);
            int64_t kCnt = isSk ? skKTileNum : 1;
            AscendC::Shape<int64_t, int64_t, int64_t, int64_t> singleCoreShape = {blkM, blkN, 0, 0};

            for (int64_t kSlice = 0; kSlice < kCnt; ++kSlice) {
                // K covered by THIS slice: DP -> full K; SK -> one skSingleCoreK segment (tail may be shorter).
                int64_t kSingleCore = isSk ? skSingleCoreK : kFull;
                int64_t realK = kSingleCore;
                if (isSk && kSlice == skKTileNum - 1) {
                    realK = kFull - kSlice * skSingleCoreK; // tail segment
                    if (realK <= 0) {
                        realK = skSingleCoreK;
                    }
                }
                BlockCoord sliceCoord = {mT, nT, kSlice, bT};
                uint64_t slotOffset = SlotOffset(mT, nT, bT, kSlice, mTileNum, nTileNum, skKTileNum);
                // mmad over realK (splitSingleK is disabled in Init -> blkK = realK, single iteration).
                bs.UpdateSplitKIdx(0);
                bs.realSingleCoreK_ = realK;
                auto blockOffset = GetOffsetStreamK<BlockCoord, TupleShape, BlockMmadBuilder::formatB, BType>(
                    sliceCoord, problemShape_, tileL1, kSingleCore, transA, transB, isBias_, false, 0);
                int64_t offsetA = Get<MNK_M>(blockOffset);
                int64_t offsetB = Get<MNK_N>(blockOffset);
                int64_t offsetC = Get<2>(blockOffset);
                int64_t offsetBias = Get<3>(blockOffset);
                singleCoreShape = {blkM, blkN, realK, 0};
                blockMmadOp.template operator()<BlockMmadBuilder::formatB>(
                    cGlobal_[offsetC], aGlobal_[offsetA], bGlobal_[offsetB], biasGlobal_[offsetBias],
                    workspaceGlobal_, singleCoreShape, kSlice, slotOffset, static_cast<uint64_t>(realK),
                    kSlice == 0, kSlice == kCnt - 1);
            }
        }
        // All AIC done: release AIV. PIPE_FIX matches the last fixpipe (CopyOut) on AIC.
        // taskRation=1:2 -> each AIC block pairs with TWO AIV sub-blocks (VEC0, VEC1). The
        // cross-core flag must be Set twice on the same logical flagId: once for VEC0
        // (flagId + VEC0_FLAG_ID_OFFSET=0) and once for VEC1 (flagId + VEC1_FLAG_ID_OFFSET=
        // FLAG_ID_MAX=16). Setting only one leaves VEC1's CrossCoreWaitFlag pending forever
        // -> VEC1 either deadlocks or reads not-yet-written workspace -> aicore timeout /
        // UB out-of-bounds (mix_aiv +0x378/+0x304 on the VEC1 core range). Mirrors the
        // available kernels kernel_matmul_mix_without_que.h:188-190 and kernel_matmul_streamk.h
        // :367-368 (also coarse-barrier, two-Set). AIV side Waits only the bare flagId;
        // hardware routes each Wait to its own sub-block's counter.
        CrossCoreSetFlag<AIC_SYNC_AIV_MODE_4, PIPE_FIX>(AIC_SYNC_AIV_FLAG);
        CrossCoreSetFlag<AIC_SYNC_AIV_MODE_4, PIPE_FIX>(AIC_SYNC_AIV_FLAG + FLAG_ID_MAX);
    }

    // Phase 2: AIV waits for all AIC, then enumerates mn tiles and fuses.
    __aicore__ inline void AivPhase(Params const& params, BlockSchedulerOp& bs, TupleShape tileL1, int64_t mTileNum,
                                    int64_t nTileNum, int64_t skKTileNum, int64_t batchNum, int64_t mnTileNum)
    {
        // ALL AIV cores (including sub-block > 0) must reach the barrier + SyncAll so no core
        // deadlocks. Only sub-block 0 does the mn-tile fusion loop.
        CrossCoreWaitFlag<AIC_SYNC_AIV_MODE_4, PIPE_MTE3>(AIC_SYNC_AIV_FLAG);
        SyncAll();
        if (AscendC::GetSubBlockIdx() > 0) {
            return;
        }

        BlockEpilogue epilogueOp;
        BlockEpilogueParams epilogueParams{};
        epilogueParams.cGmAddr = params.epilogueArgs.cGmAddr;
        epilogueParams.x3GmAddr = params.epilogueArgs.x3GmAddr;
        epilogueParams.workspaceGmAddr = params.epilogueArgs.workspaceGmAddr;
        epilogueParams.x3BatchBroadcast = params.epilogueArgs.x3BatchBroadcast;
        epilogueParams.x3M = params.epilogueArgs.x3M;
        epilogueOp.Init(epilogueParams, problemShape_, static_cast<uint64_t>(mTileNum),
                        static_cast<uint64_t>(nTileNum), static_cast<uint64_t>(skKTileNum),
                        static_cast<uint64_t>(batchNum));

        int64_t aivBlockIdx = AscendC::GetBlockIdx() / AscendC::GetTaskRation();
        int64_t baseM = Get<MNK_M>(tileL1); // mL1 == tile baseM (256, or less only for tail tiles)
        int64_t baseN = Get<MNK_N>(tileL1); // nL1 == tile baseN
#ifdef MIX_SINGLE_CORE_DIAG
        // DIAG: one AIV core (sub-block 0, aivBlockIdx 0) processes ALL mn tiles serially.
        // Isolates whether NaN comes from multi-AIV work distribution or from workspace/fusion itself.
        if (AscendC::GetSubBlockIdx() == 0 && aivBlockIdx == 0) {
            for (int64_t mnIdx = 0; mnIdx < mnTileNum; ++mnIdx) {
#else
        for (int64_t mnIdx = aivBlockIdx; mnIdx < mnTileNum; mnIdx += usedCoreNum_) {
#endif
            auto blkShape = bs.GetMnTileShape(mnIdx); // {blkM, blkN, 0, 0}, sets mTileIdx_/nTileIdx_/bTileIdx_
            auto coord = bs.GetMnTileCoord();         // {mTile, nTile, 0, bTile}
            int64_t mT = Get<MNK_M>(coord);
            int64_t nT = Get<MNK_N>(coord);
            int64_t bT = Get<3>(coord);
            int64_t blkM = Get<MNK_M>(blkShape);
            int64_t blkN = Get<MNK_N>(blkShape);
            bool isSk = bs.IsMnTileSk(mnIdx);
            int64_t kCnt = isSk ? skKTileNum : 1;
#if defined(MIX_SK_K0_ONLY) || defined(MIX_SK_K1_ONLY)
            // DIAG: SK tiles read only 1 slice (k=0 or k=1) to isolate which SK slice is bad.
            if (isSk) { kCnt = 1; }
#endif
            // cGM/x3GM top-left offset: tile grid stride is the full baseM/baseN (tail only on
            // the last m/n tile), not the per-tile blkM/blkN.
            int64_t cOffset = (bT * m_ + mT * baseM) * n_ + nT * baseN;
            epilogueOp.RunTile(coord, blkShape, kCnt, cOffset);
        }
#ifdef MIX_SINGLE_CORE_DIAG
        }
#endif
    }

    __aicore__ inline void operator()(Params const& params) { Run(params); }
};

} // namespace Kernel
} // namespace Gemm
} // namespace Cmct
