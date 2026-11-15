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
 * \file kernel_matmul_mix_streamk.h
 * \brief StreamK Mix kernel for ADD/MUL + x3 using the 1 AIC : 2 AIV shared-UB protocol.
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
#include "../epilogue/block_epilogue_streamk_fusion.h"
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
    AscendC::Std::enable_if_t<AscendC::Std::is_base_of_v<Block::BlockEpilogueStreamKMixFusionBase, BlockEpilogue_>>> {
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
    using SkEpilogue = Block::BlockEpilogueStreamKFusion<float, OutType, typename BlockEpilogue::DispatchPolicy,
                                                         AscendC::IsSameType<MmOutType, float>::value ? 0 : 1>;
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
    constexpr static uint16_t AIV_SYNC_AIC_FLAG = 5;
    constexpr static uint16_t AIC_SYNC_AIV_FLAG = 8;
    constexpr static uint16_t FLAG_ID_MAX = 16;
    constexpr static uint16_t COUNT_ID_MAX = 15;
    constexpr static uint16_t COUNT_FLAG = 3;
    constexpr static uint16_t SK_COMPLETE_FLAG = 11;
    constexpr static int64_t WORKSPACE_TILE_SIZE = 256;
    constexpr static int64_t WORKSPACE_TILE_ELEMS = WORKSPACE_TILE_SIZE * WORKSPACE_TILE_SIZE;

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
        BlockMmadParams blockMmadParams = params.mmadParams;
        m_ = Get<MNK_M>(problemShape_);
        n_ = Get<MNK_N>(problemShape_);
        k_ = Get<MNK_K>(problemShape_);
        usedCoreNum_ = params.schParams.tilingData->usedCoreNum;
        aGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ AType*>(blockMmadParams.aGmAddr));
        bGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ BType*>(blockMmadParams.bGmAddr));
        cGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ CType*>(blockMmadParams.cGmAddr));
        workspaceGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(params.epilogueArgs.workspaceGmAddr));
        if (blockMmadParams.biasGmAddr != nullptr) {
            isBias_ = true;
            biasGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ BiasType*>(blockMmadParams.biasGmAddr));
        }
    }

    __aicore__ inline void Run(Params const& params)
    {
        Init(params);
        bool isFp32 = AscendC::IsSameType<OutType, float>::value;
        bool isNdFormat = BlockMmadBuilder::formatB == CubeFormat::ND;
        BlockSchedulerOp bs(params.problemShape, params.schParams, isFp32, isNdFormat);
        TupleShape tileL1 = bs.GetTileL1Shape();
        TupleShape tileL0 = bs.GetTileL0Shape();
        int64_t mTileNum = Get<MNK_M>(bs.GetMNKTileNum());
        int64_t nTileNum = Get<MNK_N>(bs.GetMNKTileNum());
        int64_t tileNum = bs.GetTotalTileNum();
        int64_t skKTileNum = bs.GetSkKTileNum();
        int64_t skTasks = tileNum - bs.totalMNTileNumInDP_;
        // Every AIC/AIV checks the same largest DP tile before any producer write or
        // handshake. Suppressing only an AIV release would leave its AIC waiting.
        if (bs.totalMNTileNumInDP_ > 0 && !BlockEpilogue::CanRunTile(bs.GetSingleCoreShape(0))) {
            if ASCEND_IS_AIV {
                AscendC::Trap();
            }
            return;
        }
        int64_t curBlockIdx = AscendC::GetBlockIdx();
        if ASCEND_IS_AIV {
            curBlockIdx /= AscendC::GetTaskRation();
        }

        int64_t isHf32 = bs.GetHf32Flag();
        if (isHf32) {
            AscendC::SetHF32Mode(1);
            AscendC::SetHF32TransMode(1);
        }
        SetMMLayoutTransform(true);

        BlockEpilogue epilogueOp;
        BlockEpilogueParams epilogueParams{};
        epilogueParams.cGmAddr = params.epilogueArgs.cGmAddr;
        epilogueParams.x3GmAddr = params.epilogueArgs.x3GmAddr;
        epilogueParams.workspaceGmAddr = params.epilogueArgs.workspaceGmAddr;
        epilogueParams.x3BatchBroadcast = params.epilogueArgs.x3BatchBroadcast;
        epilogueParams.x3M = params.epilogueArgs.x3M;
        if ASCEND_IS_AIV {
            epilogueOp.Init(epilogueParams, problemShape_, static_cast<uint64_t>(mTileNum),
                            static_cast<uint64_t>(nTileNum), static_cast<uint64_t>(skKTileNum),
                            static_cast<uint64_t>(Get<MNK_B>(bs.GetMNKTileNum())));
        }

        BlockMmadOp blockMmadOp;
        if ASCEND_IS_AIC {
            blockMmadOp.Init(problemShape_, tileL1, tileL0, isBias_);
        }

        int64_t baseM = Get<MNK_M>(tileL1);
        int64_t baseN = Get<MNK_N>(tileL1);
        int64_t count = 0;
        int64_t countId = 0;
        bool enableCVSync = false;
        for (int64_t tileIdx = curBlockIdx; tileIdx < tileNum; tileIdx += usedCoreNum_) {
            int64_t workIdx = tileIdx;
            // Start SK before the last DP wave so its partial writes overlap DP fusion.
            if (skTasks > 0 && !bs.CheckIsSkScene(0) && curBlockIdx < skTasks) {
                int64_t lastWave = CeilDiv(tileNum, usedCoreNum_) - 1;
                if (tileIdx / usedCoreNum_ == lastWave - 1) {
                    workIdx += usedCoreNum_;
                } else if (tileIdx / usedCoreNum_ == lastWave) {
                    workIdx -= usedCoreNum_;
                }
            }
            BlockShape blkShape = bs.GetSingleCoreShape(workIdx);
            BlockCoord coord = bs.GetSingleCoreCoord(workIdx);
            bool isSk = bs.CheckIsSkScene(workIdx);
            int64_t mT = Get<MNK_M>(coord);
            int64_t nT = Get<MNK_N>(coord);
            int64_t bT = Get<3>(coord);
            int64_t blkM = Get<MNK_M>(blkShape);
            int64_t blkN = Get<MNK_N>(blkShape);
            if (blkM <= 0 || blkN <= 0) {
                continue;
            }
            int64_t cOffset = (bT * m_ + mT * baseM) * n_ + nT * baseN;

            if ASCEND_IS_AIC {
                if (!isSk && enableCVSync) {
                    countId = count / COUNT_ID_MAX % COUNT_FLAG;
                    AscendC::CrossCoreWaitFlag<AIC_SYNC_AIV_MODE_4, PIPE_FIX>(AIV_SYNC_AIC_FLAG + countId);
                    AscendC::CrossCoreWaitFlag<AIC_SYNC_AIV_MODE_4, PIPE_FIX>(AIV_SYNC_AIC_FLAG + countId +
                                                                              FLAG_ID_MAX);
                }

                auto blockOffset = GetOffsetStreamK<BlockCoord, TupleShape, BlockMmadBuilder::formatB, BType>(
                    coord, problemShape_, tileL1, bs.GetCurKSingleCore(workIdx), transA, transB, isBias_);
                int64_t offsetA = Get<MNK_M>(blockOffset);
                int64_t offsetB = Get<MNK_N>(blockOffset);
                int64_t offsetBias = Get<3>(blockOffset);
                if (isSk) {
                    int64_t workspaceOffset = (((workIdx % usedCoreNum_) / skKTileNum) * skKTileNum +
                                               Get<MNK_K>(coord)) *
                                              WORKSPACE_TILE_ELEMS;
                    blockMmadOp.template operator()<BlockMmadBuilder::formatB>(
                        workspaceGlobal_[workspaceOffset], aGlobal_[offsetA], bGlobal_[offsetB],
                        biasGlobal_[offsetBias], blkShape, Get<MNK_K>(coord),
                        static_cast<uint64_t>(Get<MNK_K>(blkShape)), true, true);
                } else {
                    blockMmadOp.template operator()<BlockMmadBuilder::formatB>(
                        epilogueOp.GetTensor(0), aGlobal_[offsetA], bGlobal_[offsetB], biasGlobal_[offsetBias],
                        blkShape, 0, static_cast<uint64_t>(k_), true, true);
                    count++;
                    countId = count / COUNT_ID_MAX % COUNT_FLAG;
                    AscendC::CrossCoreSetFlag<AIC_SYNC_AIV_MODE_4, PIPE_FIX>(AIC_SYNC_AIV_FLAG + countId);
                    AscendC::CrossCoreSetFlag<AIC_SYNC_AIV_MODE_4, PIPE_FIX>(AIC_SYNC_AIV_FLAG + countId + FLAG_ID_MAX);
                    enableCVSync = true;
                }
            }

            if ASCEND_IS_AIV {
                if (isSk) {
                    continue;
                }
                count++;
                countId = count / COUNT_ID_MAX % COUNT_FLAG;
                // Hardware maps AIV1's local flag ID to the second AIC-visible channel (+16).
                AscendC::CrossCoreWaitFlag<AIC_SYNC_AIV_MODE_4, PIPE_V>(AIC_SYNC_AIV_FLAG + countId);
                if (!epilogueOp.RunTile(coord, blkShape, 1, cOffset)) {
                    return;
                }
                // Match the known-good Mix protocol: append the slot release to the AIV MTE3
                // queue after RunTile has enqueued all GM stores.
                AscendC::CrossCoreSetFlag<AIC_SYNC_AIV_MODE_4, PIPE_MTE3>(AIV_SYNC_AIC_FLAG + countId);
            }
        }

        if ASCEND_IS_AIC {
            if (enableCVSync) {
                countId = count / COUNT_ID_MAX % COUNT_FLAG;
                AscendC::CrossCoreWaitFlag<AIC_SYNC_AIV_MODE_4, PIPE_FIX>(AIV_SYNC_AIC_FLAG + countId);
                AscendC::CrossCoreWaitFlag<AIC_SYNC_AIV_MODE_4, PIPE_FIX>(AIV_SYNC_AIC_FLAG + countId + FLAG_ID_MAX);
            }
        }

        if (skTasks > 0) {
            if ASCEND_IS_AIC {
                // Completion is after the final DP release, not the preloaded SK wave.
                AscendC::CrossCoreSetFlag<AIC_SYNC_AIV_MODE_4, PIPE_FIX>(SK_COMPLETE_FLAG);
                AscendC::CrossCoreSetFlag<AIC_SYNC_AIV_MODE_4, PIPE_FIX>(SK_COMPLETE_FLAG + FLAG_ID_MAX);
            }
            if ASCEND_IS_AIV {
                AscendC::CrossCoreWaitFlag<AIC_SYNC_AIV_MODE_4, PIPE_MTE3>(SK_COMPLETE_FLAG);
                AscendC::PipeBarrier<PIPE_ALL>();
                // Every AIV participates: a reducer reads partials from multiple AICs.
                SyncAll();
                if (AscendC::GetBlockIdx() < skTasks * AscendC::GetTaskRation()) {
                    SkEpilogue skEpilogue;
                    typename SkEpilogue::Params skParams{};
                    skParams.cGmAddr = params.epilogueArgs.cGmAddr;
                    skParams.workspaceGmAddr = params.epilogueArgs.workspaceGmAddr;
                    skParams.x3GmAddr = params.epilogueArgs.x3GmAddr;
                    skParams.x3BatchBroadcast = params.epilogueArgs.x3BatchBroadcast;
                    skParams.x3M = params.epilogueArgs.x3M;
                    // Mix partials use fixed workspace slots, not the possibly smaller compute tile.
                    BlockShape workspaceSlotShape{WORKSPACE_TILE_SIZE, WORKSPACE_TILE_SIZE, 0, 0};
                    skEpilogue.Init(skParams, problemShape_, tileL1, bs.GetMNKTileNum(), usedCoreNum_,
                                    bs.CheckIsSkScene(0), workspaceSlotShape);
                    skEpilogue();
                }
            }
        }

        SetMMLayoutTransform(false);
        if (isHf32) {
            AscendC::SetHF32Mode(0);
            AscendC::SetHF32TransMode(0);
        }
    }

    __aicore__ inline void operator()(Params const& params) { Run(params); }
};

} // namespace Kernel
} // namespace Gemm
} // namespace Cmct
