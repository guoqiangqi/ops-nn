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
 * \brief StreamK kernel for ADD/MUL + x3 in the pure-DP scene (Mix path).
 *        Each AIC tile fixpipes its L0C result into a shared ping-pong UB slot;
 *        the paired AIV consumes it, fuses with x3 (Add/Mul), and writes to GM.
 *        No workspace GM transit. The caller guarantees a pure-DP, non-splitK scene.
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
    __aicore__ inline KernelMatmulMixStreamK()
    {
        if ASCEND_IS_AIV {
            CrossCoreSetFlag<AIC_SYNC_AIV_MODE_4, PIPE_MTE3>(AIV_SYNC_AIC_FLAG);     // ping
            CrossCoreSetFlag<AIC_SYNC_AIV_MODE_4, PIPE_MTE3>(AIV_SYNC_AIC_FLAG + 1); // pong
        }
    }
    __aicore__ inline ~KernelMatmulMixStreamK()
    {
        if ASCEND_IS_AIC {
            CrossCoreWaitFlag<AIC_SYNC_AIV_MODE_4, PIPE_FIX>(AIV_SYNC_AIC_FLAG);
            CrossCoreWaitFlag<AIC_SYNC_AIV_MODE_4, PIPE_FIX>(AIV_SYNC_AIC_FLAG + 1);
        }
    }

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

    int64_t m_ = 0;
    int64_t n_ = 0;
    int64_t k_ = 0;
    int64_t usedCoreNum_ = 0;

    TupleShape problemShape_{};
    bool isBias_ = false;

    constexpr static uint16_t AIC_SYNC_AIV_MODE_4 = 4;
    constexpr static uint16_t AIV_SYNC_AIC_FLAG = 6;
    constexpr static uint16_t AIC_SYNC_AIV_FLAG = 8;
    constexpr static uint16_t FLAG_ID_MAX = 16;
    constexpr static uint16_t BLOCK_BASE_M = 256;
    constexpr static uint16_t BLOCK_BASE_N = 256;

    struct EpilogueArgs {
        GM_ADDR cGmAddr{nullptr};
        GM_ADDR x3GmAddr{nullptr};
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
        if (blockMmadParams_.biasGmAddr != nullptr) {
            isBias_ = true;
            biasGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ BiasType*>(blockMmadParams_.biasGmAddr));
        }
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
        int64_t batchNum = Get<MNK_B>(bs.GetMNKTileNum());
        int64_t tileNum = bs.GetTotalTileNum();

        BlockEpilogue epilogueOp;
        BlockMmadOp blockMmadOp;
        int64_t curBlockIdx = AscendC::GetBlockIdx();
        int64_t blockNum = AscendC::GetBlockNum();
        // AIC/AIV pairing: one block = 1 AIC + TaskRation AIV. AIV maps its global idx
        // back to the block idx to pair with its AIC; only sub-block 0 consumes the UB slot.
        if ASCEND_IS_AIV {
            if (AscendC::GetSubBlockIdx() > 0) {
                return;
            }
            curBlockIdx /= AscendC::GetTaskRation();
        }

        TupleShape tileL0 = bs.GetTileL0Shape();
        int64_t isHf32 = bs.GetHf32Flag();

        if (isHf32) {
            AscendC::SetHF32Mode(1);
            AscendC::SetHF32TransMode(1);
        }
        SetMMLayoutTransform(true); // copy out with nfirst, make cube and fixp pairing.
        // Pure DP scene: no splitK, no SK preload adjustment.
        if ASCEND_IS_AIC {
            blockMmadOp.Init(problemShape_, tileL1, tileL0, isBias_, false);
        }
        if ASCEND_IS_AIV {
            BlockEpilogueParams epilogueParams{};
            epilogueParams.cGmAddr = params.epilogueArgs.cGmAddr;
            epilogueParams.x3GmAddr = params.epilogueArgs.x3GmAddr;
            epilogueParams.x3BatchBroadcast = params.epilogueArgs.x3BatchBroadcast;
            epilogueParams.x3M = params.epilogueArgs.x3M;
            epilogueOp.Init(epilogueParams, problemShape_);
        }

        uint64_t cvIndex = 0;
        for (int64_t tileIdx = curBlockIdx; tileIdx < tileNum; tileIdx += usedCoreNum_) {
            auto singleCoreShape = bs.GetSingleCoreShape(tileIdx);
            auto singleCoreCoord = bs.GetSingleCoreCoord(tileIdx);
            auto blockOffset = GetOffsetStreamK<BlockCoord, TupleShape, BlockMmadBuilder::formatB, BType>(
                singleCoreCoord, problemShape_, tileL1, bs.GetCurKSingleCore(tileIdx), transA, transB, isBias_, false,
                0);
            int64_t offsetA = Get<MNK_M>(blockOffset);
            int64_t offsetB = Get<MNK_N>(blockOffset);
            int64_t offsetC = Get<2>(blockOffset);
            int64_t offsetBias = Get<3>(blockOffset);

            uint16_t pingPongIdx = static_cast<uint16_t>(cvIndex & 0x1);
            // Initialize the shared UB ping-pong slot on BOTH AIC and AIV (mirrors the working
            // kernel_matmul_mix_fixpipe_opti.h L237-238: GetTensor is called unconditionally
            // before the AIC/AIV branches). GetTensor is the ONLY place that sets the epilogue's
            // ubBaseOffset_/ubLocalTmp_ (block_epilogue_streamk_mix_fusion.h L86-92); if AIV
            // skips it, ubBaseOffset_ stays 0 and AIV reads cube results from the wrong UB
            // region -> all-zero output.
            auto cUbLocal = epilogueOp.GetTensor(pingPongIdx);
            if ASCEND_IS_AIC {
                blockMmadOp.SetUbDst(cUbLocal);
                // wait until AIV has consumed this UB slot
                CrossCoreWaitFlag<AIC_SYNC_AIV_MODE_4, PIPE_FIX>(AIV_SYNC_AIC_FLAG + pingPongIdx);
                // K loop: pure-DP runs once (blkK_ == realSingleCoreK_); splitK runs multiple.
                for (int64_t kOffset = 0; kOffset < bs.realSingleCoreK_; kOffset += bs.blkK_) {
                    bs.UpdateSplitKIdx(kOffset);
                    blockMmadOp.template operator()<BlockMmadBuilder::formatB>(
                        cGlobal_[offsetC], aGlobal_[offsetA], bGlobal_[offsetB], biasGlobal_[offsetBias],
                        cGlobal_[offsetC].template ReinterpretCast<float>(), singleCoreShape,
                        Get<MNK_K>(singleCoreCoord), false, bs.blkK_, bs.splitSingleKIdx_ == 0,
                        bs.splitSingleKIdx_ == (bs.splitSingleKRound_ - 1));
                }
                // notify AIV the UB slot is ready
                CrossCoreSetFlag<AIC_SYNC_AIV_MODE_4, PIPE_FIX>(AIC_SYNC_AIV_FLAG + pingPongIdx);
            }
            if ASCEND_IS_AIV {
                // wait until AIC has fixpiped into this UB slot. Matches the working reference
                // (kernel_matmul_mix_fixpipe_opti.h): AIV waits on PIPE_MTE3.
                CrossCoreWaitFlag<AIC_SYNC_AIV_MODE_4, PIPE_MTE3>(AIC_SYNC_AIV_FLAG + pingPongIdx);
                epilogueOp(singleCoreShape, offsetC);
                CrossCoreSetFlag<AIC_SYNC_AIV_MODE_4, PIPE_MTE3>(AIV_SYNC_AIC_FLAG + pingPongIdx);
            }
            cvIndex++;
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
