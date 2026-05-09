/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file kernel_matmul_streamk_add.h
 * \brief StreamK kernel with elementwise ADD fusion.
 *        Phase 1 (AIC): matmul with StreamK scheduling (DP tiles -> cGM, SK tiles -> workspace)
 *        Phase 2 (AIV-SK): epilogue accumulates K partials from workspace -> cGM (original logic)
 *        Phase 3 (AIV-ALL): all AIV cores partition output matrix and do y += x3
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
#include "../block/block_mmad_streamk.h"
#include "../block/block_mmad_builder.h"
#include "../epilogue/block_epilogue_streamk.h"
#include "../block/block_scheduler_utils.h"
#include "../block/block_scheduler_policy.h"

namespace Cmct {
namespace Gemm {
namespace Kernel {

// Partial specialization — only enabled for BlockEpilogueStreamK with OP_TYPE_ADD
template <class ProblemShape_, class BlockMmadBuilder_, class BlockEpilogue_, class BlockScheduler_,
          class OutType_>
class KernelMatmulStreamKAdd<ProblemShape_, BlockMmadBuilder_, BlockEpilogue_, BlockScheduler_, OutType_,
    AscendC::Std::enable_if_t<
        AscendC::Std::is_base_of_v<BlockEpilogue_, Block::BlockEpilogueStreamK<float, float,
            MatmulMultiBlockWithStreamK<MatMulL0C2Out::ON_THE_FLY, OP_TYPE_ADD>>> ||
        AscendC::Std::is_base_of_v<BlockEpilogue_, Block::BlockEpilogueStreamK<float, float,
            MatmulMultiBlockWithStreamK<MatMulL0C2Out::ND_FIXPIPE_1_2, OP_TYPE_ADD>>> ||
        AscendC::Std::is_base_of_v<BlockEpilogue_, Block::BlockEpilogueStreamK<float, bfloat16_t,
            MatmulMultiBlockWithStreamK<MatMulL0C2Out::ON_THE_FLY, OP_TYPE_ADD>>> ||
        AscendC::Std::is_base_of_v<BlockEpilogue_, Block::BlockEpilogueStreamK<float, bfloat16_t,
            MatmulMultiBlockWithStreamK<MatMulL0C2Out::ND_FIXPIPE_1_2, OP_TYPE_ADD>>> ||
        AscendC::Std::is_base_of_v<BlockEpilogue_, Block::BlockEpilogueStreamK<float, half,
            MatmulMultiBlockWithStreamK<MatMulL0C2Out::ON_THE_FLY, OP_TYPE_ADD>>> ||
        AscendC::Std::is_base_of_v<BlockEpilogue_, Block::BlockEpilogueStreamK<float, half,
            MatmulMultiBlockWithStreamK<MatMulL0C2Out::ND_FIXPIPE_1_2, OP_TYPE_ADD>>>>> {
public:
    __aicore__ inline KernelMatmulStreamKAdd() {}
    __aicore__ inline ~KernelMatmulStreamKAdd() {}

    using BlockMmadBuilder = BlockMmadBuilder_;
    using ProblemShape = ProblemShape_;
    using BlockScheduler = BlockScheduler_;
    using BlockEpilogue = BlockEpilogue_;
    using OutType = OutType_;

    static constexpr bool transA = BlockMmadBuilder::transA;
    static constexpr bool transB = BlockMmadBuilder::transB;

    using BlockSchedulerOp = typename Block::BlockSchedulerSelector<ProblemShape,
        typename BlockMmadBuilder::L1TileShape, typename BlockMmadBuilder::L0TileShape, BlockScheduler, transA,
        transB>::SchedulerOp;
    using BlockMmadOp = typename BlockMmadBuilder::BlockMmadOp;
    using BlockMmadArguments = typename BlockMmadBuilder::Arguments;
    using BlockMmadParams = typename BlockMmadBuilder::Params;
    using BlockSchedulerParams = typename BlockSchedulerOp::Params;
    using AType = typename BlockMmadBuilder::AType;
    using BType = typename BlockMmadBuilder::BType;
    using CType = typename BlockMmadBuilder::CType;
    using BiasType = typename BlockMmadBuilder::BiasType;
    using TupleShape = Shape<int64_t, int64_t, int64_t, int64_t>;
    using BlockShape = Shape<int64_t, int64_t, int64_t, int64_t>;
    using BlockCoord = Coord<int64_t, int64_t, int64_t, int64_t>;

    static constexpr bool isNdFormat = BlockMmadBuilder::formatB == CubeFormat::ND;
    static constexpr bool isFp32 = std::is_same_v<CType, float>;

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

    constexpr static uint16_t NUM_TWO = 2;
    constexpr static uint16_t AIC_SYNC_AIV_MODE_4 = 4;
    constexpr static uint16_t AIV_SYNC_AIC_FLAG = 6;
    constexpr static uint16_t AIC_SYNC_AIV_FLAG = 8;
    constexpr static uint16_t FLAG_ID_MAX = 16;
    constexpr static uint16_t BLOCK_BASE_M = 256;
    constexpr static uint16_t BLOCK_BASE_N = 256;

    struct EpilogueArgs {
        GM_ADDR cGmAddr{nullptr};
        GM_ADDR workspaceGmAddr{nullptr};
        GM_ADDR x3GmAddr{nullptr};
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
        workspaceGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(blockMmadParams_.workspaceGmAddr));
        if (blockMmadParams_.biasGmAddr != nullptr) {
            isBias_ = true;
            biasGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ BiasType*>(blockMmadParams_.biasGmAddr));
        }
    }

    __aicore__ inline void run(Params const& params)
    {
        Init(params);
        BlockSchedulerOp bs(params.problemShape, params.schParams, isFp32, isNdFormat);
        TupleShape tileL1 = bs.GetTileL1Shape();
        int64_t mTileNum = Get<MNK_M>(bs.GetMNKTileNum());
        int64_t nTileNum = Get<MNK_N>(bs.GetMNKTileNum());
        int64_t skKTileNum = Get<MNK_K>(bs.GetMNKTileNum());
        int64_t batchNum = Get<MNK_B>(bs.GetMNKTileNum());
        int64_t tileNum = bs.GetTotalTileNum();

        // ===== Phase 1: AIC side - matmul (identical to KernelMatmulStreamK) =====
        if ASCEND_IS_AIC {
            BlockMmadOp blockMmadOp;
            int64_t curBlockIdx = AscendC::GetBlockIdx();
            TupleShape tileL0 = bs.GetTileL0Shape();
            int64_t isHf32 = bs.GetHf32Flag();

            if (curBlockIdx >= bs.GetBlockNum(usedCoreNum_)) {
                CrossCoreSetFlag<AIC_SYNC_AIV_MODE_4, PIPE_FIX>(AIC_SYNC_AIV_FLAG);
                CrossCoreSetFlag<AIC_SYNC_AIV_MODE_4, PIPE_FIX>(AIC_SYNC_AIV_FLAG + FLAG_ID_MAX);
                return;
            }
            if (isHf32) {
                AscendC::SetHF32Mode(1);
                AscendC::SetHF32TransMode(1);
            }
            SetMMLayoutTransform(true);
            blockMmadOp.Init(problemShape_, tileL1, tileL0, isBias_, bs.isSplitSingleK_);
            int64_t tailSKTotalTileNum =
                static_cast<int64_t>(((mTileNum * nTileNum * batchNum) % usedCoreNum_) * skKTileNum);
            for (int64_t tileIdx = curBlockIdx; tileIdx < tileNum; tileIdx += usedCoreNum_) {
                int64_t tmpTileIdx = tileIdx;
                if (!bs.CheckIsSkScene(0)) {
                    if (tileIdx % usedCoreNum_ < tailSKTotalTileNum && (CeilDiv(tileIdx + 1, usedCoreNum_) ==
                                                                        (CeilDiv(tileNum, usedCoreNum_) - 1))) {
                        tmpTileIdx = tileIdx + usedCoreNum_;
                    } else if (tileIdx % usedCoreNum_ < tailSKTotalTileNum && (CeilDiv(tileIdx + 1, usedCoreNum_) ==
                                                                               CeilDiv(tileNum, usedCoreNum_))) {
                        tmpTileIdx = tileIdx - usedCoreNum_;
                    }
                }
                auto singleCoreShape = bs.GetSingleCoreShape(tmpTileIdx);
                auto singleCoreCoord = bs.GetSingleCoreCoord(tmpTileIdx);
                for (int64_t kOffset = 0; kOffset < bs.realSingleCoreK_; kOffset += bs.blkK_) {
                    bs.UpdateSplitKIdx(kOffset);
                    auto blockOffset = GetOffsetStreamK<BlockCoord, TupleShape, BlockMmadBuilder::formatB, BType>(
                        singleCoreCoord, problemShape_, tileL1, bs.GetCurKSingleCore(tmpTileIdx), transA, transB,
                        isBias_, bs.splitSingleK_, bs.splitSingleKIdx_);
                    int64_t offsetA = Get<MNK_M>(blockOffset);
                    int64_t offsetB = Get<MNK_N>(blockOffset);
                    int64_t offsetC = Get<2>(blockOffset);
                    int64_t offsetBias = Get<3>(blockOffset);
                    int64_t offsetWorkspace =
                        (((tmpTileIdx % usedCoreNum_) / skKTileNum) * skKTileNum + Get<MNK_K>(singleCoreCoord)) *
                        BLOCK_BASE_M * BLOCK_BASE_N;
                    blockMmadOp.template operator()<BlockMmadBuilder::formatB>(
                        cGlobal_[offsetC], aGlobal_[offsetA], bGlobal_[offsetB], biasGlobal_[offsetBias],
                        workspaceGlobal_[offsetWorkspace], singleCoreShape, Get<MNK_K>(singleCoreCoord),
                        bs.CheckIsSkScene(tmpTileIdx), bs.blkK_, bs.splitSingleKIdx_ == 0,
                        bs.splitSingleKIdx_ == (bs.splitSingleKRound_ - 1));
                }
                if (tmpTileIdx + usedCoreNum_ >= tileNum) {
                    CrossCoreSetFlag<AIC_SYNC_AIV_MODE_4, PIPE_FIX>(AIC_SYNC_AIV_FLAG);
                    CrossCoreSetFlag<AIC_SYNC_AIV_MODE_4, PIPE_FIX>(AIC_SYNC_AIV_FLAG + FLAG_ID_MAX);
                }
            }
            SetMMLayoutTransform(false);
            if (isHf32) {
                AscendC::SetHF32Mode(0);
            }
        }

        // ===== Phase 2 & 3: AIV side =====
        if ASCEND_IS_AIV {
            uint64_t lastLoopTotalCnt = (mTileNum * nTileNum * batchNum % usedCoreNum_) * skKTileNum;
            uint64_t curBlockIdxInAiv = AscendC::GetBlockIdx();
            uint64_t totalAivCores = lastLoopTotalCnt * AscendC::GetTaskRation();

            // All AIV cores wait for AIC to finish
            CrossCoreWaitFlag<AIC_SYNC_AIV_MODE_4, PIPE_MTE3>(AIC_SYNC_AIV_FLAG);
            SyncAll();

            // Phase 2: SK tile AIV cores do epilogue (accumulate K partials -> cGM)
            if (curBlockIdxInAiv < totalAivCores) {
                BlockEpilogue epilogueOp;
                BlockEpilogueParams skEpilogueParams{params.epilogueArgs.cGmAddr, params.epilogueArgs.workspaceGmAddr};
                epilogueOp.Init(skEpilogueParams, problemShape_, tileL1, bs.GetMNKTileNum(), usedCoreNum_,
                                bs.CheckIsSkScene(0));
                epilogueOp();
            }

            // Phase 3: All AIV cores do y += x3
            // Wait for Phase 2 SK epilogue to complete writing to cGM
            SyncAll();

            GM_ADDR x3GmAddr = params.epilogueArgs.x3GmAddr;
            if (x3GmAddr == nullptr) {
                return;
            }

            AscendC::GlobalTensor<OutType> yGlobal;
            AscendC::GlobalTensor<OutType> x3Global;
            yGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ OutType*>(params.epilogueArgs.cGmAddr));
            x3Global.SetGlobalBuffer(reinterpret_cast<__gm__ OutType*>(x3GmAddr));

            int64_t totalElements = m_ * n_;
            int64_t aivBlockNum = AscendC::GetBlockNum();
            // Align per-core elements to 32B boundary
            constexpr int64_t ALIGN_ELEM = 32 / sizeof(OutType);
            int64_t elementsPerCore = CeilAlign(CeilDiv(totalElements, aivBlockNum), ALIGN_ELEM);

            int64_t startIdx = curBlockIdxInAiv * elementsPerCore;
            int64_t endIdx = startIdx + elementsPerCore;
            if (endIdx > totalElements) {
                endIdx = totalElements;
            }
            if (startIdx >= totalElements) {
                return;
            }

            int64_t myElements = endIdx - startIdx;
            // UB budget: half for y, half for x3
            constexpr int64_t UB_BUDGET = 128 * 1024;
            constexpr int64_t CHUNK_ELEMENTS = UB_BUDGET / sizeof(OutType);

            for (int64_t offset = 0; offset < myElements; offset += CHUNK_ELEMENTS) {
                int64_t chunkSize = myElements - offset;
                if (chunkSize > CHUNK_ELEMENTS) {
                    chunkSize = CHUNK_ELEMENTS;
                }
                int64_t alignedChunk = CeilAlign(chunkSize, ALIGN_ELEM);

                LocalTensor<OutType> ubY{AscendC::TPosition::VECIN, 0, AscendC::TOTAL_UB_SIZE};
                LocalTensor<OutType> ubX3{AscendC::TPosition::VECIN,
                    static_cast<uint32_t>(alignedChunk * sizeof(OutType)), AscendC::TOTAL_UB_SIZE};

                DataCopy(ubY, yGlobal[startIdx + offset], alignedChunk);
                DataCopy(ubX3, x3Global[startIdx + offset], alignedChunk);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);

                Add(ubY, ubY, ubX3, alignedChunk);

                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
                DataCopy(yGlobal[startIdx + offset], ubY, alignedChunk);
            }
        }
    }

    __aicore__ inline void operator()(Params const& params)
    {
        run(params);
    }
};

} // namespace Kernel
} // namespace Gemm
} // namespace Cmct
