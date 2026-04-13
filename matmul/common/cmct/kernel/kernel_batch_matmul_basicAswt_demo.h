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
 * \file kernel_batch_matmul_basicAswt_demo.h
 * \brief
 */

#ifndef BATCH_MATMUL_KERNEL_BASICASWT_DEMO_H
#define BATCH_MATMUL_KERNEL_BASICASWT_DEMO_H

#define ASCENDC_CUBE_ONLY

#include "kernel_basic_intf.h" // asc devkit
#include "lib/matmul_intf.h" // ?

#include "../utils/common_utils.h"
#include "../utils/layout_utils.h"
#include "../utils/tuple_utils.h"
#include "../utils/coord_utils.h"
#include "../utils/tensor_utils.h"
#include "../utils/status_utils.h"
#include "../block/block_mmad_builder.h"

#include "../block/block_mmad_basicAswt_batch_demo.h"
#include "../epilogue/block_epilogue_empty.h"
#include "../block/block_scheduler_utils.h"
#include "../block/block_scheduler_policy.h"

#include "include/experimental/tensor_api/tensor.h"

namespace Cmct {
namespace Gemm {
namespace Kernel {

using namespace Cmct;
using namespace Cmct::Gemm;
using namespace AscendC;
using namespace AscendC::Te;

template <class ProblemShape, class BlockMmadBuilder, class BlockEpilogue, class BlockScheduler, typename Enable = void>
class KernelBatchMatmulBasic;

template <class ProblemShape_, class BlockMmadBuilder_, class BlockEpilogue_, class BlockScheduler_>
class KernelBatchMatmulBasic<ProblemShape_, BlockMmadBuilder_, BlockEpilogue_, BlockScheduler_,
    AscendC::Std::enable_if_t<AscendC::Std::is_same_v<BlockEpilogue_, Block::BlockEpilogueEmpty>>> {
public:
    __aicore__ inline KernelBatchMatmulBasic()
    {}
    __aicore__ inline ~KernelBatchMatmulBasic()
    {}

    using BlockMmadBuilder = BlockMmadBuilder_;
    using ProblemShape = ProblemShape_;
    using BlockScheduler = BlockScheduler_;
    using BlockEpilogue = BlockEpilogue_;

    static constexpr bool transA = BlockMmadBuilder::transA;
    static constexpr bool transB = BlockMmadBuilder::transB;
    // schedulerOp
    using BlockSchedulerOp =
        typename Block::BlockSchedulerSelector<ProblemShape, typename BlockMmadBuilder::L1TileShape,
            typename BlockMmadBuilder::L0TileShape, BlockScheduler, transA, transB>::SchedulerOp;
    // mmadOp
    using BlockMmadOp = typename BlockMmadBuilder::BlockMmadOp;
    using BlockMmadArguments = typename BlockMmadBuilder::Arguments;
    using BlockEpilogueArguments = typename BlockEpilogue::Arguments;
    using BlockMmadParams = typename BlockMmadBuilder::Params;
    using BlockEpilogueParams = typename BlockEpilogue::Params;
    // come from cann
    using BlockSchedulerParams = typename BlockSchedulerOp::Params;
    using AType = typename BlockMmadBuilder::AType;
    using BType = typename BlockMmadBuilder::BType;
    using CType = typename BlockMmadBuilder::CType;
    using BiasType = typename BlockMmadBuilder::BiasType;
    using TupleL1L0Shape = AscendC::Shape<int64_t, int64_t, int64_t, int64_t, int64_t, int64_t>;
    using TupleShape = AscendC::Shape<int64_t, int64_t, int64_t, int64_t>;
    using BlockShape = AscendC::Shape<int64_t, int64_t, int64_t, int64_t>;
    using BlockCoord = AscendC::Coord<int64_t, int64_t, int64_t, int64_t>;

    // ND layout
    using MakeLayoutA =
        AscendC::Std::conditional_t<transA, AscendC::Te::DNLayoutFormat<AType>, AscendC::Te::NDLayoutFormat<AType>>;
    using MakeLayoutB =
        AscendC::Std::conditional_t<transB, AscendC::Te::DNLayoutFormat<BType>, AscendC::Te::NDLayoutFormat<BType>>;

    // shape
    TupleShape problemShape_{};
    BlockMmadParams blockMmadParams_{};
    bool isBias_ = false;

    struct Arguments {
        ProblemShape problemShape;
        BlockMmadArguments mmadArgs;
        BlockEpilogueArguments epilogueArgs;
        Arguments() = default;
    };

    struct Params {
        ProblemShape problemShape;
        BlockMmadParams mmadParams;
        BlockEpilogueParams epilogueParams;
        BlockSchedulerParams schParams;
        Params() = default;
    };

    __aicore__ inline static TupleShape ToShapeTuple(ProblemShape const &shape)
    {
        return {shape.m, shape.n, shape.k, shape.b};
    }

    __aicore__ inline void Init(Params const &params)
    {
        problemShape_ = ToShapeTuple(params.problemShape);
        blockMmadParams_ = params.mmadParams;
        if (blockMmadParams_.biasGmAddr != nullptr) {
            isBias_ = true;
        }
    }

    __aicore__ inline void UnsetHf32(bool isHf32)
    {
        if (isHf32) {
            AscendC::SetHF32Mode(0);
        }
    }

    __aicore__ inline void operator()(Params const& params)
    {
        if ASCEND_IS_AIV {
            return;
        }
        // Instantiate mmadOp
        BlockMmadOp blockMmadOp;
        int64_t curBlockIdx = AscendC::GetBlockIdx();
        int64_t blockNum = AscendC::GetBlockNum();
        Init(params);
        BlockSchedulerOp bs(params.problemShape, curBlockIdx, blockNum, params.schParams);
        int64_t tileNum = bs.GetTileNum();
        TupleShape tileL1 = bs.GetTileL1Shape();
        TupleShape tileL0 = bs.GetTileL0Shape();
        int64_t realBlockNum = bs.GetBlockNum(params.problemShape, blockNum);
        if (curBlockIdx >= realBlockNum) {
            return;
        }
        bool isHf32 = bs.Gethf32Flag();
        if (isHf32) {
            AscendC::SetHF32Mode(1);
            AscendC::SetHF32TransMode(1);
        }
        SetMMLayoutTransform(true);
        blockMmadOp.template Init<BlockScheduler::FULL_LOAD_MODE>(
            problemShape_, tileL1, tileL0, isBias_, bs.GetL1BuferNum_(), bs.GetL0cDB(), bs.GetNonContinuousParams());
        
        if (params.problemShape.b == 1) {
            ProcessSingleBatch(params, bs, 0, true, curBlockIdx, blockNum, tileNum);
            return;
        }
        ProcessMultiBatch(params, bs);
    }

    __aicore__ inline void ProcessSingleBatch(
        Params const &params, BlockSchedulerOp &bs, uint64_t restBatch, bool isTailRound, unint64 curBlockIdx, unint64 blockNum, unint64 tileNum)
    {
        int64_t m = Get<MNK_M>(problemShape_);
        int64_t n = Get<MNK_N>(problemShape_);
        int64_t k = Get<MNK_K>(problemShape_);

        // 默认ND Format 
        auto layoutA = MakeLayoutA{}(m, k);  // ND layout for A
        auto layoutB = MakeLayoutB{}(k, n);  // ND layout for B
        auto layoutC = AscendC::Te::MakeNDLayout<CType>(m, n); // // ND layout for C

        // A,B,C Gm Tensor
        auto gmA = MakeTensor(MakeGMmemPtr(reinterpret_cast<__gm__ AType*>(blockMmadParams_.aGmAddr)), layoutA);
        auto gmB = MakeTensor(MakeGMmemPtr(reinterpret_cast<__gm__ BType*>(blockMmadParams_.bGmAddr)), layoutB);
        auto gmC = MakeTensor(MakeGMmemPtr(reinterpret_cast<__gm__ CType*>(blockMmadParams_.cGmAddr)), layoutC);

        // bias
        auto layoutBias = AscendC::Te::MakeNDLayout<BiasType>(1L, n);
        auto gmBias =
            MakeTensor(MakeGMmemPtr(reinterpret_cast<__gm__ BiasType*>(blockMmadParams_.biasGmAddr)), layoutBias);

        // Process tiles in ping-pong mode
        for (int64_t tileIdx = curBlockIdx; tileIdx < tileNum; tileIdx += blockNum) {
            auto tileShape = bs.GetBlockShape(tileIdx); // (m, n, k, b)
            auto tileCoord = bs.GetBlockCoord(tileIdx); // (m, n, k, b)
            auto gmBlockA =
                gmA(AscendC::MakeCoord(Get<MNK_M>(tileCoord), 0), AscendC::MakeShape(Get<MNK_M>(tileShape), Get<MNK_K>(tileShape)));
            auto gmBlockB =
                gmB(AscendC::MakeCoord(0, Get<MNK_N>(tileCoord)), AscendC::MakeShape(Get<MNK_K>(tileShape), Get<MNK_N>(tileShape)));
            auto gmBlockC =
                gmC(AscendC::MakeCoord(Get<MNK_M>(tileCoord), Get<MNK_N>(tileCoord)),
                    AscendC::MakeShape(Get<MNK_M>(tileShape), Get<MNK_N>(tileShape)));
            auto gmBlockBias = gmBias(AscendC::MakeCoord(0L, Get<MNK_N>(tileCoord)),
                    AscendC::MakeShape(1L, Get<MNK_N>(tileShape)));   
            blockMmadOp(gmBlockC, gmBlockA, gmBlockB, gmBlockBias, tileShape);
        }
        SetMMLayoutTransform(false);
        UnsetHf32(isHf32);
    }

    __aicore__ inline void ProcessMultiBatch(Params const &params, BlockSchedulerOp &bs)
    {
        uint64_t batchC3C4 = static_cast<uint64_t>(params.schParams.batchC3) * params.schParams.batchC4;
        uint64_t batchC2C3C4 = params.schParams.batchC2 * batchC3C4;
        uint64_t batchB3B4 = static_cast<uint64_t>(params.schParams.batchB3) * params.schParams.batchB4;
        uint64_t batchB2B3B4 = params.schParams.batchB2 * batchB3B4;
        uint64_t batchA3A4 = static_cast<uint64_t>(params.schParams.batchA3) * params.schParams.batchA4;
        uint64_t batchA2A3A4 = params.schParams.batchA2 * batchA3A4;
        uint32_t multiA1C1 = params.schParams.batchA1 / params.schParams.batchC1;
        uint32_t multiA2C2 = params.schParams.batchA2 / params.schParams.batchC2;
        uint32_t multiA3C3 = params.schParams.batchA3 / params.schParams.batchC3;
        uint32_t multiA4C4 = params.schParams.batchA4 / params.schParams.batchC4;
        uint32_t multiB1C1 = params.schParams.batchB1 / params.schParams.batchC1;
        uint32_t multiB2C2 = params.schParams.batchB2 / params.schParams.batchC2;
        uint32_t multiB3C3 = params.schParams.batchB3 / params.schParams.batchC3;
        uint32_t multiB4C4 = params.schParams.batchB4 / params.schParams.batchC4;

        uint64_t batchC1Offset = 0;
        uint64_t batchA1Offset = 0;
        uint64_t batchB1Offset = 0;
        uint64_t curBatchC = 1UL;
        uint64_t totalCnt = bs.GetTotalCnt() * params.problemShape.b;
        for (uint64_t b1Index = 0; b1Index < params.schParams.batchC1; ++b1Index) {
            uint64_t batchC2Offset = batchC1Offset;
            uint64_t batchA2Offset = batchA1Offset;
            uint64_t batchB2Offset = batchB1Offset;
            for (uint64_t b2Index = 0; b2Index < params.schParams.batchC2; ++b2Index) {
                uint64_t batchC3Offset = batchC2Offset;
                uint64_t batchA3Offset = batchA2Offset;
                uint64_t batchB3Offset = batchB2Offset;
                for (uint64_t b3Index = 0; b3Index < params.schParams.batchC3; ++b3Index) {
                    batchCOffset_ = batchC3Offset;
                    batchAOffset_ = batchA3Offset;
                    batchBOffset_ = batchB3Offset;
                    for (uint64_t b4Index = 0; b4Index < params.schParams.batchC4; ++b4Index) {
                        bool isTailRound =
                            curBatchC * bs.GetTotalCnt() > (totalCnt / AscendC::GetBlockNum()) * AscendC::GetBlockNum();
                        AddBatchOffset(params);
                        ProcessSingleBatch(params, bs, (params.problemShape.b - curBatchC), isTailRound);
                        curBatchC++;
                        batchCOffset_ += 1;
                        batchAOffset_ += multiA4C4;
                        batchBOffset_ += multiB4C4;
                    }
                    batchC3Offset += params.schParams.batchC4;
                    batchA3Offset += params.schParams.batchA4 * static_cast<uint64_t>(multiA3C3);
                    batchB3Offset += params.schParams.batchB4 * static_cast<uint64_t>(multiB3C3);
                }
                batchC2Offset += batchC3C4;
                batchA2Offset += batchA3A4 * multiA2C2;
                batchB2Offset += batchB3B4 * multiB2C2;
            }
            batchC1Offset += batchC2C3C4;
            batchA1Offset += batchA2A3A4 * multiA1C1;
            batchB1Offset += batchB2B3B4 * multiB1C1;
        }
    }

    __aicore__ inline void AddBatchOffset (Params const &params)
    {
        ResetGmAddr(params);
        aGmAddr_ += batchAOffset_ * params.problemShape.m * params.problemShape.k;
        if constexpr (FormatB == CubeFormat::NZ) {
            if constexpr (transB) {
                bGmAddr_ += batchBOffset_ * Cmct::Gemm::CeilDiv(params.problemShape.k, C0_SIZE_B8) *
                            Cmct::Gemm::CeilDiv(params.problemShape.n, AscendC::BLOCK_CUBE) * AscendC::BLOCK_CUBE *
                            C0_SIZE_B8;
            } else {
                bGmAddr_ += batchBOffset_ * Cmct::Gemm::CeilDiv(params.problemShape.n, C0_SIZE_B8) *
                            Cmct::Gemm::CeilDiv(params.problemShape.k, AscendC::BLOCK_CUBE) * AscendC::BLOCK_CUBE *
                            C0_SIZE_B8;
            }
        } else {
            bGmAddr_ += batchBOffset_ * params.problemShape.n * params.problemShape.k;
        }
        cGmAddr_ += batchCOffset_ * params.problemShape.m * params.problemShape.n;
    }

    __aicore__ inline void ResetGmAddr (Params const &params)
    {
        if ASCEND_IS_AIV {
            return;
        }

        aGmAddr_ = reinterpret_cast<__gm__ AType*>(params.mmadParams.aGmAddr);
        bGmAddr_ = reinterpret_cast<__gm__ BType*>(params.mmadParams.bGmAddr);
        cGmAddr_ = reinterpret_cast<__gm__ CType*>(params.mmadParams.cGmAddr);
        if (isBias_) {
            biasGmAddr_ = reinterpret_cast<__gm__ BiasType*>(params.mmadParams.biasGmAddr);
        }
    }
};

}  // namespace Kernel
}  // namespace Gemm
}  // namespace Cmct
#endif
