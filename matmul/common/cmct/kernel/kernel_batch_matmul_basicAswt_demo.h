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
class KernelMatmulBasic;

template <class ProblemShape_, class BlockMmadBuilder_, class BlockEpilogue_, class BlockScheduler_>
class KernelMatmulBasic<
    ProblemShape_, BlockMmadBuilder_, BlockEpilogue_, BlockScheduler_,
    AscendC::Std::enable_if_t<AscendC::Std::is_same_v<BlockEpilogue_, Block::BlockEpilogueEmpty>>> {
public:
    __aicore__ inline KernelMatmulBasic()
    {}
    __aicore__ inline ~KernelMatmulBasic()
    {}

    using BlockMmadBuilder = BlockMmadBuilder_;
    using ProblemShape = ProblemShape_;
    using BlockScheduler = BlockScheduler_;
    using BlockEpilogue = BlockEpilogue_;

    static constexpr bool transA = BlockMmadBuilder::transA;
    static constexpr bool transB = BlockMmadBuilder::transB;
    static constexpr CubeFormat formatB = BlockMmadBuilder::formatB;
    // schedulerOp
    using BlockSchedulerOp = typename Block::BlockSchedulerSelector<
        ProblemShape, typename BlockMmadBuilder::L1TileShape, typename BlockMmadBuilder::L0TileShape, BlockScheduler,
        transA, transB>::SchedulerOp;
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
    static constexpr bool isNdFormat = (formatB == CubeFormat::ND);
    static constexpr bool isFp32 = (std::is_same_v<BType, float>);

    // ND layout
    using MakeLayoutA =
        AscendC::Std::conditional_t<transA, AscendC::Te::DNLayoutFormat<AType>, AscendC::Te::NDLayoutFormat<AType>>;
    // ND| NZ layout
    using MakeLayoutB = AscendC::Std::conditional_t<
        transB,
        AscendC::Std::conditional_t<
            formatB == CubeFormat::NZ, AscendC::Te::ZnLayoutFormat<BType>, AscendC::Te::DNLayoutFormat<BType>>,
        AscendC::Std::conditional_t<
            formatB == CubeFormat::NZ, AscendC::Te::NzLayoutFormat<BType>, AscendC::Te::NDLayoutFormat<BType>>>;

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

    __aicore__ inline static TupleShape ToShapeTuple(ProblemShape const& shape)
    {
        return {shape.m, shape.n, shape.k, shape.b};
    }

    __aicore__ inline void Init(Params const& params)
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
        // 初始化mmad
        BlockMmadOp blockMmadOp;
        int64_t curBlockIdx = AscendC::GetBlockIdx();
        int64_t blockNum = AscendC::GetBlockNum();
        Init(params);

        // 初始化blockScheduler
        BlockSchedulerOp bs(params.problemShape, curBlockIdx, blockNum, params.schParams, isFp32, isNdFormat);

        int64_t tileNum = bs.GetTileNum() / Get<MNK_B>(problemShape_);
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
            problemShape_, tileL1, tileL0, isBias_, bs.GetL1BuferNum_(), bs.GetL0cDB(), bs.GetNonContinuousParams(),
            bs.isSplitSingleK_);

        int64_t m = Get<MNK_M>(problemShape_);
        int64_t n = Get<MNK_N>(problemShape_);
        int64_t k = Get<MNK_K>(problemShape_);
        int64_t batchNum = Get<MNK_B>(problemShape_);

        // 默认ND Format
        auto layoutA = MakeLayoutA{}(m, k);                    // ND layout for A
        auto layoutB = MakeLayoutB{}(k, n);                    // ND layout for B
        auto layoutC = AscendC::Te::MakeNDLayout<CType>(m, n); // // ND layout for C

        for (int64_t batchIdx = 0; batchIdx < batchNum; ++batchIdx)
        {
            // A,B,C Gm Tensor
            auto gmA = MakeTensor(MakeGMmemPtr(reinterpret_cast<__gm__ AType*>(blockMmadParams_.aGmAddr) + batchIdx * m * k), layoutA);
            auto gmB = MakeTensor(MakeGMmemPtr(reinterpret_cast<__gm__ BType*>(blockMmadParams_.bGmAddr) + batchIdx * k * n), layoutB);
            auto gmC = MakeTensor(MakeGMmemPtr(reinterpret_cast<__gm__ CType*>(blockMmadParams_.cGmAddr) + batchIdx * m * n), layoutC);
            // 使能双页表
            // if (bs.GetBL2CacheDisable()) {
            //     gmB.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            // }
            // if (bs.GetAL2CacheDisable()) {
            //     gmA.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            // }
            // bias
            auto layoutBias = AscendC::Te::MakeNDLayout<BiasType>(1L, n);
            auto gmBias =
                MakeTensor(MakeGMmemPtr(reinterpret_cast<__gm__ BiasType*>(blockMmadParams_.biasGmAddr)), layoutBias);

            // Process tiles in ping-pong mode
            for (int64_t tileIdx = curBlockIdx; tileIdx < tileNum; tileIdx += blockNum) {
                // auto tileShape = bs.GetBlockShape(tileIdx); // (m, n, k, b)
                auto tileShape = bs.template GetBlockShape<formatB, transB, BType>(tileIdx, 0, 0); // 非全载
                auto tileCoord = bs.GetBlockCoord(tileIdx);                                        // (m, n, k, b)
                auto coordM = Get<MNK_M>(tileCoord);
                auto coordN = Get<MNK_N>(tileCoord);
                auto shapeM = Get<MNK_M>(tileShape);
                auto shapeN = Get<MNK_N>(tileShape);
                auto shapeK = Get<MNK_K>(tileShape);
                if constexpr (formatB == CubeFormat::NZ) {
                    tileCoord = bs.GetSingleBlockCoord(tileIdx);
                    // NZ场景下获取到的是mTileID和nTileId 需要转化为mOffset和nOffset
                    coordM = Get<MNK_M>(tileCoord);
                    coordN = Get<MNK_N>(tileCoord);
                    int64_t mL1 = Get<MNK_M>(tileL1);
                    int64_t nL1 = Get<MNK_N>(tileL1);
                    int64_t mSplitOffset_ = Get<MNK_M>(bs.GetSplitOffset());
                    int64_t nSplitOffset_ = Get<MNK_N>(bs.GetSplitOffset());
                    int64_t mL1NormCnt_ = Get<0>(bs.GetTailParams());
                    int64_t mL1TailMain_ = Get<1>(bs.GetTailParams());
                    int64_t nL1NormCnt_ = Get<2>(bs.GetTailParams());
                    int64_t nL1TailMain_ = Get<3>(bs.GetTailParams());
                    int64_t mOffset = coordM * mL1 + mSplitOffset_;
                    int64_t nOffset = coordN * nL1 + nSplitOffset_;
                    if (coordM > mL1NormCnt_) {
                        mOffset = mL1NormCnt_ * mL1 + (coordM - mL1NormCnt_) * mL1TailMain_ + mSplitOffset_;
                    }
                    if (coordN > nL1NormCnt_) {
                        nOffset = nL1NormCnt_ * nL1 + (coordN - nL1NormCnt_) * nL1TailMain_ + nSplitOffset_;
                    }
                    // 转化后再次赋值
                    coordM = mOffset;
                    coordN = nOffset;
                }
                // Block offset
                auto gmBlockA = gmA(AscendC::MakeCoord(coordM, 0L), AscendC::MakeShape(shapeM, shapeK));
                auto gmBlockB = gmB(AscendC::MakeCoord(0L, coordN), AscendC::MakeShape(shapeK, shapeN));
                auto gmBlockC = gmC(AscendC::MakeCoord(coordM, coordN), AscendC::MakeShape(shapeM, shapeN));
                auto gmBlockBias = gmBias(AscendC::MakeCoord(0L, coordN), AscendC::MakeShape(1L, shapeN));
                blockMmadOp(gmBlockC, gmBlockA, gmBlockB, gmBlockBias, tileShape, tileIdx == curBlockIdx);
            }
        }
        SetMMLayoutTransform(false);
        UnsetHf32(isHf32);
    }
};

} // namespace Kernel
} // namespace Gemm
} // namespace Cmct
#endif