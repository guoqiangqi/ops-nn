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
 * \file kernel_matmul_demo.h
 * \brief
 */

#ifndef MATMUL_KERNEL_KERNEL_MATMUL_WITHOUT_QUE_H
#define MATMUL_KERNEL_KERNEL_MATMUL_WITHOUT_QUE_H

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

#include "../block/block_mmad_pingpong_demo.h"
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
class KernelMatmulBasic<ProblemShape_, BlockMmadBuilder_, BlockEpilogue_, BlockScheduler_,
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
    using TupleL1L0Shape = Shape<int64_t, int64_t, int64_t, int64_t, int64_t, int64_t>;
    using TupleShape = Shape<int64_t, int64_t, int64_t, int64_t>;
    using BlockShape = Shape<int64_t, int64_t, int64_t, int64_t>;
    using BlockCoord = Coord<int64_t, int64_t, int64_t, int64_t>;

    // ND layout
    using NDLayout = AscendC::Layout<AscendC::Shape<int64_t, int64_t>, AscendC::Stride<int64_t, int64_t>>;

    // no need to have tensortrait
    // AscendC::GlobalTensor<AType> aGlobal_;
    // AscendC::GlobalTensor<BType> bGlobal_;
    // AscendC::GlobalTensor<CType> cGlobal_;
    // AscendC::GlobalTensor<BiasType> biasGlobal_;
    // using ReturnTypeA = decltype(AscendC::Te::MakeTensor(MakeGMemPtr(ReinerpretCast)))

    // shape
    TupleShape problemShape_{};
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
        BlockMmadParams blockMmadParams_ = params.mmadParams;
        int64_t m = Get<MNK_M>(problemShape_);
        int64_t n = Get<MNK_N>(problemShape_);
        int64_t k = Get<MNK_K>(problemShape_);
        // Init GlobalTensor
        // aGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ AType *>(blockMmadParams_.aGmAddr));
        // bGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ BType *>(blockMmadParams_.bGmAddr));
        // cGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ CType *>(blockMmadParams_.cGmAddr));
        if (blockMmadParams_.biasGmAddr != nullptr) {
            isBias_ = true;
            // biasGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ BiasType *>(blockMmadParams_.biasGmAddr));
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
            problemShape_, tileL1, tileL0, isBias_, bs.GetL1BuferNum_(), bs.GetL0cDB(), bs.GetSliceParams());
        // Process tiles in ping-pong mode
        uint64_t curML1 = Get<MNK_M>(tileL1);
        uint64_t curNL1 = Get<MNK_N>(tileL1);
        int64_t m = Get<MNK_M>(problemShape_);
        int64_t n = Get<MNK_N>(problemShape_);
        int64_t k = Get<MNK_K>(problemShape_);
        // 默认NDFormat 连续 false false
        auto layoutA = AscendC::MakeLayout(AscendC::MakeShape(m, k));
        auto layoutB = AscendC::MakeLayout(AscendC::MakeShape(k, n));
        auto layoutC = AscendC::MakeLayout(AscendC::MakeShape(m, n));
        if constexpr (transA) {
            layoutA = AscendC::MakeLayout(AscendC::MakeShape(m, k), AscendC::MakeStride(1, m));
        }
        if constexpr (transB) {
            layoutB = AscendC::MakeLayout(AscendC::MakeShape(k, n), AscendC::MakeStride(1, k));
        }
        // aGm
        auto gmA = MakeTensor(MakeGmemPtr<AType>(reinterpret_cast<__gm__ AType*>(blockMmadParams_.aGmAddr)), layoutA);
        auto gmB = MakeTensor(MakeGmemPtr<BType>(reinterpret_cast<__gm__ BType*>(blockMmadParams_.bGmAddr)), layoutB);
        auto gmA = MakeTensor(MakeGmemPtr<CType>(reinterpret_cast<__gm__ CType*>(blockMmadParams_.cGmAddr)), layoutC);
        for (int64_t tileIdx = curBlockIdx; tileIdx < tileNum; tileIdx += blockNum) {
            TileShape tileShape = bs.GetBlockShape(tileIdx); // (m, n, k, b)
            TileCoord tileCoord = bs.GetBlockCoord(tileIdx); // (m, n, k, b)
            auto gmBlockA = gmA(MakeCoord(Get<0>(tileCoord), 0), MakeShape(Get<0>(tileShape), Get<2>(tileShape)));
            auto gmBlockB = gmA(MakeCoord(0, Get<1>(tileCoord)), MakeShape(Get<2>(tileShape), Get<1>(tileShape)));
            auto gmBlockC =
                gmA(MakeCoord(Get<0>(tileCoord), Get<1>(tileCoord)), MakeShape(Get<0>(tileShape), Get<1>(tileShape)));
            blockMmadOp(gmBlockC, gmBlockA, gmBlockB, tileShape);
            // cal offset between blocks
            // int64_t offsetA = Get<0>(blockOffset);
            // int64_t offsetB = Get<1>(blockOffset);
            // int64_t offsetC = Get<2>(blockOffset);
            // int64_t offsetBias = Get<3>(blockOffset);
            // offsetC += mOffset * n + nOffset;
            // blockMmadOp.template operator()<AscendC::GlobalTensor<CType>, BlockMmadBuilder::formatB>(
            //     cGlobal_[offsetC], aGlobal_[offsetA], bGlobal_[offsetB], biasGlobal_[offsetBias], blockShape,
            //     mOffset, nOffset, tileIdx == curBlockIdx);
        }
        SetMMLayoutTransform(false);
        UnsetHf32(isHf32);
    }
};

}  // namespace Kernel
}  // namespace Gemm
}  // namespace Cmct
#endif
