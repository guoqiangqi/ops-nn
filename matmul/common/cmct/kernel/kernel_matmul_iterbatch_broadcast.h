/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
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
#include "../block/block_mmad_iterbatch_broadcast.h"
#include "../block/block_mmad_builder.h"
#include "../epilogue/block_epilogue_empty.h"

#include "../block/block_scheduler_utils.h"
#include "../block/block_scheduler_policy.h"

namespace Cmct {
namespace Gemm {
namespace Kernel {

template <
    class ProblemShape_, class BlockMmadBuilder_, class BlockEpilogue_, class BlockScheduler_, typename Enable_ = void>
class KernelMatMulIterBatchBroadcast {
    static_assert(AscendC::Std::always_false_v<BlockEpilogue_>, "BlockMmad is not matched for this BlockEpilogue");
};

template <class ProblemShape_, class BlockMmadBuilder_, class BlockEpilogue_, class BlockScheduler_>
class KernelMatMulIterBatchBroadcast<
    ProblemShape_, BlockMmadBuilder_, BlockEpilogue_, BlockScheduler_,
    AscendC::Std::enable_if_t<
        AscendC::Std::is_base_of_v<BlockEpilogue_, Block::BlockEpilogueEmpty> &&
        (AscendC::Std::is_same_v<
             MatmulIterBatchBroadcast<AscendC::Shape<_0, _0, _0, _0>, OP_TYPE_EMPTY>,
             typename BlockMmadBuilder_::BlockMatmulPolicy> ||
         AscendC::Std::is_same_v<
             MatmulIterBatchBroadcast<AscendC::Shape<_0, _0, _0, _0>, OP_TYPE_RELU>,
             typename BlockMmadBuilder_::BlockMatmulPolicy>)>> {
public:
    __aicore__ inline KernelMatMulIterBatchBroadcast() {}
    __aicore__ inline ~KernelMatMulIterBatchBroadcast() {}

    using BlockMmadBuilder = BlockMmadBuilder_;
    using ProblemShape = ProblemShape_;
    using BlockScheduler = BlockScheduler_;
    using BlockEpilogue = BlockEpilogue_;

    static constexpr bool transA = BlockMmadBuilder::transA;
    static constexpr bool transB = BlockMmadBuilder::transB;

    using BlockSchedulerOp =
        typename Block::BlockSchedulerSelector<ProblemShape, typename BlockMmadBuilder::L1TileShape,
                                               typename BlockMmadBuilder::L0TileShape, BlockScheduler, transA,
                                               transB>::SchedulerOp;
    using BlockMmadOp = typename BlockMmadBuilder::BlockMmadOp;
    using BlockMmadArguments = typename BlockMmadBuilder::Arguments;
    using BlockMmadParams = typename BlockMmadBuilder::Params;
    using BlockEpilogueParams = typename BlockEpilogue::Params;
    using BlockSchedulerParams = typename BlockSchedulerOp::Params;
    using AType = typename BlockMmadBuilder::AType;
    using BType = typename BlockMmadBuilder::BType;
    using CType = typename BlockMmadBuilder::CType;
    using BiasType = typename BlockMmadBuilder::BiasType;
    using TupleShape = AscendC::Shape<int64_t, int64_t, int64_t, int64_t>;

    AscendC::GlobalTensor<AType> aGlobal_;
    AscendC::GlobalTensor<BType> bGlobal_;
    AscendC::GlobalTensor<CType> cGlobal_;
    AscendC::GlobalTensor<BiasType> biasGlobal_;
    TupleShape problemShape_{};
    bool isBias_ = false;
    uint64_t m_{0};
    uint64_t n_{0};
    uint64_t k_{0};
    uint64_t b_{0};

    static constexpr int ITERBATCH_L1_IDX = 0;
    static constexpr int ITERBATCH_L0_IDX = 1;
    static constexpr int BROADCAST_AXIS_A_IDX = 2;
    static constexpr int BROADCAST_AXIS_B_IDX = 3;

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
        BlockMmadParams blockMmadParams_ = params.mmadParams;
        m_ = Get<MNK_M>(problemShape_);
        n_ = Get<MNK_N>(problemShape_);
        k_ = Get<MNK_K>(problemShape_);
        b_ = Get<MNK_B>(problemShape_);
        aGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ AType*>(blockMmadParams_.aGmAddr));
        bGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ BType*>(blockMmadParams_.bGmAddr));
        cGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ CType*>(blockMmadParams_.cGmAddr));
        if (blockMmadParams_.biasGmAddr != nullptr) {
            isBias_ = true;
            biasGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ BiasType *>(blockMmadParams_.biasGmAddr));
        }
    }

    __host_aicore__ static Status CheckShape(ProblemShape const& shape)
    {
        int64_t m = shape.m;
        int64_t n = shape.n;
        int64_t k = shape.k;
        int64_t b = shape.b;
        if (b > INT32_MAX) {
            return Status::batchErrorExcceedsLimit;
        }
        if (m > INT32_MAX || n > INT32_MAX || k > INT32_MAX) {
            return Status::mnkErrorExceedsLimit;
        }
        if (!transA && k > MATRIX_INNER_DIM_LIMIT_SIZE) {
            return Status::mkErrorMatrixExceedsLimit;
        }
        if (transA && m > MATRIX_INNER_DIM_LIMIT_SIZE) {
            return Status::kmErrorMatrixExceedsLimit;
        }
        if (!transB && n > MATRIX_INNER_DIM_LIMIT_SIZE) {
            return Status::knErrorMatrixExceedsLimit;
        }
        if (transB && k > MATRIX_INNER_DIM_LIMIT_SIZE) {
            return Status::nkErrorMatrixExceedsLimit;
        }
        return Status::success;
    }

    __host_aicore__ static Status CanImplement(Arguments const &args)
    {
        CHECK_AND_RETURN(CheckShape(args.problemShape));
        CHECK_AND_RETURN(BlockMmadBuilder::CanImplement(args.mmadArgs));
        return Status::success;
    }

    __host_aicore__ static size_t GetWorkspaceSize(ProblemShape shape, int64_t blockNum)
    {
        return BlockMmadBuilder::GetWorkspaceSize();
    }

    __host_aicore__ static Params InitParams(Arguments const &args, GM_ADDR workspace)
    {
        BlockMmadParams mmadParams = BlockMmadBuilder::InitParams(args.mmadArgs);
        Params params = {args.problemShape, mmadParams, {}};
        return params;
    }

    __aicore__ inline int64_t GetBroadcastOffsetA(int64_t curBatchIdx, BlockSchedulerOp& bs)
    {
        if (bs.GetBroadcastAxisA() >= 4) {
            return curBatchIdx * m_ * k_;
        }
        int64_t cDim1 = bs.GetCBatchDim(1);
        int64_t cDim2 = bs.GetCBatchDim(2);
        int64_t cDim3 = bs.GetCBatchDim(3);
        int64_t batchC0 = curBatchIdx / (cDim1 * cDim2 * cDim3);
        int64_t batchC1 = (curBatchIdx % (cDim1 * cDim2 * cDim3)) / (cDim2 * cDim3);
        int64_t batchC2 = (curBatchIdx % (cDim2 * cDim3)) / cDim3;
        int64_t batchC3 = curBatchIdx % cDim3;

        int64_t aDim0 = bs.GetABatchDim(0);
        int64_t aDim1 = bs.GetABatchDim(1);
        int64_t aDim2 = bs.GetABatchDim(2);
        int64_t aDim3 = bs.GetABatchDim(3);

        int64_t batchA0 = batchC0 % aDim0;
        int64_t batchA1 = batchC1 % aDim1;
        int64_t batchA2 = batchC2 % aDim2;
        int64_t batchA3 = batchC3 % aDim3;

        return (batchA0 * aDim1 * aDim2 * aDim3 + batchA1 * aDim2 * aDim3 +
                batchA2 * aDim3 + batchA3) * m_ * k_;
    }

    __aicore__ inline int64_t GetBroadcastOffsetB(int64_t curBatchIdx, BlockSchedulerOp& bs)
    {
        if (bs.GetBroadcastAxisB() >= 4) {
            if (innerBatch_ > 0) {
                if (transB) {
                    return curBatchIdx * k_;
                } else {
                    return curBatchIdx * n_;
                }
            }
            return curBatchIdx * k_ * n_;
        }
        int64_t cDim1 = bs.GetCBatchDim(1);
        int64_t cDim2 = bs.GetCBatchDim(2);
        int64_t cDim3 = bs.GetCBatchDim(3);
        int64_t batchC0 = curBatchIdx / (cDim1 * cDim2 * cDim3);
        int64_t batchC1 = (curBatchIdx % (cDim1 * cDim2 * cDim3)) / (cDim2 * cDim3);
        int64_t batchC2 = (curBatchIdx % (cDim2 * cDim3)) / cDim3;
        int64_t batchC3 = curBatchIdx % cDim3;

        int64_t bDim0 = bs.GetBBatchDim(0);
        int64_t bDim1 = bs.GetBBatchDim(1);
        int64_t bDim2 = bs.GetBBatchDim(2);
        int64_t bDim3 = bs.GetBBatchDim(3);

        int64_t batchB0 = batchC0 % bDim0;
        int64_t batchB1 = batchC1 % bDim1;
        int64_t batchB2 = batchC2 % bDim2;
        int64_t batchB3 = batchC3 % bDim3;

        int64_t flatBatchB = batchB0 * bDim1 * bDim2 * bDim3 + batchB1 * bDim2 * bDim3 +
                             batchB2 * bDim3 + batchB3;
        if (innerBatch_ > 0) {
            if (transB) {
                return flatBatchB * k_;
            } else {
                return flatBatchB * n_;
            }
        }
        return flatBatchB * k_ * n_;
    }

    uint64_t innerBatch_{0};

    __aicore__ inline void operator()(Params const& params)
    {
        BlockEpilogue epilogueOp;
        BlockMmadOp blockMmadOp;
        int64_t curBlockIdx = GetCurrentBlockIdx();
        int64_t blockNum = AscendC::GetBlockNum();
        Init(params);
        BlockSchedulerOp bs(params.problemShape, curBlockIdx, blockNum, params.schParams);
        if (bs.GetBL2CacheDisable() && params.mmadParams.aGmAddr != params.mmadParams.bGmAddr) {
            bGlobal_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        }
        if (bs.GetAL2CacheDisable() && params.mmadParams.aGmAddr != params.mmadParams.bGmAddr) {
            aGlobal_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        }
        int64_t tileNum = bs.GetTileNum();
        TupleShape iterBatchTuple = bs.GetIterBatchTuple();
        TupleShape tileL0Tuple = bs.GetTileL0Tuple();
        uint64_t mainIterBatchL1 = Get<ITERBATCH_L1_IDX>(iterBatchTuple);
        uint64_t mainIterBatchL0 = Get<ITERBATCH_L0_IDX>(iterBatchTuple);
        int64_t broadcastAxisA = Get<BROADCAST_AXIS_A_IDX>(iterBatchTuple);
        int64_t broadcastAxisB = Get<BROADCAST_AXIS_B_IDX>(iterBatchTuple);
        uint64_t baseM = Get<0>(tileL0Tuple);
        uint64_t baseN = Get<1>(tileL0Tuple);
        uint64_t baseK = Get<2>(tileL0Tuple);
        int64_t realBlockNum = bs.GetBlockNum(params.problemShape, blockNum);
        innerBatch_ = bs.GetInnerBatch();
        if (curBlockIdx >= realBlockNum) {
            return;
        }
        blockMmadOp.Init(problemShape_, innerBatch_, mainIterBatchL1, isBias_, broadcastAxisA, broadcastAxisB);
        if (bs.GetHf32Flag()) {
            AscendC::SetHF32Mode(1);
            AscendC::SetHF32TransMode(1);
        }
        bool isPreLoadRound = true;
        bool isFinalRound = false;
        for (int64_t tileIdx = curBlockIdx; tileIdx < tileNum; tileIdx += blockNum) {
            auto blockShape = bs.GetBlockShape(tileIdx);
            auto blockCoord = bs.GetBlockCoord(tileIdx);
            int64_t startBatchIdx = Get<MNK_B>(blockCoord);
            int64_t offsetA = GetBroadcastOffsetA(startBatchIdx, bs);
            int64_t offsetB = GetBroadcastOffsetB(startBatchIdx, bs);
            int64_t offsetC = startBatchIdx * m_ * n_;
            uint64_t curIterBatchL1 = (tileIdx + 1 == tileNum) ? (b_ - tileIdx * mainIterBatchL1) : mainIterBatchL1;
            uint64_t nextIterBatchL1 = (tileIdx + 1 + blockNum == tileNum) ?
                                       (b_ - (tileIdx + blockNum) * mainIterBatchL1) : mainIterBatchL1;
            if (tileIdx + blockNum >= tileNum) {
                isFinalRound = true;
            }
            if ASCEND_IS_NOT_AIV {
                blockMmadOp(
                    cGlobal_[offsetC], aGlobal_[offsetA], bGlobal_[offsetB], biasGlobal_, blockNum, curIterBatchL1,
                    nextIterBatchL1, mainIterBatchL1, mainIterBatchL0, baseM, baseN, baseK, isPreLoadRound,
                    isFinalRound);
                isPreLoadRound = false;
            }
        }
        if (bs.GetHf32Flag()) {
            AscendC::SetHF32Mode(0);
        }
    }
};

} // namespace Kernel
} // namespace Gemm
} // namespace Cmct
