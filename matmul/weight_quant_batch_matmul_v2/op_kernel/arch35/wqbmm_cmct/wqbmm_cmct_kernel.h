/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file wqbmm_cmct_kernel.h
 * \brief wqbmmv2 自研 cmct 风格组件的 kernel 层：GlobalTensor 初始化、实例化 scheduler + mmad、
 *        tile -> m -> n 循环驱动 mmad。逻辑对标 matmul/common/cmct/kernel/kernel_matmul_without_que.h，
 *        砍掉 host 侧校验与 splitK / NZ / 全载分支（ASW 仅 ND 非全载）。
 */
#pragma once

#define ASCENDC_CUBE_ONLY
#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif

#include "wqbmm_cmct_utils.h"
#include "wqbmm_cmct_coord.h"
#include "wqbmm_cmct_policy.h"
#include "wqbmm_cmct_block_scheduler.h"
#include "wqbmm_cmct_block_mmad_builder.h"

namespace WeightQuantBatchMatmulV2::Arch35::WqbmmCmct {

template <class ProblemShape_, class BlockMmadBuilder_, class BlockScheduler_>
class WqbmmKernelMatmul {
public:
    using ProblemShape = ProblemShape_;
    using BlockMmadBuilder = BlockMmadBuilder_;
    using BlockScheduler = BlockScheduler_;

    static constexpr bool transA = BlockMmadBuilder::transA;
    static constexpr bool transB = BlockMmadBuilder::transB;
    // 经 Selector 两段式挂钩解析调度器本体
    using BlockSchedulerOp =
        typename WqbmmBlockSchedulerSelector<ProblemShape, typename BlockMmadBuilder::L1TileShape,
                                             typename BlockMmadBuilder::L0TileShape, BlockScheduler, transA,
                                             transB>::SchedulerOp;
    using BlockMmadOp = typename BlockMmadBuilder::BlockMmadOp;
    using BlockMmadParams = typename BlockMmadBuilder::Params;
    using BlockSchedulerParams = typename BlockSchedulerOp::Params;
    using AType = typename BlockMmadBuilder::AType;
    using BType = typename BlockMmadBuilder::BType;
    using CType = typename BlockMmadBuilder::CType;
    using BiasType = typename BlockMmadBuilder::BiasType;

    using TupleShape = AscendC::Shape<int64_t, int64_t, int64_t, int64_t>;
    using TupleL1L0Shape = AscendC::Shape<int64_t, int64_t, int64_t, int64_t, int64_t, int64_t>;
    using BlockCoord = AscendC::Coord<int64_t, int64_t, int64_t, int64_t>;

    struct Params {
        ProblemShape problemShape;
        BlockMmadParams mmadParams;
        BlockSchedulerParams schParams;
    };

    __aicore__ inline void operator()(const Params& params)
    {
        if ASCEND_IS_AIV {
            return;
        }
        int64_t curBlockIdx = AscendC::GetBlockIdx();
        int64_t blockNum = AscendC::GetBlockNum();
        // Init GlobalTensor
        problemShape_ = {params.problemShape.m, params.problemShape.n, params.problemShape.k, params.problemShape.b};
        aGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ AType*>(params.mmadParams.aGM));
        bGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ BType*>(params.mmadParams.bGM));
        cGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ CType*>(params.mmadParams.cGM));
        scaleGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(params.mmadParams.scaleGM));
        isBias_ = (params.mmadParams.biasGM != nullptr);
        if (isBias_) {
            biasGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ BiasType*>(params.mmadParams.biasGM));
        }

        BlockMmadOp blockMmadOp;
        BlockSchedulerOp bs(params.problemShape, curBlockIdx, blockNum, params.schParams);
        SetL2CacheHint<AType, BType>(bs.l2CacheDisable_, aGlobal_, bGlobal_);
        int64_t tileNum = bs.GetTileNum();
        TupleShape tileL1 = bs.GetTileL1Shape();
        TupleShape tileL0 = bs.GetTileL0Shape();
        int64_t realBlockNum = bs.GetBlockNum(params.problemShape, blockNum);
        if (curBlockIdx >= realBlockNum) {
            return;
        }

        AscendC::SetMMLayoutTransform(true);
        blockMmadOp.Init(problemShape_, tileL1, tileL0, isBias_, bs.GetL1BuferNum(), bs.GetL0cDB(),
                         bs.GetShiftValue());
        if constexpr (BlockMmadOp::antiQuantMode == WqbmmAntiQuantMode::PER_TENSOR) {
            blockMmadOp.CacheQuantScalar(LoadQuantScalarFromGm(params.mmadParams.scaleGM));
        }
        uint64_t curML1 = static_cast<uint64_t>(Get<MNK_M>(tileL1));
        uint64_t curNL1 = static_cast<uint64_t>(Get<MNK_N>(tileL1));
        int64_t n = Get<MNK_N>(problemShape_);
        for (int64_t tileIdx = curBlockIdx; tileIdx < tileNum; tileIdx += blockNum) {
            // mIter（ASW stepM/stepN 恒为 1，循环通常只执行一次）
            for (uint64_t mOffset = 0; mOffset < curML1; mOffset += Get<0>(tileL0)) {
                // nIter
                for (uint64_t nOffset = 0; nOffset < curNL1; nOffset += Get<1>(tileL0)) {
                    TupleL1L0Shape blockShape = bs.GetBlockShape(tileIdx, mOffset, nOffset);
                    if (Get<0>(blockShape) <= 0 || Get<1>(blockShape) <= 0) {
                        AscendC::SetMMLayoutTransform(false);
                        return;
                    }
                    BlockCoord blockCoord = bs.GetBlockCoord(tileIdx);
                    auto blockOffset = GetOffsetNd(blockCoord, problemShape_, transA, transB, isBias_);
                    int64_t offsetA = Get<0>(blockOffset);
                    int64_t offsetB = Get<1>(blockOffset);
                    int64_t offsetC = Get<2>(blockOffset);
                    int64_t offsetBias = Get<3>(blockOffset);
                    offsetC += mOffset * n + nOffset;
                    // per-channel scale 与 bias 均按 N 索引，共用 offsetBias 作为 GM 偏移
                    blockMmadOp(cGlobal_[offsetC], aGlobal_[offsetA], bGlobal_[offsetB], biasGlobal_[offsetBias],
                                scaleGlobal_[offsetBias], blockShape, tileIdx == curBlockIdx);
                }
            }
        }
        AscendC::SetMMLayoutTransform(false);
    }

private:
    AscendC::GlobalTensor<AType> aGlobal_;
    AscendC::GlobalTensor<BType> bGlobal_;
    AscendC::GlobalTensor<CType> cGlobal_;
    AscendC::GlobalTensor<BiasType> biasGlobal_;
    AscendC::GlobalTensor<uint64_t> scaleGlobal_;
    TupleShape problemShape_{};
    bool isBias_ = false;
};

} // namespace WeightQuantBatchMatmulV2::Arch35::WqbmmCmct
