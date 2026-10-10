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
 * \file kernel_tqbmm_mx.h
 * \brief  tqbmm 专用：batch 在中间(A=[M,B,K]/C=[M,B,N]/scaleA=[M,B,G]) 的 MX(含 hif4) GEMM。
 *         复用 qbmm 的 BlockMmadMx + BlockScheduler，通过"跳搬"(非连续 stride 拷贝)实现转置：
 *           - A     的 M 行 stride = B*K  (CopyInA1     的 srcDValue)
 *           - C     的 M 行 stride = B*N  (CopyL0cToGM  的 dstStride)
 *           - scaleA 的 M 行 stride = B*G  (CopyInScaleA 的 srcDValue)
 *         B 为 batch-first [B,N,K]，转置/非转置由 Block 的 bLayout(Zn/Nz) 原生处理，无需跳搬。
 *         offset 复用 Coordinate::GetQuantOffset(正确含 tail/load-balance)，再乘 batch 因子 B
 *         得到 [M,B,K]/[M,B,N]/[M,B,G] 的 M 行偏移；batch 偏移(A=K, C=N, B=N*K) 单独累加。
 */
#pragma once

#include "../block/block_scheduler_policy.h"
#include "../block/block_scheduler_utils.h"
#include "../block/block_scheduler_qbmm.h"
#include "../epilogue/block_epilogue_empty.h"
#include "../block/block_mmad_mx.h"
#include "kernel_qbmm_mx.h"
#include "../utils/coord_utils.h"
#include "../utils/quant_batch_matmul_constant.h"

using namespace Cmct;
using namespace Cmct::Gemm;

namespace TqbmmMxCmct {

template <class BlockMmad, uint64_t FULL_LOAD_MODE = 0>
class QuantMmBatchMX {
public:
    __aicore__ inline QuantMmBatchMX() {}
    __aicore__ inline ~QuantMmBatchMX() {}

    static constexpr bool transA = BlockMmad::transA;
    static constexpr bool transB = BlockMmad::transB;

    using BlockMmadParams = typename BlockMmad::Params;
    using L1Params = typename BlockMmad::L1Params;
    using AType = typename BlockMmad::AType;
    using BType = typename BlockMmad::BType;
    using CType = typename BlockMmad::CType;
    using BiasType = typename BlockMmad::BiasType;
    using ScaleType = typename BlockMmad::ScaleType;
    using LayoutB = typename BlockMmad::LayoutB;
    static constexpr CubeFormat FormatB = TagToFormat<LayoutB>::format;

    using ProblemShape = MatmulShape;
    using TupleShape = AscendC::Shape<int64_t, int64_t, int64_t>;
    using BlockShape = AscendC::Shape<int64_t, int64_t, int64_t, int64_t>;
    using BlockCoord = AscendC::Coord<int64_t, int64_t, int64_t, int64_t>;
    using BlockOffset = AscendC::Shape<int64_t, int64_t, int64_t, int64_t, int64_t, int64_t>;
    using CoordClass = Coordinate<transA, transB, CubeFormat::ND, FormatB, CubeFormat::ND>;
    using BlockScheduler = Cmct::Gemm::QuantBatchMatmulV3Scheduler<FULL_LOAD_MODE>;
    using BlockSchedulerOp = typename Block::BlockSchedulerSelector<
        ProblemShape, typename BlockMmad::L1TileShape, typename BlockMmad::L0TileShape, BlockScheduler, transA, transB,
        AType>::SchedulerOp;
    using BlockSchedulerParams = typename BlockSchedulerOp::Params;
    using QBMMTiling = typename Kernel::QuantMmBatchMX<ProblemShape, BlockMmad, Block::BlockEpilogueEmpty,
                                                       BlockScheduler, false>::QBMMTiling;

    struct Params {
        ProblemShape problemShape;
        BlockMmadParams mmadParams;
        L1Params l1Params;
        BlockSchedulerParams schParams;
        QBMMTiling qbmmParams;
    };

public:
    __aicore__ inline void Init(const Params& params);
    __aicore__ inline void Run(const Params& params);
    __aicore__ inline void operator()(const Params& params)
    {
        Run(params);
    }

private:
    __aicore__ inline void ProcessSingleBatch(const Params& params, BlockSchedulerOp& bs, bool isTailRound);
    __aicore__ inline void AddBatchOffset(const Params& params);
    __aicore__ inline void RescaleBatchInMiddle();

private:
    BlockMmad mmadOp_;
    BlockOffset blockOffset_{0, 0, 0, 0, 0, 0};
    AscendC::GlobalTensor<AType> aGlobal_;
    AscendC::GlobalTensor<BType> bGlobal_;
    AscendC::GlobalTensor<CType> cGlobal_;
    AscendC::GlobalTensor<BiasType> biasGlobal_;
    AscendC::GlobalTensor<ScaleType> x1scaleGlobal_;
    AscendC::GlobalTensor<ScaleType> x2scaleGlobal_;
    uint64_t batch_{1};       // 总batch数(B)
    uint64_t m_{1};
    uint64_t n_{1};
    uint64_t k_{1};
    uint64_t scaleGroup_{1};  // G = CeilDiv(k,64)
    uint64_t batchAOffset_{0};
    uint64_t batchBOffset_{0};
    uint64_t batchCOffset_{0};
    bool isBias_{false};
};

template <class BlockMmad, uint64_t FULL_LOAD_MODE>
__aicore__ inline void QuantMmBatchMX<BlockMmad, FULL_LOAD_MODE>::Init(const Params& params)
{
    if ASCEND_IS_AIV {
        return;
    }
    aGlobal_.SetGlobalBuffer((__gm__ AType*)params.mmadParams.aGmAddr);
    bGlobal_.SetGlobalBuffer((__gm__ BType*)params.mmadParams.bGmAddr);
    cGlobal_.SetGlobalBuffer((__gm__ CType*)params.mmadParams.cGmAddr);
    if (params.qbmmParams.isBias == 1) {
        isBias_ = true;
        biasGlobal_.SetGlobalBuffer((__gm__ BiasType*)params.mmadParams.biasGmAddr);
    }
    if (params.mmadParams.pertokenScaleGmAddr != nullptr) {
        x1scaleGlobal_.SetGlobalBuffer((__gm__ ScaleType*)params.mmadParams.pertokenScaleGmAddr);
    }
    if (params.mmadParams.scaleGmAddr != nullptr) {
        x2scaleGlobal_.SetGlobalBuffer((__gm__ ScaleType*)params.mmadParams.scaleGmAddr);
    }
}

template <class BlockMmad, uint64_t FULL_LOAD_MODE>
__aicore__ inline void QuantMmBatchMX<BlockMmad, FULL_LOAD_MODE>::Run(const Params& params)
{
    Init(params);
    batch_ = params.problemShape.b;
    m_ = params.problemShape.m;
    n_ = params.problemShape.n;
    k_ = params.problemShape.k;
    scaleGroup_ = Cmct::Gemm::CeilDiv(k_, MXFP_DIVISOR_SIZE);

    TupleShape problemShapeT{static_cast<int64_t>(m_), static_cast<int64_t>(n_), static_cast<int64_t>(k_)};
    BlockShape l0TileShape{static_cast<int64_t>(params.qbmmParams.baseM), static_cast<int64_t>(params.qbmmParams.baseN),
                           static_cast<int64_t>(params.qbmmParams.baseK), 0};
    bool enableL0CPingPong = (params.qbmmParams.dbL0C > 1);
    mmadOp_.Init(problemShapeT, l0TileShape, params.l1Params, isBias_, enableL0CPingPong);

    mmadOp_.SetBatchLayoutStride(batch_ * k_, batch_ * n_, batch_ * scaleGroup_);

    BlockSchedulerOp bs(params.problemShape, params.schParams);
    if (params.problemShape.b == 1) {
        ProcessSingleBatch(params, bs, true);
        return;
    }

    uint64_t curBatchC = 1UL;
    uint64_t totalCnt = bs.GetTotalCnt() * batch_;
    for (uint64_t bIndex = 0; bIndex < batch_; ++bIndex) {
        bool isTailRound =
            curBatchC * bs.GetTotalCnt() > (totalCnt / AscendC::GetBlockNum()) * AscendC::GetBlockNum();
        ProcessSingleBatch(params, bs, isTailRound);
        curBatchC++;
        batchCOffset_ += 1;
        batchAOffset_ += 1;
        batchBOffset_ += 1;
    }
}

template <class BlockMmad, uint64_t FULL_LOAD_MODE>
__aicore__ inline void QuantMmBatchMX<BlockMmad, FULL_LOAD_MODE>::AddBatchOffset(const Params& params)
{
    Get<0>(blockOffset_) += static_cast<int64_t>(batchAOffset_ * k_);
    Get<1>(blockOffset_) += static_cast<int64_t>(batchBOffset_ * n_ * k_);
    Get<2>(blockOffset_) += static_cast<int64_t>(batchAOffset_ * scaleGroup_);
    Get<3>(blockOffset_) += static_cast<int64_t>(batchBOffset_ * n_ * scaleGroup_);
    Get<5>(blockOffset_) += static_cast<int64_t>(batchCOffset_ * n_);
    if (isBias_) {
        Get<4>(blockOffset_) += static_cast<int64_t>(batchCOffset_ * n_);
    }
}

template <class BlockMmad, uint64_t FULL_LOAD_MODE>
__aicore__ inline void QuantMmBatchMX<BlockMmad, FULL_LOAD_MODE>::ProcessSingleBatch(const Params& params,
                                                                                      BlockSchedulerOp& bs,
                                                                                      bool isTailRound)
{
    CoordClass coord(static_cast<int64_t>(m_), static_cast<int64_t>(n_), static_cast<int64_t>(k_),
                     static_cast<int64_t>(params.qbmmParams.baseM), static_cast<int64_t>(params.qbmmParams.baseN),
                     static_cast<int64_t>(params.qbmmParams.baseK));
    BlockCoord blockIdx;
    auto& mTailTile = params.schParams.mTailTile;
    auto& nTailTile = params.schParams.nTailTile;
    if (isTailRound &&
        (bs.GetEndBlockIdx() + 1) * mTailTile * nTailTile <= AscendC::GetBlockNum()) {
        bs.UpdateTailTile(mTailTile, nTailTile);
    }
    while (bs.GetTileIdx(blockIdx)) {
        BlockShape singleShape =
            bs.template GetBlockShape<QuantBatchMatmul::QuantMode::MX_PERGROUP_MODE,
                                      QuantBatchMatmul::QuantMode::MX_PERGROUP_MODE, FormatB>(blockIdx);
        if (Get<MNK_M>(singleShape) <= 0 || Get<MNK_N>(singleShape) <= 0) {
            return;
        }
        AscendC::Std::tuple<uint32_t, uint32_t, uint32_t, uint32_t> loadBalanceInfo = bs.GetLoadBalanceInfo();
        if constexpr (AscendC::IsSameType<ScaleType, AscendC::hif4_scale>::value) {
            blockOffset_ = coord.template GetQuantOffset<QuantBatchMatmul::QuantMode::HIF4_PEGROUP_MODE, AType, true>(
                Get<QuantBatchMatmul::IDX_M_TILEIDX>(blockIdx), Get<QuantBatchMatmul::IDX_N_TILEIDX>(blockIdx),
                Get<QuantBatchMatmul::IDX_M_TAIL_SPLIT_TILEIDX>(singleShape),
                Get<QuantBatchMatmul::IDX_N_TAIL_SPLIT_TILEIDX>(singleShape), loadBalanceInfo);
        } else {
            blockOffset_ = coord.template GetQuantOffset<QuantBatchMatmul::QuantMode::MX_PERGROUP_MODE, AType, true>(
                Get<QuantBatchMatmul::IDX_M_TILEIDX>(blockIdx), Get<QuantBatchMatmul::IDX_N_TILEIDX>(blockIdx),
                Get<QuantBatchMatmul::IDX_M_TAIL_SPLIT_TILEIDX>(singleShape),
                Get<QuantBatchMatmul::IDX_N_TAIL_SPLIT_TILEIDX>(singleShape), loadBalanceInfo);
        }
        RescaleBatchInMiddle();
        AddBatchOffset(params);
        mmadOp_(aGlobal_[Get<0>(blockOffset_)], bGlobal_[Get<1>(blockOffset_)],
                x1scaleGlobal_[Get<2>(blockOffset_)], x2scaleGlobal_[Get<3>(blockOffset_)],
                biasGlobal_[Get<4>(blockOffset_)], cGlobal_[Get<5>(blockOffset_)], singleShape);
    }
    bs.UpdateNextBatchBlockRoundParams();
}

template <class BlockMmad, uint64_t FULL_LOAD_MODE>
__aicore__ inline void QuantMmBatchMX<BlockMmad, FULL_LOAD_MODE>::RescaleBatchInMiddle()
{
    if (batch_ <= 1) {
        return;
    }
    const int64_t B = static_cast<int64_t>(batch_);
    const int64_t N = static_cast<int64_t>(n_);
    int64_t aOff = Get<0>(blockOffset_);
    int64_t saOff = Get<2>(blockOffset_);
    int64_t cOff = Get<5>(blockOffset_);
    int64_t cNOff = cOff % N;
    Get<0>(blockOffset_) = aOff * B;
    Get<2>(blockOffset_) = saOff * B;
    Get<5>(blockOffset_) = (cOff - cNOff) * B + cNOff;
}
} // namespace TqbmmMxCmct
