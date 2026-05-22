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
 * \file kernel_qbmm_mx.h
 * \brief
 */

#pragma once
#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#include "kernel_operator_intf.h"
#endif
#include "../utils/common_utils.h"
#include "../utils/fill_utils.h"
#include "../utils/quant_batch_matmul_constant.h"
#include "../utils/layout_utils.h"
#include "../utils/tuple_utils.h"
#include "../utils/coord_utils.h"
#include "../utils/tensor_utils.h"
#include "../block/block_scheduler_qbmm.h"

namespace Cmct {
namespace Gemm {
namespace Kernel {
#define QBMM_MX_KERNEL_CLASS_TEM_PARAMS \
    template <class ProblemShape, class BlockMmad, class BlockEpilogue, class BlockScheduler, bool isAtomicAdd>
#define QBMM_MX_KERNEL_FUN_TEM_PARAMS ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler, isAtomicAdd

using namespace Cmct;
using namespace Cmct::Gemm;
using namespace AscendC;

QBMM_MX_KERNEL_CLASS_TEM_PARAMS
class QuantMmBatchMX {
public:
    __aicore__ inline QuantMmBatchMX()
    {}
    __aicore__ inline ~QuantMmBatchMX()
    {}

    static constexpr bool transA = BlockMmad::transA;
    static constexpr bool transB = BlockMmad::transB;

    using BlockMmadParams = typename BlockMmad::Params;
    using L1Params = typename BlockMmad::L1Params;
    using AType = typename BlockMmad::AType;
    static constexpr bool isFp4 = AscendC::IsSameType<AType, fp4x2_e2m1_t>::value;
    using BlockSchedulerOp = typename Block::BlockSchedulerSelector<
        ProblemShape, typename BlockMmad::L1TileShape, typename BlockMmad::L0TileShape, BlockScheduler, transA,
        transB, AType>::SchedulerOp;
    using BType = typename BlockMmad::BType;
    using CType = typename BlockMmad::CType;
    using BiasType = typename BlockMmad::BiasType;
    using LayoutB = typename BlockMmad::LayoutB;
    static constexpr CubeFormat FormatB = TagToFormat<LayoutB>::format;
    static constexpr CubeFormat FormatScaleB = BlockMmad::formatScaleB;

    using TupleShape = AscendC::Shape<int64_t, int64_t, int64_t>;
    using BlockShape = AscendC::Shape<int64_t, int64_t, int64_t, int64_t>;
    using BlockCoord = AscendC::Coord<int64_t, int64_t, int64_t, int64_t>;
    // x1,x2,x1Scale,x2Scale,bias,y
    using BlockOffset = AscendC::Shape<int64_t, int64_t, int64_t, int64_t, int64_t, int64_t>;
    using CoordClass = Coordinate<transA, transB, CubeFormat::ND, FormatB, CubeFormat::ND>;
    using BlockSchedulerParams = typename BlockSchedulerOp::Params;

    struct QBMMTiling {
        uint32_t batchA1;
        uint32_t batchA2;
        uint32_t batchA3;
        uint32_t batchA4;
        uint32_t batchB1;
        uint32_t batchB2;
        uint32_t batchB3;
        uint32_t batchB4;
        uint32_t batchC1;
        uint32_t batchC2;
        uint32_t batchC3;
        uint32_t batchC4;
        uint32_t biasThreeDim;
        uint32_t baseM;
        uint32_t baseN;
        uint32_t baseK;
        uint16_t isBias;
        uint16_t dbL0C;
    };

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
    __aicore__ inline void ProcessSingleBatch(
        const Params& params, BlockSchedulerOp& bs, uint64_t batchCnt, bool isTailRound, const BlockOffset& baseOffset);
    __aicore__ inline void ProcessWithBatch(const Params& params, BlockSchedulerOp& bs);
    __aicore__ inline TupleShape ToShapeTuple(const ProblemShape& problemShape)
    {
        return {problemShape.m, problemShape.n, problemShape.k};
    }
    __aicore__ inline void UpdateOffset(const ProblemShape& problemShape, BlockOffset& baseOffset,
                                        uint64_t batchA4Offset, uint64_t batchB4Offset, uint64_t batchC4Offset);
    __aicore__ inline void UpdateMMGlobalAddr(const Params& params, const BlockOffset& baseOffset);
    __aicore__ inline void SetL2Cache(const ProblemShape& problemShape, uint32_t curBaseM, uint32_t baseN);

private:
    BlockMmad mmadOp_;
    AscendC::GlobalTensor<AType> aGlobal_;
    AscendC::GlobalTensor<BType> bGlobal_;
    AscendC::GlobalTensor<CType> cGlobal_;
    AscendC::GlobalTensor<BiasType> biasGlobal_;
    AscendC::GlobalTensor<fp8_e8m0_t> x1scaleGlobal_;
    AscendC::GlobalTensor<fp8_e8m0_t> x2scaleGlobal_;
    bool isBiasThreeDim_{false};
    bool isBias_{false};
    bool needUpdateTail_{false};
};

QBMM_MX_KERNEL_CLASS_TEM_PARAMS
__aicore__ inline void QuantMmBatchMX<QBMM_MX_KERNEL_FUN_TEM_PARAMS>::Run(const Params& params)
{
    if constexpr (isAtomicAdd) {
        AscendC::SetAtomicAdd<float>();
    }
    const auto& problemShape = params.problemShape;
    const auto& qbmmParams = params.qbmmParams;
    Init(params);
    BlockSchedulerOp bs(problemShape, params.schParams);
    const TupleShape problemShapeTuple = ToShapeTuple(problemShape);

    const BlockShape l0TileShape{qbmmParams.baseM, qbmmParams.baseN, qbmmParams.baseK, 0};
    const bool enableL0CPingPong = (qbmmParams.dbL0C > 1);
    mmadOp_.Init(problemShapeTuple, l0TileShape, params.l1Params, isBias_, enableL0CPingPong);
    if (problemShape.b == 1) {
        BlockOffset baseOffset{0, 0, 0, 0, 0, 0};
        ProcessSingleBatch(params, bs, 0, true, baseOffset);
        if constexpr (isAtomicAdd) {
            AscendC::SetAtomicNone();
        }
        return;
    }

    ProcessWithBatch(params, bs);
}

QBMM_MX_KERNEL_CLASS_TEM_PARAMS
__aicore__ inline void QuantMmBatchMX<QBMM_MX_KERNEL_FUN_TEM_PARAMS>::SetL2Cache(
    const ProblemShape& problemShape, uint32_t curBaseM, uint32_t baseN)
{
    constexpr uint64_t l2CacheAlignMask = 0x7f; // 128 - 1
    if (curBaseM < problemShape.m) {
        return;
    }

    if constexpr (FormatB != CubeFormat::ND) {
        bGlobal_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    } else if constexpr (transB) {
        if ((problemShape.k & l2CacheAlignMask) == 0) {
            bGlobal_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        }
    } else {
        if (((problemShape.n | baseN) & l2CacheAlignMask) == 0) {
            bGlobal_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        }
    }

    if constexpr (FormatScaleB != CubeFormat::ND) {
        x2scaleGlobal_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    }
}

QBMM_MX_KERNEL_CLASS_TEM_PARAMS
__aicore__ inline void QuantMmBatchMX<QBMM_MX_KERNEL_FUN_TEM_PARAMS>::Init(const Params& params)
{
    if ASCEND_IS_AIV {
        return;
    }
    const auto& qbmmParams = params.qbmmParams;
    if (qbmmParams.isBias == 1) {
        if (qbmmParams.biasThreeDim == 1) {
            isBiasThreeDim_ = true;
        }
        isBias_ = true;
    }
}

QBMM_MX_KERNEL_CLASS_TEM_PARAMS
__aicore__ inline void QuantMmBatchMX<QBMM_MX_KERNEL_FUN_TEM_PARAMS>::ProcessWithBatch(
    const Params& params, BlockSchedulerOp& bs)
{
    const auto& qbmmParams = params.qbmmParams;
    const auto& problemShape = params.problemShape;
    const uint64_t batchC3C4 = static_cast<uint64_t>(qbmmParams.batchC3) * qbmmParams.batchC4;
    const uint64_t batchC2C3C4 = qbmmParams.batchC2 * batchC3C4;
    const uint64_t batchB3B4 = static_cast<uint64_t>(qbmmParams.batchB3) * qbmmParams.batchB4;
    const uint64_t batchB2B3B4 = qbmmParams.batchB2 * batchB3B4;
    const uint64_t batchA3A4 = static_cast<uint64_t>(qbmmParams.batchA3) * qbmmParams.batchA4;
    const uint64_t batchA2A3A4 = qbmmParams.batchA2 * batchA3A4;
    const uint32_t multiA1C1 = qbmmParams.batchA1 / qbmmParams.batchC1;
    const uint32_t multiA2C2 = qbmmParams.batchA2 / qbmmParams.batchC2;
    const uint32_t multiA3C3 = qbmmParams.batchA3 / qbmmParams.batchC3;
    const uint32_t multiA4C4 = qbmmParams.batchA4 / qbmmParams.batchC4;
    const uint32_t multiB1C1 = qbmmParams.batchB1 / qbmmParams.batchC1;
    const uint32_t multiB2C2 = qbmmParams.batchB2 / qbmmParams.batchC2;
    const uint32_t multiB3C3 = qbmmParams.batchB3 / qbmmParams.batchC3;
    const uint32_t multiB4C4 = qbmmParams.batchB4 / qbmmParams.batchC4;

    uint64_t batchC1Offset = 0;
    uint64_t batchA1Offset = 0;
    uint64_t batchB1Offset = 0;
    uint64_t curBatchC = 1UL;
    const uint64_t singleBatchBlockCnt = bs.GetTotalCnt();
    const uint64_t totalCnt = singleBatchBlockCnt * problemShape.b;
    const uint64_t nonTailRoundCnt = (totalCnt / AscendC::GetBlockNum()) * AscendC::GetBlockNum();
    for (uint32_t b1Index = 0; b1Index < qbmmParams.batchC1; ++b1Index) {
        uint64_t batchC2Offset = batchC1Offset;
        uint64_t batchA2Offset = batchA1Offset;
        uint64_t batchB2Offset = batchB1Offset;
        for (uint32_t b2Index = 0; b2Index < qbmmParams.batchC2; ++b2Index) {
            uint64_t batchC3Offset = batchC2Offset;
            uint64_t batchA3Offset = batchA2Offset;
            uint64_t batchB3Offset = batchB2Offset;
            for (uint32_t b3Index = 0; b3Index < qbmmParams.batchC3; ++b3Index) {
                uint64_t batchC4Offset = batchC3Offset;
                uint64_t batchA4Offset = batchA3Offset;
                uint64_t batchB4Offset = batchB3Offset;
                for (uint32_t b4Index = 0; b4Index < qbmmParams.batchC4; ++b4Index) {
                    const bool isTailRound = curBatchC * singleBatchBlockCnt > nonTailRoundCnt;
                    BlockOffset baseOffset{0, 0, 0, 0, 0, 0};
                    UpdateOffset(problemShape, baseOffset, batchA4Offset, batchB4Offset, batchC4Offset);
                    ProcessSingleBatch(params, bs, (problemShape.b - curBatchC), isTailRound, baseOffset);
                    bs.UpdateNextBatchBlockRoundParams();
                    curBatchC++;
                    batchC4Offset += 1;
                    batchA4Offset += multiA4C4;
                    batchB4Offset += multiB4C4;
                }
                batchC3Offset += qbmmParams.batchC4;
                batchA3Offset += qbmmParams.batchA4 * static_cast<uint64_t>(multiA3C3);
                batchB3Offset += qbmmParams.batchB4 * static_cast<uint64_t>(multiB3C3);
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

QBMM_MX_KERNEL_CLASS_TEM_PARAMS
__aicore__ inline void QuantMmBatchMX<QBMM_MX_KERNEL_FUN_TEM_PARAMS>::UpdateOffset(
    const ProblemShape& problemShape, BlockOffset& baseOffset, uint64_t batchA4Offset, uint64_t batchB4Offset,
    uint64_t batchC4Offset)
{
    const int64_t m = problemShape.m;
    const int64_t n = problemShape.n;
    const int64_t k = problemShape.k;
    Get<QuantBatchMatmul::IDX_A_OFFSET>(baseOffset) =
        batchA4Offset * m * k;
    if constexpr (FormatB == CubeFormat::NZ) {
        if constexpr (transB) {
            Get<QuantBatchMatmul::IDX_B_OFFSET>(baseOffset) =
                batchB4Offset * (isFp4 ? Align64(k) : Align32(k)) * Align16(n);
        } else {
            Get<QuantBatchMatmul::IDX_B_OFFSET>(baseOffset) =
                batchB4Offset * (isFp4 ? Align64(n) : Align32(n)) * Align16(k);
        }
    } else {
        Get<QuantBatchMatmul::IDX_B_OFFSET>(baseOffset) =
            batchB4Offset * n * k;
    }
    // x1Scale and x2Scale are set 0 by default because they are not supported for batch
    Get<QuantBatchMatmul::IDX_C_OFFSET>(baseOffset) =
        batchC4Offset * m * n;
    if (isBiasThreeDim_) {
        // bias set 0 by default
        Get<QuantBatchMatmul::IDX_BIAS_OFFSET>(baseOffset) = batchC4Offset * n;
    }
}

QBMM_MX_KERNEL_CLASS_TEM_PARAMS
__aicore__ inline void QuantMmBatchMX<QBMM_MX_KERNEL_FUN_TEM_PARAMS>::UpdateMMGlobalAddr(
    const Params& params, const BlockOffset& baseOffset)
{
    const auto& mmParams = params.mmadParams;
    aGlobal_.SetGlobalBuffer((__gm__ AType*)mmParams.aGmAddr + Get<QuantBatchMatmul::IDX_A_OFFSET>(baseOffset));
    bGlobal_.SetGlobalBuffer((__gm__ BType*)mmParams.bGmAddr + Get<QuantBatchMatmul::IDX_B_OFFSET>(baseOffset));
    cGlobal_.SetGlobalBuffer((__gm__ CType*)mmParams.cGmAddr + Get<QuantBatchMatmul::IDX_C_OFFSET>(baseOffset));
    x1scaleGlobal_.SetGlobalBuffer(
        (__gm__ fp8_e8m0_t*)mmParams.pertokenScaleGmAddr + Get<QuantBatchMatmul::IDX_X1SCALE_OFFSET>(baseOffset));
    x2scaleGlobal_.SetGlobalBuffer(
        (__gm__ fp8_e8m0_t*)mmParams.scaleGmAddr + Get<QuantBatchMatmul::IDX_X2SCALE_OFFSET>(baseOffset));
    if (isBias_) {
        biasGlobal_.SetGlobalBuffer(
            (__gm__ BiasType*)mmParams.biasGmAddr + Get<QuantBatchMatmul::IDX_BIAS_OFFSET>(baseOffset));
    }
    if constexpr (isAtomicAdd) {
        cGlobal_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    }
}

QBMM_MX_KERNEL_CLASS_TEM_PARAMS
__aicore__ inline void QuantMmBatchMX<QBMM_MX_KERNEL_FUN_TEM_PARAMS>::ProcessSingleBatch(
    const Params& params, BlockSchedulerOp& bs, uint64_t restBatch, bool isTailRound, const BlockOffset& baseOffset)
{
    UpdateMMGlobalAddr(params, baseOffset);
    const auto& problemShape = params.problemShape;
    const auto& qbmmParams = params.qbmmParams;
    const auto& schParams = params.schParams;
    CoordClass coord(
        problemShape.m, problemShape.n, problemShape.k, qbmmParams.baseM, qbmmParams.baseN, qbmmParams.baseK);
    BlockCoord blockIdx;
    const uint32_t mTailTile = schParams.mTailTile;
    const uint32_t nTailTile = schParams.nTailTile;
    // both tail of current batch and rest batch are tail round
    if (needUpdateTail_ ||
        (isTailRound && ((bs.GetEndBlockIdx() + 1) + (restBatch * bs.GetTotalCnt())) * mTailTile * nTailTile <=
                            AscendC::GetBlockNum())) {
        needUpdateTail_ = true;
        bs.UpdateTailTile(mTailTile, nTailTile);
    }
    SetL2Cache(problemShape, qbmmParams.baseM, qbmmParams.baseN);
    const AscendC::Std::tuple<uint32_t, uint32_t, uint32_t, uint32_t> loadBalanceInfo = bs.GetLoadBalanceInfo();
    while (bs.GetTileIdx(blockIdx)) {
        BlockShape singleShape =
            bs.template GetBlockShape<QuantBatchMatmul::QuantMode::MX_PERGROUP_MODE,
                                      QuantBatchMatmul::QuantMode::MX_PERGROUP_MODE, FormatB>(blockIdx);
        if (Get<MNK_M>(singleShape) <= 0 || Get<MNK_N>(singleShape) <= 0) {
            return;
        }
        BlockOffset blockOffset =
            coord.template GetQuantOffset<QuantBatchMatmul::QuantMode::MX_PERGROUP_MODE, AType, true, FormatScaleB>(
            Get<QuantBatchMatmul::IDX_M_TILEIDX>(blockIdx), Get<QuantBatchMatmul::IDX_N_TILEIDX>(blockIdx),
            Get<QuantBatchMatmul::IDX_M_TAIL_SPLIT_TILEIDX>(singleShape),
            Get<QuantBatchMatmul::IDX_N_TAIL_SPLIT_TILEIDX>(singleShape), loadBalanceInfo);
        mmadOp_(
            aGlobal_[Get<QuantBatchMatmul::IDX_A_OFFSET>(blockOffset)],
            bGlobal_[Get<QuantBatchMatmul::IDX_B_OFFSET>(blockOffset)],
            x1scaleGlobal_[Get<QuantBatchMatmul::IDX_X1SCALE_OFFSET>(blockOffset)],
            x2scaleGlobal_[Get<QuantBatchMatmul::IDX_X2SCALE_OFFSET>(blockOffset)],
            biasGlobal_[Get<QuantBatchMatmul::IDX_BIAS_OFFSET>(blockOffset)],
            cGlobal_[Get<QuantBatchMatmul::IDX_C_OFFSET>(blockOffset)], singleShape);
    }
}

} // namespace Kernel
} // namespace Gemm
} // namespace Cmct
