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
    __aicore__ inline QuantMmBatchMX() {}
    __aicore__ inline ~QuantMmBatchMX() {}

    static constexpr bool transA = BlockMmad::transA;
    static constexpr bool transB = BlockMmad::transB;

    using BlockMmadParams = typename BlockMmad::Params;
    using L1Params = typename BlockMmad::L1Params;
    using AType = typename BlockMmad::AType;
    using BlockSchedulerOp = typename Block::BlockSchedulerSelector<
        ProblemShape, typename BlockMmad::L1TileShape, typename BlockMmad::L0TileShape, BlockScheduler, transA, transB,
        AType>::SchedulerOp;
    using BType = typename BlockMmad::BType;
    using CType = typename BlockMmad::CType;
    using BiasType = typename BlockMmad::BiasType;
    using LayoutB = typename BlockMmad::LayoutB;
    static constexpr CubeFormat FormatB = TagToFormat<LayoutB>::format;

    using TupleShape = AscendC::Shape<int64_t, int64_t, int64_t>;
    using BlockShape = AscendC::Shape<int64_t, int64_t, int64_t, int64_t>;
    using BlockCoord = AscendC::Coord<int64_t, int64_t, int64_t, int64_t>;
    // x1,x2,x1Scale,x2Scale,bias,y
    using BlockOffset = AscendC::Shape<int64_t, int64_t, int64_t, int64_t, int64_t, int64_t>;
    using CoordClass = Coordinate<transA, transB, CubeFormat::ND, FormatB, CubeFormat::ND>;
    using BlockSchedulerParams = typename BlockSchedulerOp::Params;
    constexpr static uint64_t ConstLog2(uint64_t value)
    {
        return value <= 1UL ? 0UL : 1UL + ConstLog2(value >> 1);
    }

    static constexpr bool IS_FP4 = AscendC::IsSameType<AType, fp4x2_e2m1_t>::value;
    static constexpr int64_t C0_SIZE_BY_TYPE = IS_FP4 ? C0_SIZE_B4 : C0_SIZE_B8;
    static constexpr int64_t C0_SIZE_MASK = C0_SIZE_BY_TYPE - 1;
    static constexpr uint64_t C0_SIZE_SHIFT = ConstLog2(static_cast<uint64_t>(C0_SIZE_BY_TYPE));
    static constexpr int64_t BLOCK_CUBE = 16LL;
    static constexpr int64_t BLOCK_CUBE_MASK = BLOCK_CUBE - 1;
    static constexpr uint64_t BLOCK_CUBE_SHIFT = ConstLog2(static_cast<uint64_t>(BLOCK_CUBE));
    static constexpr int64_t CACHE_ALIGN_SIZE = 256LL;
    static constexpr int64_t CACHE_ALIGN_MASK = CACHE_ALIGN_SIZE - 1;

    __aicore__ inline static int64_t CeilDivByPow2(int64_t value, int64_t mask, uint64_t shift)
    {
        return (value + mask) >> shift;
    }

    __aicore__ inline static int64_t CeilDivByC0(int64_t value)
    {
        return CeilDivByPow2(value, C0_SIZE_MASK, C0_SIZE_SHIFT);
    }

    __aicore__ inline static int64_t CeilDivByBlockCube(int64_t value)
    {
        return CeilDivByPow2(value, BLOCK_CUBE_MASK, BLOCK_CUBE_SHIFT);
    }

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
        uint32_t isBias;
        uint32_t dbL0C;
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
    __aicore__ inline void operator()(const Params& params);

private:
    __aicore__ inline void ProcessSingleBatch(
        const Params& params, BlockSchedulerOp& bs, uint64_t restBatch, bool isTailRound);
    __aicore__ inline void ProcessWithBatch(const Params& params, BlockSchedulerOp& bs);
    __aicore__ inline TupleShape ToShapeTuple(const ProblemShape& problemShape)
    {
        return {problemShape.m, problemShape.n, problemShape.k};
    }
    __aicore__ inline void UpdateOffset(uint64_t batchA4Offset, uint64_t batchB4Offset, uint64_t batchC4Offset);
    __aicore__ inline void UpdateMMGlobalAddr();
    __aicore__ inline void SetL2Cache(const ProblemShape& problemShape, uint64_t curBaseM, uint64_t baseN);

private:
    BlockMmad mmadOp_;
    TupleShape problemShape_{};
    BlockOffset baseOffset_{0, 0, 0, 0, 0, 0};
    BlockOffset blockOffset_{0, 0, 0, 0, 0, 0};
    AscendC::GlobalTensor<AType> aGlobal_;
    AscendC::GlobalTensor<BType> bGlobal_;
    AscendC::GlobalTensor<CType> cGlobal_;
    AscendC::GlobalTensor<BiasType> biasGlobal_;
    AscendC::GlobalTensor<fp8_e8m0_t> x1scaleGlobal_;
    AscendC::GlobalTensor<fp8_e8m0_t> x2scaleGlobal_;
    GM_ADDR aGmAddr_{nullptr};
    GM_ADDR bGmAddr_{nullptr};
    GM_ADDR cGmAddr_{nullptr};
    GM_ADDR biasGmAddr_{nullptr};
    GM_ADDR x1scaleGmAddr_{nullptr};
    GM_ADDR x2scaleGmAddr_{nullptr};
    bool isBiasThreeDim_{false};
    bool isBias_{false};
    bool needUpdateTail_{false};
};

QBMM_MX_KERNEL_CLASS_TEM_PARAMS
__aicore__ inline void QuantMmBatchMX<QBMM_MX_KERNEL_FUN_TEM_PARAMS>::operator()(const Params& params)
{
    if constexpr (isAtomicAdd) {
        AscendC::SetAtomicAdd<float>();
    }
    Init(params);
    BlockSchedulerOp bs(params.problemShape, params.schParams);
    problemShape_ = ToShapeTuple(params.problemShape);
    mmadOp_.Init(problemShape_, BlockShape{params.qbmmParams.baseM, params.qbmmParams.baseN, params.qbmmParams.baseK, 0},
                 params.l1Params, isBias_, params.qbmmParams.dbL0C > 1);

    if (params.problemShape.b == 1) {
        ProcessSingleBatch(params, bs, 0, true);
        if constexpr (isAtomicAdd) {
            AscendC::SetAtomicNone();
        }
        return;
    }

    ProcessWithBatch(params, bs);
}

QBMM_MX_KERNEL_CLASS_TEM_PARAMS
__aicore__ inline void QuantMmBatchMX<QBMM_MX_KERNEL_FUN_TEM_PARAMS>::SetL2Cache(
    const ProblemShape& problemShape, uint64_t curBaseM, uint64_t baseN)
{
    if constexpr (FormatB != CubeFormat::ND) {
        if (curBaseM >= problemShape.m) {
            bGlobal_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            x2scaleGlobal_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        } else {
            bGlobal_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_NORMAL);
            x2scaleGlobal_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_NORMAL);
        }
    } else {
        if constexpr (transB) {
            if (curBaseM >= problemShape.m && (problemShape.k & CACHE_ALIGN_MASK) == 0) {
                bGlobal_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                x2scaleGlobal_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            } else {
                bGlobal_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_NORMAL);
                x2scaleGlobal_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_NORMAL);
            }
        } else {
            if (curBaseM >= problemShape.m && (problemShape.n & CACHE_ALIGN_MASK) == 0 &&
                (baseN & CACHE_ALIGN_MASK) == 0) {
                bGlobal_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                x2scaleGlobal_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            } else {
                bGlobal_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_NORMAL);
                x2scaleGlobal_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_NORMAL);
            }
        }
    }
}

QBMM_MX_KERNEL_CLASS_TEM_PARAMS
__aicore__ inline void QuantMmBatchMX<QBMM_MX_KERNEL_FUN_TEM_PARAMS>::Init(const Params& params)
{
    if ASCEND_IS_AIV {
        return;
    }
    aGmAddr_ = params.mmadParams.aGmAddr;
    bGmAddr_ = params.mmadParams.bGmAddr;
    cGmAddr_ = params.mmadParams.cGmAddr;
    x1scaleGmAddr_ = params.mmadParams.pertokenScaleGmAddr;
    x2scaleGmAddr_ = params.mmadParams.scaleGmAddr;
    if (params.qbmmParams.isBias == 1) {
        if (params.qbmmParams.biasThreeDim == 1) {
            isBiasThreeDim_ = true;
        }
        isBias_ = true;
        biasGmAddr_ = params.mmadParams.biasGmAddr;
    }
    if constexpr (isAtomicAdd) {
        cGlobal_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    }
}

QBMM_MX_KERNEL_CLASS_TEM_PARAMS
__aicore__ inline void QuantMmBatchMX<QBMM_MX_KERNEL_FUN_TEM_PARAMS>::ProcessWithBatch(
    const Params& params, BlockSchedulerOp& bs)
{
    uint64_t batchC3C4 = static_cast<uint64_t>(params.qbmmParams.batchC3) * params.qbmmParams.batchC4;
    uint64_t batchC2C3C4 = params.qbmmParams.batchC2 * batchC3C4;
    uint64_t batchB3B4 = static_cast<uint64_t>(params.qbmmParams.batchB3) * params.qbmmParams.batchB4;
    uint64_t batchB2B3B4 = params.qbmmParams.batchB2 * batchB3B4;
    uint64_t batchA3A4 = static_cast<uint64_t>(params.qbmmParams.batchA3) * params.qbmmParams.batchA4;
    uint64_t batchA2A3A4 = params.qbmmParams.batchA2 * batchA3A4;
    uint32_t multiA1C1 = params.qbmmParams.batchA1 / params.qbmmParams.batchC1;
    uint32_t multiA2C2 = params.qbmmParams.batchA2 / params.qbmmParams.batchC2;
    uint32_t multiA3C3 = params.qbmmParams.batchA3 / params.qbmmParams.batchC3;
    uint32_t multiA4C4 = params.qbmmParams.batchA4 / params.qbmmParams.batchC4;
    uint32_t multiB1C1 = params.qbmmParams.batchB1 / params.qbmmParams.batchC1;
    uint32_t multiB2C2 = params.qbmmParams.batchB2 / params.qbmmParams.batchC2;
    uint32_t multiB3C3 = params.qbmmParams.batchB3 / params.qbmmParams.batchC3;
    uint32_t multiB4C4 = params.qbmmParams.batchB4 / params.qbmmParams.batchC4;

    uint64_t batchC1Offset = 0;
    uint64_t batchA1Offset = 0;
    uint64_t batchB1Offset = 0;
    uint64_t curBatchC = 1UL;
    uint64_t totalCnt = bs.GetTotalCnt() * params.problemShape.b;
    uint64_t nonTailRoundCnt = (totalCnt / AscendC::GetBlockNum()) * AscendC::GetBlockNum();
    for (uint32_t b1Index = 0; b1Index < params.qbmmParams.batchC1; ++b1Index) {
        uint64_t batchC2Offset = batchC1Offset;
        uint64_t batchA2Offset = batchA1Offset;
        uint64_t batchB2Offset = batchB1Offset;
        for (uint32_t b2Index = 0; b2Index < params.qbmmParams.batchC2; ++b2Index) {
            uint64_t batchC3Offset = batchC2Offset;
            uint64_t batchA3Offset = batchA2Offset;
            uint64_t batchB3Offset = batchB2Offset;
            for (uint32_t b3Index = 0; b3Index < params.qbmmParams.batchC3; ++b3Index) {
                uint64_t batchC4Offset = batchC3Offset;
                uint64_t batchA4Offset = batchA3Offset;
                uint64_t batchB4Offset = batchB3Offset;
                for (uint32_t b4Index = 0; b4Index < params.qbmmParams.batchC4; ++b4Index) {
                    UpdateOffset(batchA4Offset, batchB4Offset, batchC4Offset);
                    ProcessSingleBatch(params, bs, params.problemShape.b - curBatchC,
                                       curBatchC * bs.GetTotalCnt() > nonTailRoundCnt);
                    curBatchC++;
                    batchC4Offset += 1;
                    batchA4Offset += multiA4C4;
                    batchB4Offset += multiB4C4;
                }
                batchC3Offset += params.qbmmParams.batchC4;
                batchA3Offset += params.qbmmParams.batchA4 * static_cast<uint64_t>(multiA3C3);
                batchB3Offset += params.qbmmParams.batchB4 * static_cast<uint64_t>(multiB3C3);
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
    uint64_t batchA4Offset, uint64_t batchB4Offset, uint64_t batchC4Offset)
{
    Get<QuantBatchMatmul::IDX_A_OFFSET>(baseOffset_) =
        batchA4Offset * Get<MNK_M>(problemShape_) * Get<MNK_K>(problemShape_);
    if constexpr (FormatB == CubeFormat::NZ) {
        if constexpr (transB) {
            Get<QuantBatchMatmul::IDX_B_OFFSET>(baseOffset_) =
                batchB4Offset * CeilDivByC0(Get<MNK_K>(problemShape_)) *
                (CeilDivByBlockCube(Get<MNK_N>(problemShape_)) << (BLOCK_CUBE_SHIFT + C0_SIZE_SHIFT));
        } else {
            Get<QuantBatchMatmul::IDX_B_OFFSET>(baseOffset_) =
                batchB4Offset * CeilDivByC0(Get<MNK_N>(problemShape_)) *
                (CeilDivByBlockCube(Get<MNK_K>(problemShape_)) << (BLOCK_CUBE_SHIFT + C0_SIZE_SHIFT));
        }
    } else {
        Get<QuantBatchMatmul::IDX_B_OFFSET>(baseOffset_) =
            batchB4Offset * Get<MNK_N>(problemShape_) * Get<MNK_K>(problemShape_);
    }
    // x1Scale and x2Scale are set 0 by default because they are not supported for batch
    Get<QuantBatchMatmul::IDX_C_OFFSET>(baseOffset_) =
        batchC4Offset * Get<MNK_M>(problemShape_) * Get<MNK_N>(problemShape_);
    if (isBiasThreeDim_) {
        Get<QuantBatchMatmul::IDX_BIAS_OFFSET>(baseOffset_) = batchC4Offset * Get<MNK_N>(problemShape_);
    }
}

QBMM_MX_KERNEL_CLASS_TEM_PARAMS
__aicore__ inline void QuantMmBatchMX<QBMM_MX_KERNEL_FUN_TEM_PARAMS>::UpdateMMGlobalAddr()
{
    aGlobal_.SetGlobalBuffer((__gm__ AType*)aGmAddr_ + Get<QuantBatchMatmul::IDX_A_OFFSET>(baseOffset_));
    bGlobal_.SetGlobalBuffer((__gm__ BType*)bGmAddr_ + Get<QuantBatchMatmul::IDX_B_OFFSET>(baseOffset_));
    cGlobal_.SetGlobalBuffer((__gm__ CType*)cGmAddr_ + Get<QuantBatchMatmul::IDX_C_OFFSET>(baseOffset_));
    x1scaleGlobal_.SetGlobalBuffer(
        (__gm__ fp8_e8m0_t*)x1scaleGmAddr_ + Get<QuantBatchMatmul::IDX_X1SCALE_OFFSET>(baseOffset_));
    x2scaleGlobal_.SetGlobalBuffer(
        (__gm__ fp8_e8m0_t*)x2scaleGmAddr_ + Get<QuantBatchMatmul::IDX_X2SCALE_OFFSET>(baseOffset_));
    if (isBias_) {
        biasGlobal_.SetGlobalBuffer(
            (__gm__ BiasType*)biasGmAddr_ + Get<QuantBatchMatmul::IDX_BIAS_OFFSET>(baseOffset_));
    }
}

QBMM_MX_KERNEL_CLASS_TEM_PARAMS
__aicore__ inline void QuantMmBatchMX<QBMM_MX_KERNEL_FUN_TEM_PARAMS>::ProcessSingleBatch(
    const Params& params, BlockSchedulerOp& bs, uint64_t restBatch, bool isTailRound)
{
    UpdateMMGlobalAddr();
    CoordClass coord(
        params.problemShape.m, params.problemShape.n, params.problemShape.k, params.qbmmParams.baseM,
        params.qbmmParams.baseN, params.qbmmParams.baseK);
    BlockCoord blockIdx;
    // both tail of current batch and rest batch are tail round
    uint32_t mTailTile = params.schParams.mTailTile;
    uint32_t nTailTile = params.schParams.nTailTile;
    if (needUpdateTail_ ||
        (isTailRound && ((bs.GetEndBlockIdx() + 1) + (restBatch * bs.GetTotalCnt())) * mTailTile * nTailTile <=
                            AscendC::GetBlockNum())) {
        needUpdateTail_ = true;
        bs.UpdateTailTile(mTailTile, nTailTile);
    }
    SetL2Cache(params.problemShape, params.qbmmParams.baseM, params.qbmmParams.baseN);
    const AscendC::Std::tuple<uint32_t, uint32_t, uint32_t, uint32_t> loadBalanceInfo = bs.GetLoadBalanceInfo();
    while (bs.GetTileIdx(blockIdx)) {
        BlockShape singleShape =
            bs.template GetBlockShape<QuantBatchMatmul::QuantMode::MX_PERGROUP_MODE,
                                      QuantBatchMatmul::QuantMode::MX_PERGROUP_MODE, FormatB>(blockIdx);
        if (Get<MNK_M>(singleShape) <= 0 || Get<MNK_N>(singleShape) <= 0) {
            return;
        }
        blockOffset_ = coord.template GetQuantOffset<QuantBatchMatmul::QuantMode::MX_PERGROUP_MODE, AType, true>(
            Get<QuantBatchMatmul::IDX_M_TILEIDX>(blockIdx), Get<QuantBatchMatmul::IDX_N_TILEIDX>(blockIdx),
            Get<QuantBatchMatmul::IDX_M_TAIL_SPLIT_TILEIDX>(singleShape),
            Get<QuantBatchMatmul::IDX_N_TAIL_SPLIT_TILEIDX>(singleShape), loadBalanceInfo);
        mmadOp_(
            aGlobal_[Get<QuantBatchMatmul::IDX_A_OFFSET>(blockOffset_)],
            bGlobal_[Get<QuantBatchMatmul::IDX_B_OFFSET>(blockOffset_)],
            x1scaleGlobal_[Get<QuantBatchMatmul::IDX_X1SCALE_OFFSET>(blockOffset_)],
            x2scaleGlobal_[Get<QuantBatchMatmul::IDX_X2SCALE_OFFSET>(blockOffset_)],
            biasGlobal_[Get<QuantBatchMatmul::IDX_BIAS_OFFSET>(blockOffset_)],
            cGlobal_[Get<QuantBatchMatmul::IDX_C_OFFSET>(blockOffset_)], singleShape);
    }
    bs.UpdateNextBatchBlockRoundParams();
}

} // namespace Kernel
} // namespace Gemm
} // namespace Cmct
