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
 * \file kernel_qbmm_cube.h
 * \brief
 */

#pragma once
#include "kernel_operator_intf.h"

#include "../block/block_scheduler_qbmm.h"
#include "../utils/common_utils.h"
#include "../utils/coord_utils.h"
#include "../utils/layout_utils.h"
#include "../utils/quant_batch_matmul_constant.h"
#include "../utils/tuple_utils.h"

namespace Cmct {
namespace Gemm {
namespace Kernel {
#define QBMM_CUBE_KERNEL_CLASS_TEMPLATE_DECL_PARAMS \
    template <class ProblemShape, class BlockMmad, class BlockEpilogue, class BlockScheduler, bool isAtomicAdd = false>
#define QBMM_CUBE_KERNEL_CLASS_TEMPLATE_DEF_PARAMS \
    template <class ProblemShape, class BlockMmad, class BlockEpilogue, class BlockScheduler, bool isAtomicAdd>
#define QBMM_CUBE_KERNEL_FUNC_TEMPLATE_PARAMS ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler, isAtomicAdd

using namespace Cmct;
using namespace Cmct::Gemm;
using namespace AscendC;

namespace {
constexpr uint64_t DEQ_SCALE_MUL = 0xFFFFE000;
constexpr uint32_t LEFT_SHIFT_16 = 16;
} // namespace

QBMM_CUBE_KERNEL_CLASS_TEMPLATE_DECL_PARAMS
class QuantMmBatchCube {
public:
    __aicore__ inline QuantMmBatchCube() {}
    __aicore__ inline ~QuantMmBatchCube() {}

    static constexpr bool transA = BlockMmad::transA;
    static constexpr bool transB = BlockMmad::transB;

    using BlockMmadParams = typename BlockMmad::Params;
    using AType = typename BlockMmad::AType;
    using BlockSchedulerOp = typename Block::BlockSchedulerSelector<
        ProblemShape, typename BlockMmad::L1TileShape, typename BlockMmad::L0TileShape, BlockScheduler, transA, transB,
        AType>::SchedulerOp;
    using BType = typename BlockMmad::BType;
    using CType = typename BlockMmad::CType;
    using X2ScaleType = typename AscendC::Conditional<
        IsSameType<typename BlockMmad::X2ScaleType, int64_t>::value, uint64_t, typename BlockMmad::X2ScaleType>::type;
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
        uint32_t x1QuantMode;
        uint32_t x2QuantMode;
        uint32_t kAL1;
        uint32_t kBL1;
        uint32_t nBufferNum;
        uint32_t baseM;
        uint32_t baseN;
        uint32_t baseK;
        uint32_t isBias;
        uint32_t dbL0C;
    };

    struct Params {
        ProblemShape problemShape;
        BlockMmadParams mmadParams;
        BlockSchedulerParams schParams;
        QBMMTiling qbmmParams;
    };

public:
    __aicore__ inline void Init(const Params& params);
    __aicore__ inline void Run(const Params& params);
    __aicore__ inline void operator()(const Params& params) { Run(params); }

private:
    __aicore__ inline void ProcessSingleBatch(
        const Params& params, BlockSchedulerOp& bs, uint64_t batchCnt, bool isTailRound);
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
    AscendC::GlobalTensor<X2ScaleType> x2ScaleGlobal_;

    GM_ADDR aGmAddr_;
    GM_ADDR bGmAddr_;
    GM_ADDR cGmAddr_;
    GM_ADDR biasGmAddr_;
    GM_ADDR x2ScaleGmAddr_;
    uint64_t blockIdx_;
    uint64_t scaleScalar_{0};
    bool isBias_{false};
    bool isBiasThreeDim_{false};
    bool needUpdateTail_{false};
};

QBMM_CUBE_KERNEL_CLASS_TEMPLATE_DEF_PARAMS
__aicore__ inline void QuantMmBatchCube<QBMM_CUBE_KERNEL_FUNC_TEMPLATE_PARAMS>::Run(const Params& params)
{
    if constexpr (isAtomicAdd) {
        AscendC::SetAtomicAdd<float>();
    }
    Init(params);
    BlockSchedulerOp bs(params.problemShape, params.schParams);
    problemShape_ = ToShapeTuple(params.problemShape);

    BlockShape l0TileShape{params.qbmmParams.baseM, params.qbmmParams.baseN, params.qbmmParams.baseK, 0};
    bool enableL0CPingPong = (params.qbmmParams.dbL0C > 1);
    mmadOp_.Init(
        problemShape_, l0TileShape, params.qbmmParams.kAL1, params.qbmmParams.kBL1, params.qbmmParams.nBufferNum,
        static_cast<QuantBatchMatmul::QuantMode>(params.qbmmParams.x2QuantMode), isBias_, enableL0CPingPong);

    if (params.problemShape.b == 1) {
        ProcessSingleBatch(params, bs, 0, true);
        if constexpr (isAtomicAdd) {
            AscendC::SetAtomicNone();
        }
        return;
    }

    ProcessWithBatch(params, bs);
    if constexpr (isAtomicAdd) {
        AscendC::SetAtomicNone();
    }
}

QBMM_CUBE_KERNEL_CLASS_TEMPLATE_DEF_PARAMS
__aicore__ inline void QuantMmBatchCube<QBMM_CUBE_KERNEL_FUNC_TEMPLATE_PARAMS>::Init(const Params& params)
{
    aGmAddr_ = params.mmadParams.aGmAddr;
    bGmAddr_ = params.mmadParams.bGmAddr;
    cGmAddr_ = params.mmadParams.cGmAddr;
    if (params.qbmmParams.isBias == 1) {
        isBias_ = true;
        if (params.qbmmParams.biasThreeDim == 1) {
            isBiasThreeDim_ = true;
        }
        biasGmAddr_ = params.mmadParams.biasGmAddr;
    }
    if (static_cast<QuantBatchMatmul::QuantMode>(params.qbmmParams.x2QuantMode) ==
        QuantBatchMatmul::QuantMode::PERCHANNEL_MODE) { // perchannel
        x2ScaleGmAddr_ = params.mmadParams.x2ScaleGmAddr;
    } else if (
        static_cast<QuantBatchMatmul::QuantMode>(params.qbmmParams.x1QuantMode) ==
        QuantBatchMatmul::QuantMode::PERTENSOR_MODE) { // double-scale
        auto x1Scale = AscendC::GlobalTensor<float>();
        auto x2Scale = AscendC::GlobalTensor<float>();
        x1Scale.SetGlobalBuffer((__gm__ float*)params.mmadParams.x1ScaleGmAddr);
        x2Scale.SetGlobalBuffer((__gm__ float*)params.mmadParams.x2ScaleGmAddr);
        float deqScale = x1Scale.GetValue(0) * x2Scale.GetValue(0);
        uint32_t uint32Scale = *(reinterpret_cast<uint32_t*>(&deqScale));
        scaleScalar_ = reinterpret_cast<uint64_t>(uint32Scale & DEQ_SCALE_MUL); // fixpipe只能取高19位
    } else if (
        static_cast<QuantBatchMatmul::QuantMode>(params.qbmmParams.x2QuantMode) ==
        QuantBatchMatmul::QuantMode::PERTENSOR_MODE) { // pertensor
        if constexpr (IsSameType<X2ScaleType, uint64_t>::value) {
            x2ScaleGlobal_.SetGlobalBuffer((__gm__ uint64_t*)params.mmadParams.x2ScaleGmAddr);
            scaleScalar_ = x2ScaleGlobal_.GetValue(0);
        } else if constexpr (IsSameType<X2ScaleType, bfloat16_t>::value) {
            auto x2Scale = GlobalTensor<uint16_t>();
            x2Scale.SetGlobalBuffer((__gm__ uint16_t*)params.mmadParams.x2ScaleGmAddr);
            uint16_t uint16Scale = x2Scale.GetValue(0);
            uint32_t uint32Scale = static_cast<uint32_t>(uint16Scale << LEFT_SHIFT_16);
            scaleScalar_ = reinterpret_cast<uint64_t>(uint32Scale & DEQ_SCALE_MUL);
        } else {
            auto x2Scale = GlobalTensor<uint32_t>();
            x2Scale.SetGlobalBuffer((__gm__ uint32_t*)params.mmadParams.x2ScaleGmAddr);
            uint32_t uint32Scale = x2Scale.GetValue(0);
            scaleScalar_ = reinterpret_cast<uint64_t>(uint32Scale & DEQ_SCALE_MUL);
        }
    }
}

QBMM_CUBE_KERNEL_CLASS_TEMPLATE_DEF_PARAMS
__aicore__ inline void QuantMmBatchCube<QBMM_CUBE_KERNEL_FUNC_TEMPLATE_PARAMS>::ProcessWithBatch(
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
    for (uint64_t b1Index = 0; b1Index < params.qbmmParams.batchC1; ++b1Index) {
        uint64_t batchC2Offset = batchC1Offset;
        uint64_t batchA2Offset = batchA1Offset;
        uint64_t batchB2Offset = batchB1Offset;
        for (uint64_t b2Index = 0; b2Index < params.qbmmParams.batchC2; ++b2Index) {
            uint64_t batchC3Offset = batchC2Offset;
            uint64_t batchA3Offset = batchA2Offset;
            uint64_t batchB3Offset = batchB2Offset;
            for (uint64_t b3Index = 0; b3Index < params.qbmmParams.batchC3; ++b3Index) {
                uint64_t batchC4Offset = batchC3Offset;
                uint64_t batchA4Offset = batchA3Offset;
                uint64_t batchB4Offset = batchB3Offset;
                for (uint64_t b4Index = 0; b4Index < params.qbmmParams.batchC4; ++b4Index) {
                    bool isTailRound = curBatchC * bs.GetTotalCnt() > nonTailRoundCnt;
                    UpdateOffset(batchA4Offset, batchB4Offset, batchC4Offset);
                    ProcessSingleBatch(params, bs, (params.problemShape.b - curBatchC), isTailRound);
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

QBMM_CUBE_KERNEL_CLASS_TEMPLATE_DEF_PARAMS
__aicore__ inline void QuantMmBatchCube<QBMM_CUBE_KERNEL_FUNC_TEMPLATE_PARAMS>::UpdateOffset(
    uint64_t batchA4Offset, uint64_t batchB4Offset, uint64_t batchC4Offset)
{
    Get<QuantBatchMatmul::IDX_A_OFFSET>(baseOffset_) =
        batchA4Offset * Get<MNK_M>(problemShape_) * Get<MNK_K>(problemShape_);
    if constexpr (FormatB == CubeFormat::NZ) {
        if constexpr (transB) {
            Get<QuantBatchMatmul::IDX_B_OFFSET>(baseOffset_) =
                batchB4Offset * Cmct::Gemm::CeilDiv(Get<MNK_K>(problemShape_), static_cast<uint64_t>(QBMM_DATA_BLOCK)) *
                Cmct::Gemm::CeilDiv(Get<MNK_N>(problemShape_), AscendC::BLOCK_CUBE) * AscendC::BLOCK_CUBE *
                QBMM_DATA_BLOCK;
        } else {
            Get<QuantBatchMatmul::IDX_B_OFFSET>(baseOffset_) =
                batchB4Offset * Cmct::Gemm::CeilDiv(Get<MNK_N>(problemShape_), static_cast<uint64_t>(QBMM_DATA_BLOCK)) *
                Cmct::Gemm::CeilDiv(Get<MNK_K>(problemShape_), AscendC::BLOCK_CUBE) * AscendC::BLOCK_CUBE *
                QBMM_DATA_BLOCK;
        }
    } else {
        Get<QuantBatchMatmul::IDX_B_OFFSET>(baseOffset_) =
            batchB4Offset * Get<MNK_N>(problemShape_) * Get<MNK_K>(problemShape_);
    }
    // x1Scale and x2Scale are set 0 by default because they are not supported for batch
    Get<QuantBatchMatmul::IDX_C_OFFSET>(baseOffset_) =
        batchC4Offset * Get<MNK_M>(problemShape_) * Get<MNK_N>(problemShape_);
    if (isBiasThreeDim_) {
        // bias set 0 by default
        Get<QuantBatchMatmul::IDX_BIAS_OFFSET>(baseOffset_) = batchC4Offset * Get<MNK_N>(problemShape_);
    }
}

QBMM_CUBE_KERNEL_CLASS_TEMPLATE_DEF_PARAMS
__aicore__ inline void QuantMmBatchCube<QBMM_CUBE_KERNEL_FUNC_TEMPLATE_PARAMS>::UpdateMMGlobalAddr()
{
    aGlobal_.SetGlobalBuffer((__gm__ AType*)aGmAddr_ + Get<QuantBatchMatmul::IDX_A_OFFSET>(baseOffset_));
    bGlobal_.SetGlobalBuffer((__gm__ BType*)bGmAddr_ + Get<QuantBatchMatmul::IDX_B_OFFSET>(baseOffset_));
    cGlobal_.SetGlobalBuffer((__gm__ CType*)cGmAddr_ + Get<QuantBatchMatmul::IDX_C_OFFSET>(baseOffset_));
    if (isBias_) {
        biasGlobal_.SetGlobalBuffer(
            (__gm__ BiasType*)biasGmAddr_ + Get<QuantBatchMatmul::IDX_BIAS_OFFSET>(baseOffset_));
    }
    x2ScaleGlobal_.SetGlobalBuffer(
        (__gm__ X2ScaleType*)x2ScaleGmAddr_ + Get<QuantBatchMatmul::IDX_X2SCALE_OFFSET>(baseOffset_));
}

QBMM_CUBE_KERNEL_CLASS_TEMPLATE_DEF_PARAMS
__aicore__ inline void QuantMmBatchCube<QBMM_CUBE_KERNEL_FUNC_TEMPLATE_PARAMS>::SetL2Cache(
    const ProblemShape& problemShape, uint64_t curBaseM, uint64_t baseN)
{
    if constexpr (FormatB != CubeFormat::ND) {
        if (curBaseM >= problemShape.m) {
            bGlobal_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            x2ScaleGlobal_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        } else {
            bGlobal_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_NORMAL);
            x2ScaleGlobal_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_NORMAL);
        }
    } else {
        if constexpr (transB) {
            if (curBaseM >= problemShape.m && (problemShape.k & 0xff) == 0) {
                bGlobal_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                x2ScaleGlobal_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            } else {
                bGlobal_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_NORMAL);
                x2ScaleGlobal_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_NORMAL);
            }
        } else {
            if (curBaseM >= problemShape.m && (problemShape.n & 0xff) == 0 && (baseN & 0xff) == 0) {
                bGlobal_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
                x2ScaleGlobal_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
            } else {
                bGlobal_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_NORMAL);
                x2ScaleGlobal_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_NORMAL);
            }
        }
    }
}

QBMM_CUBE_KERNEL_CLASS_TEMPLATE_DEF_PARAMS
__aicore__ inline void QuantMmBatchCube<QBMM_CUBE_KERNEL_FUNC_TEMPLATE_PARAMS>::ProcessSingleBatch(
    const Params& params, BlockSchedulerOp& bs, uint64_t restBatch, bool isTailRound)
{
    UpdateMMGlobalAddr();
    CoordClass coord(
        params.problemShape.m, params.problemShape.n, params.problemShape.k, params.qbmmParams.baseM,
        params.qbmmParams.baseN, params.qbmmParams.baseK);
    BlockCoord blockIdx;
    // both tail of current batch and rest batch are tail round
    if (needUpdateTail_ || (isTailRound && ((bs.GetEndBlockIdx() + 1) + (restBatch * bs.GetTotalCnt())) *
                                                   params.schParams.mTailTile * params.schParams.nTailTile <=
                                               AscendC::GetBlockNum())) {
        needUpdateTail_ = true;
        bs.UpdateTailTile(params.schParams.mTailTile, params.schParams.nTailTile);
    }
    SetL2Cache(params.problemShape, params.qbmmParams.baseM, params.qbmmParams.baseN);
    while (bs.GetTileIdx(blockIdx)) {
        BlockShape singleShape =
            bs.template GetBlockShape<QuantBatchMatmul::QuantMode::DEFAULT, QuantBatchMatmul::QuantMode::DEFAULT>(
                blockIdx);
        if (Get<MNK_M>(singleShape) <= 0 || Get<MNK_N>(singleShape) <= 0) {
            return;
        }
        AscendC::Std::tuple<uint32_t, uint32_t, uint32_t, uint32_t> loadBalanceInfo = bs.GetLoadBalanceInfo();
        blockOffset_ = coord.template GetQuantOffset<QuantBatchMatmul::QuantMode::DEFAULT, AType, true>(
            Get<QuantBatchMatmul::IDX_M_TILEIDX>(blockIdx), Get<QuantBatchMatmul::IDX_N_TILEIDX>(blockIdx),
            Get<QuantBatchMatmul::IDX_M_TAIL_SPLIT_TILEIDX>(singleShape),
            Get<QuantBatchMatmul::IDX_N_TAIL_SPLIT_TILEIDX>(singleShape), loadBalanceInfo);

        if (static_cast<QuantBatchMatmul::QuantMode>(params.qbmmParams.x2QuantMode) ==
            QuantBatchMatmul::QuantMode::PERCHANNEL_MODE) { // perchannel
            mmadOp_(
                aGlobal_[Get<QuantBatchMatmul::IDX_A_OFFSET>(blockOffset_)],
                bGlobal_[Get<QuantBatchMatmul::IDX_B_OFFSET>(blockOffset_)],
                x2ScaleGlobal_[Get<QuantBatchMatmul::IDX_X2SCALE_OFFSET>(blockOffset_)],
                biasGlobal_[Get<QuantBatchMatmul::IDX_BIAS_OFFSET>(blockOffset_)],
                cGlobal_[Get<QuantBatchMatmul::IDX_C_OFFSET>(blockOffset_)], singleShape);
        } else { // double-scale or pertensor
            mmadOp_(
                aGlobal_[Get<QuantBatchMatmul::IDX_A_OFFSET>(blockOffset_)],
                bGlobal_[Get<QuantBatchMatmul::IDX_B_OFFSET>(blockOffset_)], scaleScalar_,
                biasGlobal_[Get<QuantBatchMatmul::IDX_BIAS_OFFSET>(blockOffset_)],
                cGlobal_[Get<QuantBatchMatmul::IDX_C_OFFSET>(blockOffset_)], singleShape);
        }
    }
    bs.UpdateNextBatchBlockRoundParams();
}

} // namespace Kernel
} // namespace Gemm
} // namespace Cmct
