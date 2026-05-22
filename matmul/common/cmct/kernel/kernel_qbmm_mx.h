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
    using BlockCoord = typename BlockSchedulerOp::BlockCoord;
    // x1,x2,x1Scale,x2Scale,bias,y
    using BlockOffset = AscendC::Shape<int64_t, int64_t, int64_t, int64_t, int64_t, int64_t>;
    using CoordClass = Coordinate<transA, transB, CubeFormat::ND, FormatB, CubeFormat::ND>;
    using BlockSchedulerParams = typename BlockSchedulerOp::Params;

    struct QBMMTiling {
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
    __aicore__ inline void ProcessSingleBatch(const Params& params, BlockSchedulerOp& bs);
    __aicore__ inline TupleShape ToShapeTuple(const ProblemShape& problemShape)
    {
        return {problemShape.m, problemShape.n, problemShape.k};
    }
    __aicore__ inline void UpdateMMGlobalAddr(const Params& params);
    __aicore__ inline void SetL2Cache(const ProblemShape& problemShape, uint32_t curBaseM, uint32_t baseN);

private:
    BlockMmad mmadOp_;
    AscendC::GlobalTensor<AType> aGlobal_;
    AscendC::GlobalTensor<BType> bGlobal_;
    AscendC::GlobalTensor<CType> cGlobal_;
    AscendC::GlobalTensor<BiasType> biasGlobal_;
    AscendC::GlobalTensor<fp8_e8m0_t> x1scaleGlobal_;
    AscendC::GlobalTensor<fp8_e8m0_t> x2scaleGlobal_;
    bool isBias_{false};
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
    ProcessSingleBatch(params, bs);
    if constexpr (isAtomicAdd) {
        AscendC::SetAtomicNone();
    }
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
        isBias_ = true;
    }
}

QBMM_MX_KERNEL_CLASS_TEM_PARAMS
__aicore__ inline void QuantMmBatchMX<QBMM_MX_KERNEL_FUN_TEM_PARAMS>::UpdateMMGlobalAddr(
    const Params& params)
{
    const auto& mmParams = params.mmadParams;
    aGlobal_.SetGlobalBuffer((__gm__ AType*)mmParams.aGmAddr);
    bGlobal_.SetGlobalBuffer((__gm__ BType*)mmParams.bGmAddr);
    cGlobal_.SetGlobalBuffer((__gm__ CType*)mmParams.cGmAddr);
    x1scaleGlobal_.SetGlobalBuffer((__gm__ fp8_e8m0_t*)mmParams.pertokenScaleGmAddr);
    x2scaleGlobal_.SetGlobalBuffer((__gm__ fp8_e8m0_t*)mmParams.scaleGmAddr);
    if (isBias_) {
        biasGlobal_.SetGlobalBuffer((__gm__ BiasType*)mmParams.biasGmAddr);
    }
    if constexpr (isAtomicAdd) {
        cGlobal_.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    }
}

QBMM_MX_KERNEL_CLASS_TEM_PARAMS
__aicore__ inline void QuantMmBatchMX<QBMM_MX_KERNEL_FUN_TEM_PARAMS>::ProcessSingleBatch(
    const Params& params, BlockSchedulerOp& bs)
{
    UpdateMMGlobalAddr(params);
    const auto& problemShape = params.problemShape;
    const auto& qbmmParams = params.qbmmParams;
    CoordClass coord(
        problemShape.m, problemShape.n, problemShape.k, qbmmParams.baseM, qbmmParams.baseN, qbmmParams.baseK);
    BlockCoord blockIdx;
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
