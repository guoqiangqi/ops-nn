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
 * \file weight_quant_batch_matmul_v2_asw_cube_kernel.h
 * \brief WeightQuantBatchMatmulV2 ASW 场景的 cmct 风格 kernel 层，结构对齐 cmct QuantMmBatchCube
 *        （matmul/common/cmct/kernel/kernel_qbmm_cube.h），差异：
 *        1. 增加 shiftValue / l2CacheDisable 的 tiling 穿透（5102 定点架构需要 fixShiftVal）；
 *        2. scale 仅支持 per-tensor 标量（uint64）与 per-channel 向量（uint64）两种形态，
 *           不支持 double-scale；antiquantScale 在该路径上已是 fixpipe 要求的 uint64 打包格式；
 *        3. 去掉了 isAtomicAdd（本算子 ASW 路径不需要）。
 */
#pragma once

#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#include "kernel_operator_intf.h"
#endif

#include "cmct/block/block_scheduler_qbmm.h"
#include "cmct/utils/common_utils.h"
#include "cmct/utils/coord_utils.h"
#include "cmct/utils/layout_utils.h"
#include "cmct/utils/quant_batch_matmul_constant.h"
#include "cmct/utils/tuple_utils.h"
#include "weight_quant_batch_matmul_v2_arch35_tiling_data.h"
#include "weight_quant_batch_matmul_v2_kernel_util.h"

namespace WeightQuantBatchMatmulV2::Arch35 {

using namespace Cmct;
using namespace Cmct::Gemm;
using namespace Cmct::Gemm::QuantBatchMatmul;

template <class ProblemShape, class BlockMmad, class BlockEpilogue, class BlockScheduler>
class WeightQuantBmmV2AswCubeKernel {
public:
    __aicore__ inline WeightQuantBmmV2AswCubeKernel() {}
    __aicore__ inline ~WeightQuantBmmV2AswCubeKernel() {}

    static constexpr bool transA = BlockMmad::transA;
    static constexpr bool transB = BlockMmad::transB;

    using BlockMmadParams = typename BlockMmad::Params;
    using AType = typename BlockMmad::AType;
    using BlockSchedulerOp = typename Block::BlockSchedulerSelector<ProblemShape, typename BlockMmad::L1TileShape,
                                                                    typename BlockMmad::L0TileShape, BlockScheduler,
                                                                    transA, transB, AType>::SchedulerOp;
    using BType = typename BlockMmad::BType;
    using CType = typename BlockMmad::CType;
    using X2ScaleType = uint64_t;
    using BiasType = typename BlockMmad::BiasType;
    static constexpr CubeFormat FormatB = TagToFormat<typename BlockMmad::LayoutB>::format;

    using TupleShape = AscendC::Shape<int64_t, int64_t, int64_t>;
    using BlockShape = AscendC::Shape<int64_t, int64_t, int64_t, int64_t>;
    using BlockCoord = AscendC::Coord<int64_t, int64_t, int64_t, int64_t>;
    // x1,x2,x1Scale,x2Scale,bias,y
    using BlockOffset = AscendC::Shape<int64_t, int64_t, int64_t, int64_t, int64_t, int64_t>;
    using CoordClass = Coordinate<transA, transB, CubeFormat::ND, FormatB, CubeFormat::ND>;
    using BlockSchedulerParams = typename BlockSchedulerOp::Params;

    struct WQBmmTiling {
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
        uint32_t x2QuantMode;
        uint32_t kAL1;
        uint32_t kBL1;
        uint32_t nBufferNum;
        uint32_t baseM;
        uint32_t baseN;
        uint32_t baseK;
        uint32_t isBias;
        uint32_t dbL0C;
        uint32_t shiftValue;
        uint32_t l2CacheDisable;
    };

    struct Params {
        ProblemShape problemShape;
        BlockMmadParams mmadParams;
        BlockSchedulerParams schParams;
        WQBmmTiling wqbmmParams;
    };

    __aicore__ inline void operator()(const Params& params) { Run(params); }

    __aicore__ inline void Run(const Params& params)
    {
        Init(params);
        BlockSchedulerOp bs(params.problemShape, params.schParams);
        problemShape_ = {params.problemShape.m, params.problemShape.n, params.problemShape.k};

        BlockShape l0TileShape{params.wqbmmParams.baseM, params.wqbmmParams.baseN, params.wqbmmParams.baseK, 0};
        bool enableL0CPingPong = (params.wqbmmParams.dbL0C > 1);
        mmadOp_.Init(problemShape_, l0TileShape, params.wqbmmParams.kAL1, params.wqbmmParams.kBL1,
                     params.wqbmmParams.nBufferNum,
                     static_cast<QuantMode>(params.wqbmmParams.x2QuantMode), isBias_, enableL0CPingPong,
                     static_cast<uint8_t>(params.wqbmmParams.shiftValue));

        if (params.problemShape.b == 1) {
            ProcessSingleBatch(params, bs, 0, true);
            return;
        }
        ProcessWithBatch(params, bs);
    }

private:
    __aicore__ inline void Init(const Params& params)
    {
        if ASCEND_IS_AIV {
            return;
        }
        aGlobal_.SetGlobalBuffer((__gm__ AType*)params.mmadParams.aGmAddr);
        bGlobal_.SetGlobalBuffer((__gm__ BType*)params.mmadParams.bGmAddr);
        cGlobal_.SetGlobalBuffer((__gm__ CType*)params.mmadParams.cGmAddr);
        if (params.wqbmmParams.isBias == 1) {
            isBias_ = true;
            biasGlobal_.SetGlobalBuffer((__gm__ BiasType*)params.mmadParams.biasGmAddr);
        }
        x2ScaleGlobal_.SetGlobalBuffer((__gm__ X2ScaleType*)params.mmadParams.x2ScaleGmAddr);
        if (static_cast<QuantMode>(params.wqbmmParams.x2QuantMode) == QuantMode::PERTENSOR_MODE) {
            scaleScalar_ = x2ScaleGlobal_.GetValue(0);
        }
        // L2 cache hint（仅5102生效）
        SetL2CacheHintHelper<AType, BType, BiasType, CType>(
            static_cast<wqbmmv2_tiling::L2CacheMode>(params.wqbmmParams.l2CacheDisable), aGlobal_, bGlobal_);
    }

    __aicore__ inline void ProcessWithBatch(const Params& params, BlockSchedulerOp& bs)
    {
        uint64_t batchC3C4 = static_cast<uint64_t>(params.wqbmmParams.batchC3) * params.wqbmmParams.batchC4;
        uint64_t batchC2C3C4 = params.wqbmmParams.batchC2 * batchC3C4;
        uint64_t batchB3B4 = static_cast<uint64_t>(params.wqbmmParams.batchB3) * params.wqbmmParams.batchB4;
        uint64_t batchB2B3B4 = params.wqbmmParams.batchB2 * batchB3B4;
        uint64_t batchA3A4 = static_cast<uint64_t>(params.wqbmmParams.batchA3) * params.wqbmmParams.batchA4;
        uint64_t batchA2A3A4 = params.wqbmmParams.batchA2 * batchA3A4;
        uint32_t multiA1C1 = params.wqbmmParams.batchA1 / params.wqbmmParams.batchC1;
        uint32_t multiA2C2 = params.wqbmmParams.batchA2 / params.wqbmmParams.batchC2;
        uint32_t multiA3C3 = params.wqbmmParams.batchA3 / params.wqbmmParams.batchC3;
        uint32_t multiA4C4 = params.wqbmmParams.batchA4 / params.wqbmmParams.batchC4;
        uint32_t multiB1C1 = params.wqbmmParams.batchB1 / params.wqbmmParams.batchC1;
        uint32_t multiB2C2 = params.wqbmmParams.batchB2 / params.wqbmmParams.batchC2;
        uint32_t multiB3C3 = params.wqbmmParams.batchB3 / params.wqbmmParams.batchC3;
        uint32_t multiB4C4 = params.wqbmmParams.batchB4 / params.wqbmmParams.batchC4;

        uint64_t batchC1Offset = 0;
        uint64_t batchA1Offset = 0;
        uint64_t batchB1Offset = 0;
        uint64_t curBatchC = 1UL;
        uint64_t totalCnt = bs.GetTotalCnt() * params.problemShape.b;
        uint64_t nonTailRoundCnt = (totalCnt / AscendC::GetBlockNum()) * AscendC::GetBlockNum();
        for (uint64_t b1Index = 0; b1Index < params.wqbmmParams.batchC1; ++b1Index) {
            uint64_t batchC2Offset = batchC1Offset;
            uint64_t batchA2Offset = batchA1Offset;
            uint64_t batchB2Offset = batchB1Offset;
            for (uint64_t b2Index = 0; b2Index < params.wqbmmParams.batchC2; ++b2Index) {
                uint64_t batchC3Offset = batchC2Offset;
                uint64_t batchA3Offset = batchA2Offset;
                uint64_t batchB3Offset = batchB2Offset;
                for (uint64_t b3Index = 0; b3Index < params.wqbmmParams.batchC3; ++b3Index) {
                    batchCOffset_ = batchC3Offset;
                    batchAOffset_ = batchA3Offset;
                    batchBOffset_ = batchB3Offset;
                    for (uint64_t b4Index = 0; b4Index < params.wqbmmParams.batchC4; ++b4Index) {
                        bool isTailRound = curBatchC * bs.GetTotalCnt() > nonTailRoundCnt;
                        ProcessSingleBatch(params, bs, (params.problemShape.b - curBatchC), isTailRound);
                        curBatchC++;
                        batchCOffset_ += 1;
                        batchAOffset_ += multiA4C4;
                        batchBOffset_ += multiB4C4;
                    }
                    batchC3Offset += params.wqbmmParams.batchC4;
                    batchA3Offset += params.wqbmmParams.batchA4 * static_cast<uint64_t>(multiA3C3);
                    batchB3Offset += params.wqbmmParams.batchB4 * multiB3C3;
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

    __aicore__ inline void ProcessSingleBatch(const Params& params, BlockSchedulerOp& bs, uint64_t restBatch,
                                              bool isTailRound)
    {
        CoordClass coord(params.problemShape.m, params.problemShape.n, params.problemShape.k,
                         params.wqbmmParams.baseM, params.wqbmmParams.baseN, params.wqbmmParams.baseK);
        BlockCoord blockIdx;
        // both tail of current batch and rest batch are tail round
        if (needUpdateTail_ || (isTailRound && ((bs.GetEndBlockIdx() + 1) + (restBatch * bs.GetTotalCnt())) *
                                                       params.schParams.mTailTile * params.schParams.nTailTile <=
                                                   AscendC::GetBlockNum())) {
            needUpdateTail_ = true;
            bs.UpdateTailTile(params.schParams.mTailTile, params.schParams.nTailTile);
        }
        while (bs.GetTileIdx(blockIdx)) {
            BlockShape singleShape = bs.template GetBlockShape<QuantMode::DEFAULT, QuantMode::DEFAULT>(blockIdx);
            if (Get<MNK_M>(singleShape) <= 0 || Get<MNK_N>(singleShape) <= 0) {
                return;
            }
            AscendC::Std::tuple<uint32_t, uint32_t, uint32_t, uint32_t> loadBalanceInfo = bs.GetLoadBalanceInfo();
            blockOffset_ = coord.template GetQuantOffset<QuantMode::DEFAULT, AType, true>(
                Get<IDX_M_TILEIDX>(blockIdx), Get<IDX_N_TILEIDX>(blockIdx),
                Get<IDX_M_TAIL_SPLIT_TILEIDX>(singleShape), Get<IDX_N_TAIL_SPLIT_TILEIDX>(singleShape),
                loadBalanceInfo);

            Get<IDX_A_OFFSET>(blockOffset_) += batchAOffset_ * params.problemShape.m * params.problemShape.k;
            Get<IDX_B_OFFSET>(blockOffset_) += batchBOffset_ * params.problemShape.n * params.problemShape.k;
            Get<IDX_C_OFFSET>(blockOffset_) += batchCOffset_ * params.problemShape.m * params.problemShape.n;

            if (static_cast<bool>(params.wqbmmParams.biasThreeDim)) {
                Get<IDX_BIAS_OFFSET>(blockOffset_) += batchCOffset_ * params.problemShape.n;
            }

            if (static_cast<QuantMode>(params.wqbmmParams.x2QuantMode) == QuantMode::PERCHANNEL_MODE) { // perchannel
                mmadOp_(aGlobal_[Get<IDX_A_OFFSET>(blockOffset_)], bGlobal_[Get<IDX_B_OFFSET>(blockOffset_)],
                        x2ScaleGlobal_[Get<IDX_X2SCALE_OFFSET>(blockOffset_)],
                        biasGlobal_[Get<IDX_BIAS_OFFSET>(blockOffset_)],
                        cGlobal_[Get<IDX_C_OFFSET>(blockOffset_)], singleShape);
            } else { // pertensor
                mmadOp_(aGlobal_[Get<IDX_A_OFFSET>(blockOffset_)], bGlobal_[Get<IDX_B_OFFSET>(blockOffset_)],
                        scaleScalar_, biasGlobal_[Get<IDX_BIAS_OFFSET>(blockOffset_)],
                        cGlobal_[Get<IDX_C_OFFSET>(blockOffset_)], singleShape);
            }
        }
        bs.UpdateNextBatchBlockRoundParams();
    }

private:
    BlockMmad mmadOp_;
    TupleShape problemShape_{};
    BlockOffset blockOffset_{0, 0, 0, 0, 0, 0};
    AscendC::GlobalTensor<AType> aGlobal_;
    AscendC::GlobalTensor<BType> bGlobal_;
    AscendC::GlobalTensor<CType> cGlobal_;
    AscendC::GlobalTensor<BiasType> biasGlobal_;
    AscendC::GlobalTensor<X2ScaleType> x2ScaleGlobal_;
    uint64_t batchCOffset_{0};
    uint64_t batchAOffset_{0};
    uint64_t batchBOffset_{0};
    bool isBias_{false};
    uint64_t scaleScalar_{0};
    bool needUpdateTail_{false};
};
} // namespace WeightQuantBatchMatmulV2::Arch35
