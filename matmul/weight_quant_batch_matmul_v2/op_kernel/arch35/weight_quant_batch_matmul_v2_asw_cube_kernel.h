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
 *        3. 去掉了 isAtomicAdd（本算子 ASW 路径不需要）；
 *        4. 仅支持 batch == 1：多 batch 场景由 iterbatch 模板承接，调度使用算子内实现的
 *           无 batch 滑窗调度器 BlockSchedulerWqbmmAsw（weight_quant_batch_matmul_v2_asw_scheduler.h）。
 */
#pragma once

#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#include "kernel_operator_intf.h"
#endif

#include "cmct/utils/common_utils.h"
#include "cmct/utils/coord_utils.h"
#include "cmct/utils/layout_utils.h"
#include "cmct/utils/quant_batch_matmul_constant.h"
#include "cmct/utils/tuple_utils.h"
#include "weight_quant_batch_matmul_v2_arch35_tiling_data.h"
#include "weight_quant_batch_matmul_v2_asw_scheduler.h"
#include "weight_quant_batch_matmul_v2_kernel_util.h"

namespace WeightQuantBatchMatmulV2::Arch35 {

using namespace Cmct;
using namespace Cmct::Gemm;
using namespace Cmct::Gemm::QuantBatchMatmul;

template <class ProblemShape, class BlockMmad, class BlockEpilogue>
class WeightQuantBmmV2AswCubeKernel {
public:
    __aicore__ inline WeightQuantBmmV2AswCubeKernel() {}
    __aicore__ inline ~WeightQuantBmmV2AswCubeKernel() {}

    static constexpr bool transA = BlockMmad::transA;
    static constexpr bool transB = BlockMmad::transB;

    using BlockMmadParams = typename BlockMmad::Params;
    using AType = typename BlockMmad::AType;
    using BlockSchedulerOp = BlockSchedulerWqbmmAsw<ProblemShape, transA, transB>;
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

    // batch == 1 场景：batch 各维与 biasThreeDim 恒为定值，不再占用 tiling 字段
    struct WQBmmTiling {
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

        ProcessSingleBatch(params, bs);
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

    __aicore__ inline void ProcessSingleBatch(const Params& params, BlockSchedulerOp& bs)
    {
        CoordClass coord(params.problemShape.m, params.problemShape.n, params.problemShape.k,
                         params.wqbmmParams.baseM, params.wqbmmParams.baseN, params.wqbmmParams.baseK);
        BlockCoord blockIdx;
        // 尾窗口基本块再切分：尾轮存在空闲核时，将尾块按 mTailTile * nTailTile 分摊给更多核
        if ((bs.GetEndBlockIdx() + 1) * params.schParams.mTailTile * params.schParams.nTailTile <=
            AscendC::GetBlockNum()) {
            bs.UpdateTailTile(params.schParams.mTailTile, params.schParams.nTailTile);
        }
        while (bs.GetTileIdx(blockIdx)) {
            BlockShape singleShape = bs.GetBlockShape(blockIdx);
            if (Get<MNK_M>(singleShape) <= 0 || Get<MNK_N>(singleShape) <= 0) {
                return;
            }
            AscendC::Std::tuple<uint32_t, uint32_t, uint32_t, uint32_t> loadBalanceInfo = bs.GetLoadBalanceInfo();
            blockOffset_ = coord.template GetQuantOffset<QuantMode::DEFAULT, AType, true>(
                Get<IDX_M_TILEIDX>(blockIdx), Get<IDX_N_TILEIDX>(blockIdx),
                Get<IDX_M_TAIL_SPLIT_TILEIDX>(singleShape), Get<IDX_N_TAIL_SPLIT_TILEIDX>(singleShape),
                loadBalanceInfo);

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
    bool isBias_{false};
    uint64_t scaleScalar_{0};
};
} // namespace WeightQuantBatchMatmulV2::Arch35
