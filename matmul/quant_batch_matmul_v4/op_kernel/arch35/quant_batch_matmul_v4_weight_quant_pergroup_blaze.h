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
 * \file quant_batch_matmul_v4_weight_quant_pergroup_blaze.h
 * \brief T-CG per-group weight dequant kernel entry via blaze GemmUniversal.
 */

#pragma once

#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif

#include "blaze/gemm/block/block_mmad_wqmm_mix_prologue_fixpipe_quant.h"
#include "blaze/gemm/block/block_scheduler_matmul_swat_with_tail_split.h"
#include "blaze/gemm/kernel/kernel_universal.h"
#include "blaze/gemm/utils/layout_utils.h"
#include "quant_batch_matmul_v4_tiling_data_apt.h"

namespace QuantBatchMatmulV4 {
namespace Arch35 {

template <bool IS_WEIGHT_NZ>
__aicore__ inline void RunWeightQuantPergroupBlaze(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR x2Scale, GM_ADDR yScale, GM_ADDR y,
    const qbmmv4_tiling::QuantBatchMatmulV4WeightQuantSwatTilingData& tilingData)
{
    using LayoutA = AscendC::Te::NDExtLayoutPtn;
    using LayoutC = AscendC::Te::NDExtLayoutPtn;
    using LayoutB = AscendC::Std::conditional_t<IS_WEIGHT_NZ, AscendC::Te::NZLayoutPtn, AscendC::Te::DNExtLayoutPtn>;
    // The B side carries the packed-FP4 weight plus the per-group scale (x2Scale, consumed
    // by the AIV dequant in UB). TCG has no bias input: the trailing BiasType/LayoutBias
    // slots only satisfy the BlockMmad template signature.
    using BTypeTuple = AscendC::Std::tuple<DTYPE_X2, DTYPE_X2_SCALE>;
    using BlockMmadType = Blaze::Gemm::Block::BlockMmad<Blaze::Gemm::MatmulWithWeightQuantPergroup, DTYPE_X1, LayoutA,
                                                        BTypeTuple, LayoutB, DTYPE_Y, LayoutC, void, void>;
    using ProblemShape = AscendC::Te::Shape<int64_t, int64_t, int64_t>;
    // Library-standard SWAT scheduler (the MX weight-prologue twin's scheduler, also used by
    // the v4 MX variant); the host SWAT solver fills the tail params, degenerate values keep
    // the natural-remainder tails.
    using BlockSchedulerType = Blaze::Gemm::Block::BlockSchedulerMatmulSwatWithTailSplit<ProblemShape>;
    using KernelImpl = Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, BlockMmadType, void, BlockSchedulerType>;

    // BlockMmad::Params carries both the quantized-fixpipe fields and the per-group
    // weight-prologue fields; fill the per-group subset by name (the GM-B streaming fields
    // keep their defaults). Field mapping from the shared SWAT tiling data: stepM == stepN
    // == 1 (SWAT invariant), kBL1 = tileShapeKL1 and kAL1 = tileShapeScaleKL1 (one A L1
    // generation spans tileShapeScaleKL1 / tileShapeKL1 B generations), and the A/B L1 slot
    // counts both come from l1BufferNum. The K-split two-AIV mode stays disabled and L0C
    // runs single-buffered, matching the former tiling's constant values.
    typename BlockMmadType::Params mmadParams{};
    mmadParams.aGmAddr = x1;
    mmadParams.cGmAddr = y;
    mmadParams.yScaleGmAddr = yScale;
    mmadParams.l1TileShape = asc::te::make_shape(
        static_cast<int64_t>(tilingData.baseM), static_cast<int64_t>(tilingData.baseN),
        static_cast<int64_t>(tilingData.tileShapeScaleKL1), static_cast<int64_t>(tilingData.tileShapeKL1));
    mmadParams.l0TileShape = asc::te::make_shape(static_cast<int64_t>(tilingData.baseM),
                                                 static_cast<int64_t>(tilingData.baseN),
                                                 static_cast<int64_t>(tilingData.baseK));
    mmadParams.vecCoreParallel = 0;
    mmadParams.AL1Pingpong = static_cast<uint16_t>(tilingData.l1BufferNum);
    mmadParams.BL1Pingpong = static_cast<uint16_t>(tilingData.l1BufferNum);
    mmadParams.dbL0C = 1;
    typename KernelImpl::Params params{
        asc::te::make_shape(static_cast<int64_t>(tilingData.m), static_cast<int64_t>(tilingData.n),
                            static_cast<int64_t>(tilingData.k)),
        mmadParams,
        {x2, x2Scale, tilingData.groupSize, tilingData.nBubSize, tilingData.kBubSize},
        {tilingData.baseM, tilingData.baseN, tilingData.mTailTile, tilingData.nTailTile, tilingData.mBaseTailSplitCnt,
         tilingData.nBaseTailSplitCnt, tilingData.mTailMain, tilingData.nTailMain}};
    KernelImpl kernel;
    kernel(params);
}

template <bool IS_WEIGHT_NZ>
__aicore__ inline void InvokeWeightQuantPergroupBlaze(GM_ADDR x1, GM_ADDR x2, [[maybe_unused]] GM_ADDR bias,
                                                      [[maybe_unused]] GM_ADDR x1_scale, GM_ADDR x2_scale,
                                                      GM_ADDR y_scale, [[maybe_unused]] GM_ADDR x1_offset,
                                                      [[maybe_unused]] GM_ADDR x2_offset,
                                                      [[maybe_unused]] GM_ADDR y_offset, GM_ADDR y,
                                                      [[maybe_unused]] GM_ADDR workspace, const GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    GET_TILING_DATA_WITH_STRUCT(qbmmv4_tiling::QuantBatchMatmulV4WeightQuantSwatTilingData, tilingDataIn, tiling);
    RunWeightQuantPergroupBlaze<IS_WEIGHT_NZ>(x1, x2, x2_scale, y_scale, y, tilingDataIn);
}

} // namespace Arch35
} // namespace QuantBatchMatmulV4
