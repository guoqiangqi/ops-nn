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
 * \file quant_batch_matmul_v4_weight_quant_per_group_blaze.h
 * \brief Blaze entry point for PER_GROUP (A8W4 T-CG) weight quantization matmul.
 *        Uses static block split scheduler with RegBase tiling data (QuantBatchMatmulV4TilingDataParams).
 */
#pragma once

#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif

#include "blaze/gemm/kernel/kernel_matmul_mix_weight_prologue_per_group.h"
#include "quant_batch_matmul_v4_tiling_data_apt.h"

namespace QuantBatchMatmulV4 {
namespace Arch35 {

template <bool IS_WEIGHT_NZ>
__aicore__ inline void RunWeightQuantPerGroupBlazeSwat(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR x2_scale, GM_ADDR y_scale, GM_ADDR y,
    const qbmmv4_tiling::QuantBatchMatmulV4TilingDataParams& tilingData)
{
    using AType = DTYPE_X1;
    using BType = DTYPE_X2;
    using ScaleType = DTYPE_Y;
    using CType = DTYPE_Y;

    using LayoutA = AscendC::Te::NDExtLayoutPtn;
    using LayoutB = AscendC::Std::conditional_t<IS_WEIGHT_NZ, AscendC::Te::ZNLayoutPtn, AscendC::Te::DNExtLayoutPtn>;
    using LayoutScaleB = AscendC::Std::conditional_t<IS_WEIGHT_NZ, AscendC::Te::NDExtLayoutPtn, AscendC::Te::DNExtLayoutPtn>;
    using LayoutC = AscendC::Te::NDExtLayoutPtn;

    using ProblemShape = AscendC::Te::Shape<int64_t, int64_t, int64_t>;
    using DispatchPolicy = Blaze::Gemm::MatmulWithWeightQuantPerGroup;
    using BlockMmad = Blaze::Gemm::Block::BlockMmad<
        DispatchPolicy, AType, LayoutA,
        AscendC::Std::tuple<BType, ScaleType>, AscendC::Std::tuple<LayoutB, LayoutScaleB>,
        CType, LayoutC, void, void>;
    using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerStaticSplit<ProblemShape>;
    using KernelImpl = Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, BlockMmad, void, BlockScheduler>;

    const auto& mt = tilingData.matmulTiling;
    typename KernelImpl::Params params{
        AscendC::Te::MakeShape(static_cast<int64_t>(tilingData.mSize), static_cast<int64_t>(tilingData.nSize),
                               static_cast<int64_t>(tilingData.kSize)),
        {x1, y_scale, y,
         AscendC::Te::MakeShape(static_cast<int64_t>(mt.baseM), static_cast<int64_t>(mt.baseN),
                                static_cast<int64_t>(Min(mt.Ka, mt.Kb)), static_cast<int64_t>(-1)),
         AscendC::Te::MakeShape(static_cast<int64_t>(mt.baseM), static_cast<int64_t>(mt.baseN),
                                static_cast<int64_t>(mt.baseK)),
         static_cast<uint64_t>(tilingData.BL1Pingpong), false,
         static_cast<uint64_t>(mt.stepM), static_cast<uint64_t>(mt.stepN),
         static_cast<uint64_t>(mt.stepKa), static_cast<uint64_t>(mt.stepKb),
         static_cast<uint64_t>(mt.iterateOrder)},
        {x2, x2_scale, tilingData.kBubSize, tilingData.nBubSize},
        {static_cast<uint64_t>(tilingData.cubeNumBlocksM),
         static_cast<uint64_t>(tilingData.cubeNumBlocksN),
         static_cast<uint64_t>(mt.singleCoreM),
         static_cast<uint64_t>(mt.singleCoreN)}};
    KernelImpl kernel;
    kernel(params);
}

template <bool IS_WEIGHT_NZ>
__aicore__ inline void InvokeWeightQuantPerGroupBlazeSwat(
    GM_ADDR x1, GM_ADDR x2, [[maybe_unused]] GM_ADDR bias, [[maybe_unused]] GM_ADDR x1_scale,
    GM_ADDR x2_scale, GM_ADDR y_scale, [[maybe_unused]] GM_ADDR x1_offset,
    [[maybe_unused]] GM_ADDR x2_offset, [[maybe_unused]] GM_ADDR y_offset,
    [[maybe_unused]] GM_ADDR x2_table, GM_ADDR y, [[maybe_unused]] GM_ADDR workspace, const GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    GET_TILING_DATA_WITH_STRUCT(qbmmv4_tiling::QuantBatchMatmulV4TilingDataParams, tilingDataIn, tiling);
    RunWeightQuantPerGroupBlazeSwat<IS_WEIGHT_NZ>(x1, x2, x2_scale, y_scale, y, tilingDataIn);
}

} // namespace Arch35
} // namespace QuantBatchMatmulV4
