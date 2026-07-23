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
 * \file weight_quant_batch_matmul_v2_blaze.h
 * \brief Blaze adapter for A16W8 per-channel ND weight quant batch matmul.
 *        Converts frozen tiling data to Blaze params and calls Blaze MIX kernel.
 */

#pragma once

#include "blaze/gemm/kernel/kernel_wqbmm_a16w8.h"
#include "blaze/gemm/block/block_mmad.h"
#include "blaze/gemm/block/block_scheduler_matmul_basic.h"
#include "blaze/epilogue/block/block_epilogue_empty.h"
#include "blaze/gemm/policy/dispatch_policy.h"
#include "blaze/gemm/utils/layout_utils.h"
#include "weight_quant_batch_matmul_v2_arch35_tiling_data.h"
#include "../weight_quant_batch_matmul_v2_constant.h"

namespace WeightQuantBatchMatmulV2 {
namespace Arch35 {

template <bool TransA, bool TransB, bool HasAntiQuantOffset, bool IsBiasFp32, bool HasBias>
__aicore__ inline void InvokeBlazeKernel(
    GM_ADDR x, GM_ADDR weight, GM_ADDR antiquantScale, GM_ADDR antiquantOffset,
    GM_ADDR quantScale, GM_ADDR quantOffset, GM_ADDR bias,
    GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    using AType = DTYPE_X;
    using CType = DTYPE_Y;
    using BType = DTYPE_WEIGHT;
    using ScaleType = DTYPE_ANTIQUANT_SCALE;
    using DtypeBias = AscendC::Std::conditional_t<IsBiasFp32, float, DTYPE_X>;

    // Layout patterns: NT is typical
    using LayoutA = AscendC::Std::conditional_t<TransA,
        AscendC::Te::ZNLayoutPtn, AscendC::Te::NZLayoutPtn>;
    using LayoutB = AscendC::Std::conditional_t<TransB,
        AscendC::Te::ZNLayoutPtn, AscendC::Te::NZLayoutPtn>;
    using LayoutC = AscendC::Te::NDExtLayoutPtn;
    using LayoutBias = AscendC::Te::NDExtLayoutPtn;

    using BTypeTuple = AscendC::Std::tuple<BType, ScaleType>;

    static constexpr bool kHasOffset = HasAntiQuantOffset;
    static constexpr bool kHasBias = HasBias;
    using DispatchPolicy = Blaze::Gemm::MatmulA16W8PerChannelQuant<kHasOffset, kHasBias>;

    using BlockMmad = Blaze::Gemm::Block::BlockMmad<
        DispatchPolicy, AType, LayoutA, BTypeTuple, LayoutB, CType, LayoutC, DtypeBias, LayoutBias>;

    using ProblemShape = AscendC::Te::Shape<int64_t, int64_t, int64_t, int64_t>;
    using BlockScheduler = Blaze::Gemm::Block::BlockSchedulerMatmulBasic<ProblemShape>;
    using BlockEpilogue = Blaze::Epilogue::Block::BlockEpilogueEmpty;

    using Kernel = Blaze::Gemm::Kernel::GemmUniversal<
        ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;

    GET_TILING_DATA_WITH_STRUCT(wqbmmv2_tiling::WeightQuantBatchMatmulV2ASTilingDataParams, tilingDataIn, tiling);

    uint64_t mSize = tilingDataIn.mSize;
    uint64_t nSize = tilingDataIn.nSize;
    uint64_t kSize = tilingDataIn.kSize;
    uint32_t baseM = static_cast<uint32_t>(tilingDataIn.matmulTiling.baseM);
    uint32_t baseN = static_cast<uint32_t>(tilingDataIn.matmulTiling.baseN);
    uint32_t baseK = static_cast<uint32_t>(tilingDataIn.matmulTiling.baseK);

    ProblemShape problemShape = AscendC::Te::MakeShape(
        static_cast<int64_t>(mSize), static_cast<int64_t>(nSize),
        static_cast<int64_t>(kSize), static_cast<int64_t>(1));

    typename BlockMmad::Params mmadParams;
    mmadParams.aGmAddr = x;
    mmadParams.bGmAddr = weight;
    mmadParams.cGmAddr = y;
    mmadParams.biasGmAddr = HasBias ? bias : nullptr;

    typename BlockScheduler::Params schParams;
    schParams.baseM = baseM;
    schParams.baseN = baseN;
    schParams.baseK = baseK;
    schParams.isHf32 = false;

    typename Kernel::Params kernelParams;
    kernelParams.problemShape = problemShape;
    kernelParams.mmadParams = mmadParams;
    kernelParams.schParams = schParams;
    kernelParams.scaleGmAddr = antiquantScale;
    if constexpr (kHasOffset) {
        kernelParams.offsetGmAddr = antiquantOffset;
    }

    Kernel kernelOp;
    kernelOp(kernelParams);
}

} // namespace Arch35
} // namespace WeightQuantBatchMatmulV2
